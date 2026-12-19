"""評価の道具（evals/）のテスト。教材を含まない架空のダミーデータ（evals/sample/）だけを使う。"""

import json
import sqlite3
from pathlib import Path

import pytest

from evals.dataset import DatasetError, load_items, normalize, resolve_gold, with_gold
from evals.pricing import cost_usd
from evals.report import summarize, summarize_groups, to_markdown, wilson
from evals.runner import parse_sse_lines, run
from evals.scoring import check_facts, check_format, score_record

SAMPLE = Path(__file__).resolve().parent.parent / "evals" / "sample" / "questions.jsonl"
LITE = "us.amazon.nova-lite-v1:0"


@pytest.fixture
def sample_index(tmp_path: Path) -> Path:
    """架空の教材索引（materials と blocks だけ）"""
    path = tmp_path / "index.sqlite"
    conn = sqlite3.connect(path)
    conn.executescript(
        """
        CREATE TABLE materials (id TEXT, title TEXT, visible INTEGER);
        CREATE TABLE blocks (id TEXT, material_id TEXT, content TEXT);
        INSERT INTO materials VALUES ('m1', '宇宙料理入門 案内', 1), ('m2', '宇宙料理入門 第1回', 1),
                                     ('m3', '宇宙料理入門 案内（非表示）', 0);
        INSERT INTO blocks VALUES
          ('b1', 'm1', 'レポートの締切は4月1日正午です。'),
          ('b2', 'm1', '試食会は個人で参加します。'),
          ('b3', 'm2', '演習: heat-soup --planet mars で温める'),
          ('b4', 'm2', '前回のおさらい: レポートの締切は4月1日正午'),
          ('b5', 'm3', 'レポートの締切は4月1日正午です。'),
          ('b6', 'm1', 'レポートの締切は4月1日です（時刻は別途）。');
        """
    )
    conn.commit()
    conn.close()
    return path


def _items(index: Path):
    items = load_items(SAMPLE)
    return {i.id: i for i in with_gold(items, resolve_gold(items, index).gold)}


def _trace(answer: str, *, results=(), citations=(), model=LITE, tokens=(1000, 100)) -> dict:
    calls = [
        {
            "name": "vector_search",
            "args": {"query": "q"},
            "results": [{"block_id": b} for b in results],
        }
    ]
    return {
        "answer": answer,
        "tool_calls": calls if results else [],
        "citations": [{"block_id": b, "title": "t"} for b in citations],
        "answer_basis": {"answer_type": "material_based" if citations else "general_knowledge"},
        "versions": {"model": model},
        "usage": {"input_tokens": tokens[0], "output_tokens": tokens[1]},
    }


def _record(item_id: str, trace: dict | None, *, label="nova-lite/base", repeat=0) -> dict:
    return {
        "id": item_id,
        "label": label,
        "repeat": repeat,
        "ttft_s": 1.0,
        "total_s": 3.0,
        "sse_text": "",
        "trace": trace,
    }


def test_normalize_folds_width_case_and_spaces():
    assert normalize("ＡＩＥ_MODEL ＝ x\n y") == "aie_model=xy"
    assert normalize("５～８回") == "5~8回"


def test_load_items_rejects_duplicate_ids(tmp_path: Path):
    line = SAMPLE.read_text(encoding="utf-8").splitlines()[0]
    path = tmp_path / "dup.jsonl"
    path.write_text(line + "\n" + line + "\n", encoding="utf-8")
    with pytest.raises(DatasetError, match="重複"):
        load_items(path)


def test_load_items_rejects_empty_required(tmp_path: Path):
    path = tmp_path / "bad.jsonl"
    path.write_text(
        json.dumps({"id": "x", "split": "dev", "question": "q", "required": [[]]}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(DatasetError):
        load_items(path)


def test_resolve_gold_per_evidence_and_skips_hidden(sample_index: Path):
    items = load_items(SAMPLE)
    resolution = resolve_gold(items, sample_index)
    # b4 は material が違い、b5 は非表示、b6 は根拠の文字列を含まないので入らない
    assert resolution.gold["s01"] == (frozenset({"b1"}),)
    assert resolution.gold["s02"] == (frozenset({"b3"}),)
    assert resolution.gold["s04"] == ()
    assert resolution.unmatched == []


def test_gold_retrieved_needs_every_evidence(sample_index: Path):
    path = sample_index.parent / "multi.jsonl"
    path.write_text(
        json.dumps(
            {
                "id": "m",
                "split": "dev",
                "question": "締切と試食会の参加方法は？",
                "required": [["4月1日"], ["個人"]],
                "evidence": [
                    {"material": "案内", "text": "レポートの締切は4月1日正午"},
                    {"text": "試食会は個人で参加"},
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    items = load_items(path)
    item = with_gold(items, resolve_gold(items, sample_index).gold)[0]
    answer = "4月1日正午、個人で参加"
    one = score_record(item, _record("m", _trace(answer, results=["b1"], citations=["b1"])))
    assert one.gold_retrieved is False and one.failure == "retrieval_miss"
    both = score_record(item, _record("m", _trace(answer, results=["b1", "b2"], citations=["b1"])))
    assert both.gold_retrieved is True and both.failure is None


def test_resolve_gold_reports_unmatched_evidence(tmp_path: Path, sample_index: Path):
    path = tmp_path / "q.jsonl"
    path.write_text(
        json.dumps(
            {
                "id": "x",
                "split": "dev",
                "question": "q",
                "required": [["a"]],
                "evidence": [{"text": "存在しない文字列"}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    resolution = resolve_gold(load_items(path), sample_index)
    assert [item_id for item_id, _ in resolution.unmatched] == ["x"]


def test_check_facts_required_forbidden_and_conditional(sample_index: Path):
    items = _items(sample_index)
    assert check_facts(items["s01"], "締切は ４月１日 の 12時 です").correct
    missing = check_facts(items["s01"], "締切は4月1日です")
    assert not missing.correct and missing.missing_groups == [["正午", "12:00", "12時"]]
    assert not check_facts(items["s03"], "個人です。チームで参加できます").correct

    path = sample_index.parent / "cond.jsonl"
    path.write_text(
        json.dumps(
            {
                "id": "c",
                "split": "dev",
                "question": "q",
                "required": [["git switch"]],
                "conditional": [{"if_any": ["branch -D"], "then_any": ["補足"]}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    cond = load_items(path)[0]
    assert check_facts(cond, "git switch lec09").correct
    assert not check_facts(cond, "git switch lec09 または git branch -D lec09").correct
    assert check_facts(cond, "git switch lec09。補足: git branch -D lec09").correct


def test_check_format_flags():
    ok = check_format("締切は4月1日正午です。")
    assert not ok.anomalous
    leak = check_format("<thinking>I should search.</thinking>締切は4月1日正午です。")
    assert leak.thinking_leak and not leak.non_japanese
    english = check_format(
        "The report deadline is April 1 at noon according to the materials provided."
    )
    assert english.non_japanese
    para = "締切は4月1日正午です。教材の案内に書かれています。遅れないようにしましょう。"
    assert check_format(f"{para}\n\n{para}").duplicated
    assert check_format("  ").empty


@pytest.mark.parametrize(
    ("item_id", "trace", "expected_failure", "expected_ok"),
    [
        ("s01", _trace("4月1日正午です", results=["b1"], citations=["b1"]), None, True),
        ("s01", _trace("4月1日正午です"), "no_search", True),
        ("s01", _trace("4月1日正午です", results=["b2"], citations=["b2"]), "retrieval_miss", True),
        ("s01", _trace("資料にはありません", results=["b1", "b2"]), "evidence_ignored", False),
        (
            "s01",
            _trace("4月1日正午です", results=["b1", "b2"], citations=["b2"]),
            "citation_error",
            True,
        ),
        ("s01", _trace("4月1日正午です", results=["b1"]), "citation_error", True),
        (
            "s01",
            _trace("<thinking>x</thinking>4月1日正午です", results=["b1"], citations=["b1"]),
            "format_anomaly",
            True,
        ),
        ("s04", _trace("資料には記載がありません"), None, True),
        ("s04", _trace("土星です"), "unanswerable_miss", False),
        ("s01", None, "request_error", False),
    ],
)
def test_score_record_failure_classes(sample_index, item_id, trace, expected_failure, expected_ok):
    score = score_record(_items(sample_index)[item_id], _record(item_id, trace))
    assert score.failure == expected_failure
    assert score.ok is expected_ok
    assert score.strict_ok is (expected_failure is None)


def test_score_record_citation_metrics(sample_index: Path):
    trace = _trace("4月1日正午です", results=["b1", "b2"], citations=["b1", "b2", "b9"])
    score = score_record(_items(sample_index)["s01"], _record("s01", trace))
    assert score.gold_retrieved and score.cited_gold
    assert score.citation_precision == pytest.approx(1 / 3)
    assert score.citations_unretrieved == 1


def test_summarize_accuracy_given_gold_retrieved(sample_index: Path):
    items = _items(sample_index)
    scores = [
        score_record(
            items["s01"], _record("s01", _trace("4月1日正午", results=["b1"], citations=["b1"]))
        ),
        score_record(items["s02"], _record("s02", _trace("わかりません", results=["b3"]))),
        score_record(items["s03"], _record("s03", _trace("個人です", results=["b1"]))),
        score_record(items["s04"], _record("s04", _trace("資料には記載がありません"))),
    ]
    summary = summarize(scores)
    assert summary["retrieval_hit"]["k"] == 2 and summary["retrieval_hit"]["n"] == 3
    assert summary["acc_given_gold_retrieved"]["rate"] == pytest.approx(0.5)
    assert summary["acc_given_gold_missed"]["rate"] == pytest.approx(1.0)
    assert summary["failures"]["evidence_ignored"] == 1
    assert summary["failures"]["retrieval_miss"] == 1
    assert summary["cost_usd_per_question"] == pytest.approx((1000 * 0.06 + 100 * 0.24) / 1e6)
    groups = summarize_groups(scores)
    assert set(groups) == {"nova-lite/base|sample", "nova-lite/base|all"}
    assert "nova-lite/base" in to_markdown(groups)


def test_wilson_interval_bounds():
    low, high = wilson(5, 10)
    assert 0.2 < low < 0.5 < high < 0.8
    assert wilson(0, 0) is None


def test_cost_unknown_model_is_none():
    assert cost_usd("unknown", 1, 1) is None
    assert cost_usd(LITE, None, 1) is None


def test_parse_sse_lines_measures_ttft():
    ticks = iter([1.0, 1.5, 2.0])
    lines = [
        b'data: {"type": "start"}\n',
        b'data: {"type": "text-delta", "delta": "\xe3\x81\x82"}\n',
        b'data: {"type": "text-delta", "delta": "x"}\n',
        b"data: [DONE]\n",
    ]
    timing = parse_sse_lines(lines, lambda: next(ticks), started=0.5)
    assert timing.text == "あx"
    assert timing.ttft_s == pytest.approx(0.5)
    assert timing.total_s == pytest.approx(1.0)


def test_run_resumes_and_skips_done(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    out = tmp_path / "out.jsonl"
    out.write_text(
        json.dumps({"id": "a", "label": "L", "repeat": 0, "trace": {}}) + "\n", encoding="utf-8"
    )
    asked: list[str] = []

    def fake_ask(_base, _traces, question, **_kwargs):
        asked.append(question)
        return {
            "sse_text": "",
            "ttft_s": 0.1,
            "total_s": 0.2,
            "errors": [],
            "http_error": None,
            "trace": {"question": question},
        }

    monkeypatch.setattr("evals.runner.ask", fake_ask)
    failed = run(
        [{"id": "a", "question": "qa"}, {"id": "b", "question": "qb"}],
        base_url="http://x",
        traces_path=tmp_path / "t.jsonl",
        out_path=out,
        label="L",
        log=lambda _m: None,
    )
    assert failed == 0
    assert asked == ["qb"]
    assert len(out.read_text(encoding="utf-8").splitlines()) == 2


def test_score_uses_streamed_text_the_user_saw(sample_index: Path):
    # トレースの answer は最後のテキストだけ。ツール呼び出しの前に書いた文も画面には出る
    first = "<thinking>検索します</thinking>"
    final = "締切は4月1日正午です。教材の案内に書かれています。遅れないようにしましょう。"
    record = _record("s01", _trace(final, results=["b1"], citations=["b1"]))
    record["sse_text"] = f"{first}\n\n{final}\n\n{final}"
    score = score_record(_items(sample_index)["s01"], record)
    assert score.thinking_leak and score.duplicated
    assert score.failure == "format_anomaly"
