"""公開可能な架空の設問だけで正解データと採点の整合性を確かめる。"""

import json
import sqlite3
from pathlib import Path

import pytest

from scripts.eval import main


def _question(path: Path, evidence: list[str]) -> None:
    item = {
        "id": "s1",
        "question": "場所は？",
        "split": "sample",
        "required": [["中庭"]],
        "evidence": [{"text": s} for s in evidence],
    }
    path.write_text(json.dumps(item) + "\n", encoding="utf-8")


def _generate(tmp_path: Path, evidence: list[str]) -> int:
    index = tmp_path / "db.sqlite"
    conn = sqlite3.connect(index)
    try:
        conn.executescript("""
            CREATE TABLE materials (id TEXT, title TEXT, visible INTEGER);
            CREATE TABLE blocks (id TEXT, material_id TEXT, content TEXT);
            INSERT INTO materials VALUES ('m1', '案内', 1);
            INSERT INTO blocks VALUES ('b1', 'm1', '会場は中庭です。');
        """)
    finally:
        conn.close()
    _question(tmp_path / "q.jsonl", evidence)
    return main(
        [
            "gold",
            "--index",
            str(index),
            "--dataset",
            str(tmp_path / "q.jsonl"),
            "--out",
            str(tmp_path / "gold.json"),
        ]
    )


def test_partial_gold_does_not_replace_a_good_file(tmp_path):
    gold = tmp_path / "gold.json"
    gold.write_text("previous", encoding="utf-8")
    assert _generate(tmp_path, ["中庭", "未登録の根拠"]) == 1
    assert gold.read_text(encoding="utf-8") == "previous"


def _score(root: Path, question: str = "場所は？") -> int:
    result = root / "records.jsonl"
    record = {
        "id": "s1",
        "label": "base",
        "repeat": 0,
        "trace": {"answer": "中庭です。", "question": question},
    }
    result.write_text(json.dumps(record) + "\n", encoding="utf-8")
    return main(
        [
            "score",
            "--dataset",
            str(root / "q.jsonl"),
            "--gold",
            str(root / "gold.json"),
            "--results",
            str(result),
            "--out-dir",
            str(root / "out"),
        ]
    )


@pytest.mark.parametrize("bad", ["fingerprint", "missing", "flat", "partial", "empty_id", "extra"])
def test_score_refuses_incompatible_gold(tmp_path, bad):
    assert _generate(tmp_path, ["中庭", "会場"]) == 0
    path = tmp_path / "gold.json"
    saved = json.loads(path.read_text(encoding="utf-8"))
    if bad == "fingerprint":
        saved["datasets"]["q.jsonl"] = "changed"
    elif bad == "missing":
        del saved["gold"]["s1"]
    else:
        saved["gold"]["s1"] = {
            "flat": ["b1", "b2"],
            "partial": [["b1"]],
            "empty_id": [[" "], ["b2"]],
            "extra": [["b1"], ["b1"], ["b1"]],
        }[bad]
    path.write_text(json.dumps(saved), encoding="utf-8")
    assert _score(tmp_path) == 1
    assert not (tmp_path / "out").exists()


def test_score_checks_question_even_when_id_matches(tmp_path):
    assert _generate(tmp_path, ["中庭"]) == 0
    assert _score(tmp_path, "別の問い") == 1
    assert not (tmp_path / "out").exists()
    assert _score(tmp_path) == 0


def test_score_rejects_empty_result(tmp_path):
    assert _generate(tmp_path, ["中庭"]) == 0
    blank = tmp_path / "empty.jsonl"
    blank.write_text("", encoding="utf-8")
    assert (
        main(
            [
                "score",
                "--dataset",
                str(tmp_path / "q.jsonl"),
                "--gold",
                str(tmp_path / "gold.json"),
                "--results",
                str(blank),
                "--out-dir",
                str(tmp_path / "out"),
            ]
        )
        == 1
    )
    assert not (tmp_path / "out").exists()
