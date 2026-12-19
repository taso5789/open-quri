"""1 問ごとの採点と、失敗原因の分類

入力は runner が保存した 1 件の記録（SSE の本文・応答時間・トレース）と、評価セットの 1 問。

失敗原因は、回答の流れの手前から順に 1 つだけ割り当てる（主因）:

    request_error     … 応答もトレースも得られなかった（HTTP エラー・タイムアウトなど）
    no_search         … 検索ツールを 1 回も呼ばなかった
    retrieval_miss    … 検索はしたが、正解ブロックが結果に入らなかった
    evidence_ignored  … 正解ブロックを取得したのに、回答が正しくない（取得した根拠の見落とし）
    citation_error    … 回答は正しいが、引用が正解ブロックを指していない（引用なしを含む）
    format_anomaly    … 内容と引用は正しいが、出力形式に異常がある
    unanswerable_miss … 教材にない質問に、教材にないと言わずに答えた

出力形式の異常（<thinking> の漏れ・日本語でない・同じ段落の重複・空の回答）は、主因とは別に
フラグとしても全問で数える。形式の崩れが誤答の原因になっているかを、主因と突き合わせて見るため。
"""

import re
from dataclasses import asdict, dataclass

from evals.dataset import EvalItem, normalize

SEARCH_TOOLS = frozenset({"keyword_search", "vector_search", "search", "search_materials"})

FAILURE_CLASSES = (
    "request_error",
    "no_search",
    "retrieval_miss",
    "evidence_ignored",
    "citation_error",
    "format_anomaly",
    "unanswerable_miss",
)

_THINKING = re.compile(r"</?\s*thinking\s*>", re.IGNORECASE)
_HIRAGANA = re.compile(r"[\u3041-\u309f]")
_KATAKANA_KANJI = re.compile(r"[\u30a0-\u30ff\u4e00-\u9fff]")
_ASCII_LETTER = re.compile(r"[A-Za-z]")
_MIN_PARAGRAPH_CHARS = 30


@dataclass(frozen=True)
class FactCheck:
    correct: bool
    missing_groups: list[list[str]]
    forbidden_hits: list[str]
    conditional_violations: list[str]


def check_facts(item: EvalItem, answer: str) -> FactCheck:
    text = normalize(answer)
    missing = [
        list(group) for group in item.required if not any(normalize(alt) in text for alt in group)
    ]
    forbidden = [word for word in item.forbidden if normalize(word) in text]
    violations = [
        "/".join(cond.if_any)
        for cond in item.conditional
        if any(normalize(w) in text for w in cond.if_any)
        and not any(normalize(w) in text for w in cond.then_any)
    ]
    return FactCheck(
        correct=not missing and not forbidden and not violations,
        missing_groups=missing,
        forbidden_hits=forbidden,
        conditional_violations=violations,
    )


@dataclass(frozen=True)
class FormatCheck:
    thinking_leak: bool
    non_japanese: bool
    duplicated: bool
    empty: bool

    @property
    def anomalous(self) -> bool:
        return self.thinking_leak or self.non_japanese or self.duplicated or self.empty


def check_format(answer: str) -> FormatCheck:
    """出力形式の異常を調べる。

    non_japanese: <thinking> を除いた本文で、ひらがながほぼなく英字が多い（英語で答えた）。
    duplicated: 30 字以上の同じ段落が 2 回以上出る（同じ答えを繰り返した）。
    """
    visible = re.sub(r"<\s*thinking\s*>.*?<\s*/\s*thinking\s*>", "", answer, flags=re.S | re.I)
    hiragana = len(_HIRAGANA.findall(visible))
    japanese = hiragana + len(_KATAKANA_KANJI.findall(visible))
    ascii_letters = len(_ASCII_LETTER.findall(visible))
    non_japanese = bool(visible.strip()) and (
        japanese == 0 or (ascii_letters > 40 and hiragana / (hiragana + ascii_letters) < 0.1)
    )
    paragraphs = [normalize(p) for p in re.split(r"\n\s*\n", visible)]
    paragraphs = [p for p in paragraphs if len(p) >= _MIN_PARAGRAPH_CHARS]
    duplicated = len(paragraphs) != len(set(paragraphs))
    return FormatCheck(
        thinking_leak=bool(_THINKING.search(answer)),
        non_japanese=non_japanese,
        duplicated=duplicated,
        empty=not answer.strip(),
    )


@dataclass(frozen=True)
class ItemScore:
    id: str
    split: str
    kind: str
    label: str
    repeat: int
    answerable: bool
    ok: bool  # 内容が正しい（事実の照合に通る）
    strict_ok: bool  # 内容・引用・形式がすべて正しい
    failure: str | None
    missing_groups: list[list[str]]
    forbidden_hits: list[str]
    conditional_violations: list[str]
    searched: bool
    search_calls: int
    retrieved_ids: list[str]
    gold_ids: list[str]
    gold_retrieved: bool | None  # gold のない問は None
    cited_ids: list[str]
    cited_gold: bool | None
    citation_precision: float | None  # 引用のうち gold の割合（gold のない問・引用なしは None）
    citations_unretrieved: int  # 検索結果にないブロックを引用した数
    answer_type: str
    thinking_leak: bool
    non_japanese: bool
    duplicated: bool
    empty: bool
    format_anomaly: bool
    model: str
    ttft_s: float | None
    total_s: float | None
    input_tokens: int | None
    output_tokens: int | None
    answer_chars: int

    def to_dict(self) -> dict:
        return asdict(self)


def score_record(item: EvalItem, record: dict) -> ItemScore:
    """runner の 1 件の記録を採点する。"""
    trace = record.get("trace") or {}
    # 採点するのは利用者が画面で見た文（SSE で届いた本文）。トレースの answer は最後のテキストだけで、
    # ツール呼び出しの前に書いた文（<thinking> や同じ答えの書き直し）を含まないため
    answer = record.get("sse_text") or (trace.get("answer") or "")
    failed_request = not trace

    calls = [c for c in trace.get("tool_calls", []) if c.get("name") in SEARCH_TOOLS]
    retrieved: list[str] = []
    for call in calls:
        for result in call.get("results", []):
            block_id = str(result.get("block_id", ""))
            if block_id and block_id not in retrieved:
                retrieved.append(block_id)
    cited = [str(c.get("block_id")) for c in trace.get("citations", []) if c.get("block_id")]

    gold = item.gold_block_ids
    # 根拠が複数ある問（回をまたぐ問）は、すべての根拠のブロックを 1 つ以上取得して「取得できた」とする
    gold_retrieved = (
        all(group & set(retrieved) for group in item.gold_groups) if item.gold_groups else None
    )
    cited_gold = bool(gold & set(cited)) if gold else None
    precision = sum(1 for c in cited if c in gold) / len(cited) if gold and cited else None

    facts = check_facts(item, answer)
    fmt = check_format(answer)
    searched = bool(calls)

    failure: str | None
    if failed_request:
        failure = "request_error"
    elif not item.answerable:
        failure = None if facts.correct else "unanswerable_miss"
    elif not searched:
        failure = None if facts.correct and not gold else "no_search"
    elif gold and not gold_retrieved:
        failure = "retrieval_miss"
    elif not facts.correct:
        failure = "evidence_ignored"
    elif gold and not cited_gold:
        failure = "citation_error"
    elif fmt.anomalous:
        failure = "format_anomaly"
    else:
        failure = None
    # gold があるのに検索しなかった場合は、正答でも根拠なしとして no_search にする（上の分岐）。
    # 正答かどうか（ok）は別に持つので、「検索せずに一般知識で当てた」問も数えられる。

    usage = trace.get("usage") or {}
    basis = trace.get("answer_basis") or {}
    return ItemScore(
        id=item.id,
        split=item.split,
        kind=item.kind,
        label=str(record.get("label", "")),
        repeat=int(record.get("repeat", 0)),
        answerable=item.answerable,
        ok=facts.correct and not failed_request,
        strict_ok=failure is None,
        failure=failure,
        missing_groups=facts.missing_groups,
        forbidden_hits=facts.forbidden_hits,
        conditional_violations=facts.conditional_violations,
        searched=searched,
        search_calls=len(calls),
        retrieved_ids=retrieved,
        gold_ids=sorted(gold),
        gold_retrieved=gold_retrieved,
        cited_ids=cited,
        cited_gold=cited_gold,
        citation_precision=precision,
        citations_unretrieved=sum(1 for c in cited if c not in retrieved),
        answer_type=str(basis.get("answer_type") or ""),
        thinking_leak=fmt.thinking_leak,
        non_japanese=fmt.non_japanese,
        duplicated=fmt.duplicated,
        empty=fmt.empty,
        format_anomaly=fmt.anomalous,
        model=str((trace.get("versions") or {}).get("model", "")),
        ttft_s=record.get("ttft_s"),
        total_s=record.get("total_s"),
        input_tokens=usage.get("input_tokens"),
        output_tokens=usage.get("output_tokens"),
        answer_chars=len(answer),
    )
