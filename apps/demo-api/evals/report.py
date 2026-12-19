"""条件（label）と評価セット（split）ごとの集計と、Markdown の表

主な指標:
    accuracy                  … 内容の正答率（事実の照合に通った割合）
    strict_accuracy           … 内容・引用・形式がすべて正しい割合（失敗原因なし）
    retrieval_hit             … 正解ブロックを検索結果に含められた割合（gold のある問）
    acc_given_gold_retrieved  … 正解ブロックを取得できた問での正答率（生成側の力）
    acc_given_gold_missed     … 取得できなかった問での正答率
    citation_hit              … 引用が正解ブロックを含む割合（gold のある問）
    format_anomaly_rate       … 出力形式に異常がある割合
繰り返し実行（repeat）があるときは、全試行をまとめて数え、試行ごとの正答率の幅も出す。
"""

import math
import statistics
from collections import Counter, defaultdict
from collections.abc import Iterable

from evals.pricing import cost_usd
from evals.scoring import FAILURE_CLASSES, ItemScore


def wilson(successes: int, n: int, z: float = 1.96) -> tuple[float, float] | None:
    """二項割合の 95% 信頼区間（Wilson）。件数が少ないので正規近似より安定する。"""
    if n == 0:
        return None
    p = successes / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _rate(flags: list[bool]) -> dict:
    n = len(flags)
    k = sum(flags)
    return {"k": k, "n": n, "rate": k / n if n else None, "ci95": wilson(k, n)}


def _percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    low = math.floor(pos)
    high = math.ceil(pos)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def _dist(values: Iterable[float | None]) -> dict:
    present = [v for v in values if v is not None]
    if not present:
        return {"n": 0, "mean": None, "p50": None, "p95": None}
    return {
        "n": len(present),
        "mean": statistics.fmean(present),
        "p50": _percentile(present, 0.5),
        "p95": _percentile(present, 0.95),
    }


def summarize(scores: list[ItemScore]) -> dict:
    answerable = [s for s in scores if s.answerable]
    with_gold = [s for s in answerable if s.gold_ids]
    hit = [s for s in with_gold if s.gold_retrieved]
    miss = [s for s in with_gold if not s.gold_retrieved]
    costs = [cost_usd(s.model, s.input_tokens, s.output_tokens) for s in scores]
    known_costs = [c for c in costs if c is not None]
    per_repeat: dict[int, list[bool]] = defaultdict(list)
    for s in scores:
        per_repeat[s.repeat].append(s.ok)
    repeat_acc = [sum(v) / len(v) for v in per_repeat.values() if v]
    return {
        "n": len(scores),
        "models": sorted({s.model for s in scores if s.model}),
        "accuracy": _rate([s.ok for s in scores]),
        "strict_accuracy": _rate([s.strict_ok for s in scores]),
        "accuracy_answerable": _rate([s.ok for s in answerable]),
        "accuracy_unanswerable": _rate([s.ok for s in scores if not s.answerable]),
        "search_rate": _rate([s.searched for s in answerable]),
        "retrieval_hit": _rate([bool(s.gold_retrieved) for s in with_gold]),
        "acc_given_gold_retrieved": _rate([s.ok for s in hit]),
        "acc_given_gold_missed": _rate([s.ok for s in miss]),
        "citation_hit": _rate([bool(s.cited_gold) for s in with_gold]),
        "citation_precision_mean": _dist(s.citation_precision for s in with_gold)["mean"],
        "format_anomaly_rate": _rate([s.format_anomaly for s in scores]),
        "format_flags": {
            "thinking_leak": sum(s.thinking_leak for s in scores),
            "non_japanese": sum(s.non_japanese for s in scores),
            "duplicated": sum(s.duplicated for s in scores),
            "empty": sum(s.empty for s in scores),
        },
        "failures": {name: Counter(s.failure for s in scores)[name] for name in FAILURE_CLASSES},
        "answer_types": dict(Counter(s.answer_type or "(なし)" for s in scores)),
        "repeat_accuracy": {
            "repeats": len(repeat_acc),
            "min": min(repeat_acc) if repeat_acc else None,
            "max": max(repeat_acc) if repeat_acc else None,
            "stdev": statistics.stdev(repeat_acc) if len(repeat_acc) > 1 else None,
        },
        "ttft_s": _dist(s.ttft_s for s in scores),
        "total_s": _dist(s.total_s for s in scores),
        "input_tokens": _dist(s.input_tokens for s in scores),
        "output_tokens": _dist(s.output_tokens for s in scores),
        "search_calls": _dist(float(s.search_calls) for s in scores),
        "cost_usd_per_question": statistics.fmean(known_costs) if known_costs else None,
        "cost_coverage": f"{len(known_costs)}/{len(scores)}",
    }


def summarize_groups(scores: list[ItemScore]) -> dict[str, dict]:
    """(label, split) ごと、と label ごとの全体を集計する。キーは "label|split"。"""
    groups: dict[str, list[ItemScore]] = defaultdict(list)
    for s in scores:
        groups[f"{s.label}|{s.split}"].append(s)
        groups[f"{s.label}|all"].append(s)
    return {key: summarize(value) for key, value in sorted(groups.items())}


def _pct(rate: dict) -> str:
    if rate["rate"] is None:
        return "-"
    return f"{rate['rate'] * 100:.0f}% ({rate['k']}/{rate['n']})"


def _num(value: float | None, digits: int = 1) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def to_markdown(groups: dict[str, dict]) -> str:
    header = (
        "| 条件 | split | n | 正答率 | 厳密正答率 | 検索率 | 正解取得率 | 取得時正答率 | 未取得時正答率 "
        "| 引用正解率 | 形式異常 | TTFT p50/p95 (s) | 総時間 p50/p95 (s) | 入力/出力 tok | $/問 |"
    )
    lines = [header, "|" + "---|" * 16]
    for key, s in groups.items():
        label, split = key.split("|", 1)
        lines.append(
            f"| {label} | {split} | {s['n']} | {_pct(s['accuracy'])} | {_pct(s['strict_accuracy'])} "
            f"| {_pct(s['search_rate'])} | {_pct(s['retrieval_hit'])} "
            f"| {_pct(s['acc_given_gold_retrieved'])} | {_pct(s['acc_given_gold_missed'])} "
            f"| {_pct(s['citation_hit'])} | {_pct(s['format_anomaly_rate'])} "
            f"| {_num(s['ttft_s']['p50'])}/{_num(s['ttft_s']['p95'])} "
            f"| {_num(s['total_s']['p50'])}/{_num(s['total_s']['p95'])} "
            f"| {_num(s['input_tokens']['mean'], 0)}/{_num(s['output_tokens']['mean'], 0)} "
            f"| {_num(s['cost_usd_per_question'], 6)} |"
        )
    lines += ["", "失敗原因（主因・件数）", ""]
    lines.append(
        "| 条件 | split | "
        + " | ".join(FAILURE_CLASSES)
        + " | 形式フラグ（thinking/非日本語/重複/空） |"
    )
    lines.append("|" + "---|" * (len(FAILURE_CLASSES) + 3))
    for key, s in groups.items():
        label, split = key.split("|", 1)
        flags = s["format_flags"]
        lines.append(
            f"| {label} | {split} | "
            + " | ".join(str(s["failures"][name]) for name in FAILURE_CLASSES)
            + f" | {flags['thinking_leak']}/{flags['non_japanese']}/{flags['duplicated']}/{flags['empty']} |"
        )
    return "\n".join(lines) + "\n"
