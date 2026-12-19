"""評価セットで RAG を評価する CLI（最終課題 PJT01 テーマ2）

使い方（apps/demo-api から）:

    # 1. 根拠の文字列から正解ブロック（gold）を引く。見つからない根拠があれば表示して終了コード 1
    uv run python scripts/eval.py gold --dataset data/eval/dev.jsonl data/eval/test.jsonl \\
        --index data/index-bedrock.sqlite --out data/eval/gold.json

    # 2. 起動中の demo-api に質問を送る（QURI_TRACE=1 と QURI_TRACE_FILE を付けて起動しておく）
    uv run python scripts/eval.py run --dataset data/eval/dev.jsonl --label nova-lite/base \\
        --traces data/traces-eval.jsonl --out data/eval/runs/nova-lite-base.jsonl --repeats 2

    # 3. 採点して集計する
    uv run python scripts/eval.py score --dataset data/eval/dev.jsonl data/eval/test.jsonl \\
        --gold data/eval/gold.json --results data/eval/runs/*.jsonl --out-dir data/eval/report

評価セットの形は evals/dataset.py、失敗原因の分類は evals/scoring.py を参照。
教材を含まないダミーの評価セットが evals/sample/ にある。
"""

import argparse
import json
import sys
from pathlib import Path

# scripts/ から直接実行できるよう、apps/demo-api をパスに追加する
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from evals import runner  # noqa: E402
from evals.dataset import (  # noqa: E402
    DatasetError,
    file_sha256,
    load_items,
    read_gold,
    resolve_gold,
    with_gold,
)
from evals.report import summarize_groups, to_markdown  # noqa: E402
from evals.scoring import score_record  # noqa: E402


def _cmd_gold(args: argparse.Namespace) -> int:
    items = load_items(*args.dataset)
    resolution = resolve_gold(items, args.index)
    payload = {
        "index": str(args.index),
        "datasets": {p.name: file_sha256(p) for p in args.dataset},
        "gold": {key: [sorted(g) for g in groups] for key, groups in resolution.gold.items()},
    }
    for item in items:
        print(f"{item.id}: gold " + " + ".join(str(len(g)) for g in resolution.gold[item.id]))
    for item_id, evidence in resolution.unmatched:
        print(f"見つからない根拠: {item_id} material={evidence.material!r} text={evidence.text!r}")
    missing = [i.id for i in items if i.answerable and not resolution.gold[i.id]]
    if missing:
        print(f"gold のない回答可能な問: {', '.join(missing)}")
    if resolution.unmatched or missing:
        return 1
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    items = load_items(*args.dataset)
    if args.split:
        items = [i for i in items if i.split == args.split]
    if args.only:
        wanted = set(args.only.split(","))
        items = [i for i in items if i.id in wanted]
    failed = runner.run(
        [{"id": i.id, "question": i.question} for i in items],
        base_url=args.base,
        traces_path=args.traces,
        out_path=args.out,
        label=args.label,
        repeats=args.repeats,
        pace_s=args.pace,
        retries=args.retries,
        retry_wait_s=args.retry_wait,
    )
    return 1 if failed else 0


def _cmd_score(args: argparse.Namespace) -> int:
    dataset = load_items(*args.dataset)
    fingerprints = {p.name: file_sha256(p) for p in args.dataset}
    gold = read_gold(args.gold, fingerprints, dataset)
    items = {i.id: i for i in with_gold(dataset, gold)}
    scores = []
    for path in args.results:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            item = items.get(record["id"])
            if item is not None:
                trace = record.get("trace")
                if trace and trace.get("question", "").strip() != item.question.strip():
                    raise DatasetError(f"{path.name}: {item.id} の質問が記録と一致しません")
                scores.append(score_record(item, record))
    if not scores:
        raise DatasetError("評価セットに一致する記録がありません")
    # 送り直しで同じ (label, repeat, id) が複数あるときは、最後の記録を使う
    latest = {(s.label, s.repeat, s.id): s for s in scores}
    scores = list(latest.values())
    groups = summarize_groups(scores)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "scores.jsonl").open("w", encoding="utf-8") as f:
        for s in scores:
            f.write(json.dumps(s.to_dict(), ensure_ascii=False) + "\n")
    meta = {
        "datasets": fingerprints,
        "gold_sha256": file_sha256(args.gold),
        "results": [p.name for p in args.results],
    }
    (args.out_dir / "summary.json").write_text(
        json.dumps({"meta": meta, "groups": groups}, ensure_ascii=False, indent=1) + "\n",
        encoding="utf-8",
    )
    markdown = to_markdown(groups)
    (args.out_dir / "summary.md").write_text(markdown, encoding="utf-8")
    print(markdown)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="評価セットで RAG を評価する")
    sub = parser.add_subparsers(dest="command", required=True)

    gold = sub.add_parser("gold", help="根拠の文字列から正解ブロックを引く")
    gold.add_argument("--dataset", nargs="+", type=Path, required=True)
    gold.add_argument("--index", type=Path, required=True)
    gold.add_argument("--out", type=Path, required=True)
    gold.set_defaults(func=_cmd_gold)

    run = sub.add_parser("run", help="起動中の demo-api に質問を送る")
    run.add_argument("--dataset", nargs="+", type=Path, required=True)
    run.add_argument("--split", choices=["dev", "test", "sample"])
    run.add_argument("--only", help="カンマ区切りの id")
    run.add_argument("--label", required=True, help="条件の名前（例: nova-lite/base）")
    run.add_argument("--base", default="http://127.0.0.1:8001")
    run.add_argument("--traces", type=Path, required=True, help="demo-api の QURI_TRACE_FILE")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--repeats", type=int, default=1)
    run.add_argument("--pace", type=float, default=0, help="質問の間に待つ秒数")
    run.add_argument("--retries", type=int, default=3)
    run.add_argument("--retry-wait", type=float, default=30)
    run.set_defaults(func=_cmd_run)

    score = sub.add_parser("score", help="採点して集計する")
    score.add_argument("--dataset", nargs="+", type=Path, required=True)
    score.add_argument("--gold", type=Path, required=True)
    score.add_argument("--results", nargs="+", type=Path, required=True)
    score.add_argument("--out-dir", type=Path, required=True)
    score.set_defaults(func=_cmd_score)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (DatasetError, json.JSONDecodeError) as exc:
        print(f"評価を中止しました: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
