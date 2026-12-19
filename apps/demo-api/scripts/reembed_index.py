"""既存の教材索引（index.sqlite）を、いまの LLM_PROVIDER の埋め込みで作り直す CLI

使い方（apps/demo-api から）:

    # 配布された OpenAI の索引を、Bedrock（Titan V2）の埋め込みで作り直す
    LLM_PROVIDER=bedrock AWS_PROFILE=<profile> uv run python scripts/reembed_index.py \\
        --source data/index-openai.sqlite --output data/index.sqlite

教材ファイルがなく、配布された index.sqlite しかないときに使う。教材・ブロック・チャンクの
分け方と ID はそのままで、チャンクの埋め込みと、索引に記録する埋め込みモデルだけが変わる。
教材ファイルから作るときは build_index.py を使う。
"""

import argparse
import asyncio
import sys
import time
from pathlib import Path

# scripts/ から直接実行できるよう、apps/demo-api をパスに追加する
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import AgentSettings  # noqa: E402
from src.infrastructure.index_builder import ReembedError, reembed_index  # noqa: E402
from src.infrastructure.llm_provider import create_llm_provider  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="既存の index.sqlite を、いまの LLM_PROVIDER の埋め込みで作り直す"
    )
    parser.add_argument("--source", type=Path, required=True, help="元の index.sqlite")
    parser.add_argument("--output", type=Path, required=True, help="生成する index.sqlite")
    args = parser.parse_args(argv)

    if not args.source.exists():
        print(f"エラー: 元の索引が見つかりません: {args.source}", file=sys.stderr)
        return 1
    try:
        embedder = create_llm_provider(AgentSettings()).create_embedder()
    except RuntimeError as e:
        print(f"エラー: {e}", file=sys.stderr)
        return 1

    started = time.perf_counter()

    def report(done: int, total: int) -> None:
        print(f"  {done}/{total} チャンク（{time.perf_counter() - started:.0f} 秒）", flush=True)

    try:
        summary = asyncio.run(reembed_index(args.source, args.output, embedder, on_progress=report))
    except ReembedError as e:
        print(f"エラー: {e}", file=sys.stderr)
        return 1

    print(
        f"索引を作り直しました: {args.output}\n"
        f"  埋め込み:  {embedder.model.name}（{embedder.model.dimensions} 次元）\n"
        f"  materials: {summary['materials']}\n"
        f"  blocks:    {summary['blocks']}\n"
        f"  chunks:    {summary['chunks']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
