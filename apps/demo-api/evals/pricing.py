"""モデルの料金表（USD / 100万トークン）

出典: AWS Price List API（AmazonBedrock, us-east-1, OnDemand, publicationDate 2026-12-11T20:40:13Z）
https://pricing.us-east-1.amazonaws.com/offers/v1.0/aws/AmazonBedrock/current/us-east-1/index.json
Bedrock の "us." 推論プロファイル（地域内のクロスリージョン推論）は、in-region と同じ単価。

OpenAI の単価は第9回の参考値（gpt-5.6-luna）。
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Price:
    input_per_m: float
    output_per_m: float


PRICES: dict[str, Price] = {
    "us.amazon.nova-micro-v1:0": Price(0.035, 0.14),
    "us.amazon.nova-lite-v1:0": Price(0.06, 0.24),
    "us.amazon.nova-2-lite-v1:0": Price(0.33, 2.75),
    "gpt-5.6-luna": Price(0.20, 1.20),
}

# 埋め込み（質問 1 回の検索で、質問文を 1 回埋め込む）
EMBEDDING_PRICES_PER_M: dict[str, float] = {
    "amazon.titan-embed-text-v2:0": 0.02,
}


def cost_usd(model: str, input_tokens: int | None, output_tokens: int | None) -> float | None:
    """1 回の回答の LLM 利用料。料金表にないモデルやトークン数がないときは None。"""
    price = PRICES.get(model)
    if price is None or input_tokens is None or output_tokens is None:
        return None
    return (input_tokens * price.input_per_m + output_tokens * price.output_per_m) / 1_000_000
