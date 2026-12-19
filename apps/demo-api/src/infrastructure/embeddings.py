"""クエリ・索引用の埋め込み生成

OpenAIEmbedder は matsuolab/quri の `infra/s3_vectors/helpers.py` の embed_text と同じモデル・
呼び出しをローカル用に切り出したもの。GeminiEmbedder は、Gemini API の無料枠だけで
demo-api を動かすためのもの。どちらもクエリ埋め込みは利用者自身の API キーで生成する。
BedrockEmbedder は、Amazon Bedrock の Titan Text Embeddings V2 を AWS の認証情報で呼ぶ。
"""

import asyncio
import json
from typing import Any, Literal, Protocol

from google import genai
from google.genai import types
from openai import AsyncOpenAI

from src.infrastructure.index_db import EmbeddingModel

OPENAI_EMBEDDING_MODEL = EmbeddingModel(name="text-embedding-3-large", dimensions=3072)
# 総当たりのコサイン類似度を Python で計算するため、既定の 3072 次元より小さい 768 次元にする
GEMINI_EMBEDDING_MODEL = EmbeddingModel(name="gemini-embedding-001", dimensions=768)
# Titan V2 は 256 / 512 / 1024 次元を選べる。日本語を含む多言語に対応する最大の 1024 次元にする
BEDROCK_EMBEDDING_MODEL = EmbeddingModel(name="amazon.titan-embed-text-v2:0", dimensions=1024)
# Titan V2 の InvokeModel は 1 回に 1 テキストしか受け付けないため、索引ビルドでは並列に呼ぶ。
# 同時に呼ぶ数は、アカウントの 1 分あたりの上限に当たりにくい程度に抑える
_BEDROCK_EMBED_CONCURRENCY = 8


class Embedder(Protocol):
    """テキストを埋め込みベクトルに変換するコンポーネントの Protocol"""

    @property
    def model(self) -> EmbeddingModel:
        """生成する埋め込みの種類（索引に記録し、検索時に索引と照合する）"""
        ...

    async def embed(self, text: str) -> list[float]:
        """1 テキストを埋め込みベクトルに変換する"""
        ...

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """複数テキストをまとめて埋め込みベクトルに変換する（索引ビルド用）"""
        ...


class OpenAIEmbedder:
    """OpenAI Embeddings API による Embedder 実装"""

    model = OPENAI_EMBEDDING_MODEL

    def __init__(self, client: AsyncOpenAI):
        self._client = client

    async def embed(self, text: str) -> list[float]:
        resp = await self._client.embeddings.create(input=text, model=self.model.name)
        return resp.data[0].embedding

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        resp = await self._client.embeddings.create(input=texts, model=self.model.name)
        # API は入力順を保証するが、index でソートして明示的に揃える
        return [d.embedding for d in sorted(resp.data, key=lambda d: d.index)]


class GeminiEmbedder:
    """Gemini API（google-genai）による Embedder 実装

    Gemini の埋め込みは用途（task type）で表現が変わるため、質問は検索クエリ用、
    教材のチャンクは検索対象の文書用として埋め込む。
    """

    model = GEMINI_EMBEDDING_MODEL

    def __init__(self, client: genai.Client):
        self._client = client

    async def embed(self, text: str) -> list[float]:
        (vector,) = await self._embed([text], task_type="RETRIEVAL_QUERY")
        return vector

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        return await self._embed(texts, task_type="RETRIEVAL_DOCUMENT")

    async def _embed(
        self, texts: list[str], *, task_type: Literal["RETRIEVAL_QUERY", "RETRIEVAL_DOCUMENT"]
    ) -> list[list[float]]:
        resp = await self._client.aio.models.embed_content(
            model=self.model.name,
            contents=texts,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=self.model.dimensions,
            ),
        )
        if resp.embeddings is None:
            raise ValueError("Gemini API の応答に埋め込みが含まれていません")
        return [list(e.values or []) for e in resp.embeddings]


class BedrockEmbedder:
    """Amazon Bedrock（Titan Text Embeddings V2）による Embedder 実装

    boto3 の bedrock-runtime クライアントは同期 API のため、イベントループを止めないよう
    別スレッドで呼ぶ。ベクトルは正規化して受け取る（検索はコサイン類似度で比べる）。
    """

    model = BEDROCK_EMBEDDING_MODEL

    def __init__(self, client: Any, *, concurrency: int = _BEDROCK_EMBED_CONCURRENCY):
        """
        Args:
            client: boto3 の bedrock-runtime クライアント
            concurrency: embed_batch で同時に呼ぶ数
        """
        self._client = client
        self._semaphore = asyncio.Semaphore(concurrency)

    async def embed(self, text: str) -> list[float]:
        return await asyncio.to_thread(self._invoke, text)

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        async def one(text: str) -> list[float]:
            async with self._semaphore:
                return await asyncio.to_thread(self._invoke, text)

        # gather は入力順に結果を返す
        return list(await asyncio.gather(*(one(t) for t in texts)))

    def _invoke(self, text: str) -> list[float]:
        resp = self._client.invoke_model(
            modelId=self.model.name,
            contentType="application/json",
            accept="application/json",
            body=json.dumps(
                {"inputText": text, "dimensions": self.model.dimensions, "normalize": True}
            ),
        )
        payload = json.loads(resp["body"].read())
        embedding = payload.get("embedding")
        if not embedding:
            raise ValueError("Bedrock の応答に埋め込みが含まれていません")
        return list(embedding)
