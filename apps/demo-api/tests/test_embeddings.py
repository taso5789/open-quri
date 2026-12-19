"""Gemini の埋め込み（GeminiEmbedder）のテスト

google-genai の SDK はそのまま使い、HTTP だけを差し替えて、Gemini API に送る内容と
返ってきた埋め込みの扱いを確かめる。
"""

import json

import httpx
import pytest
from google import genai
from google.genai import types

from src.infrastructure.embeddings import (
    BEDROCK_EMBEDDING_MODEL,
    GEMINI_EMBEDDING_MODEL,
    BedrockEmbedder,
    GeminiEmbedder,
)

_BATCH_EMBED_PATH = f"/v1beta/models/{GEMINI_EMBEDDING_MODEL.name}:batchEmbedContents"


class RecordingTransport(httpx.AsyncBaseTransport):
    """batchEmbedContents へのリクエストを記録し、入力と同じ数の埋め込みを返す"""

    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        if request.url.path != _BATCH_EMBED_PATH:
            return httpx.Response(404, json={"error": {"code": 404, "message": "not found"}})
        self.requests.append(request)
        requests = json.loads(request.content)["requests"]
        embeddings = [{"values": [float(i), 0.5]} for i, _ in enumerate(requests)]
        return httpx.Response(200, json={"embeddings": embeddings})


def _client(transport: httpx.AsyncBaseTransport) -> genai.Client:
    return genai.Client(
        api_key="fake-gemini-key",
        http_options=types.HttpOptions(
            httpx_async_client=httpx.AsyncClient(transport=transport),
        ),
    )


def _sent_requests(transport: RecordingTransport) -> list[dict]:
    return [r for request in transport.requests for r in json.loads(request.content)["requests"]]


class TestGeminiEmbedder:
    async def test_質問は検索クエリ用として埋め込みモデルと次元数を指定して埋め込む(self) -> None:
        transport = RecordingTransport()
        embedder = GeminiEmbedder(_client(transport))

        vector = await embedder.embed("パーセプトロンとは")

        assert vector == [0.0, 0.5]
        (sent,) = _sent_requests(transport)
        assert sent["model"] == f"models/{GEMINI_EMBEDDING_MODEL.name}"
        assert sent["taskType"] == "RETRIEVAL_QUERY"
        assert sent["outputDimensionality"] == GEMINI_EMBEDDING_MODEL.dimensions

    async def test_教材のチャンクは検索対象の文書として入力順に埋め込む(self) -> None:
        transport = RecordingTransport()
        embedder = GeminiEmbedder(_client(transport))

        vectors = await embedder.embed_batch(["一つ目", "二つ目", "三つ目"])

        assert vectors == [[0.0, 0.5], [1.0, 0.5], [2.0, 0.5]]
        sent = _sent_requests(transport)
        assert [r["content"]["parts"][0]["text"] for r in sent] == ["一つ目", "二つ目", "三つ目"]
        assert {r["taskType"] for r in sent} == {"RETRIEVAL_DOCUMENT"}
        assert {r["outputDimensionality"] for r in sent} == {GEMINI_EMBEDDING_MODEL.dimensions}

    def test_埋め込みの種類はGeminiの埋め込みモデルである(self) -> None:
        embedder = GeminiEmbedder(_client(RecordingTransport()))

        assert embedder.model == GEMINI_EMBEDDING_MODEL
        assert GEMINI_EMBEDDING_MODEL.name == "gemini-embedding-001"


class _Body:
    def __init__(self, payload: dict) -> None:
        self._data = json.dumps(payload).encode()

    def read(self) -> bytes:
        return self._data


class FakeBedrockRuntime:
    """bedrock-runtime の invoke_model を記録し、入力の長さを値にした埋め込みを返す"""

    def __init__(self, embedding: list[float] | None = None) -> None:
        self.calls: list[dict] = []
        self._embedding = embedding

    def invoke_model(self, **kwargs) -> dict:
        self.calls.append(kwargs)
        text = json.loads(kwargs["body"])["inputText"]
        embedding = self._embedding if self._embedding is not None else [float(len(text)), 1.0]
        return {"body": _Body({"embedding": embedding, "inputTextTokenCount": len(text)})}


class TestBedrockEmbedder:
    async def test_TitanV2を次元数と正規化を指定して呼ぶ(self) -> None:
        client = FakeBedrockRuntime()
        embedder = BedrockEmbedder(client)

        vector = await embedder.embed("パーセプトロン")

        assert vector == [7.0, 1.0]
        (call,) = client.calls
        assert call["modelId"] == "amazon.titan-embed-text-v2:0"
        assert json.loads(call["body"]) == {
            "inputText": "パーセプトロン",
            "dimensions": BEDROCK_EMBEDDING_MODEL.dimensions,
            "normalize": True,
        }

    async def test_教材のチャンクは並列に呼んでも入力順に埋め込みを返す(self) -> None:
        client = FakeBedrockRuntime()
        embedder = BedrockEmbedder(client, concurrency=2)

        vectors = await embedder.embed_batch(["a", "bbb", "cc", "dddd"])

        assert vectors == [[1.0, 1.0], [3.0, 1.0], [2.0, 1.0], [4.0, 1.0]]
        assert len(client.calls) == 4

    async def test_応答に埋め込みがなければエラーにする(self) -> None:
        embedder = BedrockEmbedder(FakeBedrockRuntime(embedding=[]))

        with pytest.raises(ValueError, match="埋め込み"):
            await embedder.embed("x")

    def test_埋め込みの種類はTitanV2の1024次元である(self) -> None:
        assert BedrockEmbedder(FakeBedrockRuntime()).model == BEDROCK_EMBEDDING_MODEL
        assert BEDROCK_EMBEDDING_MODEL.dimensions == 1024
