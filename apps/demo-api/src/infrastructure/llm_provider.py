"""LLM_PROVIDER ごとの、チャット応答のモデルと質問の埋め込みの組み立て

チャット応答と埋め込みは同じ提供元の API キー 1 つで動かす。Gemini は、講座の演習で
受講生が Google AI Studio の無料枠のキーだけで demo-api を動かせるようにするためのもの。
Bedrock は API キーの代わりに AWS の認証情報（SSO のプロファイルなど）で動かす。
"""

from typing import Any, Protocol

import boto3
from botocore.config import Config
from google import genai
from pydantic_ai.models import Model
from pydantic_ai.models.bedrock import BedrockConverseModel
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.providers.bedrock import BedrockProvider
from pydantic_ai.providers.google import GoogleProvider
from quri_chat_core.domain.model_policy import ModelPolicy
from quri_chat_core.infrastructure.agent_factory import create_openai_model
from quri_chat_core.infrastructure.config import OpenAICredentials, build_async_openai_client

from src.config import AgentSettings
from src.infrastructure.embeddings import (
    BedrockEmbedder,
    Embedder,
    GeminiEmbedder,
    OpenAIEmbedder,
)


class LlmProvider(Protocol):
    """チャット応答のモデルと質問の埋め込みを、同じ提供元から作る"""

    def create_chat_model(self, model_name: str) -> Model:
        """ANSWER_AGENT_MODEL_NAME のモデルを作る"""
        ...

    def create_embedder(self) -> Embedder:
        """検索と索引づくりに使う埋め込みを作る"""
        ...


class OpenAILlmProvider:
    """OpenAI API で応答と埋め込みを作る"""

    def __init__(self, api_key: str):
        self._creds = OpenAICredentials(api_key=api_key)

    def create_chat_model(self, model_name: str) -> Model:
        return create_openai_model(ModelPolicy(answer_agent_model_name=model_name), self._creds)

    def create_embedder(self) -> Embedder:
        return OpenAIEmbedder(client=build_async_openai_client(self._creds))


class GeminiLlmProvider:
    """Gemini API（Google AI Studio のキー）で応答と埋め込みを作る"""

    def __init__(self, client: genai.Client):
        self._client = client

    def create_chat_model(self, model_name: str) -> Model:
        return GoogleModel(model_name, provider=GoogleProvider(client=self._client))

    def create_embedder(self) -> Embedder:
        return GeminiEmbedder(self._client)


class BedrockLlmProvider:
    """Amazon Bedrock（Nova など）で応答を、Titan Text Embeddings V2 で埋め込みを作る"""

    def __init__(self, client: Any):
        """
        Args:
            client: boto3 の bedrock-runtime クライアント（応答と埋め込みで共有する）
        """
        self._client = client

    def create_chat_model(self, model_name: str) -> Model:
        return BedrockConverseModel(
            model_name, provider=BedrockProvider(bedrock_client=self._client)
        )

    def create_embedder(self) -> Embedder:
        return BedrockEmbedder(self._client)


# Bedrock は 1 分あたりの呼び出し数を超えると ThrottlingException を返す。boto3 の既定（legacy・
# 2 回まで再試行）では索引ビルドの途中や質問が重なったときに失敗するので、送る速さを自動で
# 落としながら再試行する adaptive モードにする
BEDROCK_CLIENT_CONFIG = Config(retries={"mode": "adaptive", "total_max_attempts": 10})


def create_bedrock_session(settings: AgentSettings) -> boto3.Session:
    """AWS_PROFILE / AWS_REGION の設定から boto3 のセッションを作り、認証情報があるかを確かめる。

    Raises:
        RuntimeError: AWS の認証情報が見つからない、またはプロファイルが読めない場合
    """
    try:
        session = boto3.Session(
            profile_name=settings.aws_profile or None, region_name=settings.aws_region
        )
        credentials = session.get_credentials()
    except Exception as e:  # プロファイルの不備・SSO のトークン切れなど
        credentials, cause = None, f"（{type(e).__name__}: {e}）"
    else:
        cause = ""
    if credentials is None:
        raise RuntimeError(
            f"AWS の認証情報が見つかりません（LLM_PROVIDER=bedrock）{cause}。\n"
            "SSO を使う場合は、ログインしてから .env に AWS_PROFILE を設定してください:\n"
            "  aws sso login --profile <profile-name>\n"
            "  AWS_PROFILE=<profile-name>"
        )
    return session


def create_llm_provider(settings: AgentSettings) -> LlmProvider:
    """LLM_PROVIDER に応じた LlmProvider を作る。

    Raises:
        RuntimeError: LLM_PROVIDER に対応する API キー（Bedrock は AWS の認証情報）が未設定の場合
    """
    api_key = settings.require_api_key()
    match settings.llm_provider:
        case "bedrock":
            session = create_bedrock_session(settings)
            return BedrockLlmProvider(
                session.client("bedrock-runtime", config=BEDROCK_CLIENT_CONFIG)
            )
        case "openai":
            return OpenAILlmProvider(api_key)
        case "gemini":
            return GeminiLlmProvider(genai.Client(api_key=api_key))
