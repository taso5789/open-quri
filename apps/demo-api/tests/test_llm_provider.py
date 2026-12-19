"""LLM_PROVIDER ごとのチャットモデルと埋め込みの組み立てのテスト"""

import pytest
from pydantic_ai.models.bedrock import BedrockConverseModel
from pydantic_ai.models.google import GoogleModel
from pydantic_ai.models.openai import OpenAIResponsesModel

from src.config import AgentSettings
from src.infrastructure.embeddings import BedrockEmbedder, GeminiEmbedder, OpenAIEmbedder
from src.infrastructure.llm_provider import create_llm_provider


@pytest.fixture
def isolated_aws_env(monkeypatch: pytest.MonkeyPatch, tmp_path) -> pytest.MonkeyPatch:
    """手元の ~/.aws の設定や認証情報を読まないようにする"""
    for name in [
        "AWS_PROFILE",
        "AWS_DEFAULT_PROFILE",
        "AWS_ACCESS_KEY_ID",
        "AWS_SECRET_ACCESS_KEY",
        "AWS_SESSION_TOKEN",
    ]:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "credentials"))
    monkeypatch.setenv("AWS_EC2_METADATA_DISABLED", "true")
    return monkeypatch


class TestCreateLlmProvider:
    def test_OpenAIではOpenAIのチャットモデルと埋め込みを使う(self) -> None:
        provider = create_llm_provider(
            AgentSettings(llm_provider="openai", openai_api_key="sk-fake")
        )

        model = provider.create_chat_model("gpt-5.4")

        assert isinstance(model, OpenAIResponsesModel)
        assert model.model_name == "gpt-5.4"
        assert isinstance(provider.create_embedder(), OpenAIEmbedder)

    def test_GeminiではGeminiのチャットモデルと埋め込みを使う(self) -> None:
        provider = create_llm_provider(
            AgentSettings(llm_provider="gemini", gemini_api_key="gemini-fake")
        )

        model = provider.create_chat_model("gemini-3.5-flash-lite")

        assert isinstance(model, GoogleModel)
        assert model.model_name == "gemini-3.5-flash-lite"
        assert isinstance(provider.create_embedder(), GeminiEmbedder)

    def test_BedrockではAWSの認証情報でBedrockのチャットモデルと埋め込みを使う(
        self, isolated_aws_env: pytest.MonkeyPatch
    ) -> None:
        isolated_aws_env.setenv("AWS_ACCESS_KEY_ID", "AKIAFAKE")
        isolated_aws_env.setenv("AWS_SECRET_ACCESS_KEY", "fake-secret")
        provider = create_llm_provider(
            AgentSettings(llm_provider="bedrock", aws_region="us-east-1")
        )

        model = provider.create_chat_model("us.amazon.nova-lite-v1:0")

        assert isinstance(model, BedrockConverseModel)
        assert model.model_name == "us.amazon.nova-lite-v1:0"
        assert isinstance(provider.create_embedder(), BedrockEmbedder)
        retries = provider._client.meta.config.retries  # noqa: SLF001
        assert retries["mode"] == "adaptive"
        assert retries["total_max_attempts"] == 10

    @pytest.mark.usefixtures("isolated_aws_env")
    def test_BedrockでAWSの認証情報がなければログインの方法を案内する(self) -> None:
        with pytest.raises(RuntimeError, match="aws sso login"):
            create_llm_provider(AgentSettings(llm_provider="bedrock"))

    @pytest.mark.usefixtures("isolated_aws_env")
    def test_Bedrockで存在しないプロファイルを指定するとログインの方法を案内する(self) -> None:
        with pytest.raises(RuntimeError, match="AWS_PROFILE"):
            create_llm_provider(AgentSettings(llm_provider="bedrock", aws_profile="no-such"))
