"""AgentSettings - アプリケーション設定"""

from typing import Literal

from pydantic_settings import BaseSettings

# チャット応答と質問の埋め込みに使う API の提供元。索引を作るときにも同じ値を使う
LlmProviderName = Literal["openai", "gemini", "bedrock"]


class AgentSettings(BaseSettings):
    """アプリケーション設定"""

    llm_provider: LlmProviderName = "openai"
    openai_api_key: str = ""
    gemini_api_key: str = ""
    # LLM_PROVIDER=bedrock のときの AWS の設定。認証情報は API キーではなく、AWS SDK の標準の
    # 探し方（AWS_PROFILE の SSO・環境変数・インスタンスのロールなど）で読む
    aws_region: str = "us-east-1"
    aws_profile: str = ""
    answer_agent_model_name: str = ""
    index_db_path: str = "data/index.sqlite"
    chat_db_path: str = "data/chat.sqlite"
    materials_dir: str = "data/materials"
    public_base_url: str = "http://localhost:8001"
    cors_origins: str = "http://localhost:5173"
    # 1 にすると、質問ごとに回答までの流れをターミナルと quri_trace_file（JSONL）に書き出す
    quri_trace: bool = False
    quri_trace_file: str = "data/traces.jsonl"

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8"}

    def require_api_key(self) -> str:
        """LLM_PROVIDER に対応する API キーを返す。

        Bedrock は API キーを使わない（AWS の認証情報で呼ぶ）ため、空文字を返す。
        AWS の認証情報があるかは、LlmProvider を作るときに確かめる。

        Raises:
            RuntimeError: そのキーが未設定の場合（設定方法を案内する）
        """
        match self.llm_provider:
            case "bedrock":
                return ""
            case "openai":
                api_key, env_name, placeholder = self.openai_api_key, "OPENAI_API_KEY", "openai"
            case "gemini":
                api_key, env_name, placeholder = self.gemini_api_key, "GEMINI_API_KEY", "gemini"
        if not api_key:
            raise RuntimeError(
                f"{env_name} が設定されていません（LLM_PROVIDER={self.llm_provider}）。\n"
                ".env ファイルに以下を設定してください:\n"
                f"  {env_name}=<your-{placeholder}-api-key>"
            )
        return api_key
