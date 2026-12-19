"""pnpm dev の事前チェック（scripts/check_settings.py）のテスト

scripts/dev.sh は、demo-api を起動するかどうかをこのスクリプトの結果で決める。サーバと同じ
AgentSettings で .env を読むので、行末コメントなどの解釈がサーバと食い違わないことを確かめる。
"""

from pathlib import Path

import pytest

from scripts.check_settings import main


@pytest.fixture(autouse=True)
def _isolate_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """開発者の .env や環境変数の設定を読まないようにする"""
    monkeypatch.chdir(tmp_path)
    for name in ("LLM_PROVIDER", "OPENAI_API_KEY", "GEMINI_API_KEY", "ANSWER_AGENT_MODEL_NAME"):
        monkeypatch.delenv(name, raising=False)


def _write_env(tmp_path: Path, text: str) -> None:
    (tmp_path / ".env").write_text(text, encoding="utf-8")


class TestCheckSettingsScript:
    def test_行末コメントつきの_env_でもGeminiの設定がそろっていれば成功しLLM_PROVIDERを出力する(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _write_env(
            tmp_path,
            "LLM_PROVIDER=gemini                    # 無料枠\n"
            "GEMINI_API_KEY=gemini-fake-key         # Google AI Studio のキー\n"
            "ANSWER_AGENT_MODEL_NAME=gemini-3.5-flash-lite  # 例\n",
        )

        exit_code = main()

        assert exit_code == 0
        assert capsys.readouterr().out.strip() == "gemini"

    def test_行末コメントつきの_env_でもOpenAIの既存の設定で成功する(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _write_env(
            tmp_path,
            "LLM_PROVIDER=openai                    # 既定値\n"
            "OPENAI_API_KEY=sk-fake                 # 必須\n"
            "ANSWER_AGENT_MODEL_NAME=gpt-5.4        # 必須\n",
        )

        exit_code = main()

        assert exit_code == 0
        assert capsys.readouterr().out.strip() == "openai"

    def test_引用符で囲んだ値は引用符を除いて読む(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _write_env(
            tmp_path,
            "LLM_PROVIDER='gemini'\n"
            'GEMINI_API_KEY="gemini-fake-key"\n'
            'ANSWER_AGENT_MODEL_NAME="gemini-3.5-flash-lite"   # 例\n',
        )

        exit_code = main()

        assert exit_code == 0
        assert capsys.readouterr().out.strip() == "gemini"

    def test_LLM_PROVIDERに対応するAPIキーがなければ設定方法を示して失敗する(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _write_env(
            tmp_path,
            "LLM_PROVIDER=gemini\nOPENAI_API_KEY=sk-not-used\nANSWER_AGENT_MODEL_NAME=gemini-x\n",
        )

        exit_code = main()

        assert exit_code == 1
        assert "GEMINI_API_KEY" in capsys.readouterr().out

    def test_対応していないLLM_PROVIDERは選べる値を示して失敗する(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        _write_env(tmp_path, "LLM_PROVIDER=claude\n")

        exit_code = main()

        out = capsys.readouterr().out
        assert exit_code == 1
        assert "LLM_PROVIDER" in out
        assert "'openai', 'gemini' or 'bedrock'" in out
