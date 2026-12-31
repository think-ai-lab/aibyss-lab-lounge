"""
test_fault_injection.py — 故障注入（run_loop --inject-invalid-key）のテスト

一番怖いのは、本番と dev の取り違え。次のことを固定する:
  - dev のプロファイルと dev のストリームの両方が揃っているときだけ受け付ける。本番の環境では、
    1 つも差し替えずに拒否する
  - 差し替えるのはプロセスの中の環境変数だけ。.env などのファイルは開かない
  - 差し替える値は鍵の形ではない
  - 選んだ提供元の鍵だけを差し替える
"""

import builtins
import io
import logging
import os
from pathlib import Path

import pytest

from lab_lounge import fault_injection
from lab_lounge.fault_injection import (
    INVALID_KEY_VALUE,
    PROVIDER_KEY_ENV,
    FaultInjectionRefused,
    inject_invalid_key,
)

# dev のプロファイルと dev のストリームの環境（run_dev.ps1 が .env.dev から作る値）
_DEV = {"REDIS_STREAM_KEY": "aibyss:events-dev", "L2_C2_URL": "http://127.0.0.1:8101"}
# 本物の鍵のつもりの値。差し替わらなかったこと、ログに出ないことを確かめるための目印
_KEYS = {
    "OPENAI_API_KEY": "REAL-OPENAI-MARK",
    "ANTHROPIC_API_KEY": "REAL-ANTHROPIC-MARK",
    "GOOGLE_API_KEY": "REAL-GOOGLE-MARK",
    "GEMINI_API_KEY": "REAL-GEMINI-MARK",
    "TAVILY_API_KEY": "REAL-TAVILY-MARK",
    "AZURE_FOUNDRY_API_KEY": "REAL-AZURE-MARK",
}


def _env(**overrides) -> dict[str, str]:
    """dev の環境と本物の鍵を並べた辞書を作る。値が None のものは外す（未設定にする）。"""
    env = {**_DEV, **_KEYS, **overrides}
    return {name: value for name, value in env.items() if value is not None}


class TestRefusal:
    """dev のプロファイルと dev のストリームのどちらかでも崩れていれば、1 つも差し替えずに拒否する。"""

    @pytest.mark.parametrize("overrides", [
        {"REDIS_STREAM_KEY": "aibyss:events"},        # 本番のストリーム
        {"REDIS_STREAM_KEY": None},                   # 未設定。bus は未設定を本番と読む
        {"REDIS_STREAM_KEY": ""},                     # 空。C2 にも HUD にも届かない
        {"REDIS_STREAM_KEY": "aibyss:events-test"},   # dev の名前ではない
        {"REDIS_STREAM_KEY": " aibyss:events-dev"},   # 前後に空白（厳密に比べる）
        {"L2_C2_URL": "http://127.0.0.1:8100"},       # 本番の C2
        {"L2_C2_URL": None},                          # 未設定。既定は本番の 8100
        {"L2_C2_URL": ""},
        {"L2_C2_URL": "http://127.0.0.1"},            # port がない
        {"L2_C2_URL": "http://127.0.0.1:abc"},        # 崩れた URL
        {"REDIS_STREAM_KEY": "aibyss:events", "L2_C2_URL": "http://127.0.0.1:8100"},  # 本番そのもの
    ], ids=[
        "prod-stream", "stream-unset", "stream-empty", "other-stream", "padded-stream",
        "prod-c2", "c2-unset", "c2-empty", "c2-without-port", "c2-malformed", "prod-everything",
    ])
    @pytest.mark.parametrize("provider", sorted(PROVIDER_KEY_ENV))
    def test_anything_but_a_dev_environment_is_refused_and_nothing_is_replaced(self, provider, overrides):
        env = _env(**overrides)
        before = dict(env)
        with pytest.raises(FaultInjectionRefused):
            inject_invalid_key(provider, env=env)
        assert env == before

    def test_refusal_names_the_reason_without_echoing_the_values(self):
        """拒否の文面には、設定の値（C2 の URL など）を出さない。"""
        env = _env(L2_C2_URL="http://secret-host.example:8100")
        with pytest.raises(FaultInjectionRefused) as caught:
            inject_invalid_key("openai", env=env)
        assert "L2_C2_URL" in str(caught.value)
        assert "secret-host" not in str(caught.value)

    def test_production_process_environment_is_refused(self, monkeypatch):
        """env を渡さない呼び方（本番の run_loop）で、本当の os.environ を使って拒否する。"""
        monkeypatch.setenv("REDIS_STREAM_KEY", "aibyss:events")
        monkeypatch.delenv("L2_C2_URL", raising=False)
        monkeypatch.setenv("OPENAI_API_KEY", "REAL-OPENAI-MARK")
        with pytest.raises(FaultInjectionRefused):
            inject_invalid_key("openai")
        assert os.environ["OPENAI_API_KEY"] == "REAL-OPENAI-MARK"

    def test_unknown_provider_is_refused_before_anything_else(self):
        env = _env()
        before = dict(env)
        with pytest.raises(ValueError):
            inject_invalid_key("tavily", env=env)
        assert env == before


class TestReplacement:
    @pytest.mark.parametrize("provider,names", [
        # Azure の鍵も一緒に。GPT を Azure から呼ぶ設定でも、失敗を起こせるように
        ("openai", ["OPENAI_API_KEY", "AZURE_FOUNDRY_API_KEY"]),
        ("anthropic", ["ANTHROPIC_API_KEY"]),
        # SDK がどちらを先に読むかに依らず無効にするため、両方を差し替える
        ("google", ["GOOGLE_API_KEY", "GEMINI_API_KEY"]),
    ])
    def test_only_the_chosen_providers_keys_are_replaced(self, provider, names):
        env = _env()
        replaced = inject_invalid_key(provider, env=env)
        assert replaced == names
        for name, original in _KEYS.items():
            assert env[name] == (INVALID_KEY_VALUE if name in names else original)
        for name, value in _DEV.items():
            assert env[name] == value  # 接続先などほかの設定は触らない

    def test_a_missing_key_is_set_to_the_invalid_value_too(self):
        """鍵が元々なくても、「無効な鍵」の失敗を再現する（鍵なしの別の失敗にならないように）。"""
        env = _env(OPENAI_API_KEY=None)
        inject_invalid_key("openai", env=env)
        assert env["OPENAI_API_KEY"] == INVALID_KEY_VALUE

    def test_default_target_is_the_process_environment(self, monkeypatch):
        for name, value in {**_DEV, **_KEYS}.items():
            monkeypatch.setenv(name, value)
        inject_invalid_key("anthropic")
        assert os.environ["ANTHROPIC_API_KEY"] == INVALID_KEY_VALUE
        assert os.environ["OPENAI_API_KEY"] == "REAL-OPENAI-MARK"

    def test_the_replacement_value_is_not_shaped_like_a_key(self):
        """鍵の形（sk-、sk-ant-、AIza など）にならない値。万一ログや貼り付けに出ても、鍵に見えない。"""
        from lab_lounge import preflight

        value = INVALID_KEY_VALUE
        assert not value.startswith(("sk-", "sk-ant-", "AIza", "tvly-", "pa-", "lsv2_", "eyJ", "ghp_"))
        assert all(not pattern.search(value) for pattern in preflight._SECRET_PATTERNS)
        assert value.isascii() and value.isprintable() and " " not in value
        assert len(value) < 40
        assert value not in _KEYS.values()


class TestSafety:
    def test_no_file_is_opened(self, monkeypatch):
        """.env を含め、ファイルは開かない（鍵を読んで書き戻す実装にならないための固定）。"""

        def boom(*_args, **_kwargs):
            raise AssertionError("ファイルを開こうとした")

        monkeypatch.setattr(builtins, "open", boom)
        monkeypatch.setattr(io, "open", boom)
        monkeypatch.setattr(Path, "open", boom)
        monkeypatch.setattr(Path, "read_text", boom)
        monkeypatch.setattr("dotenv.load_dotenv", boom)
        monkeypatch.setattr("dotenv.dotenv_values", boom)
        logging.disable(logging.CRITICAL)  # ログのハンドラがファイルを開く経路に、このテストを巻き込まない
        try:
            env = _env()
            inject_invalid_key("openai", env=env)
            with pytest.raises(FaultInjectionRefused):
                inject_invalid_key("openai", env=_env(REDIS_STREAM_KEY="aibyss:events"))
        finally:
            logging.disable(logging.NOTSET)
        assert env["OPENAI_API_KEY"] == INVALID_KEY_VALUE

    def test_module_has_no_way_to_read_or_write_files(self):
        """実行時の確かめ（上）に加えて、書き方でも固定する。"""
        source = Path(fault_injection.__file__).read_text(encoding="utf-8")
        for word in ("dotenv", "open(", "read_text", "write_text", "subprocess"):
            assert word not in source, word

    def test_warning_is_logged_without_any_key_value(self, caplog):
        with caplog.at_level(logging.WARNING, logger="lab_lounge.fault_injection"):
            inject_invalid_key("google", env=_env())
        warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
        assert len(warnings) == 1
        message = warnings[0].getMessage()
        assert "故障注入" in message and "google" in message
        assert "GOOGLE_API_KEY" in message and "GEMINI_API_KEY" in message
        assert "MARK" not in message  # 本物の鍵の値は読まず、出さない

    def test_nothing_is_logged_when_refused(self, caplog):
        with caplog.at_level(logging.WARNING, logger="lab_lounge.fault_injection"):
            with pytest.raises(FaultInjectionRefused):
                inject_invalid_key("openai", env=_env(REDIS_STREAM_KEY="aibyss:events"))
        assert [r for r in caplog.records if "差し替え" in r.getMessage()] == []

    def test_preflight_does_not_carry_it(self):
        """点検は配信前の合格に使うもの。故障を入れた実行を合格にしないよう、点検には載せない。"""
        from lab_lounge import preflight

        assert "fault_injection" not in Path(preflight.__file__).read_text(encoding="utf-8")


class TestRunLoopFlag:
    """run_loop の --inject-invalid-key。ループの前に差し替え、拒否なら起動しない（終了コード 2）。"""

    @pytest.fixture()
    def spy(self, monkeypatch):
        """run_loop 本体を、呼ばれた時点の環境を記録する偽物に替える。"""
        from lab_lounge import run_loop as run_loop_mod

        seen: dict = {"calls": 0}

        def fake_run_loop(**kwargs):
            seen["calls"] += 1
            seen["openai"] = os.environ.get("OPENAI_API_KEY")
            seen["anthropic"] = os.environ.get("ANTHROPIC_API_KEY")

        monkeypatch.setattr(run_loop_mod, "run_loop", fake_run_loop)
        return seen

    @staticmethod
    def _set_env(monkeypatch, **overrides) -> None:
        for name, value in _env(**overrides).items():
            monkeypatch.setenv(name, value)
        for name, value in overrides.items():
            if value is None:
                monkeypatch.delenv(name, raising=False)

    def test_dev_environment_replaces_the_key_before_the_loop_starts(self, monkeypatch, spy):
        from lab_lounge import run_loop as run_loop_mod

        self._set_env(monkeypatch)
        run_loop_mod.main(["--inject-invalid-key", "openai", "--max-turns", "1"])
        assert spy["calls"] == 1
        assert spy["openai"] == INVALID_KEY_VALUE
        assert spy["anthropic"] == "REAL-ANTHROPIC-MARK"

    def test_production_environment_is_refused_with_exit_code_2_and_the_loop_never_starts(self, monkeypatch, spy, capsys):
        from lab_lounge import run_loop as run_loop_mod

        self._set_env(monkeypatch, REDIS_STREAM_KEY="aibyss:events", L2_C2_URL="http://127.0.0.1:8100")
        with pytest.raises(SystemExit) as caught:
            run_loop_mod.main(["--inject-invalid-key", "openai"])
        assert caught.value.code == 2
        assert spy["calls"] == 0
        assert os.environ["OPENAI_API_KEY"] == "REAL-OPENAI-MARK"
        assert "REAL-OPENAI-MARK" not in capsys.readouterr().err

    def test_unset_stream_is_refused_too(self, monkeypatch, spy):
        """REDIS_STREAM_KEY を書き忘れた環境（bus は本番と読む）。"""
        from lab_lounge import run_loop as run_loop_mod

        self._set_env(monkeypatch, REDIS_STREAM_KEY=None)
        with pytest.raises(SystemExit) as caught:
            run_loop_mod.main(["--inject-invalid-key", "anthropic"])
        assert caught.value.code == 2 and spy["calls"] == 0

    def test_unknown_provider_is_a_usage_error(self, monkeypatch, spy):
        from lab_lounge import run_loop as run_loop_mod

        self._set_env(monkeypatch)
        with pytest.raises(SystemExit) as caught:
            run_loop_mod.main(["--inject-invalid-key", "tavily"])
        assert caught.value.code == 2 and spy["calls"] == 0

    def test_without_the_flag_nothing_is_touched(self, monkeypatch, spy):
        from lab_lounge import run_loop as run_loop_mod

        self._set_env(monkeypatch, REDIS_STREAM_KEY="aibyss:events")  # 本番の環境でも、フラグなしなら今までどおり
        run_loop_mod.main(["--max-turns", "1"])
        assert spy["calls"] == 1
        assert spy["openai"] == "REAL-OPENAI-MARK" and spy["anthropic"] == "REAL-ANTHROPIC-MARK"
