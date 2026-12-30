"""
test_llm_routes.py — GPT を Azure から呼ぶ設定の読み方（llm_routes.py）のテスト

環境変数の読み方と、宛先の作り方だけを見る。本物の SDK を通した送り方は
tests/contract/test_contract_llm_routes.py で確かめる。
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

import pytest

from lab_lounge import llm_routes
from lab_lounge.llm_routes import RouteSettingError


class TestWhichModels:
    def test_a_key_and_an_address_alone_change_nothing(self, monkeypatch):
        """鍵と宛先を .env に入れただけでは、切り替わらない。"""
        monkeypatch.setenv("AZURE_FOUNDRY_API_KEY", "dummy")
        monkeypatch.setenv("AZURE_FOUNDRY_OPENAI_ENDPOINT", "https://example.openai.azure.com/")

        assert llm_routes.azure_models() == ()
        assert not llm_routes.uses_azure("gpt-6.2-sol")

    def test_listed_models_change(self, monkeypatch):
        """空白、空の項目、大文字、同じ名前の繰り返しがあっても読む。"""
        monkeypatch.setenv("L2_AZURE_MODELS", " GPT-6.2-sol , ,gpt-6-luna,gpt-6.2-sol")

        assert llm_routes.azure_models() == ("gpt-6.2-sol", "gpt-6-luna")
        assert llm_routes.uses_azure("gpt-6.2-sol") and llm_routes.uses_azure("GPT-6-Luna")

    def test_the_whole_name_must_match(self, monkeypatch):
        """名前の前だけが同じモデルは、切り替えない。"""
        monkeypatch.setenv("L2_AZURE_MODELS", "gpt-5.4")

        assert llm_routes.uses_azure("gpt-5.4")
        assert not llm_routes.uses_azure("gpt-5.4-mini")


class TestKey:
    def test_a_missing_key_names_the_variable(self, monkeypatch):
        """鍵が無いか空白だけなら、どの環境変数が足りないかを言う。"""
        for value in (None, "", "  "):
            if value is not None:
                monkeypatch.setenv("AZURE_FOUNDRY_API_KEY", value)
            with pytest.raises(RouteSettingError, match="AZURE_FOUNDRY_API_KEY"):
                llm_routes.azure_key()

        monkeypatch.setenv("AZURE_FOUNDRY_API_KEY", " dummy ")
        assert llm_routes.azure_key() == "dummy"


class TestAddress:
    @pytest.mark.parametrize("value", [
        "https://example.openai.azure.com",
        "https://example.openai.azure.com/",
        " https://Example.OpenAI.Azure.com/ ",
        "example.openai.azure.com",
        "https://example.openai.azure.com/openai/v1",
        "https://example.openai.azure.com/openai/v1/",
        "https://example.openai.azure.com/openai/deployments/gpt-6.2-sol/chat/completions?api-version=2024-10-21",
    ])
    def test_any_copied_form_works(self, monkeypatch, value):
        """画面からコピーした、どの形の宛先でも同じ base_url になる。"""
        monkeypatch.setenv("AZURE_FOUNDRY_OPENAI_ENDPOINT", value)

        assert llm_routes.azure_base_url() == "https://example.openai.azure.com/openai/v1/"

    @pytest.mark.parametrize("value, expected", [
        ("https://example.services.ai.azure.com/api/projects/p", "https://example.services.ai.azure.com/openai/v1/"),
        ("https://example.cognitiveservices.azure.com/", "https://example.cognitiveservices.azure.com/openai/v1/"),
        ("http://127.0.0.1:50123", "http://127.0.0.1:50123/openai/v1/"),
        ("http://[::1]:50123/", "http://[::1]:50123/openai/v1/"),
    ])
    def test_other_hosts(self, monkeypatch, value, expected):
        """Microsoft のほかの宛先と、手元の試し（loopback）。"""
        monkeypatch.setenv("AZURE_FOUNDRY_OPENAI_ENDPOINT", value)

        assert llm_routes.azure_base_url() == expected

    @pytest.mark.parametrize("value", [
        "",
        "   ",
        "http://secret-name.openai.azure.com/",
        "https://secret-name.example.com/",
        "https://secret-name.openai.azure.com.example.com/",
        "https://openai.azure.com@secret-name.example/",
        "https://secret-name.openai.azure.com:port/",
        "https://<secret-name>.openai.azure.com/",  # 見本の <リソースの名前> を書き換え忘れた形
        "https://[secret-name",
    ])
    def test_the_key_is_not_sent_to_an_unknown_place(self, monkeypatch, value):
        """Azure の宛先でなければ使わない（鍵を知らない相手へ送らない）。文言に宛先は出さない。"""
        monkeypatch.setenv("AZURE_FOUNDRY_OPENAI_ENDPOINT", value)

        with pytest.raises(RouteSettingError) as caught:
            llm_routes.azure_base_url()

        assert "AZURE_FOUNDRY_OPENAI_ENDPOINT" in str(caught.value) and "secret-name" not in str(caught.value)


def test_the_module_does_not_load_any_sdk():
    """標準ライブラリだけを使う。点検と支出の記録も読むので、SDK が入っていない環境でも読めるようにする。"""
    tree = ast.parse(Path(llm_routes.__file__).read_text(encoding="utf-8"))
    imported = {
        name.split(".")[0]
        for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))
        for name in ([alias.name for alias in node.names] if isinstance(node, ast.Import) else [node.module or "."])
    }

    assert imported <= set(sys.stdlib_module_names)
