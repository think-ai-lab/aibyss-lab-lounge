"""
call_llm（LangChain の 3 社の adapter）の契約テスト

``call_llm`` は、Agent が失敗したときのフォールバックと、ask_character の導入セリフが使う単発の呼び出し。
ChatOpenAI、ChatAnthropic、ChatGoogleGenerativeAI を組み立てて 1 回 invoke し、本文とトークン数を
LLMResult に詰める。例外は呼び出し元へ抜ける（router / filler と違って None に変えない）。

ここでは本物の LangChain と SDK を偽の LLM サーバへ向け、応答の本文とトークン数が LLMResult に
届くことを固定する。adapter の更新で content の形（文字列 / ブロックのリスト）や usage_metadata の
読み方が変わると赤くなる。
"""

from __future__ import annotations

import pytest

from lab_lounge.llm import call_llm

# 今のキャラの filler_model（導入セリフで使う）に合わせる。
_MODELS = {
    "openai": "gpt-5.4-mini",
    "anthropic": "claude-haiku-4-5",
    "google": "gemini-3.1-flash-lite",
}


@pytest.mark.parametrize("provider", list(_MODELS))
def test_normal_reply_reaches_llm_result(fake_llm, provider):
    """正常な応答の本文とトークン数が、LLMResult に届く。

    WHY トークン数も見る: 導入セリフとフォールバックの課金は、ここの数字でしかログに出ない。
    0 に落ちても動作は変わらないので、テストで見ないと気づけない。
    """
    fake_llm.scene(provider, "ok", text="こんにちは")

    result = call_llm("やあ", model=_MODELS[provider], provider=provider, system_prompt="あなたはミミです。")

    assert result.text == "こんにちは"
    assert (result.input_tokens, result.output_tokens) == (12, 3)
    (sent,) = fake_llm.requests_for(provider)
    assert sent.model == _MODELS[provider]


def test_anthropic_thinking_and_text_returns_only_the_text(fake_llm):
    """thinking と本文のブロックが並ぶ応答でも、本文だけを返す（CL-03）。

    WHY: ChatAnthropic はブロックが 2 つ以上あると content をリストのまま返す。以前の実装は str() で
         リストの表記（[{'type': 'thinking', ...}]）を本文にしたので、TTS が考えの中身ごと読み上げた。
    """
    fake_llm.scene("anthropic", "thinking_first", text="こんにちは")

    result = call_llm("やあ", model=_MODELS["anthropic"], provider="anthropic", system_prompt="あなたはさくらです。")

    assert result.text == "こんにちは"


@pytest.mark.parametrize("provider, expected", [("anthropic", "end_turn"), ("openai", "stop"), ("google", "STOP")])
def test_finish_reason_is_the_api_value(fake_llm, provider, expected):
    """finish_reason は API が返した綴りのまま届く。

    WHY: langchain-anthropic は stop_reason にだけ入れる。以前は finish_reason しか読まず、Anthropic は
         上限で切れても常に "stop" だったので、呼び出し元（preflight の単一ノードの点検など）が切れた応答を見分けられなかった。
    """
    fake_llm.scene(provider, "ok", text="こんにちは")

    result = call_llm("やあ", model=_MODELS[provider], provider=provider)

    assert result.finish_reason == expected


def test_anthropic_max_tokens_without_text_is_empty_with_the_reason(fake_llm):
    """thinking だけで上限に達したら、本文は空文字、finish_reason は max_tokens（例外にはしない）。"""
    fake_llm.scene("anthropic", "thinking_only_max_tokens")

    result = call_llm("やあ", model=_MODELS["anthropic"], provider="anthropic")

    assert (result.text, result.finish_reason) == ("", "max_tokens")


def test_openai_empty_length_is_empty_with_the_reason(fake_llm):
    fake_llm.scene("openai", "empty_length")

    result = call_llm("やあ", model=_MODELS["openai"], provider="openai")

    assert (result.text, result.finish_reason) == ("", "length")


def test_openai_refusal_is_empty_with_refusal_as_the_reason(fake_llm):
    """OpenAI の拒否（finish_reason は stop のまま、message.refusal に拒否の文）は、finish_reason を refusal にする。

    WHY: Agent のフォールバックがこれを受けたとき、本文の無い普通の応答と拒否を見分け、拒否を同じモデルで
         再試行しないため（graph._after_agent_failure）。拒否の文面は本文にしない。
    """
    fake_llm.scene("openai", "refusal")

    result = call_llm("やあ", model=_MODELS["openai"], provider="openai")

    assert (result.text, result.finish_reason) == ("", "refusal")


def test_google_max_tokens_without_text_is_empty_with_the_reason(fake_llm):
    fake_llm.scene("google", "max_tokens_no_text")

    result = call_llm("やあ", model=_MODELS["google"], provider="google")

    assert (result.text, result.finish_reason) == ("", "MAX_TOKENS")
