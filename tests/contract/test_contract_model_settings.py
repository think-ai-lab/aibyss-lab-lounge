"""
モデルごとの設定の表（llm.get_model_settings）の契約テスト

Anthropic の新しい世代のモデルは、考えない設定の形と、道具の強制（tool_choice の any）を受け付けるかがモデルごとに
違い、合わない形は 400 で拒まれる。L2 は表で送る中身を決めるので、characters.py のモデル名を
書き換えるだけで替えられる。ここでは本物の SDK と LangChain を、実 API と同じ規則で拒む偽の LLM サーバへ向けて、
次を確かめる。

- 3 つのモデル × 表を読む所（Agent、協働先の Agent、call_llm、filler、router）で、要求が通り、表のとおりの本文を送る
- 考えた跡（thinking のブロック）が先頭にある応答を読める。Agent の次の要求に、署名ごとそのまま送り返す
- 型に合わないまま終わった応答（schema_enforcement_failed）を捨て、フォールバックで答える
- 断られた応答は、型の渡し方がどちらでも、同じモデルへ送り直さない
- 表にないモデルには何も足さない（送る中身の全体は test_contract_digests.py の golden が見る）

表の中身は、実装の表を読まずにここへ書き写している。実装の表を書き換えたら、ここも赤くなる。
"""

from __future__ import annotations

import json
import logging

import pytest

from fake_llm import tool_schemas
from lab_lounge import degradation, graph
from lab_lounge.characters import get_all_characters
from lab_lounge.filler import _call_filler_llm
from lab_lounge.llm import ModelSettings, call_llm, get_model_settings
from lab_lounge.mcp_servers.ask_character import _run_collaboration_agent
from lab_lounge.router import _call_router_llm

# モデル → (送るはずの thinking。None なら鍵ごと無い, Agent の型の渡し方)。
_EXPECTED = {
    "claude-sonnet-5-5": ({"type": "between_tools"}, "provider"),
    "claude-haiku-5-5": ({"type": "disabled"}, "tool"),
    "claude-sonnet-5-6": (None, "provider"),
}
_MODELS = list(_EXPECTED)
# つなぎの言葉の出力の上限が、ふだん（150）と違うモデル。考えるのを切れないので、考える分を足す。
_FILLER_MAX_TOKENS = {"claude-sonnet-5-6": 150 + 1024}
# 今のキャラが使うモデルのうち、設定の表にあるもの。表にあるモデルへ替えると送る中身が変わるので、ここへも書き写す。
_CURRENT_IN_TABLE = {
    "mimi": {"gpt-6.2-sol"}, "chisame": {"gemini-helium", "gemini-3.5-flash-lite"}, "sakura": {"claude-sonnet-5-6"},
    "octamaid": {"gpt-6-luna"}, "aruka": {"claude-sonnet-5-6"},
}
# Agent を流すキャラ。モデルは引数で渡すので、登録のモデルは使わない。
_SLUG = "sakura"
_PROMPT = "あなたはテストのキャラです。"


def _run_agent_turn(env, model: str):
    """そのモデルで、本応答のターンの Agent を 1 回流す。"""
    return graph.run_graph(
        "やあ", model=model, provider="anthropic", system_prompt=_PROMPT, character_slug=_SLUG, common=env.common,
    )


def _run_collab(env, model: str) -> str:
    """そのモデルで、協働先の Agent を 1 回流す。"""
    return _run_collaboration_agent(
        question="どう思う？", model=model, provider="anthropic", combined_prompt=_PROMPT,
        character_slug=_SLUG, common=env.common,
    )


def _assert_settings(body: dict, model: str) -> None:
    """要求の本文の、考える量と考えない設定が表のとおりで、temperature が無いことを確かめる。"""
    thinking, _ = _EXPECTED[model]
    assert body["output_config"]["effort"] == "low"
    assert body.get("thinking") == thinking
    assert ("thinking" in body) is (thinking is not None)
    assert "temperature" not in body


@pytest.fixture
def memory_tool(monkeypatch) -> list[str]:
    """Agent の道具を、呼ばれた引数を記録するだけの 1 つに差し替える。戻り値は記録の list。

    WHY: 本物の web_search_tool は外へ検索に行き、ask_character_tool は別の Agent を立てる。
    """
    from langchain_core.tools import tool

    calls: list[str] = []

    @tool
    def recall_tool(query: str) -> str:
        """テスト用の、記憶を引く道具。"""
        calls.append(query)
        return "道具の答え"

    monkeypatch.setattr(graph, "_load_mcp_tools", lambda **_kwargs: [recall_tool])
    return calls


# ─── 送る中身 ─────────────────────────────────────────────────────


@pytest.mark.parametrize("model", _MODELS)
def test_agent_sends_the_table_and_gets_a_structured_reply(agent_env, caplog, model):
    """Agent の要求が 1 回で通り、型の渡し方も表のとおりになる。"""
    caplog.set_level(logging.INFO, logger="lab_lounge.graph")
    agent_env.llm.scene("anthropic", "ok", text="こんにちは")

    result = _run_agent_turn(agent_env, model)

    assert json.loads(result.text) == {"response": "こんにちは", "speed": 100, "pose": "neutral", "changes": []}
    (sent,) = agent_env.llm.requests_for("anthropic", model)  # 1 回だけ = フォールバックへ流れていない
    _assert_settings(sent.body, model)
    assert sent.body["max_tokens"] == 4096
    if _EXPECTED[model][1] == "provider":
        assert sent.body["output_config"]["format"]["schema"]["title"] == "SakuraResponse"
        assert "SakuraResponse" not in tool_schemas(sent)
        assert "tool_choice" not in sent.body
    else:
        assert "format" not in sent.body["output_config"]
        assert "SakuraResponse" in tool_schemas(sent)
        assert sent.body["tool_choice"] == {"type": "any"}
    messages = [r.getMessage() for r in caplog.records]
    assert any("Agent 構築完了" in m and "structured_output=SakuraResponse" in m for m in messages)
    assert any("source=structured_response" in m for m in messages)


@pytest.mark.parametrize("model", _MODELS)
def test_collaboration_agent_sends_the_table(agent_env, model):
    """協働先の Agent も同じ設定で通る。道具の強制（tool_choice）は付かない。"""
    agent_env.llm.scene("anthropic", "ok", text="協働先の答え")

    assert _run_collab(agent_env, model) == "協働先の答え"

    (sent,) = agent_env.llm.requests_for("anthropic", model)
    _assert_settings(sent.body, model)
    assert sent.body["max_tokens"] == 4096
    assert set(tool_schemas(sent)) == {"web_search_tool"}, "Agent でなく単発の呼び出しになっている"
    assert "tool_choice" not in sent.body


@pytest.mark.parametrize("model", _MODELS)
def test_single_calls_send_the_table(fake_llm, model):
    """call_llm、filler、router の要求が通る。考える分を出力の上限に足すのは、Sonnet 5.6 の filler だけ。"""
    fake_llm.scene("anthropic", "ok", text="Mimi")

    assert call_llm("やあ", model=model, provider="anthropic", system_prompt=_PROMPT).text == "Mimi"
    assert _call_filler_llm(model, "独り言を 1 文で。", "やあ") == "Mimi"
    assert _call_router_llm(model, "宛先を判定してください。", "やあ") == "mimi"

    sent = fake_llm.requests_for("anthropic", model)
    assert [r.body["max_tokens"] for r in sent] == [4096, _FILLER_MAX_TOKENS.get(model, 150), 20]
    for request in sent:
        _assert_settings(request.body, model)


def test_call_llm_prefers_what_the_caller_passes(fake_llm):
    """呼び出し元が同じ項目を渡したら、表の値で上書きしない。"""
    call_llm("やあ", model="claude-haiku-5-5", provider="anthropic",
             output_config={"effort": "high"}, thinking={"type": "adaptive"})

    (sent,) = fake_llm.requests_for("anthropic")
    assert sent.body["output_config"] == {"effort": "high"}
    assert sent.body["thinking"] == {"type": "adaptive"}


def test_models_outside_the_table_get_no_settings():
    """表にないモデルの設定は空。名前は完全一致で引く。今のキャラで、表にあるモデルを使うのは、書き写した人だけ。"""
    in_table = {}
    for char in get_all_characters():
        used = {m for m in (char.llm_model, char.filler_model) if get_model_settings(m) != ModelSettings()}
        if used:
            in_table[char.slug] = used
    assert in_table == _CURRENT_IN_TABLE
    for model in ("claude-haiku-4-5", "claude-opus-5-5", "claude-sonnet-5", "claude-sonnet-5-5-x"):
        settings = get_model_settings(model)
        assert settings == ModelSettings(), model
        assert settings.request_options() == {}, model
        assert not settings.native_structured_output, model
        assert settings.extra_output_tokens == 0, model


# ─── 考えた跡 ─────────────────────────────────────────────────────


@pytest.mark.parametrize("model", _MODELS)
def test_replies_that_start_with_thinking_are_read(agent_env, model):
    """考えた跡が先頭にある応答から、5 つの所のどれでも本文だけを取り出す。"""
    agent_env.llm.scene("anthropic", "thinking_ok", text="Mimi", thinking="考えています")

    assert json.loads(_run_agent_turn(agent_env, model).text)["response"] == "Mimi"
    assert _run_collab(agent_env, model) == "Mimi"
    assert call_llm("やあ", model=model, provider="anthropic").text == "Mimi"
    assert _call_filler_llm(model, "独り言を 1 文で。", "やあ") == "Mimi"
    assert _call_router_llm(model, "宛先を判定してください。", "やあ") == "mimi"
    assert len(agent_env.llm.requests_for("anthropic", model)) == 5, "フォールバックへ流れた所がある"


@pytest.mark.parametrize("thinking", ["", "考えています"], ids=["omitted", "with-text"])
@pytest.mark.parametrize("model", _MODELS)
def test_agent_sends_thinking_back_unchanged_after_a_tool(agent_env, memory_tool, model, thinking):
    """道具の後の要求に、考えた跡が署名ごとそのまま入り、設定も 1 回目と同じである。

    WHY: 道具を呼んだ応答の考えた跡を落としたり書き換えたりすると、実 API は次の要求を拒むか、考えの続きを失う。
    文が空の形も見る: 新しい世代のモデルは、既定では文を伏せて署名だけを返す。
    """
    agent_env.llm.script(model, [("thinking_tool_call", {
        "name": "recall_tool", "args": {"query": "前の話"}, "thinking": thinking, "signature": "sig-1",
    })])
    agent_env.llm.scene("anthropic", "ok", text="まとめ")

    result = _run_agent_turn(agent_env, model)

    assert json.loads(result.text)["response"] == "まとめ"
    assert memory_tool == ["前の話"]
    first, second = agent_env.llm.requests_for("anthropic", model)
    _assert_settings(first.body, model)
    _assert_settings(second.body, model)
    (assistant,) = [m for m in second.body["messages"] if m["role"] == "assistant"]
    assert assistant["content"][0] == {"type": "thinking", "thinking": thinking, "signature": "sig-1"}
    assert [b["type"] for b in assistant["content"]] == ["thinking", "tool_use"]


# ─── 断られた応答と、型に合わないまま終わった応答 ─────────────────


@pytest.mark.parametrize("model", _MODELS)
def test_refusal_is_not_sent_again(agent_env, model):
    """断られた応答は拒否として扱い、同じモデルへ送り直さない。

    WHY: 型を API の構造化出力で渡すモデルでは、型の読み取りの失敗が先に立つと、拒否だと分からずに送り直してしまう。
    """
    agent_env.llm.scene("anthropic", "refusal")

    result = _run_agent_turn(agent_env, model)

    assert (result.text, result.degraded) == ("", "refusal")
    assert len(agent_env.llm.requests_for("anthropic", model)) == 1


@pytest.mark.parametrize("params", [
    pytest.param({}, id="empty"),
    pytest.param({"text": '{"response": "途中で切れた本'}, id="cut-json"),
    pytest.param({"text": '{"response": "途中で切れた本文"}'}, id="readable-json"),
    pytest.param({"tool": ("recall_tool", {"query": "途中"})}, id="tool-call-left"),
    pytest.param({"text": "途中で切れた本文", "tool": ("recall_tool", {"query": "途中"})}, id="text-and-tool-call"),
])
def test_schema_enforcement_failure_is_discarded_and_answered_by_the_fallback(agent_env, memory_tool, caplog, params):
    """型に合わないまま終わった応答は、本文を読まず、道具も動かさずに捨てて、フォールバックの答えを声にする。

    WHY: 公式の説明は「応答を捨てる。中の道具の呼び出しも動かさない。送り直す」。フォールバック（道具なしの
         call_llm を 1 回）が、その送り直しに当たる。
    """
    model = "claude-sonnet-5-6"
    agent_env.llm.script(model, [("schema_enforcement_failed", params)])
    agent_env.llm.scene("anthropic", "ok", text="フォールバックです")

    result = _run_agent_turn(agent_env, model)

    assert result.text == "フォールバックです"
    assert memory_tool == [], "捨てるはずの応答の道具を動かした"
    agent_request, fallback = agent_env.llm.requests_for("anthropic", model)
    assert agent_request.body.get("tools") and "tools" not in fallback.body
    assert degradation.snapshot()["agent_fallback"]["model"] == model
    messages = [r.getMessage() for r in caplog.records]
    assert any(m.startswith(f"Agent 実行失敗 [character={_SLUG}]") for m in messages)
