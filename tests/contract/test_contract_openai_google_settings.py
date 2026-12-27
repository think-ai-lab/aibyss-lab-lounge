"""
モデルごとの設定の表（llm.get_model_settings）の、OpenAI と Gemini の行の契約テスト

GPT-6 と Gemini 4 の世代は、考える量を書かないと長く考え、道具を受け付ける道や、受け付ける値もモデルごとに違う。
L2 は表で送る中身を決めるので、characters.py のモデル名を書き換えるだけで替えられる。ここでは本物の SDK と LangChain を、
公式の規則で拒む偽の LLM サーバへ向けて、次を確かめる（Anthropic の行は test_contract_model_settings.py）。

- 道具つきの Agent: 道具の往復をはさんで答えまで通る。考えた跡が、次の要求へそのまま入る
- 道具なしの呼び出し（フォールバックと導入セリフの call_llm、つなぎ、判定の router）: 考える量を送る
- Responses API の終わり方: 途中で切れた答えを声にせず、断られた要求を送り直さない
- 表にないモデルには、今までどおりの中身だけを送る

表の中身は、実装の表を読まずにここへ書き写している。実装の表を書き換えたら、ここも赤くなる。
"""

from __future__ import annotations

import json
import logging
import warnings

import pytest

from fake_llm import google_thinking_level, tool_schemas
from lab_lounge import graph
from lab_lounge.filler import _call_filler_llm
from lab_lounge.llm import call_llm, get_model_settings
from lab_lounge.router import _call_router_llm

# モデル → 送るはずの考える量。Gemini の 3 つは、どれも temperature を無視するモデルなので、送らない。
_OPENAI = {"gpt-6.3-astra": "low", "gpt-6.2-sol": "low", "gpt-6.1-terra": "low", "gpt-6-luna": "none"}
_GEMINI = {"gemini-4-neon": "LOW", "gemini-helium": "LOW", "gemini-3.5-flash-lite": "MINIMAL"}
_PROMPT = "あなたはテストのキャラです。"


def _output_limits(effort: str) -> list[int]:
    """call_llm、つなぎ、router の順の、出力の上限。少しでも考えるモデルは、つなぎにだけ考える分を足す。"""
    return [4096, 150 + (1024 if effort.lower() == "low" else 0), 20]


@pytest.fixture
def searches(monkeypatch) -> list[str]:
    """検索の道具の本体を、呼ばれた問いを記録するだけのものに差し替える。戻り値は記録の list。"""
    asked: list[str] = []

    def fake_search(query, *, time_range=None):
        asked.append(query)
        return "検索の結果"

    monkeypatch.setattr("lab_lounge.mcp_servers.web_search.web_search", fake_search)
    return asked


def _run_with_one_search(env, provider: str, model: str, slug: str) -> list:
    """本応答のターンを 1 回流す。1 往復めは考えた跡つきで検索を呼び、2 往復めで答える。戻り値は 2 つの要求。"""
    env.llm.script(model, [("thinking_tool_call", {"name": "web_search_tool", "args": {"query": "新しいモデル"}})])
    env.llm.scene(provider, "ok", text="見つけました")

    with warnings.catch_warnings():
        warnings.simplefilter("error")  # 部品が「この値は送らない」と知らせる警告も、ここでは失敗にする
        result = graph.run_graph(
            "調べて", model=model, provider=provider, system_prompt=_PROMPT, character_slug=slug, common=env.common,
        )

    assert json.loads(result.text)["response"] == "見つけました"
    requests = env.llm.requests_for(provider, model)
    assert len(requests) == 2, "道具を呼ぶ往復と、答える往復の 2 回ではない（フォールバックへ流れた）"
    return requests


# ─── OpenAI ───────────────────────────────────────────────────────


@pytest.mark.parametrize("model", list(_OPENAI))
def test_gpt_6_agent_uses_the_responses_api(agent_env, searches, model):
    """道具つきの Agent は Responses API で呼び、考える量を付け、OpenAI の側に会話を残さない。

    答えの型は API の構造化出力で渡し、道具を強制しない。WHY: 強制すると、答えを終えられないことがある（llm.py の表）。
    """
    requests = _run_with_one_search(agent_env, "openai", model, "mimi")

    assert searches == ["新しいモデル"]
    for request in requests:
        body = request.body
        assert request.route.endswith("/responses")
        assert body["store"] is False
        assert body["reasoning"] == {"effort": _OPENAI[model]}
        assert body["max_output_tokens"] == 4096
        assert body["text"]["format"]["name"] == "MimiResponse"
        assert set(tool_schemas(request)) == {"web_search_tool", "ask_character_tool"}
        assert "tool_choice" not in body
        assert not {"temperature", "reasoning_effort", "previous_response_id"} & set(body)


@pytest.mark.parametrize("model", list(_OPENAI))
def test_gpt_6_gets_its_reasoning_back_after_a_tool(agent_env, searches, model):
    """道具の後の要求に、考えた跡が暗号のまま、道具の呼び出しと結果の前に入る。

    WHY: 会話を OpenAI の側に残さないので、考えの続きは、こちらが積み直した分だけが頼りになる。
    """
    _, second = _run_with_one_search(agent_env, "openai", model, "mimi")

    added = [item for item in second.body["input"] if item.get("type") not in (None, "message")]
    assert [item["type"] for item in added] == ["reasoning", "function_call", "function_call_output"]
    assert added[0]["encrypted_content"] == "fake-encrypted"
    assert "検索の結果" in json.dumps(added[2], ensure_ascii=False)


@pytest.mark.parametrize("model", list(_OPENAI))
def test_gpt_6_single_calls_send_the_effort(fake_llm, monkeypatch, model):
    """道具なしの call_llm、つなぎ、router にも考える量を送る。環境変数の値より、表の値を使う。"""
    monkeypatch.setenv("L2_LLM_REASONING_EFFORT", "minimal")  # GPT-6 の世代は受け付けない値
    fake_llm.scene("openai", "ok", text="やあ")

    assert call_llm("やあ", model=model, provider="openai", system_prompt=_PROMPT).text == "やあ"
    assert _call_filler_llm(model, "独り言を 1 文で。", "やあ") == "やあ"
    assert _call_router_llm(model, "宛先を判定してください。", "やあ") == "やあ"

    sent = fake_llm.requests_for("openai", model)
    assert [r.body["max_completion_tokens"] for r in sent] == _output_limits(_OPENAI[model])
    for request in sent:
        assert request.route.endswith("/chat/completions")
        assert request.body["reasoning_effort"] == _OPENAI[model]
        assert "temperature" not in request.body


_CUT = [
    pytest.param([{"type": "reasoning", "id": "rs_1", "summary": [], "encrypted_content": "fake"}], id="only-thinking"),
    pytest.param([{
        "type": "message", "id": "msg_1", "role": "assistant", "status": "incomplete",
        "content": [{"type": "output_text", "text": '{"response": "本文の途中で切れ', "annotations": []}],
    }], id="half-text"),
    pytest.param([{
        "type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "web_search_tool",
        "arguments": '{"query": "引数の途中で切れ', "status": "incomplete",
    }], id="half-tool-call"),
]


@pytest.mark.parametrize("output", _CUT)
def test_gpt_6_reply_cut_by_the_limit_goes_to_the_fallback(agent_env, caplog, output):
    """出力の上限で切れた応答は、途中まで本文があっても声にせず、フォールバックの答えを使う。

    WHY: Responses API は、切れた応答でも、終わった理由の欄に状態の名前（incomplete）しか入れない。
    """
    caplog.set_level(logging.INFO, logger="lab_lounge.graph")
    agent_env.llm.script("gpt-6.2-sol", [("responses_cut", {"output": output})])
    agent_env.llm.scene("openai", "ok", text="フォールバックです")

    result = graph.run_graph(
        "やあ", model="gpt-6.2-sol", provider="openai", system_prompt=_PROMPT, character_slug="mimi", common=agent_env.common,
    )

    assert result.text == "フォールバックです"
    agent_request, fallback = agent_env.llm.requests_for("openai", "gpt-6.2-sol")
    assert agent_request.route.endswith("/responses") and "tools" not in fallback.body
    messages = [r.getMessage() for r in caplog.records]
    assert any("finish=length" in m for m in messages), "ステップの記録に、切れたことが出ていない"
    assert not any(m.startswith("Agent 実行完了 ") for m in messages)


def test_gpt_6_refusal_is_not_sent_again(agent_env):
    """断られた応答は拒否として扱い、同じモデルへ送り直さない。"""
    agent_env.llm.scene("openai", "refusal")

    result = graph.run_graph(
        "やあ", model="gpt-6.2-sol", provider="openai", system_prompt=_PROMPT, character_slug="mimi", common=agent_env.common,
    )

    assert result.degraded == "refusal"
    assert len(agent_env.llm.requests_for("openai", "gpt-6.2-sol")) == 1


# ─── Gemini ───────────────────────────────────────────────────────


@pytest.mark.parametrize("model", list(_GEMINI))
def test_gemini_agent_sends_the_level_and_no_temperature(agent_env, searches, model):
    """道具つきの Agent は、考える量を付け、temperature を書かない。考えた跡の署名は、次の要求へ戻る。"""
    first, second = _run_with_one_search(agent_env, "google", model, "chisame")

    assert searches == ["新しいモデル"]
    for request in (first, second):
        config = request.body["generationConfig"]
        assert "temperature" not in config
        assert google_thinking_level(request) == _GEMINI[model]
        assert config["maxOutputTokens"] == 4096
        assert config["responseJsonSchema"]["title"] == "ChisameResponse"
        assert set(tool_schemas(request)) == {"web_search_tool", "ask_character_tool"}
    parts = [part for content in second.body["contents"] for part in content["parts"]]
    (call,) = [part for part in parts if "functionCall" in part]
    assert call["thoughtSignature"] == "ZmFrZQ=="


@pytest.mark.parametrize("model", list(_GEMINI))
def test_gemini_single_calls_send_the_level(fake_llm, model):
    """道具なしの call_llm、つなぎ、router にも、考える量を送り、temperature は書かない。"""
    fake_llm.scene("google", "ok", text="やあ")

    assert call_llm("やあ", model=model, provider="google", system_prompt=_PROMPT).text == "やあ"
    assert _call_filler_llm(model, "独り言を 1 文で。", "やあ") == "やあ"
    assert _call_router_llm(model, "宛先を判定してください。", "やあ") == "やあ"

    sent = fake_llm.requests_for("google", model)
    assert [r.body["generationConfig"]["maxOutputTokens"] for r in sent] == _output_limits(_GEMINI[model])
    for request in sent:
        assert "temperature" not in request.body["generationConfig"]
        assert google_thinking_level(request) == _GEMINI[model]


# ─── 表にないモデル ───────────────────────────────────────────────


def test_models_outside_the_table_keep_the_old_requests(fake_llm):
    """表にないモデルの設定は空で、つなぎと router の要求にも、考える量は付かない。

    送る中身の全体は test_contract_digests.py の golden が見る。つなぎには golden が無いので、ここで鍵を数え上げる。
    """
    for model in ("gpt-5.5", "gpt-5.4-nano", "gpt-6", "gpt-6.2-sol-x"):
        assert get_model_settings(model).openai_agent_options() == {}, model
    for model in ("gemini-3.1-pro-preview", "gemini-3.1-flash-lite", "models/gemini-helium"):
        assert get_model_settings(model).google_options() == {"temperature": 1.0}, model

    _call_filler_llm("gpt-5.4-nano", "独り言を 1 文で。", "やあ")
    _call_filler_llm("gemini-3.1-flash-lite", "独り言を 1 文で。", "やあ")
    _call_router_llm("gpt-5.4-nano", "宛先を判定してください。", "やあ")
    _call_router_llm("gemini-3.1-flash-lite", "宛先を判定してください。", "やあ")

    openai, google = fake_llm.requests_for("openai"), fake_llm.requests_for("google")
    assert [set(r.body) for r in openai] == [{"model", "messages", "max_completion_tokens"}] * 2
    assert [r.body["generationConfig"] for r in google] == [{"maxOutputTokens": 150}, {"maxOutputTokens": 20}]


def test_call_llm_prefers_what_the_caller_passes_to_gemini(fake_llm):
    """呼び出し元が同じ項目を渡したら、表の値で上書きしない。"""
    call_llm("やあ", model="gemini-helium", provider="google", thinking_level="high")

    (sent,) = fake_llm.requests_for("google")
    assert google_thinking_level(sent) == "HIGH"
