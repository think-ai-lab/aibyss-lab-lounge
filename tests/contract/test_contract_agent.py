"""
Agent（graph.run_graph の道具つきの道）の契約テスト

本応答は、langchain の create_agent で組み立てた Agent が作る。応答の型（<Slug>Response）は、プロバイダに
よって 2 通りの戦略で強制される。

- ToolStrategy: 型を道具として tools に足し、tool_choice で必ず呼ばせる（OpenAI は "required"、Anthropic は any）。
  L2 が bind_tools 済みのモデルを渡すので、create_agent はモデルの対応を確かめられず、こちらを選ぶ
- ProviderStrategy: 型の JSON Schema を API の構造化出力に渡す（Gemini の responseJsonSchema）。
  Gemini は bind_tools せずに渡すので、create_agent がこちらを選ぶ

ここでは今の戦略と道具の一覧を、記録した要求から固定する（AGENT-05）。langchain を上げて戦略が変わったら
赤くなり、そのときにこの表を読み直す。あわせて、Agent が壊れたときにフォールバックへ流れるかを確かめる。
"""

from __future__ import annotations

import json
import logging

import pytest

from fake_llm import tool_schemas
from lab_lounge import degradation, graph
from lab_lounge.characters import get_character

# 今の 4 人の、構造化の戦略。tool_choice は記録した要求に載った値。
_STRATEGY = {
    "mimi": ("tool", "required"),
    "chisame": ("provider", None),
    "sakura": ("tool", {"type": "any"}),
    "octamaid": ("tool", "required"),
}
# Agent の道具の一覧（L2_ENABLE_RAG=false のとき）。retrieve_memory_tool は付かない。
_AGENT_TOOLS = {"web_search_tool", "ask_character_tool"}


def _model_of(slug: str) -> tuple[str, str]:
    """キャラの本応答の (provider, model) を返す。model が空のキャラは L2_LLM_MODEL の既定を使う。"""
    char = get_character(slug)
    return char.llm_provider, char.llm_model or "gpt-5.4-mini"


def _run(env, slug: str):
    """キャラとして run_graph を 1 回呼ぶ（_generation_node と同じ引数の形）。"""
    provider, model = _model_of(slug)
    return graph.run_graph(
        "やあ", model=model, provider=provider, system_prompt="あなたはテストのキャラです。",
        character_slug=slug, common=env.common,
    )


# ─── 挙動のテスト ─────────────────────────────────────────────────


@pytest.mark.parametrize("slug", list(_STRATEGY))
def test_agent_returns_structured_response_with_current_strategy(agent_env, caplog, slug):
    """構造化の応答が 1 往復で返り、戦略と道具の一覧が今の形のままである。"""
    caplog.set_level(logging.INFO, logger="lab_lounge.graph")
    provider, model = _model_of(slug)
    agent_env.llm.scene(provider, "ok", text="こんにちは")

    result = _run(agent_env, slug)

    assert json.loads(result.text) == {"response": "こんにちは", "speed": 100, "pose": "neutral"}
    # フォールバックの call_llm を通らず、structured_response から読んだこと。
    assert any("source=structured_response" in r.getMessage() for r in caplog.records), "structured_response を読んでいない"
    (sent,) = agent_env.llm.requests_for(provider, model)
    tools = set(tool_schemas(sent))
    strategy, tool_choice = _STRATEGY[slug]
    type_name = f"{slug.capitalize()}Response"
    if strategy == "tool":
        assert tools == _AGENT_TOOLS | {type_name}
        assert sent.body.get("tool_choice") == tool_choice
    else:
        assert tools == _AGENT_TOOLS
        config = sent.body["generationConfig"]
        assert config["responseMimeType"] == "application/json"
        assert config["responseJsonSchema"]["title"] == type_name


@pytest.mark.parametrize("slug", ["mimi", "chisame", "sakura"])
@pytest.mark.parametrize("sent_range, used", [("week", "week"), ("yesterday", None)])
def test_search_range_goes_from_the_model_to_the_search(agent_env, monkeypatch, slug, sent_range, used):
    """3 社とも、期間の選択肢が要求に載り、LLM が選んだ期間で 1 回だけ検索して、次の往復で答える。

    WHY 知らない値も流す: 引数の誤りとして LLM へ突き返すと、呼び直しの往復（数秒の無音）が増える。
    """
    searches: list[tuple[str, str | None]] = []

    def fake_search(query, *, time_range):
        searches.append((query, time_range))
        return "検索の結果"

    monkeypatch.setattr("lab_lounge.mcp_servers.web_search.web_search", fake_search)
    provider, model = _model_of(slug)
    agent_env.llm.script(model, [("tool_call", {"name": "web_search_tool", "args": {"query": "新しいモデル", "time_range": sent_range}})])
    agent_env.llm.scene(provider, "ok", text="見つけました")

    result = _run(agent_env, slug)

    assert json.loads(result.text)["response"] == "見つけました"
    first, second = agent_env.llm.requests_for(provider, model)  # 道具を呼ぶ往復と、答える往復の 2 回だけ
    assert searches == [("新しいモデル", used)]
    assert "検索の結果" in json.dumps(second.body, ensure_ascii=False)
    schema = tool_schemas(first)["web_search_tool"]
    offered = schema["properties"]["time_range"]
    choices = offered.get("enum") or offered["anyOf"][0]["enum"]  # Gemini は anyOf を使わず nullable にする
    assert choices == ["day", "week", "month", "year"]
    assert schema["required"] == ["query"]


def test_google_empty_reply_falls_back(agent_env, caplog):
    """Gemini が上限切れで本文なしなら、構造化の読み取りに失敗し、単一ノードのフォールバックで答える。

    WHY 挙動のテスト: ProviderStrategy は空の本文を JSON として読めず例外にするので、今もフォールバックへ流れる。
    OpenAI（ToolStrategy）では同じ場面で黙って空の応答になる（下の方針のテスト）。
    """
    provider, model = _model_of("chisame")
    agent_env.llm.script(model, ["max_tokens_no_text"])
    agent_env.llm.scene(provider, "ok", text="フォールバックです")

    result = _run(agent_env, "chisame")

    assert result.text == "フォールバックです"
    fallback = agent_env.llm.requests_for(provider, model)[-1]
    assert "tools" not in fallback.body, "フォールバックの要求に道具が載っている"


# ─── 方針のテスト ─────────────────────────────────────────────────


@pytest.mark.parametrize("slug, banned", [
    pytest.param(
        "mimi", lambda body: body.get("parallel_tool_calls") is False,
        marks=pytest.mark.xfail(raises=AssertionError, reason="AGENT-01: bind_tools の parallel_tool_calls=False を create_agent が bind し直して消す。create_agent に渡した後も残る形で付ける"),
        id="openai",
    ),
    pytest.param(
        "sakura", lambda body: (body.get("tool_choice") or {}).get("disable_parallel_tool_use") is True,
        marks=pytest.mark.xfail(raises=AssertionError, reason="AGENT-01, CL-08: tool_choice の disable_parallel_tool_use が create_agent の bind し直しで消える。消えない形で付ける"),
        id="anthropic",
    ),
])
def test_parallel_tool_calls_are_disabled_on_the_wire(agent_env, slug, banned):
    """並列の道具の呼び出しの禁止が、実際に送る要求に載っている。

    WHY: 同じ応答で ask_character を 2 回並べて呼ぶと、2 人の協働先が同時に話しだす（以前に配信で起きた）。
         コードは bind_tools で禁止しているが、要求に載らなければ効かない。
    """
    provider, model = _model_of(slug)

    _run(agent_env, slug)

    sent = agent_env.llm.requests_for(provider, model)[0]
    assert banned(sent.body), {k: sent.body.get(k) for k in ("parallel_tool_calls", "tool_choice")}


def test_openai_empty_length_falls_back(agent_env, caplog):
    """OpenAI が推論で上限を使い切って本文が空なら、単一ノードのフォールバックで答える（AGENT-04、OAI-09）。

    WHY: mimi（gpt-5.5）は道具の結果を受けた次の step で出力の上限まで考え続け、本文の無い length を返すことがある
         （2026-11-20 の切り分けで 15 回中 1 回）。以前はそれを成功として返し、ターンが無音になった。
    WHY ログも見る: 空の応答は「Agent 実行完了」の行より前に失敗にする（preflight と probe はその行を成功と数える）。
    """
    provider, model = _model_of("mimi")
    agent_env.llm.script(model, ["empty_length"])
    agent_env.llm.scene(provider, "ok", text="フォールバックです")

    result = _run(agent_env, "mimi")

    assert result.text == "フォールバックです"
    messages = [r.getMessage() for r in caplog.records]
    assert any(m.startswith("Agent 実行失敗 [character=mimi]") and "finish_reason=length" in m for m in messages)
    assert not any(m.startswith("Agent 実行完了 ") for m in messages)
    assert degradation.snapshot()["agent_fallback"]["model"] == model


def test_agent_build_failure_falls_back(agent_env, monkeypatch):
    """Agent の組み立てで例外が出ても、単一ノードのフォールバックで答える（AGENT-03）。

    WHY 組み立てを壊す: SDK の更新で、コンストラクタの引数の検証が厳しくなると、ここで例外になる。
         以前は例外がターンの外へ抜け、キャラが黙った。
    """
    provider, model = _model_of("mimi")
    agent_env.llm.scene(provider, "ok", text="フォールバックです")

    def broken(*_args, **_kwargs):
        raise ValueError("契約テスト: 組み立ての失敗")

    monkeypatch.setattr(graph, "_get_llm_for_agent", broken)

    result = _run(agent_env, "mimi")

    assert result.text == "フォールバックです"


def test_openai_bad_request_falls_back_with_the_status(agent_env):
    """道具の後の step の 400 も、フォールバックで答える。帯（agent_fallback）には HTTP の status だけを載せる。

    WHY 400: mimi は出力の上限に届くと、決められた道具の呼び出し（tool_choice="required"）を書けずに 400 になる
         ことがある（2026-11-20 の切り分けで 15 回中 2 回）。
    """
    provider, model = _model_of("mimi")
    agent_env.llm.script(model, [("http_error", {"status": 400, "message": "fake bad request"})])
    agent_env.llm.scene(provider, "ok", text="フォールバックです")

    result = _run(agent_env, "mimi")

    assert result.text == "フォールバックです"
    band = degradation.snapshot()["agent_fallback"]
    assert (band["count"], band["model"], band["status"]) == (1, model, 400)


@pytest.mark.parametrize("slug", ["mimi", "sakura"])
def test_refusal_is_not_retried_and_gives_up_quietly(agent_env, caplog, slug):
    """拒否は同じモデルで再試行せず、本文が空の結果（degraded="refusal"）を返す。定型句への置き換えは後段。

    WHY 再試行しない: 同じ入力の拒否は、何度送っても拒否になる。待ち時間と費用だけが増える。
    mimi（OpenAI）は finish_reason が stop のまま message.refusal に、sakura（Anthropic）は stop_reason=refusal に出る。
    """
    provider, model = _model_of(slug)
    agent_env.llm.scene(provider, "refusal")

    result = _run(agent_env, slug)

    assert (result.text, result.degraded) == ("", "refusal")
    assert len(agent_env.llm.requests_for(provider, model)) == 1, "拒否を再試行している"
    assert degradation.snapshot()["refusal"]["count"] == 1
    assert any(r.getMessage().startswith(f"Agent 実行失敗 [character={slug}]") for r in caplog.records)


def test_gemini_safety_falls_back_once_then_gives_up(agent_env):
    """Gemini の SAFETY は構造化の読み取りで例外になり、フォールバックで初めて拒否と分かる。そこで諦める。"""
    provider, model = _model_of("chisame")
    agent_env.llm.scene(provider, "safety")

    result = _run(agent_env, "chisame")

    assert (result.text, result.degraded, result.finish_reason) == ("", "refusal", "SAFETY")
    assert len(agent_env.llm.requests_for(provider, model)) == 2  # Agent の 1 回とフォールバックの 1 回


def test_fallback_failure_gives_up_without_raising(agent_env):
    """Agent もフォールバックも失敗したら、例外を出さずに本文が空の結果（degraded="agent_fallback"）を返す。

    WHY: 以前はフォールバックの例外が run_loop の「Pipeline 失敗」まで抜け、ターンが無音のまま消えた。
         課金切れや無効な鍵では、Agent とフォールバックが同じ理由で必ず続けて失敗する。
    """
    provider, model = _model_of("mimi")
    agent_env.llm.scene(provider, "http_error", status=401, message="fake invalid key")

    result = _run(agent_env, "mimi")

    assert (result.text, result.degraded) == ("", "agent_fallback")
    assert degradation.snapshot()["agent_fallback"]["status"] == 401


def test_agent_success_recovers_the_band(agent_env):
    """Agent が答えたら、agent_fallback の帯を回復（count 0）で消す。"""
    sent: list[dict] = []
    degradation.configure(lambda _event_type, payload: sent.append(payload))
    provider, model = _model_of("mimi")
    agent_env.llm.script(model, [("http_error", {"status": 500, "message": "fake server error"})])
    agent_env.llm.scene(provider, "ok", text="こんにちは")

    _run(agent_env, "mimi")
    _run(agent_env, "mimi")

    assert [(p["kind"], p["count"]) for p in sent] == [("agent_fallback", 1), ("agent_fallback", 0)]


@pytest.mark.parametrize("slug, agent_requests", [("mimi", 1), ("sakura", 2)])
def test_only_the_openai_agent_does_not_retry(agent_env, monkeypatch, slug, agent_requests):
    """OpenAI の Agent の要求だけは再試行しない。ほかの提供元の Agent は L2_LLM_MAX_RETRIES のまま再試行する。

    WHY: mimi（gpt-5.5）は考えすぎて時間切れになると、同じ入力の再試行でも同じく考え続ける。再試行は待ちを
         延ばすだけなので、OpenAI の Agent だけ 0 にした（最悪の待ちが約 85 秒から約 45 秒へ）。
    数え方: Agent の要求は tools を持ち、フォールバックの要求は持たない。
    """
    monkeypatch.setenv("L2_LLM_MAX_RETRIES", "1")
    provider, model = _model_of(slug)
    agent_env.llm.scene(provider, "http_error", status=500, message="fake server error")

    _run(agent_env, slug)

    sent = agent_env.llm.requests_for(provider, model)
    assert len([r for r in sent if r.body.get("tools")]) == agent_requests
