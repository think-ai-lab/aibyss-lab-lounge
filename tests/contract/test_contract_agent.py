"""
Agent（graph.run_graph の道具つきの道）の契約テスト

本応答は、langchain の create_agent で組み立てた Agent が作る。応答の型（<Slug>Response）は、2 通りの戦略で
強制される。どちらにするかは graph._build_agent_graph が決める（create_agent に選ばせると、langchain の版が持つ
モデルの表しだいで変わる）。

- ToolStrategy: 型を道具として tools に足し、tool_choice で必ず呼ばせる（OpenAI は "required"、Anthropic は any）
- ProviderStrategy: 型の JSON Schema を API の構造化出力に渡す（Gemini の responseJsonSchema）。道具の強制を
  受け付けない Anthropic のモデル（test_contract_model_settings.py が見る）と、GPT-6 の世代
  （test_contract_openai_google_settings.py が見る）もこちら

ここでは今の戦略と道具の一覧を、記録した要求から固定する（AGENT-05）。戦略が変わったら赤くなり、そのときに
この表を読み直す。あわせて、Agent が壊れたときにフォールバックへ流れるかを確かめる。道具が 1 つの応答に
並んだときの動かし方は、test_contract_one_voice.py が見る。
"""

from __future__ import annotations

import json
import logging

import pytest

from fake_llm import anthropic_response_schema, google_response_schema, tool_schemas
from lab_lounge import degradation, graph
from lab_lounge.characters import get_character, load_system_prompt

# L2_LLM_MODEL の既定のモデル。型を道具として渡し、Chat Completions で送る。
# WHY オクタメイドに話させる: モデルを決めていないキャラを足すと通る道だが、いまのキャラは、だれも通らない。
_CHAT = "octamaid@gpt-5.4-mini"
# 構造化の戦略。tool_choice は記録した要求に載った値。
_STRATEGY = {
    "mimi": ("provider", None),
    "chisame": ("provider", None),
    "sakura": ("provider", None),
    "octamaid": ("provider", None),
    _CHAT: ("tool", "required"),
}
# Agent の道具の一覧（L2_ENABLE_RAG=false のとき）。retrieve_memory_tool は付かない。
_AGENT_TOOLS = {"web_search_tool", "ask_character_tool"}


def _model_of(who: str) -> tuple[str, str]:
    """本応答の (provider, model) を返す。「キャラ@モデル」なら、そのキャラに、その OpenAI のモデルで話させる。"""
    slug, _, model = who.partition("@")
    char = get_character(slug)
    return ("openai", model) if model else (char.llm_provider, char.llm_model)


def _native_type_name(provider: str, sent) -> str:
    """API の構造化出力で渡した型の名前を、要求から読む。OpenAI は型の外の name に、ほかの 2 社は型の title に入る。"""
    if provider == "openai":
        return sent.body["text"]["format"]["name"]
    read = {"anthropic": anthropic_response_schema, "google": google_response_schema}[provider]
    return read(sent)["title"]


def _answer(who: str, speed: int) -> dict:
    """who の、応答の型どおりの答え。

    立ち絵の名前（pose）と、途中で話し方を替える所（changes）は、設定文に書き方があるキャラだけが書く。
    """
    answer = {"response": "こんにちは", "speed": speed}
    prompt = load_system_prompt(get_character(who.partition("@")[0]))
    optional = {"pose": "neutral", "changes": []}
    return {**answer, **{key: value for key, value in optional.items() if f'"{key}"' in prompt}}


def _run(env, who: str):
    """キャラとして run_graph を 1 回呼ぶ（_generation_node と同じ引数の形）。"""
    provider, model = _model_of(who)
    return graph.run_graph(
        "やあ", model=model, provider=provider, system_prompt="あなたはテストのキャラです。",
        character_slug=who.partition("@")[0], common=env.common,
    )


# ─── 挙動のテスト ─────────────────────────────────────────────────


@pytest.mark.parametrize("slug", list(_STRATEGY))
def test_agent_returns_structured_response_with_current_strategy(agent_env, caplog, slug):
    """構造化の応答が 1 往復で返り、戦略と道具の一覧が今の形のままである。"""
    caplog.set_level(logging.INFO, logger="lab_lounge.graph")
    provider, model = _model_of(slug)
    agent_env.llm.scene(provider, "ok", text="こんにちは")

    result = _run(agent_env, slug)

    assert json.loads(result.text) == _answer(slug, speed=100)
    # フォールバックの call_llm を通らず、structured_response から読んだこと。
    assert any("source=structured_response" in r.getMessage() for r in caplog.records), "structured_response を読んでいない"
    (sent,) = agent_env.llm.requests_for(provider, model)
    tools = set(tool_schemas(sent))
    strategy, tool_choice = _STRATEGY[slug]
    type_name = f"{slug.partition('@')[0].capitalize()}Response"
    if strategy == "tool":
        assert tools == _AGENT_TOOLS | {type_name}
        assert sent.body.get("tool_choice") == tool_choice
    else:
        assert tools == _AGENT_TOOLS
        assert "tool_choice" not in sent.body
        assert _native_type_name(provider, sent) == type_name


@pytest.mark.parametrize("slug", list(_STRATEGY))
def test_out_of_range_speed_does_not_cost_another_request(agent_env, slug):
    """speed が範囲の外の答えでも、要求は 1 回で済み、本文がそのまま使われる。

    WHY: 型が断ると、戦略によって作り直しの往復か、フォールバックの呼び直しになり、そのぶん無音が延びる。
    型に無い立ち絵の名前を書いてきたとき（オクタメイド）も同じで、その名前だけを捨てる。
    """
    provider, model = _model_of(slug)
    answer = _answer(slug, speed=210)
    written = {"pose": "作った名前", **answer}  # 型に pose があるキャラでは、answer の neutral が勝つ
    if _STRATEGY[slug][0] == "tool":
        reply = ("tool_call", {"name": f"{slug.partition('@')[0].capitalize()}Response", "args": written})
    else:
        reply = ("text", {"text": json.dumps(written, ensure_ascii=False)})
    agent_env.llm.script(model, [reply])

    result = _run(agent_env, slug)

    assert json.loads(result.text) == answer
    assert len(agent_env.llm.requests_for(provider, model)) == 1


@pytest.mark.parametrize("slug", ["mimi", _CHAT, "chisame", "sakura"])
@pytest.mark.parametrize("sent_range, used", [("week", "week"), ("yesterday", None)])
def test_search_range_goes_from_the_model_to_the_search(agent_env, monkeypatch, slug, sent_range, used):
    """3 社とも（OpenAI は 2 つの API とも）、期間の選択肢が要求に載り、LLM が選んだ期間で 1 回だけ検索して、次の往復で答える。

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


def test_openai_empty_length_falls_back(agent_env, caplog):
    """OpenAI の Chat Completions が推論で上限を使い切って本文が空なら、単一ノードのフォールバックで答える（AGENT-04、OAI-09）。

    WHY: 前にミミが使っていた gpt-5.5 は、道具の結果を受けた次の step で出力の上限まで考え続け、本文の無い length を
         返すことがあった（2026-11-20 の切り分けで 15 回中 1 回）。以前はそれを成功として返し、ターンが無音になった。
    Responses API（GPT-6 の世代）が途中で切れたときは、test_contract_openai_google_settings.py が見る。
    WHY ログも見る: 空の応答は「Agent 実行完了」の行より前に失敗にする（preflight と probe はその行を成功と数える）。
    """
    provider, model = _model_of(_CHAT)
    agent_env.llm.script(model, ["empty_length"])
    agent_env.llm.scene(provider, "ok", text="フォールバックです")

    result = _run(agent_env, _CHAT)

    assert result.text == "フォールバックです"
    messages = [r.getMessage() for r in caplog.records]
    assert any(m.startswith("Agent 実行失敗 [character=octamaid]") and "finish_reason=length" in m for m in messages)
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


@pytest.mark.parametrize("slug", ["mimi", _CHAT])
def test_openai_bad_request_falls_back_with_the_status(agent_env, slug):
    """道具の後の step の 400 も、フォールバックで答える。帯（agent_fallback）には HTTP の status だけを載せる。

    WHY 400: 型を道具で渡すモデルは、出力の上限に届くと、決められた道具の呼び出し（tool_choice="required"）を書けずに
         400 になることがある（2026-11-20 の gpt-5.5 の切り分けで 15 回中 2 回）。
    """
    provider, model = _model_of(slug)
    agent_env.llm.script(model, [("http_error", {"status": 400, "message": "fake bad request"})])
    agent_env.llm.scene(provider, "ok", text="フォールバックです")

    result = _run(agent_env, slug)

    assert result.text == "フォールバックです"
    band = degradation.snapshot()["agent_fallback"]
    assert (band["count"], band["model"], band["status"]) == (1, model, 400)


@pytest.mark.parametrize("slug", ["mimi", _CHAT, "sakura"])
def test_refusal_is_not_retried_and_gives_up_quietly(agent_env, caplog, slug):
    """拒否は同じモデルで再試行せず、本文が空の結果（degraded="refusal"）を返す。定型句への置き換えは後段。

    WHY 再試行しない: 同じ入力の拒否は、何度送っても拒否になる。待ち時間と費用だけが増える。
    出る所: OpenAI の Chat Completions は finish_reason が stop のまま message.refusal、mimi（Responses API）は
    本文の部品の refusal、sakura（Anthropic）は stop_reason=refusal。
    """
    provider, model = _model_of(slug)
    agent_env.llm.scene(provider, "refusal")

    result = _run(agent_env, slug)

    assert (result.text, result.degraded) == ("", "refusal")
    assert len(agent_env.llm.requests_for(provider, model)) == 1, "拒否を再試行している"
    assert degradation.snapshot()["refusal"]["count"] == 1
    who = slug.partition("@")[0]
    assert any(r.getMessage().startswith(f"Agent 実行失敗 [character={who}]") for r in caplog.records)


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


@pytest.mark.parametrize("slug, agent_requests", [("mimi", 1), (_CHAT, 1), ("sakura", 2)])
def test_only_the_openai_agent_does_not_retry(agent_env, monkeypatch, slug, agent_requests):
    """OpenAI の Agent の要求だけは再試行しない。ほかの提供元の Agent は L2_LLM_MAX_RETRIES のまま再試行する。

    WHY: 前にミミが使っていた gpt-5.5 は考えすぎて時間切れになると、同じ入力の再試行でも同じく考え続ける。再試行は待ちを
         延ばすだけなので、OpenAI の Agent だけ 0 にした（最悪の待ちが約 85 秒から約 45 秒へ）。
    数え方: Agent の要求は tools を持ち、フォールバックの要求は持たない。
    """
    monkeypatch.setenv("L2_LLM_MAX_RETRIES", "1")
    provider, model = _model_of(slug)
    agent_env.llm.scene(provider, "http_error", status=500, message="fake server error")

    _run(agent_env, slug)

    sent = agent_env.llm.requests_for(provider, model)
    assert len([r for r in sent if r.body.get("tools")]) == agent_requests
