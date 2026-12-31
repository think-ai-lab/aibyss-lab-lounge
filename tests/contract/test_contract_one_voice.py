"""
声を出す道具を 1 つずつ動かす決まり（agent_middleware）の契約テスト

LLM は、1 つの応答に道具の呼び出しを並べることがある。create_agent はそれを別々のスレッドで同時に動かすので、
「ほかのキャラに聞く」が 2 つ並ぶと、導入のセリフも 2 人の答えも重なって鳴る。ここでは本物の LangChain と SDK を
偽の LLM サーバへ向けて、話し手の全員（3 社のモデル、応答の型の 2 通りの渡し方）で次を確かめる。

- 並んだら、最初の 1 人にだけ聞く。2 人めに聞くのは、1 人めの答えを読んだ LLM がもう一度呼んだとき
- 見送った呼び出しにも結果が付く（組になっていない要求は、3 社とも拒む）
- 見送りは、1 ターンに聞ける回数に数えない
- 「聞く」と答えが同じ応答に並んでも落ちない
- 声を出さない検索は、同時に動く

WHY モデルへの要求で禁じない: agent_middleware.py の頭に書いてある。
WHY 眠る秒数で順番を作らない: 遅い機械で結果が変わる。順番は「LLM への要求が何回めのときか」で見る。
"""

from __future__ import annotations

import json
import logging
import threading

import pytest

from fake_llm import STRUCTURED_REPLY
from lab_lounge import graph
from lab_lounge.agent_middleware import SOUNDING_TOOLS, WAIT_YOUR_TURN
from lab_lounge.characters import get_all_characters, get_character
from lab_lounge.mcp_servers.ask_character import set_ask_character_context, wait_bg_tts_complete

_SPEAKERS = [char.slug for char in get_all_characters() if char.speaks]
# 応答の型を道具として渡すモデル（L2_LLM_MODEL の既定）で話す人。「聞く」と答えを、同じ応答に並べられる。
# いまのキャラは、だれもこのモデルで話さないので、オクタメイドに話させる。
_ANSWER_WITH_A_TOOL = "octamaid@gpt-5.4-mini"


def _model_of(who: str) -> tuple[str, str]:
    """本応答の (provider, model) を返す。「キャラ@モデル」なら、そのキャラに、その OpenAI のモデルで話させる。"""
    slug, _, model = who.partition("@")
    char = get_character(slug)
    return ("openai", model) if model else (char.llm_provider, char.llm_model)


def _partners(who: str) -> tuple[str, str]:
    """話し手が聞く相手を 2 人選ぶ（登録の順で、本人のほかの先頭の 2 人）。"""
    first, second, *_ = [other for other in _SPEAKERS if other != who.partition("@")[0]]
    return first, second


def _ask(partner: str) -> tuple[str, dict]:
    """「聞く」道具の呼び出し 1 つ（偽の LLM サーバの台本の形）。"""
    return "ask_character_tool", {"character_slug": partner, "question": "どう思う？"}


def _run(env, who: str) -> str:
    """話し手として run_graph を 1 回呼び、答えの本文を返す。"""
    provider, model = _model_of(who)
    result = graph.run_graph(
        "2 人に聞いて", model=model, provider=provider, system_prompt="あなたはテストのキャラです。",
        character_slug=who.partition("@")[0], common=env.common,
    )
    return json.loads(result.text)["response"]


def _calls_and_results(provider: str, body: dict) -> tuple[list[str], list[str]]:
    """要求に積まれた、道具の呼び出しと結果の印を取り出す。Gemini は id を送らないので、道具の名前で見る。"""
    calls: list[str] = []
    results: list[str] = []
    if provider == "openai" and "input" in body:  # Responses API
        for item in body["input"]:
            if item.get("type") == "function_call":
                calls.append(item["call_id"])
            elif item.get("type") == "function_call_output":
                results.append(item["call_id"])
        return calls, results
    if provider == "openai":
        for message in body["messages"]:
            calls += [call["id"] for call in message.get("tool_calls") or []]
            if message["role"] == "tool":
                results.append(message["tool_call_id"])
        return calls, results
    blocks = (
        [part for content in body["contents"] for part in content["parts"]] if provider == "google"
        else [b for message in body["messages"] if isinstance(message["content"], list) for b in message["content"]]
    )
    for block in blocks:
        if block.get("type") == "tool_use":
            calls.append(block["id"])
        elif block.get("type") == "tool_result":
            results.append(block["tool_use_id"])
        elif "functionCall" in block:
            calls.append(block["functionCall"]["name"])
        elif "functionResponse" in block:
            results.append(block["functionResponse"]["name"])
    return calls, results


def _lined_up_logs(caplog) -> list[str]:
    """「同じ応答に並びました」のログの行を返す。"""
    return [r.getMessage() for r in caplog.records if "同じ応答に並びました" in r.getMessage()]


@pytest.fixture
def asked(agent_env, monkeypatch) -> list[tuple[str, int]]:
    """「聞く」の本体を、(相手, そのときまでに LLM へ届いた要求の数) を記録するだけのものに替える。

    導入のセリフも協働先も動かないので、LLM へ届くのは話し手の本応答の要求だけになる。
    """
    calls: list[tuple[str, int]] = []

    def fake_ask(character_slug: str, question: str) -> str:
        calls.append((character_slug, len(agent_env.llm.requests)))
        return f"{character_slug}の答え"

    monkeypatch.setattr("lab_lounge.mcp_servers.ask_character.ask_character", fake_ask)
    return calls


@pytest.mark.parametrize("slug", [*_SPEAKERS, _ANSWER_WITH_A_TOOL])
def test_second_partner_is_asked_after_the_first_answer_is_read(agent_env, asked, caplog, slug):
    """2 つ並んだら 1 人めにだけ聞き、その答えを読んだ後の、次の応答で 2 人めに聞く。"""
    caplog.set_level(logging.INFO, logger="lab_lounge.agent_middleware")
    first, second = _partners(slug)
    provider, model = _model_of(slug)
    agent_env.llm.script(model, [
        ("tool_calls", {"calls": [_ask(first), _ask(second)]}),
        ("tool_calls", {"calls": [_ask(second)]}),
    ])
    agent_env.llm.scene(provider, "ok", text="まとめ")

    assert _run(agent_env, slug) == "まとめ"

    assert asked == [(first, 1), (second, 2)]
    _, after_first, last = agent_env.llm.requests_for(provider, model)
    # 見送った呼び出しにも結果が付き、1 人めの答えと一緒に届く。
    calls, results = _calls_and_results(provider, after_first.body)
    assert len(calls) == 2 and sorted(calls) == sorted(results)
    sent = json.dumps(after_first.body, ensure_ascii=False)
    assert f"{first}の答え" in sent and sent.count(WAIT_YOUR_TURN) == 1
    assert f"{second}の答え" in json.dumps(last.body, ensure_ascii=False)
    # 並んだ応答の分だけ、道具の名前が 1 行残る（どれくらい起きるかを、後で数えるため）。
    (line,) = _lined_up_logs(caplog)
    assert line.count("ask_character_tool") == 2


def test_only_the_first_of_many_asks_runs(agent_env, asked):
    """3 つ並んでも、同じ相手が 2 回入っていても、動くのは最初の 1 つだけ。"""
    first, second = _partners(_ANSWER_WITH_A_TOOL)
    provider, model = _model_of(_ANSWER_WITH_A_TOOL)
    agent_env.llm.script(model, [("tool_calls", {"calls": [_ask(first), _ask(second), _ask(first)]})])

    _run(agent_env, _ANSWER_WITH_A_TOOL)

    assert asked == [(first, 1)]
    calls, results = _calls_and_results(provider, agent_env.llm.requests_for(provider, model)[-1].body)
    assert len(calls) == 3 and sorted(calls) == sorted(results)


@pytest.mark.parametrize("who", [*_SPEAKERS, _ANSWER_WITH_A_TOOL])
def test_voices_are_queued_one_person_at_a_time(agent_env, monkeypatch, who):
    """本物の「聞く」を通すと、声は 導入 → 1 人めの答え → 導入 → 2 人めの答え の順で、交ざらずに列へ入る。

    1 ターンに聞けるのは 2 回まで。見送りも数えると、2 人めに聞けずに終わる。
    """
    slug = who.partition("@")[0]
    first, second = _partners(who)
    provider, model = _model_of(who)
    heard: list[str] = []

    def fake_synthesize(_text, *, speaker, on_chunk_ready, kind, **_kwargs):
        for number in (1, 2):
            on_chunk_ready(f"{speaker}-{kind}-{number}", "", number == 2, speaker)

    monkeypatch.setenv("L2_USE_REAL_TTS", "true")
    monkeypatch.setattr("lab_lounge.tts.synthesize", fake_synthesize)
    set_ask_character_context(
        caller_slug=slug, common=agent_env.common, on_tts_chunk=lambda name, *_: heard.append(name),
    )
    # 導入のセリフ（つなぎのモデル。空なら gpt-5.4-mini）が本応答と同じモデルになる話し手では、その要求にも
    # 同じ台本が答えるので、間に挟む。
    intro_model = get_character(slug).filler_model or "gpt-5.4-mini"
    intro = [("text", {"text": "導入"})] if intro_model == model else []
    agent_env.llm.script(model, [
        ("tool_calls", {"calls": [_ask(first), _ask(second)]}), *intro,
        ("tool_calls", {"calls": [_ask(second)]}), *intro,
    ])
    for name in ("anthropic", "google", "openai"):
        agent_env.llm.scene(name, "ok", text="答え")

    assert _run(agent_env, who) == "答え"
    wait_bg_tts_complete(agent_env.common["session_id"])  # 2 人めの声は、裏で作っている

    order = [f"{slug}-intro", f"{first}-target", f"{slug}-intro", f"{second}-target"]
    assert heard == [f"{name}-{number}" for name in order for number in (1, 2)]


@pytest.mark.parametrize("order", ["ask-reply", "reply-ask", "ask-ask-reply"])
def test_ask_next_to_the_reply_does_not_break_the_turn(agent_env, asked, order):
    """「聞く」と答えが同じ応答に並んだら、最初の 1 人に聞き、その答えでターンを終える。フォールバックへ落ちない。

    WHY: 答えの道具の結果が先に積まれるので、最後の発言は LLM の応答ではなくなる。最後の発言だけを見ていると、
         ここで例外になり、道具なしの答え直しになる。
    """
    first, second = _partners(_ANSWER_WITH_A_TOOL)
    provider, model = _model_of(_ANSWER_WITH_A_TOOL)
    partners = iter((first, second))
    calls = [
        (STRUCTURED_REPLY, {"text": "早い答え"}) if part == "reply" else _ask(next(partners))
        for part in order.split("-")
    ]
    agent_env.llm.script(model, [("tool_calls", {"calls": calls})])

    assert _run(agent_env, _ANSWER_WITH_A_TOOL) == "早い答え"

    assert asked == [(first, 1)]
    assert len(agent_env.llm.requests_for(provider, model)) == 1


@pytest.mark.parametrize("slug", [*_SPEAKERS, _ANSWER_WITH_A_TOOL])
def test_searches_still_run_at_the_same_time(agent_env, asked, monkeypatch, slug):
    """声を出さない検索は、2 つ並んだら同時に動く。「聞く」と並んでも変わらない。

    WHY 待ち合わせで見る: 1 つずつ動くようになると、先の検索が相手を待ちきれずに例外を出し、答えが変わる。
    """
    both_running = threading.Barrier(2, timeout=20)
    searched: list[str] = []

    def fake_search(query, *, time_range):
        both_running.wait()
        searched.append(query)
        return "検索の結果"

    monkeypatch.setattr("lab_lounge.mcp_servers.web_search.web_search", fake_search)
    first, second = _partners(slug)
    provider, model = _model_of(slug)
    agent_env.llm.script(model, [("tool_calls", {"calls": [
        ("web_search_tool", {"query": "深海"}), _ask(first), ("web_search_tool", {"query": "海溝"}), _ask(second),
    ]})])
    agent_env.llm.scene(provider, "ok", text="まとめ")

    assert _run(agent_env, slug) == "まとめ"

    assert sorted(searched) == ["海溝", "深海"]
    assert asked == [(first, 1)]


def test_a_single_call_is_not_logged(agent_env, asked, caplog):
    """「聞く」が 1 つだけの、ふつうのターンでは、並んだことのログを出さない。"""
    caplog.set_level(logging.INFO, logger="lab_lounge.agent_middleware")
    first, _ = _partners("mimi")
    agent_env.llm.script(_model_of("mimi")[1], [("tool_calls", {"calls": [_ask(first)]})])

    _run(agent_env, "mimi")

    assert asked == [(first, 1)]
    assert _lined_up_logs(caplog) == []


@pytest.mark.parametrize("slug", _SPEAKERS)
def test_sounding_tools_are_the_names_the_agent_really_has(agent_env, slug):
    """声を出す道具の名前が、話し手の道具の一覧に本当にある。

    WHY: 道具の名前だけを変えると、決まりが当たらなくなり、声がまた重なる。どこも失敗しないので、ここで見張る。
    """
    assert SOUNDING_TOOLS <= {tool.name for tool in graph._load_mcp_tools(character_slug=slug)}
