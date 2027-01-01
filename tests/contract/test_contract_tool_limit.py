"""
道具を呼べる回数の決まり（agent_middleware.limit_tool_calls）の契約テスト

検索や記憶が使えないと、モデルが何度も呼び直し、その間キャラが黙る。本物の LangChain と SDK を偽の LLM サーバへ
向けて、話し手の全員（3 社のモデル、応答の型の 2 通りの渡し方）と聞かれた側で、次を確かめる。

- 道具が動くのは 1 回の返事で 3 回まで。断りの文を読んだ後もまだ呼ぶなら、単一ノードのフォールバックが答える
- 断られて答えるモデル、3 回で足りるモデルは、そのまま Agent の道で終わる
- 見送った「聞く」と、過去の会話の分は、回数に数えない
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from lab_lounge import agent_middleware, graph
from lab_lounge.agent_middleware import MAX_TOOL_CALLS, TOOL_LIMIT_REPLY
from lab_lounge.mcp_servers import ask_character as collab
from test_contract_one_voice import _ANSWER_WITH_A_TOOL, _SPEAKERS, _ask, _model_of, _partners, _run

_SEARCH = ("web_search_tool", {"query": "深海"})


@pytest.fixture
def searched(agent_env, monkeypatch) -> list[str]:
    """検索の本体を、呼ばれた回数を残して失敗の文を返すだけのものに替える（外へは出ない）。"""
    from lab_lounge.mcp_servers import web_search

    calls: list[str] = []

    def fake_search(query, *, time_range):
        calls.append(query)
        return web_search.SEARCH_FAILED_TEXT

    monkeypatch.setattr(web_search, "web_search", fake_search)
    return calls


def _requests(agent_env, who: str):
    provider, model = _model_of(who)
    return agent_env.llm.requests_for(provider, model)


def _script(agent_env, who: str, replies: list[list], *, then: str) -> None:
    """道具を呼ぶ応答を順に返し、その後は then の本文で答える台本を置く。"""
    provider, model = _model_of(who)
    agent_env.llm.script(model, [("tool_calls", {"calls": calls}) for calls in replies])
    agent_env.llm.scene(provider, "ok", text=then)


@pytest.mark.parametrize("who", [*_SPEAKERS, _ANSWER_WITH_A_TOOL])
def test_a_model_that_keeps_calling_is_answered_without_tools(agent_env, searched, caplog, who):
    """本体は 3 回、Agent の LLM は 5 回で止まり、その後の道具なしの 1 回の答えが使われる。"""
    caplog.set_level(logging.INFO)
    _script(agent_env, who, [[_SEARCH]] * (MAX_TOOL_CALLS + 2), then="道具なしの答え")

    provider, model = _model_of(who)
    result = graph.run_graph(
        "調べて", model=model, provider=provider, system_prompt="あなたはテストのキャラです。",
        character_slug=who.partition("@")[0], common=agent_env.common,
    )

    assert result.text == "道具なしの答え"  # 道具なしの答えには、応答の型が無い
    assert len(searched) == MAX_TOOL_CALLS
    requests = _requests(agent_env, who)
    assert len(requests) == MAX_TOOL_CALLS + 3
    assert TOOL_LIMIT_REPLY in json.dumps(requests[-2].body, ensure_ascii=False)
    assert "web_search_tool" not in json.dumps(requests[-1].body, ensure_ascii=False)
    # 例外が ToolNode に握られて道具の結果に化けず、_run_agent まで届いている
    assert f"道具を {MAX_TOOL_CALLS} 回までと知らせた後も" in caplog.text
    # 道具の名前と、何回めの呼び出しかだけの行が、断った 1 回と、例外にした 1 回の分
    lines = [r.getMessage() for r in caplog.records if r.name == "lab_lounge.agent_middleware"]
    assert [line.split("ません: ")[1] for line in lines] == ["web_search_tool（4 回め）", "web_search_tool（5 回め）"]


@pytest.mark.parametrize("who", [*_SPEAKERS, _ANSWER_WITH_A_TOOL])
@pytest.mark.parametrize("calls", [MAX_TOOL_CALLS, MAX_TOOL_CALLS + 1], ids=["enough", "refused-then-answers"])
def test_a_model_that_answers_stays_on_the_agent(agent_env, searched, who, calls):
    _script(agent_env, who, [[_SEARCH]] * calls, then="まとめ")

    assert _run(agent_env, who) == "まとめ"

    assert len(searched) == MAX_TOOL_CALLS
    requests = _requests(agent_env, who)
    assert len(requests) == calls + 1
    assert "web_search_tool" in json.dumps(requests[-1].body, ensure_ascii=False)
    sent = json.dumps(requests[-1].body, ensure_ascii=False)
    assert sent.count(TOOL_LIMIT_REPLY) == calls - MAX_TOOL_CALLS


@pytest.mark.parametrize("who", [*_SPEAKERS, _ANSWER_WITH_A_TOOL])
def test_many_calls_in_one_reply(agent_env, searched, who):
    """5 つ並んだら 3 つ動き、残りの 2 つには文が返る。読んでいないので、例外にしない。"""
    _script(agent_env, who, [[_SEARCH] * 5], then="まとめ")

    assert _run(agent_env, who) == "まとめ"

    assert len(searched) == MAX_TOOL_CALLS
    requests = _requests(agent_env, who)
    assert len(requests) == 2
    assert json.dumps(requests[-1].body, ensure_ascii=False).count(TOOL_LIMIT_REPLY) == 2


def test_a_skipped_ask_is_not_counted(agent_env, searched, monkeypatch):
    asked: list[str] = []
    monkeypatch.setattr(collab, "ask_character", lambda character_slug, question: asked.append(character_slug) or "答え")
    first, second = _partners("mimi")
    _script(agent_env, "mimi", [[_ask(first), _ask(second), _SEARCH, _SEARCH]], then="まとめ")

    assert _run(agent_env, "mimi") == "まとめ"

    assert (asked, len(searched)) == ([first], 2)
    assert TOOL_LIMIT_REPLY not in json.dumps(_requests(agent_env, "mimi")[-1].body, ensure_ascii=False)


def _calls(*ids: str, name: str = "web_search_tool") -> AIMessage:
    return AIMessage(content="", tool_calls=[{"name": name, "args": {}, "id": i} for i in ids])


def test_earlier_conversation_and_the_reply_tool_are_not_counted():
    messages = [
        HumanMessage("前の話"), _calls("a", "b", "c"), ToolMessage(TOOL_LIMIT_REPLY, tool_call_id="c"),
        HumanMessage("いまの話"), _calls("r", name="MimiResponse"), ToolMessage("型に合いません", tool_call_id="r"),
        _calls("d", "e"),
    ]
    assert agent_middleware._tool_calls_so_far(messages, "e", frozenset({"web_search_tool"})) == (1, False)


@pytest.mark.parametrize("who", [*_SPEAKERS, _ANSWER_WITH_A_TOOL])
def test_the_asked_character_stops_too(agent_env, searched, who):
    """聞かれた側の Agent も、同じ回数で止まる。"""
    slug = who.partition("@")[0]
    provider, model = _model_of(who)
    _script(agent_env, who, [[_SEARCH]] * (MAX_TOOL_CALLS + 2), then="道具なしの答え")

    answer = collab._run_collaboration_agent(
        question="どう思う？", model=model, provider=provider, combined_prompt="あなたはテストのキャラです。",
        character_slug=slug, common=agent_env.common,
    )

    assert "道具なしの答え" in answer
    assert len(searched) == MAX_TOOL_CALLS
    assert len(_requests(agent_env, who)) == MAX_TOOL_CALLS + 3


def test_the_number_is_the_same_as_in_the_skill():
    skill = Path(graph.__file__).parent / "skills" / "common" / "tool_routing.md"
    (number,) = re.findall(r"ツール呼び出しは最大 (\d+) 回まで", skill.read_text(encoding="utf-8"))
    assert int(number) == MAX_TOOL_CALLS
    assert f"{MAX_TOOL_CALLS} 回までです" in TOOL_LIMIT_REPLY
