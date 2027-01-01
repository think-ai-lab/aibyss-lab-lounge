"""
話し手の前置きのキャッシュ（graph._mark_prompt_for_cache）の契約テスト

Anthropic は、要求に印（cache_control）があると、そこまでの前置きを覚え、次に同じ前置きが来たら安い単価で読む。
前置きは、道具の説明 → system prompt の順に並ぶ。1 文字でも変わると読みにならず、割り増しの単価で書き直すだけになる。
壊れても声は出続け、請求だけが増えるので、ここで見張る。本物の LangChain と SDK を偽の LLM サーバへ向けて、次を
確かめる。

- 話し手が Anthropic のとき、印は system prompt の終わりの 1 か所だけに付く
- 印までの中身が、往復ごとにも、ターンごとにも変わらない
- L2_PROMPT_CACHE_TTL で長さを替えられる。off なら、印を付ける前と同じ形で送る
- ほかの経路（協働先、単一ノード、つなぎ、判定）には印が付かない
- 書いた量と読んだ量が、step のログに出る（効いているかを、配信の後に数えるため）
"""

from __future__ import annotations

import json
import logging
import re

import pytest

from lab_lounge import graph
from lab_lounge.characters import get_all_characters, get_character
from lab_lounge.filler import _call_filler_llm
from lab_lounge.llm import call_llm
from lab_lounge.mcp_servers.ask_character import _run_collaboration_agent
from lab_lounge.pipeline import run_pipeline
from lab_lounge.router import _call_router_llm

_SPEAKERS = [char.slug for char in get_all_characters() if char.speaks and char.llm_provider == "anthropic"]
_PROMPT = "あなたはテストのキャラです。"


def _run(env, slug: str, text: str = "やあ") -> str:
    """話し手として run_graph を 1 回呼び、答えの本文を返す。"""
    char = get_character(slug)
    result = graph.run_graph(
        text, model=char.llm_model, provider=char.llm_provider, system_prompt=_PROMPT, character_slug=slug,
        common=env.common,
    )
    return json.loads(result.text)["response"]


def _prefix(body: dict) -> str:
    """要求の、印までの前置き（道具の説明と system prompt）を、比べられる文字列にする。"""
    return json.dumps([body["tools"], body["system"]], ensure_ascii=False)


def test_there_are_anthropic_speakers():
    """対象の話し手がいる。モデルを替えて 1 人もいなくなると、下のテストが何も見ずに通ってしまう。"""
    assert _SPEAKERS


@pytest.mark.parametrize("slug", _SPEAKERS)
def test_only_the_end_of_the_system_prompt_is_marked(agent_env, slug):
    """印は system prompt の終わりの 1 か所だけ。長さは 1 時間。

    WHY 1 か所: 会話の終わりにも付けると、そこはターンごとに変わるので、割り増しの書き込みだけが増える。
    """
    agent_env.llm.scene("anthropic", "ok", text="こんにちは")

    assert _run(agent_env, slug) == "こんにちは"

    (sent,) = agent_env.llm.requests_for("anthropic")
    (block,) = sent.body["system"]
    assert block["type"] == "text" and block["text"].startswith(_PROMPT)
    assert block["cache_control"] == {"type": "ephemeral", "ttl": "1h"}
    assert json.dumps(sent.body).count('"cache_control"') == 1


@pytest.mark.parametrize("slug", _SPEAKERS)
def test_the_prefix_does_not_change_between_turns(agent_env, monkeypatch, slug):
    """発話が違っても、道具を使った後の往復でも、印までの中身は 1 文字も変わらない。

    WHY run_pipeline から流す: system prompt は、routing の所で人格、配信文脈、日付から組み立てる。そこにターンごとに
         変わるもの（時刻や発話など）が入ると、毎回が書き直しになる。
    """
    monkeypatch.setenv("L2_USE_REAL_LLM", "true")
    monkeypatch.setattr("lab_lounge.mcp_servers.web_search.web_search", lambda query, *, time_range: "検索の結果")
    char = get_character(slug)
    agent_env.llm.script(char.llm_model, [("tool_call", {"name": "web_search_tool", "args": {"query": "深海"}})])
    agent_env.llm.scene("anthropic", "ok", text="答え")

    for number, text in enumerate(["深海を調べて", "ありがとう"]):
        run_pipeline(
            text, speaker_hint=slug, stream_context="今日は深海の話をする。",
            stream_id="s-1", session_id="sess-1", trace_id=f"trace-{number}",
        )

    requests = agent_env.llm.requests_for("anthropic", char.llm_model)
    assert len(requests) == 3  # 検索を呼ぶ往復、答える往復、次のターン
    assert "今日は深海の話をする。" in requests[0].body["system"][0]["text"]
    assert len({_prefix(sent.body) for sent in requests}) == 1
    assert len({json.dumps(sent.body["messages"], ensure_ascii=False) for sent in requests}) == 3


@pytest.mark.parametrize("slug", _SPEAKERS)
def test_the_length_can_be_changed_and_turned_off(agent_env, monkeypatch, slug):
    """L2_PROMPT_CACHE_TTL で 5 分に替えられる。off なら、system は印のない文字列で送る。"""
    agent_env.llm.scene("anthropic", "ok", text="こんにちは")

    monkeypatch.setenv("L2_PROMPT_CACHE_TTL", "5m")
    _run(agent_env, slug)
    monkeypatch.setenv("L2_PROMPT_CACHE_TTL", "off")
    _run(agent_env, slug)

    short, off = (sent.body for sent in agent_env.llm.requests_for("anthropic"))
    assert short["system"][0]["cache_control"] == {"type": "ephemeral", "ttl": "5m"}
    assert off["system"] == short["system"][0]["text"]
    assert "cache_control" not in json.dumps(off)
    # 違うのは system の形だけ。
    assert {**short, "system": None} == {**off, "system": None}


def test_other_routes_are_not_marked(agent_env):
    """協働先、単一ノード（フォールバックと導入のセリフ）、つなぎ、判定には付けない（割り増しを取り戻せない）。"""
    char = get_character(_SPEAKERS[0])
    agent_env.llm.scene("anthropic", "ok", text="答え")

    _run_collaboration_agent(
        question="どう思う？", model=char.llm_model, provider="anthropic", combined_prompt=_PROMPT,
        character_slug=char.slug, common=agent_env.common,
    )
    call_llm("やあ", model=char.llm_model, provider="anthropic", system_prompt=_PROMPT)
    _call_filler_llm(char.filler_model, _PROMPT, "やあ")
    _call_router_llm("claude-haiku-4-5", _PROMPT, "やあ")

    sent = agent_env.llm.requests_for("anthropic")
    assert len(sent) == 4
    assert not any("cache_control" in json.dumps(request.body) for request in sent)


@pytest.mark.parametrize("length", ["5m", "1h"])
def test_written_and_read_amounts_reach_the_log(agent_env, caplog, length):
    """1 回めに書いた量と、2 回めに読んだ量が、step のログに出る。入力の合計には、どちらも含まれる。

    WHY: LangChain は、書いた量を覚える長さごとの項目へ移し、元の項目を 0 にする。元の項目だけを読むと、書いた量が
         いつも 0 に見え、効いていないのか、書き直しが続いているのかを見分けられない。
    """
    caplog.set_level(logging.INFO, logger="lab_lounge.graph")
    char = get_character("aruka")
    answer = json.dumps({"response": "答え"}, ensure_ascii=False)
    empty = {"ephemeral_5m_input_tokens": 0, "ephemeral_1h_input_tokens": 0}
    written = {
        "cache_creation_input_tokens": 900, "cache_read_input_tokens": 0,
        "cache_creation": {**empty, f"ephemeral_{length}_input_tokens": 900},
    }
    read = {"cache_creation_input_tokens": 0, "cache_read_input_tokens": 900, "cache_creation": empty}
    agent_env.llm.script(char.llm_model, [("text", {"text": answer, "usage": usage}) for usage in (written, read)])

    for _ in range(2):
        assert _run(agent_env, char.slug) == "答え"

    steps = [r.getMessage() for r in caplog.records if "cache_creation=" in r.getMessage()]
    counts = [re.findall(r"tokens=in:(\d+)/|cache_(?:read|creation)=(\d+)", line) for line in steps]
    assert [["".join(pair) for pair in line] for line in counts] == [["912", "0", "900"], ["912", "900", "0"]]
