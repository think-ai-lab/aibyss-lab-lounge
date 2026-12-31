"""
GPT を Azure から呼ぶ設定（llm_routes.py）の契約テスト

GPT を呼ぶ経路のそれぞれを、本物の SDK と LangChain で偽の LLM サーバへ流し、次を確かめる。

- 送る中身は、OpenAI へ直接つなぐときと同じ。違うのは、宛先と鍵だけ
- 切り替わるのは、L2_AZURE_MODELS に書いたモデルだけ
- 書き起こしと埋め込みは、いつも OpenAI へ直接つなぐ
- 設定が足りなければ失敗する。黙って OpenAI へ流さない（気づかないうちに、別の会社から請求が来るのを防ぐ）

混雑のときの待ち方は test_contract_retry_after.py、費用の数え方は test_contract_spend.py で見る。
"""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Callable
from typing import Any

import pytest

from lab_lounge import graph, llm, llm_routes
from lab_lounge.characters import get_all_characters
from lab_lounge.filler import _call_filler_llm
from lab_lounge.mcp_servers.ask_character import _run_collaboration_agent
from lab_lounge.pipeline import _get_llm_mode
from lab_lounge.retriever import _embed
from lab_lounge.router import _call_router_llm
from lab_lounge.stt import _call_openai_transcription

_PROMPT = "あなたはテストのキャラです。"
_MODELS = ("gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna", "gpt-5.4-mini")


def _agent(env, model: str) -> str:
    """本応答の Agent。検索の道具をはさんで 2 往復する。"""
    result = graph.run_graph(
        "調べて", model=model, provider="openai", system_prompt=_PROMPT, character_slug="mimi", common=env.common,
    )
    try:
        return json.loads(result.text)["response"]
    except ValueError:
        return result.text  # LLM が全部失敗したときの、決まった返事


def _collaborator(env, model: str) -> str:
    """協働先の Agent。同じく 2 往復する。"""
    return _run_collaboration_agent(
        question="どう思う？", model=model, provider="openai", combined_prompt=_PROMPT, character_slug="mimi",
        common=env.common,
    )


# 経路の名前 → (呼び方, 往復の数)
_PATHS: dict[str, tuple[Callable[[Any, str], str | None], int]] = {
    "router": (lambda _env, model: _call_router_llm(model, "宛先を判定してください。", "やあ"), 1),
    "filler": (lambda _env, model: _call_filler_llm(model, "独り言を 1 文で。", "やあ"), 1),
    "call_llm": (lambda _env, model: llm.call_llm("やあ", model=model, provider="openai", system_prompt=_PROMPT).text, 1),
    "agent": (_agent, 2),
    "collaborator": (_collaborator, 2),
}


@pytest.fixture
def env(agent_env, monkeypatch):
    """Agent の経路も流せる環境。検索の道具の本体は、決まった文を返すものに差し替える。"""
    monkeypatch.setattr("lab_lounge.mcp_servers.web_search.web_search", lambda *_a, **_k: "検索の結果")
    return agent_env


def _send(env, path: str, model: str) -> list:
    """その経路を 1 回流し、答えが返ることを確かめて、送られた要求を返す。"""
    call, turns = _PATHS[path]
    env.llm.scene("openai", "ok", text="kotae")
    if turns == 2:
        search = {"name": "web_search_tool", "args": {"query": "深海"}}
        thinks = llm.get_model_settings(model).responses_api
        env.llm.script(model, [("thinking_tool_call" if thinks else "tool_call", search)])
    before = len(env.llm.requests)

    assert call(env, model) == "kotae"

    sent = env.llm.requests[before:]
    assert len(sent) == turns, "往復の数が違う（Agent が失敗して、フォールバックが答えた）"
    return sent


def _comparable(body: dict) -> dict:
    """本文から、流すたびに変わる道具の呼び出しの番号を消す。"""
    return json.loads(re.sub(r"_fake_\d+", "_fake_N", json.dumps(body, ensure_ascii=False)))


@pytest.mark.parametrize("path", list(_PATHS))
@pytest.mark.parametrize("model", _MODELS)
def test_only_the_address_and_the_key_change(env, monkeypatch, model, path):
    """Azure へ送る中身は、直接のときと同じ。考える量、答えの型、道具の説明も含めて。"""
    direct = _send(env, path, model)
    monkeypatch.setenv("L2_AZURE_MODELS", model)
    azure = _send(env, path, model)

    assert {(sent.azure, sent.azure_key) for sent in direct} == {(False, False)}
    assert {(sent.azure, sent.azure_key) for sent in azure} == {(True, True)}
    assert [_comparable(sent.body) for sent in azure] == [_comparable(sent.body) for sent in direct]
    assert [f"/openai{sent.path}" for sent in direct] == [sent.path for sent in azure]


@pytest.mark.parametrize("path", ["router", "call_llm"])  # SDK を直接使う経路と、LangChain を通す経路
def test_openai_account_ids_are_not_sent_to_azure(env, monkeypatch, path):
    """SDK が環境変数から付ける OpenAI の組織とプロジェクトの番号は、Azure へは送らない。"""
    ids = {"openai-organization", "openai-project"}
    monkeypatch.setenv("OPENAI_ORG_ID", "org-dummy")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "proj-dummy")

    [direct] = _send(env, path, "gpt-6.2-sol")
    monkeypatch.setenv("L2_AZURE_MODELS", "gpt-6.2-sol")
    [azure] = _send(env, path, "gpt-6.2-sol")

    assert set(direct.header_names) - set(azure.header_names) == ids
    assert not set(azure.header_names) & ids


def test_the_speakers_can_all_be_sent_to_azure():
    """上のテストのモデルに、いまのキャラが使う GPT の本応答のモデルが入っている。

    WHY: キャラのモデルを替えたときに、新しいモデルを Azure でも確かめ忘れないようにする。
    """
    used = {model for _, provider, model in map(_get_llm_mode, get_all_characters()) if provider == "openai"}

    assert used <= set(_MODELS)


def test_only_listed_models_change(fake_llm, monkeypatch):
    """GPT でも、一覧に書いていないモデルは OpenAI のまま。Claude は、書いても変わらない。"""
    monkeypatch.setenv("L2_AZURE_MODELS", "gpt-6.2-sol,claude-haiku-4-5")

    for model in ("gpt-6.2-sol", "gpt-5.4-mini", "claude-haiku-4-5"):
        _call_router_llm(model, "宛先を判定してください。", "やあ")

    assert [(sent.model, sent.azure, sent.azure_key) for sent in fake_llm.requests] == [
        ("gpt-6.2-sol", True, True), ("gpt-5.4-mini", False, False), ("claude-haiku-4-5", False, False),
    ]


def test_hearing_and_memory_stay_on_openai(fake_llm, monkeypatch):
    """書き起こしと埋め込みは、一覧に書いても、OpenAI へ直接つなぐ。"""
    monkeypatch.setenv("L2_AZURE_MODELS", "gpt-6.2-sol,gpt-transcribe,text-embedding-3-small")

    fake_llm.scene("openai", "transcription", text="やあ")
    assert _call_openai_transcription(__file__, lang="ja").text == "やあ"
    fake_llm.scene("openai", "embedding", vector=(0.5, 1.0))
    assert _embed("やあ") == [0.5, 1.0]

    assert [(sent.azure, sent.azure_key) for sent in fake_llm.requests] == [(False, False)] * 2


@pytest.mark.parametrize("path", list(_PATHS))
@pytest.mark.parametrize("missing", ["AZURE_FOUNDRY_API_KEY", "AZURE_FOUNDRY_OPENAI_ENDPOINT"])
def test_missing_settings_fail_instead_of_going_direct(env, monkeypatch, caplog, missing, path):
    """鍵か宛先が足りないと、どの経路も 1 つも送らずに失敗する。何が足りないかはログか例外で分かる。"""
    monkeypatch.setenv("L2_AZURE_MODELS", "gpt-6.2-sol")
    monkeypatch.delenv(missing)
    call, _ = _PATHS[path]

    with caplog.at_level(logging.WARNING):
        try:
            call(env, "gpt-6.2-sol")
        except llm_routes.RouteSettingError as exc:
            shown = str(exc)
        else:
            shown = caplog.text

    assert missing in shown
    assert env.llm.requests == []


def test_it_is_logged_once_per_model(fake_llm, monkeypatch, caplog):
    """Azure から呼ぶことは、モデルごとに 1 回だけログに出る。"""
    llm._note_azure.cache_clear()
    monkeypatch.setenv("L2_AZURE_MODELS", "gpt-6.2-sol,gpt-6-luna")

    with caplog.at_level(logging.INFO, logger="lab_lounge.llm"):
        for model in ("gpt-6.2-sol", "gpt-6-luna", "gpt-5.4-mini") * 2:
            _call_router_llm(model, "宛先を判定してください。", "やあ")

    assert [r.getMessage() for r in caplog.records if "Azure" in r.getMessage()] == [
        "gpt-6.2-sol は Azure から呼びます", "gpt-6-luna は Azure から呼びます",
    ]


def test_a_refusal_from_azure_is_a_normal_failure(fake_llm, monkeypatch):
    """Azure が断ったとき（デプロイが無いなど）は、ほかの失敗と同じに数える。OpenAI へは流さない。"""
    counted: list[dict] = []
    monkeypatch.setattr("lab_lounge.degradation.record_failure", lambda kind, **kw: counted.append({"kind": kind, **kw}))
    monkeypatch.setenv("L2_AZURE_MODELS", "gpt-5.4-mini")
    fake_llm.scene("openai", "http_error", status=404)

    assert _call_router_llm("gpt-5.4-mini", "宛先を判定してください。", "やあ") is None

    assert counted == [{"kind": "router_none", "model": "gpt-5.4-mini", "status": 404}]
    assert [sent.azure for sent in fake_llm.requests] == [True]
