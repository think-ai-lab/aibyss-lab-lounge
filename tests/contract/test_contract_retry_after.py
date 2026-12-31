"""
混雑のときの待ち時間（Retry-After）の契約テスト

提供元は、混雑や利用の上限（429 / 529 など）の応答に「この秒数だけ待って」という見出し（Retry-After）を付けることがある。
Anthropic と OpenAI の SDK は、そのとおりに眠ってから試し直す。前はどちらも 60 秒までしか従わなかったが、Anthropic の
2.x には上限が無く、OpenAI は 2.52 から 120 秒まで従う（それより長いと、試し直さずに諦める）。配信では、眠っている間
ずっと黙ることになるので、L2 は 60 秒を超える指示に従わない（llm._drop_long_retry_after）。

ここでは、2 社を呼ぶ経路のそれぞれで、本物の SDK が何秒眠ろうとするかを見る（GPT を Azure から呼ぶときも）。眠る関数を
記録だけのものに差し替えるので、テストは待たない。
"""

from __future__ import annotations

import ast
import email.utils
import logging
import re
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import openai
import pytest

import lab_lounge
from lab_lounge.filler import _call_filler_llm
from lab_lounge.graph import _get_llm_for_agent
from lab_lounge.llm import _drop_long_retry_after, call_llm
from lab_lounge.retriever import _embed
from lab_lounge.router import _call_router_llm
from lab_lounge.stt import _call_openai_transcription

_MODELS = {"anthropic": "claude-haiku-4-5", "openai": "gpt-5.4-mini"}
_NAMES = {"anthropic": "Anthropic", "openai": "OpenAI"}  # ログに出る名前


@dataclass(frozen=True)
class _Caller:
    """混雑のときに試し直す経路 1 つ。

    Attributes:
        provider: "anthropic" | "openai"
        call:     その経路を 1 回呼び、答えを返す
        model:    要求に載るモデル名。応答の台本を当てる鍵になる
        scene:    2 回目に返す、普通の応答の場面（偽サーバの場面の名前と引数）
        answer:   call が返すはずの答え
        azure:    GPT を Azure から呼ぶか
    """

    provider: str
    call: Callable[[], Any]
    model: str
    scene: tuple[str, dict[str, Any]] = field(default=("ok", {"text": "mimi"}))
    answer: Any = "mimi"
    azure: bool = False


def _text_callers(provider: str) -> dict[str, _Caller]:
    """判定、つなぎの言葉、フォールバック（call_llm）の 3 つ。どちらの提供元でも、同じ関数を通る。"""
    model = _MODELS[provider]
    calls = {
        "router": lambda: _call_router_llm(model, "宛先を判定してください。", "こんにちは"),
        "filler": lambda: _call_filler_llm(model, "独り言を 1 文で。", "こんにちは"),
        "call_llm": lambda: call_llm("こんにちは", model=model, provider=provider).text,
    }
    return {f"{provider}-{name}": _Caller(provider, call, model) for name, call in calls.items()}


# 音の中身は偽サーバが見ないので、このファイル自身を送る。
_DIRECT_CALLERS = {
    **_text_callers("anthropic"),
    "anthropic-agent": _Caller(
        "anthropic",
        lambda: _get_llm_for_agent("anthropic", _MODELS["anthropic"]).invoke("こんにちは").content,
        _MODELS["anthropic"],
    ),
    **_text_callers("openai"),
    "openai-embed": _Caller(
        "openai", lambda: _embed("こんにちは"), "text-embedding-3-small", ("embedding", {"vector": (0.5, 1.0)}), [0.5, 1.0],
    ),
    "openai-transcription": _Caller(
        "openai", lambda: _call_openai_transcription(__file__, lang="ja").text, "gpt-transcribe", ("transcription", {"text": "mimi"}),
    ),
}
# GPT を呼ぶ経路は、Azure から呼ぶときも同じように確かめる（埋め込みと書き起こしは、いつも OpenAI へ直接つなぐ）。
_CALLERS = _DIRECT_CALLERS | {
    f"{name}-azure": replace(caller, azure=True)
    for name, caller in _DIRECT_CALLERS.items() if caller.model == _MODELS["openai"]
}

# SDK が自分で決める間隔の上限（秒）。見出しが無いときは、0.5 秒から倍にしていき、ここで止まる。
_SDK_OWN_DELAY_MAX_SEC = 8.0


@pytest.fixture
def slept(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """SDK が眠ろうとした秒数の記録。本当には眠らない。再試行は 1 回にする（契約テストの既定は 0 回）。"""
    seconds: list[float] = []
    monkeypatch.setenv("L2_LLM_MAX_RETRIES", "1")
    monkeypatch.setattr(time, "sleep", seconds.append)
    return seconds


def _busy_once(fake_llm, caller: _Caller, headers: dict[str, str]) -> None:
    """1 回目は 429 と見出し、2 回目は普通の応答を返すようにする。"""
    name, params = caller.scene
    fake_llm.scene(caller.provider, name, **params)
    fake_llm.script(caller.model, [("http_error", {"status": 429, "headers": headers})])


@pytest.mark.parametrize("wait", ["90", "3600"])
@pytest.mark.parametrize("name", list(_CALLERS))
def test_long_wait_is_not_obeyed(fake_llm, slept, monkeypatch, caplog, name, wait):
    """「90 秒」「1 時間」待ってと言われても従わず、短い間隔で試し直して答えを得る。求められた秒数はログに残る。"""
    caller = _CALLERS[name]
    if caller.azure:
        monkeypatch.setenv("L2_AZURE_MODELS", caller.model)
    _busy_once(fake_llm, caller, {"Retry-After": wait})

    with caplog.at_level(logging.WARNING, logger="lab_lounge.llm"):
        answer = caller.call()

    assert answer == caller.answer
    assert len(fake_llm.requests_for(caller.provider)) == 2
    assert len(slept) == 1 and 0 < slept[0] <= _SDK_OWN_DELAY_MAX_SEC, f"眠ろうとした秒数: {slept}"
    place = "Azure" if caller.azure else _NAMES[caller.provider]
    assert f"{place} が {wait} 秒待つよう求めました (HTTP 429)" in caplog.text


@pytest.mark.parametrize("name", list(_CALLERS))
def test_short_wait_is_obeyed(fake_llm, slept, monkeypatch, caplog, name):
    """60 秒以内の指示には、そのまま従う（その方が、次の 1 回が通りやすい）。"""
    caller = _CALLERS[name]
    if caller.azure:
        monkeypatch.setenv("L2_AZURE_MODELS", caller.model)
    _busy_once(fake_llm, caller, {"Retry-After": "20"})

    with caplog.at_level(logging.WARNING, logger="lab_lounge.llm"):
        answer = caller.call()

    assert answer == caller.answer
    assert slept == [20.0]
    assert "待つよう求めました" not in caplog.text


def test_openai_agent_gives_up_at_once(fake_llm, slept):
    """OpenAI の Agent だけは試し直さない。すぐに例外になり、graph.run_agent がフォールバックへ移る。"""
    model = _MODELS["openai"]
    _busy_once(fake_llm, _Caller("openai", lambda: None, model), {"Retry-After": "3600"})

    with pytest.raises(openai.RateLimitError):
        _get_llm_for_agent("openai", model).invoke("こんにちは")

    assert slept == []
    assert len(fake_llm.requests_for("openai")) == 1


def _http_date(seconds_from_now: float) -> str:
    """今から数えた秒数を、HTTP の日時の書き方にする。"""
    return email.utils.formatdate(time.time() + seconds_from_now, usegmt=True)


@pytest.mark.parametrize(
    "headers, kept",
    [
        pytest.param({"retry-after": "60"}, True, id="ちょうど上限"),
        pytest.param({"retry-after": "60.5"}, False, id="上限の少し上"),
        pytest.param({"retry-after-ms": "60000"}, True, id="ミリ秒で上限"),
        pytest.param({"retry-after-ms": "60001"}, False, id="ミリ秒で上限の少し上"),
        pytest.param({"retry-after-ms": "1500", "retry-after": "3600"}, True, id="SDK はミリ秒を先に読む"),
        pytest.param({"retry-after-ms": "3600000", "retry-after": "1"}, False, id="ミリ秒の方が長い"),
        pytest.param({"retry-after-ms": "x", "retry-after": "3600"}, False, id="ミリ秒が読めなければ秒を見る"),
        pytest.param({"retry-after": "inf"}, False, id="無限"),
        pytest.param({"retry-after": "nan"}, False, id="数でない値"),
        pytest.param({"retry-after": _http_date(10)}, True, id="近い日時"),
        pytest.param({"retry-after": _http_date(3600)}, False, id="遠い日時"),
        pytest.param({"retry-after": "あとで"}, True, id="読めない（SDK も使わない）"),
        pytest.param({}, True, id="見出しなし"),
    ],
)
def test_which_waits_are_dropped(headers, kept):
    """消すのは、60 秒を超える指示だけ。消すときは、2 つの見出しを両方とも消し、ほかの見出しは残す。"""
    response = SimpleNamespace(status_code=429, headers={**headers, "content-type": "application/json"})

    _drop_long_retry_after("Anthropic", response)

    assert response.headers == {**(headers if kept else {}), "content-type": "application/json"}


@pytest.mark.parametrize("make", [
    pytest.param(lambda: _get_llm_for_agent("openai", _MODELS["openai"]), id="agent"),
    pytest.param(lambda: call_llm("こんにちは", model=_MODELS["openai"], provider="openai"), id="call_llm"),
])
def test_proxy_users_are_not_told_that_the_proxy_is_ignored(fake_llm, monkeypatch, caplog, make):
    """代理サーバ（HTTPS_PROXY）を使う人に、「その設定は効かない」という的外れの警告を出さない。

    http_client だけを渡すと、langchain-openai は、L2 が使わない非同期のクライアントのほうを見て、そう警告する。
    """
    monkeypatch.setenv("HTTPS_PROXY", "http://127.0.0.1:9")
    # 警告はプロセスで 1 回しか出ない。ほかのテストで出た後でも、ここで見えるようにする。
    monkeypatch.setattr("langchain_openai.chat_models._client_utils._proxy_env_warning_emitted", False)

    make()

    assert [record.getMessage() for record in caplog.records if "proxy" in record.getMessage()] == []


def test_every_client_in_src_gets_the_limited_http_client():
    """src の中で Anthropic と OpenAI のクライアントを作る所は、どれも http_client を渡している。

    つなぐ先を選ぶ関数（openai_connection）の戻り値を渡してもよい。それが http_client を含むことは、上の 2 つのテストが、
    OpenAI と Azure の両方で見ている。

    WHY 書き方を見張る: 新しい呼び出しを足すときに忘れると、普段は何も起きず、利用の上限に当たった日にだけ長く黙る。
    """
    src = Path(lab_lounge.__file__).parent
    made = [
        (path.name, call.lineno, {keyword.arg or ast.unparse(keyword.value) for keyword in call.keywords})
        for path in sorted(src.rglob("*.py"))
        for call in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(call, ast.Call)
        and re.search(
            r"(^|\.)(Async|Chat)?(Anthropic|OpenAI)$|^(anthropic|openai)\.(Async)?Client$", ast.unparse(call.func),
        )
    ]

    assert len(made) >= 6, f"見つけた所が少なすぎる。探し方を直してください: {made}"
    assert [place for place in made if not place[2] & {"http_client", "openai_connection(model)"}] == []
