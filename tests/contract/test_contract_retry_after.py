"""
混雑のときの待ち時間（Retry-After）の契約テスト

提供元は、混雑や利用の上限（429 / 529 など）の応答に「この秒数だけ待って」という見出し（Retry-After）を付けることがある。
Anthropic の SDK は、そのとおりに眠ってから試し直す。0.x は 60 秒までしか従わなかったが、2.x には上限が無い。
配信では、眠っている間ずっと黙ることになるので、L2 は 60 秒を超える指示に従わない（llm._drop_long_retry_after）。

ここでは、Anthropic を呼ぶ 4 つの経路のそれぞれで、本物の SDK が何秒眠ろうとするかを見る。眠る関数を記録だけのものに
差し替えるので、テストは待たない。
"""

from __future__ import annotations

import ast
import email.utils
import logging
import re
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

import lab_lounge
from lab_lounge.filler import _call_filler_llm
from lab_lounge.graph import _get_llm_for_agent
from lab_lounge.llm import _drop_long_retry_after, call_llm
from lab_lounge.router import _call_router_llm

_MODEL = "claude-haiku-4-5"

# Anthropic を呼ぶ経路（どれも、応答の本文を返す）。
_CALLERS = {
    "router": lambda: _call_router_llm(_MODEL, "宛先を判定してください。", "こんにちは"),
    "filler": lambda: _call_filler_llm(_MODEL, "独り言を 1 文で。", "こんにちは"),
    "call_llm": lambda: call_llm("こんにちは", model=_MODEL, provider="anthropic").text,
    "agent": lambda: _get_llm_for_agent("anthropic", _MODEL).invoke("こんにちは").content,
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


def _busy_once(fake_llm, headers: dict[str, str]) -> None:
    """1 回目は 429 と見出し、2 回目は普通の応答を返すようにする。"""
    fake_llm.scene("anthropic", "ok", text="mimi")
    fake_llm.script(_MODEL, [("http_error", {"status": 429, "headers": headers})])


@pytest.mark.parametrize("caller", list(_CALLERS))
def test_long_wait_is_not_obeyed(fake_llm, slept, caplog, caller):
    """「1 時間待って」と言われても従わず、短い間隔で試し直して答えを得る。求められた秒数はログに残る。"""
    _busy_once(fake_llm, {"Retry-After": "3600"})

    with caplog.at_level(logging.WARNING, logger="lab_lounge.llm"):
        answer = _CALLERS[caller]()

    assert answer == "mimi"
    assert len(fake_llm.requests_for("anthropic")) == 2
    assert len(slept) == 1 and 0 < slept[0] <= _SDK_OWN_DELAY_MAX_SEC, f"眠ろうとした秒数: {slept}"
    assert "3600 秒待つよう求めました (HTTP 429)" in caplog.text


@pytest.mark.parametrize("caller", list(_CALLERS))
def test_short_wait_is_obeyed(fake_llm, slept, caplog, caller):
    """60 秒以内の指示には、そのまま従う（その方が、次の 1 回が通りやすい）。"""
    _busy_once(fake_llm, {"Retry-After": "20"})

    with caplog.at_level(logging.WARNING, logger="lab_lounge.llm"):
        answer = _CALLERS[caller]()

    assert answer == "mimi"
    assert slept == [20.0]
    assert "待つよう求めました" not in caplog.text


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

    _drop_long_retry_after(response)

    assert response.headers == {**(headers if kept else {}), "content-type": "application/json"}


def test_every_anthropic_client_in_src_gets_the_limited_http_client():
    """src の中で Anthropic のクライアントを作る所は、どれも http_client を渡している。

    WHY 書き方を見張る: 新しい呼び出しを足すときに忘れると、普段は何も起きず、利用の上限に当たった日にだけ長く黙る。
    """
    src = Path(lab_lounge.__file__).parent
    made = [
        (path.name, call.lineno, {keyword.arg for keyword in call.keywords})
        for path in sorted(src.rglob("*.py"))
        for call in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(call, ast.Call)
        and re.search(r"(^|\.)(Async|Chat)?Anthropic$|^anthropic\.(Async)?Client$", ast.unparse(call.func))
    ]

    assert len(made) >= 3, f"見つけた所が少なすぎる。探し方を直してください: {made}"
    assert [place for place in made if "http_client" not in place[2]] == []
