"""
router と filler の raw SDK 呼び出しの契約テスト

``_call_router_llm``（発話の宛先の判定）と ``_call_filler_llm``（待ち時間の独り言）は、LangChain を通さず
各社の SDK を直接呼ぶ。どちらも失敗をすべて None に変えるので、SDK の更新で壊れても配信は止まらず、
判定がパターンマッチへ、フィラーが定型文へ落ちる。その代わり、本文の無い応答は理由（stop_reason /
finish_reason）をログに出し、2 回続くと V2 の帯（router_none / filler_none）に出す。ここでは本物の SDK を
偽の LLM サーバへ向けて、次の 2 種類を確かめる。

- 挙動のテスト: 今の正常な結果が出る。SDK の更新で壊れたら赤くなる
- 方針のテスト: 送ってはいけないものを送らない、壊れた応答で黙らない

1 つのテストで router と filler の両方を呼ぶ。WHY: 2 つは同じ形の分岐（モデル名でプロバイダを選び、
同じ読み方で本文を取り出す）で、SDK の更新は両方に同時に効く。どちらが外れたかは assert の文面で分かる。
"""

from __future__ import annotations

import logging
import re
from typing import Any, Callable

import pytest

from lab_lounge import degradation
from lab_lounge.filler import _call_filler_llm
from lab_lounge.router import _call_router_llm

# プロバイダごとの、呼ぶモデルと、要求から出力の上限を読む方法。
# モデルは今のキャラの filler_model と router の既定（CHARACTERS.md / router.py）に合わせる。
_PROVIDERS: dict[str, dict[str, Any]] = {
    "anthropic": {
        "model": "claude-haiku-4-5",
        "max_out": lambda body: body["max_tokens"],
    },
    "openai": {
        "model": "gpt-5.4-mini",
        "max_out": lambda body: body["max_completion_tokens"],
    },
    "google": {
        "model": "gemini-3.1-flash-lite",
        # google-genai は設定を generationConfig にまとめ、名前を camelCase にして送る。
        "max_out": lambda body: body["generationConfig"]["maxOutputTokens"],
    },
}

_LOGGERS = {"router": "lab_lounge.router", "filler": "lab_lounge.filler"}

# 答えの選び方の設定（送ってはいけないもの）。topP と topK は、google-genai が送るときの名前。
_SAMPLING_KEYS = frozenset({"temperature", "top_p", "top_k", "topP", "topK"})


def _call_both(model: str) -> dict[str, str | None]:
    """router と filler を、同じモデルで 1 回ずつ呼ぶ。"""
    return {
        "router": _call_router_llm(model, "宛先を判定してください。", "ミミちゃん、こんにちは"),
        "filler": _call_filler_llm(model, "独り言を 1 文で。", "ミミちゃん、こんにちは"),
    }


def _warnings_of(caplog: pytest.LogCaptureFixture, which: str) -> list[str]:
    """router か filler のロガーが出した、WARNING 以上のログの文面を返す。"""
    return [r.getMessage() for r in caplog.records if r.name == _LOGGERS[which] and r.levelno >= logging.WARNING]


def _assert_silent_none_is_explained(results: dict, caplog: pytest.LogCaptureFixture, expected: str) -> None:
    """両方が None を返し、それぞれが理由を ``key=value`` の形でログに出したことを確かめる。

    Args:
        expected: ログに出るべき ``key=value``（例: ``stop_reason=max_tokens``、``finish_reason=MAX_TOKENS``）。
                  値は API が返した綴りのまま（Gemini の MAX_TOKENS は大文字）

    WHY: None 自体は今の契約（呼び出し元が定型文へ落とす）。黙っていると、配信の後でログを読んでも、
         上限切れか拒否か SDK の故障かを分けられない。
    WHY key=value の形で確かめる: 部分文字列（max_tokens など）だと、max_tokens=20 という別の説明文にも
         当たってしまう。直す側が出すべき形をここで決め、grep で理由別に数えられるようにする。
    """
    pattern = re.compile(rf"(?<![\w]){re.escape(expected)}(?![\w])")
    for which, value in results.items():
        assert value is None, f"{which}: 本文の無い応答で None を返さなかった: {value!r}"
        logs = _warnings_of(caplog, which)
        assert any(pattern.search(line) for line in logs), f"{which}: ログに {expected} の形が無い: {logs}"


# ─── 挙動のテスト ─────────────────────────────────────────────────


@pytest.mark.parametrize("provider", list(_PROVIDERS))
def test_normal_reply_is_returned(fake_llm, provider):
    """正常な応答で、router は小文字の答えを、filler は前後の空白を除いた本文を返す。

    WHY 大文字と空白を混ぜる: router の後段は slug と完全一致で比べるので、strip と lower を SDK の
    応答のどこに掛けるか（本文の取り出し方）まで、この結果で確かめられる。
    SDK が、渡している引数を受け付けなくなったときも、ここが赤くなる（例外が None に変わるので、答えが出ない）。
    """
    spec = _PROVIDERS[provider]
    fake_llm.scene(provider, "ok", text="  Mimi\n")

    results = _call_both(spec["model"])

    assert results["router"] == "mimi", f"router: {results['router']!r}"
    assert results["filler"] == "Mimi", f"filler: {results['filler']!r}"
    sent = fake_llm.requests_for(provider)
    assert [r.model for r in sent] == [spec["model"]] * 2, [(r.provider, r.path) for r in fake_llm.requests]
    # 上限は L2 が決めている契約（router は答えの 1 語、filler は 1 文）。SDK が名前を変えても届くこと。
    max_out: Callable[[dict], int] = spec["max_out"]
    assert [max_out(r.body) for r in sent] == [20, 150], "router, filler の順の出力の上限"


def test_google_filler_is_sent_to_v1beta(fake_llm):
    """filler の Gemini への要求は、v1beta の口へ送る。

    WHY: google-genai 3 は既定の口が v1 なので、api_version の指定が外れると送り先が黙って変わる。偽のサーバは
         どちらの口にも答えるので、上の正常のテストは通ったままになる。router の口は golden（router_google）が
         見ているが、filler には golden が無いので、ここで見る。
    """
    model = _PROVIDERS["google"]["model"]
    fake_llm.scene("google", "ok", text="うーん")

    assert _call_filler_llm(model, "独り言を 1 文で。", "ミミちゃん、こんにちは") == "うーん"

    assert [r.path for r in fake_llm.requests_for("google")] == [f"/v1beta/models/{model}:generateContent"]


def test_anthropic_http_400_returns_none_with_log(fake_llm, caplog):
    """400 の応答で、両方とも例外を外へ出さず None を返し、失敗をログに残す。"""
    fake_llm.scene("anthropic", "http_error", status=400, message="fake bad request")

    results = _call_both(_PROVIDERS["anthropic"]["model"])

    for which, value in results.items():
        assert value is None, f"{which}: {value!r}"
        logs = _warnings_of(caplog, which)
        assert any("fake bad request" in line for line in logs), f"{which}: 失敗のログが無い: {logs}"


# ─── 方針のテスト ─────────────────────────────────────────────────


def test_anthropic_thinking_first_reads_the_text_block(fake_llm):
    """先頭が thinking でも、本文のブロックを読んで返す（CL-04）。"""
    fake_llm.scene("anthropic", "thinking_first", text="  Mimi\n")

    results = _call_both(_PROVIDERS["anthropic"]["model"])

    assert results["router"] == "mimi", f"router: {results['router']!r}"
    assert results["filler"] == "Mimi", f"filler: {results['filler']!r}"


def test_anthropic_thinking_only_max_tokens_logs_stop_reason(fake_llm, caplog):
    """thinking だけで出力の上限に達したら、None を返し、stop_reason（max_tokens）をログに出す（CL-04）。"""
    fake_llm.scene("anthropic", "thinking_only_max_tokens")

    _assert_silent_none_is_explained(_call_both(_PROVIDERS["anthropic"]["model"]), caplog, "stop_reason=max_tokens")


def test_anthropic_partial_text_with_max_tokens_is_a_success(fake_llm, caplog):
    """本文の途中で上限に達しても、本文があれば成功（失敗にしてはいけない負例）。

    WHY: router は max_tokens=20 で答えの先頭の語を読み、後段が先頭の語で判定する（tests/test_router.py の
         「理由付きの答え」の形）。上限で切れたことを失敗にすると、正常の判定がパターンマッチへ黙って落ちる。
    """
    fake_llm.scene("anthropic", "partial_max_tokens", text=" None\n\n**理由**: 発話が問題提起の段階で、具")

    results = _call_both(_PROVIDERS["anthropic"]["model"])

    assert results["router"] == "none\n\n**理由**: 発話が問題提起の段階で、具"
    assert results["filler"] == "None\n\n**理由**: 発話が問題提起の段階で、具"
    for which in _LOGGERS:
        assert not any("stop_reason=" in line for line in _warnings_of(caplog, which)), which
    assert not {"router_none", "filler_none"} & set(degradation.snapshot()), "成功を失敗として数えている"


def test_anthropic_refusal_logs_stop_reason(fake_llm, caplog):
    """拒否（content が空）なら、None を返し、stop_reason（refusal）をログに出す（CL-06）。"""
    fake_llm.scene("anthropic", "refusal")

    _assert_silent_none_is_explained(_call_both(_PROVIDERS["anthropic"]["model"]), caplog, "stop_reason=refusal")


@pytest.mark.parametrize("provider", list(_PROVIDERS))
def test_no_sampling_settings_are_sent(fake_llm, provider):
    """どの提供元への要求にも、temperature、top_p、top_k を入れない（CL-01）。

    WHY 3 社とも見る: router と filler のモデルは、環境変数と characters.py の 1 行で、ほかの提供元へ替えられる。
         新しい世代のモデルは、この 3 つを 400 で断るか、無視する。断られても None になるだけで声は止まらないので、
         送っていることに配信では気づけない。
    """
    results = _call_both(_PROVIDERS[provider]["model"])

    sent = fake_llm.requests_for(provider)
    assert len(sent) == 2, f"要求の数: {[r.path for r in fake_llm.requests]} / 結果: {results}"
    for which, req in zip(_LOGGERS, sent):
        # google-genai だけは、設定を generationConfig の中へ、名前を camelCase にして入れる。
        settings = {**req.body, **req.body.get("generationConfig", {})}
        found = {key: value for key, value in settings.items() if key in _SAMPLING_KEYS}
        assert not found, f"{which}: {found}"


def test_openai_empty_length_logs_finish_reason(fake_llm, caplog):
    """推論で上限を使い切って本文が空なら、None を返し、finish_reason（length）をログに出す（OAI-05）。"""
    fake_llm.scene("openai", "empty_length")

    _assert_silent_none_is_explained(_call_both(_PROVIDERS["openai"]["model"]), caplog, "finish_reason=length")


def test_openai_refusal_logs_the_refusal(fake_llm, caplog):
    """拒否（content が null、message.refusal に拒否の文）なら、None を返し、refusal=true をログに出す。

    WHY refusal=true を足す: Chat Completions の拒否は finish_reason が stop のままなので、理由だけでは
    「本文の無い普通の応答」と見分けられない。拒否の文面そのものはログに出さない。
    """
    fake_llm.scene("openai", "refusal")

    results = _call_both(_PROVIDERS["openai"]["model"])

    _assert_silent_none_is_explained(results, caplog, "refusal=true")
    _assert_silent_none_is_explained(results, caplog, "finish_reason=stop")


def test_google_max_tokens_without_text_logs_finish_reason(fake_llm, caplog):
    """上限に達して本文が無ければ、None を返し、finishReason（MAX_TOKENS）をログに出す（GEM-01, GEM-13）。"""
    fake_llm.scene("google", "max_tokens_no_text")

    _assert_silent_none_is_explained(_call_both(_PROVIDERS["google"]["model"]), caplog, "finish_reason=MAX_TOKENS")


def test_google_safety_logs_finish_reason(fake_llm, caplog):
    """安全上の理由で止められて本文が無ければ、None を返し、finishReason（SAFETY）をログに出す。"""
    fake_llm.scene("google", "safety")

    _assert_silent_none_is_explained(_call_both(_PROVIDERS["google"]["model"]), caplog, "finish_reason=SAFETY")


@pytest.mark.parametrize("provider", list(_PROVIDERS))
def test_two_failures_in_a_row_reach_the_band_and_recover(fake_llm, provider):
    """router と filler の失敗は、2 回続くと system.degraded（router_none / filler_none）として送られ、成功で回復する。

    WHY 2 回: 1 回だけの失敗は普段も起きうる（呼び出し元はパターンマッチや定型のフィラーへ落ちるので、声は止まらない）。
    WHY status を見る: 帯で「課金切れ（4xx）か、混雑（429 / 529）か」を見分けるため。例外の本文は送らない。
    """
    sent: list[dict] = []
    degradation.configure(lambda _event_type, payload: sent.append(payload))
    model = _PROVIDERS[provider]["model"]
    fake_llm.scene(provider, "http_error", status=400, message="fake bad request")

    _call_both(model)
    assert sent == [], "1 回目で送っている"
    _call_both(model)

    assert sorted(sent, key=lambda p: p["kind"]) == [
        {"kind": "filler_none", "count": 2, "model": model, "status": 400},
        {"kind": "router_none", "count": 2, "model": model, "status": 400},
    ]
    fake_llm.scene(provider, "ok", text="mimi")
    _call_both(model)
    assert sorted((p["kind"], p["count"]) for p in sent[2:]) == [("filler_none", 0), ("router_none", 0)]
