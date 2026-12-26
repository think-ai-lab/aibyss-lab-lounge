"""
test_degradation.py — 劣化の数え方（degradation）と、system.degraded の送り方のテスト

時計（degradation._monotonic）を差し替えて、30 秒と 60 秒の規則を待たずに確かめる。
送った内容は、configure に登録した記録係の publisher で見る。Redis へは送らない
（bus と組み合わせるテストは、redis.from_url をモックにする）。
"""

import json
import logging
import threading
from unittest.mock import MagicMock, patch

import pytest
import redis

import lab_lounge.bus as bus_mod
from lab_lounge import degradation
from lab_lounge.events import build_system_degraded, validate_event


class _Clock:
    """差し替える時計。advance で進める。"""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


@pytest.fixture
def clock(monkeypatch) -> _Clock:
    """degradation の時計を、テストが進める時計にする。"""
    fake = _Clock()
    monkeypatch.setattr(degradation, "_monotonic", fake)
    return fake


@pytest.fixture
def sent() -> list[dict]:
    """記録係の publisher を登録し、送られた payload の一覧を返す。"""
    payloads: list[dict] = []

    def publisher(event_type: str, payload: dict) -> None:
        assert event_type == "system.degraded"
        payloads.append(payload)

    degradation.configure(publisher)
    return payloads


def _payload(kind: str, count: int, model: str | None = None, status: int | None = None) -> dict:
    return {"kind": kind, "count": count, "model": model, "status": status}


# ─── 始まりと回復 ─────────────────────────────────────────────────


class TestFirstFailureAndRecovery:
    def test_first_failure_is_sent_at_once(self, clock, sent):
        """0 → 1 はすぐ送る。payload は 4 項目だけ。"""
        degradation.record_failure("agent_fallback", model="gpt-5.5", status=400)

        assert sent == [_payload("agent_fallback", 1, "gpt-5.5", 400)]

    def test_recovery_sends_count_zero_once(self, clock, sent):
        """回復は count 0（model と status は null）を 1 回だけ送る。V2 はそれで帯を消す。"""
        degradation.record_failure("tts_error", model="irodori", status=None)
        degradation.record_ok("tts_error")
        degradation.record_ok("tts_error")

        assert sent == [_payload("tts_error", 1, "irodori"), _payload("tts_error", 0)]
        assert "tts_error" not in degradation.snapshot()

    def test_ok_without_failure_sends_nothing(self, sent):
        degradation.record_ok("tts_error")

        assert sent == []

    def test_ok_without_failure_does_not_take_the_lock(self):
        """失敗が無ければロックを取らずに戻る。bus の publish が成功するたびに通る道なので、軽く保つ。

        WHY monkeypatch を使わない: conftest の autouse の後始末（degradation.reset）がロックを取る。
        monkeypatch はその後で戻すので、差し替えたままの _lock で後始末が落ちる。ここで先に戻す。
        """

        class _Forbidden:
            def __enter__(self):
                raise AssertionError("失敗が無いのにロックを取った")

            def __exit__(self, *_args):
                return False

        original = degradation._lock
        degradation._lock = _Forbidden()
        try:
            degradation.record_ok("publish_fail")
            degradation.record_ok("tts_error")
        finally:
            degradation._lock = original

    def test_new_streak_after_recovery_is_sent_at_once(self, clock, sent):
        degradation.record_failure("refusal", model="claude-sonnet-4-6")
        degradation.record_ok("refusal")
        degradation.record_failure("refusal", model="claude-sonnet-4-6")

        assert sent[-1] == _payload("refusal", 1, "claude-sonnet-4-6")
        assert len(sent) == 3


# ─── 続く間の間引き ───────────────────────────────────────────────


class TestThrottle:
    def test_continuing_failures_are_sent_at_most_every_30_seconds(self, clock, sent):
        """続く間は 30 秒に 1 回まで。送るときは、そこまでの連続の回数を載せる。

        WHY: C2 はすべてのイベントを保存する。毎回送ると、障害の間だけで数百件が正史に積もる。
        """
        degradation.record_failure("agent_fallback", model="gpt-5.5")
        clock.advance(10)
        degradation.record_failure("agent_fallback", model="gpt-5.5")
        clock.advance(19.9)
        degradation.record_failure("agent_fallback", model="gpt-5.5")
        assert len(sent) == 1

        clock.advance(0.1)
        degradation.record_failure("agent_fallback", model="gpt-5.5")

        assert sent == [_payload("agent_fallback", 1, "gpt-5.5"), _payload("agent_fallback", 4, "gpt-5.5")]

    def test_latest_model_and_status_are_sent(self, clock, sent):
        degradation.record_failure("router_none", model="claude-haiku-4-5", status=429)
        degradation.record_failure("router_none", model="claude-haiku-4-5", status=429)
        clock.advance(30)
        degradation.record_failure("router_none", model="claude-haiku-4-5", status=529)

        assert sent[-1] == _payload("router_none", 3, "claude-haiku-4-5", 529)

    def test_kinds_are_throttled_separately(self, clock, sent):
        """間引きは種類ごと。ほかの種類の送信で、始まりの知らせが遅れない。"""
        degradation.record_failure("agent_fallback")
        degradation.record_failure("tts_error")

        assert [p["kind"] for p in sent] == ["agent_fallback", "tts_error"]


@pytest.mark.parametrize("kind", ["router_none", "filler_none"])
class TestNoisyKinds:
    """router_none と filler_none は、2 回続いてから送る（1 回だけの失敗は普段も起きうる）。"""

    def test_single_failure_is_not_sent(self, clock, sent, kind):
        degradation.record_failure(kind, model="gpt-5.4-mini")

        assert sent == []
        assert degradation.snapshot()[kind] == {"count": 1, "model": "gpt-5.4-mini", "status": None, "sent": False}

    def test_second_failure_is_sent(self, clock, sent, kind):
        degradation.record_failure(kind, model="gpt-5.4-mini")
        degradation.record_failure(kind, model="gpt-5.4-mini", status=429)

        assert sent == [_payload(kind, 2, "gpt-5.4-mini", 429)]

    def test_single_failure_then_ok_sends_nothing(self, clock, sent, kind):
        """帯を出していない連続の回復は送らない（消す帯が無い。C2 に無駄な 0 を積まない）。"""
        degradation.record_failure(kind)
        degradation.record_ok(kind)

        assert sent == []
        assert kind not in degradation.snapshot()


# ─── tick ─────────────────────────────────────────────────────────


class TestTick:
    def test_tick_resends_after_60_seconds(self, clock, sent):
        """続いている帯は 60 秒ごとに送り直す（V2 は 180 秒更新の無い帯を消すため）。"""
        degradation.record_failure("agent_fallback", model="gpt-5.5", status=400)
        clock.advance(59.9)
        degradation.tick()
        assert len(sent) == 1

        clock.advance(0.1)
        degradation.tick()

        assert sent == [_payload("agent_fallback", 1, "gpt-5.5", 400)] * 2

    def test_tick_and_failures_share_the_window(self, clock, sent):
        """tick で送った直後の失敗は、30 秒の間引きに入る（同じ種類を続けて送らない）。"""
        degradation.record_failure("agent_fallback")
        clock.advance(60)
        degradation.tick()
        clock.advance(10)
        degradation.record_failure("agent_fallback")

        assert len(sent) == 2

    def test_tick_skips_a_streak_that_was_never_sent(self, clock, sent):
        degradation.record_failure("router_none")
        clock.advance(120)
        degradation.tick()

        assert sent == []

    def test_tick_skips_publish_fail(self, clock, sent):
        """publish_fail は Redis が戻るまで送らない。tick でも送らない。"""
        degradation.record_failure("publish_fail")
        clock.advance(120)
        degradation.tick()

        assert sent == []

    def test_tick_without_failures_does_nothing(self, sent):
        degradation.tick()

        assert sent == []


# ─── publish_fail ─────────────────────────────────────────────────


class TestPublishFail:
    def test_failures_are_recorded_but_not_sent(self, clock, sent):
        for _ in range(3):
            degradation.record_failure("publish_fail")

        assert sent == []
        assert degradation.snapshot()["publish_fail"]["count"] == 3

    def test_first_success_sends_the_count_once(self, clock, sent):
        """戻って最初の成功で、失った件数を 1 回だけ送る。回復の 0 は送らない（V2 の 180 秒の失効で消える）。"""
        for _ in range(3):
            degradation.record_failure("publish_fail")
        degradation.record_ok("publish_fail")
        degradation.record_ok("publish_fail")

        assert sent == [_payload("publish_fail", 3)]
        assert "publish_fail" not in degradation.snapshot()

    def test_counting_start_is_logged_once(self, clock, sent, caplog):
        """Redis が止まっている間は帯が出ないので、L2 のログに 1 回だけ残す。"""
        caplog.set_level(logging.WARNING, logger="lab_lounge.degradation")
        for _ in range(3):
            degradation.record_failure("publish_fail")

        lines = [r.getMessage() for r in caplog.records if "publish_fail" in r.getMessage()]
        assert len(lines) == 1


class TestOwnPublishIsNotCounted:
    """degradation 自身の publish の中で起きた bus の失敗と成功は、publish_fail に数えない（再入しない）。"""

    def test_failure_inside_own_publish_is_ignored(self, clock):
        def publisher(_event_type: str, _payload: dict) -> None:
            degradation.record_failure("publish_fail")
            raise redis.ConnectionError("down")

        degradation.configure(publisher)
        degradation.record_failure("tts_error")

        assert "tts_error" in degradation.snapshot()
        assert "publish_fail" not in degradation.snapshot()

    def test_success_inside_own_publish_does_not_flush_publish_fail(self, clock):
        """自分の publish の成功で publish_fail の回数を送ると、送信の中で送信が入れ子になる。次の本流の publish に任せる。"""
        calls: list[dict] = []

        def publisher(_event_type: str, payload: dict) -> None:
            calls.append(payload)
            degradation.record_ok("publish_fail")

        degradation.record_failure("publish_fail")
        degradation.record_failure("publish_fail")
        degradation.configure(publisher)
        degradation.record_failure("tts_error")

        assert calls == [_payload("tts_error", 1)]
        assert degradation.snapshot()["publish_fail"]["count"] == 2

    def test_publisher_error_does_not_reach_the_caller(self, clock, caplog):
        """帯を送れなくても、呼び出し元（失敗の except の中にいることが多い）へ例外を出さない。"""

        def publisher(_event_type: str, _payload: dict) -> None:
            raise RuntimeError("publisher が壊れた")

        degradation.configure(publisher)
        degradation.record_failure("pipeline_error")

        assert degradation.snapshot()["pipeline_error"]["sent"] is True
        assert any("system.degraded を送れませんでした" in r.getMessage() for r in caplog.records)


# ─── 値と種類 ─────────────────────────────────────────────────────


class TestValues:
    def test_unknown_kind_is_logged_and_ignored(self, sent, caplog):
        """打ち間違いで例外にしない（失敗の except の中で呼ばれるため）。ERROR に残し、記録しない。"""
        degradation.record_failure("router_nnone", model="x")
        degradation.record_ok("router_nnone")

        assert sent == []
        assert "router_nnone" not in degradation.snapshot()
        assert any(r.levelno == logging.ERROR and "router_nnone" in r.getMessage() for r in caplog.records)

    def test_model_and_status_are_cleaned_before_sending(self, clock, sent):
        """形の合わない model と、int でない status は null にする（C2 の正史に崩れた値を残さない）。"""
        degradation.record_failure("tts_error", model="モデル 1", status="429")

        assert sent == [_payload("tts_error", 1)]

    def test_every_kind_is_accepted(self, clock, sent):
        for kind in degradation.KINDS:
            degradation.record_failure(kind)
            degradation.record_failure(kind)

        assert set(degradation.snapshot()) == set(degradation.KINDS)
        assert len(degradation.KINDS) == 13
        # 声の道の 3 種は末尾に足した。前からの種類の順は変えない（点検の行に出す順）
        assert degradation.KINDS[-3:] == ("voice_studio_down", "voice_sender_down", "voice_studio_missed")

    @pytest.mark.parametrize("model, expected", [
        ("claude-haiku-4-5", "claude-haiku-4-5"),
        ("models/gemini-3.1-flash-lite", "models/gemini-3.1-flash-lite"),
        ("ft:gpt-5.4-mini:org:name", "ft:gpt-5.4-mini:org:name"),
        (" gpt-5.5 ", "gpt-5.5"),
        ("a" * 80, "a" * 64),
        ("gpt 5", None),
        ("みみ", None),
        ("", None),
        (None, None),
        (5, None),
    ])
    def test_clean_model(self, model, expected):
        assert degradation.clean_model(model) == expected

    @pytest.mark.parametrize("status, expected", [
        (429, 429), (100, 100), (599, 599), (99, None), (600, None), ("429", None), (True, None), (None, None),
    ])
    def test_clean_status(self, status, expected):
        assert degradation.clean_status(status) == expected


class TestHttpStatusOf:
    """例外から HTTP の status だけを取り出す（文面は読まない）。"""

    @staticmethod
    def _error(**attrs) -> Exception:
        exc = Exception("文面は読まない")
        for name, value in attrs.items():
            setattr(exc, name, value)
        return exc

    def test_status_code_attribute(self):
        assert degradation.http_status_of(self._error(status_code=429)) == 429

    def test_code_attribute(self):
        assert degradation.http_status_of(self._error(code=503)) == 503

    def test_response_status_code(self):
        assert degradation.http_status_of(self._error(response=MagicMock(status_code=502))) == 502

    def test_follows_the_cause(self):
        try:
            try:
                raise self._error(status_code=401)
            except Exception as inner:
                raise RuntimeError("包み直した") from inner
        except RuntimeError as outer:
            assert degradation.http_status_of(outer) == 401

    @pytest.mark.parametrize("attrs", [{}, {"code": 5}, {"code": "INVALID_ARGUMENT"}, {"status_code": True}])
    def test_none_when_not_http(self, attrs):
        assert degradation.http_status_of(self._error(**attrs)) is None

    def test_none_for_none(self):
        assert degradation.http_status_of(None) is None

    def test_real_anthropic_error(self):
        anthropic = pytest.importorskip("anthropic")
        httpx = pytest.importorskip("httpx")
        response = httpx.Response(429, request=httpx.Request("POST", "http://127.0.0.1/v1/messages"))
        exc = anthropic.RateLimitError("rate limited", response=response, body=None)

        assert degradation.http_status_of(exc) == 429

    def test_real_openai_error(self):
        openai = pytest.importorskip("openai")
        httpx = pytest.importorskip("httpx")
        response = httpx.Response(400, request=httpx.Request("POST", "http://127.0.0.1/v1/chat/completions"))
        exc = openai.BadRequestError("bad request", response=response, body=None)

        assert degradation.http_status_of(exc) == 400

    def test_real_google_error(self):
        errors = pytest.importorskip("google.genai.errors")
        exc = errors.ClientError(429, {"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED"}})

        assert degradation.http_status_of(exc) == 429


class TestThreads:
    def test_concurrent_failures_are_all_counted(self, clock, sent):
        """録音、再生、Agent の各スレッドから同時に呼ばれても、回数を取りこぼさない。"""
        barrier = threading.Barrier(8)

        def worker() -> None:
            barrier.wait()
            for _ in range(200):
                degradation.record_failure("tts_error")

        threads = [threading.Thread(target=worker) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert degradation.snapshot()["tts_error"]["count"] == 1600
        assert len(sent) == 1  # 時計を止めているので、始まりの 1 回だけ


class TestConfigureFlushesPending:
    """登録の前に記録した失敗 (起動の途中の OBS など) は、登録した時点ですぐ送る。"""

    def test_pending_failures_are_sent_on_configure(self, clock):
        degradation.record_failure("obs_disconnected")
        degradation.record_failure("router_none")   # 1 回だけ (2 回続く規則に届かない)
        degradation.record_failure("publish_fail")  # Redis が戻るまで送らない
        sent: list[dict] = []

        degradation.configure(lambda _event_type, payload: sent.append(payload))

        assert sent == [_payload("obs_disconnected", 1)]
        degradation.record_ok("obs_disconnected")
        assert sent[-1] == _payload("obs_disconnected", 0), "送った扱いになっていない (回復を送らない)"

    def test_already_sent_streaks_are_not_resent(self, clock, sent):
        degradation.record_failure("tts_error")
        degradation.configure(lambda _event_type, payload: sent.append(payload))

        assert sent == [_payload("tts_error", 1)]


class TestClearLeftovers:
    """起動のときに、前の L2 が残した帯を消す（止めた L2 は回復を送れず、V2 に 180 秒残るため）。"""

    def test_every_kind_is_cleared_once(self, clock, sent):
        degradation.clear_leftovers()

        assert sent == [_payload(kind, 0) for kind in degradation.KINDS]
        assert degradation.snapshot() == {}, "消す知らせを、失敗として数えている"

    def test_running_streaks_keep_their_band(self, clock):
        """起動の途中で失敗した OBS など、この L2 で続いている種類の帯は消さない。"""
        degradation.record_failure("obs_disconnected")
        sent: list[dict] = []
        degradation.configure(lambda _event_type, payload: sent.append(payload))

        degradation.clear_leftovers()

        assert sent[0] == _payload("obs_disconnected", 1)
        assert [p["kind"] for p in sent[1:]] == [k for k in degradation.KINDS if k != "obs_disconnected"]

    def test_failure_after_clearing_is_sent_as_usual(self, clock, sent):
        """消した後に始まった失敗は、いつもどおりすぐ帯になり、回復でまた消える。"""
        degradation.clear_leftovers()
        sent.clear()

        degradation.record_failure("voice_sender_down", model="voicevox")
        degradation.record_ok("voice_sender_down")

        assert sent == [_payload("voice_sender_down", 1, "voicevox"), _payload("voice_sender_down", 0)]

    def test_stops_at_the_first_failed_send(self, clock, caplog):
        """Redis に届かないとき、種類の数だけ警告を並べない。例外も外へ出さない（起動を止めない）。"""
        calls: list[dict] = []

        def publisher(_event_type: str, payload: dict) -> None:
            calls.append(payload)
            raise redis.ConnectionError("down")

        degradation.configure(publisher)
        degradation.clear_leftovers()

        assert len(calls) == 1
        assert len([r for r in caplog.records if "system.degraded を送れませんでした" in r.getMessage()]) == 1


class TestReset:
    def test_reset_clears_state_and_publisher(self, clock, sent):
        degradation.record_failure("tts_error")
        degradation.reset()
        degradation.record_failure("tts_error")

        assert len(sent) == 1  # reset の後は publisher が外れている
        assert degradation.snapshot()["tts_error"]["count"] == 1


# ─── bus と組み合わせる ───────────────────────────────────────────


SAMPLE_EVENT = {
    "ver": "0.1",
    "event_id": "11111111-2222-4333-8444-555555555555",
    "ts": "2026-03-08T10:00:00.000Z",
    "stream_id": "stream-deg-001",
    "session_id": "sess-deg-001",
    "trace_id": "trace-deg-001",
    "type": "utterance.final",
    "source": "lab-lounge",
    "payload": {"text": "テスト"},
}


@pytest.fixture
def redis_client(monkeypatch):
    """bus が使う Redis のクライアントをモックにする。失敗の後の待ちは外す（毎回 XADD を試す）。"""
    monkeypatch.setenv("L2_BUS_RETRY_AFTER_SEC", "0")
    client = MagicMock()
    client.xadd.return_value = b"1-0"
    with patch.object(bus_mod.redis, "from_url", return_value=client):
        yield client


def _through_bus(event_type: str, payload: dict) -> None:
    """run_loop と同じ形の publisher（envelope を組んで bus から送る）。"""
    assert event_type == "system.degraded"
    bus_mod.publish(build_system_degraded(
        payload["kind"], payload["count"], payload["model"], payload["status"],
        stream_id="stream-deg-001", session_id="sess-deg-001", trace_id="trace-deg-001",
    ))


class TestBusCountsPublishFail:
    def test_failed_publishes_are_sent_once_after_recovery(self, redis_client, clock, sent):
        redis_client.xadd.side_effect = [redis.ConnectionError("down"), redis.TimeoutError("slow"), b"1-0", b"2-0"]
        for _ in range(2):
            with pytest.raises(redis.RedisError):
                bus_mod.publish(SAMPLE_EVENT)
        assert sent == []

        bus_mod.publish(SAMPLE_EVENT)
        bus_mod.publish(SAMPLE_EVENT)

        assert sent == [_payload("publish_fail", 2)]

    def test_backoff_rejections_are_counted_too(self, redis_client, monkeypatch):
        """待ちの間に接続を試さずに諦めた publish も、event を失ったので数える。"""
        monkeypatch.setenv("L2_BUS_RETRY_AFTER_SEC", "5")
        redis_client.xadd.side_effect = redis.ConnectionError("down")
        for _ in range(3):
            with pytest.raises(redis.ConnectionError):
                bus_mod.publish(SAMPLE_EVENT)

        assert redis_client.xadd.call_count == 1
        assert degradation.snapshot()["publish_fail"]["count"] == 3

    def test_rejected_command_is_counted(self, redis_client):
        redis_client.xadd.side_effect = redis.ResponseError("OOM command not allowed")
        with pytest.raises(redis.ResponseError):
            bus_mod.publish(SAMPLE_EVENT)

        assert degradation.snapshot()["publish_fail"]["count"] == 1

    def test_code_errors_are_not_counted(self, redis_client):
        """JSON にできない event はコードの誤り。Redis の障害の帯に混ぜない。"""
        with pytest.raises(TypeError):
            bus_mod.publish({**SAMPLE_EVENT, "payload": {"text": object()}})

        assert "publish_fail" not in degradation.snapshot()

    def test_config_errors_are_not_counted(self, redis_client, monkeypatch):
        monkeypatch.setenv("L2_BUS_SOCKET_TIMEOUT_SEC", "abc")
        with pytest.raises(ValueError):
            bus_mod.publish(SAMPLE_EVENT)

        assert "publish_fail" not in degradation.snapshot()

    def test_own_publish_through_bus_is_not_counted(self, redis_client, clock):
        """帯を Redis へ送る publish の失敗は publish_fail に数えない（数えると、送るたびに数えて送る輪になる）。"""
        redis_client.xadd.side_effect = redis.ConnectionError("down")
        degradation.configure(_through_bus)

        degradation.record_failure("agent_fallback", model="gpt-5.5")

        assert "agent_fallback" in degradation.snapshot()
        assert "publish_fail" not in degradation.snapshot()

    def test_degraded_event_reaches_redis_in_the_schema(self, redis_client, clock):
        degradation.configure(_through_bus)

        degradation.record_failure("tts_error", model="irodori-vd", status=None)

        (call,) = redis_client.xadd.call_args_list
        event = json.loads(call.args[1]["event"])
        validate_event(event)
        assert event["type"] == "system.degraded"
        assert event["payload"] == _payload("tts_error", 1, "irodori-vd")
