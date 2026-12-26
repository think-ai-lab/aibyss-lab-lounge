"""
test_voice_paths.py — 声の道の状態（判定、束ね、帳簿、見守り、試し合成）のテスト

合成の入口（tts.synthesize）や呼び出し側とのつなぎは test_voice_paths_wiring.py が見る。
ここでは voice_paths だけを動かし、時計は差し替えて、窓や間隔を待たずに確かめる。
"""

import http.client
import json
import logging
import random
import threading
import time
import urllib.error
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace

import pytest

from lab_lounge import degradation, voice_paths
from lab_lounge.voice_paths import SENDER, STUDIO

_PROVIDER = {STUDIO: "irodori_vd", SENDER: "voicevox"}


@pytest.fixture
def clock(monkeypatch):
    """voice_paths の時計。clock.now を進めて、窓や間隔を待たずに確かめる。"""
    fake = SimpleNamespace(now=1000.0)
    monkeypatch.setattr(voice_paths, "_monotonic", lambda: fake.now)
    return fake


@pytest.fixture
def sent():
    """帯として送られた (kind, count, model) を順に集める。"""
    payloads: list[dict] = []
    degradation.configure(lambda _type, payload: payloads.append(payload))
    return payloads


def _attempt(voice: str, kind: str, path: str) -> voice_paths.Attempt:
    return voice_paths.Attempt(provider=_PROVIDER[path], voice=voice, kind=kind, chars=5)


def _ok(voice: str = "mimi", kind: str = "main", path: str = STUDIO) -> None:
    _attempt(voice, kind, path).succeeded()


def _fail(voice: str = "mimi", exc: Exception | None = None, kind: str = "main", path: str = STUDIO):
    """声の失敗を 1 回起こし、例外から読んだ判定を返す。既定の例外は、接続の失敗ではないもの。"""
    exc = exc or RuntimeError("合成の失敗")
    _attempt(voice, kind, path).failed(exc)
    return voice_paths.failure_of(exc)


def _refused() -> Exception:
    return urllib.error.URLError(ConnectionRefusedError("拒否"))


def _bands() -> dict[str, tuple[int, str | None]]:
    """いま出ている帯の {種類: (count, model)}。"""
    return {kind: (s["count"], s["model"]) for kind, s in degradation.snapshot().items()}


def _states(caplog) -> list[str]:
    """VOICE STATE の行から「単位 出来事」だけを順に取り出す。"""
    rows = []
    for record in caplog.records:
        message = record.getMessage()
        if message.startswith("VOICE STATE "):
            pairs = dict(part.split("=", 1) for part in message.split()[2:])
            rows.append(f"{pairs['unit']} {pairs['event']}")
    return rows


# ─── 道とターン ───────────────────────────────────────────────────


class TestPathsAndTurns:
    @pytest.mark.parametrize("provider, path", [
        ("irodori_vd", "studio"), ("voicevox", "sender"),
        ("voicepeak", None), ("edge_tts", None), ("知らない", None), ("", None), (None, None),
    ])
    def test_path_of(self, provider, path):
        assert voice_paths.path_of(provider) == path

    def test_turn_numbers_go_up_and_start_as_none(self):
        assert voice_paths.current_turn() is None
        assert [voice_paths.begin_turn("t-1"), voice_paths.begin_turn()] == [1, 2]
        assert voice_paths.current_turn() == 2

    def test_reset_forgets_everything(self):
        voice_paths.begin_turn()
        _fail()
        voice_paths.reset()
        fresh = voice_paths.snapshot()
        assert fresh["turn"] is None and fresh["marks"] == [] and fresh["ledgers"] == {}
        assert not fresh["paths"][STUDIO]["down"]


# ─── 失敗の分け方 ─────────────────────────────────────────────────


def _wrapped(inner: Exception) -> Exception:
    """irodori の形（RuntimeError(...) from exc）に包む。"""
    try:
        try:
            raise inner
        except Exception as exc:
            raise RuntimeError("irodori サイドカーの失敗") from exc
    except RuntimeError as outer:
        return outer


def _in_context(inner: Exception) -> Exception:
    """from なしで、except の中で別の例外になった形（__context__ だけがつながる）。"""
    try:
        try:
            raise inner
        except Exception:
            raise RuntimeError("後始末で別の例外")  # noqa: B904
    except RuntimeError as outer:
        return outer


def _http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("http://127.0.0.1/x", code, "だめ", {}, None)


class TestClassification:
    @pytest.mark.parametrize("exc, scope, result, status", [
        (urllib.error.URLError("届かない"), "path", "connection", None),
        (_wrapped(_refused()), "path", "connection", None),
        (_in_context(ConnectionResetError("切れた")), "path", "connection", None),
        (TimeoutError("読み取り中の時間切れ"), "path", "timeout", None),
        (_wrapped(urllib.error.URLError(TimeoutError("接続の時間切れ"))), "path", "timeout", None),
        (http.client.IncompleteRead(b"x", 10), "path", "connection", None),
        (http.client.RemoteDisconnected("切れた"), "path", "connection", None),
        (voice_paths.VoicePathUnavailable("応答なし"), "path", "connection", None),
        (_http_error(500), "voice", "http", 500),
        (_wrapped(_http_error(503)), "voice", "http", 503),
        (ValueError("voices.json にありません"), "voice", "config", None),
        (FileNotFoundError("voices.json"), "voice", "config", None),
        (json.JSONDecodeError("読めない", "x", 0), "voice", "other", None),
        (RuntimeError("そのほか"), "voice", "other", None),
    ], ids=lambda value: type(value).__name__ if isinstance(value, Exception) else str(value))
    def test_first_failure_by_cause(self, exc, scope, result, status):
        """最初の 1 回の失敗。接続の失敗だけが、1 回で道の不調になる。"""
        voice_paths.begin_turn()
        failure = _fail(exc=exc)
        assert (failure.scope, failure.result, failure.status) == (scope, result, status)

    def test_an_unrelated_failure_being_handled_is_not_the_cause(self):
        """LLM の接続の失敗の後始末で定型句を合成し、声の設定の不備で落ちた形。声の道の接続の失敗にしない。"""
        voice_paths.begin_turn()
        try:
            raise ConnectionResetError("LLM の接続が切れた")
        except ConnectionResetError:
            attempt = _attempt("mimi", "phrase", STUDIO)
            try:
                raise ValueError("voices.json にありません")
            except ValueError as exc:
                assert isinstance(exc.__context__, ConnectionResetError)  # つながっていることの確かめ
                attempt.failed(exc)
                failure = voice_paths.failure_of(exc)
        assert (failure.scope, failure.result) == ("voice", "config")

    def test_the_exception_keeps_its_type_and_text(self):
        voice_paths.begin_turn()
        exc = RuntimeError("元の文")
        _fail(exc=exc)
        assert type(exc) is RuntimeError and str(exc) == "元の文"


# ─── 判定（studio）────────────────────────────────────────────────


class TestStudioJudgement:
    def test_first_failure_is_only_that_voice(self, sent):
        voice_paths.begin_turn()
        failure = _fail("chisame")
        assert (failure.scope, failure.unit, failure.told, failure.counted) == ("voice", "voice:chisame", False, True)
        assert _bands() == {"voice_studio_missed": (1, "chisame")}
        assert not voice_paths.is_down(STUDIO)

    def test_connection_failure_is_the_path_at_once(self, sent):
        voice_paths.begin_turn()
        failure = _fail("chisame", _refused())
        assert (failure.scope, failure.unit) == ("path", "studio")
        assert _bands() == {"voice_studio_down": (1, "irodori_vd")}

    def test_a_second_person_makes_it_the_path(self, sent):
        """間に別の人の声が作れていても、印の付いた人が残っていれば道の不調（だから 3 とは別の行）。"""
        voice_paths.begin_turn()
        _fail("chisame")
        _ok("sakura")
        voice_paths.begin_turn()
        assert _fail("mimi").scope == "path"
        assert [(p["kind"], p["count"]) for p in sent] == [
            ("voice_studio_missed", 1), ("voice_studio_missed", 0), ("voice_studio_down", 1),
        ]

    def test_a_second_person_in_the_same_turn_makes_it_the_path(self):
        voice_paths.begin_turn()
        _fail("chisame", kind="target")
        failure = _fail("mimi")
        assert failure.scope == "path" and failure.counted

    def test_the_same_person_again_without_any_success_is_the_path(self):
        voice_paths.begin_turn()
        _fail("mimi")
        voice_paths.begin_turn()
        assert _fail("mimi").scope == "path"
        assert _bands() == {"voice_studio_down": (1, "irodori_vd")}

    def test_the_same_person_again_after_another_voice_worked_stays_that_voice(self):
        """あいだに studio のだれかの声が作れていれば、道は生きている。帯の count だけが増える。"""
        voice_paths.begin_turn()
        _fail("mimi")
        _ok("sakura")
        voice_paths.begin_turn()
        assert _fail("mimi").scope == "voice"
        assert _bands() == {"voice_studio_missed": (2, "mimi")}

    def test_the_mark_is_renewed_at_each_counted_failure(self):
        """印は失敗のたびに付け直す。1 回目の後の成功を、3 回目の判定に使い回さない。"""
        voice_paths.begin_turn()
        _fail("mimi")
        _ok("sakura")
        voice_paths.begin_turn()
        _fail("mimi")
        voice_paths.begin_turn()
        assert _fail("mimi").scope == "path"

    def test_a_sender_success_is_not_a_studio_success(self):
        voice_paths.begin_turn()
        _fail("mimi")
        _ok("octamaid", path=SENDER)
        voice_paths.begin_turn()
        assert _fail("mimi").scope == "path"

    def test_failures_while_down_only_raise_the_count(self, sent):
        voice_paths.begin_turn()
        _fail("mimi", _refused())
        voice_paths.begin_turn()
        failure = _fail("sakura")
        assert failure.scope == "path"
        assert _bands() == {"voice_studio_down": (2, "irodori_vd")}
        assert voice_paths.snapshot()["marks"] == ["mimi", "sakura"]  # 不調の間も印は付く

    def test_own_success_clears_the_band_without_a_recovery_voice(self, sent):
        voice_paths.begin_turn()
        voice_paths.mark_told(_fail("mimi").unit)
        _ok("mimi")
        assert [(p["kind"], p["count"]) for p in sent] == [("voice_studio_missed", 1), ("voice_studio_missed", 0)]
        assert voice_paths.snapshot()["marks"] == []
        assert not voice_paths.recovery_reserved(STUDIO)

    def test_another_voice_does_not_clear_the_missed_band(self):
        voice_paths.begin_turn()
        _fail("mimi")
        _ok("sakura")
        assert _bands() == {"voice_studio_missed": (1, "mimi")}

    def test_recovery_clears_every_mark(self, sent):
        """道の回復で全員の印が消える。回復のあとに別の人が 1 回失敗しても、その人だけの不調。"""
        voice_paths.begin_turn()
        _fail("mimi", _refused())
        _fail("chisame")
        _ok("sakura")
        assert voice_paths.snapshot()["marks"] == [] and not voice_paths.is_down(STUDIO)
        assert _bands() == {}
        voice_paths.begin_turn()
        assert _fail("chisame").scope == "voice"

    def test_band_status_carries_the_http_status(self, sent):
        voice_paths.begin_turn()
        _fail("mimi", _wrapped(_http_error(503)))
        assert sent[0]["status"] == 503


class TestSenderJudgement:
    def test_every_counted_failure_is_the_path(self, sent):
        voice_paths.begin_turn()
        failure = _fail("octamaid", ValueError("voice が不正"), path=SENDER)
        assert (failure.scope, failure.unit) == ("path", "sender")
        assert _bands() == {"voice_sender_down": (1, "voicevox")}

    def test_paths_do_not_touch_each_other(self):
        """片方の声が作れても、もう片方の不調の帯は消えない（tts_error の 1 本では消えていた）。"""
        voice_paths.begin_turn()
        _fail("octamaid", path=SENDER)
        _fail("mimi", _refused())
        _ok("octamaid", path=SENDER)
        assert _bands() == {"voice_studio_down": (1, "irodori_vd")}
        _ok("mimi")
        assert _bands() == {}


# ─── 束ね ────────────────────────────────────────────────────────


class TestBundling:
    def test_filler_and_main_in_one_turn_count_once(self):
        voice_paths.begin_turn()
        assert _fail("mimi", kind="filler").counted
        main = _fail("mimi")
        assert not main.counted and main.is_main and main.scope == "voice"
        assert _bands() == {"voice_studio_missed": (1, "mimi")}

    def test_the_next_turn_makes_it_the_path(self):
        voice_paths.begin_turn()
        _fail("mimi", kind="filler")
        _fail("mimi")
        voice_paths.begin_turn()
        assert _fail("mimi", kind="filler").scope == "path"

    def test_only_the_filler_failed(self):
        voice_paths.begin_turn()
        _fail("mimi", kind="filler")
        _ok("mimi")
        assert _bands() == {}

    @pytest.mark.parametrize("voice, path, error, band", [
        ("mimi", STUDIO, RuntimeError, {"voice_studio_missed": (1, "mimi")}),
        ("mimi", STUDIO, _refused, {"voice_studio_down": (1, "irodori_vd")}),
        ("octamaid", SENDER, RuntimeError, {"voice_sender_down": (1, "voicevox")}),
    ])
    def test_a_failure_after_the_voice_worked_is_counted_again(self, voice, path, error, band):
        """同じターンの「失敗 → 作れた → 失敗」。最後の失敗の帯が出る。"""
        voice_paths.begin_turn()
        _fail(voice, error(), kind="filler", path=path)
        _ok(voice, kind="intro", path=path)
        assert _bands() == {}
        assert _fail(voice, error(), path=path).counted
        assert _bands() == band

    def test_a_success_from_the_previous_turn_also_counts_again(self):
        """背景のスレッドの声は、前のターンの番号で終わることがある。番号を問わずに外す。"""
        voice_paths.begin_turn()
        slow = _attempt("mimi", "intro", STUDIO)
        voice_paths.begin_turn()
        _fail("mimi", kind="filler")
        slow.succeeded()
        assert _fail("mimi").counted

    def test_a_recovery_by_another_voice_counts_everyone_again(self):
        """道の不調が、同じターンの別の人の声で直った後、同じ人がまた失敗した。"""
        voice_paths.begin_turn()
        _fail("mimi", _refused(), kind="filler")
        _ok("chisame")
        assert _bands() == {}
        assert _fail("mimi").counted
        assert _bands() == {"voice_studio_missed": (1, "mimi")}

    def test_a_success_does_not_uncount_someone_else(self):
        """道の不調でなければ、外すのは声が作れた本人の分だけ。もう片方の道の成功でも外れない。"""
        voice_paths.begin_turn()
        _fail("mimi", kind="filler")
        _ok("chisame")
        _ok("octamaid", path=SENDER)
        assert not _fail("mimi").counted

    def test_a_connection_failure_in_the_same_turn_makes_it_the_path(self, sent):
        """1 つ目が HTTP 500、2 つ目が時間切れ。数えないが、道の不調に上げる。"""
        voice_paths.begin_turn()
        _fail("mimi", _http_error(500), kind="filler")
        failure = _fail("mimi", TimeoutError())
        assert (failure.counted, failure.scope, failure.result) == (False, "path", "timeout")
        assert _bands() == {"voice_studio_down": (1, "irodori_vd")}
        _fail("mimi", TimeoutError())  # もう道の不調なので、増えない
        assert _bands() == {"voice_studio_down": (1, "irodori_vd")}

    @pytest.mark.parametrize("kind", ["probe", "preflight"])
    def test_an_uncounted_kind_does_not_make_it_the_path(self, kind):
        voice_paths.begin_turn()
        _fail("mimi")
        _fail("mimi", TimeoutError(), kind=kind)
        assert not voice_paths.is_down(STUDIO)

    def test_a_slow_filler_belongs_to_the_turn_it_started_in(self):
        """前のターンで始めたフィラーが、次のターンに入ってから失敗しても、次のターンの失敗にしない。"""
        voice_paths.begin_turn()
        slow = _attempt("mimi", "filler", STUDIO)
        _fail("mimi")
        voice_paths.begin_turn()
        exc = RuntimeError("遅れて失敗")
        slow.failed(exc)
        failure = voice_paths.failure_of(exc)
        assert (failure.turn, failure.counted, failure.scope) == (1, False, "voice")
        assert not voice_paths.is_down(STUDIO)

    @pytest.mark.parametrize("kind", ["probe", "preflight"])
    def test_probe_and_preflight_are_not_counted(self, kind):
        voice_paths.begin_turn()
        assert not _fail("mimi", _refused(), kind=kind).counted
        assert _bands() == {} and voice_paths.snapshot()["marks"] == []

    def test_failures_before_the_first_turn_are_not_counted(self):
        failure = _fail("mimi", _refused())
        assert (failure.counted, failure.turn) == (False, None)
        assert _bands() == {} and voice_paths.snapshot()["marks"] == []

    @pytest.mark.parametrize("kind", ["filler", "intro", "phrase", "notice", "recovery", "other"])
    def test_other_kinds_are_counted_but_are_not_the_main_voice(self, kind):
        voice_paths.begin_turn()
        failure = _fail("mimi", kind=kind)
        assert failure.counted and not failure.is_main


# ─── 帳簿（知らせた、復旧の声、再発の窓）────────────────────────────


def _break_studio():
    voice_paths.begin_turn()
    return _fail("mimi", _refused())


class TestLedger:
    def test_told_is_read_from_the_next_failure(self, clock):
        failure = _break_studio()
        assert not failure.told
        assert voice_paths.mark_told(failure.unit, scene="tell_studio_down") is True
        assert voice_paths.mark_told(failure.unit) is False  # 知らせるのは 1 人だけ
        assert not failure.told  # 判定は、失敗したその時のまま
        assert _break_studio().told

    def test_relapse_inside_the_window_is_the_same_trouble(self, clock, caplog):
        caplog.set_level(logging.INFO, logger="lab_lounge.voice_paths")
        voice_paths.mark_told(_break_studio().unit)
        _ok("mimi")
        clock.now += 180
        assert _break_studio().told
        assert _bands() == {"voice_studio_down": (1, "irodori_vd")}  # 表示は、窓に関係なく出る
        assert "studio relapse" in _states(caplog)

    def test_after_the_window_it_is_a_new_trouble(self, clock, caplog):
        caplog.set_level(logging.INFO, logger="lab_lounge.voice_paths")
        voice_paths.mark_told(_break_studio().unit)
        _ok("mimi")
        clock.now += 180.1
        assert not voice_paths.is_told(STUDIO)
        assert not _break_studio().told
        assert "studio relapse" not in _states(caplog)

    def test_the_window_comes_from_the_environment(self, clock, monkeypatch):
        monkeypatch.setenv("L2_VOICE_RELAPSE_WINDOW_SEC", "10")
        voice_paths.mark_told(_break_studio().unit)
        _ok("mimi")
        clock.now += 11
        assert not _break_studio().told

    @pytest.mark.parametrize("value", ["こわれた値", "nan", "-1", "inf", ""])
    def test_a_broken_window_falls_back_to_the_default(self, monkeypatch, value):
        monkeypatch.setenv("L2_VOICE_RELAPSE_WINDOW_SEC", value)
        monkeypatch.setenv("L2_VOICE_HEALTH_INTERVAL_SEC", value)
        assert (voice_paths._relapse_window_sec(), voice_paths._health_interval_sec()) == (180.0, 5.0)

    @pytest.mark.parametrize("after, told", [(180, True), (181, False)])
    def test_one_voice_has_its_own_window(self, clock, after, told):
        voice_paths.begin_turn()
        voice_paths.mark_told(_fail("chisame").unit)
        _ok("chisame")
        clock.now += after
        voice_paths.begin_turn()
        failure = _fail("chisame")
        assert (failure.scope, failure.told) == ("voice", told)

    def test_telling_one_unit_does_not_tell_another(self, clock):
        voice_paths.begin_turn()
        voice_paths.mark_told(_fail("chisame").unit)
        assert not _break_studio().told
        assert not voice_paths.is_told(SENDER)

    def test_one_voice_stays_told_through_a_path_trouble(self, clock):
        """一人だけ → 道の不調 → 回復 → また一人だけ。その人には、もう知らせてある（続きの文になる）。"""
        voice_paths.begin_turn()
        voice_paths.mark_told(_fail("mimi").unit)
        voice_paths.begin_turn()
        assert _fail("mimi").scope == "path"
        clock.now += 1000  # 不調の間は、窓の時計は進まない
        _ok("sakura")
        clock.now += 100
        voice_paths.begin_turn()
        failure = _fail("mimi")
        assert (failure.scope, failure.told) == ("voice", True)

    def test_an_untold_trouble_can_still_be_told_after_a_relapse(self, clock):
        _break_studio()
        _ok("mimi")
        clock.now += 10
        assert not _break_studio().told


class TestRecoveryReservation:
    def test_reserved_only_when_it_was_told(self, clock):
        _break_studio()
        _ok("mimi")
        assert not voice_paths.recovery_reserved(STUDIO)
        clock.now += 10
        voice_paths.mark_told(_break_studio().unit)
        assert not voice_paths.recovery_reserved(STUDIO)  # まだ直っていない
        _ok("mimi")
        assert voice_paths.recovery_reserved(STUDIO)

    def test_played_once_in_one_trouble(self, clock):
        voice_paths.mark_told(_break_studio().unit)
        _ok("mimi")
        assert voice_paths.claim_recovery(STUDIO) is True
        assert voice_paths.claim_recovery(STUDIO) is False  # 取れるのは 1 人だけ
        voice_paths.mark_recovery_played(STUDIO)
        clock.now += 10
        _break_studio()
        _ok("mimi")
        assert not voice_paths.recovery_reserved(STUDIO)

    def test_a_relapse_takes_the_reservation_away_until_the_next_recovery(self, clock, caplog):
        caplog.set_level(logging.INFO, logger="lab_lounge.voice_paths")
        voice_paths.mark_told(_break_studio().unit)
        _ok("mimi")
        clock.now += 10
        _break_studio()
        assert not voice_paths.claim_recovery(STUDIO)
        _ok("mimi")
        assert voice_paths.claim_recovery(STUDIO)
        assert _states(caplog) == [
            "studio down", "studio notice", "studio recovered", "studio recovery_reserved",
            "studio recovery_dropped", "studio relapse", "studio down", "studio recovered", "studio recovery_reserved",
        ]

    def test_a_reservation_outlives_the_window(self, clock):
        """次のターンが何分後でも、知らせた不調には「戻りました」と言う。「知らせた」のほうは、窓で切れる。"""
        voice_paths.mark_told(_break_studio().unit)
        _ok("mimi")
        clock.now += 1000
        assert not voice_paths.is_told(STUDIO)
        assert voice_paths.recovery_reserved(STUDIO) and voice_paths.claim_recovery(STUDIO)
        voice_paths.release_recovery(STUDIO)  # 間に合わずに持ち越しても、残る
        assert voice_paths.claim_recovery(STUDIO)
        voice_paths.mark_recovery_played(STUDIO)
        voice_paths.is_told(STUDIO)
        assert STUDIO not in voice_paths.snapshot()["ledgers"]  # 用が済めば、帳簿は消える

    def test_a_new_trouble_after_the_window_empties_the_old_reservation(self, clock, caplog):
        caplog.set_level(logging.INFO, logger="lab_lounge.voice_paths")
        voice_paths.mark_told(_break_studio().unit)
        _ok("mimi")
        clock.now += 1000
        assert not _break_studio().told
        assert not voice_paths.recovery_reserved(STUDIO)
        _ok("mimi")
        assert not voice_paths.recovery_reserved(STUDIO)  # 新しい不調は、まだ知らせていない
        assert "studio relapse" not in _states(caplog) and "studio recovery_dropped" in _states(caplog)

    @pytest.mark.parametrize("voice, path", [("mimi", STUDIO), ("octamaid", SENDER)])
    @pytest.mark.parametrize("after", [3, 1000])  # 1000: 帳簿がもう消えている
    def test_told_after_the_recovery_reserves_then(self, clock, voice, path, after):
        """知らせを作っている間に、道が回復した。"""
        voice_paths.begin_turn()
        unit = _fail(voice, _refused(), path=path).unit
        _ok(voice, path=path)
        clock.now += after
        assert not voice_paths.recovery_reserved(path)
        assert voice_paths.mark_told(unit) is True
        assert voice_paths.claim_recovery(path)
        voice_paths.mark_recovery_played(path)
        assert voice_paths.mark_told(unit) is False
        assert not voice_paths.recovery_reserved(path)

    def test_one_voice_has_no_recovery_voice(self, clock):
        voice_paths.begin_turn()
        unit = _fail("mimi").unit
        _ok("mimi")
        assert voice_paths.mark_told(unit) is True
        assert not voice_paths.snapshot()["ledgers"][unit]["reserved"]

    def test_told_again_while_an_old_reservation_remains(self, clock):
        """窓を過ぎた予約が残ったまま、また知らせた。予約は 1 つのまま。"""
        voice_paths.mark_told(_break_studio().unit)
        _ok("mimi")
        clock.now += 1000
        assert voice_paths.mark_told(STUDIO) is True
        assert voice_paths.is_told(STUDIO)
        assert voice_paths.claim_recovery(STUDIO) and not voice_paths.claim_recovery(STUDIO)

    def test_released_goes_back_and_dropped_does_not(self, clock):
        voice_paths.mark_told(_break_studio().unit)
        _ok("mimi")
        assert voice_paths.claim_recovery(STUDIO)
        voice_paths.release_recovery(STUDIO)
        assert voice_paths.claim_recovery(STUDIO)
        voice_paths.drop_recovery(STUDIO)
        assert not voice_paths.recovery_reserved(STUDIO)
        clock.now += 10
        _break_studio()
        _ok("mimi")
        assert voice_paths.recovery_reserved(STUDIO)  # 次に回復した時に、立て直す

    def test_release_after_a_new_failure_does_not_come_back(self, clock):
        """復旧の声そのものが作れなかった形。不調へ戻り、次に回復した時に予約し直される。"""
        voice_paths.begin_turn()
        voice_paths.mark_told(_fail("octamaid", path=SENDER).unit)
        _ok("octamaid", path=SENDER)
        assert voice_paths.claim_recovery(SENDER)
        voice_paths.begin_turn()
        _fail("octamaid", kind="recovery", path=SENDER)
        voice_paths.release_recovery(SENDER)
        assert not voice_paths.recovery_reserved(SENDER) and voice_paths.is_down(SENDER)
        _ok("octamaid", path=SENDER)
        assert voice_paths.recovery_reserved(SENDER)

    def test_a_voice_made_after_the_failure_shows_it_is_back(self, clock):
        """長い答えの最初の一切れができた時。判定はまだ「不調」でも、「戻りました」と言える。"""
        voice_paths.mark_told(_break_studio().unit)
        made_at = voice_paths.made_now()
        assert not voice_paths.is_back(STUDIO) and not voice_paths.claim_recovery(STUDIO)
        assert voice_paths.is_back(STUDIO, made_at)
        assert voice_paths.claim_recovery(STUDIO, made_at) and not voice_paths.claim_recovery(STUDIO, made_at)
        voice_paths.mark_recovery_played(STUDIO)
        assert voice_paths.said_recovered(STUDIO) and not voice_paths.claim_recovery(STUDIO, made_at)
        _ok("mimi")
        assert not voice_paths.recovery_reserved(STUDIO)  # 答えを作り終えた時に、もう一度予約されない

    def test_a_voice_made_before_the_failure_shows_nothing(self, clock):
        made_at = voice_paths.made_now()
        voice_paths.mark_told(_break_studio().unit)
        assert not voice_paths.is_back(STUDIO, made_at) and not voice_paths.claim_recovery(STUDIO, made_at)

    def test_not_claimed_when_it_was_never_told(self, clock):
        _break_studio()
        assert not voice_paths.claim_recovery(STUDIO, voice_paths.made_now())

    @pytest.mark.parametrize("released_first", [True, False])
    def test_not_said_before_the_answer_is_reserved_when_it_ends(self, clock, released_first):
        """答えの前に言えなかったら、答えを作り終えて直ったと分かった時に、予約が立つ。"""
        voice_paths.mark_told(_break_studio().unit)
        assert voice_paths.claim_recovery(STUDIO, voice_paths.made_now())
        steps = [lambda: voice_paths.release_recovery(STUDIO), lambda: _ok("mimi")]
        for step in steps if released_first else reversed(steps):
            step()
        assert voice_paths.recovery_reserved(STUDIO)

    def test_only_one_thread_gets_the_reservation(self):
        voice_paths.mark_told(_break_studio().unit)
        _ok("mimi")
        barrier, got = threading.Barrier(8), []

        def claim():
            barrier.wait(timeout=5)
            got.append(voice_paths.claim_recovery(STUDIO))

        threads = [threading.Thread(target=claim) for _ in range(8)]
        [t.start() for t in threads]
        [t.join(timeout=5) for t in threads]
        assert sorted(got) == [False] * 7 + [True]


# ─── 帯の順番 ─────────────────────────────────────────────────────


class TestBandOrder:
    def _run_while_first_publish_waits(self, first, second) -> list[int]:
        """first の帯を送っている途中で、別のスレッドが second を起こす。送り終わった count を順に返す。"""
        started, release, counts = threading.Event(), threading.Event(), []

        def publisher(_type, payload):
            if not started.is_set():
                started.set()
                assert release.wait(timeout=5)
            counts.append(payload["count"])

        degradation.configure(publisher)
        a = threading.Thread(target=first)
        a.start()
        assert started.wait(timeout=5)
        b = threading.Thread(target=second)
        b.start()
        b.join(timeout=5)
        assert not b.is_alive()  # 送るのが詰まっていても、別の声の合成は待たされない
        release.set()
        a.join(timeout=5)
        return counts

    def test_a_recovery_right_after_a_failure_ends_with_no_band(self):
        voice_paths.begin_turn()
        counts = self._run_while_first_publish_waits(lambda: _fail("mimi", _refused()), lambda: _ok("sakura"))
        assert counts == [1, 0]
        assert not voice_paths.is_down(STUDIO)

    def test_a_failure_right_after_a_recovery_ends_with_the_band(self):
        voice_paths.begin_turn()
        _fail("mimi", _refused())
        counts = self._run_while_first_publish_waits(
            lambda: _ok("mimi"), lambda: _fail("sakura", _refused()),
        )
        assert counts[-2:] == [0, 1]
        assert voice_paths.is_down(STUDIO)

    def test_a_resend_does_not_bring_back_a_cleared_band(self, monkeypatch):
        """続いている帯の送り直し（tick）の途中で回復しても、最後に届くのは回復。"""
        voice_paths.begin_turn()
        degradation.configure(lambda *_: None)
        _fail("mimi", _refused())
        later = time.monotonic() + 1000
        monkeypatch.setattr(degradation, "_monotonic", lambda: later)
        counts = self._run_while_first_publish_waits(voice_paths.tick, lambda: _ok("mimi"))
        assert counts == [1, 0]

    def test_many_threads_end_with_the_band_of_the_last_judgement(self, sent):
        rng = random.Random(7)
        plans = [[rng.random() < 0.5 for _ in range(40)] for _ in range(8)]
        voice_paths.begin_turn()

        def work(plan):
            for good in plan:
                voice_paths.begin_turn()
                _ok("mimi") if good else _fail("mimi", _refused())

        threads = [threading.Thread(target=work, args=(plan,)) for plan in plans]
        [t.start() for t in threads]
        [t.join(timeout=20) for t in threads]
        last = [p for p in sent if p["kind"] == "voice_studio_down"][-1]
        assert (last["count"] > 0) == voice_paths.is_down(STUDIO)
        assert ("voice_studio_down" in degradation.snapshot()) == voice_paths.is_down(STUDIO)

    def test_a_broken_band_does_not_stop_the_rest(self, monkeypatch, sent):
        voice_paths.begin_turn()
        monkeypatch.setattr(degradation, "record_failure", lambda *a, **k: 1 / 0)
        _fail("mimi", _refused())
        monkeypatch.undo()
        voice_paths.begin_turn()
        _fail("mimi", _refused())
        assert "voice_studio_down" in degradation.snapshot()


# ─── 話している間、帯を残す ─────────────────────────────────────────


class TestKeepingTheBand:
    @pytest.fixture(autouse=True)
    def _turn(self):
        voice_paths.begin_turn()
        voice_paths.begin_voices()

    def test_kept_until_the_voices_end(self):
        _fail("mimi", _refused())
        _ok("mimi", "probe")
        assert not voice_paths.is_down(STUDIO)  # 本当の状態は、直った時に変わる
        assert _bands() == {"voice_studio_down": (1, "irodori_vd")}
        assert voice_paths.band_of_voice("irodori_vd", "sakura") == "voice_studio_down"  # 作り置きの声も鳴らさない
        voice_paths.end_voices()
        assert _bands() == {} and voice_paths.band_of_voice("irodori_vd", "sakura") is None

    def test_one_voice(self):
        _fail("mimi")
        _ok("mimi", "probe")
        assert _bands() == {"voice_studio_missed": (1, "mimi")}
        assert voice_paths.band_of_voice("irodori_vd", "mimi") == "voice_studio_missed"
        assert voice_paths.band_of_voice("irodori_vd", "sakura") is None
        voice_paths.end_voices()
        assert _bands() == {}

    def test_still_down_when_the_voices_end(self):
        _fail("mimi", _refused())
        voice_paths.end_voices()
        assert _bands() == {"voice_studio_down": (1, "irodori_vd")}
        _ok("mimi")
        assert _bands() == {}

    def test_not_kept_for_a_filler_or_a_voice_that_was_cut_off(self):
        _fail("mimi", _refused(), kind="filler")
        _ok("mimi")
        assert _bands() == {}
        attempt = _attempt("mimi", "main", STUDIO)
        attempt.counting(None)()
        attempt.failed(_refused())
        assert _bands() == {"voice_studio_down": (1, "irodori_vd")}
        _ok("mimi", "probe")
        assert _bands() == {}

    def test_not_kept_when_it_failed_after_the_turn(self):
        """Agent の時間切れの後も動き続けた道具が、後から失敗した分。消す人がいないので残さない。"""
        late = _attempt("mimi", "target", STUDIO)
        voice_paths.end_voices()
        late.failed(_refused())
        _ok("mimi")
        assert _bands() == {}
        late = _attempt("mimi", "target", STUDIO)
        voice_paths.begin_turn()
        voice_paths.begin_voices()
        late.failed(_refused())
        _ok("mimi")
        assert _bands() == {}

    def test_the_next_turn_puts_away_what_was_left(self):
        _fail("mimi", _refused())
        _ok("mimi", "probe")
        voice_paths.begin_turn()
        assert _bands() == {}

    def test_one_band_when_it_becomes_the_whole_path(self):
        """残す理由も、道の帯へ移る。上がったのが、残さない種別の失敗でも。"""
        _fail("mimi")
        _ok("mimi", "probe")
        _fail("sakura", _refused(), kind="filler")
        assert _bands() == {"voice_studio_down": (1, "irodori_vd")}
        _ok("sakura", "probe")
        assert _bands() == {"voice_studio_down": (1, "irodori_vd")}
        voice_paths.end_voices()
        assert _bands() == {}

    def test_another_voice_takes_over_the_band(self):
        _fail("mimi")
        _ok("mimi", "probe")
        _fail("chisame")
        assert _bands() == {"voice_studio_missed": (2, "chisame")}
        voice_paths.end_voices()
        assert _bands() == {"voice_studio_missed": (2, "chisame")}

    def test_keep_band_only_while_it_is_down(self):
        assert voice_paths.keep_band(STUDIO, "x") is False
        _fail("mimi", _refused(), kind="filler")
        assert voice_paths.keep_band(STUDIO, "x") is True
        _ok("mimi")
        assert voice_paths.keep_band(STUDIO, "x") is False
        voice_paths.release_band("y")
        assert _bands() == {"voice_studio_down": (1, "irodori_vd")}
        voice_paths.release_band("x")
        assert _bands() == {}

    def test_two_reasons(self):
        """先の一言を言い終わっても、本編が届かなかった分の話が続いていれば残る。"""
        _fail("mimi", _refused(), kind="filler")
        voice_paths.keep_band(STUDIO, "x")
        _fail("mimi", _refused())
        _ok("mimi", "probe")
        voice_paths.release_band("x")
        assert _bands() != {}
        voice_paths.end_voices()
        assert _bands() == {}

    def test_hidden_when_the_voice_is_about_to_play(self):
        _fail("mimi", _refused())
        _ok("mimi", "probe")
        voice_paths.about_to_play(SENDER, "octamaid", voice_paths.made_now())
        voice_paths.about_to_play(None, "aruka", voice_paths.made_now())
        assert _bands() != {}
        voice_paths.about_to_play(STUDIO, "chisame", voice_paths.made_now())  # 同じ道の、ほかの人の声
        assert _bands() == {}

    def test_one_voice_is_hidden_only_by_that_voice(self):
        _fail("mimi")
        _ok("mimi", "probe")
        voice_paths.about_to_play(STUDIO, "chisame", voice_paths.made_now())
        assert _bands() != {}
        voice_paths.about_to_play(STUDIO, "mimi", voice_paths.made_now())
        assert _bands() == {}

    def test_a_voice_made_before_the_failure_hides_nothing(self):
        """協働の導入セリフが列で待っている間に、裏で相手の声が失敗した。"""
        intro = voice_paths.made_now()
        _fail("chisame", _refused(), kind="target")
        voice_paths.about_to_play(STUDIO, "mimi", intro)
        assert _bands() != {}

    def test_hidden_before_the_whole_text_is_made_and_shown_again(self):
        """長い答えの最初の一切れが聞こえた。残りが作れなければ、同じターンの 2 つ目で数えなくても、また出る。"""
        _fail("mimi", _refused(), kind="filler")
        attempt = _attempt("mimi", "main", STUDIO)
        attempt.counting(None)()
        voice_paths.about_to_play(STUDIO, "mimi", voice_paths.made_now())
        assert _bands() == {} and voice_paths.is_down(STUDIO)
        attempt.failed(_refused())
        assert _bands() == {"voice_studio_down": (1, "irodori_vd")}

    def test_words_made_before_a_failure_that_was_not_counted(self):
        """同じターンの 2 つ目の失敗でも、その前にできていた声では消えない。"""
        _fail("mimi", _refused(), kind="filler")
        attempt = _attempt("mimi", "main", STUDIO)
        attempt.counting(None)()
        first_words = voice_paths.made_now()
        attempt.failed(_refused())
        voice_paths.about_to_play(STUDIO, "mimi", first_words)
        assert _bands() == {"voice_studio_down": (1, "irodori_vd")}

    def test_keep_band_outside_the_voices(self):
        """再生しない呼び方では、消す人がいないので残さない。返す値は変わらない。"""
        voice_paths.end_voices()
        _fail("mimi", _refused())
        assert voice_paths.keep_band(STUDIO, "x") is True
        _ok("mimi")
        assert _bands() == {}


# ─── 見守り ───────────────────────────────────────────────────────


@pytest.fixture
def health(monkeypatch):
    """道のサーバの応答を、テストが決める。試し合成は始めさせない（TestProbe が見る）。"""
    up = {STUDIO: True, SENDER: True}
    monkeypatch.setattr(voice_paths, "_is_responding", lambda path: up[path])
    monkeypatch.setattr(voice_paths, "_maybe_probe", lambda state, path: None)
    return up


def _watch(*paths: str) -> None:
    """見守りを 1 周する。"""
    voice_paths._watch_once(voice_paths._state, list(paths or (STUDIO, SENDER)), threading.Event())


class TestHealthWatch:
    def test_two_misses_in_a_row_bring_the_band(self, health, sent):
        health[SENDER] = False
        _watch()
        assert _bands() == {} and not voice_paths.is_unresponsive(SENDER)
        _watch()
        assert _bands() == {"voice_sender_down": (1, "voicevox")}
        assert voice_paths.is_unresponsive(SENDER) and not voice_paths.is_unresponsive(STUDIO)
        _watch()
        assert _bands() == {"voice_sender_down": (1, "voicevox")}  # 見守りは、続きを数えない

    def test_one_miss_between_answers_is_ignored(self, health):
        for up in (False, True, False, True):
            health[STUDIO] = up
            _watch()
        assert _bands() == {} and not voice_paths.is_down(STUDIO)

    def test_synthesis_is_refused_without_trying(self, health):
        health[STUDIO] = False
        _watch(), _watch()
        with pytest.raises(voice_paths.VoicePathUnavailable):
            _attempt("mimi", "main", STUDIO).check_available()
        _attempt("octamaid", "main", SENDER).check_available()  # もう片方の道は試せる
        voice_paths.Attempt(provider="voicepeak", voice="x", kind="main", chars=1).check_available()

    def test_an_answer_alone_is_not_a_recovery(self, health):
        health[STUDIO] = False
        _watch(), _watch()
        health[STUDIO] = True
        _watch()
        assert not voice_paths.is_unresponsive(STUDIO)  # 合成は、また試せる
        assert voice_paths.is_down(STUDIO) and "voice_studio_down" in _bands()
        _ok("mimi")
        assert not voice_paths.is_down(STUDIO) and _bands() == {}

    def test_a_voice_that_worked_ends_unresponsive(self, health):
        """見守りが混み合いで取りこぼしていても、声が作れたなら、次の合成を止めない。"""
        health[STUDIO] = False
        _watch(), _watch()
        _ok("mimi")
        assert not voice_paths.is_unresponsive(STUDIO)

    def test_the_band_is_resent_every_round(self, health, sent, monkeypatch):
        """無音の間も、続いている帯が残るように送り直す（V2 は 180 秒更新の無い帯を消す）。"""
        voice_paths.begin_turn()
        _fail("mimi", _refused())
        later = time.monotonic() + 61
        monkeypatch.setattr(degradation, "_monotonic", lambda: later)
        _watch()
        assert [p["count"] for p in sent] == [1, 1]

    def test_health_is_logged_only_when_it_changes(self, health, caplog):
        caplog.set_level(logging.INFO, logger="lab_lounge.voice_paths")
        for up in (True, False, False, False, True, True):
            health[STUDIO] = up
            _watch(STUDIO)
        rows = [r.getMessage() for r in caplog.records if r.getMessage().startswith("VOICE HEALTH")]
        assert [row.split(" latency_s=")[0] for row in rows] == [
            "VOICE HEALTH path=studio up=no", "VOICE HEALTH path=studio up=yes",
        ]


class _Handler(BaseHTTPRequestHandler):
    """/health は 200、それ以外は 503 を返す。"""

    def do_GET(self):  # noqa: N802
        # 返事より先に書き留める。テストの側は返事が届いた時点で seen を見るので、後にすると、遅い機械で間に合わない
        self.server.seen.append(self.path)
        self.send_response(200 if self.path == "/health" else 503)
        self.send_header("Content-Length", "0")
        self.end_headers()

    def log_message(self, *args):
        pass


class TestHealthRequest:
    @pytest.fixture
    def server(self):
        httpd = HTTPServer(("127.0.0.1", 0), _Handler)
        httpd.seen = []
        thread = threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        thread.start()
        yield httpd
        httpd.shutdown()
        httpd.server_close()

    def test_urls_and_error_answers(self, server, monkeypatch):
        """irodori は /health、VOICEVOX は /version。エラーの応答でも、応答は応答。"""
        base = f"http://127.0.0.1:{server.server_port}/"
        monkeypatch.setenv("L2_TTS_IRODORI_URL", base)
        monkeypatch.setenv("L2_TTS_VOICEVOX_URL", base)
        assert voice_paths._is_responding(STUDIO) is True
        assert voice_paths._is_responding(SENDER) is True  # 503
        assert server.seen == ["/health", "/version"]

    @pytest.mark.parametrize("url", ["http://127.0.0.1:18080", "こわれた URL", ""])
    def test_unreachable_is_no_answer(self, monkeypatch, url):
        monkeypatch.setenv("L2_TTS_IRODORI_URL", url)
        assert voice_paths._is_responding(STUDIO) is False


class TestWatcherThread:
    def _threads(self) -> list[str]:
        return [t.name for t in threading.enumerate() if t.name == "voice-path-watch"]

    def test_runs_without_sleep_and_stops(self, health, monkeypatch):
        """待ちは Event.wait。time を差し替えたテストの中でも回り、止めればすぐ終わる。"""
        monkeypatch.setenv("L2_VOICE_HEALTH_INTERVAL_SEC", "0.01")
        monkeypatch.setattr(time, "sleep", lambda *_: pytest.fail("time.sleep で待っている"))
        health[STUDIO] = False
        assert voice_paths.start_watch([STUDIO]) is True
        assert voice_paths.start_watch([STUDIO]) is True  # 2 本目は始めない
        assert len(self._threads()) == 1
        deadline = time.monotonic() + 5
        while not voice_paths.is_unresponsive(STUDIO) and time.monotonic() < deadline:
            threading.Event().wait(0.01)
        assert voice_paths.is_unresponsive(STUDIO)
        voice_paths.stop_watch()
        assert self._threads() == []

    def test_a_long_interval_does_not_delay_the_stop(self, health, monkeypatch):
        monkeypatch.setenv("L2_VOICE_HEALTH_INTERVAL_SEC", "600")
        voice_paths.start_watch([STUDIO])
        started = time.monotonic()
        voice_paths.stop_watch()
        assert time.monotonic() - started < 2 and self._threads() == []

    def test_one_broken_round_does_not_end_the_watch(self, monkeypatch):
        monkeypatch.setenv("L2_VOICE_HEALTH_INTERVAL_SEC", "0.01")
        rounds, again = [], threading.Event()

        def once(*_args):
            rounds.append(1)
            if len(rounds) == 1:
                raise ValueError("1 周目だけ壊れる")
            again.set()

        monkeypatch.setattr(voice_paths, "_watch_once", once)
        voice_paths.start_watch([STUDIO])
        assert again.wait(timeout=5)

    def test_reset_stops_the_watch(self, health):
        voice_paths.start_watch([STUDIO])
        voice_paths.reset()
        assert self._threads() == []

    def test_no_used_path_means_no_watch(self, monkeypatch):
        """見張らない声だけで使う人に、使っていない道の不調を出さない。"""
        chars = [
            SimpleNamespace(slug="a", speaks=True, tts_provider="voicepeak"),
            SimpleNamespace(slug="b", speaks=False, tts_provider="irodori_vd"),  # 話さないキャラは数えない
        ]
        monkeypatch.setattr("lab_lounge.characters.get_all_characters", lambda: chars)
        assert voice_paths.used_paths() == []
        assert voice_paths.start_watch() is False
        assert self._threads() == []

    def test_only_the_used_path_is_watched(self, monkeypatch):
        chars = [SimpleNamespace(slug="a", speaks=True, tts_provider="irodori_vd")]
        monkeypatch.setattr("lab_lounge.characters.get_all_characters", lambda: chars)
        monkeypatch.setenv("L2_VOICE_HEALTH_INTERVAL_SEC", "0.01")
        asked: list[str] = []
        monkeypatch.setattr(voice_paths, "_is_responding", lambda path: asked.append(path) or False)
        voice_paths.start_watch()
        deadline = time.monotonic() + 5
        while len(asked) < 4 and time.monotonic() < deadline:
            threading.Event().wait(0.01)
        voice_paths.stop_watch()
        assert set(asked) == {STUDIO} and set(_bands()) == {"voice_studio_down"}

    def test_the_registry_uses_both_paths(self):
        assert voice_paths.used_paths() == [STUDIO, SENDER]


# ─── 試し合成 ─────────────────────────────────────────────────────


@pytest.fixture
def probes(monkeypatch, clock):
    """試し合成の tts.synthesize を差し替える。probes.calls に引数、probes.error で失敗させる。"""
    seen = SimpleNamespace(calls=[], error=None, hold=None)

    def fake(text, **kwargs):
        seen.calls.append({"text": text, **kwargs})
        if seen.hold is not None:
            seen.hold.wait(timeout=5)
        attempt = voice_paths.Attempt(
            provider=kwargs["provider"], voice=kwargs["speaker"], kind=kwargs["kind"], chars=len(text),
        )
        if seen.error is not None:
            attempt.failed(seen.error)
            raise seen.error
        attempt.succeeded()

    monkeypatch.setattr("lab_lounge.tts.synthesize", fake)
    monkeypatch.setattr(voice_paths, "_is_responding", lambda path: True)
    return seen


def _join_probes() -> None:
    for thread in threading.enumerate():
        if thread.name.startswith("voice-probe-"):
            thread.join(timeout=5)


class TestProbe:
    def test_a_probe_that_works_is_the_recovery(self, probes, caplog):
        caplog.set_level(logging.INFO, logger="lab_lounge.voice_paths")
        voice_paths.mark_told(_break_studio().unit)
        _watch()
        _join_probes()
        (call,) = probes.calls
        assert (call["kind"], call["provider"], call["voice"], call["speaker"]) == (
            "probe", "irodori_vd", "chisame", "chisame",  # ミミ様には印がある
        )
        assert not voice_paths.is_down(STUDIO) and _bands() == {}
        assert voice_paths.snapshot()["marks"] == []
        assert voice_paths.recovery_reserved(STUDIO)
        assert "studio probe_ok" in _states(caplog)

    def test_a_timeout_after_another_failure_in_the_turn_starts_the_probe(self, probes):
        voice_paths.begin_turn()
        _fail("mimi", _http_error(500), kind="filler")
        _watch()
        _join_probes()
        assert probes.calls == []  # 一人だけの不調では、試さない
        _fail("mimi", TimeoutError())
        _watch()
        _join_probes()
        assert len(probes.calls) == 1 and not voice_paths.is_down(STUDIO)

    def test_a_probe_that_fails_changes_nothing(self, probes):
        _break_studio()
        before = voice_paths.snapshot()
        probes.error = RuntimeError("まだ直っていない")
        _watch()
        _join_probes()
        assert len(probes.calls) == 1
        assert voice_paths.snapshot() == before
        assert _bands() == {"voice_studio_down": (1, "irodori_vd")}

    def test_every_fifteen_seconds(self, probes, clock):
        _break_studio()
        probes.error = RuntimeError("まだ")
        for step, expected in ((0, 1), (14.9, 1), (0.1, 2), (15, 3)):
            clock.now += step
            _watch()
            _join_probes()
            assert len(probes.calls) == expected

    def test_only_one_probe_per_path(self, probes, clock):
        voice_paths.begin_turn()
        _fail("mimi", _refused())
        _fail("octamaid", path=SENDER)
        probes.hold = threading.Event()
        for _ in range(3):
            _watch()
            clock.now += 20
        probes.hold.set()
        _join_probes()
        assert sorted(call["speaker"] for call in probes.calls) == ["chisame", "octamaid"]

    def test_no_probe_while_well_or_silent(self, probes, monkeypatch):
        _watch()
        assert probes.calls == []  # 不調でなければ試さない
        _break_studio()
        monkeypatch.setattr(voice_paths, "_is_responding", lambda path: False)
        _watch()  # 1 回だけの取りこぼしでも、応答の無い間は試さない
        _join_probes()
        assert probes.calls == []

    @pytest.mark.parametrize("worked, marked, expected", [
        ([], [], "mimi"),                                       # だれも作れていなければ、順の最初
        (["mimi", "sakura"], [], "sakura"),                     # 最後に作れた声
        (["sakura", "aruka"], [], "sakura"),                    # アルカは使わない
        (["mimi", "sakura"], ["sakura"], "mimi"),               # 最後に作れた声に印 → 順で、印の無い最初の声
        (["mimi", "chisame", "sakura"], ["sakura", "mimi"], "chisame"),
        (["sakura"], ["mimi", "chisame", "sakura"], "mimi"),    # 全員に印
        (["aruka"], ["mimi", "aruka"], "chisame"),
    ])
    def test_studio_voice(self, worked, marked, expected):
        last_ok = {voice: serial for serial, voice in enumerate(worked, 1)}
        assert voice_paths._probe_voice(STUDIO, last_ok, set(marked)) == expected

    def test_sender_voice(self):
        assert voice_paths._probe_voice(SENDER, {}, set()) == "octamaid"

    def test_no_voice_to_probe_with(self, monkeypatch, probes):
        """登録に候補の 3 人がいない構成。試し合成はせず、次に声が作れた時に回復する。"""
        chars = [SimpleNamespace(slug="aruka", speaks=True, tts_provider="irodori_vd")]
        monkeypatch.setattr("lab_lounge.characters.get_all_characters", lambda: chars)
        _break_studio()
        _watch(STUDIO)
        assert probes.calls == [] and voice_paths.is_down(STUDIO)
        _ok("aruka")
        assert not voice_paths.is_down(STUDIO)


# ─── 判定に付く値と、ログ ───────────────────────────────────────────


class TestFailureValueAndLogs:
    def test_chunks_and_unwatched(self):
        voice_paths.begin_turn()
        attempt = _attempt("mimi", "main", STUDIO)
        got: list = []
        on_chunk = attempt.counting(lambda *args: got.append(args))
        on_chunk("url", "文", False, "mimi")
        exc = RuntimeError("2 切れ目で止まった")
        attempt.failed(exc)
        assert voice_paths.failure_of(exc).chunks == 1 and got == [("url", "文", False, "mimi")]

        other = RuntimeError("見張らない声")
        voice_paths.Attempt(provider="voicepeak", voice="x", kind="main", chars=1).failed(other)
        assert voice_paths.failure_of(other) is None
        assert voice_paths.failure_of(None) is None and voice_paths.failure_of(ValueError()) is None

    def test_a_chunk_that_could_not_be_handed_over_is_not_counted(self):
        attempt = _attempt("mimi", "main", STUDIO)
        with pytest.raises(ZeroDivisionError):
            attempt.counting(lambda *args: 1 / 0)("url", "文", True, "mimi")
        assert attempt.chunks == 0

    def test_synth_line(self, caplog):
        caplog.set_level(logging.INFO, logger="lab_lounge.voice_paths")
        voice_paths.begin_turn("trace-9")
        _fail("mimi", _wrapped(_http_error(503)))
        (row,) = [r for r in caplog.records if r.getMessage().startswith("VOICE SYNTH ")]
        assert row.levelno == logging.INFO
        pairs = dict(part.split("=", 1) for part in row.getMessage().split()[2:])
        assert {k: v for k, v in pairs.items() if k != "total_s"} == {
            "voice": "mimi", "provider": "irodori_vd", "path": "studio", "kind": "main", "turn": "1",
            "trace": "trace-9", "chars": "5", "chunks": "0", "first_s": "-", "result": "http",
            "status": "503", "counted": "yes",
        }

    def test_unknown_kind_and_spaces_in_a_name(self, caplog):
        caplog.set_level(logging.INFO, logger="lab_lounge.voice_paths")
        voice_paths.Attempt(provider="voicepeak", voice="Asumi Ririse", kind="なぞ", chars=1).succeeded()
        message = caplog.records[-1].getMessage()
        assert "voice=Asumi_Ririse " in message and " kind=other " in message and " turn=- trace=- " in message
