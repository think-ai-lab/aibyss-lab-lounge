"""
test_voice_paths_wiring.py — 声の道の状態と、合成の入口、呼び出し側、run_loop、点検とのつなぎのテスト

判定そのものは test_voice_paths.py が見る。ここでは、合成の入口（tts.synthesize）は本物のまま、その 1 つ下の
provider を差し替えて、失敗が帯まで届くかを確かめる。
"""

import dataclasses
import json
import logging
import socket
import threading
import time
import wave
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from lab_lounge import degradation, preflight, tts, voice_paths
from lab_lounge.characters import get_character

_SECRET = "だれにも見せない本文"


def _bands() -> dict[str, tuple[int, str | None]]:
    """いま出ている帯の {種類: (count, model)}。"""
    return {kind: (s["count"], s["model"]) for kind, s in degradation.snapshot().items()}


def _result(speaker: str = "mimi") -> tts.TTSResult:
    return tts.TTSResult("file:///tmp/a.wav", 100, "v", "wav", 24000, speaker)


@pytest.fixture
def providers(monkeypatch):
    """全 provider を差し替える。providers.fail に入れた声（speaker）だけが失敗する。"""
    state = SimpleNamespace(fail={}, calls=[])

    def fake(text, *, voice, output_dir, speaker="", on_chunk_ready=None, **kwargs):
        state.calls.append(speaker)
        if speaker in state.fail:
            raise state.fail[speaker]
        on_chunk_ready("file:///tmp/a.wav", text, True, speaker)
        return _result(speaker)

    for name in tts._PROVIDERS:
        monkeypatch.setitem(tts._PROVIDERS, name, fake)
    return state


# ─── 合成の入口 ───────────────────────────────────────────────────


class TestEntrance:
    def test_failure_keeps_the_exception_and_carries_the_judgement(self, providers):
        voice_paths.begin_turn()
        boom = RuntimeError("元の文")
        providers.fail["mimi"] = boom
        with pytest.raises(RuntimeError, match="元の文") as caught:
            tts.synthesize("こんにちは", provider="irodori_vd", voice="mimi", speaker="mimi", kind="main")
        assert caught.value is boom
        failure = voice_paths.failure_of(boom)
        assert (failure.path, failure.voice, failure.kind, failure.chunks) == ("studio", "mimi", "main", 0)
        assert _bands() == {"voice_studio_missed": (1, "mimi")}

    def test_success_clears_the_band(self, providers):
        voice_paths.begin_turn()
        providers.fail["mimi"] = RuntimeError("x")
        with pytest.raises(RuntimeError):
            tts.synthesize("a", provider="irodori_vd", voice="mimi", speaker="mimi")
        providers.fail.clear()
        tts.synthesize("a", provider="irodori_vd", voice="mimi", speaker="mimi")
        assert _bands() == {}

    def test_unwatched_provider_has_no_judgement_and_no_band(self, providers):
        voice_paths.begin_turn()
        providers.fail["x"] = RuntimeError("x")
        with pytest.raises(RuntimeError) as caught:
            tts.synthesize("a", provider="voicepeak", voice="Asumi Ririse", speaker="x")
        assert voice_paths.failure_of(caught.value) is None and _bands() == {}

    def test_unresponsive_path_fails_without_calling_the_provider(self, providers, monkeypatch):
        monkeypatch.setattr(voice_paths, "_is_responding", lambda path: False)
        for _ in range(2):
            voice_paths._watch_once(voice_paths._state, ["studio"], threading.Event())
        voice_paths.begin_turn()
        with pytest.raises(voice_paths.VoicePathUnavailable) as caught:
            tts.synthesize("a", provider="irodori_vd", voice="mimi", speaker="mimi", kind="main")
        assert providers.calls == []
        failure = voice_paths.failure_of(caught.value)
        assert (failure.scope, failure.result, failure.counted) == ("path", "connection", True)
        tts.synthesize("a", provider="voicevox", voice="89", speaker="octamaid")  # もう片方の道は動く
        assert providers.calls == ["octamaid"]

    def test_chunks_are_counted_without_a_callback(self, monkeypatch):
        """フィラーは on_chunk_ready を渡さない。それでも「途中で切れた」を見分けられる。"""

        def broken_after_one(text, *, on_chunk_ready, **kwargs):
            on_chunk_ready("u", "1 切れ目", False, "mimi")
            raise RuntimeError("2 切れ目で止まった")

        monkeypatch.setitem(tts._PROVIDERS, "irodori_vd", broken_after_one)
        voice_paths.begin_turn()
        with pytest.raises(RuntimeError) as caught:
            tts.synthesize("a", provider="irodori_vd", voice="mimi", speaker="mimi", kind="filler")
        assert voice_paths.failure_of(caught.value).chunks == 1

    def test_voice_lines_never_hold_the_text(self, providers, caplog):
        """記録に本文を残さない。例外の文に本文が混ざっていても同じ。"""
        caplog.set_level(logging.DEBUG, logger="lab_lounge.voice_paths")
        voice_paths.begin_turn("t")
        text = json.dumps({"response": _SECRET, "pose": "neutral"}, ensure_ascii=False)
        tts.synthesize(text, provider="irodori_vd", voice="mimi", speaker="mimi", kind="main")
        providers.fail["mimi"] = RuntimeError(f"HTTP 500: {_SECRET}")
        with pytest.raises(RuntimeError):
            tts.synthesize(text, provider="irodori_vd", voice="mimi", speaker="mimi", kind="main")
        # 見るのは voice_paths の行だけ。tts の「TTS 開始」は、前から本文の頭を出している（ログの設定しだいで混ざる）。
        rows = [r.getMessage() for r in caplog.records if r.name == "lab_lounge.voice_paths"]
        assert sum(row.startswith("VOICE SYNTH ") for row in rows) == 2
        assert any(row.startswith("VOICE STATE ") for row in rows)
        assert not any(_SECRET in row for row in rows)
        assert f" chars={len(_SECRET)} " in rows[0]  # JSON の飾りは数えない
        assert " chunks=1 " in rows[0] and " result=ok " in rows[0]


# ─── 本物の HTTP の失敗（偽のサーバ）────────────────────────────────


@pytest.fixture
def serve(monkeypatch):
    """1 本ずつ決まった応答を返す偽のサーバを立て、両方の道の URL をそこへ向ける。"""
    opened: list[socket.socket] = []

    def start(raw: bytes) -> None:
        listener = socket.create_server(("127.0.0.1", 0))
        opened.append(listener)

        def loop() -> None:
            while True:
                try:
                    conn, _ = listener.accept()
                except OSError:
                    return
                with conn:
                    # 要求を読み切ってから返す。残したまま閉じると、応答の前に接続が切れて見える。
                    head = b""
                    while b"\r\n\r\n" not in head:
                        head += conn.recv(65536)
                    head, _, body = head.partition(b"\r\n\r\n")
                    length = next(
                        (int(h.split(b":")[1]) for h in head.split(b"\r\n") if h.lower().startswith(b"content-length")), 0,
                    )
                    while len(body) < length:
                        body += conn.recv(65536)
                    conn.sendall(raw)

        threading.Thread(target=loop, daemon=True).start()
        url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        monkeypatch.setenv("L2_TTS_IRODORI_URL", url)
        monkeypatch.setenv("L2_TTS_VOICEVOX_URL", url)

    yield start
    for listener in opened:
        listener.close()


@pytest.fixture
def voices(tmp_path, monkeypatch):
    """ミミ様の声だけがある voices.json。"""
    path = tmp_path / "voices.json"
    path.write_text(json.dumps({"common": {}, "voices": {"mimi": {"caption": "声", "seed": 1}}}), encoding="utf-8")
    monkeypatch.setenv("L2_IRODORI_VOICES_JSON", str(path))


def _http(status: str, body: bytes, *, length: int | None = None) -> bytes:
    size = len(body) if length is None else length
    return f"HTTP/1.1 {status}\r\nContent-Length: {size}\r\nConnection: close\r\n\r\n".encode() + body


def _wav() -> bytes:
    buffer = BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(24000)
        out.writeframes(b"\x00\x00" * 2400)
    return buffer.getvalue()


class TestRealHttpFailures:
    def _synth(self, tmp_path, provider: str, voice: str, speaker: str):
        voice_paths.begin_turn()
        with pytest.raises(Exception) as caught:  # noqa: B017, PT011 - 型は道ごとに違う。見るのは判定
            tts.synthesize("声", provider=provider, voice=voice, speaker=speaker, output_dir=str(tmp_path), kind="main")
        return voice_paths.failure_of(caught.value)

    @pytest.mark.parametrize("provider, voice, speaker, band", [
        ("irodori_vd", "mimi", "mimi", "voice_studio_down"),
        ("voicevox", "89", "octamaid", "voice_sender_down"),
    ])
    def test_a_reply_cut_in_the_middle_is_the_path(self, tmp_path, voices, serve, provider, voice, speaker, band):
        """応答の途中で切れた（IncompleteRead）のは、サーバが落ちた形。1 回で道の不調にする。"""
        serve(_http("200 OK", b"RIFF", length=10000))
        failure = self._synth(tmp_path, provider, voice, speaker)
        assert (failure.scope, failure.result) == ("path", "connection")
        assert set(_bands()) == {band}

    def test_http_500_is_only_that_voice(self, tmp_path, voices, serve):
        serve(_http("500 Internal Server Error", b'{"error": "x"}'))
        failure = self._synth(tmp_path, "irodori_vd", "mimi", "mimi")
        assert (failure.scope, failure.result, failure.status) == ("voice", "http", 500)
        assert degradation.snapshot()["voice_studio_missed"]["status"] == 500

    def test_a_voice_missing_from_the_definitions_is_only_that_voice(self, tmp_path, voices, serve):
        serve(_http("200 OK", _wav()))
        failure = self._synth(tmp_path, "irodori_vd", "chisame", "chisame")
        assert (failure.scope, failure.result) == ("voice", "config")
        tts.synthesize("声", provider="irodori_vd", voice="mimi", speaker="mimi", output_dir=str(tmp_path))
        assert _bands() == {"voice_studio_missed": (1, "chisame")}

    @pytest.mark.parametrize("provider, voice, speaker", [
        ("irodori_vd", "mimi", "mimi"), ("voicevox", "89", "octamaid"),
    ])
    def test_a_stopped_server_is_the_path(self, tmp_path, voices, provider, voice, speaker):
        failure = self._synth(tmp_path, provider, voice, speaker)  # 既定の URL。conftest が拒否を返す
        assert (failure.scope, failure.result) == ("path", "connection")

    def test_a_silent_server_is_a_timeout(self, tmp_path, voices, monkeypatch):
        with socket.create_server(("127.0.0.1", 0)) as silent:  # 受け付けるが、何も返さない
            monkeypatch.setenv("L2_TTS_IRODORI_URL", f"http://127.0.0.1:{silent.getsockname()[1]}")
            monkeypatch.setenv("L2_TTS_IRODORI_TIMEOUT_SEC", "0.2")
            failure = self._synth(tmp_path, "irodori_vd", "mimi", "mimi")
        assert (failure.scope, failure.result) == ("path", "timeout")


# ─── 呼び出し側（種別と声のキー、tts_error）──────────────────────────


def _as_voicepeak(monkeypatch, *slugs: str) -> None:
    """登録のキャラを、見張らない声（VOICEPEAK）に替える。"""
    from lab_lounge import characters

    for slug in slugs:
        monkeypatch.setitem(
            characters.CHARACTER_REGISTRY, slug,
            dataclasses.replace(get_character(slug), tts_provider="voicepeak", tts_voice="Asumi Ririse"),
        )


class TestCallers:
    def _tts_node(self, tmp_path, provider: str):
        from lab_lounge.graph import _tts_node

        common = {"stream_id": "s", "session_id": "ss-voice-wiring", "trace_id": "t"}
        event_id = "11111111-2222-4333-8444-555555555555"
        with patch("lab_lounge.bus.publish"), patch("lab_lounge.obs.set_pose"):
            return _tts_node({
                "common": common, "llm_text": "こんにちは", "character_slug": "mimi", "degraded": None,
                "events": [{"event_id": event_id}, {"event_id": event_id}], "use_real_tts": True,
                "tts_provider": provider, "tts_voice": "mimi", "tts_speaker": "mimi",
                "tts_output_dir": str(tmp_path), "on_tts_chunk_ready": lambda *a: None, "on_pose_ready": lambda *a: None,
            })

    def test_main(self, tmp_path, providers):
        voice_paths.begin_turn()
        providers.fail["mimi"] = RuntimeError("x")
        self._tts_node(tmp_path, "irodori_vd")
        assert _bands() == {"voice_studio_missed": (1, "mimi")}
        providers.fail.clear()
        self._tts_node(tmp_path, "irodori_vd")
        assert _bands() == {}

    def test_main_with_an_unwatched_voice_is_still_tts_error(self, tmp_path, providers):
        voice_paths.begin_turn()
        providers.fail["mimi"] = RuntimeError("x")
        self._tts_node(tmp_path, "voicepeak")
        assert _bands() == {"tts_error": (1, "voicepeak")}
        providers.fail.clear()
        self._tts_node(tmp_path, "voicepeak")
        assert _bands() == {}

    def test_phrase(self, tmp_path, providers, monkeypatch, caplog):
        from lab_lounge.filler import DegradedLine, prepare_degraded_audio

        caplog.set_level(logging.INFO, logger="lab_lounge.voice_paths")
        voice_paths.begin_turn()
        providers.fail["octamaid"] = RuntimeError("x")
        assert prepare_degraded_audio("octamaid", DegradedLine(text="失礼"), tmp_path) is None
        assert _bands() == {"voice_sender_down": (1, "voicevox")}
        assert any(" voice=octamaid " in r.getMessage() and " kind=phrase " in r.getMessage() for r in caplog.records)

        _as_voicepeak(monkeypatch, "sakura")
        providers.fail["sakura"] = RuntimeError("x")
        prepare_degraded_audio("sakura", DegradedLine(text="失礼"), tmp_path)
        assert _bands()["tts_error"] == (1, "voicepeak")
        providers.fail.pop("sakura")
        prepare_degraded_audio("sakura", DegradedLine(text="失礼"), tmp_path)
        assert "tts_error" not in _bands()

    @pytest.mark.parametrize("slug", ["mimi", "octamaid"])
    def test_a_watched_phrase_leaves_the_tts_error_of_another_voice(self, tmp_path, providers, slug):
        """見張る声で定型句が作れても、見張らない声（VOICEPEAK など）の不調の帯は消えない。"""
        from lab_lounge.filler import DegradedLine, prepare_degraded_audio

        degradation.record_failure("tts_error", model="voicepeak")
        voice_paths.begin_turn()
        assert prepare_degraded_audio(slug, DegradedLine(text="失礼"), tmp_path) is not None
        assert providers.calls == [slug]
        assert _bands() == {"tts_error": (1, "voicepeak")}

    @pytest.fixture
    def collab(self, tmp_path, monkeypatch):
        """mimi が chisame に聞く協働を 1 回流す関数を返す（LLM は差し替え、声は providers が決める）。"""
        from lab_lounge.mcp_servers.ask_character import (
            _ask_character_impl, reset_ask_character_context, set_ask_character_context, wait_bg_tts_complete,
        )

        monkeypatch.setenv("L2_USE_REAL_TTS", "true")
        common = {"stream_id": "s", "session_id": "ss-voice-wiring-collab", "trace_id": "t"}

        def run() -> str:
            set_ask_character_context(
                on_tts_chunk=MagicMock(), tts_output_dir=str(tmp_path), caller_slug="mimi", common=dict(common),
            )
            try:
                with patch("lab_lounge.pipeline._publish_bubble"), \
                        patch("lab_lounge.mcp_servers.ask_character._generate_intro", return_value="ちさめ、聞かせて"), \
                        patch("lab_lounge.mcp_servers.ask_character._run_collaboration_agent", return_value="ダイオウイカ"):
                    answer = _ask_character_impl("chisame", "好きな生き物は？")
                    wait_bg_tts_complete(common["session_id"], timeout=5)
                return answer
            finally:
                reset_ask_character_context()

        return run

    def test_intro_and_target_kinds(self, collab, providers, caplog):
        caplog.set_level(logging.INFO, logger="lab_lounge.voice_paths")
        voice_paths.begin_turn()
        collab()
        rows = [dict(p.split("=", 1) for p in r.getMessage().split()[2:]) for r in caplog.records
                if r.getMessage().startswith("VOICE SYNTH ")]
        assert [(row["voice"], row["kind"], row["chunks"]) for row in rows] == [
            ("mimi", "intro", "1"), ("chisame", "target", "1"),
        ]

    def test_a_watched_collaboration_leaves_the_tts_error_of_another_voice(self, collab, providers):
        """導入も答えも見張る声で作れた協働。どちらの成功でも、見張らない声の不調の帯は消えない。"""
        degradation.record_failure("tts_error", model="voicepeak")
        voice_paths.begin_turn()
        collab()
        assert providers.calls == ["mimi", "chisame"]
        assert _bands() == {"tts_error": (1, "voicepeak")}

    def test_both_voices_of_a_collaboration_failing_is_the_path(self, collab, providers):
        voice_paths.begin_turn()
        providers.fail = {"mimi": RuntimeError("x"), "chisame": RuntimeError("y")}
        collab()
        assert _bands() == {"voice_studio_down": (1, "irodori_vd")}

    def test_collaboration_with_unwatched_voices_is_still_tts_error(self, collab, providers, monkeypatch):
        _as_voicepeak(monkeypatch, "mimi", "chisame")
        voice_paths.begin_turn()
        providers.fail = {"mimi": RuntimeError("x"), "chisame": RuntimeError("y")}
        collab()
        assert _bands() == {"tts_error": (2, "voicepeak")}
        providers.fail = {}
        collab()
        assert _bands() == {}

    def test_filler_failure_is_counted_with_the_slug(self, providers, tmp_path, monkeypatch, caplog):
        """その場で作るフィラー（LLM の独り言）。声の失敗でフィラーのスレッドは止まらず、帯には出る。"""
        from lab_lounge import filler

        caplog.set_level(logging.INFO, logger="lab_lounge.voice_paths")
        voice_paths.begin_turn()
        providers.fail["mimi"] = RuntimeError("x")
        stop, failed = threading.Event(), threading.Event()

        def generate(*_args, **_kwargs):
            # 2 本目（待ちが長いときの独り言）を作り始めたら、そこで終わらせる
            if failed.is_set():
                stop.set()
            failed.set()
            return "考え中ですわ"

        real_wait = threading.Event.wait
        monkeypatch.setattr(stop, "wait", lambda timeout=None: real_wait(stop, 0), raising=False)
        monkeypatch.setattr(filler, "_generate_filler_text", generate)
        monkeypatch.setattr(
            filler, "select_filler_path", lambda slug, category="opener", last_index=-1: (tmp_path / "a.wav", 0),
        )
        # 声の失敗の後は、作り置きの声を飛ばし、2 本目の独り言まで進まない。ここでは数え方だけを見るので、鳴らしたことにする
        monkeypatch.setattr(filler, "should_skip_ready_made", lambda slug, kind: False)
        with patch("lab_lounge.audio_io.play_audio_file"), patch("time.sleep"):
            filler.run_filler_loop("mimi", stop)

        def synth_rows() -> list[str]:
            return [r.getMessage() for r in caplog.records if r.getMessage().startswith("VOICE SYNTH ")]

        # 2 本目は別のスレッドで作る。輪は止める合図で先に終わるので、行が出るまで待つ
        deadline = time.monotonic() + 5
        while len(synth_rows()) < 2 and time.monotonic() < deadline:
            real_wait(threading.Event(), 0.01)
        rows = synth_rows()
        assert len(rows) == 2 and all(" voice=mimi " in row and " kind=filler " in row for row in rows)
        assert [" counted=yes" in row for row in rows] == [True, False]  # 同じターンの 2 つ目
        assert _bands() == {"voice_studio_missed": (1, "mimi")}


# ─── run_loop ─────────────────────────────────────────────────────


class TestRunLoop:
    @pytest.fixture
    def loop(self, monkeypatch):
        """録音と STT を通らない continuous の経路で、run_loop を回す。

        events:   起きたことを順に残す
        traces:   run_pipeline が受け取った trace_id と、その時に voice_paths が持っていた trace_id の組
        outcomes: run_pipeline が順に投げる例外（空なら成功）
        timeouts: 起動の待ちを、はじめの何回、時間切れ（None）にするか

        WHY 待ちの回数に上限: run_loop は、失敗したターンを max_turns に数えない。偽の pipeline がいつも失敗する形に
             壊れると終わらないので、上限で KeyboardInterrupt を投げて必ず終わらせ、後始末でテストを赤にする。
             同じ理由で、偽の pipeline の中では比べない（assert も「失敗したターン」として受け止められてしまう）。
        """
        from lab_lounge import run_loop as mod
        from lab_lounge.wake_word import WakeWordResult

        events: list = []
        traces: list[tuple] = []
        outcomes: list = []
        state = SimpleNamespace(run=mod.run_loop, mod=mod, events=events, traces=traces, outcomes=outcomes, timeouts=0)
        max_listens = 5

        class Listener:
            listens = 0

            def listen_once(self, timeout_seconds):
                self.listens += 1
                events.append("listen")
                if self.listens > max_listens:
                    events.append("listen.limit")
                    raise KeyboardInterrupt
                if self.listens <= state.timeouts:
                    return None
                return WakeWordResult(keyword="さくら", character_slug="sakura", keyword_index=0, transcript="さくら、聞こえますか")

            def cleanup(self):
                events.append("listener.cleanup")

        monkeypatch.setattr(mod, "_init_listener", lambda **kwargs: (Listener(), "continuous"))
        monkeypatch.setattr(mod, "publish", lambda event: None)
        monkeypatch.setattr(mod, "play_audio_file", lambda url: True)
        monkeypatch.setattr(mod, "_run_filler_safe", lambda *a: events.append(("filler", voice_paths.current_turn())))
        monkeypatch.setattr(voice_paths, "start_watch", lambda: events.append("start_watch"))
        monkeypatch.setattr(voice_paths, "stop_watch", lambda: events.append("stop_watch"))

        def pipeline(text, **kwargs):
            events.append(("pipeline", voice_paths.current_turn()))
            traces.append((kwargs["trace_id"], voice_paths._state.trace_id))
            outcome = outcomes.pop(0) if outcomes else None
            if outcome is not None:
                raise outcome
            return SimpleNamespace(speaker="sakura", events=[])

        monkeypatch.setattr(mod, "run_pipeline", pipeline)
        yield state
        assert "listen.limit" not in events, "run_loop が、終わるはずの所で終わらなかった"

    def test_running_bands_are_resent_every_round_before_waiting(self, loop, monkeypatch):
        """続いている帯の送り直しは、起動を待つ前に、毎周する（だれも話さない間も、帯を消さないため）。

        ダミーの TTS では見守りが動かないので、送り直すのはここだけになる。
        """
        monkeypatch.setattr(voice_paths, "tick", lambda: loop.events.append("tick"))
        loop.timeouts = 2
        loop.run(max_turns=1, wake_backend="continuous", skip_playback=True)
        assert [e for e in loop.events if e in ("tick", "listen")] == ["tick", "listen"] * 3

    def test_the_turn_starts_before_the_filler_and_a_failed_turn_counts(self, loop, monkeypatch):
        """失敗で終わったターンも番号を進める（フィラーのスレッドは、もう新しい番号を見ている）。"""
        monkeypatch.setattr(loop.mod, "_queue_degraded_line", lambda *a: "")
        loop.outcomes.append(RuntimeError("ターンが壊れた"))
        loop.run(max_turns=1, wake_backend="continuous")
        assert sorted(e for e in loop.events if isinstance(e, tuple)) == [
            ("filler", 1), ("filler", 2), ("pipeline", 1), ("pipeline", 2),
        ]
        assert len(loop.traces) == 2
        assert all(given and given == held for given, held in loop.traces)

    @pytest.mark.parametrize("real, watched", [("true", True), ("false", False), (None, False)])
    def test_watch_runs_only_with_real_tts_and_is_stopped(self, loop, monkeypatch, real, watched):
        if real is not None:
            monkeypatch.setenv("L2_USE_REAL_TTS", real)
        loop.run(max_turns=1, wake_backend="continuous", skip_playback=True)
        assert ("start_watch" in loop.events) is watched
        assert loop.events[-2:] == ["stop_watch", "listener.cleanup"]

    @pytest.mark.parametrize("end", [KeyboardInterrupt(), SystemExit(1)])
    def test_watch_is_stopped_however_the_loop_ends(self, loop, end):
        loop.outcomes.append(end)
        try:
            loop.run(max_turns=1, wake_backend="continuous", skip_playback=True)
        except SystemExit:
            pass
        assert "stop_watch" in loop.events


# ─── 有料の点検 ────────────────────────────────────────────────────


class TestPreflight:
    @pytest.fixture
    def capture(self):
        return SimpleNamespace(
            mark=lambda: 0, messages_since=lambda mark: [], problem_counts=lambda mark: (0, 0),
            note_exception=lambda *a: None,
        )

    def _detail(self, report, name: str) -> tuple[str, str]:
        (check,) = [c for c in report.checks if c.name == name]
        return check.status, check.detail

    def _pipeline(self, capture, slug: str) -> tuple[str, str]:
        """声を 1 回作る偽の run_pipeline で、pipeline/<slug> を流す。失敗は本番と同じく握りつぶす。"""

        def fake(*_args, **_kwargs):
            char = get_character(slug)
            try:
                tts.synthesize("声", provider=char.tts_provider, voice=char.tts_voice, speaker=slug, kind="main")
            except RuntimeError:
                pass
            return SimpleNamespace(speaker=slug, events=[
                {"type": "tts.done", "payload": {"text": "こんにちは", "duration_ms": 100}},
            ])

        report = preflight.Report()
        with patch("lab_lounge.pipeline.run_pipeline", fake):
            preflight.check_pipeline(report, capture, get_character(slug), "preflight-x", None, required=True)
        return self._detail(report, f"pipeline/{slug}")

    def test_a_voice_failure_in_the_pipeline_is_found(self, capture, providers):
        providers.fail = {"mimi": RuntimeError("x"), "octamaid": RuntimeError("x")}
        status, detail = self._pipeline(capture, "mimi")
        assert status == "FAIL" and "voice_studio_missed" in detail
        status, detail = self._pipeline(capture, "mimi")  # 続けて流しても、束ねで見落とさない
        assert status == "FAIL" and "voice_studio_down" in detail
        status, detail = self._pipeline(capture, "octamaid")
        assert status == "FAIL" and "voice_sender_down" in detail

    def test_a_working_voice_stays_green(self, capture, providers):
        assert self._pipeline(capture, "mimi")[0] == "PASS"

    def test_a_voice_failure_in_the_collaboration_is_found(self, capture, providers):
        providers.fail["chisame"] = RuntimeError("x")

        def invoke(*_args, **_kwargs):
            try:
                tts.synthesize("声", provider="irodori_vd", voice="chisame", speaker="chisame", kind="target")
            except RuntimeError:
                pass
            return {"messages": [], "structured_response": SimpleNamespace(response="まとめ")}

        report = preflight.Report()
        with patch("lab_lounge.graph._build_agent_graph", return_value=object()), \
                patch("lab_lounge.graph._invoke_agent_with_timeout", invoke), \
                patch("lab_lounge.mcp_servers.ask_character._ask_character_impl", return_value="応答"):
            preflight.check_collab(report, capture, get_character("sakura"), get_character("chisame"), "x", None)
        status, detail = self._detail(report, "collab/sakura->chisame")
        assert status == "FAIL" and "voice_studio_missed" in detail
