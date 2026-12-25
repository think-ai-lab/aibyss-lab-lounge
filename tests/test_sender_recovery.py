"""
test_sender_recovery.py — オクタメイドの送り出しが直った後の「戻りました」のテスト（いつ、何の前に鳴るか）

run_loop の本物のループ、再生の側、run_pipeline、声の道の判定（voice_paths）を通し、その外側の LLM、TTS の provider、
音の再生だけを差し替える。見るのは、鳴らした順、カード、帳簿。
"""

import dataclasses
import functools
import json
import queue
import re
import threading
import time
from types import SimpleNamespace

import pytest

from lab_lounge import graph, run_loop, tts, voice_notices, voice_paths
from lab_lounge.character_status import CharacterStatus, CharacterStatusManager
from lab_lounge.characters import CHARACTER_REGISTRY, get_character
from lab_lounge.llm import LLMResult
from lab_lounge.run_loop import _SenderRecovery



def _voiced(line: str) -> list[tuple[str, str]]:
    """決まった言い方のうち、オクタメイドが声にする文（1 文 = 1 チャンク）。"""
    return [("octamaid", part) for part in re.split(r"(?<=。)", tts._extract_say_lines(line)) if part]


_RECOVERY = _voiced(voice_notices.LINE_SENDER_RECOVERED)
_FILLER = ("filler", "えっと")
_ANSWER = "まとめますわ。"
_NO_SERVER = ConnectionError("つながらない")  # 1 回で道の不調になる
_BAD_VOICE = RuntimeError("HTTP 500")          # その人の声だけの不調になる


def _break_and_fix(path: str, slug: str, *, told: bool = True) -> None:
    """その道の声を 1 回失敗させ、知らせたことにしてから、直す（知らせてあれば、復旧の声の予約が立つ）。"""
    character = get_character(slug)

    def synthesize(result):
        real = tts._PROVIDERS[character.tts_provider]
        tts._PROVIDERS[character.tts_provider] = result
        try:
            tts.synthesize("声。", provider=character.tts_provider, voice="x", speaker=slug, kind="main")
        finally:
            tts._PROVIDERS[character.tts_provider] = real

    def fail(*args, **kwargs):
        raise ConnectionError("つながらない")

    voice_paths.begin_turn()
    with pytest.raises(ConnectionError):
        synthesize(fail)
    if told:
        voice_paths.mark_told(path, scene="test")
    synthesize(lambda *a, **k: tts.TTSResult("", 1, "x", "wav", 24000, slug))
    assert voice_paths.recovery_reserved(path) is told


@pytest.fixture
def loop(monkeypatch, tmp_path):
    """常時録音の起動方式で run_loop を回し、鳴らした順を見る道具。

    loop.run(*slugs)     呼びかけて、その数だけターンを回す
    loop.heard           鳴らした (slug, 文) の順。つなぎの言葉は _FILLER（始めた時に 1 回だけ記録する）
    loop.cards           カードの知らせ (slug, 状態) の順
    loop.places          合成した (slug, 音声の置き場所) の順
    loop.at_synth        声の slug → 合成を始める時に呼ぶ関数
    loop.at_play         声の slug → 鳴らす時に呼ぶ関数
    loop.at_think        LLM を呼ぶ時に呼ぶ関数
    loop.fail            声の slug → 投げる例外
    """
    from lab_lounge.wake_word import WakeWordResult

    monkeypatch.setenv("L2_USE_REAL_LLM", "true")
    monkeypatch.setenv("L2_USE_REAL_TTS", "true")
    monkeypatch.setenv("L2_TTS_OUTPUT_DIR", str(tmp_path))
    state = SimpleNamespace(
        heard=[], cards=[], poses=[], at_synth={}, at_play={}, at_think=lambda: None, fail={}, silent_provider=set(), wakes=[], places=[],
    )

    def provider(text, *, voice, output_dir, speaker="", on_chunk_ready=None, **kwargs):
        state.places.append((speaker, output_dir))
        state.at_synth.get(speaker, lambda: None)()
        if speaker in state.fail:
            raise type(state.fail[speaker])(*state.fail[speaker].args)
        spoken = tts._parse_voicepeak_json(text)[0]  # 本番の provider と同じ取り出し方
        parts = [part for part in re.split(r"(?<=。)", spoken) if part]
        if speaker not in state.silent_provider:
            for i, part in enumerate(parts):
                on_chunk_ready(f"{speaker}|{part}", part, i == len(parts) - 1, speaker)
        return tts.TTSResult(f"{speaker}|{spoken}", 700, voice, "wav", 24000, speaker)

    def play(url):
        slug, text = url.split("|")
        state.at_play.get(slug, lambda: None)()
        state.heard.append((slug, text))

    def filler_loop(slug, stop_event, *, user_text=""):
        state.heard.append(_FILLER)
        stop_event.wait(timeout=5)

    def run_graph(*args, **kwargs):
        state.at_think()
        text = json.dumps({"response": _ANSWER, "pose": "special_doya"}, ensure_ascii=False)
        return LLMResult(text, "m", 1, 1, 1, "stop")

    class Listener:
        def start(self, *, on_wake_detected, on_segment_added):
            for slug in state.wakes:
                on_wake_detected(WakeWordResult(keyword=slug, character_slug=slug, keyword_index=0, transcript="聞こえますか"))

        def set_routing_paused(self, paused):
            pass

        def cleanup(self):
            pass

    def publish(event):
        if event["type"] == "character.status.update":
            state.cards.append((event["payload"]["character"], event["payload"]["status"]))

    for name in tts._PROVIDERS:
        monkeypatch.setitem(tts._PROVIDERS, name, provider)
    monkeypatch.setattr(graph, "run_graph", run_graph)
    monkeypatch.setattr("lab_lounge.filler.run_filler_loop", filler_loop)
    monkeypatch.setattr("lab_lounge.bus.publish", lambda event: None)
    monkeypatch.setattr("lab_lounge.pipeline.publish", lambda event: None)
    monkeypatch.setattr("lab_lounge.obs.set_pose", lambda slug, pose: state.poses.append((slug, pose)))
    monkeypatch.setattr(voice_paths, "start_watch", lambda: None)
    monkeypatch.setattr(run_loop, "publish", publish)
    monkeypatch.setattr(run_loop, "play_audio_file", play)
    monkeypatch.setattr(run_loop, "_init_listener", lambda **kwargs: (Listener(), "bg-continuous"))
    monkeypatch.setattr(run_loop, "_is_filler_enabled", lambda: True)
    # 話す人が替わる時の間（0.5 秒）などを待たない。経過時間は本物で測る
    monkeypatch.setattr(run_loop, "time", SimpleNamespace(sleep=lambda seconds: None, monotonic=time.monotonic))
    monkeypatch.setattr(
        run_loop, "_run_playback_worker", functools.partial(run_loop._run_playback_worker, done_delay_seconds=0.01),
    )

    def run(*slugs, **kwargs):
        state.wakes = slugs
        state.heard.clear()
        state.cards.clear()
        rounds = iter(range(len(slugs) + 3))

        def tick():
            # 失敗のターンは回数に数えられない。次の呼びかけを待ち続けないように、ここで終わらせる
            if next(rounds, None) is None:
                raise KeyboardInterrupt

        monkeypatch.setattr(voice_paths, "tick", tick)
        run_loop.run_loop(max_turns=len(slugs), wake_backend="bg-continuous", wake_timeout=0.05, **kwargs)
        return list(state.heard)

    state.run = run
    return state


def _wait(event: threading.Event) -> None:
    assert event.wait(timeout=5)


class TestThroughTheLoop:
    def test_recovery_then_filler_then_the_answer_and_only_once(self, loop):
        _break_and_fix("sender", "octamaid")
        # つなぎの言葉が始まるまで LLM は答えない
        loop.at_think = lambda: _until(lambda: _FILLER in loop.heard)
        assert loop.run("mimi") == [*_RECOVERY, _FILLER, ("mimi", _ANSWER)]
        assert loop.run("mimi") == [_FILLER, ("mimi", _ANSWER)]

    def test_made_in_the_same_place_as_the_answer(self, loop, tmp_path):
        _break_and_fix("sender", "octamaid")
        loop.places.clear()
        loop.run("mimi")
        assert sorted(loop.places) == [("mimi", str(tmp_path)), ("octamaid", str(tmp_path))]

    def test_too_late_in_a_turn_of_octamaid(self, loop, monkeypatch):
        """オクタメイドを呼んだターンで間に合わなくても、失敗には数えず、次のターンの最初に鳴る。"""
        from lab_lounge import degradation

        monkeypatch.setattr(run_loop, "_SENDER_RECOVERY_WAIT_SEC", 0.2)
        _break_and_fix("sender", "octamaid")
        ready, first = threading.Event(), iter([True])
        # 止めるのは最初の 1 回（復旧の声）だけ。本編も同じ人の声なので
        loop.at_synth["octamaid"] = lambda: next(first, False) and _wait(ready)
        loop.at_think = lambda: _until(lambda: _FILLER in loop.heard)
        assert loop.run("octamaid") == [_FILLER, ("octamaid", _ANSWER)]
        ready.set()
        _until(lambda: voice_paths.recovery_reserved("sender"))
        assert degradation.snapshot() == {}
        assert loop.run("octamaid") == [*_RECOVERY, _FILLER, ("octamaid", _ANSWER)]

    def test_nothing_to_say_when_the_trouble_was_never_told(self, loop):
        _break_and_fix("sender", "octamaid", told=False)
        loop.at_think = lambda: _until(lambda: _FILLER in loop.heard)
        assert loop.run("mimi") == [_FILLER, ("mimi", _ANSWER)]

    def test_too_late_is_carried_over_to_the_next_turn(self, loop, monkeypatch):
        monkeypatch.setattr(run_loop, "_SENDER_RECOVERY_WAIT_SEC", 0.2)
        _break_and_fix("sender", "octamaid")
        ready = threading.Event()
        loop.at_synth["octamaid"] = lambda: _wait(ready)
        loop.at_think = lambda: _until(lambda: _FILLER in loop.heard)
        assert loop.run("mimi") == [_FILLER, ("mimi", _ANSWER)]
        ready.set()
        _until(lambda: voice_paths.recovery_reserved("sender"))
        assert loop.heard == [_FILLER, ("mimi", _ANSWER)]  # 後からできた声は鳴らない
        assert loop.run("mimi") == [*_RECOVERY, _FILLER, ("mimi", _ANSWER)]

    def test_the_model_is_called_while_the_voice_is_still_being_made(self, loop):
        _break_and_fix("sender", "octamaid")
        thinking = threading.Event()
        loop.at_think = thinking.set
        loop.at_synth["octamaid"] = lambda: _wait(thinking)
        assert loop.run("mimi")[:2] == _RECOVERY

    def test_silent_when_it_cannot_be_made(self, loop):
        from lab_lounge import degradation

        _break_and_fix("sender", "octamaid")
        loop.fail["octamaid"] = _NO_SERVER
        loop.at_think = lambda: _until(lambda: _FILLER in loop.heard)
        assert loop.run("mimi") == [_FILLER, ("mimi", _ANSWER)]
        assert "voice_sender_down" in degradation.snapshot()

    def test_an_answer_made_first_still_waits_for_its_turn(self, loop):
        _break_and_fix("sender", "octamaid")
        answering = threading.Event()
        loop.at_synth["mimi"] = answering.set
        loop.at_synth["octamaid"] = lambda: _wait(answering)
        assert loop.run("mimi") == [*_RECOVERY, ("mimi", _ANSWER)]

    def test_no_filler_when_the_answer_arrives_during_the_recovery(self, loop):
        """本編が来たら、鳴り終わりを待っているフィラーの待ちはすぐ解け、つなぎの言葉は鳴らない。"""
        _break_and_fix("sender", "octamaid")
        playing, queued, waited = threading.Event(), threading.Event(), []

        def answer():
            _wait(playing)
            waited.append(time.monotonic())

        def play():
            playing.set()
            _wait(queued)  # 本編のチャンクが列に入るまで、復旧の声は鳴り続ける

        real_put = queue.Queue.put

        def put(self, item, *args, **kwargs):
            real_put(self, item, *args, **kwargs)
            if isinstance(item, dict) and item.get("character") == "mimi":
                waited.append(time.monotonic())
                queued.set()

        loop.at_synth["mimi"], loop.at_play["octamaid"] = answer, play
        queue.Queue.put = put
        try:
            assert loop.run("mimi") == [*_RECOVERY, ("mimi", _ANSWER)]
        finally:
            queue.Queue.put = real_put
        assert waited[1] - waited[0] < 2

    def test_a_voice_without_chunks_still_plays_the_answer(self, loop, monkeypatch):
        """チャンクを出さない TTS の本編は、列とは別に最後に鳴らす。復旧の声をその数に入れると、本編が消える。"""
        edge = dataclasses.replace(get_character("mimi"), tts_provider="edge_tts", tts_voice="x")
        monkeypatch.setitem(CHARACTER_REGISTRY, "mimi", edge)
        loop.silent_provider.add("mimi")
        _break_and_fix("sender", "octamaid")
        # 本編が先にできても、復旧の声が列に入る前に、列の終わりの印を入れない
        answering = threading.Event()
        loop.at_synth["mimi"] = answering.set
        loop.at_synth["octamaid"] = lambda: (_wait(answering), time.sleep(0.1))
        heard = loop.run("mimi")
        assert heard[:2] == _RECOVERY and heard[-1] == ("mimi", _ANSWER)

    def test_cards_of_another_speaker(self, loop):
        _break_and_fix("sender", "octamaid")
        loop.run("mimi")
        assert [status for slug, status in loop.cards if slug == "octamaid"] == ["talking", "ready"]

    def test_card_of_octamaid_keeps_thinking(self, loop):
        """オクタメイドが呼ばれたターン。復旧の声が鳴っても鳴り終わっても、考え中のまま。"""
        _break_and_fix("sender", "octamaid")
        seen = []
        loop.at_synth["octamaid"] = lambda: _until(lambda: ("octamaid", "thinking") in loop.cards)
        loop.at_play["octamaid"] = lambda: seen.append([status for slug, status in loop.cards if slug == "octamaid"][-1])
        loop.at_think = lambda: _until(lambda: _FILLER in loop.heard)
        assert loop.run("octamaid") == [*_RECOVERY, _FILLER, ("octamaid", _ANSWER)]
        assert [status for slug, status in loop.cards if slug == "octamaid"] == ["thinking", "talking", "ready"]
        assert seen == ["thinking", "thinking", "talking"]

    @pytest.mark.parametrize("line", ["失礼", None])
    def test_a_failed_turn_plays_it_before_the_fixed_line(self, loop, monkeypatch, line):
        from lab_lounge.filler import DegradedLine

        def fail(*args, **kwargs):
            raise RuntimeError("壊れた")

        monkeypatch.setattr(run_loop, "run_pipeline", fail)
        monkeypatch.setattr("lab_lounge.filler.select_degraded_line", lambda slug: line and DegradedLine(text=line))
        monkeypatch.setattr(
            "lab_lounge.filler.prepare_degraded_audio",
            lambda slug, line, *a, **k: SimpleNamespace(url=f"{slug}|{line.text}"),
        )
        _break_and_fix("sender", "octamaid")
        made = threading.Event()
        loop.at_synth["octamaid"] = lambda: made.wait(0.2)  # 失敗のほうが先に決まる形
        real_join, waits = threading.Thread.join, []
        monkeypatch.setattr(
            threading.Thread, "join", lambda self, timeout=None: (waits.append(timeout), real_join(self, timeout))[1],
        )
        monkeypatch.setattr(run_loop, "_is_filler_enabled", lambda: False)
        assert loop.run("mimi") == [*_RECOVERY, *([("mimi", line)] if line else [])]
        assert 30 in waits  # 定型句が無くても、復旧の声が鳴り終わるまで待つ (次のターンの音と重ねない)

    def test_both_paths_recovered(self, loop):
        """送り出し → 本編 → スタジオのマイク の順。"""
        _break_and_fix("sender", "octamaid")
        _break_and_fix("studio", "mimi")
        heard = loop.run("mimi")
        assert [item for item in heard if item != _FILLER] == [
            *_RECOVERY, ("mimi", _ANSWER), *_voiced(voice_notices.LINE_STUDIO_RECOVERED),
        ]

    def test_no_play_leaves_it_for_later(self, loop):
        _break_and_fix("sender", "octamaid")
        assert loop.run("mimi", skip_playback=True) == []
        assert voice_paths.recovery_reserved("sender")


def _until(condition) -> None:
    """条件が成り立つまで待つ（最大 5 秒）。"""
    limit = time.monotonic() + 5
    while not condition():
        assert time.monotonic() < limit
        time.sleep(0.005)


class TestSenderRecovery:
    """待ちと、あきらめの細かい所。"""

    def _start(self, monkeypatch, speak, *, speaker_hint="mimi"):
        """speak(outlet) を復旧の声の作り手にして始める。(復旧の声, 列, カードの管理役) を返す。"""
        manager, chunks = CharacterStatusManager(), queue.Queue()
        monkeypatch.setattr(voice_paths, "recovery_reserved", lambda path: path == voice_paths.SENDER)
        monkeypatch.setattr(voice_notices, "play_reserved_recovery", lambda path, outlet: speak(outlet))
        recovery = _SenderRecovery.start_if_reserved(
            chunks, output_dir=".", status_manager=manager, speaker_hint=speaker_hint,
        )
        return recovery, chunks, manager

    def test_nothing_starts_without_a_reservation(self, monkeypatch):
        monkeypatch.setattr(voice_notices, "play_reserved_recovery", lambda *a: pytest.fail("予約が無いのに作り始めた"))
        assert _SenderRecovery.start_if_reserved(
            queue.Queue(), output_dir=".", status_manager=None, speaker_hint=None,
        ) is None

    def test_a_chunk_that_crosses_the_deadline_is_dropped(self, monkeypatch):
        monkeypatch.setattr(run_loop, "_SENDER_RECOVERY_WAIT_SEC", 0.1)
        late, done = threading.Event(), threading.Event()

        def speak(outlet):
            assert not outlet.cancelled()
            outlet.status_manager.set_status("octamaid", CharacterStatus.TALKING)
            _wait(late)
            outlet.on_tts_chunk("a", "戻りました。", True, "octamaid")
            done.set()

        recovery, chunks, manager = self._start(monkeypatch, speak)
        assert recovery.wait_queued() is False
        assert recovery.wait_played(threading.Event()) is True  # つなぎの言葉は始めてよい
        late.set()
        _wait(done)
        assert chunks.empty()
        assert manager.get_status("octamaid") is CharacterStatus.READY

    def test_a_dropped_chunk_in_a_turn_of_octamaid(self, monkeypatch):
        """話し手がオクタメイドなら、カードの管理役は無い。捨てる時も例外にしない（例外は、声の失敗に数えられる）。"""
        monkeypatch.setattr(run_loop, "_SENDER_RECOVERY_WAIT_SEC", 0.1)
        late, results = threading.Event(), []

        def speak(outlet):
            _wait(late)
            try:
                outlet.on_tts_chunk("a", "戻りました。", True, "octamaid")
                results.append(None)
            except Exception as exc:  # noqa: BLE001 - 何が出ても、下の assert で見せる
                results.append(exc)

        recovery, chunks, manager = self._start(monkeypatch, speak, speaker_hint="octamaid")
        manager.set_status("octamaid", CharacterStatus.THINKING)
        assert recovery.wait_queued() is False
        late.set()
        _until(lambda: results)
        assert results == [None] and chunks.empty()
        assert manager.get_status("octamaid") is CharacterStatus.THINKING

    def test_the_maker_gives_up_by_itself(self, monkeypatch):
        """だれも待っていなくても (LLM が長く考えていて、フィラーも無い)、間に合わなければ鳴らさない。"""
        monkeypatch.setattr(run_loop, "_SENDER_RECOVERY_WAIT_SEC", 0.0)
        cancelled = []
        recovery, _, _ = self._start(monkeypatch, lambda outlet: cancelled.append(outlet.cancelled()))
        _until(lambda: cancelled)
        assert cancelled == [True] and recovery.wait_queued() is False

    def test_the_rest_may_come_after_the_deadline_but_not_forever(self, monkeypatch):
        monkeypatch.setattr(run_loop, "_SENDER_RECOVERY_WAIT_SEC", 0.1)
        monkeypatch.setattr(run_loop, "_SENDER_RECOVERY_REST_SEC", 0.4)
        first, stuck, seen = threading.Event(), threading.Event(), []

        def speak(outlet):
            outlet.on_tts_chunk("a", "一", False, "octamaid")
            first.set()
            time.sleep(0.2)
            seen.append(outlet.cancelled())
            outlet.on_tts_chunk("b", "二", False, "octamaid")
            _wait(stuck)
            seen.append(outlet.cancelled())

        recovery, chunks, _ = self._start(monkeypatch, speak)
        _wait(first)
        assert recovery.wait_queued() is True
        assert chunks.qsize() == 2
        stuck.set()
        _until(lambda: len(seen) == 2)
        assert seen == [False, True]

    def test_waits_until_the_last_chunk_is_played(self, monkeypatch):
        def speak(outlet):
            outlet.on_tts_chunk("a", "一", False, "octamaid")
            outlet.on_tts_chunk("b", "二", True, "octamaid")

        recovery, chunks, _ = self._start(monkeypatch, speak)
        assert recovery.wait_queued() is True
        chunks.get()["done_event"].set()
        stop = threading.Event()
        threading.Timer(0.1, stop.set).start()
        assert recovery.wait_played(stop) is False  # 1 つ目が鳴り終わっただけでは、始めない

    def test_done_is_not_given_up_afterwards(self, monkeypatch):
        """片づいた後に期限が過ぎても、「待つのをやめた」にはならない。"""
        monkeypatch.setattr(run_loop, "_SENDER_RECOVERY_WAIT_SEC", 0.1)
        recovery, _, _ = self._start(monkeypatch, lambda outlet: None)
        recovery.wait_queued()
        time.sleep(0.15)
        assert recovery._is_given_up() is False

    def test_a_drained_queue_does_not_hold_the_filler(self, monkeypatch):
        """挙手の片づけで列の中身が捨てられると、「鳴り終わった」の印は立たない。上限まで待って先へ進む。"""
        monkeypatch.setattr(run_loop, "_SENDER_RECOVERY_PLAY_SEC", 0.1)
        recovery, _, _ = self._start(monkeypatch, lambda outlet: outlet.on_tts_chunk("a", "一", True, "octamaid"))
        assert recovery.wait_played(threading.Event()) is True

    @pytest.mark.parametrize("queued", [True, False], ids=["鳴っている間", "作っている間"])
    def test_the_stop_signal_ends_the_wait(self, monkeypatch, queued):
        hold, stop = threading.Event(), threading.Event()

        def speak(outlet):
            if queued:
                outlet.on_tts_chunk("a", "一", True, "octamaid")
            else:
                hold.wait(timeout=5)

        recovery, _, _ = self._start(monkeypatch, speak)
        threading.Timer(0.1, stop.set).start()
        started = time.monotonic()
        assert recovery.wait_played(stop) is False
        assert time.monotonic() - started < 1
        hold.set()

    def test_a_stop_that_came_first_plays_no_filler(self, monkeypatch):
        recovery, _, _ = self._start(monkeypatch, lambda outlet: None)
        stop = threading.Event()
        stop.set()
        assert recovery.wait_queued() is False
        assert recovery.wait_played(stop) is False

    @pytest.mark.parametrize("speaker_hint, is_last, touches", [("mimi", True, True), (None, True, True), ("octamaid", False, False)])
    def test_marks_for_the_player(self, monkeypatch, speaker_hint, is_last, touches):
        managers = []

        def speak(outlet):
            managers.append(outlet.status_manager)
            outlet.on_tts_chunk("a", "一", False, "octamaid")
            outlet.on_tts_chunk("b", "二", True, "octamaid")

        recovery, chunks, manager = self._start(monkeypatch, speak, speaker_hint=speaker_hint)
        assert recovery.wait_queued() is True
        assert [chunks.get()["is_last"] for _ in range(2)] == [False, is_last]
        assert managers == [manager if touches else None]
