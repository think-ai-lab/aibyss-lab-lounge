"""
test_ready_made_voice.py — 作り置きの声を、その人の声が地上に届いていない間は鳴らさないことのテスト

作り置きの声は、待ちのつなぎ（filler.run_filler_loop）、協働の相手のつなぎ、挙手の一声の 3 つ。声の道の判定
（voice_paths）と、鳴らすかを決める所は本物を通し、音の再生、LLM、TTS、時計だけを差し替える。
"""

import dataclasses
import json
import logging
import queue
import threading
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from lab_lounge import filler, graph, run_loop, tts, voice_paths
from lab_lounge.characters import CHARACTER_REGISTRY, get_character
from lab_lounge.llm import LLMResult
from lab_lounge.mcp_servers import ask_character as collab

_NO_SERVER = ConnectionError("つながらない")  # 1 回で道の不調になる
_BAD_VOICE = RuntimeError("HTTP 500")          # その人の声だけの不調になる


def _attempt(slug: str) -> voice_paths.Attempt:
    return voice_paths.Attempt(provider=get_character(slug).tts_provider, voice=slug, kind="main", chars=5)


def _break(slug: str, exc: Exception) -> None:
    voice_paths.begin_turn()
    _attempt(slug).failed(exc)


def _heal(slug: str) -> None:
    _attempt(slug).succeeded()


def _as_unwatched(monkeypatch, slug: str) -> None:
    voicepeak = dataclasses.replace(get_character(slug), tts_provider="voicepeak", tts_voice="x")
    monkeypatch.setitem(CHARACTER_REGISTRY, slug, voicepeak)


@pytest.fixture(params=["path", "voice", "healthy", "other", "sender", "unwatched"])
def mimi_is_heard(request, monkeypatch) -> bool:
    """声の不調を 1 つ起こし、ミミの作り置きの声を鳴らしてよいかを返す。"""
    if request.param == "path":
        _break("chisame", _NO_SERVER)  # 道の不調は、失敗した人だけでなく全員に効く
    elif request.param == "voice":
        _break("mimi", _BAD_VOICE)
    elif request.param == "other":
        _break("chisame", _BAD_VOICE)
    elif request.param == "sender":
        _break("octamaid", _NO_SERVER)
    elif request.param == "unwatched":
        _break("mimi", _NO_SERVER)
        _as_unwatched(monkeypatch, "mimi")
    return request.param not in ("path", "voice")


class TestBandOfVoice:
    def test_the_band_that_is_shown(self):
        read = {slug: lambda slug=slug: voice_paths.band_of_voice(get_character(slug).tts_provider, slug)
                for slug in ("mimi", "chisame", "octamaid")}
        assert [f() for f in read.values()] == [None, None, None]
        _break("mimi", _BAD_VOICE)
        assert [f() for f in read.values()] == ["voice_studio_missed", None, None]
        _break("chisame", _BAD_VOICE)  # 2 人目で、道の不調に上がる
        assert [f() for f in read.values()] == ["voice_studio_down", "voice_studio_down", None]
        _break("octamaid", _BAD_VOICE)
        _heal("sakura")
        assert [f() for f in read.values()] == [None, None, "voice_sender_down"]

    @pytest.mark.parametrize("provider", ["voicepeak", "edge_tts", None])
    def test_an_unwatched_voice_is_always_heard(self, provider):
        _break("mimi", _NO_SERVER)
        assert voice_paths.band_of_voice(provider, "mimi") is None

    def test_a_slug_that_is_not_registered_is_not_skipped(self):
        assert filler.should_skip_ready_made("nobody", "bridge") is False

    def test_the_log_tells_who_what_and_why(self, caplog):
        caplog.set_level(logging.INFO, logger="lab_lounge.filler")
        assert filler.should_skip_ready_made("mimi", "bridge") is False
        _break("mimi", _BAD_VOICE)
        assert filler.should_skip_ready_made("mimi", "bridge") is True
        (row,) = [r.getMessage() for r in caplog.records if r.name == "lab_lounge.filler"]
        assert all(part in row for part in ("mimi", "bridge", "voice_studio_missed"))


# ─── 待ちのつなぎ ─────────────────────────────────────────────────


@pytest.fixture
def stage(monkeypatch, tmp_path):
    """run_filler_loop を、にせの時計で最後（60 秒）まで回す道具。

    stage.run()          回して、鳴らした音の名前を順に返す
    stage.waits          待った秒数の順（本編を待つ分と、独り言の準備を待つ分の両方）
    stage.prepare_at     独り言の準備が、始めから何秒で終わるか（0 なら opener の前に終わっている）
    stage.at_wait        何回目の待ちで呼ぶ関数か {回数: 関数}
    stage.at_time        始めから何秒たったら呼ぶ関数か {秒: 関数}
    stage.text           独り言の LLM の答え（None なら作れない）
    stage.synth_fails    独り言の合成が失敗するか
    stage.stop           止めの合図
    stage.poses          切り替えた立ち絵
    stage.thoughts       独り言の LLM を呼んだ回数
    """
    state = SimpleNamespace(
        waits=[], prepare_at=0.0, at_wait={}, at_time={}, text=None, synth_fails=False, played=[], poses=[], thoughts=0, now=0.0,
        prepare=None,
    )
    cache = tmp_path / "cache" / "mimi"
    cache.mkdir(parents=True)
    for name in ("opener_00", "bridge_00", "bridge_01", "continue_00"):
        (cache / f"{name}.wav").touch()

    def prepare_if_due():
        if state.prepare is not None and state.now >= state.prepare_at:
            prepare, state.prepare = state.prepare, None
            prepare()

    class Event:
        def __init__(self):
            self.on = False

        def is_set(self):
            look()
            return self.on

        def set(self):
            self.on = True

        def wait(self, timeout=None):
            state.waits.append(timeout)
            assert len(state.waits) < 2000, "空回りしている"
            state.now += timeout
            state.at_wait.get(len(state.waits), lambda: None)()
            for due in [seconds for seconds in state.at_time if seconds <= state.now]:
                state.at_time.pop(due)()
            prepare_if_due()
            return self.on

    class Thread:
        def __init__(self, *, target, daemon):
            state.prepare = target

        def start(self):
            prepare_if_due()

    looks = iter(range(10000))

    def look():
        """待ちの輪が、止めの合図、準備の終わり、時計を見るたびに呼ぶ。待たずに回り続ける形に壊れたら、ここで落とす。"""
        assert next(looks, None) is not None, "待たずに回り続けている"

    def clock():
        look()
        return state.now

    def think(slug, *, user_text=""):
        state.thoughts += 1
        return state.text

    def synthesize(text, **kwargs):
        if state.synth_fails:
            raise RuntimeError("作れない")
        return SimpleNamespace(audio_url="file:///tmp/made.wav")

    monkeypatch.setattr(filler, "threading", SimpleNamespace(Event=Event, Thread=Thread))
    monkeypatch.setattr(filler, "_FILLER_CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(filler, "_FILLER_AUDIO_DIR", tmp_path / "audio")
    monkeypatch.setattr(filler, "_generate_filler_text", think)
    monkeypatch.setattr(tts, "synthesize", synthesize)
    monkeypatch.setattr("lab_lounge.audio_io.play_audio_file", lambda path: state.played.append(filler.Path(path).stem))
    monkeypatch.setattr("lab_lounge.obs.set_pose", lambda slug, pose: state.poses.append((slug, pose)))
    monkeypatch.setattr(time, "monotonic", clock)
    monkeypatch.setattr(time, "sleep", lambda seconds: None)

    state.stop = Event()

    def run():
        filler.run_filler_loop("mimi", state.stop)
        return [name.split("_")[0] for name in state.played]

    state.run = run
    return state


class TestWaitingFiller:
    def test_only_while_the_voice_is_heard(self, stage, mimi_is_heard):
        """作り置きの opener、continue、bridge。独り言は作れず、ずっと作り置きだけの待ち。"""
        assert stage.run() == (["opener", "continue", "bridge", "bridge"] if mimi_is_heard else [])

    def test_skipping_waits_as_long_as_before(self, stage):
        """飛ばし続けても空回りせず、4〜8 秒ずつ、全体で 60 秒待って終わる。鳴らない間は、独り言も作り足さない。"""
        _break("mimi", _BAD_VOICE)
        assert stage.run() == []
        assert all(4 <= seconds <= 8 for seconds in stage.waits) and 60 <= stage.now < 68
        assert stage.thoughts == 1

    @pytest.mark.parametrize("with_bridge", [True, False])
    def test_while_the_first_remark_is_being_made(self, stage, tmp_path, monkeypatch, with_bridge):
        """独り言の準備を待つ間のつなぎも同じ。bridge の無いキャラが代わりに使う continue も鳴らさない。"""
        if not with_bridge:
            for path in (tmp_path / "cache" / "mimi").glob("bridge_*.wav"):
                path.unlink()
        _break("mimi", _BAD_VOICE)
        gaps = []
        monkeypatch.setattr(filler.random, "uniform", lambda low, high: gaps.append((low, high)) or 5.0)
        # 5 秒ごとに鳴らそうとする。12 秒で直るので、15 秒の 1 つだけが鳴り、17 秒に独り言ができる
        stage.prepare_at, stage.text = 17.0, "考え中ですわ"
        stage.at_time[12.0] = lambda: _heal("mimi")
        assert stage.run()[:2] == ["bridge" if with_bridge else "continue", "made"]
        assert gaps[:4] == [(4.0, 8.0)] * 4  # 飛ばしても、待ちの長さは変わらない

    def test_the_stop_signal_works_while_the_remark_is_being_made(self, stage):
        """止める側は、この輪が終わるのを待ってから声を鳴らす。最大 8 秒の待ちの途中でも、すぐ終わる。"""
        _break("mimi", _BAD_VOICE)
        stage.prepare_at = 50.0
        stage.at_time[6.0] = stage.stop.set
        assert stage.run() == []
        assert 6.0 <= stage.now < 6.2

    def test_the_stop_signal_works_while_another_remark_is_being_made(self, stage):
        """声のサーバが固まって、2 本目の独り言の合成が戻らないときも、すぐ終わる。"""
        stage.text = "考え中ですわ"
        stage.at_time[1.0] = lambda: setattr(stage, "prepare_at", 1000.0)  # 1 本目は、もうできている
        stage.at_time[40.0] = stage.stop.set
        assert "made" in stage.run()
        assert stage.prepare is not None and 40.0 <= stage.now < 40.2

    def test_another_remark_made_after_the_stop_signal_is_not_played(self, stage, monkeypatch):
        """2 本目の独り言ができるのと、止めの合図が重なった。本編や知らせの前に、余分な一言を挟まない。"""
        real, made = filler._voice_remark, []

        def voice(slug, text):
            made.append(text)
            if len(made) == 2:
                stage.stop.set()
            return real(slug, text)

        monkeypatch.setattr(filler, "_voice_remark", voice)
        stage.text = "考え中ですわ"
        assert stage.run() == ["opener", "made", "bridge", "bridge"]
        assert len(made) == 2

    def test_back_from_the_next_one_and_the_skipped_are_not_counted(self, stage):
        """途中で直れば、次の一声から鳴る。飛ばした分は、bridge の 2 回までの数に入らない。"""
        _break("mimi", _BAD_VOICE)
        stage.at_wait[4] = lambda: _heal("mimi")
        assert stage.run() == ["bridge", "bridge"]
        assert stage.waits.index(10.0) == 5  # 飛ばした 3 回と、鳴らした 2 回の後に、独り言の作り足し（10 秒ごと）へ

    def test_broken_after_the_opener(self, stage):
        stage.at_wait[1] = lambda: _break("mimi", _BAD_VOICE)
        assert stage.run() == ["opener", "continue"]

    def test_a_remark_made_on_the_spot_is_played(self, stage):
        """その場で作れた声は、不調の印が付いていても鳴らす（作れたなら、届いている）。立ち絵も替える。"""
        _break("mimi", _BAD_VOICE)
        stage.text = json.dumps({"response": "考え中ですわ", "pose": "fun"}, ensure_ascii=False)
        assert stage.run() == ["made"]
        assert stage.poses == [("mimi", "fun")]

    @pytest.mark.parametrize("broken", [True, False])
    def test_no_pose_for_a_voice_that_is_not_played(self, stage, broken):
        """独り言の文はできたが、声にできず、作り置きの continue に替えたとき。"""
        if broken:
            _break("mimi", _BAD_VOICE)
        stage.text, stage.synth_fails = json.dumps({"response": "考え中ですわ", "pose": "fun"}, ensure_ascii=False), True
        assert ("continue" in stage.run()) is not broken
        assert stage.poses == ([] if broken else [("mimi", "fun")])


# ─── 挙手の一声 ───────────────────────────────────────────────────


class TestHandraise:
    def _play(self, **kwargs):
        played = []
        run_loop._spawn_handraise_phrase_playback(
            "mimi", filler.Path("handraise_00.wav"), play_audio_fn=played.append, **kwargs,
        ).join(timeout=5)
        return played

    def test_only_while_the_voice_is_heard(self, mimi_is_heard):
        assert self._play() == (["handraise_00.wav"] if mimi_is_heard else [])

    def test_a_notice_waits_from_the_end_of_it(self, monkeypatch):
        """列を通らずに鳴る声なので、鳴り終わった時刻を自分で残す。"""
        noted = []
        monkeypatch.setattr(run_loop.voice_notices, "note_sound_ended", lambda: noted.append(True))
        assert self._play() and noted == [True]

    def test_decided_just_before_playing(self, monkeypatch):
        """鳴らすまで待つ間に壊れたら、鳴らさない。"""
        monkeypatch.setattr(run_loop, "time", SimpleNamespace(sleep=lambda seconds: _break("mimi", _BAD_VOICE)))
        assert self._play(padding_sec=1.5) == []


# ─── 協働の相手のつなぎ ───────────────────────────────────────────


def _task(slug: str, text: str, **extra) -> dict:
    return {"url": f"{slug}|{text}", "text": text, "is_last": False, "character": slug, "pose": None, **extra}


class TestPlaybackWorker:
    @pytest.fixture
    def play(self, monkeypatch):
        """再生の側へ task を流し、鳴らした url、後始末した url、立ち絵、話す人が替わる時の間の回数を返す。

        at_pause は、最初の間を取っている時に呼ぶ関数。neutral は、立ち絵を戻す Timer を始めた回数。
        """
        def run(*tasks, at_pause=lambda: None):
            seen = SimpleNamespace(played=[], cleaned=[], poses=[], pauses=[])

            def sleep(seconds):
                seen.pauses.append(seconds)
                if seen.pauses == [0.5]:
                    at_pause()

            timer = MagicMock()
            monkeypatch.setattr(run_loop, "time", SimpleNamespace(sleep=sleep))
            monkeypatch.setattr(run_loop.threading, "Timer", timer)
            q = queue.Queue()
            for task in [*tasks, None]:
                q.put(task)
            run_loop._run_playback_worker(
                q, publish_bubble_fn=MagicMock(), play_audio_fn=seen.played.append, cleanup_audio_fn=seen.cleaned.append,
                set_pose_fn=lambda slug, pose: seen.poses.append(slug), done_delay_seconds=0.0,
            )
            seen.pauses, seen.neutral = seen.pauses.count(0.5), timer.call_count
            return seen

        return run

    def test_only_while_the_voice_is_heard(self, play, mimi_is_heard):
        bridge = _task("mimi", "", ready_made="bridge")
        seen = play(_task("octamaid", "聞かせて"), bridge)
        assert (bridge["url"] in seen.played) is mimi_is_heard
        assert bridge["url"] in seen.cleaned  # 写した WAV は、飛ばしても片づける

    def test_a_voice_made_on_the_spot_is_played(self, play):
        _break("mimi", _BAD_VOICE)
        assert play(_task("mimi", "答え")).played == ["mimi|答え"]

    def test_the_skipped_one_leaves_no_trace(self, play):
        """知らせの前の間は 1 回分だけ。相手の立ち絵にも替わらない。"""
        _break("chisame", _BAD_VOICE)
        bridge = _task("chisame", "", ready_made="bridge")
        seen = play(_task("mimi", "聞かせて"), bridge, _task("octamaid", "届いていません"), _task("mimi", "まとめ"))
        assert seen.played == ["mimi|聞かせて", "octamaid|届いていません", "mimi|まとめ"]
        assert seen.pauses == 2 and seen.poses == ["mimi", "octamaid", "mimi"]
        # 知らせがなければ、話し手の声が続くだけ
        seen = play(_task("mimi", "聞かせて"), bridge, _task("mimi", "まとめ"))
        assert seen.pauses == 0 and seen.poses == ["mimi"]

    @pytest.mark.parametrize("broken", [True, False])
    def test_broken_during_the_pause(self, play, broken):
        """取り出した時は届いていて、話す人が替わる間に、相手の答えの合成が失敗した。鳴らさず、立ち絵も替えない。"""
        bridge = _task("chisame", "", ready_made="bridge")
        seen = play(
            _task("mimi", "聞かせて"), bridge, _task("octamaid", "届いていません"),
            at_pause=lambda: broken and _break("chisame", _BAD_VOICE),
        )
        skipped = [] if broken else ["chisame"]
        assert seen.poses == ["mimi", *skipped, "octamaid"]
        assert (bridge["url"] in seen.played) is not broken
        assert bridge["url"] in seen.cleaned and len(seen.cleaned) == 3
        assert seen.pauses == 2

    def test_the_speaker_goes_on_after_a_skip_in_the_pause(self, play):
        """間に飛ばした後、同じ話し手の声が続くなら、まだ話している人の立ち絵を戻さない。"""
        seen = play(
            {**_task("mimi", "聞かせて"), "pose": "fun"}, _task("chisame", "", ready_made="bridge"),
            {**_task("mimi", "まとめ"), "is_last": True},
            at_pause=lambda: _break("chisame", _BAD_VOICE),
        )
        assert seen.played == ["mimi|聞かせて", "mimi|まとめ"] and seen.poses == ["mimi"]
        assert seen.neutral == 1  # 最後の声の後の 1 回だけ
        assert seen.pauses == 1  # 飛ばした人を、前に話した人として扱わない


class TestCollaborationThroughTheLoop:
    @pytest.fixture
    def loop(self, monkeypatch, tmp_path):
        """ミミがちさめに聞く 1 ターンを、本物の run_loop、run_pipeline、ask_character、再生の側で回す。

        loop.run()        回して、鳴らした声を順に返す（つなぎは "bridge"）
        loop.at_play      ミミの最初の声を鳴らす時に呼ぶ関数（列には、もう次の声が並び始めている）
        loop.fail         声の slug → 投げる例外
        loop.asks         ちさめに聞く回数
        loop.leftovers()  片づけられずに残った、つなぎの写し
        """
        from lab_lounge.wake_word import WakeWordResult

        out, cache = tmp_path / "out", tmp_path / "cache" / "chisame"
        cache.mkdir(parents=True)
        (cache / "bridge_00.wav").write_bytes(b"RIFF")
        monkeypatch.setenv("L2_USE_REAL_LLM", "true")
        monkeypatch.setenv("L2_USE_REAL_TTS", "true")
        monkeypatch.setenv("L2_TTS_OUTPUT_DIR", str(out))
        monkeypatch.setattr(filler, "_FILLER_CACHE_DIR", tmp_path / "cache")
        state = SimpleNamespace(heard=[], at_play=lambda: None, fail={}, asks=1, leftovers=lambda: list(out.glob("bridge_*")))

        def provider(text, *, voice, output_dir, speaker="", on_chunk_ready=None, **kwargs):
            if speaker in state.fail:
                raise type(state.fail[speaker])(*state.fail[speaker].args)
            on_chunk_ready(speaker, tts._parse_voicepeak_json(text)[0], True, speaker)
            return tts.TTSResult(speaker, 700, voice, "wav", 24000, speaker)

        def play(url):
            if not state.heard:
                state.at_play()
            state.heard.append("bridge" if "bridge_" in url else url)

        def run_graph(*args, **kwargs):
            for _ in range(state.asks):
                collab._ask_character_impl("chisame", "どう始める？")
            return LLMResult(json.dumps({"response": "まとめますわ。"}, ensure_ascii=False), "m", 1, 1, 1, "stop")

        class Listener:
            def start(self, *, on_wake_detected, on_segment_added):
                on_wake_detected(WakeWordResult(keyword="mimi", character_slug="mimi", keyword_index=0, transcript="聞こえますか"))

            def set_routing_paused(self, paused):
                pass

            def cleanup(self):
                pass

        for name in tts._PROVIDERS:
            monkeypatch.setitem(tts._PROVIDERS, name, provider)
        monkeypatch.setattr(collab, "_generate_intro", lambda **kwargs: json.dumps({"response": "聞かせて。"}, ensure_ascii=False))
        monkeypatch.setattr(collab, "_run_collaboration_agent", lambda **kwargs: json.dumps({"response": "棚から。"}, ensure_ascii=False))
        monkeypatch.setattr(graph, "run_graph", run_graph)
        monkeypatch.setattr("lab_lounge.bus.publish", lambda event: None)
        monkeypatch.setattr("lab_lounge.pipeline.publish", lambda event: None)
        monkeypatch.setattr("lab_lounge.obs.set_pose", lambda slug, pose: None)
        monkeypatch.setattr(voice_paths, "start_watch", lambda: None)
        monkeypatch.setattr(run_loop, "publish", lambda event: None)
        monkeypatch.setattr(run_loop, "play_audio_file", play)
        monkeypatch.setattr(run_loop, "_is_filler_enabled", lambda: False)
        monkeypatch.setattr(run_loop, "_init_listener", lambda **kwargs: (Listener(), "bg-continuous"))
        monkeypatch.setattr(run_loop, "time", SimpleNamespace(sleep=lambda seconds: None, monotonic=time.monotonic))
        rounds = iter(range(4))

        def tick():
            # 失敗のターンは回数に数えられない。次の呼びかけを待ち続けないように、ここで終わらせる
            if next(rounds, None) is None:
                raise KeyboardInterrupt

        monkeypatch.setattr(voice_paths, "tick", tick)

        def run():
            run_loop.run_loop(max_turns=1, wake_backend="bg-continuous", wake_timeout=0.05)
            return state.heard

        state.run = run
        return state

    @staticmethod
    def _until_chisame(heard: bool) -> None:
        deadline = time.monotonic() + 5
        while (voice_paths.band_of_voice("irodori_vd", "chisame") is None) is not heard and time.monotonic() < deadline:
            threading.Event().wait(0.01)

    def test_broken_after_it_was_queued(self, loop):
        """列に入れた時は正常で、鳴らす時には不調と分かっている。つなぎは鳴らず、知らせへ続く。"""
        loop.fail["chisame"] = _BAD_VOICE
        loop.at_play = lambda: self._until_chisame(heard=False)
        heard = loop.run()
        assert "bridge" not in heard and heard[0] == "mimi" and "octamaid" in heard
        assert loop.leftovers() == []

    def test_healed_after_it_was_queued(self, loop):
        """列に入れた時は不調で、鳴らす時には直っている。つなぎも、ふつうに鳴る。"""
        _break("chisame", _BAD_VOICE)
        loop.at_play = lambda: self._until_chisame(heard=True)
        assert loop.run() == ["mimi", "bridge", "chisame", "mimi"]

    def test_the_mark_does_not_reach_the_other_voices(self, loop, monkeypatch):
        """作り置きの印は、つなぎだけに付く。答えの声や、続けて聞いたときの 2 回目の導入セリフには付かない。"""
        loop.asks = 2
        marks, real = [], filler.should_skip_ready_made
        monkeypatch.setattr(filler, "should_skip_ready_made", lambda *args: marks.append(args) or real(*args))
        assert loop.run() == ["mimi", "bridge", "chisame", "mimi", "bridge", "chisame", "mimi"]
        assert set(marks) == {("chisame", "bridge")}
