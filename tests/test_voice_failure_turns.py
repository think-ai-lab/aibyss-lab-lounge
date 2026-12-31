"""
test_voice_failure_turns.py — 声が地上に届かないターンを、呼びかけから鳴り終わりまで通すテスト

run_loop のループ、再生の側、run_pipeline、協働（ask_character）、声の道の判定（voice_paths）、知らせ（voice_notices）は
本物を通す。差し替えるのは、その外側の LLM、TTS の provider、音の再生、待ち時間だけ。見るのは、聞こえた順と、その時の画面。
"""

import json
import re
import threading
import time
import wave
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from lab_lounge import degradation, filler, graph, llm, run_loop, tts, voice_notices, voice_paths
from lab_lounge.character_status import CharacterStatusManager
from lab_lounge.characters import CHARACTER_REGISTRY, get_character
from lab_lounge.llm import LLMResult
from lab_lounge.mcp_servers import ask_character as collab

_NO_SERVER = ConnectionError("つながらない")  # 1 回で道の不調になる
_BAD_VOICE = RuntimeError("HTTP 500")          # その人の声だけの不調になる

# 聞こえる声
_DOWN = ["octamaid:スタジオのマイクが不調です。", "octamaid:ミミ様の声が、地上に届いていません。"]
_STILL = ["octamaid:ミミ様の声は、まだ地上に届いていません。"]
_AGAIN = ["octamaid:ミミ様の声が、また地上に届いていません。"]
_REMARK = ["octamaid:要点です。"]
_ANSWER = ["mimi:まとめますわ。"]
_FROM_ARUKA = ["aruka:代わりに伝えます。"]


def _until(condition) -> None:
    """条件が成り立つまで待つ（最大 5 秒）。"""
    limit = time.monotonic() + 5
    while not condition():
        assert time.monotonic() < limit, "待っていたことが起きなかった"
        time.sleep(0.005)


def _attempt(slug: str) -> voice_paths.Attempt:
    return voice_paths.Attempt(provider=get_character(slug).tts_provider, voice=slug, kind="filler", chars=1)


def _breaks(slug: str, exc: Exception = _NO_SERVER) -> None:
    """その人の声が作れなかったことにする（いまのターンの中の失敗として数える）。"""
    _attempt(slug).failed(type(exc)(*exc.args))


def _heals(slug: str) -> None:
    _attempt(slug).succeeded()


def _broken_before(slug: str, exc: Exception = _NO_SERVER, *, told: bool) -> None:
    """前のターンから続いている不調にする。"""
    voice_paths.begin_turn()
    _breaks(slug, exc)
    if told:
        path = voice_paths.path_of(get_character(slug).tts_provider)
        voice_paths.mark_told(path if voice_paths.is_down(path) else voice_paths.voice_unit(slug), scene="test")


@pytest.fixture
def show(monkeypatch, tmp_path):
    """ターンを流す道具。

    show.run(*slugs, **options)  呼びかけて、その数だけターンを回し、聞こえた声を "slug:文" の順で返す。
                                 作り置きの声は、ファイルの名前（"opener"、"bridge"、"degraded"）
    show.think       答えの LLM の代わりに呼ぶ関数。文字列を返せばその文が答え、例外なら投げる
    show.fail        声の slug → 投げる例外。show.cut_after は、何切れ出してから失敗するか
    show.at_synth    声の slug → 合成を始める時に呼ぶ関数
    show.at_chunk    一切れ（run の戻り値と同じ形）→ 列へ渡す直前に呼ぶ関数
    show.at_play     聞こえた声（run の戻り値と同じ形）→ 鳴らす時に呼ぶ関数
    show.at_notice   知らせの文の LLM を呼ぶ時に呼ぶ関数
    show.silent      一切れずつ渡さない provider にする声の slug
    show.pauses      鳴らす側が置いた間（秒）を、次に聞こえた声ごとに {声: 秒} で
    show.screens     声を鳴らし始めた時に出ていた、声の帯 {声: {種類: だれ}}
    show.done        ターンの最後に出した tts.done の (話した人, 文) の順
    show.ask(slug)   協働の相手に聞く（think の中で使う）。返った文を返す
    """
    from lab_lounge.wake_word import WakeWordResult

    monkeypatch.setenv("L2_USE_REAL_LLM", "true")
    monkeypatch.setenv("L2_USE_REAL_TTS", "true")
    monkeypatch.setenv("L2_TTS_OUTPUT_DIR", str(tmp_path / "out"))
    (tmp_path / "out").mkdir()
    for slug in CHARACTER_REGISTRY:
        (tmp_path / "cache" / slug).mkdir(parents=True)
        for name in ("opener_00", "bridge_00", *(f"degraded_{i:02d}" for i in range(10))):
            with wave.open(str(tmp_path / "cache" / slug / f"{name}.wav"), "wb") as out:
                out.setnchannels(1)
                out.setsampwidth(2)
                out.setframerate(24000)
                out.writeframes(b"\x00\x00" * 240)
    monkeypatch.setattr(filler, "_FILLER_CACHE_DIR", tmp_path / "cache")
    state = SimpleNamespace(
        heard=[], think=lambda: "まとめますわ。", fail={}, cut_after={}, at_synth={}, at_chunk={}, at_play={}, at_notice=lambda: None,
        silent=set(), pauses={}, screens={}, wakes=[], pause=0.0, cards=[], done=[],
    )
    state.bands = lambda: {kind: streak["model"] for kind, streak in degradation.snapshot().items() if kind.startswith("voice_")}

    def provider(text, *, voice, output_dir, speaker="", on_chunk_ready=None, **kwargs):
        state.at_synth.get(speaker, lambda: None)()
        spoken = tts._parse_voicepeak_json(text)[0]  # 本番の provider と同じ取り出し方
        parts = [part for part in re.split(r"(?<=。)", spoken) if part]
        for i, part in enumerate(parts):
            if speaker in state.fail and i == state.cut_after.get(speaker, 0):
                raise type(state.fail[speaker])(*state.fail[speaker].args)
            state.at_chunk.get(f"{speaker}:{part}", lambda: None)()
            if speaker not in state.silent:
                on_chunk_ready(f"{speaker}:{part}", part, i == len(parts) - 1, speaker)
        return tts.TTSResult(f"{speaker}:{spoken}", 700, voice, "wav", 24000, speaker)

    def play(url):
        voice = url if "/" not in url and "\\" not in url else re.split(r"[/\\]", url)[-1].split("_")[0]
        state.heard.append(voice)
        state.pauses[voice], state.pause = round(state.pause, 1), 0.0
        # WHY 待つ: 帯の出し入れは、先に流しているスレッドに任せて戻ることがある（voice_paths._flush）。
        #   任せた直後に見ると、ごくまれに、消える前の帯が写る
        _until(lambda: not voice_paths._state.flushing)
        state.screens[voice] = state.bands()
        state.at_play.get(voice, lambda: None)()

    def sleep(seconds):
        state.pause += seconds

    def run_graph(*args, **kwargs):
        text = state.think()
        return LLMResult(json.dumps({"response": text}, ensure_ascii=False) if text else "", "m", 1, 1, 1, "stop")

    def call_llm(text, **kwargs):
        state.at_notice()
        if kwargs["caller_slug"] == "octamaid":
            reply = "SAY: 要点です。\nLOG: 状態=不明"
        else:
            reply = json.dumps({"response": "代わりに伝えます。", "pose": "sad"}, ensure_ascii=False)
        return LLMResult(reply, kwargs["model"], 1, 1, 1, "end_turn")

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

    def publish_done(event):
        if event["type"] == "tts.done":
            state.done.append((event["payload"]["character"], event["payload"]["text"]))

    def answer_of(slug):
        text = {"octamaid": "SAY: 棚から始めます。"}.get(slug, "棚からですね。")
        return json.dumps({"response": text}, ensure_ascii=False)

    for name in tts._PROVIDERS:
        monkeypatch.setitem(tts._PROVIDERS, name, provider)
    monkeypatch.setattr(graph, "run_graph", run_graph)
    monkeypatch.setattr(llm, "call_llm", call_llm)
    monkeypatch.setattr(collab, "_generate_intro", lambda **kwargs: json.dumps({"response": "聞かせて。"}, ensure_ascii=False))
    monkeypatch.setattr(collab, "_run_collaboration_agent", lambda **kwargs: answer_of(state.target))
    monkeypatch.setattr("lab_lounge.bus.publish", publish_done)
    monkeypatch.setattr("lab_lounge.pipeline.publish", lambda event: None)
    monkeypatch.setattr("lab_lounge.obs.set_pose", lambda slug, pose: None)
    monkeypatch.setattr("lab_lounge.audio_io.play_audio_file", play)
    monkeypatch.setattr(filler, "_generate_filler_text", lambda slug, user_text="": None)
    monkeypatch.setattr(voice_paths, "start_watch", lambda: None)
    monkeypatch.setattr(run_loop, "publish", publish)
    monkeypatch.setattr(run_loop, "play_audio_file", play)
    monkeypatch.setattr(run_loop, "_is_filler_enabled", lambda: False)
    monkeypatch.setattr(run_loop, "_init_listener", lambda **kwargs: (Listener(), "bg-continuous"))
    # 鳴り終わって 5 秒後に立ち絵を戻す時計は、動かさない。後のテストの最中に鳴って、その立ち絵の記録に混ざる
    no_timer = SimpleNamespace(**{**vars(threading), "Timer": lambda *args: SimpleNamespace(start=lambda: None)})
    monkeypatch.setattr(run_loop, "threading", no_timer)
    # 再生の側の間は、待たずに長さだけを記録する。答えを待つ間の知らせは、本当に待つので短くする
    monkeypatch.setattr(run_loop, "time", SimpleNamespace(sleep=sleep, monotonic=time.monotonic))
    monkeypatch.setattr(voice_notices, "QUIET_BEFORE_NOTICE_SEC", 0.1)

    def ask(slug):
        state.target = slug
        return collab._ask_character_impl(slug, "どう始める？")

    def run(*slugs, **options):
        state.wakes = slugs
        for record in (state.heard, state.pauses, state.screens, state.cards, state.done):
            record.clear()
        rounds = iter(range(len(slugs) + 3))

        def tick():
            # 失敗のターンは回数に数えられない。次の呼びかけを待ち続けないように、ここで終わらせる
            if next(rounds, None) is None:
                raise KeyboardInterrupt

        monkeypatch.setattr(voice_paths, "tick", tick)
        run_loop.run_loop(max_turns=len(slugs), wake_backend="bg-continuous", wake_timeout=0.05, **options)
        return list(state.heard)

    state.ask, state.run = ask, run
    return state


# ─── スタジオのマイクの不調を、最初に知らせる ─────────────────────────


class TestFirstNotice:
    def _until_told(self, show):
        """答えを考えている間に、マイクが不調になり、知らせが鳴り終わるまで待つ。"""
        _breaks("mimi")
        _until(lambda: _DOWN[-1] in show.heard)

    def test_told_before_the_answer_is_ready(self, show):
        show.fail["mimi"] = _NO_SERVER
        show.think = lambda: self._until_told(show) or "まとめますわ。"
        assert show.run("mimi") == [*_DOWN, *_REMARK]
        assert voice_paths.is_told("studio")
        assert show.done == [("octamaid", "スタジオのマイクが不調です。ミミ様の声が、地上に届いていません。要点です。")]

    def test_told_when_the_watcher_notices_a_dead_server(self, show, monkeypatch):
        """つなぎの言葉も本編も、まだ失敗していない。見守りだけが、応答が無いことに気づいた。"""
        monkeypatch.setattr(voice_paths, "_is_responding", lambda path: path != "studio")

        def think():
            for _ in range(2):
                voice_paths._watch_once(voice_paths._state, ["studio"], threading.Event())
            _until(lambda: _DOWN[-1] in show.heard)
            return "まとめますわ。"

        show.think = think
        assert show.run("mimi") == [*_DOWN, *_REMARK]

    def test_told_while_the_synthesis_hangs(self, show):
        """本編の合成が固まったまま戻らない間にも、先に知らせる。"""
        show.at_synth["mimi"] = lambda: self._until_told(show)
        show.fail["mimi"] = _NO_SERVER
        assert show.run("mimi") == [*_DOWN, *_REMARK]

    def test_the_answer_failed_while_it_was_being_made(self, show):
        """作り終わるのを待ってから要点へ進む。2 回言わず、順番も入れ替わらない。"""
        failed = threading.Event()
        show.fail["mimi"] = _NO_SERVER
        show.at_synth["mimi"] = failed.set
        show.at_synth["octamaid"] = lambda: failed.wait(timeout=5) and time.sleep(0.1)
        show.think = lambda: _breaks("mimi") or "まとめますわ。"
        assert show.run("mimi") == [*_DOWN, *_REMARK]

    def test_the_answer_failed_between_the_two_sentences(self, show):
        """1 文目だけが列に入った時に、本編が失敗した。もう一度最初から言わない。"""
        failed = threading.Event()
        show.fail["mimi"] = _NO_SERVER
        show.at_synth["mimi"] = failed.set
        show.at_chunk[_DOWN[1]] = lambda: failed.wait(timeout=5) and time.sleep(0.2)
        show.think = lambda: (_breaks("mimi"), _until(lambda: _DOWN[0] in show.heard)) and "まとめますわ。"
        assert show.run("mimi") == [*_DOWN, *_REMARK]

    def test_only_once_when_both_start_together(self, show):
        """待つ間の知らせが作り始める前に、本編が失敗した。後から作り始めて、同じ一言を先に言ってしまわない。"""
        calls = []
        show.fail["mimi"] = _NO_SERVER
        # 1 回目の合成（本編が失敗した側の一言）だけを遅くする
        show.at_synth["octamaid"] = lambda: calls.append(1) or (len(calls) == 1 and time.sleep(0.5))
        # 間は、もう空いている。言うと決めれば、すぐに言える
        show.think = lambda: time.sleep(voice_notices.QUIET_BEFORE_NOTICE_SEC + 0.1) or "まとめますわ。"
        assert show.run("mimi") == [*_DOWN, *_REMARK]

    def test_no_pause_in_the_middle(self, show, monkeypatch):
        """間を置くのは、一言の前だけ。"""
        monkeypatch.setattr(voice_notices, "QUIET_BEFORE_NOTICE_SEC", 0.5)
        show.think = lambda: self._until_told(show) or "まとめますわ。"
        show.run("mimi")
        assert show.pauses[_DOWN[1]] == 0

    def test_a_frozen_octamaid_does_not_hold_the_turn(self, show, monkeypatch):
        """知らせの合成が固まったら、上限で見切って、答えの側の知らせへ進む。"""
        monkeypatch.setattr(run_loop, "_SIDE_VOICE_WAIT_SEC", 0.2)
        calls, release, took = [], threading.Event(), []
        show.fail["mimi"] = _NO_SERVER
        show.at_synth["octamaid"] = lambda: calls.append(1) or (len(calls) == 1 and release.wait(timeout=6))
        show.think = lambda: (_breaks("mimi"), _until(lambda: calls)) and "まとめますわ。"
        started = time.monotonic()
        heard = show.run("mimi")
        took.append(time.monotonic() - started)
        release.set()
        # 固まっていた分が、後のテストの最中に動かないように、終わるまで待つ
        _until(lambda: not any(thread.name == "waiting-notice" for thread in threading.enumerate()))
        assert heard == [*_DOWN, *_REMARK] and took[0] < 4

    def test_the_path_is_back_but_this_voice_is_not(self, show, monkeypatch):
        """一言のあとに道は直ったが、本人の声だけが作れなかった。起きたことは言い直さず、要点へ進む。"""
        monkeypatch.setattr(voice_notices, "tell_voice_missed", lambda *args, **kwargs: pytest.fail("言い直した"))
        show.fail["mimi"] = _BAD_VOICE
        show.think = lambda: (self._until_told(show), _heals("chisame")) and "まとめますわ。"
        assert show.run("mimi")[:3] == [*_DOWN, *_REMARK]

    def test_nobody_waits_for_a_notice_that_was_given_up(self, monkeypatch):
        """先に別の声が決まって言うのをやめた後は、作っている声が固まっていても、本編を待たせない。"""
        hold, making = threading.Event(), threading.Event()
        monkeypatch.setattr(voice_notices, "say_studio_down", lambda *a: making.set() or hold.wait(timeout=5))
        _broken_before("mimi", told=False)
        notice = run_loop._WaitingNotice.start_if_studio(
            run_loop.queue.Queue(), speaker_hint="mimi", hush=lambda: None, output_dir=".", status_manager=None,
        )
        assert making.wait(timeout=5)
        started = time.monotonic()
        assert notice.give_way() is False and notice.settle() is None
        assert time.monotonic() - started < 1
        hold.set()

    def test_after_the_filler_that_is_playing(self, show, monkeypatch):
        """鳴っているつなぎは最後まで待ち、次のつなぎは鳴らさない。"""
        monkeypatch.setattr(run_loop, "_is_filler_enabled", lambda: True)
        begun, ended = threading.Event(), []

        def opener():
            begun.set()
            time.sleep(0.2)
            ended.append(list(show.heard))

        show.at_play["opener"] = opener

        def think():
            assert begun.wait(timeout=5)
            self._until_told(show)
            return "まとめますわ。"

        show.fail["mimi"], show.think = _NO_SERVER, think
        assert show.run("mimi") == ["opener", *_DOWN, *_REMARK]
        assert ended == [["opener"]]

    def test_healed_just_before_saying_it(self, show, monkeypatch):
        """数秒の引っかかりで「不調です」と言わない。"""
        monkeypatch.setattr(voice_notices, "QUIET_BEFORE_NOTICE_SEC", 0.3)
        made = threading.Event()
        show.at_synth["octamaid"] = made.set

        def think():
            _breaks("mimi")
            assert made.wait(timeout=5)
            _heals("mimi")
            time.sleep(0.5)
            return "まとめますわ。"

        show.think = think
        assert show.run("mimi") == _ANSWER
        assert not voice_paths.is_told("studio")

    def test_the_answer_came_first(self, show, monkeypatch):
        """本人の声が列に入った後に「届いていません」とは言わない。"""
        monkeypatch.setattr(voice_notices, "QUIET_BEFORE_NOTICE_SEC", 0.5)
        made = threading.Event()
        show.at_synth["octamaid"] = made.set
        show.think = lambda: (_breaks("mimi"), made.wait(timeout=5)) and "まとめますわ。"
        assert show.run("mimi") == _ANSWER
        time.sleep(0.6)
        assert show.heard == _ANSWER and not voice_paths.is_told("studio")

    def test_given_up_just_before_the_queue(self, show, monkeypatch):
        """言うと決めてから列に入れるまでの間に、やめた。だれも聞いていないので、知らせたことにしない（「戻りました」も言わない）。"""
        real = run_loop._WaitingNotice._enqueue

        def give_up_first(self, *args):
            with self._lock:
                self._give_up()
            return real(self, *args)

        monkeypatch.setattr(run_loop._WaitingNotice, "_enqueue", give_up_first)
        made = threading.Event()
        show.at_synth["octamaid"] = made.set

        def think():
            _breaks("mimi")
            assert made.wait(timeout=5)
            _until(lambda: voice_notices.waiting_notice.get()._settled.is_set())
            _heals("mimi")
            return "まとめますわ。"

        show.think = think
        assert show.run("mimi") == _ANSWER
        assert not voice_paths.is_told("studio")
        assert [status for slug, status in show.cards if slug == "octamaid"] == ["talking", "ready"]

    def test_healed_while_saying_it(self, show):
        show.think = lambda: self._until_told(show) or "まとめますわ。"
        assert show.run("mimi") == [*_DOWN, *_STUDIO_BACK, *_ANSWER]

    @pytest.mark.parametrize("case", ["one_voice", "told", "both", "octamaid"])
    def test_not_said_while_waiting(self, show, case):
        """一人だけの不調、もう知らせた、送り出しも不調、呼ばれたのがオクタメイド。"""
        if case == "told":
            _broken_before("mimi", told=True)

        def think():
            if case == "both":
                _breaks("octamaid")
            _breaks("mimi", _BAD_VOICE if case == "one_voice" else _NO_SERVER)
            time.sleep(0.4)
            assert show.heard == []
            return "SAY: まとめます。" if case == "octamaid" else "まとめますわ。"

        show.think = think
        heard = show.run("octamaid" if case == "octamaid" else "mimi")
        assert heard[0] == ("octamaid:まとめます。" if case == "octamaid" else _ANSWER[0])

    def test_not_said_once_the_turn_has_a_voice(self, show):
        """協働の途中で不調になった。待つ間には言わず、本編が失敗した時に、一言と要点を続ける。"""
        def think():
            show.ask("octamaid")
            _breaks("mimi")
            show.fail["mimi"] = _NO_SERVER
            time.sleep(0.4)
            assert not voice_paths.is_told("studio")
            return "まとめますわ。"

        show.think = think
        heard = show.run("mimi")
        assert heard[-3:] == [*_DOWN, *_REMARK] and "octamaid:棚から始めます。" in heard[:-3]

    def test_a_failed_turn_waits_until_it_is_played(self, show):
        """例外で終わるターンでも、列が閉じるのが先にならない。"""
        def think():
            _breaks("mimi")
            _until(lambda: voice_paths.is_told("studio"))
            raise RuntimeError("壊れた")

        show.think = think
        show.at_play[_DOWN[0]] = lambda: time.sleep(0.2)
        # 答えの LLM の例外は、空の応答と同じ道（定型句）へ行く。同じターンで知らせたので、何も足さない
        assert show.run("mimi") == _DOWN

    def test_a_turn_that_ends_by_an_exception(self, show, monkeypatch):
        def broken(*args, **kwargs):
            _breaks("mimi")
            _until(lambda: voice_paths.is_told("studio"))
            raise RuntimeError("壊れた")

        monkeypatch.setattr(run_loop, "run_pipeline", broken)
        show.at_play[_DOWN[0]] = lambda: time.sleep(0.2)
        assert show.run("mimi") == _DOWN  # 本人の定型句は、届いていないので鳴らさない

    def test_an_exception_between_the_two_sentences(self, show, monkeypatch):
        """残りの一切れも、終わりの印より先に列へ入る。"""
        failed = threading.Event()

        def broken(*args, **kwargs):
            _breaks("mimi")
            _until(lambda: _DOWN[0] in show.heard)
            failed.set()
            raise RuntimeError("壊れた")

        monkeypatch.setattr(run_loop, "run_pipeline", broken)
        show.at_chunk[_DOWN[1]] = lambda: failed.wait(timeout=5) and time.sleep(0.2)
        assert show.run("mimi") == _DOWN

    def test_no_play_says_nothing(self, show):
        show.fail["mimi"] = _NO_SERVER
        assert show.run("mimi", skip_playback=True) == []
        assert not voice_paths.is_told("studio")


# ─── 知らせの前の間 ───────────────────────────────────────────────


class TestQuietBeforeANotice:
    @pytest.fixture
    def play(self, monkeypatch):
        """列の task を流し、鳴らした url ごとに、置いた間（秒）と、立ち絵や吹き出しが動いた時刻を返す。時計は偽物。"""
        def run(*tasks, before=None):
            clock = SimpleNamespace(now=100.0)
            seen = SimpleNamespace(played={}, shown=[])

            def sleep(seconds):
                clock.now += seconds

            def sound(url):
                seen.played[url] = round(clock.now - seen.free, 2)
                clock.now += 5.0  # 1 切れは 5 秒
                seen.free = clock.now

            monkeypatch.setattr(voice_notices, "_monotonic", lambda: clock.now)
            monkeypatch.setattr(run_loop, "time", SimpleNamespace(sleep=sleep))
            monkeypatch.setattr(run_loop.threading, "Timer", lambda *a, **k: SimpleNamespace(start=lambda: None, daemon=True))
            seen.free = clock.now
            if before is not None:  # 列を通らない音が、ターンの頭からこの秒数で鳴り終わった
                with voice_notices.sounding("mimi"):
                    clock.now += before
                clock.now -= before
            queue = run_loop.queue.Queue()
            for task in tasks:
                if callable(task):
                    task(clock)
                    continue
                queue.put({"text": task["url"], "is_last": False, "pose": None, **task})
            queue.put(None)
            run_loop._run_playback_worker(
                queue, publish_bubble_fn=lambda *a: seen.shown.append((a[0], clock.now)), play_audio_fn=sound,
                cleanup_audio_fn=lambda url: None, set_pose_fn=lambda slug, pose: seen.shown.append((slug, clock.now)),
                done_delay_seconds=0.0,
            )
            return seen

        return run

    def test_after_another_voice_the_longer_one_only(self, play):
        """話す人が替わる 0.5 秒とは足し合わせない。立ち絵と吹き出しは、間の後。"""
        seen = play({"url": "a", "character": "mimi"}, {"url": "b", "character": "octamaid", "quiet_sec": 3.0},
                    {"url": "c", "character": "octamaid"}, {"url": "d", "character": "octamaid", "quiet_sec": 1.0},
                    {"url": "e", "character": "mimi"})
        assert seen.played == {"a": 0.0, "b": 3.0, "c": 0.0, "d": 1.0, "e": 0.5}
        assert min(at for slug, at in seen.shown if slug == "octamaid") == 108.0

    def test_after_a_sound_outside_the_queue(self, play):
        assert play({"url": "b", "character": "octamaid", "quiet_sec": 3.0}, before=2.0).played == {"b": 5.0}

    def test_from_the_beginning_of_the_turn(self, play):
        assert play({"url": "b", "character": "octamaid", "quiet_sec": 3.0}).played == {"b": 3.0}

    def test_through_the_loop(self, show):
        """アルカ、先の一言、要点。文を作るのに間より長くかかったら、足さない。"""
        show.fail["octamaid"] = _NO_SERVER
        show.think = lambda: "SAY: まとめます。"
        assert show.run("octamaid") == _FROM_ARUKA
        assert 2.5 <= show.pauses[_FROM_ARUKA[0]] <= 3.0

    def test_first_line_and_remark_through_the_loop(self, show):
        show.fail["mimi"] = _NO_SERVER
        show.run("mimi")
        assert 2.5 <= show.pauses[_DOWN[0]] <= 3.0 and show.pauses[_DOWN[1]] == 0.0
        assert 0.5 <= show.pauses[_REMARK[0]] <= 1.0

    def test_no_pause_when_the_line_took_longer(self, show, monkeypatch):
        monkeypatch.setattr(voice_notices, "QUIET_BEFORE_REMARK_SEC", 0.0)
        real = voice_notices.quiet_left
        monkeypatch.setattr(voice_notices, "quiet_left", lambda seconds, started: real(seconds / 100, started))
        show.fail["octamaid"], show.at_notice = _NO_SERVER, lambda: time.sleep(0.2)
        show.think = lambda: "SAY: まとめます。"
        show.run("octamaid")
        assert show.pauses[_FROM_ARUKA[0]] == 0.0

    def test_the_filler_leaves_the_time(self, show, monkeypatch):
        """つなぎの輪は、列を通らずに直接鳴らす。その音からも数える。"""
        noted = []

        @contextmanager
        def sounding(slug):
            yield
            noted.append((slug, list(show.heard)))

        monkeypatch.setattr(voice_notices, "sounding", sounding)
        stop = threading.Event()
        show.at_play["bridge"] = stop.set
        filler_ready = threading.Event()
        monkeypatch.setattr(filler, "_generate_filler_text", lambda slug, user_text="": filler_ready.wait(timeout=5) and None)
        filler.run_filler_loop("mimi", stop)
        filler_ready.set()
        assert noted == [("mimi", ["opener"]), ("mimi", ["opener", "bridge"])]


# ─── 2 回目から ───────────────────────────────────────────────────


class TestFromTheSecondTime:
    def test_the_remark_each_turn(self, show, monkeypatch):
        monkeypatch.setattr(voice_notices, "QUIET_BEFORE_REMARK_SEC", 30.0)
        show.fail["mimi"] = _NO_SERVER
        assert show.run("mimi", "mimi", "mimi") == [*_DOWN, *_REMARK, *_STILL, *_REMARK, *_STILL, *_REMARK]
        assert show.pauses[_REMARK[0]] > 15  # 一言が鳴り終わってからの間

    def test_the_band_stays_until_the_remark_is_over(self, show):
        _broken_before("mimi", told=True)
        show.fail["mimi"] = _NO_SERVER
        show.at_notice = lambda: _heals("mimi")
        assert show.run("mimi") == [*_STILL, *_REMARK]
        assert show.screens[_REMARK[0]] == {"voice_studio_down": "irodori_vd"} and show.bands() == {}

    def test_silent_when_switched_off(self, show, monkeypatch):
        monkeypatch.setenv("L2_VOICE_STUDIO_REPEAT_NOTICE", "false")
        show.fail["mimi"] = _NO_SERVER
        assert show.run("mimi", "mimi") == [*_DOWN, *_REMARK]


# ─── 話す本文が無いとき ────────────────────────────────────────────


class TestNothingToSay:
    """答えの LLM が空を返したターン。ふつうは、作り置きの定型句を本人の声で鳴らす。"""

    @pytest.fixture(autouse=True)
    def _empty(self, show, monkeypatch):
        show.think = lambda: ""

    def test_the_phrase_is_played_while_the_voice_is_heard(self, show):
        assert show.run("mimi") == ["degraded"]

    def test_before_and_after_telling(self, show):
        _broken_before("mimi", told=False)
        seen = []
        show.at_play[_STILL[0]] = lambda: seen.append([status for slug, status in show.cards if slug == "mimi"][-1])
        assert show.run("mimi", "mimi") == [*_DOWN, *_STILL]
        assert seen == ["ready"]  # 本人のカードは「話しています」のままにしない

    def test_nothing_more_in_the_turn_that_told(self, show):
        show.think = lambda: (_breaks("mimi"), _until(lambda: _DOWN[-1] in show.heard)) and ""
        assert show.run("mimi") == _DOWN
        assert show.done == [("octamaid", "スタジオのマイクが不調です。ミミ様の声が、地上に届いていません。")]

    def test_between_the_two_sentences(self, show):
        failed = threading.Event()
        show.at_chunk[_DOWN[1]] = lambda: failed.wait(timeout=5) and time.sleep(0.2)

        def think():
            _breaks("mimi")
            _until(lambda: _DOWN[0] in show.heard)
            failed.set()
            return ""

        show.think = think
        assert show.run("mimi") == _DOWN

    @pytest.mark.parametrize("slug, exc, expected", [
        ("mimi", _NO_SERVER, [*_DOWN, *_STILL]),
        ("mimi", _BAD_VOICE, []),  # 一人だけの不調では、だれも話さない
        ("octamaid", _NO_SERVER, []),
    ])
    def test_no_ready_made_phrase(self, show, tmp_path, slug, exc, expected):
        """定型句の WAV を作っていない環境。その場でも作れなければ、WAV があるときと同じに進む。"""
        for path in (tmp_path / "cache" / slug).glob("degraded_*.wav"):
            path.unlink()
        show.fail[slug] = exc
        assert show.run(slug, *([slug] if expected else [])) == expected
        if not expected:
            assert show.cards[-1] == (slug, "ready")

    def test_no_ready_made_phrase_and_no_play(self, show, tmp_path):
        """再生しない呼び方では、知らせを作らない。"""
        for path in (tmp_path / "cache" / "mimi").glob("degraded_*.wav"):
            path.unlink()
        show.fail["mimi"] = _NO_SERVER
        show.at_synth["octamaid"] = lambda: pytest.fail("鳴らさない知らせを作った")
        assert show.run("mimi", skip_playback=True) == []
        assert voice_paths.is_down("studio") and not voice_paths.is_told("studio")

    def test_silent_the_second_time_when_switched_off(self, show, monkeypatch):
        monkeypatch.setenv("L2_VOICE_STUDIO_REPEAT_NOTICE", "false")
        _broken_before("mimi", told=True)
        assert show.run("mimi") == []

    @pytest.mark.parametrize("slug, exc", [("mimi", _BAD_VOICE), ("octamaid", _NO_SERVER)])
    def test_nobody_speaks_for_one_voice_or_the_sender(self, show, slug, exc):
        _broken_before(slug, exc, told=False)
        assert show.run(slug) == []
        assert show.cards[-1] == (slug, "ready")

    def test_broken_while_it_was_waiting_in_the_queue(self, show):
        """列に入れた後、鳴らす前に壊れた分も鳴らさない。"""
        _broken_before("mimi", _BAD_VOICE, told=False)
        _heals("mimi")
        real = filler.prepare_degraded_audio

        def prepare(*args, **kwargs):
            audio = real(*args, **kwargs)
            voice_paths.begin_turn()
            _breaks("mimi", _BAD_VOICE)
            return audio

        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(filler, "prepare_degraded_audio", prepare)
            assert show.run("mimi") == []

    @pytest.mark.parametrize("broken", [True, False])
    def test_a_turn_that_ended_by_an_exception(self, show, monkeypatch, broken):
        def fail(*args, **kwargs):
            raise RuntimeError("壊れた")

        monkeypatch.setattr(run_loop, "run_pipeline", fail)
        if broken:
            _broken_before("mimi", told=True)
        assert show.run("mimi") == ([] if broken else ["degraded"])


# ─── 「戻りました」 ───────────────────────────────────────────────


_STUDIO_BACK = ["octamaid:スタジオのマイクが戻りました。"]
_SENDER_BACK = ["octamaid:送り出しが戻りました。"]
_INTRO = ["mimi:聞かせて。"]


def _back(slug: str) -> None:
    """その人の声の道の不調を知らせた後に、直った形にする（「戻りました」の予約が立つ）。"""
    _broken_before(slug, told=True)
    _heals(slug)
    assert voice_paths.recovery_reserved(voice_paths.path_of(get_character(slug).tts_provider))


class TestRecovered:
    @pytest.mark.parametrize("slugs, expected", [
        (["mimi"], [*_STUDIO_BACK]),
        (["octamaid"], [*_SENDER_BACK]),
        (["mimi", "octamaid"], [*_SENDER_BACK, *_STUDIO_BACK]),
    ])
    def test_after_the_answer_and_only_once(self, show, slugs, expected):
        for slug in slugs:
            _back(slug)
        assert show.run("mimi", "mimi") == [*_ANSWER, *expected, *_ANSWER]

    def test_a_turn_of_octamaid(self, show):
        """送り出しはターンの初め。スタジオのマイクは、スタジオの人の声が届いていないので、次へ残る。"""
        _back("octamaid"), _back("mimi")
        show.think = lambda: "SAY: まとめます。"
        assert show.run("octamaid") == [*_SENDER_BACK, "octamaid:まとめます。"]
        assert voice_paths.recovery_reserved("studio")

    def test_a_turn_of_octamaid_that_asked_someone(self, show):
        """スタジオの人が答えたので、オクタメイドの締めの声のあとに言う。"""
        _back("mimi")
        show.think = lambda: show.ask("mimi") and "SAY: まとめます。"
        heard = show.run("octamaid")
        assert heard[-3:] == ["mimi:棚からですね。", "octamaid:まとめます。", *_STUDIO_BACK]

    def test_the_studio_is_said_after_the_whole_collaboration(self, show):
        """導入セリフと相手の答えの間にも、相手の答えと締めの声の間にも割り込まない。"""
        _back("mimi")
        show.think = lambda: show.ask("chisame") and "まとめますわ。"
        assert show.run("mimi") == [*_INTRO, "bridge", "chisame:棚からですね。", *_ANSWER, *_STUDIO_BACK]

    def test_just_before_octamaid_answers(self, show):
        """相手のつなぎの代わり。2 回目の協働では、いつものつなぎに戻る。"""
        _back("octamaid")
        show.think = lambda: (show.ask("octamaid"), show.ask("octamaid")) and "まとめますわ。"
        assert show.run("mimi") == [
            *_INTRO, *_SENDER_BACK, "octamaid:棚から始めます。", *_INTRO, "bridge", "octamaid:棚から始めます。", *_ANSWER,
        ]

    def test_octamaid_did_not_answer(self, show, monkeypatch):
        """オクタメイドに聞いたのに答えが無いときは、ふつうのターンと同じで、最後に言う。"""
        def broken(**kwargs):
            raise RuntimeError("壊れた")

        monkeypatch.setattr(collab, "_run_collaboration_agent", broken)
        _back("octamaid")
        show.think = lambda: show.ask("octamaid") and "まとめますわ。"
        assert show.run("mimi") == [*_INTRO, *_ANSWER, *_SENDER_BACK]

    def test_broken_again_while_the_introduction_is_played(self, show):
        """作り終わった「戻りました」も、言う前にもう一度見る。答えの声でまた直ったので、締めの声のあとに言う。"""
        _back("octamaid")
        made = threading.Event()
        show.at_synth["octamaid"] = made.set

        def introduce():
            assert made.wait(timeout=5)
            _breaks("octamaid")

        show.at_play[_INTRO[0]] = introduce
        show.think = lambda: show.ask("octamaid") and "まとめますわ。"
        heard = [voice for voice in show.run("mimi") if voice != "bridge"]  # つなぎは、鳴る時に直っていれば鳴る
        assert heard == [*_INTRO, "octamaid:棚から始めます。", *_ANSWER, *_SENDER_BACK]

    @pytest.mark.parametrize("slug, line", [("mimi", _STUDIO_BACK), ("octamaid", _SENDER_BACK)])
    def test_broken_again_while_the_answer_is_played(self, show, slug, line):
        """長い答えの間に、また壊れた。直っていないのに「戻りました」と言わない。"""
        _back(slug)
        show.at_play[_ANSWER[0]] = lambda: time.sleep(0.2) or _breaks(slug)
        assert show.run("mimi") == _ANSWER

    @pytest.mark.parametrize("slug", ["mimi", "octamaid"])
    def test_broken_again_while_the_line_is_being_made(self, show, slug):
        """「戻りました」を作っている間に、また壊れた。"""
        _back(slug)
        show.at_synth["octamaid"] = lambda: _breaks(slug)
        assert show.run("mimi") == _ANSWER

    def test_the_second_line_is_decided_after_the_first(self, show):
        """両方の予約。送り出しの声が鳴っている間に、スタジオのマイクがまた壊れた。"""
        _back("mimi"), _back("octamaid")
        show.at_play[_SENDER_BACK[-1]] = lambda: time.sleep(0.2) or _breaks("mimi")
        assert show.run("mimi") == [*_ANSWER, *_SENDER_BACK]

    def test_left_to_the_next_turn_after_an_exception(self, show, monkeypatch):
        _back("mimi"), _back("octamaid")
        real, first = run_loop.run_pipeline, iter([True])

        def once_broken(*args, **kwargs):
            if next(first, False):
                kwargs["on_tts_chunk_ready"]("mimi:途中まで。", "途中まで。", True, "mimi")
                raise RuntimeError("壊れた")
            return real(*args, **kwargs)

        monkeypatch.setattr(run_loop, "run_pipeline", once_broken)
        heard = show.run("mimi", "mimi")
        assert heard[0] == "mimi:途中まで。"
        assert heard[-3:] == [*_ANSWER, *_SENDER_BACK, *_STUDIO_BACK]
        assert not {*_SENDER_BACK, *_STUDIO_BACK} & {*heard[:-3]}

    def test_a_voice_without_chunks_leaves_it(self, show):
        """本編は終わりの印の後に鳴る。その前には言わず、次のターンへ残す。"""
        _back("mimi")
        show.silent = {"mimi"}
        assert show.run("mimi") == _ANSWER
        assert voice_paths.recovery_reserved("studio")

    def test_not_when_only_a_ready_made_voice_was_heard(self, show):
        """定型句は作り置きなので、スタジオの声が届いた証しにならない。"""
        _back("mimi")
        show.think = lambda: ""
        assert show.run("mimi") == ["degraded"]
        assert voice_paths.recovery_reserved("studio")

    def test_when_only_the_notice_was_heard(self, show):
        """本人の声が無くても、答えを待つ間の知らせが鳴ったターンなら、そのあとに言う。"""
        _back("octamaid")
        show.think = lambda: (_breaks("mimi"), _until(lambda: _DOWN[-1] in show.heard)) and ""
        assert show.run("mimi") == [*_DOWN, *_SENDER_BACK]

    def test_the_usual_filler_when_it_could_not_be_said(self, show, monkeypatch):
        monkeypatch.setattr(voice_notices, "say_recovery", lambda path, outlet: voice_notices.NoticeResult("octamaid", reason="cancelled"))
        _back("octamaid")
        show.think = lambda: show.ask("octamaid") and "まとめますわ。"
        assert show.run("mimi") == [*_INTRO, "bridge", "octamaid:棚から始めます。", *_ANSWER]

    def test_the_queue_was_thrown_away_while_waiting(self, show, monkeypatch):
        """挙手の片づけが、「ここまで鳴り終わった」の目印まで捨てると、ターンが終わらなくなる。"""
        queues, real, held = [], run_loop._run_playback_worker, []
        monkeypatch.setattr(run_loop, "_run_playback_worker", lambda q, **kwargs: queues.append(q) or real(q, **kwargs))

        def is_waited_for(task):
            """だれかが待っている目印（Event）か。帯を残すのをやめる目印は、捨てられてもターンは終わる。"""
            return isinstance(getattr(task.get("_reached"), "__self__", None), threading.Event)

        def drained():
            queues[0].put({"_drain": True})
            _until(lambda: any(is_waited_for(task) for task in list(queues[0].queue)))

        def close():
            held.append(True)
            queues[0].put(None)

        # 終わらなくなったら、列を閉じて、赤くして終わる
        rescue = threading.Timer(5, close)
        rescue.daemon = True
        rescue.start()
        show.at_play[_ANSWER[0]] = drained
        heard = show.run("mimi")
        rescue.cancel()
        assert heard == _ANSWER and not held

    def test_the_card_of_octamaid(self, show):
        _back("mimi")
        show.run("mimi")
        assert [status for slug, status in show.cards if slug == "octamaid"] == ["talking", "ready"]

    def test_too_late_is_carried_over(self, show, monkeypatch):
        monkeypatch.setattr(run_loop, "_RECOVERY_WAIT_SEC", 0.1)
        _back("octamaid")
        ready = threading.Event()
        show.at_synth["octamaid"] = lambda: ready.wait(timeout=5)
        assert show.run("mimi") == _ANSWER
        ready.set()
        _until(lambda: voice_paths.recovery_reserved("sender"))
        assert show.run("mimi") == [*_ANSWER, *_SENDER_BACK]

    def test_given_up_just_before_the_queue(self, show, monkeypatch):
        """間に合わないとあきらめたのと入れ違いにできた声。鳴っていないので、次のターンへ持ち越す。"""
        real, first = run_loop._Recovery._enqueue, iter([True])

        def give_up_first(self, *args):
            if next(first, False):
                with self._lock:
                    self._given_up = True
                    self._settled.set()
            return real(self, *args)

        monkeypatch.setattr(run_loop._Recovery, "_enqueue", give_up_first)
        _back("octamaid")
        assert show.run("mimi", "mimi") == [*_ANSWER, *_ANSWER, *_SENDER_BACK]

    def test_nobody_waits_in_a_queue_that_is_closed(self, show):
        """ターンが終わった後に、時間切れの道具のスレッドが「戻りました」を言おうとした。待ち続けず、予約も使わない。"""
        kept = []
        show.think = lambda: kept.append(voice_notices.wait_until_played.get()) or "まとめますわ。"
        show.run("mimi")
        started = time.monotonic()
        assert kept[0]() is False
        assert time.monotonic() - started < 1


# ─── 不調と言ったターンのうちに直った ─────────────────────────────────


class TestBackInTheSameTurn:
    """「声が届いていません」のすぐ後に本人が話すと、知らせが間違いだったように聞こえるので、先に「戻りました」と言う。"""

    @pytest.fixture
    def told(self, show):
        """答えを考えている間に不調になり、知らせが鳴り終わった所まで進める関数。"""
        def wait():
            _breaks("mimi")
            _until(lambda: voice_paths.is_told("studio") and _DOWN[-1] in show.heard)

        return wait

    @pytest.fixture
    def second_synth(self, show):
        """オクタメイドの 2 回目の合成（「戻りました」）の時だけ、渡した関数を呼ぶようにする。"""
        def arrange(action):
            calls = []
            show.at_synth["octamaid"] = lambda: calls.append(1) or (len(calls) == 2 and action())

        return arrange

    def test_said_without_waiting_for_the_answer(self, show, told, monkeypatch):
        monkeypatch.setattr(voice_notices, "QUIET_BEFORE_REMARK_SEC", 30.0)
        show.think = lambda: (told(), _heals("chisame"), _until(lambda: _STUDIO_BACK[0] in show.heard)) and "まとめますわ。"
        assert show.run("mimi") == [*_DOWN, *_STUDIO_BACK, *_ANSWER]
        assert show.pauses[_STUDIO_BACK[0]] > 15 and show.pauses[_ANSWER[0]] == 0.5  # 前の声が鳴り終わってからの間

    def test_not_twice(self, show, told):
        turns = iter([lambda: (told(), _heals("chisame"), _until(lambda: _STUDIO_BACK[0] in show.heard)), lambda: None])
        show.think = lambda: (next(turns)(), "まとめますわ。")[1]
        assert show.run("mimi", "mimi") == [*_DOWN, *_STUDIO_BACK, *_ANSWER, *_ANSWER]
        assert not voice_paths.recovery_reserved("studio")

    def test_the_first_words_show_it_is_back(self, show, told, monkeypatch):
        """道の判定が直るのは、答えを全部作った後。見守りも気づいていない。それでも、答えの前に言う。"""
        monkeypatch.setattr(voice_notices, "QUIET_BEFORE_REMARK_SEC", 30.0)
        judged = []
        show.at_chunk["mimi:二。"] = lambda: (
            _until(lambda: "mimi:一。" in show.heard), judged.append(voice_paths.is_down("studio")),
        )
        show.think = lambda: told() or "一。二。"
        assert show.run("mimi") == [*_DOWN, *_STUDIO_BACK, "mimi:一。", "mimi:二。"]
        assert judged == [True]
        assert show.screens[_STUDIO_BACK[0]] == {} and show.pauses[_STUDIO_BACK[0]] > 15

    def test_a_collaboration(self, show, told):
        """導入セリフの前に 1 回だけ。相手の答えと、締めの声の前には言わない。"""
        show.think = lambda: (told(), show.ask("chisame")) and "まとめますわ。"
        assert show.run("mimi") == [*_DOWN, *_STUDIO_BACK, *_INTRO, "bridge", "chisame:棚からですね。", *_ANSWER]

    @pytest.mark.parametrize("noticed", [True, False], ids=["見守りが気づいた", "気づいていない"])
    def test_not_between_the_words_of_another_path(self, show, told, monkeypatch, noticed):
        """導入セリフは作れず、オクタメイドの答えが 2 切れ並ぶ。その間に直っても、話し手の声の前まで待つ。"""
        monkeypatch.setattr(collab, "_run_collaboration_agent", lambda **kwargs: json.dumps({"response": "SAY: 一。二。"}))
        show.at_chunk["octamaid:二。"] = lambda: (noticed and _heals("chisame"), time.sleep(0.2))

        def think():
            told()
            show.fail["mimi"] = _NO_SERVER
            show.ask("octamaid")
            show.fail.clear()
            return "まとめますわ。"

        show.think = think
        heard = [voice for voice in show.run("mimi") if voice != "bridge"]
        assert heard == [*_DOWN, "octamaid:一。", "octamaid:二。", *_STUDIO_BACK, *_ANSWER]

    def test_too_late(self, show, told, second_synth, monkeypatch):
        """間に合わなければ、答えを先に鳴らし、終わりに言う。"""
        monkeypatch.setattr(run_loop, "_RECOVERY_WAIT_SEC", 0.1)
        answered = threading.Event()
        second_synth(lambda: answered.wait(timeout=5))

        def answer_is_played():
            monkeypatch.setattr(run_loop, "_RECOVERY_WAIT_SEC", 5.0)
            answered.set()
            _until(lambda: voice_paths.recovery_reserved("studio"))

        show.at_play[_ANSWER[0]] = answer_is_played
        show.think = lambda: told() or "まとめますわ。"
        assert show.run("mimi") == [*_DOWN, *_ANSWER, *_STUDIO_BACK]

    @pytest.mark.parametrize("noticed", [True, False], ids=["見守りが気づいた", "気づいていない"])
    @pytest.mark.parametrize("sender_heals", [True, False])
    def test_could_not_be_made(self, show, told, sender_heals, noticed):
        """送り出しも不調。答えを先に鳴らし、終わりに言う。まだ不調なら、言わない。"""
        def think():
            told()
            show.fail["octamaid"] = _NO_SERVER
            if noticed:
                _heals("chisame")
                _until(lambda: voice_paths.is_down("sender"))
            return "まとめますわ。"

        def answer_is_played():
            if sender_heals:
                show.fail.clear()
                _heals("octamaid")

        show.at_play[_ANSWER[0]], show.think = answer_is_played, think
        assert show.run("mimi") == [*_DOWN, *_ANSWER, *(_STUDIO_BACK if sender_heals else [])]

    def test_a_second_try_before_the_answer(self, show, told):
        """答えを待つ間には言えなかったが、答えができた時には、送り出しも戻っていた。"""
        def think():
            told()
            show.fail["octamaid"] = _NO_SERVER
            _heals("chisame")
            _until(lambda: voice_paths.is_down("sender"))
            show.fail.clear()
            _heals("octamaid")
            return "まとめますわ。"

        show.think = think
        assert show.run("mimi") == [*_DOWN, *_STUDIO_BACK, *_ANSWER]

    def test_broken_again_while_the_notice_is_played(self, show):
        """知らせが鳴っている間に直って、鳴り終わる前にまた壊れた。直ったかは、鳴り終わってから決める。"""
        broken = threading.Event()
        show.at_play[_DOWN[0]] = lambda: (_until(lambda: voice_paths.is_told("studio")), _heals("chisame"))
        show.at_play[_DOWN[1]] = lambda: (time.sleep(0.2), _breaks("chisame"), broken.set())
        show.fail["mimi"] = _NO_SERVER
        show.think = lambda: (_breaks("mimi"), broken.wait(timeout=5)) and "まとめますわ。"
        assert show.run("mimi") == [*_DOWN, *_REMARK]

    def test_broken_again_while_it_is_being_made(self, show, told, second_synth):
        """答えを作り終えて、また直ったので、終わりに言う。"""
        second_synth(lambda: _breaks("chisame"))
        show.think = lambda: told() or "まとめますわ。"
        assert show.run("mimi") == [*_DOWN, *_ANSWER, *_STUDIO_BACK]

    def test_back_after_the_answer_was_lost(self, show, told):
        """要点を作っている間に直った。このターンでは言わず、次に本人の声が届いたターンの、答えのあとに言う。"""
        turns = iter([told, show.fail.clear])
        show.fail["mimi"] = _NO_SERVER
        show.at_notice = lambda: (_heals("chisame"), time.sleep(0.2))
        show.think = lambda: (next(turns)(), "まとめますわ。")[1]
        assert show.run("mimi", "mimi") == [*_DOWN, *_REMARK, *_ANSWER, *_STUDIO_BACK]

    def test_the_answer_was_lost_while_it_was_being_made(self, show, told, second_synth, monkeypatch):
        """作りかけの「戻りました」はやめて、でき上がるのを待たずに要点へ進む。"""
        monkeypatch.setattr(run_loop, "_RECOVERY_WAIT_SEC", 30.0)
        making, remarked = threading.Event(), threading.Event()
        second_synth(lambda: making.set() or remarked.wait(timeout=5))
        show.fail["mimi"], show.at_notice = _BAD_VOICE, remarked.set
        show.think = lambda: (told(), _heals("chisame"), making.wait(timeout=5)) and "まとめますわ。"
        assert show.run("mimi") == [*_DOWN, *_REMARK]
        assert not voice_paths.said_recovered("studio")

    def test_the_answer_was_lost_after_saying_it(self, show, told):
        """直ったと言ったばかりなので、壊れ直したことから言う。"""
        show.fail["mimi"] = _NO_SERVER
        show.think = lambda: (told(), _heals("chisame"), _until(lambda: _STUDIO_BACK[0] in show.heard)) and "まとめますわ。"
        assert show.run("mimi") == [*_DOWN, *_STUDIO_BACK, *_AGAIN, *_REMARK]
        assert show.done == [("octamaid", "".join(voice.split(":")[1] for voice in [*_DOWN, *_AGAIN, *_REMARK]))]

    def test_only_this_voice_was_lost_after_saying_it(self, show, told, monkeypatch):
        """マイクは直っていて、本人の声だけが作れなかった。マイクの不調とは言わない。"""
        missed, real = [], voice_notices.tell_voice_missed
        monkeypatch.setattr(voice_notices, "tell_voice_missed", lambda *args, **kwargs: missed.append(1) or real(*args, **kwargs))
        show.fail["mimi"] = _BAD_VOICE
        show.think = lambda: (told(), _heals("chisame"), _until(lambda: _STUDIO_BACK[0] in show.heard)) and "まとめますわ。"
        assert show.run("mimi") == [*_DOWN, *_STUDIO_BACK, *_REMARK] and missed == [1]
        assert show.done == [("octamaid", "".join(voice.split(":")[1] for voice in [*_DOWN, *_REMARK]))]

    def test_silent_after_saying_it_when_switched_off(self, show, told, monkeypatch):
        monkeypatch.setenv("L2_VOICE_STUDIO_REPEAT_NOTICE", "false")
        show.fail["mimi"] = _NO_SERVER
        show.think = lambda: (told(), _heals("chisame"), _until(lambda: _STUDIO_BACK[0] in show.heard)) and "まとめますわ。"
        assert show.run("mimi") == [*_DOWN, *_STUDIO_BACK]
        assert show.done == [("octamaid", "".join(voice.split(":")[1] for voice in _DOWN))]

    def test_told_in_an_earlier_turn(self, show):
        """前のターンまでに知らせた不調は、今までどおり、答えのあと。"""
        _broken_before("mimi", told=True)
        assert show.run("mimi") == [*_ANSWER, *_STUDIO_BACK]

    @pytest.mark.parametrize("said", [True, False])
    def test_a_turn_that_ends_by_an_exception(self, show, told, monkeypatch, said):
        """言ったなら、次のターンでは言わない。言えていなければ、次のターンへ残る。"""
        real, first = run_loop.run_pipeline, iter([True])

        def once_broken(*args, **kwargs):
            if next(first, False):
                told()
                if said:
                    _heals("chisame")
                    _until(lambda: _STUDIO_BACK[0] in show.heard)
                raise RuntimeError("壊れた")
            return real(*args, **kwargs)

        monkeypatch.setattr(run_loop, "run_pipeline", once_broken)
        assert show.run("mimi", "mimi") == [
            *_DOWN, *([*_STUDIO_BACK, "degraded", *_ANSWER] if said else [*_ANSWER, *_STUDIO_BACK]),
        ]

    def test_an_exception_while_it_is_being_made(self, show, told, second_synth, monkeypatch):
        """作り終わるまで、終わりの印を待たせる。"""
        failed = threading.Event()
        second_synth(lambda: failed.wait(timeout=5) and time.sleep(0.2))

        def broken(*args, **kwargs):
            told()
            _heals("chisame")
            _until(lambda: not voice_paths.recovery_reserved("studio"))
            failed.set()
            raise RuntimeError("壊れた")

        monkeypatch.setattr(run_loop, "run_pipeline", broken)
        monkeypatch.setattr(run_loop, "_queue_degraded_line", lambda *args: "")
        assert show.run("mimi") == [*_DOWN, *_STUDIO_BACK]

    def test_another_voice_comes_first_by_a_moment(self, show, monkeypatch):
        """直ったと気づいたのと入れ違いに、オクタメイドの答えが並び始めた。答えの切れ目には挟まない。"""
        _back("mimi")
        queue, ended, seen = run_loop.queue.Queue(), threading.Event(), threading.Event()
        back = run_loop._BackBeforeAnswer(queue, output_dir=".", status_manager=None)
        back.allow()
        ended.set()

        def reserved(path):
            if threading.current_thread() is not watcher:
                return False
            seen.set()
            return back._others.wait(timeout=5)

        monkeypatch.setattr(voice_paths, "recovery_reserved", reserved)
        watcher = threading.Thread(target=back.watch, args=(ended,), daemon=True)
        watcher.start()
        assert seen.wait(timeout=5)
        with back.before_voice("octamaid", voice_paths.made_now(), ready_made=False):
            queue.put({"url": "答え"})
        watcher.join(timeout=5)
        assert not watcher.is_alive() and [task["url"] for task in list(queue.queue) if "url" in task] == ["答え"]

    @pytest.mark.parametrize("healed", [True, False])
    @pytest.mark.parametrize("character, ready_made", [("mimi", True), ("octamaid", False)])
    def test_a_voice_that_does_not_show_it(self, show, healed, character, ready_made):
        """作り置きの声と、ほかの道の声は、直った印にならない。直ったと分かっている時だけ、その前に言う。"""
        _broken_before("mimi", told=True)
        if healed:
            _heals("mimi")
        queue = run_loop.queue.Queue()
        back = run_loop._BackBeforeAnswer(queue, output_dir=".", status_manager=None)
        back.allow()
        with back.before_voice(character, voice_paths.made_now(), ready_made=ready_made):
            queue.put({"url": "次の声"})
        urls = [task["url"] for task in list(queue.queue) if "url" in task]
        assert urls == [*(_STUDIO_BACK if healed else []), "次の声"]


# ─── 話している間、画面の「不調」を残す ───────────────────────────────


_STUDIO_BAND = {"voice_studio_down": "irodori_vd"}
_SENDER_BAND = {"voice_sender_down": "voicevox"}


class TestTheBandStaysWhileSpeaking:
    @pytest.fixture(autouse=True)
    def _no_flicker(self, show, monkeypatch):
        """声の帯を消した時を、(種類, それまでに聞こえた声の数) の順で show.hidden に残す。"""
        show.hidden = []
        real = degradation.record_ok
        monkeypatch.setattr(degradation, "record_ok", lambda kind: (
            show.hidden.append((kind, len(show.heard))) if kind in show.bands() else None, real(kind),
        ))

    def test_healed_while_the_notice_is_being_made(self, show):
        """知らせの文を作り始める前に直っても、鳴り終わるまで残る。間で 1 度も消えない。"""
        show.fail["octamaid"] = _NO_SERVER
        show.at_notice = lambda: _heals("octamaid")
        show.think = lambda: "SAY: まとめます。"
        assert show.run("octamaid") == _FROM_ARUKA
        assert show.screens == {_FROM_ARUKA[0]: _SENDER_BAND}
        assert show.bands() == {} and show.hidden == [("voice_sender_down", 1)]

    def test_healed_right_after_the_failure(self, show):
        """失敗してから、知らせると決めるまでの間に直った形。"""
        show.fail["mimi"] = _NO_SERVER
        show.at_synth["octamaid"] = lambda: _heals("mimi")
        show.at_play[_DOWN[0]] = lambda: time.sleep(0.2)  # 作るほうが、先に終わっている
        assert show.run("mimi") == [*_DOWN, *_REMARK]
        assert set(show.screens) == {*_DOWN, *_REMARK} and all(seen == _STUDIO_BAND for seen in show.screens.values())
        assert show.bands() == {} and show.hidden == [("voice_studio_down", 3)]

    def test_the_notice_before_the_answer(self, show):
        """先の一言の間に直った。言い終わるまで残り、答えを待っている間に消える。"""
        def think():
            _breaks("mimi")
            _until(lambda: _DOWN[1] in show.heard and not show.bands())
            return "まとめますわ。"

        show.at_play[_DOWN[0]] = lambda: _heals("mimi")
        show.think = think
        assert show.run("mimi") == [*_DOWN, *_STUDIO_BACK, *_ANSWER]
        assert [show.screens[voice] for voice in show.heard] == [_STUDIO_BAND, _STUDIO_BAND, {}, {}]

    def test_the_answer_is_waiting_behind_the_notice(self, show):
        """答えが先に列に入っていても、本人の声が鳴る時には消えている。"""
        queued = threading.Event()

        def first_line():
            _heals("mimi")
            assert queued.wait(timeout=5)

        show.at_play[_DOWN[0]] = first_line
        show.at_chunk["mimi:一。"] = queued.set
        show.think = lambda: (_breaks("mimi"), _until(lambda: _DOWN[0] in show.heard)) and "一。二。"
        assert show.run("mimi") == [*_DOWN, *_STUDIO_BACK, "mimi:一。", "mimi:二。"]
        assert show.screens[_DOWN[1]] == _STUDIO_BAND and show.screens["mimi:一。"] == {}

    def test_the_first_words_of_a_long_answer(self, show):
        """直ったと分かるのは文を全部作った後でも、聞こえている間は出さない。残りが作れなければ、また出る。"""
        _broken_before("mimi", told=True)
        show.at_chunk["mimi:二。"] = lambda: _until(lambda: "mimi:一。" in show.heard)
        show.think = lambda: "一。二。"
        assert show.run("mimi")[:2] == ["mimi:一。", "mimi:二。"]
        assert show.screens["mimi:一。"] == {}
        show.fail["mimi"], show.cut_after["mimi"] = _NO_SERVER, 1
        show.run("mimi")
        assert show.bands() == _STUDIO_BAND

    def test_broken_again_while_the_answer_waits_for_the_notice(self, show, monkeypatch):
        """答えの一切れは、先の一言が列に入り終わるのを待つ。その間の新しい失敗より前にできた声なので、帯は消さない。"""
        waiting, real = threading.Event(), run_loop._WaitingNotice.give_way
        monkeypatch.setattr(run_loop._WaitingNotice, "give_way", lambda self: waiting.set() or real(self))

        def second_line():
            assert waiting.wait(timeout=5)
            _breaks("chisame")

        show.at_chunk[_DOWN[1]] = second_line
        show.at_chunk["mimi:二。"] = lambda: _until(lambda: "mimi:一。" in show.heard)  # 直ったと分かる前に、鳴り始める
        show.think = lambda: (_breaks("mimi"), _until(lambda: _DOWN[0] in show.heard)) and "一。二。"
        # 直ったと言えない声が先に鳴ったので、「戻りました」は話の途中に挟まず、終わりに言う
        assert show.run("mimi") == [*_DOWN, "mimi:一。", "mimi:二。", *_STUDIO_BACK]
        assert show.screens["mimi:一。"] == _STUDIO_BAND

    @pytest.mark.parametrize("target, exc, teller, band", [
        ("octamaid", _NO_SERVER, "aruka", _SENDER_BAND),
        ("chisame", _BAD_VOICE, "octamaid", {"voice_studio_missed": "chisame"}),
    ])
    def test_a_collaboration_until_the_caller_has_answered(self, show, target, exc, teller, band):
        """相手の声が届かなかった協働。知らせの間に直っても、話し手が代わりに伝え終わるまで残る。"""
        show.fail[target] = exc
        show.think = lambda: (show.ask(target), show.fail.clear(), _heals(target)) and "まとめますわ。"
        heard = show.run("mimi")
        assert _ANSWER[0] in heard and any(voice.startswith(f"{teller}:") for voice in heard)
        assert show.screens[_ANSWER[0]] == band
        assert all(show.screens.get(voice, {}) == {} for voice in _SENDER_BACK) and show.bands() == {}
        assert (_SENDER_BACK[-1] in heard) is (target == "octamaid")

    def test_the_target_is_heard_the_second_time(self, show):
        """同じターンの 2 回目の協働。相手のつなぎは鳴らさず、相手の声が鳴る時には消えている。"""
        def think():
            show.fail["chisame"] = _BAD_VOICE
            show.ask("chisame")
            show.fail.clear()
            _heals("chisame")
            show.ask("chisame")
            return "まとめますわ。"

        show.think = think
        heard = show.run("mimi")
        i = heard.index("chisame:棚からですね。")
        assert heard[i - 1] == _INTRO[0]  # 直ってはいるが、まだ「不調」と出ている
        assert show.screens["chisame:棚からですね。"] == {} and show.screens[_ANSWER[0]] == {}

    def test_nothing_to_say(self, show):
        """話す本文が無いターンの一言でも、言い終わるまで残る。"""
        _broken_before("mimi", told=True)
        show.think = lambda: ""
        show.at_synth["octamaid"] = lambda: _heals("mimi")
        assert show.run("mimi") == _STILL
        assert show.screens[_STILL[0]] == _STUDIO_BAND and show.bands() == {}

    def test_nobody_could_say_it(self, show):
        """知らせる人の声も作れない。"""
        show.fail = {"mimi": _NO_SERVER, "octamaid": _NO_SERVER}
        assert show.run("mimi") == []
        _heals("mimi"), _heals("octamaid")
        assert show.bands() == {}

    def test_the_turn_ended_by_an_exception(self, show, monkeypatch):
        def broken(*args, **kwargs):
            voice_paths.Attempt(provider="irodori_vd", voice="mimi", kind="main", chars=1).failed(ConnectionError("つながらない"))
            _heals("mimi")
            assert show.bands() == _STUDIO_BAND
            raise RuntimeError("壊れた")

        monkeypatch.setattr(run_loop, "run_pipeline", broken)
        show.run("mimi")
        assert show.bands() == {}

    def test_the_queue_was_thrown_away(self, show):
        """挙手の片づけで、列に入った先の一言が捨てられた。"""
        def think():
            _breaks("mimi")
            _until(lambda: _DOWN[0] in show.heard)
            return ""

        def drained():
            _heals("mimi")
            drained.queue.put({"_drain": True})

        real = run_loop._run_playback_worker

        def worker(playback_queue, **kwargs):
            drained.queue = playback_queue
            real(playback_queue, **kwargs)

        show.at_play[_DOWN[0]] = drained
        show.think = think
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(run_loop, "_run_playback_worker", worker)
            show.run("mimi")
        assert show.bands() == {}

    def test_a_tool_that_failed_after_the_turn(self, show):
        """Agent の時間切れの後も動き続けた道具の声。"""
        late = []
        show.think = lambda: late.append(
            voice_paths.Attempt(provider="irodori_vd", voice="chisame", kind="target", chars=1),
        ) or "まとめますわ。"
        show.run("mimi")
        late[0].failed(_NO_SERVER)
        _heals("chisame")
        assert show.bands() == {}

    def test_an_unknown_voice_does_not_stop_the_player(self):
        heard, tasks = [], run_loop.queue.Queue()
        for item in ({"url": "a", "text": "", "is_last": True, "character": "知らない", "made_at": 0}, None):
            tasks.put(item)
        run_loop._run_playback_worker(
            tasks, publish_bubble_fn=lambda *a: None, play_audio_fn=heard.append, cleanup_audio_fn=lambda url: None,
        )
        assert heard == ["a"]


# ─── ループが終わった後 ────────────────────────────────────────────


def test_nothing_is_left_after_the_loop(show):
    """止まった再生の列につながった物が残ると、同じスレッドで後から動くものが拾う。"""
    def think():
        assert voice_notices.waiting_notice.get() is not None and voice_notices.wait_until_played.get() is not None
        return "まとめますわ。"

    show.think = think
    show.run("mimi")
    assert voice_notices.waiting_notice.get() is None and voice_notices.wait_until_played.get() is None
