"""
test_lost_voice.py — 話し手の声が届かなかったターンのテスト（だれが何を話し、画面に何が残るか）

合成の入口（tts.synthesize）、声の道の判定（voice_paths）、知らせ（voice_notices）は本物を通し、その外側の
TTS の provider と LLM だけを差し替える。見るのは、再生の列に入った順、tts.done、カード、帳簿、帯。
"""

import dataclasses
import functools
import json
import logging
import re
import threading
from types import SimpleNamespace

import pytest

from lab_lounge import degradation, graph, llm, tts, voice_notices, voice_paths
from lab_lounge.character_status import CharacterStatus, CharacterStatusManager
from lab_lounge.characters import CHARACTER_REGISTRY, get_character
from lab_lounge.llm import LLMResult

_IDS = [f"{n}{n}{n}{n}{n}{n}{n}{n}-2222-4333-8444-555555555555" for n in range(1, 6)]
_COMMON = {"stream_id": _IDS[0], "session_id": _IDS[1], "trace_id": _IDS[2]}

# 話の全文（2 文 = 2 チャンク）。偽の provider は、1 文を 1 チャンクにする。
_REMARK = "金色がよいですわ。海に合いますもの。"
_TEXT = json.dumps({"response": _REMARK, "pose": "special_doya"}, ensure_ascii=False)
_OCTAMAID_REMARK = "棚から始めます。"
_OCTAMAID_TEXT = f"SAY: {_OCTAMAID_REMARK}\nLOG: 状態=進行"

# スタジオのマイクの不調を、最初に知らせる決まった一言。2 回目からの一言。
_FIRST = "スタジオのマイクが不調です。ミミ様の声が、地上に届いていません。"
_STILL = "ミミ様の声は、まだ地上に届いていません。"

# LLM が作る知らせ
_OCTAMAID_SAYS = "ミミ様の声が届いていません。金色がよいとのことです。"
_ARUKA_SAYS = "オクタメイドの声が届いていません。棚から始めるそうです。"
_NOT_HEARD, _CUT_OFF = "届いていません", "途中で切れました"

_RECOVERED = "スタジオのマイクが戻りました。"


@pytest.fixture
def turn(monkeypatch, tmp_path):
    """話し手の本文の合成から tts.done までの 1 ターンを流す道具。

    turn.run(slug)   1 ターン流して、tts.done の payload を返す
    turn.fail        声の slug → 投げる例外
    turn.cut_after   声の slug → 何チャンク出してから失敗するか（既定は 0）
    turn.log         起きた順の記録。("card", slug, 状態) / ("llm", slug) / ("chunk", slug, 文, is_last)
    turn.prompts     知らせの LLM に渡された指示
    turn.reply       知らせる人の slug → LLM の応答（例外なら投げる）
    """
    monkeypatch.setenv("L2_USE_REAL_LLM", "true")
    state = SimpleNamespace(
        fail={}, cut_after={}, log=[], prompts=[], done=[], kinds=[],
        reply={
            "octamaid": f"SAY: {_OCTAMAID_SAYS}\nLOG: 状態=不明",
            "aruka": json.dumps({"response": _ARUKA_SAYS, "pose": "sad"}, ensure_ascii=False),
        },
    )
    manager = state.manager = CharacterStatusManager()
    manager.subscribe(lambda slug, new, old, metadata: state.log.append(("card", slug, new.value)))

    def provider(text, *, voice, output_dir, speaker="", on_chunk_ready=None, **kwargs):
        spoken = tts._parse_voicepeak_json(text)[0]  # 本番の provider と同じ取り出し方
        chunks = [part for part in re.split(r"(?<=。)", spoken) if part]
        for i, chunk in enumerate(chunks):
            if speaker in state.fail and i == state.cut_after.get(speaker, 0):
                # 毎回新しい例外にする。同じものを投げ直すと、前の失敗の判定と連鎖が残ったまま次の判定に混ざる
                raise type(state.fail[speaker])(*state.fail[speaker].args)
            on_chunk_ready(f"file:///tmp/{speaker}{i}.wav", chunk, i == len(chunks) - 1, speaker)
        return tts.TTSResult(f"file:///tmp/{speaker}.wav", 700, voice, "wav", 24000, speaker)

    def call_llm(text, **kwargs):
        slug = kwargs["caller_slug"]
        state.log.append(("llm", slug))
        state.prompts.append(text)
        reply = state.reply[slug]
        if isinstance(reply, Exception):
            raise reply
        return LLMResult(reply, kwargs["model"], 1, 1, 1, "end_turn")

    real = tts.synthesize

    def synthesize(text, **kwargs):
        state.kinds.append((kwargs["speaker"], kwargs["kind"]))
        return real(text, **kwargs)

    for name in tts._PROVIDERS:
        monkeypatch.setitem(tts._PROVIDERS, name, provider)
    monkeypatch.setattr(tts, "synthesize", synthesize)
    monkeypatch.setattr(llm, "call_llm", call_llm)
    monkeypatch.setattr("lab_lounge.bus.publish", lambda event: state.done.append(event))
    monkeypatch.setattr("lab_lounge.obs.set_pose", lambda *a: None)

    def run(slug="mimi", *, new_turn=True, **overrides):
        """新しいターンを始めて _tts_node を流す（new_turn=False なら、いまのターンのまま）。"""
        if new_turn:
            voice_paths.begin_turn()
        state.log.clear()
        state.kinds.clear()
        character = CHARACTER_REGISTRY.get(slug)
        graph._tts_node({
            "common": _COMMON, "character_slug": slug, "degraded": None, "use_real_tts": True,
            "llm_text": _OCTAMAID_TEXT if slug == "octamaid" else _TEXT,
            "events": [{"event_id": _IDS[3]}, {"event_id": _IDS[4]}],
            "tts_provider": character.tts_provider, "tts_voice": character.tts_voice, "tts_speaker": slug,
            "tts_output_dir": str(tmp_path), "status_manager": manager, "on_pose_ready": lambda *a: None,
            "on_tts_chunk_ready": lambda url, text, is_last, who: state.log.append(("chunk", who, text, is_last)),
            **overrides,
        })
        assert len(state.done) == 1  # tts.done は 1 ターンに 1 つ
        return state.done.pop()["payload"]

    state.run = run
    state.chunks = lambda: [(who, text) for kind, who, text, *_ in (e for e in state.log if e[0] == "chunk")]
    state.voices = lambda: [who for who, _ in state.chunks()]
    state.llm_calls = lambda: [e[1] for e in state.log if e[0] == "llm"]
    return state


@pytest.fixture
def phrases(tmp_path, monkeypatch):
    """5 人分の定型句の WAV を置く。「定型句が鳴らない」を、WAV が無いせいで緑にしないため。"""
    import wave

    from lab_lounge.filler import load_filler_phrases

    monkeypatch.setattr("lab_lounge.filler._FILLER_CACHE_DIR", tmp_path / "cache")
    lines = {}
    for slug in ("mimi", "chisame", "sakura", "octamaid", "aruka"):
        lines[slug] = [p.text for p in load_filler_phrases(slug).degraded]
        (tmp_path / "cache" / slug).mkdir(parents=True)
        for i in range(len(lines[slug])):
            with wave.open(str(tmp_path / "cache" / slug / f"degraded_{i:02d}.wav"), "wb") as out:
                out.setnchannels(1)
                out.setsampwidth(2)
                out.setframerate(24000)
                out.writeframes(b"\x00\x00" * 2400)
    return lines


def _bands() -> dict[str, str | None]:
    """いま出ている帯の {種類: model}。"""
    return {kind: s["model"] for kind, s in degradation.snapshot().items()}


def _ledger(unit: str) -> dict:
    """1 つの単位の帳簿。無ければ空。"""
    return voice_paths.snapshot()["ledgers"].get(unit, {})


def _scenes(caplog) -> list[tuple[str, str]]:
    """「知らせた」が付いた (単位, 場面) を、付いた順に返す。"""
    rows = [r.getMessage() for r in caplog.records if " event=notice " in r.getMessage()]
    return [(re.search(r"unit=(\S+)", row)[1], re.search(r"scene=(\S+)", row)[1]) for row in rows]


def _is_silent(done: dict, speaker: str) -> bool:
    """だれも話していない tts.done か。"""
    return (done["character"], done["text"], done["audio_url"], done["duration_ms"]) == (speaker, "", "", 0)


_NO_SERVER = ConnectionError("つながらない")  # 1 回で道の不調になる
_BAD_VOICE = RuntimeError("HTTP 500")          # その人の声だけの不調になる


# ─── スタジオのマイクが不調 ───────────────────────────────────────


class TestStudioDown:
    def test_first_time_octamaid_tells(self, turn, phrases, caplog):
        caplog.set_level(logging.INFO, logger="lab_lounge.voice_paths")
        turn.fail["mimi"] = _NO_SERVER
        done = turn.run()
        # 話し手の定型句は鳴らない。オクタメイドだけが、決まった一言と、話の要点を話す
        assert set(turn.voices()) == {"octamaid"}
        assert "".join(text for _, text in turn.chunks()) == _FIRST + _OCTAMAID_SAYS
        assert turn.kinds == [("mimi", "main"), ("octamaid", "notice"), ("octamaid", "notice")]
        # tts.done は 1 つで、2 つを合わせた形
        assert (done["character"], done["speaker"], done["text"]) == ("octamaid", "octamaid", _FIRST + _OCTAMAID_SAYS)
        assert (done["audio_url"], done["duration_ms"]) == ("file:///tmp/octamaid.wav", 1400)
        # 指示は「マイクが不調」の文で、話の中身は聞こえるはずだった文だけ
        assert turn.prompts[0].startswith("スタジオのマイクが不調で、ミミ様の声が")
        assert turn.prompts[0].endswith(f"ミミ様の発言: {_REMARK}")
        assert _bands() == {"voice_studio_down": "irodori_vd"}
        assert _scenes(caplog) == [("studio", "say_studio_down")]

    def test_the_first_line_does_not_wait_for_the_model(self, turn):
        turn.fail["mimi"] = _NO_SERVER
        turn.run()
        before = turn.log[:turn.log.index(("llm", "octamaid"))]
        assert "".join(event[2] for event in before if event[0] == "chunk") == _FIRST

    def test_card_keeps_the_text_before_the_notice_is_made(self, turn):
        """話し手のカードは、知らせの LLM を待つ前に、届かなかった文を付けて READY にする。"""
        turn.fail["mimi"] = _NO_SERVER
        turn.run()
        assert turn.log[:3] == [("card", "mimi", "talking"), ("card", "mimi", "ready"), ("card", "octamaid", "talking")]
        assert turn.manager.get_metadata("mimi") == {"text": _REMARK, "voice": _NOT_HEARD}
        # 知らせる人のカードには、知らせの文が出る
        assert turn.manager.get_metadata("octamaid")["text"] == _OCTAMAID_SAYS

    def test_second_time_a_short_line_by_default(self, turn, phrases):
        turn.fail["mimi"] = _NO_SERVER
        turn.run()
        for _ in range(2):
            done = turn.run()
            assert (turn.chunks(), turn.llm_calls()) == ([("octamaid", _STILL)], [])
            assert (done["character"], done["text"]) == ("octamaid", _STILL)
            assert turn.manager.get_metadata("mimi") == {"text": _REMARK, "voice": _NOT_HEARD}

    def test_again_after_saying_it_was_back(self, turn, tmp_path):
        """「戻りました」と言った後の再発だけ「また」。その次からは「まだ」に戻る。"""
        turn.fail["mimi"] = _NO_SERVER
        turn.run()
        turn.fail.clear()
        turn.run()
        voice_notices.play_reserved_recovery("studio", voice_notices.VoiceOutlet(str(tmp_path)))
        assert _ledger("studio")["played"]
        turn.fail["mimi"] = _NO_SERVER
        turn.run()
        assert turn.chunks() == [("octamaid", "ミミ様の声が、また地上に届いていません。")]
        turn.run()
        assert turn.chunks() == [("octamaid", _STILL)]

    def test_silent_the_second_time_when_switched_off(self, turn, phrases, monkeypatch):
        monkeypatch.setenv("L2_VOICE_STUDIO_REPEAT_NOTICE", "false")
        turn.fail["mimi"] = _NO_SERVER
        turn.run()
        done = turn.run()
        assert _is_silent(done, "mimi") and done["speaker"] == "mimi"
        assert (turn.chunks(), turn.llm_calls()) == ([], [])
        assert turn.manager.get_status("mimi") == CharacterStatus.READY
        assert turn.manager.get_metadata("mimi") == {"text": _REMARK, "voice": _NOT_HEARD}
        assert _bands() == {"voice_studio_down": "irodori_vd"}

    @pytest.mark.parametrize("value, repeats", [
        ("true", True), ("1", True), ("YES", True), ("false", False), ("0", False), ("", False),
    ])
    def test_second_time_with_the_switch(self, turn, monkeypatch, caplog, value, repeats):
        caplog.set_level(logging.INFO, logger="lab_lounge.voice_paths")
        monkeypatch.setenv("L2_VOICE_STUDIO_REPEAT_NOTICE", value)
        turn.fail = {"mimi": _NO_SERVER, "chisame": _NO_SERVER}
        turn.run()
        done = turn.run("chisame")
        line = "ちさめさんの声は、まだ地上に届いていません。"
        assert turn.chunks() == ([("octamaid", line)] if repeats else [])
        assert turn.llm_calls() == []
        assert (done["character"], done["text"]) == (("octamaid", line) if repeats else ("chisame", ""))
        assert _scenes(caplog) == [("studio", "say_studio_down")]  # 付くのは 1 回目だけ

    def test_the_recovery_voice_comes_once_after_the_next_studio_voice(self, turn):
        turn.fail["mimi"] = _NO_SERVER
        turn.run()
        turn.run()
        turn.fail.clear()
        done = turn.run()
        assert turn.chunks() == [
            ("mimi", "金色がよいですわ。"), ("mimi", "海に合いますもの。"), ("octamaid", _RECOVERED),
        ]
        assert turn.kinds == [("mimi", "main"), ("octamaid", "recovery")]
        # tts.done は話し手のまま
        assert (done["character"], done["text"], done["audio_url"]) == ("mimi", _TEXT, "file:///tmp/mimi.wav")
        assert _bands() == {}
        assert _ledger("studio")["played"] and not _ledger("studio")["reserved"]
        turn.run()
        assert turn.voices() == ["mimi", "mimi"]  # 1 つの不調で 1 回だけ

    def test_an_untold_first_time_is_told_again_from_the_start(self, turn, caplog):
        """知らせる人の声が作れなかったら「知らせた」を付けない。次の失敗でも、1 回目の文になる。"""
        caplog.set_level(logging.INFO, logger="lab_lounge.voice_paths")
        turn.fail = {"mimi": _NO_SERVER, "octamaid": _BAD_VOICE}
        assert _is_silent(turn.run(), "mimi")
        assert _scenes(caplog) == [] and not voice_paths.is_told("studio")
        turn.fail.pop("octamaid")
        # 送り出しの不調が直るまで、オクタメイドは話せない。別の所で声が作れたことにする
        tts.synthesize("声", provider="voicevox", voice="89", speaker="octamaid", kind="probe", on_chunk_ready=lambda *a: None)
        done = turn.run()
        assert done["character"] == "octamaid"
        assert done["text"] == _FIRST + _OCTAMAID_SAYS
        assert _scenes(caplog) == [("studio", "say_studio_down")]

    def test_a_notice_cut_in_the_middle_counts_as_told(self, turn):
        """知らせが途中で切れても、届き始めているので「知らせた」。tts.done は列に入った所まで、音は空。"""
        turn.fail = {"mimi": _NO_SERVER, "octamaid": _BAD_VOICE}
        turn.cut_after["octamaid"] = 1
        done = turn.run()
        assert turn.chunks() == [("octamaid", "スタジオのマイクが不調です。")]
        assert (done["character"], done["speaker"], done["text"]) == ("octamaid", "octamaid", "スタジオのマイクが不調です。")
        assert (done["audio_url"], done["duration_ms"]) == ("", 0)
        assert voice_paths.is_told("studio")

    def test_fixed_line_when_the_model_fails(self, turn):
        turn.fail["mimi"] = _NO_SERVER
        turn.reply["octamaid"] = TimeoutError()
        done = turn.run()
        assert done["text"] == _FIRST + "発言は、ディスプレイに残しています。ルカ、対応をお願いします。"
        assert voice_paths.is_told("studio")

    def test_aruka_as_the_speaker(self, turn):
        """話し手がアルカのときも同じ（登録にいない構成でも、このテストは落ちない）。"""
        if "aruka" not in CHARACTER_REGISTRY:
            pytest.skip("アルカを登録していない構成")
        turn.fail["aruka"] = _NO_SERVER
        done = turn.run("aruka")
        assert done["character"] == "octamaid" and set(turn.voices()) == {"octamaid"}
        assert turn.prompts[0].startswith("スタジオのマイクが不調で、アルカの声が")
        assert turn.manager.get_metadata("aruka") == {"text": _REMARK, "voice": _NOT_HEARD}


# ─── 一人の声だけ拾えない ─────────────────────────────────────────


class TestOneVoiceMissed:
    def test_first_then_still_then_silent_recovery(self, turn, phrases, caplog):
        caplog.set_level(logging.INFO, logger="lab_lounge.voice_paths")
        turn.fail["mimi"] = _BAD_VOICE
        done = turn.run()
        assert (done["character"], done["text"]) == ("octamaid", _OCTAMAID_SAYS)
        assert turn.voices() == ["octamaid", "octamaid"]
        assert "1. スタジオのマイクが、ミミ様の声を拾えなかったこと。" in turn.prompts[0]
        assert _bands() == {"voice_studio_missed": "mimi"}

        turn.run("chisame")  # あいだに、別の人の声は作れる（道の不調に上げないため）
        assert turn.voices() == ["chisame", "chisame"]

        done = turn.run()
        assert "1. ミミ様の声を、まだ拾えていないこと。" in turn.prompts[1]
        assert done["character"] == "octamaid"
        assert _bands() == {"voice_studio_missed": "mimi"}
        assert _scenes(caplog) == [("voice:mimi", "tell_voice_missed")]

        turn.fail.clear()
        done = turn.run()
        assert turn.voices() == ["mimi", "mimi"] and done["character"] == "mimi"  # 復旧の声は無い
        assert _bands() == {}

    def test_an_untold_first_time_is_told_again_from_the_start(self, turn):
        turn.fail = {"mimi": _BAD_VOICE, "octamaid": _BAD_VOICE}
        assert _is_silent(turn.run(), "mimi")
        turn.fail.pop("octamaid")
        turn.run("octamaid")  # オクタメイドの声が作れて、送り出しは直る
        turn.run("chisame")
        assert turn.run()["character"] == "octamaid"
        assert "1. スタジオのマイクが、ミミ様の声を拾えなかったこと。" in turn.prompts[-1]

    def test_a_filler_that_failed_first_in_the_turn_does_not_hide_it(self, turn, caplog):
        """同じターンで、つなぎの言葉が先に失敗していると、本編の分は数えない。それでも知らせは出る。"""
        turn.fail["mimi"] = _BAD_VOICE
        voice_paths.begin_turn()
        with pytest.raises(RuntimeError):
            tts.synthesize("考え中", provider="irodori_vd", voice="mimi", speaker="mimi", kind="filler")
        assert not voice_paths.is_told("voice:mimi")
        done = turn.run(new_turn=False)
        assert done["character"] == "octamaid" and voice_paths.is_told("voice:mimi")
        assert degradation.snapshot()["voice_studio_missed"]["count"] == 1


# ─── オクタメイドの送り出しが不調 ─────────────────────────────────


class TestSenderDown:
    def test_aruka_tells_and_passes_the_answer_on(self, turn, phrases, caplog):
        caplog.set_level(logging.INFO, logger="lab_lounge.voice_paths")
        turn.fail["octamaid"] = _BAD_VOICE
        done = turn.run("octamaid")
        assert turn.chunks() == [("aruka", "オクタメイドの声が届いていません。"), ("aruka", "棚から始めるそうです。")]
        assert (done["character"], done["speaker"], done["text"]) == ("aruka", "aruka", _ARUKA_SAYS)
        assert turn.prompts[0].startswith("オクタメイドの声が、いま地上に届いていません。")
        assert turn.prompts[0].endswith(f"オクタメイドの答え: {_OCTAMAID_REMARK}")
        assert turn.manager.get_metadata("octamaid") == {"text": _OCTAMAID_REMARK, "voice": _NOT_HEARD}
        assert _bands() == {"voice_sender_down": "voicevox"}

        done = turn.run("octamaid")  # 2 回目からは、知らせたあとの文で、答えを伝える
        assert done["character"] == "aruka"
        assert turn.prompts[1].startswith("オクタメイドの声は、まだ地上に届いていません。")
        assert _scenes(caplog) == [("sender", "tell_answer")]

    def test_her_pose_is_reserved_for_the_notice(self, turn):
        """知らせる人の立ち絵も、話し手の本文と同じ予約の口を通る（最初のチャンクと一緒に切り替わる）。"""
        poses = []
        turn.fail["octamaid"] = _BAD_VOICE
        turn.run("octamaid", on_pose_ready=lambda slug, pose: poses.append((slug, pose)))
        assert poses[-1] == ("aruka", "sad")

    def test_silent_when_aruka_cannot_make_it(self, turn, phrases):
        turn.fail["octamaid"] = _BAD_VOICE
        turn.reply["aruka"] = TimeoutError()
        assert _is_silent(turn.run("octamaid"), "octamaid")
        assert turn.chunks() == [] and not voice_paths.is_told("sender")
        assert turn.manager.get_metadata("octamaid") == {"text": _OCTAMAID_REMARK, "voice": _NOT_HEARD}

    def test_silent_without_aruka(self, turn, monkeypatch):
        """アルカを登録しない構成でも、ターンは落ちない。"""
        monkeypatch.delitem(CHARACTER_REGISTRY, "aruka", raising=False)
        turn.fail["octamaid"] = _BAD_VOICE
        assert _is_silent(turn.run("octamaid"), "octamaid")
        assert turn.llm_calls() == []


def test_nobody_speaks_when_both_paths_are_down(turn, phrases):
    """両方の道が不調なら、LLM も合成も試さない。帯とカードだけになる。"""
    turn.fail = {slug: _NO_SERVER for slug in ("mimi", "octamaid", "aruka")}
    for slug, provider in (("aruka", "irodori_vd"), ("octamaid", "voicevox")):
        voice_paths.begin_turn()
        with pytest.raises(ConnectionError):
            tts.synthesize("声", provider=provider, voice=slug, speaker=slug, kind="filler")
    for slug in ("mimi", "octamaid"):
        assert _is_silent(turn.run(slug), slug)
        assert (turn.llm_calls(), turn.chunks(), turn.kinds) == ([], [], [(slug, "main")])
        assert turn.manager.get_metadata(slug)["voice"] == _NOT_HEARD
    assert not voice_paths.is_told("studio") and not voice_paths.is_told("sender")
    assert _bands() == {"voice_studio_down": "irodori_vd", "voice_sender_down": "voicevox"}


# ─── 途中で切れた ─────────────────────────────────────────────────


@pytest.mark.parametrize("error, band", [(_NO_SERVER, "voice_studio_down"), (_BAD_VOICE, "voice_studio_missed")])
def test_a_voice_cut_in_the_middle_is_only_shown(turn, phrases, error, band):
    turn.fail["mimi"], turn.cut_after["mimi"] = error, 1
    done = turn.run()
    # 話し手の 1 チャンク目だけ。知らせも定型句も鳴らない
    assert turn.chunks() == [("mimi", "金色がよいですわ。")] and turn.llm_calls() == []
    assert (done["character"], done["speaker"], done["text"]) == ("mimi", "mimi", "金色がよいですわ。")
    assert (done["audio_url"], done["duration_ms"]) == ("", 0)
    assert turn.manager.get_status("mimi") == CharacterStatus.READY
    assert turn.manager.get_metadata("mimi") == {"text": _REMARK, "voice": _CUT_OFF}
    assert set(_bands()) == {band}
    assert not voice_paths.is_told("studio") and not voice_paths.is_told("voice:mimi")


# ─── 今のまま、定型句を鳴らす場面 ─────────────────────────────────


class TestPhraseIsStillUsed:
    @pytest.fixture(autouse=True)
    def _no_notice(self, monkeypatch):
        """知らせの口を呼んだら、分かるようにする。"""
        self.called = []
        for name in ("tell_answer", "say_studio_down", "tell_studio_remark", "tell_voice_missed", "say_studio_still_down", "play_reserved_recovery"):
            monkeypatch.setattr(voice_notices, name, lambda *a, _name=name, **k: self.called.append(_name))

    def test_an_unwatched_voice(self, turn, phrases, monkeypatch):
        voicepeak = dataclasses.replace(get_character("mimi"), tts_provider="voicepeak", tts_voice="Asumi Ririse")
        monkeypatch.setitem(CHARACTER_REGISTRY, "mimi", voicepeak)
        turn.fail["mimi"] = _BAD_VOICE
        done = turn.run()
        assert turn.voices() == ["mimi"] and done["text"] in phrases["mimi"]
        assert _bands() == {"tts_error": "voicepeak"} and self.called == []
        assert turn.manager.get_status("mimi") == CharacterStatus.TALKING

    def test_an_unreadable_reply(self, turn, phrases, monkeypatch):
        """合成まで来ていない失敗は、声の道の不調ではない。"""
        def broken(text):
            raise ValueError("parser が壊れた")

        monkeypatch.setattr(tts, "_parse_voicepeak_json", broken)
        done = turn.run()
        assert turn.voices() == ["mimi"] and done["text"] in phrases["mimi"]
        assert (_bands(), self.called, turn.kinds) == ({}, [], [])

    @pytest.mark.parametrize("fails", [True, False])
    def test_a_caller_without_a_playback_queue(self, turn, phrases, fails):
        """run_once、点検、再生なし。失敗は定型句の WAV を tts.done に載せ、成功しても復旧の声は取らない。"""
        if fails:
            turn.fail["mimi"] = _NO_SERVER
        done = turn.run(on_tts_chunk_ready=None)
        assert done["character"] == "mimi" and self.called == [] and turn.llm_calls() == []
        assert (done["text"] in phrases["mimi"]) is fails
        assert ("degraded_mimi_" in done["audio_url"]) is fails


def test_log_line_keeps_its_head_and_tells_what_follows(turn, phrases, caplog):
    turn.fail["mimi"] = _BAD_VOICE
    turn.run()
    turn.run(on_tts_chunk_ready=None)
    heard, phrase = [r.getMessage() for r in caplog.records if r.getMessage().startswith("TTS 合成失敗 [character=mimi ")]
    assert heard.endswith("定型句は鳴らさず、届かなかった文をカードに残します。")
    assert phrase.endswith("定型句で続けます。")


@pytest.mark.parametrize("overrides", [{"status_manager": None}, {"suppress_bubble_answering": True}])
def test_a_turn_without_cards_still_tells(turn, overrides):
    """カードを出さない起動方式でも、知らせは鳴る。TALKING にしないときは、カードの印も付けない。"""
    turn.fail["mimi"] = _BAD_VOICE
    assert turn.run(**overrides)["character"] == "octamaid"
    assert not [e for e in turn.log if e[:2] == ("card", "mimi")]


# ─── スタジオの復旧の声 ───────────────────────────────────────────


def _reserve_recovery(path: str = "studio") -> None:
    """道の不調を知らせてあり、その後、試し合成で直った形にする。"""
    provider, voice = {"studio": ("irodori_vd", "mimi"), "sender": ("voicevox", "octamaid")}[path]
    voice_paths.begin_turn()
    voice_paths.Attempt(provider=provider, voice=voice, kind="main", chars=1).failed(ConnectionError("x"))
    voice_paths.mark_told(path, scene="test")
    voice_paths.Attempt(provider=provider, voice=voice, kind="probe", chars=1).succeeded()
    assert voice_paths.recovery_reserved(path)


class TestStudioRecovery:
    def test_nothing_without_a_reservation(self, turn):
        turn.run()
        assert turn.voices() == ["mimi", "mimi"]

    def test_after_a_recovery_found_by_the_probe(self, turn):
        _reserve_recovery()
        turn.run("chisame")
        assert turn.voices() == ["chisame", "chisame", "octamaid"]
        assert _ledger("studio")["played"]

    def test_octamaid_does_not_take_it_when_she_is_the_speaker(self, turn):
        """スタジオの声が、まだ列に入っていないため。どちらの道の予約も残る。"""
        _reserve_recovery("studio")
        _reserve_recovery("sender")
        turn.run("octamaid")
        assert turn.voices() == ["octamaid"]
        assert voice_paths.recovery_reserved("studio") and voice_paths.recovery_reserved("sender")

    def test_dropped_when_the_sender_is_down(self, turn):
        turn.fail["octamaid"] = _BAD_VOICE
        turn.reply["aruka"] = TimeoutError()
        turn.run("octamaid")
        assert voice_paths.is_down("sender")
        _reserve_recovery()
        done = turn.run()
        assert turn.voices() == ["mimi", "mimi"] and done["character"] == "mimi"
        assert turn.kinds == [("mimi", "main")]  # 送り出しが不調と分かっているので、試さない
        ledger = _ledger("studio")
        assert (ledger["reserved"], ledger["claimed"], ledger["played"]) == (False, False, False)

    def test_dropped_when_the_line_cannot_be_voiced(self, turn):
        _reserve_recovery()
        turn.fail["octamaid"] = _BAD_VOICE
        assert turn.run()["character"] == "mimi"
        ledger = _ledger("studio")
        assert (ledger["reserved"], ledger["claimed"], ledger["played"]) == (False, False, False)


class TestPlayReservedRecovery:
    """予約を取ってから始末するまで（voice_notices.play_reserved_recovery）。"""

    def test_carried_over_when_cancelled(self, turn, tmp_path):
        _reserve_recovery()
        outlet = voice_notices.VoiceOutlet(str(tmp_path), is_cancelled=lambda: True)
        assert voice_notices.play_reserved_recovery("studio", outlet).reason == "cancelled"
        assert voice_paths.recovery_reserved("studio")

    def test_an_unexpected_error_is_not_raised_and_leaves_nothing_claimed(self, turn, tmp_path, monkeypatch, caplog):
        def broken(*args):
            raise RuntimeError("ひみつの中身")

        _reserve_recovery()
        monkeypatch.setattr(voice_notices, "say_recovery", broken)
        assert voice_notices.play_reserved_recovery("studio", voice_notices.VoiceOutlet(str(tmp_path))) is None
        ledger = _ledger("studio")
        assert (ledger["reserved"], ledger["claimed"], ledger["played"]) == (False, False, False)
        assert "RuntimeError" in caplog.text and "ひみつ" not in caplog.text

    def test_the_reservation_is_taken_before_speaking(self, turn, tmp_path):
        """話している間は、予約を取ったままにする（2 つのスレッドが同時に呼んでも、2 回鳴らさない）。"""
        _reserve_recovery()
        seen = []
        outlet = voice_notices.VoiceOutlet(str(tmp_path), on_tts_chunk=lambda *a: seen.append(_ledger("studio")))
        assert voice_notices.play_reserved_recovery("studio", outlet).spoken
        assert [(ledger["claimed"], ledger["reserved"]) for ledger in seen] == [(True, False)]

    def test_the_other_path_has_its_own_line(self, turn, tmp_path):
        _reserve_recovery("sender")
        outlet = voice_notices.VoiceOutlet(str(tmp_path))
        assert voice_notices.play_reserved_recovery("studio", outlet) is None
        assert voice_notices.play_reserved_recovery("sender", outlet).text.startswith("送り出しが戻りました。")


# ─── run_loop まで通す ────────────────────────────────────────────


class TestThroughTheLoop:
    @pytest.fixture
    def loop(self, turn, monkeypatch):
        """常時録音の起動方式で、本物の run_pipeline と再生の側を回す。

        loop.run([slug, ...])  1 人ずつ呼びかけて、その数だけターンを回す
        loop.cards             カードの知らせ (slug, 状態, metadata) の順
        loop.poses             立ち絵の切り替え (slug, pose) の順
        """
        from lab_lounge import run_loop as mod
        from lab_lounge.wake_word import WakeWordResult

        monkeypatch.setenv("L2_USE_REAL_TTS", "true")
        state = SimpleNamespace(cards=[], poses=[], played=[], turn=turn, wakes=[])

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
                payload = event["payload"]
                state.cards.append((payload["character"], payload["status"], payload.get("metadata")))

        monkeypatch.setattr(mod, "_init_listener", lambda **kwargs: (Listener(), "bg-continuous"))
        monkeypatch.setattr(mod, "publish", publish)
        monkeypatch.setattr(mod, "play_audio_file", state.played.append)
        monkeypatch.setattr(mod, "_is_filler_enabled", lambda: False)
        monkeypatch.setattr(voice_notices, "quiet_left", lambda *a: 0.0)  # 知らせの前の間を、本当に待たない
        monkeypatch.setattr(mod, "_run_playback_worker", functools.partial(mod._run_playback_worker, done_delay_seconds=0.01))
        monkeypatch.setattr(voice_paths, "start_watch", lambda: None)
        monkeypatch.setattr("lab_lounge.pipeline.publish", lambda event: None)
        monkeypatch.setattr("lab_lounge.obs.set_pose", lambda slug, pose: state.poses.append((slug, pose)))
        monkeypatch.setattr(graph, "run_graph", lambda *a, **k: LLMResult(_TEXT, "m", 1, 1, 1, "stop"))

        def run(slugs):
            state.wakes = slugs
            mod.run_loop(max_turns=len(slugs), wake_backend="bg-continuous", wake_timeout=1)
            for thread in threading.enumerate():
                if isinstance(thread, threading.Timer):
                    thread.join(timeout=5)  # 立ち絵を戻す Timer を待つ

        state.run = run
        return state

    def test_the_lost_text_stays_until_the_speaker_thinks_again(self, loop):
        loop.turn.fail["mimi"] = _BAD_VOICE
        lost = {"text": _REMARK, "voice": _NOT_HEARD}
        loop.run(["mimi", "chisame", "mimi"])
        mimi = [(status, metadata) for slug, status, metadata in loop.cards if slug == "mimi"]
        # 1 ターン目の終わりにも、ほかの人のターンの間にも、何も付いていない READY は来ない
        assert mimi[:4] == [
            ("thinking", None), ("talking", {"pose": "special_doya", "text": _REMARK}), ("ready", lost), ("thinking", None),
        ]
        assert mimi[-1] == ("ready", lost)
        # ふつうに話せた人と、知らせた人は、鳴らし終えたら何も付いていない READY に戻る
        assert [(s, m) for slug, s, m in loop.cards if slug == "chisame"][-1] == ("ready", None)
        assert [(s, m) for slug, s, m in loop.cards if slug == "octamaid"][-1] == ("ready", None)
        assert loop.played[:2] == ["file:///tmp/octamaid0.wav", "file:///tmp/octamaid1.wav"]

    def test_a_voice_cut_in_the_middle_leaves_the_mark_and_returns_the_pose(self, loop):
        loop.turn.fail["mimi"], loop.turn.cut_after["mimi"] = _BAD_VOICE, 1
        loop.run(["mimi"])
        assert loop.played == ["file:///tmp/mimi0.wav"]
        assert loop.cards[-1] == ("mimi", "ready", {"text": _REMARK, "voice": _CUT_OFF})
        assert loop.poses == [("mimi", "special_doya"), ("mimi", "neutral")]

    def test_a_silent_turn_with_an_unwatched_voice_still_returns_to_ready(self, loop, monkeypatch):
        """定型句の WAV も無く音なしのターン。鳴らすチャンクが無くても、ターンの終わりに READY へ戻る。"""
        voicepeak = dataclasses.replace(get_character("mimi"), tts_provider="voicepeak", tts_voice="Asumi Ririse")
        monkeypatch.setitem(CHARACTER_REGISTRY, "mimi", voicepeak)
        loop.turn.fail["mimi"] = _BAD_VOICE
        loop.run(["mimi"])
        assert loop.played == []
        assert loop.cards[-1] == ("mimi", "ready", None)

    def test_a_silent_turn_ends(self, loop):
        """だれも話さないターンも、止まらずに次へ進む。"""
        loop.turn.fail = {"mimi": _NO_SERVER, "octamaid": _NO_SERVER}
        loop.run(["mimi", "mimi"])
        assert loop.played == []
        assert loop.cards[-1] == ("mimi", "ready", {"text": _REMARK, "voice": _NOT_HEARD})
