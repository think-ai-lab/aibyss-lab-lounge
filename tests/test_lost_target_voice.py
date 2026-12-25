"""
test_lost_target_voice.py — 協働の相手の声が届かなかったときのテスト（だれが知らせ、話し手に何を返し、画面に何が残るか）

合成の入口（tts.synthesize）、声の道の判定（voice_paths）、知らせ（voice_notices）、話し手の最後の声（graph._tts_node）は
本物を通し、その外側の TTS の provider と LLM だけを差し替える。見るのは、再生の列に入った順、話し手へ返す文、カード、帳簿。
"""

import dataclasses
import json
import logging
import re
import threading
import time
from types import SimpleNamespace

import pytest

from lab_lounge import graph, llm, tts, voice_notices, voice_paths
from lab_lounge.character_status import CharacterStatus, CharacterStatusManager
from lab_lounge.characters import CHARACTER_REGISTRY, get_character
from lab_lounge.llm import LLMResult
from lab_lounge.mcp_servers import ask_character as collab

_IDS = [f"{n}{n}{n}{n}{n}{n}{n}{n}-2222-4333-8444-555555555555" for n in range(1, 6)]
_SESSION = _IDS[1]
_COMMON = {"stream_id": _IDS[0], "session_id": _SESSION, "trace_id": _IDS[2]}

_REMARK = "棚から始めます。灯りも足します。"  # 協働の相手の答え（2 文 = 2 チャンク）
_INTRO, _FINAL = "聞かせてくださいな。", "まとめますわ。"
_ARUKA_SAYS = "オクタメイドの声が届いていません。ミミ様、お願いします。"
_RECOVERED = "スタジオのマイクが戻りました。"
_NOT_HEARD, _CUT_OFF = "届いていません", "途中で切れました"

_NO_SERVER = ConnectionError("つながらない")  # 1 回で道の不調になる
_BAD_VOICE = RuntimeError("HTTP 500")          # その人の声だけの不調になる

# 話し手へ返す文の見分け方。それぞれの文にしか無い言い回し
_REPLIES = {
    "usual": "視聴者に直接再生されています",             # 声が届いたとき
    "old": "声は視聴者に届いていません",                 # 今までの、声が届かなかったときの文
    "first": "がそのことを知らせました",
    "untold": "まだ誰も知らせていません",
    "again": "アビスメイトにはすでに知らせてあります",
    "aruka": "あなたがそのまま伝えます",
    "studio_down": "スタジオのマイクが不調で",
    "voice_missed": "マイクそのものは動いています",
}


def _kind(reply: str) -> str:
    """話し手へ返した文の種類。1 つに決まらなければ失敗にする。"""
    (kind,) = [kind for kind, mark in _REPLIES.items() if mark in reply] or [reply]
    return kind


@pytest.fixture(autouse=True)
def _need_aruka():
    if "aruka" not in CHARACTER_REGISTRY:
        pytest.skip("アルカを登録していない構成")


@pytest.fixture
def talk(monkeypatch, tmp_path):
    """話し手が相手に聞き、最後に話すまでの 1 ターンを流す道具。

    talk.turn(caller)          新しいターンを始める
    talk.ask(target)           相手に聞いて、話し手へ返った文を返す
    talk.finish()              話し手の最後の声まで流す（相手の声と知らせが終わるのを待つのも本物）
    talk.once(caller, target)  上の 3 つを続けて流し、返った文の種類を返す
    talk.fail / cut_after      声の slug → 投げる例外 / 何チャンク出してから失敗するか（既定は 0）
    talk.hold                  声の slug → 立つまで合成を止めておく Event
    talk.before                声の slug → 合成を始める時に呼ぶ関数
    talk.chunks()              再生の列に入った (slug, 文) の順
    talk.queue                 再生の列に入った task（再生の側に渡せる形）
    talk.poses                 予約された立ち絵 (slug, pose) の順（話し手の最後の声の分は入らない）
    """
    monkeypatch.setenv("L2_USE_REAL_LLM", "true")
    monkeypatch.setenv("L2_USE_REAL_TTS", "true")
    monkeypatch.setattr("lab_lounge.filler._FILLER_CACHE_DIR", tmp_path / "no_filler")
    state = SimpleNamespace(
        fail={}, cut_after={}, hold={}, before={}, log=[], queue=[], prompts=[], poses=[], caller="",
        reply={"aruka": json.dumps({"response": _ARUKA_SAYS, "pose": "sad"}, ensure_ascii=False)},
        answer=json.dumps({"response": _REMARK, "pose": "special_doya"}, ensure_ascii=False),
    )
    manager = state.manager = CharacterStatusManager()

    def provider(text, *, voice, output_dir, speaker="", on_chunk_ready=None, **kwargs):
        if speaker in state.before:
            state.before[speaker]()
        if speaker in state.hold:
            assert state.hold[speaker].wait(timeout=10)
        spoken = tts._parse_voicepeak_json(text)[0]  # 本番の provider と同じ取り出し方
        parts = [part for part in re.split(r"(?<=。)", spoken) if part]
        for i, part in enumerate(parts):
            if speaker in state.fail and i == state.cut_after.get(speaker, 0):
                raise type(state.fail[speaker])(*state.fail[speaker].args)  # 毎回新しい例外（前の判定を持ち越さない）
            on_chunk_ready(f"file:///tmp/{speaker}{i}.wav", part, i == len(parts) - 1, speaker)
        return tts.TTSResult(f"file:///tmp/{speaker}.wav", 700, voice, "wav", 24000, speaker)

    def call_llm(text, **kwargs):
        slug = kwargs["caller_slug"]
        state.prompts.append((slug, text))
        reply = state.reply[slug]
        if isinstance(reply, Exception):
            raise reply
        return LLMResult(reply, kwargs["model"], 1, 1, 1, "end_turn")

    for name in tts._PROVIDERS:
        monkeypatch.setitem(tts._PROVIDERS, name, provider)
    monkeypatch.setattr(llm, "call_llm", call_llm)
    monkeypatch.setattr(collab, "_generate_intro", lambda **kwargs: json.dumps({"response": _INTRO}, ensure_ascii=False))
    monkeypatch.setattr(collab, "_run_collaboration_agent", lambda **kwargs: state.answer)
    monkeypatch.setattr("lab_lounge.bus.publish", lambda event: None)
    monkeypatch.setattr("lab_lounge.pipeline.publish", lambda event: None)

    def on_chunk(url, text, is_last, slug):
        state.log.append((slug, text))
        state.queue.append({"url": url, "text": text, "is_last": is_last, "character": slug, "pose": None})

    def turn(caller, **context):
        state.caller = caller
        state.log.clear()
        state.queue.clear()
        state.poses.clear()
        voice_paths.begin_turn()
        collab.set_ask_character_context(
            on_tts_chunk=on_chunk, tts_output_dir=str(tmp_path), common=dict(_COMMON), caller_slug=caller,
            status_manager=manager, on_pose_ready=lambda slug, pose: state.poses.append((slug, pose)), **context,
        )

    def finish():
        character = get_character(state.caller)
        graph._tts_node({
            "common": _COMMON, "character_slug": state.caller, "degraded": None, "use_real_tts": True,
            "llm_text": f"SAY: {_FINAL}" if state.caller == "octamaid" else json.dumps({"response": _FINAL}, ensure_ascii=False),
            "events": [{"event_id": _IDS[3]}, {"event_id": _IDS[4]}],
            "tts_provider": character.tts_provider, "tts_voice": character.tts_voice, "tts_speaker": state.caller,
            "tts_output_dir": str(tmp_path), "status_manager": manager, "on_pose_ready": lambda *a: None,
            "on_tts_chunk_ready": on_chunk,
        })

    def once(caller, target):
        turn(caller)
        reply = state.ask(target)
        finish()
        return _kind(reply)

    state.turn, state.finish, state.once = turn, finish, once
    state.ask = lambda target: collab._ask_character_impl(target, "どう始める？")
    state.chunks = lambda: list(state.log)
    yield state
    for event in state.hold.values():
        event.set()
    collab.reset_ask_character_context()


@pytest.fixture
def scenes(caplog):
    """「知らせた」が付いた (単位, 場面) を、付いた順に返す関数。"""
    caplog.set_level(logging.INFO, logger="lab_lounge.voice_paths")

    def read():
        rows = [r.getMessage() for r in caplog.records if " event=notice " in r.getMessage()]
        return [(re.search(r"unit=(\S+)", row)[1], re.search(r"scene=(\S+)", row)[1]) for row in rows]

    return read


def _sentences(slug: str, text: str) -> list[tuple[str, str]]:
    return [(slug, part) for part in re.split(r"(?<=。)", text) if part]


# ─── オクタメイドの声が届かない ───────────────────────────────────


class TestSenderDown:
    def test_aruka_tells_first_then_the_caller_relays(self, talk, scenes):
        talk.fail["octamaid"] = _NO_SERVER
        talk.turn("mimi")
        reply = talk.ask("octamaid")
        assert _kind(reply) == "first" and "アルカがそのことを知らせました" in reply
        assert reply.endswith(f"オクタメイドの答え: {_REMARK}")  # JSON のままでは渡さない
        # 知らせる人のカードと立ち絵も動く
        assert talk.manager.get_status("aruka") is CharacterStatus.TALKING
        assert ("aruka", "sad") in talk.poses
        talk.finish()
        # 導入セリフ → アルカの知らせ → 話し手の代弁
        assert talk.chunks() == [("mimi", _INTRO), *_sentences("aruka", _ARUKA_SAYS), ("mimi", _FINAL)]
        ((slug, prompt),) = talk.prompts
        assert slug == "aruka" and "ミミ様に、その答えを代わりに伝えてほしい" in prompt
        assert scenes() == [("sender", "tell_voice_unheard")]
        assert talk.manager.get_status("octamaid") is CharacterStatus.READY
        assert talk.manager.get_metadata("octamaid") == {"text": _REMARK, "voice": _NOT_HEARD}

    def test_second_time_nobody_tells(self, talk, scenes):
        talk.fail["octamaid"] = _NO_SERVER
        talk.once("mimi", "octamaid")
        talk.prompts.clear()
        assert talk.once("sakura", "octamaid") == "again"
        assert talk.chunks() == [("sakura", _INTRO), ("sakura", _FINAL)]
        assert talk.prompts == [] and len(scenes()) == 1

    def test_second_ask_in_the_same_turn_is_already_told(self, talk):
        """同じターンの 2 人目でも「知らせた」を読む。知らせの途中に、次の導入セリフが割り込まない。"""
        talk.fail["octamaid"] = _NO_SERVER
        talk.turn("mimi")
        assert [_kind(talk.ask("octamaid")) for _ in range(2)] == ["first", "again"]
        assert talk.chunks() == [("mimi", _INTRO), *_sentences("aruka", _ARUKA_SAYS), ("mimi", _INTRO)]

    @pytest.mark.parametrize("trouble", ["llm", "banned", "voice", "unregistered"])
    def test_untold_when_aruka_cannot_make_it(self, talk, scenes, monkeypatch, trouble):
        """アルカが知らせを作れなければ、話し手が自分で断ってから伝える。それも「知らせた」になる。"""
        talk.fail["octamaid"] = _NO_SERVER
        if trouble == "llm":
            talk.reply["aruka"] = TimeoutError()
        elif trouble == "banned":
            talk.reply["aruka"] = json.dumps({"response": "音声エンジンのエラーです。"}, ensure_ascii=False)
        elif trouble == "voice":
            talk.fail["aruka"] = _BAD_VOICE
        else:
            monkeypatch.delitem(CHARACTER_REGISTRY, "aruka")
        assert talk.once("mimi", "octamaid") == "untold"
        assert talk.chunks() == [("mimi", _INTRO), ("mimi", _FINAL)]
        assert scenes() == [("sender", "relay_untold")]
        assert talk.once("mimi", "octamaid") == "again"

    def test_aruka_asked_and_speaks_for_herself(self, talk, scenes):
        talk.fail["octamaid"] = _NO_SERVER
        assert talk.once("aruka", "octamaid") == "aruka"
        assert talk.chunks() == [("aruka", _INTRO), ("aruka", _FINAL)] and talk.prompts == []
        assert scenes() == [("sender", "aruka_asked")]
        assert talk.once("aruka", "octamaid") == "again"

    def test_a_caller_whose_voice_is_not_watched(self, talk, scenes, monkeypatch):
        """話し手の声が見張らない声（VOICEPEAK など）でも、アルカが知らせる。"""
        voicepeak = dataclasses.replace(get_character("mimi"), tts_provider="voicepeak", tts_voice="x")
        monkeypatch.setitem(CHARACTER_REGISTRY, "mimi", voicepeak)
        talk.fail["octamaid"] = _NO_SERVER
        assert talk.once("mimi", "octamaid") == "first"
        assert talk.chunks() == [("mimi", _INTRO), *_sentences("aruka", _ARUKA_SAYS), ("mimi", _FINAL)]
        assert scenes() == [("sender", "tell_voice_unheard")]

    def test_a_notice_cut_in_the_middle_counts_as_told(self, talk, scenes):
        talk.fail = {"octamaid": _NO_SERVER, "aruka": _BAD_VOICE}
        talk.cut_after["aruka"] = 1
        assert talk.once("mimi", "octamaid") == "first"
        assert scenes() == [("sender", "tell_voice_unheard")]


class TestLinesForTheScreen:
    """オクタメイドは、協働の相手のとき、JSON でなく「SAY: 読み上げる文」と「LOG: 画面用」の行で答える。

    LOG は、声、再生の列、カード、話し手へ返す文のどこにも出さない。
    """

    _ANSWER = f"SAY: {_REMARK}\nLOG: 状態=進行 / 確度=高"

    def _leaks(self, talk) -> list[str]:
        """画面用の行が混ざった文（再生の列とカード）。"""
        texts = [text for _, text in talk.chunks()] + [str(talk.manager.get_metadata("octamaid"))]
        return [text for text in texts if any(mark in text for mark in ("LOG", "SAY", "状態=", "確度="))]

    def test_heard(self, talk):
        talk.answer = self._ANSWER
        talk.turn("mimi")
        reply = talk.ask("octamaid")
        collab.wait_bg_tts_complete(_SESSION, timeout=5)
        assert talk.chunks() == [("mimi", _INTRO), *_sentences("octamaid", _REMARK)]
        assert talk.manager.get_metadata("octamaid")["text"] == _REMARK
        assert self._leaks(talk) == []
        assert _kind(reply) == "usual" and f"の応答】\n{_REMARK}\n\n" in reply and "状態=" not in reply

    def test_not_heard(self, talk):
        talk.answer = self._ANSWER
        talk.fail["octamaid"] = _NO_SERVER
        talk.turn("mimi")
        reply = talk.ask("octamaid")
        assert _kind(reply) == "first" and reply.endswith(f"オクタメイドの答え: {_REMARK}")
        assert talk.manager.get_metadata("octamaid") == {"text": _REMARK, "voice": _NOT_HEARD}
        assert self._leaks(talk) == [] and "状態=" not in talk.prompts[0][1]

    def test_not_heard_and_nobody_can_tell(self, talk):
        """だれも知らせないときの、いつもの文にも混ざらない。"""
        talk.answer = self._ANSWER
        talk.fail = {"octamaid": _NO_SERVER, "mimi": _NO_SERVER}
        talk.turn("mimi")
        reply = talk.ask("octamaid")
        assert _kind(reply) == "old" and f"】\n{_REMARK}\n\n" in reply and "状態=" not in reply

    def test_the_intro_by_octamaid(self, talk, monkeypatch):
        """導入セリフも同じ。相手に渡す「こう語りかけました」の文にも入れない。"""
        asked = []
        monkeypatch.setattr(collab, "_generate_intro", lambda **kwargs: f"SAY: {_INTRO}\nLOG: 状態=質問")
        monkeypatch.setattr(collab, "_run_collaboration_agent", lambda **kwargs: asked.append(str(kwargs)) or talk.answer)
        talk.turn("octamaid")
        talk.ask("chisame")
        collab.wait_bg_tts_complete(_SESSION, timeout=5)
        assert talk.chunks()[0] == ("octamaid", _INTRO)
        assert self._leaks(talk) == []
        assert f"「{_INTRO}」" in asked[0] and "状態=" not in asked[0]


# ─── スタジオの一人の声だけが届かない ─────────────────────────────


class TestOneStudioVoiceMissed:
    @pytest.mark.parametrize("target, name", [("chisame", "ちさめさん"), ("aruka", "アルカ")])
    def test_octamaid_tells_first_then_nobody(self, talk, scenes, target, name):
        talk.fail[target] = _BAD_VOICE
        assert talk.once("mimi", target) == "first"
        notice = f"スタジオのマイクが、{name}の声を拾えませんでした。ミミ様、代わりに伝えてください。"
        assert talk.chunks() == [("mimi", _INTRO), *_sentences("octamaid", notice), ("mimi", _FINAL)]
        assert talk.prompts == []  # 決まった言い方。LLM は使わない
        assert scenes() == [(f"voice:{target}", "say_target_missed")]
        assert talk.manager.get_metadata(target) == {"text": _REMARK, "voice": _NOT_HEARD}
        assert talk.once("mimi", target) == "again"
        assert talk.chunks() == [("mimi", _INTRO), ("mimi", _FINAL)]

    def test_the_reply_names_octamaid_as_the_teller(self, talk):
        talk.fail["chisame"] = _BAD_VOICE
        talk.turn("sakura")
        assert "オクタメイドさんがそのことを知らせました" in talk.ask("chisame")

    def test_aruka_asking_a_studio_person_leaves_it_to_octamaid(self, talk, scenes):
        talk.fail["chisame"] = _BAD_VOICE
        assert talk.once("aruka", "chisame") == "first"
        assert [slug for slug, _ in talk.chunks()] == ["aruka", "octamaid", "octamaid", "aruka"]
        assert scenes() == [("voice:chisame", "say_target_missed")]

    def test_untold_when_octamaid_cannot_be_heard(self, talk, scenes):
        talk.fail = {"chisame": _BAD_VOICE, "octamaid": _NO_SERVER}
        assert talk.once("mimi", "chisame") == "untold"
        assert talk.chunks() == [("mimi", _INTRO), ("mimi", _FINAL)]
        assert scenes() == [("voice:chisame", "relay_untold")]
        assert talk.once("mimi", "chisame") == "again"


class TestOctamaidAsked:
    @staticmethod
    def _studio_works():
        """ほかの人の声は作れることにする。続けて失敗しても「スタジオのマイクごと不調」にはならない。"""
        voice_paths.begin_turn()
        tts.synthesize("声。", provider="irodori_vd", voice="x", speaker="mimi", kind="main", on_chunk_ready=lambda *a: None)

    def test_one_voice_missed(self, talk, scenes):
        self._studio_works()
        talk.fail["chisame"] = _BAD_VOICE
        assert talk.once("octamaid", "chisame") == "voice_missed"
        assert talk.chunks() == [("octamaid", _INTRO), ("octamaid", _FINAL)]
        assert scenes() == [("voice:chisame", "octamaid_asked")]
        self._studio_works()
        assert talk.once("octamaid", "chisame") == "again"

    def test_the_whole_path_is_down(self, talk, scenes):
        talk.fail["chisame"] = _NO_SERVER
        assert talk.once("octamaid", "chisame") == "studio_down"
        assert talk.chunks() == [("octamaid", _INTRO), ("octamaid", _FINAL)]
        assert scenes() == [("studio", "octamaid_asked")]
        assert talk.once("octamaid", "chisame") == "again"


# ─── だれも知らせない ─────────────────────────────────────────────


class TestLeftAsBefore:
    def test_the_callers_path_is_down_too(self, talk, scenes):
        """スタジオのマイクごと不調。代弁も届かないので、知らせは話し手の番に任せる（オクタメイドが 1 回だけ）。"""
        talk.fail = {"mimi": _NO_SERVER, "chisame": _NO_SERVER}
        talk.reply["octamaid"] = "SAY: 金色がよいとのことです。\nLOG: 状態=不明"
        talk.turn("mimi")
        assert _kind(talk.ask("chisame")) == "old"
        assert (talk.chunks(), talk.prompts, scenes()) == ([], [], [])
        assert talk.manager.get_metadata("chisame") == {"text": _REMARK, "voice": _NOT_HEARD}
        talk.finish()
        assert talk.chunks() == [("octamaid", text) for text in (
            "スタジオのマイクが不調です。", "ミミ様の声が、地上に届いていません。", "金色がよいとのことです。",
        )]
        assert scenes() == [("studio", "say_studio_down")]

    @pytest.mark.parametrize("caller, target", [("mimi", "octamaid"), ("octamaid", "chisame")])
    def test_both_paths_are_down(self, talk, scenes, caller, target):
        talk.fail = dict.fromkeys(["mimi", "chisame", "aruka", "octamaid"], _NO_SERVER)
        assert talk.once(caller, target) == "old"
        assert (talk.chunks(), talk.prompts, scenes()) == ([], [], [])

    def test_a_told_trouble_is_not_relayed_by_a_caller_who_cannot_be_heard(self, talk):
        """もう知らせた不調でも、話し手自身の声が届かないなら、代弁の文は返さない（先に話し手の道を見る）。"""
        talk.fail["octamaid"] = _NO_SERVER
        talk.once("mimi", "octamaid")
        talk.fail["mimi"] = _NO_SERVER
        assert talk.once("mimi", "octamaid") == "old"

    def test_an_unwatched_voice(self, talk, scenes, monkeypatch):
        voicepeak = dataclasses.replace(get_character("chisame"), tts_provider="voicepeak", tts_voice="x")
        monkeypatch.setitem(CHARACTER_REGISTRY, "chisame", voicepeak)
        talk.fail["chisame"] = _BAD_VOICE
        assert talk.once("mimi", "chisame") == "old"
        assert talk.chunks() == [("mimi", _INTRO), ("mimi", _FINAL)] and scenes() == []
        assert talk.manager.get_metadata("chisame") is None

    def test_an_unknown_caller(self, talk, scenes):
        talk.fail["chisame"] = _BAD_VOICE
        talk.turn("")
        assert _kind(talk.ask("chisame")) == "old"
        assert (talk.chunks(), scenes()) == ([], [])

    def test_switched_off_for_the_preflight(self, talk, scenes):
        talk.fail["octamaid"] = _NO_SERVER
        talk.turn("mimi", tell_lost_voice=False)
        assert _kind(talk.ask("octamaid")) == "old"
        assert (talk.chunks(), talk.prompts, scenes()) == ([("mimi", _INTRO)], [], [])

    @pytest.mark.parametrize("function", ["relay_untold", "aruka_asked"])
    def test_a_reply_that_cannot_be_made_is_not_told(self, talk, scenes, monkeypatch, function):
        """名前や中身を入れられなければ今までの文を返す。その文ではだれも知らせないので、「知らせた」も付けない。"""
        monkeypatch.setattr(voice_notices, function, lambda *a, **k: None)
        talk.fail["octamaid"], talk.reply["aruka"] = _NO_SERVER, TimeoutError()
        talk.turn("aruka" if function == "aruka_asked" else "mimi")
        assert _kind(talk.ask("octamaid")) == "old"
        assert scenes() == []

    def test_cut_in_the_middle(self, talk, scenes):
        """声は届き始めているので、返す文は今のまま。カードには「途中で切れました」。"""
        talk.fail["octamaid"], talk.cut_after["octamaid"] = _NO_SERVER, 1
        assert talk.once("mimi", "octamaid") == "usual"
        assert talk.chunks() == [("mimi", _INTRO), ("octamaid", "棚から始めます。"), ("mimi", _FINAL)]
        assert talk.manager.get_metadata("octamaid") == {"text": _REMARK, "voice": _CUT_OFF}
        assert (talk.prompts, scenes()) == ([], [])

    def test_cut_before_the_caller_looks(self, talk, monkeypatch):
        """最初の一切れの直後に失敗し、待っている側が見る前に合成が終わっていても、届いた声として扱う。"""

        class FinishesFirst(threading.Thread):
            def start(self):
                super().start()
                self.join(timeout=5)

        monkeypatch.setattr(threading, "Thread", FinishesFirst)
        talk.fail["octamaid"], talk.cut_after["octamaid"] = _NO_SERVER, 1
        assert talk.once("mimi", "octamaid") == "usual"


# ─── 取り消しと、時間切れ ─────────────────────────────────────────


class TestStopped:
    @pytest.mark.parametrize("caller, target, slug", [
        ("mimi", "octamaid", "octamaid"),  # 相手の声を作っている間に却下
        ("mimi", "octamaid", "aruka"),     # 知らせの声を作っている間に却下
        ("aruka", "octamaid", "octamaid"),
        ("octamaid", "chisame", "chisame"),
    ])
    def test_nobody_tells_after_the_turn_was_rejected(self, talk, scenes, caller, target, slug):
        """却下の後は、話し手の声も捨てられる。「知らせた」にすると、だれも聞いていないのに次の知らせが止まる。"""
        talk.fail[target] = _NO_SERVER
        talk.before[slug] = lambda: collab.cancel_bg_tts(_SESSION)
        talk.turn(caller)
        assert _kind(talk.ask(target)) == "old"
        assert talk.chunks() == [(caller, _INTRO)] and scenes() == []
        if slug == target:
            assert talk.prompts == []
            assert talk.manager.get_metadata(target) is None  # 却下のときのカードは、今のまま
        talk.before.clear()
        assert talk.once("mimi" if target == "octamaid" else "octamaid", target) in ("first", "studio_down")

    def test_a_notice_that_is_too_late_never_plays(self, talk, scenes, monkeypatch):
        monkeypatch.setattr(collab, "_TARGET_FIRST_CHUNK_WAIT_SEC", 0.3)
        talk.fail["octamaid"], talk.hold["aruka"] = _NO_SERVER, threading.Event()
        started = time.monotonic()
        assert talk.once("mimi", "octamaid") == "untold"
        assert time.monotonic() - started < 5  # 話し手の最後の声も、あきらめた知らせを待たない
        assert scenes() == [("sender", "relay_untold")]
        talk.hold["aruka"].set()
        _join_threads()
        assert talk.chunks() == [("mimi", _INTRO), ("mimi", _FINAL)]
        assert talk.manager.get_status("aruka") is CharacterStatus.READY


def _join_threads() -> None:
    for thread in threading.enumerate():
        if thread is not threading.current_thread() and thread.name.endswith("(run)"):
            thread.join(timeout=5)


class TestTellInBackground:
    def _outlet(self, played, manager=None, **kwargs):
        return voice_notices.VoiceOutlet(
            output_dir=".", on_tts_chunk=lambda *args: played.append(args), status_manager=manager, **kwargs,
        )

    def test_a_chunk_that_crosses_the_deadline_is_dropped_and_the_card_returns(self, monkeypatch):
        """「取り消されたか」を見た後、列に入れる直前に上限を越えた一切れ。鳴らさず、TALKING のカードを戻す。"""
        monkeypatch.setattr(collab, "_TARGET_FIRST_CHUNK_WAIT_SEC", 0.1)
        played, manager, late, cancelled = [], CharacterStatusManager(), threading.Event(), []

        def tell(outlet):
            cancelled.append(outlet.cancelled())
            manager.set_status("aruka", CharacterStatus.TALKING, metadata={"text": "知らせ"})
            late.wait(timeout=5)
            outlet.on_tts_chunk("file:///a.wav", "知らせ", True, "aruka")
            cancelled.append(outlet.cancelled())

        assert collab._tell_in_background(tell, self._outlet(played, manager), "ss-late") is False
        late.set()
        _join_threads()
        assert played == [] and cancelled == [False, True]  # この後の一切れは、作る側が先に止める
        assert manager.get_status("aruka") is CharacterStatus.READY

    def test_an_unexpected_error_ends_as_untold(self, caplog):
        def tell(outlet):
            raise KeyError("ひみつの本文")

        started = time.monotonic()
        assert collab._tell_in_background(tell, self._outlet([]), "ss-error") is False
        assert time.monotonic() - started < 5  # 最初の一切れを待つ上限（30 秒）まで待たない
        assert "KeyError" in caplog.text and "ひみつの本文" not in caplog.text
        collab.wait_bg_tts_complete("ss-error", timeout=1)

    def test_returns_at_the_first_chunk_and_the_caller_waits_for_the_rest(self):
        played, rest = [], threading.Event()

        def tell(outlet):
            outlet.on_tts_chunk("file:///0.wav", "一", False, "aruka")
            rest.wait(timeout=5)
            outlet.on_tts_chunk("file:///1.wav", "二", True, "aruka")

        assert collab._tell_in_background(tell, self._outlet(played), "ss-rest") is True
        assert len(played) == 1
        threading.Timer(0.1, rest.set).start()
        collab.wait_bg_tts_complete("ss-rest", timeout=5)
        assert len(played) == 2


# ─── 復旧の声 ─────────────────────────────────────────────────────


class TestStudioRecovery:
    @pytest.fixture
    def recovered(self, talk):
        """スタジオのマイクの不調を知らせた後に、直った形（次に作れた声の後で「戻りました」が鳴る）。"""
        talk.reply["octamaid"] = "SAY: ミミ様の声が届いていません。\nLOG: 状態=不明"
        talk.fail["mimi"] = _NO_SERVER
        talk.turn("mimi")
        talk.finish()
        assert voice_paths.is_told("studio")
        talk.fail.clear()
        return talk

    def test_after_the_intro_and_only_once(self, recovered):
        assert recovered.once("mimi", "chisame") == "usual"
        assert recovered.chunks() == [
            ("mimi", _INTRO), ("octamaid", _RECOVERED), *_sentences("chisame", _REMARK), ("mimi", _FINAL),
        ]

    def test_after_the_answer_when_octamaid_asked(self, recovered):
        """直ったと分かっていても、送り出しの声 (オクタメイドの導入セリフ) の後では鳴らさず、スタジオの人の声の後に並べる。"""
        tts.synthesize("声。", provider="irodori_vd", voice="x", speaker="mimi", kind="probe", on_chunk_ready=lambda *a: None)
        assert voice_paths.recovery_reserved("studio")
        assert recovered.once("octamaid", "chisame") == "usual"
        assert recovered.chunks() == [
            ("octamaid", _INTRO), *_sentences("chisame", _REMARK), ("octamaid", _RECOVERED), ("octamaid", _FINAL),
        ]

    @pytest.mark.parametrize("caller", ["octamaid", "mimi"])
    def test_octamaids_card_while_the_rest_is_played(self, recovered, monkeypatch, caller):
        """話し手がオクタメイドなら、復旧の声が鳴り終わってもカードは灰色にならず、締めの声まで TALKING のまま。

        ほかの人が話し手なら、オクタメイドは復旧の声だけの役なので、鳴り終わったら READY に戻る。
        """
        import queue
        from unittest.mock import MagicMock

        from lab_lounge import run_loop

        monkeypatch.setattr(run_loop.time, "sleep", lambda seconds: None)
        monkeypatch.setattr(run_loop.threading, "Timer", MagicMock())
        recovered.once(caller, "chisame")
        q, seen = queue.Queue(), []
        for task in [*recovered.queue, None]:
            q.put(task)
        run_loop._run_playback_worker(
            q, publish_bubble_fn=MagicMock(), cleanup_audio_fn=MagicMock(), status_manager=recovered.manager,
            play_audio_fn=lambda url: seen.append(recovered.manager.get_status("octamaid")),
        )
        assert _RECOVERED in [text for _, text in recovered.chunks()]
        # 締めの声が鳴り始めた時
        assert seen[-1] is (CharacterStatus.TALKING if caller == "octamaid" else CharacterStatus.READY)
        assert recovered.manager.get_status("octamaid") is CharacterStatus.READY

    def test_a_card_of_octamaid_as_the_caller_is_not_touched(self, recovered):
        """復旧の声を作る時も、話し手のカードに触らない（考え中や、道具を呼んでいる印のまま）。"""
        recovered.turn("octamaid")
        recovered.manager.set_status("octamaid", CharacterStatus.THINKING)
        recovered.ask("chisame")
        collab.wait_bg_tts_complete(_SESSION, timeout=5)
        assert ("octamaid", _RECOVERED) in recovered.chunks()
        assert recovered.manager.get_status("octamaid") is CharacterStatus.THINKING

    def test_octamaids_card_when_octamaid_is_the_target(self, recovered, monkeypatch):
        """相手がオクタメイド。導入セリフの後に復旧の声が挟まっても、カードは本人の答えが終わるまで READY にならない。"""
        import queue
        from unittest.mock import MagicMock

        from lab_lounge import run_loop

        monkeypatch.setattr(run_loop.time, "sleep", lambda seconds: None)
        monkeypatch.setattr(run_loop.threading, "Timer", MagicMock())
        cards = []
        recovered.manager.subscribe(lambda slug, new, old, metadata: cards.append((slug, new)))
        assert recovered.once("mimi", "octamaid") == "usual"
        assert recovered.chunks() == [
            ("mimi", _INTRO), ("octamaid", _RECOVERED), *_sentences("octamaid", _REMARK), ("mimi", _FINAL),
        ]
        # 作る時: 復旧の声では TALKING にならず、考え中から、答えの声で初めて TALKING になる
        assert [new for slug, new in cards if slug == "octamaid"] == [CharacterStatus.THINKING, CharacterStatus.TALKING]
        q, seen = queue.Queue(), []
        for task in [*recovered.queue, None]:
            q.put(task)
        run_loop._run_playback_worker(
            q, publish_bubble_fn=MagicMock(), cleanup_audio_fn=MagicMock(), status_manager=recovered.manager,
            play_audio_fn=lambda url: seen.append(recovered.manager.get_status("octamaid")),
        )
        # 鳴らす時: 復旧の声と答えの 2 文の間は TALKING のまま。話し手の締めの声の時には READY
        assert seen[1:] == [CharacterStatus.TALKING] * 3 + [CharacterStatus.READY]

    def test_carried_over_when_rejected(self, recovered):
        """却下の後は鳴らさず、次のターンへ持ち越す。"""
        recovered.before["chisame"] = lambda: collab.cancel_bg_tts(_SESSION)
        recovered.turn("octamaid")
        recovered.ask("chisame")
        collab.wait_bg_tts_complete(_SESSION, timeout=5)
        assert recovered.chunks() == [("octamaid", _INTRO)]
        assert voice_paths.recovery_reserved("studio")

    def test_not_in_the_preflight(self, recovered):
        recovered.turn("mimi", tell_lost_voice=False)
        recovered.ask("chisame")
        collab.wait_bg_tts_complete(_SESSION, timeout=5)
        assert ("octamaid", _RECOVERED) not in recovered.chunks()
        assert voice_paths.recovery_reserved("studio")
