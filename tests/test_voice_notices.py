"""
test_voice_notices.py — 声の知らせ（文、名前の入れ方、確かめ、声にするまで）のテスト

LLM と TTS の provider は、必ず差し替える（_guard_llm と providers）。合成の入口（tts.synthesize）と
声の道の状態（voice_paths）は本物を通す。
"""

import dataclasses
import json
import logging
import re
from types import SimpleNamespace

import pytest

from lab_lounge import degradation, llm, tts, voice_notices as vn, voice_paths
from lab_lounge.character_status import CharacterStatus, CharacterStatusManager
from lab_lounge.characters import CHARACTER_REGISTRY, get_call_name, load_system_prompt

_ALL_TEMPLATES = {
    name: value for name, value in vars(vn).items()
    if re.match(r"(RELAY|ARUKA|OCTAMAID|LINE)_", name) and isinstance(value, str)
}
# 読む人（話すキャラ）5 人。相手は、読む人を除いた全員（ルカは文の中に出る）。
_SPEAKERS = ("mimi", "chisame", "sakura", "octamaid", "aruka")
_PAIRS = [(reader, target) for reader in _SPEAKERS for target in _SPEAKERS if reader != target]

_ARUKA_OK = json.dumps(
    {"speed": 95, "pose": "sad", "response": "オクタメイドの声が、いま届いていません。ミミ様、代わりに伝えてください。"},
    ensure_ascii=False,
)
_OCTAMAID_OK = "SAY: スタジオのマイクが、ミミ様の声を拾えませんでした。ルカ、確認をお願いします。\nLOG: 状態=拾えず / 確度=確定"


@pytest.fixture(autouse=True)
def _guard_llm(monkeypatch):
    """本物の LLM の設定にしたうえで、送る所をふさぐ。call_llm の差し替えを忘れたテストは、ここで落ちる。"""
    monkeypatch.setenv("L2_USE_REAL_LLM", "true")

    def forbidden(*args, **kwargs):
        raise AssertionError("call_llm を差し替えていません")

    for name in llm._PROVIDERS:
        monkeypatch.setitem(llm._PROVIDERS, name, forbidden)


@pytest.fixture
def model(monkeypatch):
    """call_llm の差し替え。reply に応答（例外なら投げる）を入れ、calls で渡された中身を見る。"""
    state = SimpleNamespace(reply=_ARUKA_OK, finish="end_turn", calls=[], before=None)

    def fake(text, **kwargs):
        state.calls.append((text, kwargs))
        if state.before:
            state.before()
        if isinstance(state.reply, Exception):
            raise state.reply
        return llm.LLMResult(state.reply, kwargs["model"], 1, 1, 1, state.finish)

    monkeypatch.setattr(llm, "call_llm", fake)
    return state


@pytest.fixture
def providers(monkeypatch):
    """TTS の provider の差し替え。1 文を 1 チャンクにして流す。fail_at 番目のチャンクの前で失敗する。"""
    state = SimpleNamespace(calls=[], fail_at=None, kinds=[], error=RuntimeError("合成の例外の文"))
    real = tts.synthesize

    def fake(text, *, voice, output_dir, speaker="", on_chunk_ready=None, **kwargs):
        state.calls.append(SimpleNamespace(text=text, voice=voice, speaker=speaker, output_dir=output_dir))
        spoken = tts._parse_voicepeak_json(text)[0]
        chunks = [part for part in re.split(r"(?<=。)", spoken) if part]
        for i, chunk in enumerate(chunks):
            if state.fail_at == i:
                raise state.error
            on_chunk_ready(f"file:///tmp/{i}.wav", chunk, i == len(chunks) - 1, speaker)
        return tts.TTSResult("file:///tmp/0.wav", 100, voice, "wav", 24000, speaker)

    def spy(text, **kwargs):
        state.kinds.append(kwargs["kind"])
        return real(text, **kwargs)

    for name in tts._PROVIDERS:
        monkeypatch.setitem(tts._PROVIDERS, name, fake)
    monkeypatch.setattr(tts, "synthesize", spy)
    return state


@pytest.fixture
def stage(tmp_path):
    """声の出し先と、その記録（列に入ったチャンク、立ち絵の予約、カードの動き）。"""
    log = SimpleNamespace(chunks=[], poses=[], cards=[], cancelled=False)
    manager = CharacterStatusManager()
    manager.subscribe(lambda *args, **kwargs: log.cards.append(manager.get_status(args[0])))
    log.manager = manager
    log.outlet = vn.VoiceOutlet(
        output_dir=str(tmp_path),
        on_tts_chunk=lambda url, text, is_last, slug: log.chunks.append((text, is_last, slug)),
        on_pose_ready=lambda slug, pose: log.poses.append((slug, pose)),
        status_manager=manager,
        is_cancelled=lambda: log.cancelled,
    )
    return log


def _down(path: str) -> None:
    """声の道を不調にする（接続の失敗は、1 回で道の不調になる）。"""
    slug = {"studio": "mimi", "sender": "octamaid"}[path]
    provider = {"studio": "irodori_vd", "sender": "voicevox"}[path]
    voice_paths.begin_turn()
    attempt = voice_paths.Attempt(provider=provider, voice=slug, kind="main", chars=1)
    attempt.failed(ConnectionError("x"))
    assert voice_paths.is_down(path)


# ─── 文と名前 ─────────────────────────────────────────────────────


class TestBlanks:
    @pytest.mark.parametrize("reader,target", _PAIRS)
    def test_names_come_from_the_call_name_table(self, reader, target):
        """読む人 × 相手の全組で、相手もルカも、読む人の呼び方で入る。"""
        name, ruka = get_call_name(reader, target), get_call_name(reader, "ruka")
        text = vn.relay_untold(reader, target, "静かなほうがいいです。")
        assert text.startswith(f"{name}は、スタジオであなたに答えました。")
        assert f"地上のアビスメイトと{ruka}には届いていません。" in text
        assert text.endswith(f"{name}の答え: 静かなほうがいいです。")
        assert vn.relay_again(reader, target, "はい。").startswith(f"{name}の声は、まだ地上に届いていません。")

    @pytest.mark.parametrize("reader,teller,expected", [
        ("sakura", "aruka", "いま、アルカさんがそのことを知らせました。"),
        ("sakura", "octamaid", "いま、オクタメイドさんがそのことを知らせました。"),
        ("mimi", "aruka", "いま、アルカがそのことを知らせました。"),
    ])
    def test_teller_is_called_by_the_reader(self, reader, teller, expected):
        assert expected in vn.relay_first(reader, "chisame", teller, "はい。")

    @pytest.mark.parametrize("template", sorted(_ALL_TEMPLATES))
    @pytest.mark.parametrize("reader", _SPEAKERS)
    def test_every_template_is_filled_for_every_reader(self, template, reader):
        """どの文も、だれが読んでも、{…} が残らず、ルカはその人の呼び方になる。"""
        people = {"協働の相手": "sakura", "代弁するキャラ": "mimi", "知らせた人": "aruka", "話した人": "chisame"}
        text = vn._fill(_ALL_TEMPLATES[template], reader, people, {"答えの中身": "本文", "発言の中身": "本文"})
        assert "{" not in text and "}" not in text
        assert not re.search(r"(?<!ア)ルカ(?!さん)", text) or get_call_name(reader, "ruka") == "ルカ"

    def test_content_is_kept_as_it_is(self):
        """話の中身に出てくる {…} や「ルカ」は、書き換えない。"""
        answer = "ルカの {話した人} は、\\1 です。"
        assert vn.relay_first("sakura", "chisame", "octamaid", answer).endswith(f"ちさめの答え: {answer}")

    @pytest.mark.parametrize("answer,expected", [
        ('{"speed": 100, "pose": "happy", "response": "光は合図です。"}', "光は合図です。"),
        ("SAY: 棚から始めます。\nLOG: 状態=進行", "棚から始めます。"),
        ('{"response": "SAY: 棚から始めます。\\nLOG: 状態=進行"}', "棚から始めます。"),
    ])
    def test_raw_reply_is_reduced_to_what_would_have_been_heard(self, answer, expected):
        assert vn.relay_again("mimi", "octamaid", answer).endswith(f"の答え: {expected}")

    @pytest.mark.parametrize("call", [
        lambda: vn.relay_first("mimi", "nobody", "aruka", "はい。"),
        lambda: vn.relay_first("mimi", "chisame", "octamaid", ""),
        lambda: vn.relay_again("mimi", "chisame", '{"response": null}'),
    ])
    def test_unfillable_reply_is_not_returned(self, call):
        assert call() is None

    def test_leftover_blank_is_never_returned(self, monkeypatch):
        monkeypatch.setattr(vn, "RELAY_FIRST", "{知らない名前}の{答えの中身}")
        assert vn.relay_first("mimi", "chisame", "octamaid", "はい。") is None

    def test_reply_for_aruka_and_octamaid(self):
        aruka = vn.aruka_asked("octamaid", "棚から。")
        assert "あなたが オクタメイド にたずねたので、あなたがそのまま伝えます。" in aruka
        down, missed = (vn.octamaid_asked("mimi", "金色がよい。", path_down=flag) for flag in (True, False))
        assert down.startswith("スタジオのマイクが不調で、ミミ様の声が地上に届きませんでした。")
        assert missed.startswith("スタジオのマイクが、ミミ様の声を拾えませんでした。マイクそのものは動いています。")
        assert all(text.endswith("ミミ様の発言: 金色がよい。") for text in (down, missed))

    def test_still_missed_changes_only_the_first_item(self):
        first, still = vn.OCTAMAID_VOICE_MISSED.split("\n"), vn.OCTAMAID_VOICE_STILL_MISSED.split("\n")
        assert [(a, b) for a, b in zip(first, still, strict=True) if a != b] == [
            ("1. スタジオのマイクが、{話した人}の声を拾えなかったこと。", "1. {話した人}の声を、まだ拾えていないこと。"),
        ]


# ─── アルカの知らせ ───────────────────────────────────────────────


class TestArukaNotice:
    def test_uses_her_own_model_persona_and_short_timeout(self, model, providers, stage, monkeypatch):
        monkeypatch.setenv("L2_LLM_PROVIDER", "openai")
        monkeypatch.setenv("L2_LLM_MODEL", "既定のモデル")
        result = vn.tell_voice_unheard("octamaid", "mimi", stage.outlet)
        (text, kwargs), = model.calls
        aruka = CHARACTER_REGISTRY["aruka"]
        assert text.startswith("オクタメイドの声が、いま地上に届いていません。") and "3. ミミ様に、その答えを" in text
        assert kwargs == {
            "model": aruka.llm_model or "既定のモデル",
            "provider": aruka.llm_provider if aruka.llm_model else "openai",
            "system_prompt": load_system_prompt(aruka), "caller_slug": "aruka", "timeout": 8.0, "max_retries": 0,
        }
        spoken = json.loads(_ARUKA_OK)["response"]
        assert (result.speaker, result.text, result.source, result.reason) == ("aruka", spoken, "llm", None)
        assert result.spoken and result.tts is not None and result.pose == "sad"

    def test_speaks_with_card_pose_and_kind(self, model, providers, stage):
        vn.tell_voice_unheard("octamaid", "mimi", stage.outlet)
        call, = providers.calls
        # 速さと表情を合成の側が読めるように、応答は JSON のまま渡す
        assert (call.text, call.speaker, call.voice) == (_ARUKA_OK, "aruka", "aruka")
        assert providers.kinds == ["notice"]
        assert [(is_last, slug) for _, is_last, slug in stage.chunks] == [(False, "aruka"), (True, "aruka")]
        assert stage.poses == [("aruka", "sad")]
        # READY へ戻すのは、鳴らし終えた再生の側
        assert stage.manager.get_status("aruka") == CharacterStatus.TALKING
        assert stage.manager.get_metadata("aruka") == {"pose": "sad", "text": json.loads(_ARUKA_OK)["response"]}

    @pytest.mark.parametrize("again,head", [
        (False, "オクタメイドの声が、いま地上に届いていません。"),
        (True, "オクタメイドの声は、まだ地上に届いていません。"),
    ])
    def test_answer_is_passed_on(self, model, providers, stage, again, head):
        assert vn.tell_answer("octamaid", "SAY: 棚から。\nLOG: 進行", stage.outlet, again=again).spoken
        text = model.calls[0][0]
        assert text.startswith(head) and text.endswith("オクタメイドの答え: 棚から。")

    @pytest.mark.parametrize("reply,finish,reason", [
        (TimeoutError("時間切れ"), "end_turn", "llm_error"),
        (RuntimeError("503"), "end_turn", "llm_error"),
        ("", "end_turn", "unspeakable"),
        (_ARUKA_OK, "max_tokens", "unspeakable"),
        (_ARUKA_OK, "refusal", "unspeakable"),
        ('{"response": "オクタメイドの声が', "end_turn", "unspeakable"),
        ('{"response": "TTS が動いていません。"}', "end_turn", "banned_word"),
    ])
    def test_silent_when_it_cannot_be_made(self, model, providers, stage, reply, finish, reason):
        model.reply, model.finish = reply, finish
        result = vn.tell_voice_unheard("octamaid", "mimi", stage.outlet)
        assert (result.spoken, result.text, result.reason, result.tts) == (False, "", reason, None)
        assert providers.calls == [] and stage.chunks == [] and stage.cards == []

    def test_missing_answer_is_not_invented(self, model, providers, stage):
        assert vn.tell_answer("octamaid", "", stage.outlet).reason == "unfilled"
        assert model.calls == []

    def test_dummy_llm_setting_never_calls_the_model(self, model, providers, stage, monkeypatch):
        monkeypatch.setenv("L2_USE_REAL_LLM", "false")
        assert vn.tell_voice_unheard("octamaid", "mimi", stage.outlet).reason == "llm_off"
        assert model.calls == []

    def test_unregistered_teller_is_silent(self, model, providers, stage, monkeypatch):
        """アルカを登録しない構成でも、例外にしない。"""
        monkeypatch.delitem(CHARACTER_REGISTRY, "aruka")
        assert vn.tell_voice_unheard("octamaid", "mimi", stage.outlet).reason == "unregistered"

    @pytest.mark.parametrize("value,expected", [("3.5", 3.5), ("abc", 8.0), ("0", 8.0), ("-1", 8.0), ("nan", 8.0), ("inf", 8.0)])
    def test_timeout_from_environment(self, model, providers, stage, monkeypatch, value, expected):
        monkeypatch.setenv("L2_VOICE_NOTICE_TIMEOUT_SEC", value)
        vn.tell_voice_unheard("octamaid", "mimi", stage.outlet)
        assert model.calls[0][1]["timeout"] == expected

    def test_forgotten_mock_fails(self, providers, stage):
        """call_llm を差し替えないと、送る所のふさぎに当たる（課金の要る呼び出しが、黙って通らない）。"""
        with pytest.raises(AssertionError, match="差し替えていません"):
            llm.call_llm("x", model="m", provider="anthropic")
        assert vn.tell_voice_unheard("octamaid", "mimi", stage.outlet).reason == "llm_error"


# ─── オクタメイドの知らせ ─────────────────────────────────────────


class TestOctamaidNotice:
    @pytest.fixture(autouse=True)
    def _reply(self, model):
        model.reply = _OCTAMAID_OK

    @pytest.mark.parametrize("reply", [_OCTAMAID_OK, json.dumps({"response": _OCTAMAID_OK}, ensure_ascii=False)])
    def test_only_the_say_line_is_voiced(self, model, providers, stage, reply):
        model.reply = reply
        result = vn.tell_voice_missed("mimi", '{"response": "金色がよい。"}', stage.outlet)
        expected = "スタジオのマイクが、ミミ様の声を拾えませんでした。ルカ、確認をお願いします。"
        assert providers.calls[0].text == result.text == expected
        assert (result.speaker, result.source, result.reason, result.discarded) == ("octamaid", "llm", None, None)
        assert model.calls[0][0].endswith("ミミ様の発言: 金色がよい。")

    @pytest.mark.parametrize("provider,retries", [("openai", 0), ("google", 1)])  # google は 0 を「既定の回数」と読む
    def test_uses_the_same_model_as_her_usual_reply(self, model, providers, stage, monkeypatch, provider, retries):
        octamaid = dataclasses.replace(CHARACTER_REGISTRY["octamaid"], llm_provider=provider, llm_model="いつものモデル")
        monkeypatch.setitem(CHARACTER_REGISTRY, "octamaid", octamaid)
        vn.tell_studio_remark("mimi", "はい。", stage.outlet)
        kwargs = model.calls[0][1]
        assert (kwargs["provider"], kwargs["model"], kwargs["max_retries"]) == (provider, "いつものモデル", retries)
        assert kwargs["system_prompt"] == load_system_prompt(octamaid)

    @pytest.mark.parametrize("tell,instruction,line", [
        (lambda o: vn.tell_studio_remark("sakura", "はい。", o),
         "マイクが不調なことと、声が届いていないことは、もう言わないでください。",
         "発言は、ディスプレイに残しています。ルカ、対応をお願いします。"),
        (lambda o: vn.tell_studio_remark("sakura", "はい。", o, still=True),
         "ルカに対応を求めることは、もう伝えてあるので、言わないでください。",
         "発言は、ディスプレイに残しています。"),
        (lambda o: vn.tell_voice_missed("sakura", "はい。", o),
         "1. スタジオのマイクが、さくらさんの声を拾えなかったこと。",
         "スタジオのマイクが、さくらさんの声を拾えませんでした。発言は、ディスプレイに残しています。ルカ、確認をお願いします。"),
        (lambda o: vn.tell_voice_missed("sakura", "はい。", o, again=True),
         "1. さくらさんの声を、まだ拾えていないこと。",
         "さくらさんの声を、まだ拾えていません。"),
    ])
    def test_fixed_line_when_the_model_fails(self, model, providers, stage, tell, instruction, line):
        model.reply = TimeoutError()
        result = tell(stage.outlet)
        assert instruction in model.calls[0][0]
        assert (result.text, result.source, result.reason, result.discarded) == (line, "fixed", None, "llm_error")
        assert "".join(text for text, _, _ in stage.chunks) == line

    def test_the_plea_is_the_only_difference(self, model, providers, stage):
        """不調が続いている間の要点は、1 回目の指示から、ルカへのお願いだけを外した文。"""
        for still in (False, True):
            vn.tell_studio_remark("mimi", "はい。", stage.outlet, still=still)
        first, second = (set(call[0].splitlines()) for call in model.calls)
        assert first - second == {"2. ルカに対応を求める一言。"}
        assert second - first == {"ルカに対応を求めることは、もう伝えてあるので、言わないでください。"}

    @pytest.mark.parametrize("reply", [
        "ミミ様の声を拾えませんでした。",                       # 目印が無い
        "ミミ様の声を拾えませんでした。\nLOG: 状態=拾えず",      # 取り出しが全文を返し、LOG まで声になる形
        "SAY:\nLOG: 状態=拾えず",                               # SAY が空
        "SAY: 拾えませんでした。LOG: 状態=拾えず",               # 同じ行に LOG が続く
        '{"response": "ミミ様の声を拾えませんでした。"}',
    ])
    def test_reply_without_a_say_line_is_replaced(self, model, providers, stage, reply):
        model.reply = reply
        result = vn.tell_voice_missed("mimi", "はい。", stage.outlet)
        assert (result.source, result.discarded) == ("fixed", "no_say_line")
        assert "LOG" not in result.text and "SAY" not in result.text

    @pytest.mark.parametrize("say,discarded", [
        ("スタジオのマイクが不調です。", "banned_word"),
        ("マイクが止まったようです。", "banned_word"),
        ("ミミ様の声を拾えませんでした。", None),
    ])
    def test_one_voice_is_never_called_a_malfunction(self, model, providers, stage, say, discarded):
        model.reply = f"SAY: {say}\nLOG: 状態=不調"  # LOG は声にならないので、当てない
        assert vn.tell_voice_missed("mimi", "はい。", stage.outlet).discarded == discarded

    def test_malfunction_is_allowed_when_the_whole_path_is_down(self, model, providers, stage):
        model.reply = "SAY: スタジオのマイクが不調です。\nLOG: 状態=不調"
        assert vn.tell_studio_remark("mimi", "はい。", stage.outlet).source == "llm"

    def test_empty_remark_uses_the_fixed_line(self, model, providers, stage):
        result = vn.tell_studio_remark("mimi", "", stage.outlet)
        assert (result.source, result.discarded, model.calls) == ("fixed", "unfilled", [])


class TestFixedLines:
    @pytest.mark.parametrize("say,expected,kind", [
        (lambda o: vn.say_studio_down("chisame", o),
         "スタジオのマイクが不調です。ちさめさんの声が、地上に届いていません。", "notice"),
        (lambda o: vn.say_studio_still_down("chisame", o), "ちさめさんの声は、まだ地上に届いていません。", "notice"),
        (lambda o: vn.say_studio_still_down("chisame", o, again=True), "ちさめさんの声が、また地上に届いていません。", "notice"),
        (lambda o: vn.say_target_missed("aruka", "sakura", o),
         "スタジオのマイクが、アルカの声を拾えませんでした。さくらさん、代わりに伝えてください。", "notice"),
        (lambda o: vn.say_recovery(voice_paths.SENDER, o), "送り出しが戻りました。", "recovery"),
        (lambda o: vn.say_recovery(voice_paths.STUDIO, o), "スタジオのマイクが戻りました。", "recovery"),
    ])
    def test_spoken_without_the_model(self, model, providers, stage, say, expected, kind):
        result = say(stage.outlet)
        assert (result.speaker, result.text, result.source, result.reason) == ("octamaid", expected, "fixed", None)
        assert (model.calls, providers.kinds) == ([], [kind])


# ─── 言わせない言葉 ───────────────────────────────────────────────


# 言わせない言葉。WHY 実装の一覧を読まずに書き写す: 実装の一覧を回すと、語が消えてもテストごと減って気づけない。
_NEVER_SAID = (
    "エラー", "エンジン", "TTS", "VOICEVOX", "irodori", "LLM", "API", "サーバー", "コンテナ", "プロセス",
    "再起動", "ヘルスチェック", "HUD", "ack", "echo", "正常", "戻りました",
)
# 一人の声だけが拾えなかったときに、足して禁じる言葉。
_NEVER_SAID_FOR_ONE_VOICE = ("不調", "止まった")


class TestBannedWords:
    @pytest.mark.parametrize("word", _NEVER_SAID)
    def test_each_word_silences_aruka(self, model, providers, stage, word):
        model.reply = json.dumps({"response": f"いま、{word}、だそうです。"}, ensure_ascii=False)
        result = vn.tell_voice_unheard("octamaid", "mimi", stage.outlet)
        assert (result.spoken, result.reason, providers.calls) == (False, "banned_word", [])

    @pytest.mark.parametrize("word", _NEVER_SAID + _NEVER_SAID_FOR_ONE_VOICE)
    def test_each_word_is_replaced_when_one_voice_is_missed(self, model, providers, stage, word):
        model.reply = f"SAY: いま、{word}、とのことです。\nLOG: 状態=拾えず"
        result = vn.tell_voice_missed("mimi", "はい。", stage.outlet)
        assert (result.source, result.discarded) == ("fixed", "banned_word")

    def test_the_same_sentence_without_the_word_is_spoken(self, model, providers, stage):
        """上の 2 つが、言葉のせいで捨てられていること（文の形のせいではないこと）。"""
        model.reply = json.dumps({"response": "いま、はい、だそうです。"}, ensure_ascii=False)
        assert vn.tell_voice_unheard("octamaid", "mimi", stage.outlet).spoken
        model.reply = "SAY: いま、はい、とのことです。\nLOG: 状態=拾えず"
        assert vn.tell_voice_missed("mimi", "はい。", stage.outlet).source == "llm"

    @pytest.mark.parametrize("text,hit", [
        ("エラーです", True), ("ｴﾗｰです", True), ("ＡＰＩが返しません", True), ("apiが返しません", True),
        ("VoiceVoxの声", True), ("いまackは来ています", True), ("声は正常です", True), ("声が戻りました", True),
        ("feedbackを待ちます", False), ("echoesという曲", False), ("rapid", False), ("声が届いていません", False),
    ])
    def test_matching(self, text, hit):
        assert vn._has_banned_word(text, "", vn._BANNED_WORDS) is hit

    @pytest.mark.parametrize("answer,spoken", [
        ("ＡＰＩは窓口で、エラーは断りの返事です。", True),  # 話題の言葉。中身にあるので、伝えてよい
        ("窓口の話です。", False),                          # 中身に無い「エラー」は、仕組みの説明になっている
    ])
    def test_words_in_the_content_may_be_passed_on(self, model, providers, stage, answer, spoken):
        model.reply = json.dumps({"response": "APIのエラーは、断りの返事だそうです。"}, ensure_ascii=False)
        assert vn.tell_answer("octamaid", answer, stage.outlet).spoken is spoken

    def test_part_of_an_english_word_in_the_content_does_not_excuse(self):
        assert vn._has_banned_word("ackが来ません", "feedbackの話", vn._BANNED_WORDS)


# ─── 道の不調、取り消し、合成の失敗 ───────────────────────────────


class TestStops:
    @pytest.mark.parametrize("path,tell", [
        ("studio", lambda o: vn.tell_voice_unheard("octamaid", "mimi", o)),
        ("studio", lambda o: vn.tell_answer("octamaid", "はい。", o)),
        ("sender", lambda o: vn.say_studio_down("mimi", o)),
        ("sender", lambda o: vn.tell_studio_remark("mimi", "はい。", o)),
        ("sender", lambda o: vn.tell_voice_missed("mimi", "はい。", o)),
        ("sender", lambda o: vn.say_target_missed("mimi", "sakura", o)),
        ("sender", lambda o: vn.say_studio_still_down("mimi", o)),
    ])
    def test_teller_whose_own_path_is_down_tries_nothing(self, model, providers, stage, path, tell):
        _down(path)
        result = tell(stage.outlet)
        assert (result.spoken, result.reason) == (False, "path_down")
        assert (model.calls, providers.calls, stage.cards) == ([], [], [])

    def test_cancelled_before_the_model(self, model, providers, stage):
        stage.cancelled = True
        assert vn.tell_voice_unheard("octamaid", "mimi", stage.outlet).reason == "cancelled"
        assert (model.calls, providers.calls) == ([], [])

    @pytest.mark.parametrize("reply", [_ARUKA_OK, TimeoutError()])
    def test_cancelled_while_the_model_was_thinking(self, model, providers, stage, reply):
        model.reply = reply
        model.before = lambda: setattr(stage, "cancelled", True)
        assert vn.tell_studio_remark("mimi", "はい。", stage.outlet).reason == "cancelled"
        assert (providers.calls, stage.chunks, stage.cards) == ([], [], [])

    def test_cancelled_during_synthesis_keeps_the_rest_out_of_the_queue(self, model, providers, stage):
        outlet = vn.VoiceOutlet(
            output_dir=stage.outlet.output_dir, status_manager=stage.manager,
            on_tts_chunk=lambda url, text, is_last, slug: (stage.chunks.append(text), setattr(stage, "cancelled", True)),
            is_cancelled=lambda: stage.cancelled,
        )
        result = vn.tell_voice_unheard("octamaid", "mimi", outlet)
        assert stage.chunks == ["オクタメイドの声が、いま届いていません。"]
        assert (result.spoken, result.text, result.reason, result.tts) == (True, stage.chunks[0], "cancelled", None)
        assert stage.manager.get_status("aruka") == CharacterStatus.READY

    @pytest.mark.parametrize("taken", [0, 1])
    def test_dropped_on_the_way_to_the_queue(self, model, providers, stage, taken):
        """渡した先が、列に入れずに捨てた。捨てられた分は、話したことにしない。残りも渡さない。"""
        offered = []

        def put(url, text, is_last, slug):
            offered.append(text)
            return len(offered) <= taken

        result = vn.tell_voice_unheard("octamaid", "mimi", dataclasses.replace(stage.outlet, on_tts_chunk=put))
        assert len(offered) == taken + 1
        assert (result.text, result.reason, result.tts) == ("".join(offered[:taken]), "cancelled", None)

    @pytest.mark.parametrize("fail_at,text", [(0, ""), (1, "オクタメイドの声が、いま届いていません。")])
    def test_failed_synthesis(self, model, providers, stage, fail_at, text):
        """最初から作れなければ話していない。途中で切れたら、列に入った所までを話したことにする。"""
        providers.fail_at = fail_at
        voice_paths.begin_turn()
        result = vn.tell_voice_unheard("octamaid", "mimi", stage.outlet)
        assert (result.spoken, result.text, result.reason, result.tts) == (bool(text), text, "synth_failed", None)
        assert stage.manager.get_status("aruka") == CharacterStatus.READY
        # 帯は、声の道の側が出す
        assert set(degradation.snapshot()) == {"voice_studio_missed"}

    def test_unwatched_voice_is_counted_as_a_tts_error(self, model, providers, stage, monkeypatch):
        """声の道で見張らない声（VOICEPEAK など）は、失敗の帯をここで出し、次に声を作れたら消す。"""
        aruka = dataclasses.replace(CHARACTER_REGISTRY["aruka"], tts_provider="voicepeak")
        monkeypatch.setitem(CHARACTER_REGISTRY, "aruka", aruka)
        providers.fail_at = 0
        assert vn.tell_voice_unheard("octamaid", "mimi", stage.outlet).reason == "synth_failed"
        streaks = degradation.snapshot()
        assert set(streaks) == {"tts_error"}
        assert (streaks["tts_error"]["count"], streaks["tts_error"]["model"]) == (1, "voicepeak")

        providers.fail_at = None
        assert vn.tell_voice_unheard("octamaid", "mimi", stage.outlet).reason is None
        assert degradation.snapshot() == {}

    def test_watched_voice_leaves_the_band_of_another_voice(self, model, providers, stage):
        """見張る声が作れても、見張らない声の帯は消さない（別の声なので、直ったとは言えない）。"""
        degradation.record_failure("tts_error", model="voicepeak")
        assert vn.tell_voice_unheard("octamaid", "mimi", stage.outlet).reason is None
        assert "tts_error" in degradation.snapshot()

    def test_broken_display_does_not_stop_the_voice(self, model, providers, stage, caplog):
        def broken(*args, **kwargs):
            raise RuntimeError("表示の失敗")

        outlet = vn.VoiceOutlet(
            output_dir=stage.outlet.output_dir, on_tts_chunk=stage.outlet.on_tts_chunk,
            on_pose_ready=broken, status_manager=SimpleNamespace(set_status=broken),
        )
        assert vn.tell_voice_unheard("octamaid", "mimi", outlet).reason is None
        assert len(stage.chunks) == 2
        # 例外は型の名前だけ。文には、渡した中身が混ざることがある。
        assert "RuntimeError" in caplog.text and "表示の失敗" not in caplog.text

    def test_only_the_output_dir_is_required(self, model, providers, tmp_path):
        assert vn.tell_voice_unheard("octamaid", "mimi", vn.VoiceOutlet(str(tmp_path))).spoken


# ─── 前に置く間、言う直前の確かめ、2 つを 1 つにまとめる ─────────────


class TestQuiet:
    @pytest.mark.parametrize("tell, seconds", [
        (lambda o: vn.tell_voice_unheard("octamaid", "mimi", o), 3.0),  # アルカ
        (lambda o: vn.tell_answer("octamaid", "はい。", o), 3.0),
        (lambda o: vn.say_studio_down("mimi", o), 3.0),
        (lambda o: vn.say_studio_still_down("mimi", o), 3.0),
        (lambda o: vn.tell_voice_missed("mimi", "はい。", o), 3.0),
        (lambda o: vn.say_target_missed("mimi", "sakura", o), 3.0),
        (lambda o: vn.tell_studio_remark("mimi", "", o), 1.0),  # 同じ人の続きなので短い
        (lambda o: vn.say_recovery(voice_paths.SENDER, o), None),  # 復旧の声には置かない
    ])
    def test_marks_only_the_first_chunk(self, model, providers, stage, tell, seconds):
        seen = []
        outlet = dataclasses.replace(stage.outlet, on_tts_chunk=lambda *a: seen.append(vn.quiet_before.get()))
        assert tell(outlet).spoken
        assert seen == [seconds, *[None] * (len(seen) - 1)]
        assert vn.quiet_before.get() is None  # 知らせの後の声には残らない

    def test_counted_from_the_later_of_the_last_sound_and_the_turn(self, monkeypatch):
        clock = SimpleNamespace(now=100.0)
        monkeypatch.setattr(vn, "_monotonic", lambda: clock.now)
        assert vn.quiet_left(3.0, 99.0) == 2.0  # まだ何も鳴っていない
        with vn.sounding("mimi"):
            assert vn.quiet_left(3.0, 99.0) == 2.0  # 鳴り終わってから数える
        clock.now = 101.0
        assert vn.quiet_left(3.0, 99.0) == 2.0
        assert vn.quiet_left(3.0, 100.5) == 2.5  # 最後の音は、前のターン
        clock.now = 110.0
        assert vn.quiet_left(3.0, 99.0) == 0.0

    def test_who_spoke_last_and_how_long_ago(self, monkeypatch):
        clock = SimpleNamespace(now=100.0)
        monkeypatch.setattr(vn, "_monotonic", lambda: clock.now)
        assert vn.last_voice() == (None, None)  # まだだれも話していない
        with vn.sounding("mimi"):  # 100〜104
            clock.now = 104.0
            assert vn.last_voice() == ("mimi", 0.0)  # 話している最中
        clock.now = 110.0
        with vn.sounding("chisame"):  # 110〜120
            clock.now = 115.0
            assert vn.last_voice() == ("chisame", 0.0)
            assert vn.last_voice(6.0) == ("mimi", 5.0)  # 6 秒前 (109) には、まだ話し始めていない
            clock.now = 120.0
        clock.now = 121.0
        assert vn.last_voice() == ("chisame", 1.0)
        assert vn.last_voice(3.0) == ("chisame", 0.0)  # 118 には話している最中
        assert vn.last_voice(18.0) == ("mimi", 0.0)
        assert vn.last_voice(30.0) == (None, None)

    def test_a_voice_cut_by_an_error_is_not_counted(self, monkeypatch):
        """例外で抜けた声を「いま鳴っている」や「直前の声」と数えない。"""
        with vn.sounding("mimi"):
            pass
        with pytest.raises(OSError), vn.sounding("chisame"):
            raise OSError("音が出せない")
        assert vn.last_voice()[0] == "mimi" and len(vn._sounds) == 1

    def test_only_the_recent_voices_are_kept(self):
        for _ in range(100):
            with vn.sounding("mimi"):
                pass
        assert len(vn._sounds) == vn._KEEP_SOUNDS


class TestMayStart:
    @pytest.mark.parametrize("answer", [True, False])
    def test_asked_once_before_anything_changes(self, model, providers, stage, answer):
        asked = []

        def may_start():
            asked.append((list(stage.cards), list(stage.chunks)))
            return answer

        result = vn.say_studio_down("mimi", dataclasses.replace(stage.outlet, may_start=may_start))
        assert asked == [([], [])]
        assert (result.spoken, result.reason) == ((True, None) if answer else (False, "cancelled"))
        assert len(stage.chunks) == (2 if answer else 0) and bool(stage.cards) is answer


class TestFollowedBy:
    def test_two_notices_become_one(self, model, providers, stage):
        first, rest = vn.say_studio_down("mimi", stage.outlet), vn.tell_studio_remark("mimi", "", stage.outlet)
        both = first.followed_by(rest)
        assert (both.speaker, both.text, both.tts.duration_ms) == ("octamaid", first.text + rest.text, 200)

    def test_an_unspoken_one_adds_nothing(self, model, providers, stage):
        first = vn.say_studio_down("mimi", stage.outlet)
        providers.fail_at = 0
        assert first.followed_by(vn.tell_studio_remark("mimi", "", stage.outlet)) is first

    def test_cut_in_the_middle_has_no_sound_of_its_own(self, model, providers, stage):
        first = vn.say_studio_down("mimi", stage.outlet)
        providers.fail_at = 1
        both = first.followed_by(vn.tell_studio_remark("mimi", "", stage.outlet))
        assert (both.text, both.tts) == (first.text + "発言は、ディスプレイに残しています。", None)


# ─── ログ ─────────────────────────────────────────────────────────


class TestLog:
    @pytest.mark.parametrize("reply,fail_at", [
        (_ARUKA_OK, None), (_ARUKA_OK, 0), ('{"response": "ひみつの声のTTSです。"}', None), (RuntimeError("ひみつの中身"), None),
    ])
    def test_neither_the_notice_nor_the_content_is_logged(self, model, providers, stage, caplog, reply, fail_at):
        model.reply, providers.fail_at = reply, fail_at
        providers.error = RuntimeError("ひみつの中身")
        with caplog.at_level(logging.DEBUG, logger=vn.__name__):
            vn.tell_answer("octamaid", "ひみつの中身", stage.outlet)
            vn.relay_first("mimi", "nobody", "aruka", "ひみつの中身")
        lines = [record.getMessage() for record in caplog.records if record.name == vn.__name__]
        assert lines and all(line.startswith("VOICE NOTICE ") for line in lines)
        assert not any(word in "\n".join(lines) for word in ("ひみつ", "オクタメイドの声", "代わりに"))

    def test_line_shows_who_and_why(self, model, providers, stage, caplog):
        model.reply = "SAY: エラーです。"
        with caplog.at_level(logging.INFO, logger=vn.__name__):
            vn.tell_studio_remark("mimi", "はい。", stage.outlet)
        assert caplog.messages[-1] == (
            "VOICE NOTICE speaker=octamaid spoken=True source=fixed reason=- discarded=banned_word"
        )
