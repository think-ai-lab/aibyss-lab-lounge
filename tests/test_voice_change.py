"""
test_voice_change.py — 答えの途中で、速さ・話し方・立ち絵を替える仕組みのテスト

答えの JSON の "changes" を部分に分ける所 (tts._voice_parts) から、irodori への依頼、再生の列、再生の側、応答の型まで。
サイドカー、LLM、音は呼ばない (声の設定は tmp に書き、合成は差し替える)。
"""

import json
import logging
import queue
import re
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from lab_lounge import characters, filler, graph, llm, run_loop, tts, voice_notices
from lab_lounge.mcp_servers import ask_character as collab
from test_voice_failure_turns import show  # noqa: F401 - run_loop を 1 ターン通す道具

_POSES = ("neutral", "happy", "fun", "special_overdrive", "special_pondering", "special_whisper")
_SLUGS = ("mimi", "chisame", "sakura", "aruka", "octamaid")


@pytest.fixture(autouse=True)
def _voices(tmp_path, monkeypatch):
    """vd と v5 の声の設定を tmp に置く。pose ごとに指示を変え、どの pose で作ったかを依頼から読めるようにする。"""
    vd = {"voices": {slug: {
        "ref_wav": f"{slug}.wav", "caption": "声。", "seed": 1,
        "pose_map": {pose: {"emoji": "", "caption_suffix": f" <{pose}>"} for pose in _POSES},
    } for slug in _SLUGS}}
    v5 = {"voices": {"mimi": {
        "ref_wav": "mimi5.wav", "seed": 2, "style": "上品。", "tags": "[warm]{}",
        "pose_map": {"special_overdrive": {"style": "熱く。", "tags": "[excited]{}"}},
    }}}
    voices_dir = tmp_path / "voices"
    voices_dir.mkdir()
    (voices_dir / "voices.json").write_text(json.dumps(vd, ensure_ascii=False), encoding="utf-8")
    (voices_dir / "voices-v5.json").write_text(json.dumps(v5, ensure_ascii=False), encoding="utf-8")
    monkeypatch.setenv("L2_IRODORI_VOICES_JSON", str(voices_dir / "voices.json"))
    monkeypatch.setenv("L2_IRODORI_READINGS_JSON", str(voices_dir / "none.json"))
    tts._voices_cache.clear()
    tts._readings_cache.clear()
    yield
    tts._voices_cache.clear()
    tts._readings_cache.clear()


class _Studio:
    """irodori の代わり。依頼を覚え、fail_at 番目 (0 始まり) の依頼で失敗する。"""

    def __init__(self):
        self.payloads: list[dict] = []
        self.texts: dict[str, str] = {}  # 音のファイルの URL → 依頼の文
        self.fail_at: int | None = None

    def __call__(self, payload, *, filepath, url):
        if len(self.payloads) == self.fail_at:
            raise RuntimeError("HTTP 500")
        self.payloads.append(payload)
        filepath.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")
        self.texts[filepath.as_uri()] = payload["text"]
        return 500, 48000


@pytest.fixture
def studio(monkeypatch):
    fake = _Studio()
    monkeypatch.setattr(tts, "_generate_irodori_single_file", fake)
    return fake


def _answer(response: str, *changes, speed=150, pose="special_overdrive") -> str:
    body = {"response": response, "speed": speed, "pose": pose}
    if changes:
        body["changes"] = list(changes)
    return json.dumps(body, ensure_ascii=False)


def _change(start, speed=100, pose="neutral") -> dict:
    return {"start": start, "speed": speed, "pose": pose}


_TALK = "これは熱い仕組みなんです！つまり、みんなで少しずつ覚えるんです。"
_CALM = "つまり、みんなで"
_ONE = _answer(_TALK, _change(_CALM))
_THREE_PARTS = "静かな話です。ところが急に熱くなります！つまり、ゆっくりで大丈夫です。"
_TWO = _answer(
    _THREE_PARTS, _change("ところが急に", 150, "special_overdrive"), _change("つまり、ゆっくり", 90, "neutral"),
    speed=100, pose="neutral",
)


def _call(text: str, tmp_path, *, voice="mimi", **kwargs):
    """_call_irodori を呼び、一切れごとに (文, is_last, chunk_cue) を返す。"""
    chunks = []
    tts._call_irodori(
        text, voice=voice, output_dir=str(tmp_path / "out"), speaker=voice,
        on_chunk_ready=lambda url, chunk, last, speaker: chunks.append((chunk, last, tts.chunk_cue.get())), **kwargs,
    )
    return chunks


# ─── 替える所が無ければ、依頼は分けないときと同じ ─────────────────


_LONG = "これは長い話の一文です。" * 30
_NO_CHANGES = [
    "こんにちは。",
    "",
    _TALK,
    _LONG,
    "あ" * 300,
    "一行目。\n二行目。 ",
    "SAY: 棚から始めます。\nLOG: 状態=不明",
    "SAY: 一つめ。\nSAY: 二つめ。",
    "{ただのかっこ}",
    '{"response": "切れた',
    "```json\n" + '{"response": "囲みの中。", "pose": "happy"}' + "\n```",
    "エラー: つながりません",
    _answer("短い。"),
    _answer(_TALK),
    _answer(_LONG, speed=80, pose="happy"),
    _answer(_TALK, speed=None, pose=None),
    _answer(_TALK, speed="fast", pose=""),
    _answer(_TALK, speed=999, pose="Special_Overdrive"),
    _answer("  前後に空白。  "),
    _answer("SAY: 中の形。\nLOG: 無し"),
    _answer("ＡＢＣ！？（全角）。"),
    _answer("５.５ｍ と 12345678 と [1] と よ」と。"),
    "｛＂response＂：＂全角の JSON。＂，＂speed＂：１２０｝",
    '{"response": null}',
    '{"response": "後ろに文字。"} 余り',
    '{"response": "改行が\n生のまま。"}',
    '{"response": "項目が空。", "changes": []}',
    '{"response": "配列でない。つぎ。", "changes": {"start": "つぎ"}}',
    '{"response": "null。つぎ。", "changes": null}',
    json.dumps({"response": _TALK, "emotion": {"happy": 50}, "speed": 120, "pose": "fun"}, ensure_ascii=False),
]


@pytest.mark.parametrize("voice", ["mimi", "sakura"])  # vd と v5 の両方の依頼 / vd だけ
@pytest.mark.parametrize("text", _NO_CHANGES, ids=[str(i) for i in range(len(_NO_CHANGES))])
def test_an_answer_without_changes_is_sent_as_before(tmp_path, studio, text, voice):
    assert len(_NO_CHANGES) == 30
    say, _, speed, pose = tts._parse_voicepeak_json(text)
    speed = 110 if speed is None else speed
    chunks = tts._split_text_for_voicepeak(say)
    expected = [tts._irodori_payload(tts._irodori_spoken_text(c, voice), voice, pose, speed) for c in chunks]

    got = _call(text, tmp_path, voice=voice, speed=110)

    assert json.dumps(studio.payloads, ensure_ascii=False) == json.dumps(expected, ensure_ascii=False)
    assert got == [(c, i == len(chunks) - 1, None) for i, c in enumerate(chunks)]


# ─── 部分に分ける ─────────────────────────────────────────────────


def _parts(text: str) -> list[tuple]:
    return [(p.text, p.speed, p.pose, p.quiet_sec) for p in tts._voice_parts(text)]


def test_one_change():
    assert _parts(_ONE) == [
        ("これは熱い仕組みなんです!", 150, "special_overdrive", None),
        ("つまり、みんなで少しずつ覚えるんです。", 100, "neutral", 0.8),
    ]


def test_two_changes_and_quiet_only_when_calming_down():
    assert [(p[2], p[3]) for p in _parts(_TWO)] == [("neutral", None), ("special_overdrive", None), ("neutral", 0.8)]


@pytest.mark.parametrize("before, after, quiet", [
    ("special_pondering", "fun", 0.8),
    ("special_overdrive", "special_whisper", None),
    ("neutral", "happy", None),
    ("neutral", "special_overdrive", None),
])
def test_quiet(before, after, quiet):
    text = _answer("まず一つ。次の話。", _change("次の話", 100, after), pose=before)
    assert _parts(text)[1][3] == quiet


@pytest.mark.parametrize("response, start, tail", [
    ("一。二の話！三の話？四の話!五の話?六の話…七の話♪八の話", "八の話", "八の話"),
    ("「はい。」 次の話", "次の話", " 次の話"),
    ("（そうです！）』次の話", "次の話", "次の話"),
    ("題\n次の話", "次の話", "次の話"),
    ("まず。　 次の話", "次の話", "　 次の話"),
    ("まず。次の話をします", "  次の話  ", "次の話をします"),
    ("まず。ABC! の話", "ABC！", "ABC! の話"),                              # 記号は本文と同じ直し
    ("まず。つまり、みんなで覚えます", "つまり、みんなで学ぶ", "つまり、みんなで覚えます"),  # 始めの 8 文字
    ("まず。つぎは。次の話。間。次の話", "次の話", "次の話"),                    # 2 つあれば後ろ
    ("まず。ながい言葉の話です。間。ながい言葉の話だよ", "ながい言葉の話です", "ながい言葉の話です。間。ながい言葉の話だよ"),
])
def test_where_the_change_starts(response, start, tail):
    parts = _parts(_answer(response, _change(start)))
    assert len(parts) == 2 and parts[1][0] == tail
    assert parts[0][0] + parts[1][0] == tts._parse_voicepeak_json(_answer(response))[0]


@pytest.mark.parametrize("response, start", [
    ("まず、次の話をします", "次の話"),            # 読点の後は文の頭でない
    ("次の話をします。おわり", "次の話"),          # 本文の頭は切れ目にしない
    ("まず。次の話", "ちがう話"),
    ("まず。次の話", "次の話の続き"),              # 8 文字より短い start は、全部が同じでないといけない
    ("まず。つまり、みんな覚えます", "つまり、みんなで学ぶ"),  # 7 文字しか同じでない
    ("！？次の話", "次の話"),                      # 前の部分に、声になる字が無い
    ("まず。♪！", "♪"),                           # 後ろの部分に、声になる字が無い
])
def test_no_cut(response, start):
    assert len(_parts(_answer(response, _change(start)))) == 1


@pytest.mark.parametrize("change, speed, pose", [
    ({"speed": 100}, 100, "special_overdrive"),
    ({"pose": " Happy "}, 150, "happy"),
    ({"speed": "90", "pose": ""}, 90, "special_overdrive"),
    ({"speed": 49, "pose": "fun"}, 150, "fun"),
    ({"speed": 201, "pose": "fun"}, 150, "fun"),
    ({"speed": 50, "pose": 3}, 50, "special_overdrive"),
    ({"speed": "fast", "pose": ["x"]}, None, None),
    ({}, None, None),
    ({"speed": 150, "pose": "SPECIAL_OVERDRIVE"}, None, None),  # 前と同じなら、切れ目にしない
])
def test_unreadable_values_keep_the_previous_ones(change, speed, pose):
    parts = _parts(_answer("まず一つ。次の話。", {"start": "次の話", **change}))
    assert [(p[1], p[2]) for p in parts[1:]] == ([] if speed is None else [(speed, pose)])


def test_only_cuts_after_the_previous_one():
    text = _answer("まず。中の話。後の話。", _change("後の話", 100), _change("中の話", 90, "happy"))
    assert [p[0] for p in _parts(text)] == ["まず。中の話。", "後の話。"]


def test_no_more_than_two_cuts_and_skipped_entries_do_not_count():
    response = "一の話。二の話。三の話。四の話。"
    text = _answer(
        response, _change("無い話"), _change("二の話", 100), _change("三の話", 90), _change("四の話", 80),
    )
    assert [p[1] for p in _parts(text)] == [150, 100, 90]


@pytest.mark.parametrize("changes", [
    "null", "3", '"次の話"', "{}", "[]", "[null]", "[{}]", "[[]]", '["次の話"]', '[{"start": 3}]',
    '[{"start": null}]', '[{"start": ""}]', '[{"start": "   "}]', '[{"start": ["次の話"]}]', '[{"start": {"a": [1]}}]',
    '[{"start": "次の話", "speed": NaN, "pose": {"a": 1}}]', '[{"start": "次の話", "speed": 1e999}]',
    "[" * 40 + "]" * 40,
    "[" + ", ".join(['{"start": "無い話"}'] * 20000) + "]",
])
def test_broken_changes_never_raise(changes):
    text = '{"response": "まず。次の話。", "speed": 150, "pose": "happy", "changes": %s}' % changes
    assert [p[0] for p in _parts(text)] == ["まず。次の話。"]


def test_a_broken_entry_does_not_lose_the_others():
    text = _answer("まず。次の話。", None, {"start": 5}, _change("次の話"))
    assert len(_parts(text)) == 2


def test_say_lines_are_cut_too():
    text = _answer("SAY: まず。次の話。\nLOG: 画面用。", _change("次の話"))
    assert [p[0] for p in _parts(text)] == ["まず。", "次の話。"]


@pytest.mark.parametrize("response, start, before, after", [
    ("なるんです！……すみません", "すみません", "なるんです!", "……すみません"),
    ("なります……。けれど", "けれど", "なります……。", "けれど"),
    ("「です。」……はい", "はい", "「です。」", "……はい"),
    ("一行目\n……はい", "はい", "一行目\n", "……はい"),
    ("なるんです！ ……すみません", "すみません", "なるんです! ", "……すみません"),
    ("なるんです！　……すみません", "すみません", "なるんです!　", "……すみません"),
    ("「すごい！」 ……でも", "でも", "「すごい!」 ", "……でも"),
    ("そうですね……でも、違います", "でも、", "そうですね……", "でも、違います"),
])
def test_hesitation_goes_to_the_part_that_follows(response, start, before, after):
    """start の頭の「……」は、あってもなくても同じ所で切れる。"""
    for written in (start, "……" + start, " …" + start):
        assert [p[0] for p in _parts(_answer(response, _change(written)))] == [before, after]


def test_a_start_of_dots_only_is_ignored():
    assert len(_parts(_answer("なるんです！……すみません", _change("……")))) == 1


@pytest.mark.parametrize("response, starts, count", [
    ("まず、光るもとがあります。ところがですね、緑に変えているんです！……すみません、つい。灯りなんです。",
     ("ところがですね、", "……すみません、つい。"), 3),
    ("ふむ……。どちらが先ですのね……。ああ、わかりましたわ。灯台ですのよ。", ("ああ、わかりましたわ。",), 2),
    ("止まっているようですよねぇ。さあ、今日はゆっくり眠りましょう。", ("さあ、今日は",), 2),
    ("ここでは、使わないでください。……はい、ここまでにしますねぇ。", ("……はい、ここまでに",), 2),
    ("境目がわからなくなります……。けれど、いまこの話を聞いているのは、わたしです。", ("けれど、いまこの話を",), 2),
])
def test_sample_answers_are_cut_at_every_change(response, starts, count):
    text = _answer(
        response, *(_change(s, speed) for s, speed in zip(starts, (120, 90))), pose="special_pondering",
    )
    parts = _parts(text)
    assert len(parts) == count
    assert "".join(p[0] for p in parts) == tts._parse_voicepeak_json(_answer(response))[0]


# ─── irodori への依頼 ─────────────────────────────────────────────


def test_requests_for_one_change(tmp_path, studio):
    chunks = _call(_ONE, tmp_path)
    assert [(p["text"], p["duration_scale"], p["caption"]) for p in studio.payloads] == [
        ("これは熱い仕組みなんです!", 0.85, "声。 <special_overdrive>"),
        ("つまり、みんなで少しずつ覚えるんです。", 1.0, "声。 <neutral>"),
    ]
    assert [(p["v5"]["text"], p["v5"]["duration_scale"], p["v5"]["style"]) for p in studio.payloads] == [
        ("[excited]これは熱い仕組みなんです!", 0.95, "上品。熱く。"),
        ("[warm]つまり、みんなで少しずつ覚えるんです。", 1.0, "上品。"),
    ]
    assert chunks == [
        ("これは熱い仕組みなんです!", False, None),
        ("つまり、みんなで少しずつ覚えるんです。", True, tts.ChunkCue("neutral", 0.8)),
    ]
    assert tts.chunk_cue.get() is None


def test_requests_for_two_changes(tmp_path, studio):
    chunks = _call(_TWO, tmp_path, voice="sakura")
    assert [(p["text"], p["duration_scale"], p["caption"]) for p in studio.payloads] == [
        ("静かな話です。", 1.0, "声。 <neutral>"),
        ("ところが急に熱くなります!", 0.85, "声。 <special_overdrive>"),
        ("つまり、ゆっくりで大丈夫です。", round(100 / 90, 3), "声。 <neutral>"),
    ]
    assert [(c[1], c[2]) for c in chunks] == [
        (False, None), (False, tts.ChunkCue("special_overdrive", None)), (True, tts.ChunkCue("neutral", 0.8)),
    ]


def test_a_part_without_a_speed_uses_the_callers_speed(tmp_path, studio):
    _call(_answer("まず。次の話。", {"start": "次の話", "pose": "happy"}, speed=None), tmp_path, speed=80)
    assert [p["duration_scale"] for p in studio.payloads] == [1.25, 1.25]


def test_a_line_break_between_parts_is_not_sent(tmp_path, studio):
    chunks = _call(_answer("まず一つ。\n\n次の話。", _change("次の話")), tmp_path)
    assert [c[0] for c in chunks] == ["まず一つ。", "次の話。"]


def test_long_parts_are_split_and_only_the_first_piece_has_the_cue(tmp_path, studio):
    head, tail = "熱い話が続きます。" * 30, "落ち着いて言い直します。" * 20
    chunks = _call(_answer(head + tail, _change("落ち着いて言い直します")), tmp_path)
    # 「いちばん後ろの同じ所」なので、後ろの部分は最後の一文だけ
    assert [c[2] for c in chunks if c[2]] == [tts.ChunkCue("neutral", 0.8)] and chunks[-1][2] is not None

    studio.payloads.clear()
    tail = "つまり、こうです。" + "ゆっくり言い直します。" * 20
    chunks = _call(_answer(head + tail, _change("つまり、こうです")), tmp_path)
    heads, tails = tts._split_text_for_voicepeak(head), tts._split_text_for_voicepeak(tail)
    assert len(heads) > 1 and len(tails) > 1
    assert [c[0] for c in chunks] == heads + tails
    assert [c[1] for c in chunks] == [False] * (len(chunks) - 1) + [True]
    assert [i for i, c in enumerate(chunks) if c[2]] == [len(heads)]
    assert [p["duration_scale"] for p in studio.payloads] == [0.85] * len(heads) + [1.0] * len(tails)


def test_the_cue_is_cleared_when_the_receiver_raises(tmp_path, studio):
    def receive(url, chunk, last, speaker):
        if tts.chunk_cue.get():
            raise RuntimeError("受け手が壊れた")

    with pytest.raises(RuntimeError, match="受け手"):
        tts._call_irodori(_ONE, voice="mimi", output_dir=str(tmp_path), on_chunk_ready=receive)
    assert tts.chunk_cue.get() is None


def test_log_lines(tmp_path, studio, caplog):
    caplog.set_level(logging.INFO, logger="lab_lounge.tts")
    _call(_answer(_THREE_PARTS, _change("無い話"), _change("つまり、ゆっくり"), pose="special_overdrive"), tmp_path)
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith(("irodori チャンク分割", "irodori 話し方"))]
    assert lines[0] == (
        "irodori チャンク分割: speaker=mimi 2 個 (元 %d 文字) ds=0.850 pose=special_overdrive emoji='' v5_ds=0.95"
        % len(_THREE_PARTS)
    )
    assert lines[1] == (
        "irodori 話し方の切れ目: speaker=mimi 1 か所 speed=150→100 pose=special_overdrive→neutral 見つからなかった start=1"
    )
    caplog.clear()
    _call(_answer(_TALK, _change("無い話")), tmp_path)  # 1 つも見つからない
    assert [r.getMessage() for r in caplog.records if "切れ目" in r.getMessage()] == [
        "irodori 話し方の切れ目: speaker=mimi 0 か所 speed=150 pose=special_overdrive 見つからなかった start=1"
    ]
    caplog.clear()
    _call(_answer(_TALK), tmp_path)
    assert not [r for r in caplog.records if "切れ目" in r.getMessage()]


def test_failure_in_the_second_part(tmp_path, studio):
    studio.fail_at = 1
    got = []
    with pytest.raises(RuntimeError):
        tts._call_irodori(
            _ONE, voice="mimi", output_dir=str(tmp_path),
            on_chunk_ready=lambda url, chunk, last, speaker: got.append(last),
        )
    assert got == [False] and tts.chunk_cue.get() is None


# ─── 再生の側 ─────────────────────────────────────────────────────


def _play(monkeypatch, tasks):
    """再生の側に task を流し、立ち絵、間、声の順を返す。時計は、間と声 (1 秒) の分だけ進める。"""
    events, clock = [], [100.0]

    def sleep(seconds):
        events.append(("sleep", round(seconds, 2)))
        clock[0] += seconds

    def play(url):
        events.append(("play", url))
        clock[0] += 1.0

    def set_pose(slug, pose):
        events.append(("pose", slug, pose))
        clock[0] += 0.1

    monkeypatch.setattr(voice_notices, "_monotonic", lambda: clock[0])
    monkeypatch.setattr(run_loop, "time", SimpleNamespace(sleep=sleep, monotonic=time.monotonic))
    monkeypatch.setattr(run_loop, "threading", SimpleNamespace(
        **{**vars(threading), "Timer": lambda *args: SimpleNamespace(start=lambda: None)},
    ))
    q: queue.Queue = queue.Queue()
    for task in tasks:
        q.put(task)
    q.put(None)
    run_loop._run_playback_worker(
        q, publish_bubble_fn=lambda *args: None, play_audio_fn=play, cleanup_audio_fn=lambda url: None,
        set_pose_fn=set_pose, done_delay_seconds=0,
    )
    return [e for e in events if e != ("sleep", 0)]  # done の前の 0 秒は除く


def _task(url, pose=None, slug="mimi", last=False, **more):
    return {"url": url, "text": url, "is_last": last, "character": slug, "pose": pose, **more}


def test_face_then_quiet_then_voice(monkeypatch):
    assert _play(monkeypatch, [
        _task("a", "special_overdrive"), _task("b", "neutral", last=True, voice_change=True, quiet_sec=0.8),
    ]) == [
        ("pose", "mimi", "special_overdrive"), ("play", "a"),
        ("pose", "mimi", "neutral"), ("sleep", 0.7),  # 前の音の終わりから 0.8 秒 (立ち絵の 0.1 秒を含む)
        ("play", "b"),
    ]


def test_a_change_without_quiet(monkeypatch):
    assert _play(monkeypatch, [
        _task("a", "neutral"), _task("b", "special_overdrive", last=True, voice_change=True),
    ]) == [
        ("pose", "mimi", "neutral"), ("play", "a"), ("pose", "mimi", "special_overdrive"), ("play", "b"),
    ]


def test_without_a_change_the_order_is_as_before(monkeypatch):
    """知らせの間と、話す人が替わる間は、立ち絵より先。"""
    assert _play(monkeypatch, [
        _task("a", "happy"), _task("b", slug="sakura"), _task("c", "neutral", slug="octamaid", quiet_sec=0.8),
    ]) == [
        ("pose", "mimi", "happy"), ("play", "a"),
        ("sleep", 0.5), ("pose", "sakura", "neutral"), ("play", "b"),
        ("sleep", 0.8), ("pose", "octamaid", "neutral"), ("play", "c"),
    ]


# ─── 合成から再生まで ─────────────────────────────────────────────


@pytest.fixture
def stage(show, studio, monkeypatch):  # noqa: F811
    """run_loop を 1 ターン通す。合成は本物の irodori の経路。seen に、立ち絵、間、声の順を残す。"""
    seen: list = []
    # WHY 時計を止める: 間は「前の音の終わりから 0.8 秒に足りない分」なので、遅い機械では 0.7 秒などになる。
    monkeypatch.setattr(voice_notices, "_monotonic", lambda: 100.0)
    monkeypatch.setitem(tts._PROVIDERS, "irodori_vd", tts._call_irodori)
    monkeypatch.setattr(run_loop, "play_audio_file", lambda url: seen.append(("play", studio.texts.get(url, url))) or True)
    monkeypatch.setattr("lab_lounge.obs.set_pose", lambda slug, pose: seen.append(("pose", slug, pose)))
    monkeypatch.setattr(run_loop, "time", SimpleNamespace(
        sleep=lambda seconds: seen.append(("sleep", round(seconds, 1))), monotonic=time.monotonic,
    ))

    def say(text):
        monkeypatch.setattr(graph, "run_graph", lambda *a, **k: llm.LLMResult(text() if callable(text) else text,
                                                                           "m", 1, 1, 1, "stop"))

    return SimpleNamespace(show=show, seen=seen, say=say, studio=studio)


def _between(seen, first_play: str, second_play: str) -> list:
    return seen[seen.index(("play", first_play)) + 1: seen.index(("play", second_play))]


_HEAD, _TAIL = "これは熱い仕組みなんです!", "つまり、みんなで少しずつ覚えるんです。"


def test_the_speakers_turn(stage):
    stage.say(_ONE)
    stage.show.run("mimi")
    assert stage.seen[:2] == [("pose", "mimi", "special_overdrive"), ("play", _HEAD)]
    assert _between(stage.seen, _HEAD, _TAIL) == [("pose", "mimi", "neutral"), ("sleep", 0.8)]


def test_the_collaborators_answer(stage, monkeypatch):
    monkeypatch.setattr(collab, "_run_collaboration_agent", lambda **kwargs: _ONE)

    def think():
        stage.show.ask("chisame")
        return _answer("まとめます。", pose="neutral")

    stage.say(think)
    stage.show.run("mimi")
    assert _between(stage.seen, _HEAD, _TAIL) == [("pose", "chisame", "neutral"), ("sleep", 0.8)]


def test_a_notice_voice(studio, tmp_path):
    """知らせの声 (裏で作って列に入れる側) も、声と立ち絵が一緒に替わる。"""
    q: queue.Queue = queue.Queue()
    side = run_loop._SideVoice(q, output_dir=str(tmp_path / "out"), status_manager=None)
    voice_notices._speak(
        characters.get_character("mimi"),
        voice_notices._Script(voiced=_ONE, text=_TALK, pose="special_overdrive"),
        voice_notices.VoiceOutlet(output_dir=str(tmp_path / "out"), on_tts_chunk=side._enqueue),
        kind="notice", source="llm", quiet=None,
    )
    first, second = q.get_nowait(), q.get_nowait()
    assert (first["pose"], "voice_change" in first, "quiet_sec" in first) == (None, False, False)
    assert (second["pose"], second["voice_change"], second["quiet_sec"]) == ("neutral", True, 0.8)


@pytest.mark.parametrize("answer", [_ONE, _answer("これは長い話の一文です。" * 20, pose="special_overdrive")],
                         ids=["second-part", "second-chunk-without-changes"])
def test_a_voice_cut_by_a_failure(stage, answer):
    """2 つめの部分で落ちても、長い答えの 2 切れめで落ちるのと同じ扱い (聞こえた分だけ鳴らし、帯を出す)。"""
    stage.studio.fail_at = 1
    stage.say(answer)
    stage.show.run("mimi")
    played = [e for e in stage.seen if e[0] == "play"]
    assert len(played) == 1
    assert stage.show.bands() == {"voice_studio_missed": "mimi"}
    assert [speaker for speaker, _ in stage.show.done] == ["mimi"]


# ─── 応答の型 ─────────────────────────────────────────────────────


def _schema(monkeypatch, slug, prompt) -> str:
    monkeypatch.setattr(characters, "load_system_prompt", lambda config: prompt)
    return json.dumps(graph._get_character_response_schema.__wrapped__(slug).model_json_schema(), ensure_ascii=False)


def test_schema_without_changes_in_the_persona(monkeypatch):
    assert _schema(monkeypatch, "mimi", '"pose" : "<neutral>"') == json.dumps({
        "properties": {
            "response": {"description": "ユーザーへの応答テキスト", "title": "Response", "type": "string"},
            "speed": {"default": 100, "description": "発話速度", "maximum": 200, "minimum": 50, "title": "Speed",
                      "type": "integer"},
            "pose": {"default": "neutral", "description": "OBS 立ち絵 pose", "title": "Pose", "type": "string"},
        },
        "required": ["response"], "title": "MimiResponse", "type": "object",
    }, ensure_ascii=False)


def test_schema_with_changes_in_the_persona(monkeypatch):
    without = json.loads(_schema(monkeypatch, "mimi", '"pose"'))
    schema = json.loads(_schema(monkeypatch, "mimi", '"pose" "changes"'))
    changes = schema["properties"].pop("changes")
    nested = schema.pop("$defs")["MimiChange"]["properties"]
    assert schema == without
    assert changes["type"] == "array" and set(nested) == {"start", "speed", "pose"}
    assert (nested["speed"]["minimum"], nested["speed"]["maximum"]) == tts.SPEED_RANGE


def test_the_typed_answer_is_readable(monkeypatch):
    """型を通った答えは、欄が欠けていても、範囲の外でも断らず、欠けた値は前の値のままになる。"""
    monkeypatch.setattr(characters, "load_system_prompt", lambda config: '"pose" "changes"')
    schema = graph._get_character_response_schema.__wrapped__("mimi")
    assert schema(response="x").changes == []
    answer = schema(response="まず。次の話。", speed=150, pose="happy", changes=[{"start": "次の話", "speed": 100}])
    assert [(p.speed, p.pose) for p in tts._voice_parts(answer.model_dump_json())] == [(150, "happy"), (100, "happy")]
    schema(response="x", changes=[{"speed": 999}])
    # speed を書かなければ、型が数を足さない (前の速さのまま読む)
    answer = schema(response="まず。次の話。", speed=150, pose="happy", changes=[{"start": "次の話", "pose": "fun"}])
    assert [p.speed for p in tts._voice_parts(answer.model_dump_json())] == [150, 150]
