"""
test_stream_record.py — 配信 1 回の記録をまとめる道具 (stream_record) のテスト

ログの行は、本物の書式 (log_setup の形と、wake_word.py / run_loop.py の文面) から作る。C2 は、本物の組み立て関数が作った
イベントを返す偽物にする。書式やイベントの形が変わったときに、道具だけが黙って何も拾わなくなるのを防ぐ。
会話は、すべて作った文。
"""

import inspect
import json
import logging
import re
import threading
from datetime import date, datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest

from lab_lounge import log_setup, run_loop, stream_record, wake_word
from lab_lounge.events import build_bubble_update

_HEARD = "BG buffer 蓄積: %r (segments=%d chars=%d)"
_HEARD_IDLE = "バッファ蓄積: %r (segments=%d chars=%d)"  # 聞き方が continuous のとき
_STARTED = "run_loop セッション開始: stream_id=%s session_id=%s"
_QUEUED = "TTS チャンク再生キュー投入 [character=%s]: %s (chunk %d, is_last=%s, len=%d)"
_QUEUED_NOTICE = "%sを再生キューに投入 [character=%s]: is_last=%s"  # 裏で作る声 (声の不調の知らせ、復旧の声)
_DAY = date(2027, 1, 5)


def _log(folder, name: str, *lines) -> None:
    """(時刻, 文面, 引数…) の行から、本物と同じ書式の実行ログを作る。"""
    formatter = logging.Formatter(log_setup._LOG_FORMAT)
    text = []
    for at, message, *args in lines:
        record = logging.LogRecord("lab_lounge.x", logging.INFO, "", 0, message, tuple(args), None)
        record.created = datetime.fromisoformat(at).timestamp()
        text.append(formatter.format(record) + "\n")
    (folder / f"run_loop_{name}.log").write_text("".join(text), encoding="utf-8")


def _spoke(stream: str, at: str, character: str, text: str, turn: str, step: str = "speaking") -> dict:
    """C2 が返す、吹き出しのイベント 1 つ。at はこの PC の時刻で書く (C2 には UTC で入る)。"""
    event = build_bubble_update(
        character=character, step=step, text=text, stream_id=stream, session_id="s", trace_id=turn,
    )
    return {**event, "ts": datetime.fromisoformat(at).astimezone().isoformat(), "stream_idx": 0}


@pytest.fixture
def c2():
    """偽の C2。c2.events に入れたイベントを、stream_id と types で絞って返す。"""
    state = SimpleNamespace(events=[])

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            asked = parse_qs(urlsplit(self.path).query)
            events = [e for e in state.events if [e["stream_id"]] == asked["stream_id"] and [e["type"]] == asked["types"]]
            body = json.dumps({"events": events, "total": len(events)}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    state.url = f"http://127.0.0.1:{server.server_address[1]}"
    yield state
    server.shutdown()
    server.server_close()


def _make(tmp_path, c2, **options) -> int:
    logs = stream_record.find_logs(tmp_path, options.get("day"))
    return stream_record.make_record(
        logs, **{"day": None, "c2_url": c2.url, "out_dir": tmp_path / "records", "force": False, **options},
    )


def _page(folder) -> str:
    return (folder / "records" / "stream_20270105.md").read_text(encoding="utf-8")


@pytest.fixture
def evening(tmp_path, c2):
    """途中で 1 回起動し直し、日付をまたいで終わった配信。"""
    _log(
        tmp_path, "20270105_203000",
        ("2027-01-05 20:30:05", _STARTED, "stream-a", "s"),
        ("2027-01-05 20:31:00", _HEARD, "この「1234」って数字、\n意味深ですね", 1, 20),
        ("2027-01-05 20:31:00", "BG 名前ゲート: キャラクター名未検出。蓄積のみ: %r", "この「1234」って数字、\n意味深ですね"),
        ("2027-01-05 20:32:00", _HEARD, "ミミ様、it's どう思います？", 2, 40),
        ("2027-01-05 20:32:09", _QUEUED, "mimi", "a.wav", 1, False, 7),
        ("2027-01-05 20:32:10", _QUEUED, "mimi", "b.wav", 2, False, 13),
        ("2027-01-05 20:32:22", _QUEUED, "chisame", "bridge_00.wav", 3, False, 0),  # つなぎの言葉。C2 には残らない
        ("2027-01-05 20:32:29", _QUEUED, "chisame", "c.wav", 4, True, 6),
        ("2027-01-05 20:33:00", _HEARD, "なるほど", 1, 4),
        ("2027-01-05 20:33:09", _QUEUED, "chisame", "d.wav", 1, True, 4),
    )
    _log(
        tmp_path, "20270105_235900",
        ("2027-01-05 23:59:05", _STARTED, "stream-b", "s"),
        ("2027-01-06 00:10:00", _HEARD, "今日はここまで", 1, 7),
        ("2027-01-06 00:10:04", _QUEUED, "octamaid", "e.wav", 1, True, 9),
    )
    c2.events = [
        _spoke("stream-a", "2027-01-05T20:32:05", "mimi", "", "t1", step="thinking"),
        _spoke("stream-a", "2027-01-05T20:32:10", "mimi", "暗号ですわね。", "t1"),
        _spoke("stream-a", "2027-01-05T20:32:20", "mimi", "ちさめさんに聞きましょう。", "t1"),
        _spoke("stream-a", "2027-01-05T20:32:30", "chisame", "日付かも。", "t1"),
        _spoke("stream-a", "2027-01-05T20:33:10", "chisame", "次いこ。", "t2"),
        _spoke("stream-b", "2027-01-06T00:10:05", "octamaid", "お疲れさまでした。", "t3"),
        _spoke("other-day", "2027-01-05T21:00:00", "mimi", "別の回の言葉", "t9"),
    ]
    return tmp_path


def test_one_page_in_order(evening, c2):
    """発話と返事が時刻順に並ぶ。分けて鳴らした返事は 1 行にまとまり、起動し直した後の分も、日付をまたいだ分も入る。"""
    assert _make(evening, c2) == stream_record.EXIT_OK
    page = _page(evening)
    assert "`2027-01-05 stream_id=stream-a, stream-b`" in page and "[注]" not in page
    first, second = re.split(r"^## 起動 \d 回目 ", page, flags=re.M)[1:]
    assert first.splitlines()[0] == "2027-01-05 20:30:05〜（run_loop_20270105_203000.log）"
    assert [line for line in first.splitlines() if line.startswith("- ")] == [
        "- 20:31:00 ルカ: この「1234」って数字、 意味深ですね",
        "- 20:32:00 ルカ: ミミ様、it's どう思います？",
        "- 20:32:10 ミミ様: 暗号ですわね。ちさめさんに聞きましょう。",
        "- 20:32:30 ちさめさん: 日付かも。",
        "- 20:33:00 ルカ: なるほど",
        "- 20:33:10 ちさめさん: 次いこ。",
    ]
    assert [line for line in second.splitlines() if line.startswith("- ")] == [
        "- 00:10:00 ルカ: 今日はここまで", "- 00:10:05 オクタメイド: お疲れさまでした。",
    ]


def test_chosen_logs_may_come_in_any_order(evening, c2):
    logs = stream_record.find_logs(evening, _DAY)
    code = stream_record.make_record(logs[::-1], day=None, c2_url=c2.url, out_dir=evening / "records", force=False)
    assert code == stream_record.EXIT_OK
    assert "stream_id=stream-a, stream-b" in _page(evening)


def test_the_screen_shows_only_counts(evening, c2, capsys):
    """画面は配信に映ることがあるので、発話も返事も出さない。"""
    _make(evening, c2)
    shown = capsys.readouterr().out
    assert "20:30〜20:33: 発話 3、返事 3" in shown and "23:59〜00:10: 発話 1、返事 1" in shown and "[注]" not in shown
    for words in ("1234", "なるほど", "暗号", "日付かも", "お疲れさま"):
        assert words not in shown


def test_an_existing_page_is_kept(evening, c2):
    """前に作った 1 枚は、手で直してあるかもしれないので、頼まれない限り上書きしない。"""
    page = evening / "records" / "stream_20270105.md"
    page.parent.mkdir()
    page.write_text("手で直した記録", encoding="utf-8")
    assert _make(evening, c2) == stream_record.EXIT_REFUSED
    assert page.read_text(encoding="utf-8") == "手で直した記録"
    assert _make(evening, c2, force=True) == stream_record.EXIT_OK
    assert "手で直した記録" not in page.read_text(encoding="utf-8")


def test_nothing_is_written_while_c2_is_down(evening, c2, capsys):
    """返事の抜けた 1 枚を、気づかずに使わないようにする。"""
    assert _make(evening, c2, c2_url="http://127.0.0.1:9") == stream_record.EXIT_MISSING_SERVICE
    assert not (evening / "records").exists() and "C2 を起動してから" in capsys.readouterr().out


def test_replies_missing_from_c2_are_told(evening, c2, capsys):
    """本番の C2 に無い (dev の回だったなど) ときは、書いたうえで、そのことを知らせる。"""
    c2.events = []
    assert _make(evening, c2) == stream_record.EXIT_OK
    assert capsys.readouterr().out.count("返事が C2 にありません") == _page(evening).count("返事が C2 にありません") == 2


def test_a_reply_that_did_not_reach_c2_is_told(evening, c2, capsys):
    """途中で Redis や C2 が止まっていた分は、残りがそろって見えるので、気づきにくい。鳴らした数と比べる。"""
    del c2.events[3]
    assert _make(evening, c2) == stream_record.EXIT_OK
    shown, page = capsys.readouterr().out, _page(evening)
    assert shown.count("[注]") == page.count("[注]") == 1
    assert "うち 1 切れが、C2 にありません" in shown and "うち 1 切れが、C2 にありません" in page


@pytest.mark.parametrize("arrived,notes", [(["mimi", "octamaid"], 0), (["octamaid"], 1), (["mimi"], 1)])
def test_voices_made_in_the_background_are_counted_too(tmp_path, c2, capsys, arrived, notes):
    """不調の知らせや復旧の声も C2 に残る。数えないと、届かなかった返事の分を打ち消して、抜けに気づけない。"""
    _log(
        tmp_path, "20270105_200000", ("2027-01-05 20:00:00", _STARTED, "stream-a", "s"),
        ("2027-01-05 20:01:00", _HEARD, "おはよう", 1, 4),
        ("2027-01-05 20:01:01", _QUEUED_NOTICE, "復旧の声", "octamaid", True),
        ("2027-01-05 20:01:02", _QUEUED, "mimi", "a.wav", 1, True, 7),
    )
    c2.events = [_spoke("stream-a", "2027-01-05T20:01:03", slug, "おはようございます。", slug) for slug in arrived]
    assert _make(tmp_path, c2) == stream_record.EXIT_OK
    assert capsys.readouterr().out.count("うち 1 切れが、C2 にありません") == notes


@pytest.mark.parametrize("heard,note", [
    ([("2027-01-05 20:01:00", _HEARD_IDLE, "おはよう", 1, 4)], "聞き方が continuous の回です"),
    ([], "発話が 1 つも残っていません"),
])
def test_words_that_were_not_kept_are_told(tmp_path, c2, capsys, heard, note):
    """聞き方によっては、発話の一部か全部が残らない。残っていないことを「話していない」と読まれないようにする。"""
    _log(
        tmp_path, "20270105_200000", ("2027-01-05 20:00:00", _STARTED, "stream-a", "s"), *heard,
        ("2027-01-05 20:02:00", _QUEUED, "mimi", "a.wav", 1, True, 7),
    )
    c2.events = [_spoke("stream-a", "2027-01-05T20:02:01", "mimi", "暗号ですわね。", "t1")]
    assert _make(tmp_path, c2) == stream_record.EXIT_OK
    shown, page = capsys.readouterr().out, _page(tmp_path)
    assert note in shown and note in page and shown.count("[注]") == page.count("[注]") == 1


def test_a_broken_letter_does_not_lose_the_page(tmp_path, c2):
    _log(
        tmp_path, "20270105_200000", ("2027-01-05 20:00:00", _STARTED, "stream-a", "s"),
        ("2027-01-05 20:01:00", _HEARD, "これは\udc80です", 1, 6),
    )
    assert _make(tmp_path, c2) == stream_record.EXIT_OK
    assert "ルカ: これは\\udc80です" in _page(tmp_path)


def test_the_day_starts_at_five(tmp_path):
    names = ("20270105_045900", "20270105_050000", "20270106_045959", "20270106_050000")
    for name in names:
        _log(tmp_path, name)
    (tmp_path / "run_loop_rehearsal.log").write_text("", encoding="utf-8")  # 日時の無い名前は、数えない
    assert [path.name[9:24] for path in stream_record.find_logs(tmp_path, _DAY)] == ["20270105_050000", "20270106_045959"]
    assert [path.name[9:24] for path in stream_record.find_logs(tmp_path, None)] == ["20270106_050000"]


def test_a_log_that_stopped_early_is_skipped(tmp_path, c2, capsys):
    _log(tmp_path, "20270105_200000", ("2027-01-05 20:00:00", "起動しています"))
    assert _make(tmp_path, c2) == stream_record.EXIT_REFUSED
    shown = capsys.readouterr().out
    assert "run_loop_20270105_200000.log は飛ばします" in shown and "使える実行ログがありません" in shown


def test_reads_what_the_listeners_and_the_loop_write():
    """読む行の文面が、書く側と合っているか。書く側を変えたら、ここで気づく。"""
    heard = re.findall(r'"((?:BG buffer |バッファ)蓄積: [^"]*)"', inspect.getsource(wake_word))
    assert sorted(heard) == sorted([_HEARD, _HEARD_IDLE])
    for message in heard:
        assert stream_record._SEGMENT.fullmatch(message % ("a (segments=1 chars=2) b", 3, 40))[2] == "'a (segments=1 chars=2) b'"
    assert _STARTED in inspect.getsource(run_loop) and _QUEUED in inspect.getsource(run_loop)
    assert stream_record._SESSION.fullmatch(_STARTED % ("stream-a", "s"))[1] == "stream-a"
    assert stream_record._QUEUED.fullmatch(_QUEUED % ("mimi", "a.wav", 12, True, 30))
    assert not stream_record._QUEUED.fullmatch(_QUEUED % ("mimi", "a.wav", 12, True, 0))
    assert _QUEUED_NOTICE in inspect.getsource(run_loop)
    assert stream_record._QUEUED.fullmatch(_QUEUED_NOTICE % ("答えを待つ間の知らせ", "octamaid", False))


def test_unknown_log_is_a_usage_error(tmp_path, capsys):
    assert stream_record.main([str(tmp_path / "run_loop_no.log")]) == stream_record.EXIT_USAGE
    assert "run_loop_no.log" in capsys.readouterr().out
