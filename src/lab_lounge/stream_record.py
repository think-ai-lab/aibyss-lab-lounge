"""
stream_record.py — 配信 1 回の記録を、時刻順の 1 枚にまとめる道具

責務:
  - 配信者の発話を L2 の実行ログから、キャラの返事を C2 から集め、時刻順に並べた Markdown を 1 枚書く
  - 配信の途中で L2 を起動し直していても、その日の分を全部つなぐ

本番の経路からは呼ばれない。読むだけで、ログも C2 も変えない。LLM は呼ばないので、課金はない。

【WHY 2 つの記録を合わせるか】
  - 名前を呼ばなかった発話は、C2 へ送らない。全文が残るのは L2 の実行ログだけ（「BG buffer 蓄積」の行）
  - 実際に鳴らした返事は、C2 が鳴らした順に持っている（bubble.update の speaking）。実行ログにも LLM の答えは残るが、
    途中でやめた分も混ざるので、見ている人に聞こえた言葉とは限らない
  片方だけだと、あとで「さっきの数字」や「だれが何と言ったか」を引けない。
  抜けがあると分かったとき（聞き方のモード、C2 に届かなかった声）は、画面と 1 枚の両方に書く。抜けを知らずに、
  「あのとき何も話していない」と読まれないように。

【使い方】配信のあと、C2 を止める前に
  uv run --frozen --all-extras python -m lab_lounge.stream_record                    # いちばん新しいログの日
  uv run --frozen --all-extras python -m lab_lounge.stream_record --day 2027-01-05
  uv run --frozen --all-extras python -m lab_lounge.stream_record <ログ> [<ログ> …]   # 使うログを選ぶ

  1 日は、朝 5 時で区切る（日付をまたぐ配信を、1 枚に収めるため）。
  C2 の接続先（L2_C2_URL）とログの場所（L2_LOG_DIR）は、--profile の env から読む（既定は prod）。

【出力】logs/records/stream_YYYYMMDD.md（gitignore 済み）
  L2 が聞き取った発話の全文が入る。配信の前後の、配信の外の話も入る。公開の場所や、ほかの人が見る場所へ
  置かないこと。画面には、件数と時刻だけを出す。

【終了コード】
  0: 書いた / 1: 失敗 / 2: 断った（ログが無い、同じ名前の記録がある）/ 3: C2 が答えない / 64: コマンドラインの誤り
"""

from __future__ import annotations

import argparse
import ast
import os
import re
from dataclasses import dataclass, field, replace
from datetime import date, datetime, time, timedelta
from pathlib import Path

import httpx

from . import log_setup
from .characters import get_character
from .spend import EXIT_OK, EXIT_USAGE, emit, run_tool

EXIT_REFUSED = 2
EXIT_MISSING_SERVICE = 3  # preflight の EXIT_MISSING_SERVICE と同じ値

_REPO_ROOT = Path(__file__).resolve().parents[2]
_OUT_DIR = _REPO_ROOT / "logs" / "records"

# 1 日の区切り。配信は日付をまたぐことがあるので、0 時では切らない。
_DAY_STARTS_AT = time(5)
_C2_TIMEOUT_SEC = 30.0

# log_setup が付ける名前と、行の形。
_LOG_NAME = re.compile(r"run_loop_(\d{8}_\d{6})\.log")
_LOG_LINE = re.compile(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d),\d{3} \S+ +\S+: (.*)")
# 読む行は 3 種類。文面は run_loop.py と wake_word.py（常時文字起こしの 2 つのモード）が書いている。
_SESSION = re.compile(r"run_loop セッション開始: stream_id=(\S+) session_id=\S+")
_SEGMENT = re.compile(r"(BG buffer |バッファ)蓄積: (.+) \(segments=\d+ chars=\d+\)")
# 声を、鳴らす列へ入れた。1 つめは答えの声、2 つめは裏で作る声（声の不調の知らせと、復旧の声）。
# len=0 は、言葉を画面に出さない声（つなぎの言葉）で、C2 には残らないので数えない
_QUEUED = re.compile(
    r"TTS チャンク再生キュー投入 \[character=\S+\]: .+ \(chunk \d+, is_last=\w+, len=[1-9]\d*\)"
    r"|.+を再生キューに投入 \[character=\S+\]: is_last=\w+"
)


@dataclass(frozen=True)
class Line:
    """1 つの発話か、返事の 1 切れ（長い返事は、いくつかに分けて鳴らしている）。

    Attributes:
        at:      時刻（この PC の時刻）。発話は文字になった時、返事は鳴らし始めた時
        speaker: 話した人の slug
        text:    言葉
        turn:    返事が属するターンの番号（trace_id）。発話は空
    """

    at: datetime
    speaker: str
    text: str
    turn: str = ""


@dataclass
class Session:
    """L2 の起動 1 回分。

    Attributes:
        log:       実行ログ
        stream_id: C2 の記録の番号（L2 の起動のたびに新しくなる）
        started:   起動した時刻
        spoken:    配信者の発話
        half_deaf: 聞き方が continuous の回（キャラが考えている間と話している間は、録っていない）
        queued:    鳴らす列へ入れた声の数（実行ログから）
        voices:    実際に鳴らした声（C2 から）。止まらずに届いていれば、queued と同じ数になる
    """

    log: Path
    stream_id: str
    started: datetime
    spoken: list[Line] = field(default_factory=list)
    half_deaf: bool = False
    queued: int = 0
    voices: list[Line] = field(default_factory=list)


# ─── 実行ログ ────────────────────────────────────────────────────


def _stream_day(at: datetime) -> date:
    """配信の日付。朝 5 時より前は、前の日に数える。"""
    return at.date() if at.time() >= _DAY_STARTS_AT else at.date() - timedelta(days=1)


def find_logs(log_dir: Path, day: date | None) -> list[Path]:
    """day の日の実行ログを、古い順に返す。day が None なら、いちばん新しいログの日にする。"""
    found = []
    for path in log_dir.glob("run_loop_*.log"):
        if name := _LOG_NAME.fullmatch(path.name):
            found.append((_stream_day(datetime.strptime(name[1], "%Y%m%d_%H%M%S")), path.name, path))
    if not found:
        return []
    wanted = day or max(found)[0]
    return [path for log_day, _, path in sorted(found) if log_day == wanted]


def read_log(path: Path) -> Session | None:
    """実行ログ 1 つから、C2 の記録の番号、配信者の発話、鳴らした声の数を取り出す。

    番号が無い（起動の途中で止まった）ログは None。
    """
    session = None
    # errors="replace": 強制終了で行の途中が欠けていても、残りを読む
    with open(path, encoding="utf-8", errors="replace") as file:
        for raw in file:
            line = _LOG_LINE.fullmatch(raw.rstrip("\r\n"))
            if line is None:
                continue  # 例外の記録など、2 行目から後
            at, message = datetime.strptime(line[1], "%Y-%m-%d %H:%M:%S"), line[2]
            if started := _SESSION.fullmatch(message):
                session = Session(path, started[1], at)
            elif session is None:
                continue
            elif segment := _SEGMENT.fullmatch(message):
                session.half_deaf = segment[1] == "バッファ"
                # ログには repr の形（引用符つき、改行は \n）で残っている
                session.spoken.append(Line(at, "ruka", ast.literal_eval(segment[2])))
            elif _QUEUED.fullmatch(message):
                session.queued += 1
    return session


# ─── C2 ──────────────────────────────────────────────────────────


def fetch_voices(client: httpx.Client, stream_id: str) -> list[Line]:
    """stream_id の記録から、キャラが実際に鳴らした声の言葉を、鳴らした順に取り出す。

    Raises:
        httpx.HTTPError: C2 が答えない
    """
    answer = client.get("/timeline", params={"stream_id": stream_id, "types": "bubble.update"})
    answer.raise_for_status()
    voices = []
    for event in answer.json()["events"]:
        payload = event["payload"]
        if payload.get("step") == "speaking" and payload.get("text"):
            # C2 の時刻は UTC。実行ログにそろえて、この PC の時刻にする
            at = datetime.fromisoformat(event["ts"]).astimezone().replace(tzinfo=None)
            voices.append(Line(at, payload["character"], payload["text"], event["trace_id"]))
    return voices


# ─── 1 枚にする ──────────────────────────────────────────────────


def _replies(voices: list[Line]) -> list[Line]:
    """分けて鳴らした返事を、1 つにつなぐ（同じターンの、同じ人の続きだけ）。時刻は、最初の 1 切れのもの。"""
    replies: list[Line] = []
    for voice in voices:
        last = replies[-1] if replies else None
        if last is not None and (last.speaker, last.turn) == (voice.speaker, voice.turn):
            replies[-1] = replace(last, text=last.text + voice.text)
        else:
            replies.append(voice)
    return replies


def _gaps(session: Session) -> list[str]:
    """この起動の記録で、抜けていると分かっているもの。"""
    gaps = []
    if session.half_deaf:
        gaps.append("聞き方が continuous の回です。キャラが考えている間と話している間の発話は、録っていないので入っていません"
                    "（bg-continuous なら入ります）")
    if session.queued and not session.spoken:
        gaps.append("発話が 1 つも残っていません。残るのは、聞き方が bg-continuous か continuous の回だけです")
    lost = session.queued - len(session.voices)
    if lost > 0 and session.voices:
        gaps.append(f"鳴らすはずだった声のうち {lost} 切れが、C2 にありません（Redis か C2 が止まっていた間か、鳴らす前にやめた分）")
    elif lost > 0:
        gaps.append("返事が C2 にありません。この回の C2 とちがう所を見ていないか、確かめてください（dev の回は --profile dev）")
    return gaps


def _name(slug: str) -> str:
    """記録に出す名前。キャラは呼びかけに使う名前（「ミミ様」など）。知らない slug は、そのまま。"""
    try:
        character = get_character(slug)
    except KeyError:
        return slug
    return character.wake_word or character.nickname or character.display_name


def render(day: date, sessions: list[Session]) -> str:
    """記録の本文を組み立てる。"""
    parts = [
        f"# 配信の記録 {day}",
        "",
        "- L2 が聞き取った発話の全文が入っている（配信の外の話も）。公開の場所や、ほかの人が見る場所へ置かない",
        "- 発話は L2 の実行ログ、返事は C2（実際に鳴らした言葉）から。文字起こしの聞きちがいは、そのまま残っている",
        "- つなぎの言葉と、挙手の一声は入っていない",
        "- 引き継ぎノートの「回と記録の対応」に写す行: "
        f"`{day} stream_id={', '.join(session.stream_id for session in sessions)}`",
    ]
    for number, session in enumerate(sessions, 1):
        parts += ["", f"## 起動 {number} 回目 {session.started:%Y-%m-%d %H:%M:%S}〜（{session.log.name}）", ""]
        for gap in _gaps(session):
            parts += [f"> [注] {gap}", ""]
        # 並べ替えは安定なので、同じ時刻なら発話が先になる
        for line in sorted(session.spoken + _replies(session.voices), key=lambda line: line.at):
            parts.append(f"- {line.at:%H:%M:%S} {_name(line.speaker)}: {' '.join(line.text.split())}")
    return "\n".join(parts) + "\n"


def _until(session: Session) -> str:
    """画面に出す、この起動の最後の時刻。何も話していなければ、起動した時刻。"""
    return f"{max((line.at for line in session.spoken + session.voices), default=session.started):%H:%M}"


def make_record(logs: list[Path], *, day: date | None, c2_url: str, out_dir: Path, force: bool) -> int:
    """記録を 1 枚書いて、終了コードを返す。画面には、件数と時刻だけを出す。"""
    sessions = []
    for path in logs:
        if (session := read_log(path)) is None:
            emit(f"[注] {path.name} は飛ばします（起動の途中で止まったログです）")
        else:
            sessions.append(session)
    if not sessions:
        emit("[断りました] 使える実行ログがありません（run_loop_*.log）。場所と日付（--day）を確かめてください")
        return EXIT_REFUSED
    sessions.sort(key=lambda session: session.started)

    day = day or _stream_day(sessions[0].started)
    path = out_dir / f"stream_{day:%Y%m%d}.md"
    if path.exists() and not force:
        emit(f"[断りました] {path} は、もうあります。作り直すときは --force を付けてください（手で直した分は消えます）")
        return EXIT_REFUSED

    # trust_env=False: プロキシの設定があっても、手元の C2 へ直接つなぐ
    with httpx.Client(base_url=c2_url, timeout=_C2_TIMEOUT_SEC, trust_env=False) as client:
        for session in sessions:
            try:
                session.voices = fetch_voices(client, session.stream_id)
            except httpx.HTTPError as exc:
                emit(f"[前提サービスなし] C2 が答えません（{type(exc).__name__}）。"
                     "C2 を起動してから、もう一度流してください。何も書いていません")
                return EXIT_MISSING_SERVICE

    path.parent.mkdir(parents=True, exist_ok=True)
    # errors: 文字起こしに壊れた文字が 1 つ混ざっただけで、1 枚全部が書けなくなるのを防ぐ
    path.write_text(render(day, sessions), encoding="utf-8", errors="backslashreplace", newline="\n")
    emit(f"{day} の記録を書きました: {path}")
    for number, session in enumerate(sessions, 1):
        emit(f"  起動 {number} 回目 {session.started:%H:%M}〜{_until(session)}: 発話 {len(session.spoken)}、"
             f"返事 {len(_replies(session.voices))}（{session.log.name}）")
        for gap in _gaps(session):
            emit(f"    [注] {gap}")
    emit("発話の全文が入っています（配信の外の話も）。公開の場所や、ほかの人が見る場所へ置かないでください")
    return EXIT_OK


# ─── コマンドライン ──────────────────────────────────────────────


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m lab_lounge.stream_record", description="配信 1 回の記録を、時刻順の 1 枚にまとめる",
    )
    parser.add_argument("logs", nargs="*", type=Path, help="使う実行ログ（省略すると、--day の日のログ全部）")
    parser.add_argument("--day", type=date.fromisoformat, help="配信の日付 YYYY-MM-DD（省略すると、いちばん新しいログの日）")
    parser.add_argument("--profile", choices=("dev", "prod"), default="prod", help="C2 の接続先を読む env（既定 prod）")
    parser.add_argument("--force", action="store_true", help="同じ日の記録があっても、作り直す")
    return parser


def main(argv: list[str] | None = None) -> int:
    """``python -m lab_lounge.stream_record``。"""
    try:
        args = build_parser().parse_args(argv)
    except SystemExit as exc:
        return EXIT_OK if exc.code == 0 else EXIT_USAGE
    if missing := [path for path in args.logs if not path.is_file()]:
        emit(f"ログがありません: {', '.join(path.name for path in missing)}")
        return EXIT_USAGE
    from .preflight import prepare_env

    prepare_env(args.profile, _REPO_ROOT)
    # 相対の場所は、run スクリプトと同じくリポジトリから数える
    logs = args.logs or find_logs(_REPO_ROOT / log_setup._get_log_dir(), args.day)
    return make_record(
        logs, day=args.day, c2_url=os.environ.get("L2_C2_URL", "http://127.0.0.1:8100"), out_dir=_OUT_DIR, force=args.force,
    )


if __name__ == "__main__":
    run_tool(main, name="stream_record")
