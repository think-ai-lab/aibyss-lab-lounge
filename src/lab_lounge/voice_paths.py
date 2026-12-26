"""
voice_paths.py — 声の道の状態と見張り（壊れたか、だれの声だけか、直ったか）

声を作る道は 2 つある。
  - studio（スタジオのマイク）        : provider "irodori_vd"。4 人分の声
  - sender（オクタメイドの送り出し）  : provider "voicevox"
ほかの provider（VOICEPEAK、edge_tts）は見張らない（今までどおり、失敗は tts_error に数える）。

責務:
  - 合成 1 回ごとの成功と失敗を受け取り、「道の不調」か「一人の声だけの不調」かを 1 か所で決める
  - 決めたとおりに、帯（system.degraded の voice_studio_down / voice_sender_down / voice_studio_missed）を出し入れする
  - 不調について話している間は、途中で直っても、その帯を残す（画面と、聞こえてくる話を食い違わせないため）
  - 不調をすでに声で知らせたか、復旧の声を鳴らしたかを、単位ごとの帳簿に持つ（同じ知らせを繰り返さないため）
  - 道のサーバが応答しているかを見守り、応答があるのに不調の間は、短い文の試し合成で直ったかを確かめる
声で知らせること自体は、ここではしない（知らせる側が、ここの判定を読んで使う）。

言葉:
  - 声のキー: キャラの slug（"mimi" など）。合成の話し手（speaker）と同じ
  - 単位:     帳簿の単位。"studio"、"sender"、一人ずつの声（"voice:mimi" など。studio の人だけ）
  - 印:       その人の声の失敗を数えてから、まだその人の声が作れていない、という印
  - ターンの番号: run_loop がターンの頭で begin_turn() を呼んで進める通し番号。
    graph.begin_turn_stats（1 ターンの LLM や道具の回数の集計を置く関数）とは別のもの

使い方::

    voice_paths.begin_turn(trace_id)              # ターンの頭で（失敗したターンも進める）
    try:
        tts.synthesize(text, provider=..., voice=..., speaker=slug, kind="main")
    except Exception as exc:
        failure = voice_paths.failure_of(exc)     # この失敗の判定。見張らない声なら None

失敗の判定（studio で、数えた失敗だけ。上から順に見て、最初に当たったもの）:
  1. 接続の失敗（サーバに届かない、時間切れ、応答の途中で切れた）        → 道の不調
  2. ほかに印の付いた人がいる                                            → 道の不調
  3. 本人に印があり、付けてから studio のだれの声も作れていない          → 道の不調
  4. どれでもない                                                        → その人だけの不調
sender の失敗は、すべて道の不調。

数え方:
  - （ターンの番号、声のキー）の組で束ねる。同じターンのフィラーと本編が続けて失敗しても 1 回
  - 「数えた」は、その人の声が作れたときと、道が回復したとき（その道の全員の分）に外す。同じターンの
    「失敗 → 作れた → 失敗」で、最後の失敗の帯が出るように
  - 数えない 2 つ目でも、接続の失敗なら道の不調に上げる（1 つ目が HTTP 500、2 つ目が時間切れ、など）
  - 試し合成と点検の失敗、最初の begin_turn() より前の失敗は数えない

帯を残す（変えるのは帯だけ。is_down などの本当の状態と、予約や試し合成は、直った時に変わる）:
  - 残し始める: 話の中身（本編か、協働の相手の答え）が 1 つも届かなかったと判定した時と、keep_band() を呼んだ時
  - 消す:       残す理由が無くなって（release_band、end_voices）、本当に直っているとき
  - その人の声が鳴る直前（about_to_play）には、残す理由があっても消す。声が聞こえているのに「不調」と出さないため
  - 残せるのは、run_loop がターンの声を鳴らしている間（begin_voices から end_voices まで）だけ。ターンが終わった後に
    失敗した分は残さないので、消す人のいない帯にならない

スレッド:
  - 本編、協働の背景、フィラー、試し合成、見守りの各スレッドから呼ばれる。状態はロック 1 本で守る
  - 帯（degradation）は Redis を待つことがあるので、ロックを持ったまま呼ばない。判定した順のまま出すために、
    ロックの中で順番待ちの列に積み、1 つのスレッドだけが列の頭から流す（_flush）

ログ（行の頭は固定。後から grep で拾う。話した本文は残さない）:
  - VOICE SYNTH : 合成 1 回ごと
  - VOICE HEALTH: 見守りの応答の有無が変わったとき
  - VOICE STATE : 状態が移ったとき

標準ライブラリだけに依存する（tts.py が import の時点で読むため）。characters と tts は、使う時に読む。
"""

from __future__ import annotations

import http.client
import json
import logging
import math
import os
import re
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from collections import deque
from dataclasses import dataclass, field
from typing import Callable, Iterable

from . import degradation

logger = logging.getLogger(__name__)

# ─── 道、種別、定数 ───────────────────────────────────────────────

STUDIO = "studio"
SENDER = "sender"

# 道 → provider。帯の model にもこの名前を使う。
_PROVIDER_OF: dict[str, str] = {STUDIO: "irodori_vd", SENDER: "voicevox"}
_PATH_OF: dict[str, str] = {provider: path for path, provider in _PROVIDER_OF.items()}

_DOWN_BAND: dict[str, str] = {STUDIO: "voice_studio_down", SENDER: "voice_sender_down"}
_MISSED_BAND = "voice_studio_missed"

# 合成の用途（種別）。
KINDS: tuple[str, ...] = (
    "main",       # 話し手の本編
    "target",     # 協働の相手の答え
    "filler",     # その場で作るフィラー
    "intro",      # 協働の導入セリフ
    "phrase",     # 定型句（前もって作った WAV が無いとき）
    "notice",     # 不調の知らせ
    "probe",      # 試し合成
    "recovery",   # 復旧の声
    "preflight",  # 点検
    "other",      # 渡されなかったとき
)
# 話の中身を運ぶ種別。声の知らせの引き金になるのは、この 2 つの失敗だけ。
_MAIN_KINDS = frozenset({"main", "target"})
# 失敗を数えない種別。試し合成は直ったかを見るためだけに使い、点検は配信とは別の process で流す。
_UNCOUNTED_KINDS = frozenset({"probe", "preflight"})

# 見守りの時間切れ（秒）。
_HEALTH_TIMEOUT_SEC = 2.0
# 何回続けて応答がなければ「応答なし」にするか。1 回だけの取りこぼしでは、合成を止めない。
_HEALTH_MISSES = 2
# 試し合成の間隔（秒）。
_PROBE_INTERVAL_SEC = 15.0
# 試し合成で作る文。音は捨てる。
_PROBE_TEXT = "声の確認です。"
# studio の試し合成に使う声（この順）。
# WHY アルカを入れない: アルカは起動の点検で「止めない側」なので、声の定義が壊れたまま配信が始まりうる。
#     その声で試すと、道が戻っても合成が通らず、いつまでも回復にならない。
_PROBE_STUDIO_VOICES = ("mimi", "chisame", "sakura")

# 時計。テストが差し替えて、窓や間隔を待たずに確かめる。
_monotonic = time.monotonic


class VoicePathUnavailable(RuntimeError):
    """道のサーバが応答していないので、合成を試さずに失敗にした。

    WHY: 応答の無いサーバへ合成を頼むと、時間切れ（irodori は 1 切れごとに 120 秒）まで会話が止まる。
    """


@dataclass(frozen=True)
class VoiceFailure:
    """失敗した合成 1 回の判定。failure_of(exc) で例外から読む。値は、失敗したその時のもの。

    Attributes:
        path:    道（"studio" か "sender"）
        voice:   声のキー（キャラの slug）
        kind:    種別（KINDS）
        scope:   "path" なら道の不調、"voice" ならその人の声だけの不調
        told:    その単位（unit）の不調を、この失敗より前に、もう声で知らせていたか
        counted: この失敗を数えたか（同じターンの 2 つ目からと、ターンの外の失敗は数えない）
        chunks:  失敗するまでに渡せたチャンクの数。1 以上なら「途中で切れた」
        result:  失敗の分け方（timeout / connection / http / config / other）
        status:  HTTP の status（無ければ None）
        turn:    合成を始めた時のターンの番号（ターンの外なら None）
    """

    path: str
    voice: str
    kind: str
    scope: str
    told: bool
    counted: bool
    chunks: int
    result: str
    status: int | None
    turn: int | None

    @property
    def unit(self) -> str:
        """帳簿の単位。mark_told() と is_told() にそのまま渡せる。"""
        return self.path if self.scope == "path" else voice_unit(self.voice)

    @property
    def is_main(self) -> bool:
        """話の中身（本編か、協働の相手の答え）の失敗か。声の知らせの引き金は、これだけ。"""
        return self.kind in _MAIN_KINDS


# ─── 状態 ────────────────────────────────────────────────────────


@dataclass
class _Path:
    """1 本の道の状態。

    Attributes:
        down:         道の不調か（帯を出している間 True）
        unresponsive: 見守りで「応答なし」と決めたか。True の間は、合成を試さずに失敗にする
        responding:   直近の見守りで応答があったか（まだ見ていなければ True）
        misses:       続けて応答がなかった回数
        ok_serial:    この道で声が作れた回数（通し番号）
        probing:      試し合成が動いているか（道ごとに 1 本だけ）
        probed_at:    直近の試し合成を始めた時刻
    """

    down: bool = False
    unresponsive: bool = False
    responding: bool = True
    misses: int = 0
    ok_serial: int = 0
    probing: bool = False
    probed_at: float | None = None


@dataclass
class _Ledger:
    """1 つの単位の、歯止めの帳簿。

    Attributes:
        told:         不調を声で知らせたか
        told_turn:    知らせたターンの番号（知らせていないか、ターンの外なら None）
        said_back:    最後に声で言ったのが「戻りました」か（不調が続いているともう一度言えば、False に戻る）
        played:       復旧の声を鳴らしたか（1 つの不調で 1 回だけ）
        reserved:     復旧の声の予約があるか（path の単位だけ）
        claimed:      予約を取った人が、いま鳴らそうとしているか
        recovered_at: 回復した時刻。None なら、まだ不調の間
    """

    told: bool = False
    told_turn: int | None = None
    said_back: bool = False
    played: bool = False
    reserved: bool = False
    claimed: bool = False
    recovered_at: float | None = None


@dataclass
class _Band:
    """いま出している帯 1 つ。

    Attributes:
        voice: voice_studio_missed の帯の人（声のキー）。道の帯なら None
        since: 直近に失敗した時の通し番号（_State.serial）
        kept:  直っても、まだ消さない理由の名前。空なら、直った時に消える
    """

    voice: str | None = None
    since: int = 0
    kept: set[str] = field(default_factory=set)


# 帯を残す理由のうち、話の中身が届かなかった分。そのターンの声が全部鳴り終わるまで残す。
_KEPT_FOR_TURN = "turn"


@dataclass
class _State:
    """このモジュールの状態のすべて。reset() は中身を消さずに、新しいものへ置き換える。

    WHY 置き換え: 前のテストが残したスレッドは、始めた時の _State を持ち続ける。後から終わっても、
    新しい状態を書き換えない。
    """

    paths: dict[str, _Path] = field(default_factory=lambda: {STUDIO: _Path(), SENDER: _Path()})
    ledgers: dict[str, _Ledger] = field(default_factory=dict)
    # 声のキー → 印を付けた時の studio の ok_serial（判定の 3 で、あいだに成功があったかを見る）
    marks: dict[str, int] = field(default_factory=dict)
    # studio の声のキー → 最後に作れた時の ok_serial
    last_ok: dict[str, int] = field(default_factory=dict)
    # 一人の声だけの不調として、voice_studio_missed の帯に出す人（一度に 1 人だけ）。直れば None
    missed: str | None = None
    # いま出している帯。直っても残している分と、直る前に消した分があるので、上の状態とは別に持つ
    bands: dict[str, _Band] = field(default_factory=dict)
    # 失敗のたびに進む通し番号。声ができたのが、その失敗の前か後かを比べる
    serial: int = 0
    # 声を鳴らしている最中のターンの番号。None なら、帯は残せない
    voices_turn: int | None = None
    turn: int | None = None
    trace_id: str | None = None
    # もう数えた（ターンの番号、声のキー）→ その声の道（道が回復した時に、その道の分をまとめて外す）
    counted: dict[tuple[int, str], str] = field(default_factory=dict)
    # 帯の出し入れとログの順番待ち
    outbox: deque[tuple] = field(default_factory=deque)
    flushing: bool = False


_lock = threading.Lock()
_state = _State()
_watcher: "_Watcher | None" = None


# ─── 道とターン ───────────────────────────────────────────────────


def path_of(provider: str | None) -> str | None:
    """TTS の provider から、見張る道を引く。

    Returns:
        "studio" か "sender"。見張らない provider（VOICEPEAK、edge_tts など）と None は None
    """
    return _PATH_OF.get(provider) if provider else None


def voice_unit(voice: str) -> str:
    """一人の声の単位（"voice:mimi" など）を返す。"""
    return f"voice:{voice}"


def begin_turn(trace_id: str | None = None) -> int:
    """新しいターンを始め、ターンの番号を 1 進める。

    run_loop が、文字起こしの後、フィラーを始める前に呼ぶ。失敗で終わったターンも 1 つと数える。
    有料の点検も、1 本を流す直前に呼ぶ（呼ばないと、点検の中の声の失敗が数えられない）。

    graph.begin_turn_stats とは別のもの。あちらは 1 ターンの LLM や道具の回数を集計する入れ物を置く。
    こちらは、声の失敗を同じターンの中で 1 回に束ねるための番号を進める。

    前のターンが残した帯があれば、ここで片づける（end_voices が呼ばれないままターンが終わったときの備え）。

    Args:
        trace_id: ログ（VOICE SYNTH の trace）に残すためだけに受け取る。省ける

    Returns:
        新しいターンの番号（1 から）
    """
    state = _state
    with _lock:
        _stop_keeping(state)
        state.turn = turn = (state.turn or 0) + 1
        state.trace_id = trace_id
    _flush(state)
    return turn


def current_turn() -> int | None:
    """今のターンの番号を返す。まだ 1 度も始まっていなければ None。"""
    with _lock:
        return _state.turn


# ─── 話している間、帯を残す ─────────────────────────────────────────


def begin_voices() -> None:
    """今のターンの声を鳴らし始める。ここから end_voices() まで、直っても帯を残せる。再生するターンだけ呼ぶ。"""
    with _lock:
        _state.voices_turn = _state.turn


def end_voices() -> None:
    """今のターンの声が、全部鳴り終わった。残していた帯のうち、もう直っている分を消す。"""
    state = _state
    with _lock:
        _stop_keeping(state)
    _flush(state)


def keep_band(path: str, reason: str) -> bool:
    """道が今も不調なら、その帯を、直っても残すことにする。

    WHY 見るのと残すのを一緒にする: 分けると、その間に直ったとき、帯が消えた後で「不調です」と言ってしまう。

    Args:
        path:   道
        reason: 残す理由の名前。同じ名前で release_band() を呼ぶまで残る

    Returns:
        道が不調か。False なら、もう直っているので、言う必要も無い
    """
    with _lock:
        if not _state.paths[path].down:
            return False
        _keep(_state, _DOWN_BAND[path], reason)
        return True


def keep_band_for_turn(path: str) -> bool:
    """keep_band と同じ。ただし、そのターンの声が全部鳴り終わる（end_voices）まで残す。"""
    return keep_band(path, _KEPT_FOR_TURN)


def release_band(reason: str) -> None:
    """keep_band() の理由を取り下げる。ほかに理由が無く、もう直っていれば、帯を消す。"""
    state = _state
    with _lock:
        _drop_reason(state, reason)
    _flush(state)


def made_now() -> int:
    """声の一切れができた時の番号。再生の列に入れる時に取っておき、about_to_play() に渡す。"""
    with _lock:
        return _state.serial


def about_to_play(path: str | None, voice: str, made_at: int) -> None:
    """その人の声を鳴らす直前に呼ぶ。その人の道と、その人だけの不調の帯を消す。作り置きの声では呼ばない。

    道がまだ「不調」のままでも消す。
    WHY: 直ったと分かるのは、文を全部作り終えた時。長い答えだと、最初の一切れが聞こえている間も帯が残ってしまう。
         残りが作れなければ、その失敗で、また出る。

    Args:
        path:    その人の声の道（path_of の値）。None（見張らない声）なら何もしない
        voice:   声のキー（キャラの slug）
        made_at: その一切れの made_now()。直近の失敗より前にできていた声では、消さない
                 （協働の導入セリフが鳴っている間に、裏で相手の声が失敗したときなど）
    """
    if path is None:
        return
    state = _state
    with _lock:
        for name, band in list(state.bands.items()):
            if (name == _DOWN_BAND[path] or band.voice == voice) and band.since <= made_at:
                _hide(state, name)
    _flush(state)


# ─── 今の状態を読む ────────────────────────────────────────────────


def is_down(path: str) -> bool:
    """道が今、不調か。"""
    with _lock:
        return _state.paths[path].down


def is_unresponsive(path: str) -> bool:
    """道のサーバが、見守りで「応答なし」か。True の間、合成は試さずに失敗になる。"""
    with _lock:
        return _state.paths[path].unresponsive


def band_of_voice(provider: str | None, voice: str) -> str | None:
    """その人の声が今、地上に届いていないなら、出ている帯の名前を返す。届いているなら None。

    「届いていない」は、その人の声の道の不調か、その人だけの不調（voice_studio_missed）の間。直った後も帯を残して
    いる間は、同じに扱う。作り置きの声を鳴らす直前に見る（画面が「不調」なのに、本人の声が鳴る矛盾を防ぐ）。

    Args:
        provider: その人の TTS の provider
        voice:    声のキー（キャラの slug）

    Returns:
        "voice_studio_down"、"voice_sender_down"、"voice_studio_missed" のどれか。届いているか、見張らない声なら None
    """
    path = path_of(provider)
    if path is None:
        return None
    with _lock:
        if _state.paths[path].down:
            return _DOWN_BAND[path]
        if _in_trouble(_state, voice_unit(voice)):
            return _MISSED_BAND
        return next((
            name for name, band in _state.bands.items() if name == _DOWN_BAND[path] or band.voice == voice
        ), None)


def is_told(unit: str) -> bool:
    """その単位の不調を、もう声で知らせたか。回復して窓が過ぎた不調の分は False。"""
    with _lock:
        now = _monotonic()
        _prune(_state, now)
        return _told(_state.ledgers.get(unit), now)


def is_told_in(unit: str, turn: int | None) -> bool:
    """その単位の不調を、このターンの中で声で知らせたか（前のターンまでに知らせた分は False）。

    Args:
        unit: VoiceFailure.unit と同じ形
        turn: ターンの番号（VoiceFailure.turn か current_turn()）。None（ターンの外）なら、いつも False
    """
    with _lock:
        ledger = _state.ledgers.get(unit)
        return turn is not None and _told(ledger, _monotonic()) and ledger.told_turn == turn


def said_recovered(unit: str) -> bool:
    """その単位について、最後に声で言ったのが「戻りました」か。True の間の再発に「まだ届いていません」と言うと、合わない。"""
    with _lock:
        ledger = _state.ledgers.get(unit)
        return ledger is not None and ledger.said_back


def failure_of(exc: BaseException | None) -> VoiceFailure | None:
    """tts.synthesize が出した例外から、その失敗の判定を読む。

    WHY 例外から読む: 後から今の状態を読み直すと、別のスレッドの失敗や回復と取り違える。

    Returns:
        判定。見張らない声の失敗や、合成の入口を通っていない例外なら None
    """
    failure = getattr(exc, _FAILURE_ATTR, None)
    return failure if isinstance(failure, VoiceFailure) else None


def snapshot() -> dict:
    """今の状態の写しを返す（テストと調査用）。"""
    with _lock:
        now = _monotonic()
        return {
            "turn": _state.turn,
            "paths": {
                name: {
                    "down": p.down, "unresponsive": p.unresponsive, "responding": p.responding,
                    "ok_serial": p.ok_serial, "probing": p.probing,
                }
                for name, p in _state.paths.items()
            },
            "marks": sorted(_state.marks),
            "missed": _state.missed,
            "kept": {name: sorted(band.kept) for name, band in _state.bands.items() if band.kept},
            "last_studio_voice": max(_state.last_ok, key=_state.last_ok.__getitem__, default=None),
            "ledgers": {
                unit: {
                    "told": _told(led, now), "played": led.played, "reserved": led.reserved,
                    "claimed": led.claimed, "recovered": led.recovered_at is not None,
                }
                for unit, led in _state.ledgers.items()
            },
        }


def reset() -> None:
    """見守りを止め、状態を最初に戻す。テスト用（tests/conftest.py の autouse fixture から呼ぶ）。"""
    global _state
    stop_watch()
    with _lock:
        _state = _State()


# ─── 知らせたことと、復旧の声の予約 ─────────────────────────────────


def mark_told(unit: str, *, scene: str = "-") -> bool:
    """その単位の不調を「知らせた」にする。

    知らせを作っている間に道が回復していたら、ここで復旧の声を予約する。
    WHY: 予約は、ふつう回復した時に「もう知らせたか」を見て決める。知らせが後になると予約が立たず、
         「不調です」と言ったまま、「戻りました」が鳴らない。

    Args:
        unit:  VoiceFailure.unit（"studio"、"sender"、"voice:<slug>"）
        scene: ログに残す場面の名前。知らせに使った関数の名前を入れる（例 "say_studio_down"）

    Returns:
        今回はじめて「知らせた」になったら True。もう知らせてあったら False
        （2 つのスレッドが同時に知らせようとしても、True を受け取るのは 1 つだけ）
    """
    state = _state
    with _lock:
        now = _monotonic()
        _prune(state, now)
        ledger = state.ledgers.get(unit)
        if ledger is None:
            # 不調が終わった後に知らせた形。帳簿が残り続けないよう、回復した時刻も入れる。
            ledger = state.ledgers[unit] = _Ledger(recovered_at=None if _in_trouble(state, unit) else now)
        if _told(ledger, now):
            return False
        ledger.told, ledger.told_turn = True, state.turn
        _log_state(state, unit, "notice", scene=scene)
        if ledger.recovered_at is not None:
            # 前の予約のために、窓を過ぎても残っていた帳簿なら、時計も今からにする。
            ledger.recovered_at = now
            _reserve_recovery(state, unit, ledger)
    _flush(state)
    return True


def mark_still_down_said(unit: str) -> None:
    """知らせた後も不調が続いていると、声で言った（said_recovered を False に戻す）。"""
    with _lock:
        ledger = _state.ledgers.get(unit)
        if ledger is not None:
            ledger.said_back = False


def recovery_reserved(path: str) -> bool:
    """復旧の声の予約があるか（見るだけ。鳴らすなら claim_recovery で取る）。"""
    with _lock:
        _prune(_state, _monotonic())
        ledger = _state.ledgers.get(path)
        return ledger is not None and ledger.reserved


def is_back(path: str, made_at: int | None = None) -> bool:
    """道が「戻りました」と言ってよい状態か。

    Args:
        path:    道
        made_at: この道で声の一切れができた時の made_now()。渡すと、道がまだ「不調」の判定のままでも、
                 直近の失敗より後にできた声なら、直った印と見る
                 （判定が直るのは、文を最後まで作り終えた時なので、長い答えでは最初の一切れに間に合わない）
    """
    with _lock:
        return _is_back(_state, path, made_at)


def claim_recovery(path: str, made_at: int | None = None) -> bool:
    """復旧の声の予約を取る。True を受け取った人だけが鳴らす。

    made_at（is_back と同じ）を渡すと、道がまだ「不調」の判定のままで予約が立っていなくても、声で知らせた不調で、
    まだ「戻りました」と言っていなければ取れる。

    取った後は、必ず次のどれかを呼ぶ:
      - mark_recovery_played: 鳴らした
      - drop_recovery:        鳴らさずに捨てる（次に回復した時に、予約し直される）
      - release_recovery:     鳴らせなかったので、次のターンへ持ち越す

    Returns:
        取れたか。同時に呼ばれても、True を受け取るのは 1 つだけ
    """
    with _lock:
        _prune(_state, _monotonic())
        ledger = _state.ledgers.get(path)
        if ledger is None or not _is_back(_state, path, made_at):
            return False
        unsaid = ledger.told and not (ledger.played or ledger.claimed)
        if not (ledger.reserved or (_state.paths[path].down and unsaid)):
            return False
        ledger.reserved = False
        ledger.claimed = True
        return True


def mark_recovery_played(path: str) -> None:
    """復旧の声を「鳴らした」にする。同じ不調（窓の中の再発を含む）では、もう予約されない。"""
    _finish_recovery(path, "recovery_played")


def drop_recovery(path: str) -> None:
    """復旧の声の予約を捨てる。次に回復した時に、まだ鳴らしていなければ予約し直される。"""
    _finish_recovery(path, "recovery_dropped")


def release_recovery(path: str) -> None:
    """取った予約を戻し、次のターンへ持ち越す。取った後に道がまた不調になっていたら、戻さない。"""
    with _lock:
        ledger = _state.ledgers.get(path)
        if ledger is None or not ledger.claimed:
            return
        ledger.claimed = False
        if not ledger.played and not _state.paths[path].down:
            ledger.reserved = True


def _finish_recovery(path: str, event: str) -> None:
    """予約を終わらせ、VOICE STATE に残す。予約も、取った人もいなければ何もしない。"""
    state = _state
    with _lock:
        ledger = state.ledgers.get(path)
        if ledger is None or not (ledger.reserved or ledger.claimed):
            return
        ledger.reserved = ledger.claimed = False
        if event == "recovery_played":
            ledger.played = ledger.said_back = True
        _log_state(state, path, event)
    _flush(state)


# ─── 合成 1 回（tts.synthesize が使う）─────────────────────────────

# 判定を例外に載せる属性の名前。例外の型と文は変えない（ログの文言を、テストと点検が読んでいる）。
_FAILURE_ATTR = "_lab_lounge_voice_failure"


class Attempt:
    """合成 1 回の記録。tts.synthesize が始めに作り、終わりに succeeded() か failed() を呼ぶ。

    ターンの番号は、合成を始めた時のものを使う。
    WHY: 前のターンで始めたフィラーが次のターンに入ってから失敗しても、次のターンの失敗にしない
         （同じ人が 2 ターン続けて失敗した形になり、道の不調に上がってしまう）。
    """

    def __init__(self, *, provider: str, voice: str, kind: str, chars: int) -> None:
        """
        Args:
            provider: TTS の provider
            voice:    声のキー（キャラの slug）
            kind:     種別（KINDS）。知らない値は "other" にする
            chars:    読み上げる文字数（ログに残す。本文は受け取らない）
        """
        self.provider = provider
        self.path = path_of(provider)
        self.voice = voice
        self.kind = kind if kind in KINDS else "other"
        self.chars = chars
        self.chunks = 0
        # いま処理中の、合成とは別の例外。except の中で合成を呼ぶと（Agent の失敗の後の定型句など）、
        # 新しい例外の __context__ がこの例外につながる。失敗を分けるときは、ここから先をたどらない。
        self._outer = sys.exc_info()[1]
        self._first_at: float | None = None
        self._started = time.monotonic()
        with _lock:
            self._state = _state
            self._turn = _state.turn
            self._trace = _state.trace_id

    def check_available(self) -> None:
        """道が「応答なし」なら、合成を試さずに失敗にする。

        Raises:
            VoicePathUnavailable: 見守りで応答が無い道
        """
        if self.path is None:
            return
        with _lock:
            unresponsive = self._state.paths[self.path].unresponsive
        if unresponsive:
            raise VoicePathUnavailable(f"声の道が応答していないので、合成を試しませんでした: {self.path}")

    def counting(self, on_chunk_ready: Callable | None) -> Callable:
        """チャンクの数と、最初の音までの時間を数える包みを返す。on_chunk_ready が None でも包む。

        数えるのは on_chunk_ready が戻った後。渡した先で例外になったチャンクは、届いていないので数えない。
        """

        def on_chunk(*args, **kwargs) -> None:
            if self._first_at is None:
                self._first_at = time.monotonic()
            if on_chunk_ready is not None:
                on_chunk_ready(*args, **kwargs)
            self.chunks += 1

        return on_chunk

    def succeeded(self) -> None:
        """声が作れた。印と帯を直し、VOICE SYNTH を残す。"""
        if self.path is not None:
            with _lock:
                _judge_success(self._state, self.path, self.voice, self.kind)
            _flush(self._state)
        self._log("ok", None, False)

    def failed(self, exc: BaseException) -> None:
        """声が作れなかった。判定して例外に載せ、帯を出し、VOICE SYNTH を残す。例外は投げ直さない。"""
        connection, result, status = _classify(exc, self._outer)
        failure: VoiceFailure | None = None
        if self.path is not None:
            with _lock:
                failure = _judge_failure(self._state, self, connection, result, status)
            _flush(self._state)
            try:
                setattr(exc, _FAILURE_ATTR, failure)
            except Exception:  # noqa: BLE001 - 属性を持てない例外でも、もとの失敗をそのまま上げる
                logger.debug("判定を例外に載せられませんでした: %s", type(exc).__name__)
        self._log(result, status, failure is not None and failure.counted)

    @property
    def turn(self) -> int | None:
        """合成を始めた時のターンの番号。"""
        return self._turn

    def _log(self, result: str, status: int | None, counted: bool) -> None:
        """VOICE SYNTH の 1 行を残す。

        WHY 失敗でも INFO: 失敗そのものは、呼び出し側と degradation が WARNING / ERROR で残す。
        ここでも WARNING にすると、点検の「警告のログ N 件」に二重に数えられる。
        """
        now = time.monotonic()
        total = now - self._started
        if self._first_at is not None:
            first = f"{self._first_at - self._started:.2f}"
        else:
            # チャンクを知らせない provider は、終わりまでの時間が、最初の音までの時間になる。
            first = f"{total:.2f}" if result == "ok" else "-"
        logger.info(
            "VOICE SYNTH voice=%s provider=%s path=%s kind=%s turn=%s trace=%s chars=%d chunks=%d "
            "first_s=%s total_s=%.2f result=%s status=%s counted=%s",
            _token(self.voice), _token(self.provider), self.path or "-", self.kind,
            self._turn if self._turn is not None else "-", _token(self._trace),
            self.chars, self.chunks, first, total, result,
            status if status is not None else "-", "yes" if counted else "no",
        )


def _token(value: object) -> str:
    """ログの key=value の値にする。空は "-"、空白は "_"（ナレーター名に空白が入ることがある）。"""
    text = re.sub(r"\s+", "_", str(value)) if value else ""
    return text or "-"


def _chain(exc: BaseException, outer: BaseException | None) -> list[BaseException]:
    """例外の連鎖（__cause__ と __context__）を集める。outer（合成の前から処理中の例外）から先は見ない。"""
    found: list[BaseException] = []
    seen: set[int] = set()
    stack: list[BaseException | None] = [exc]
    while stack:
        current = stack.pop()
        if current is None or current is outer or id(current) in seen:
            continue
        seen.add(id(current))
        found.append(current)
        stack.extend((current.__context__, current.__cause__))
        # urllib は、接続の時間切れを URLError(reason=TimeoutError) の形でも出す。
        reason = getattr(current, "reason", None)
        if isinstance(current, urllib.error.URLError) and isinstance(reason, BaseException):
            stack.append(reason)
    return found


def _classify(exc: BaseException, outer: BaseException | None) -> tuple[bool, str, int | None]:
    """失敗を分ける。

    WHY 連鎖を見る: irodori は URLError も HTTPError も RuntimeError に包み、応答を読む途中の時間切れは
    包まない。VOICEVOX は何も包まない。いちばん外の型だけでは、サーバに届かなかったのかが分からない。

    Returns:
        (接続の失敗か, 記録に残す分け方, HTTP の status)
    """
    chain = _chain(exc, outer)
    http_errors = [e for e in chain if isinstance(e, urllib.error.HTTPError)]
    status = degradation.clean_status(http_errors[0].code) if http_errors else None
    connection = any(
        isinstance(e, (TimeoutError, ConnectionError, http.client.HTTPException, VoicePathUnavailable))
        # HTTPError は URLError の子だが、サーバは応答している。
        or (isinstance(e, urllib.error.URLError) and not isinstance(e, urllib.error.HTTPError))
        for e in chain
    )
    if connection:
        return True, "timeout" if any(isinstance(e, TimeoutError) for e in chain) else "connection", status
    if http_errors:
        return False, "http", status
    if any(isinstance(e, (ValueError, FileNotFoundError, ImportError)) for e in chain) and not any(
        # サーバの応答が読めなかった形。声の設定の不備ではない。
        isinstance(e, (json.JSONDecodeError, UnicodeError)) for e in chain
    ):
        return False, "config", None
    return False, "other", None


# ─── 判定（ここから先の _ で始まる関数は、ロックを持って呼ぶ）─────────


def _judge_failure(
    state: _State, attempt: Attempt, connection: bool, result: str, status: int | None,
) -> VoiceFailure:
    """失敗 1 回を判定し、印、帳簿、帯の順番待ちを直す。判定の順は、モジュールの説明を参照。"""
    now = _monotonic()
    _prune(state, now)
    path, voice, turn = attempt.path, attempt.voice, attempt.turn
    assert path is not None  # 見張る道だけが来る（Attempt.failed）
    line = state.paths[path]
    counted = turn is not None and attempt.kind not in _UNCOUNTED_KINDS and (turn, voice) not in state.counted
    if counted:
        state.counted[turn, voice] = path
        if line.down or path == SENDER or _is_path_trouble(state, voice, connection):
            _path_down(state, path, now, status, turn)
        else:
            _voice_missed(state, voice, now, status, turn)
        if path == STUDIO:
            _set_mark(state, voice, now)
    elif connection and not line.down and (turn, voice) in state.counted and attempt.kind not in _UNCOUNTED_KINDS:
        # 束ねた 1 回の中に、接続の失敗があった。WHY 上げる: 見守りはサーバの応答だけを見るので、合成が
        # 固まった時間切れには気づけない。上げないと、次のターンまで一人だけの不調のままで、試し合成も始まらない。
        _path_down(state, path, now, status, turn)
    scope = "path" if path == SENDER or line.down else "voice"
    band, in_trouble, shown = (
        (_DOWN_BAND[path], line.down, None) if scope == "path" else (_MISSED_BAND, state.missed == voice, voice)
    )
    if not counted and in_trouble and turn is not None and attempt.kind not in _UNCOUNTED_KINDS:
        # 束ねて数えない失敗。about_to_play が先に消した帯は出し直し（長い答えの途中で、また作れなくなった形）、
        # 出ている帯は、この失敗より前にできていた声では消えないようにする。
        if band not in state.bands:
            _show(state, band, status, voice=shown)
        else:
            state.serial += 1
            state.bands[band].since = state.serial
    if attempt.kind in _MAIN_KINDS and attempt.chunks == 0 and turn is not None and turn == state.voices_turn:
        # WHY ここで残し始める: 知らせると決めるのは、この少し後。その間に別のスレッドで直ると、帯が 1 度消える。
        #     途中で切れた声では知らせないので、残さない。
        _keep(state, band, _KEPT_FOR_TURN)
    ledger = state.ledgers.get(path if scope == "path" else voice_unit(voice))
    return VoiceFailure(
        path=path, voice=voice, kind=attempt.kind, scope=scope,
        told=_told(ledger, now), counted=counted,
        chunks=attempt.chunks, result=result, status=status, turn=turn,
    )


def _is_path_trouble(state: _State, voice: str, connection: bool) -> bool:
    """studio の、数えた失敗 1 回が、道の不調か（True）、その人だけの不調か（False）。"""
    if connection:
        return True
    if any(other != voice for other in state.marks):
        return True
    return state.marks.get(voice) == state.paths[STUDIO].ok_serial


def _path_down(state: _State, path: str, now: float, status: int | None, turn: int | None) -> None:
    """道を不調にして、帯を出す。すでに不調なら、帯の count が増えるだけ。"""
    line = state.paths[path]
    kept: set[str] = set()
    if not line.down:
        line.down = True
        if path == STUDIO:
            # 一人だけの不調から、道の不調に上がった。同じ不調の帯を 2 つ並べない。残す理由は、道の帯へ移す。
            kept = _hide(state, _MISSED_BAND)
            state.missed = None
        if _enter_trouble(state, path, now):
            _log_state(state, path, "relapse", turn=turn)
        _log_state(state, path, "down", turn=turn)
    _show(state, _DOWN_BAND[path], status, kept=kept)


def _voice_missed(state: _State, voice: str, now: float, status: int | None, turn: int | None) -> None:
    """一人の声だけの不調にして、帯を出す。"""
    unit = voice_unit(voice)
    if _enter_trouble(state, unit, now):
        _log_state(state, unit, "relapse", turn=turn)
    _log_state(state, unit, "missed", turn=turn)
    state.missed = voice
    _show(state, _MISSED_BAND, status, voice=voice)


def _show(
    state: _State, name: str, status: int | None, *, voice: str | None = None, kept: Iterable[str] = (),
) -> None:
    """帯を出す。もう出ていれば、count が増え、だれの不調かが新しいほうに替わる。

    Args:
        voice: voice_studio_missed の帯の人。道の帯なら None
        kept:  別の帯から引き継ぐ、残す理由
    """
    band = state.bands.setdefault(name, _Band())
    state.serial += 1
    band.voice, band.since = voice, state.serial
    band.kept.update(kept)
    path = next((path for path, down in _DOWN_BAND.items() if down == name), None)
    state.outbox.append(("fail", name, voice if path is None else _PROVIDER_OF[path], status))


def _hide(state: _State, name: str) -> set[str]:
    """帯を消す。残す理由があっても消す。

    Returns:
        消した帯に付いていた、残す理由
    """
    band = state.bands.pop(name, None)
    if band is None:
        return set()
    state.outbox.append(("ok", name))
    return band.kept


def _hide_if_over(state: _State, name: str) -> None:
    """もう直っていて、残す理由も無ければ、帯を消す。"""
    band = state.bands.get(name)
    if band is None or band.kept:
        return
    if name == _MISSED_BAND:
        over = state.missed is None
    else:
        over = not any(state.paths[path].down for path, down in _DOWN_BAND.items() if down == name)
    if over:
        _hide(state, name)


def _keep(state: _State, name: str, reason: str) -> None:
    """出ている帯に、残す理由を付ける。声を鳴らしている最中でないか、帯が出ていなければ、何もしない。"""
    band = state.bands.get(name)
    if band is not None and state.voices_turn is not None:
        band.kept.add(reason)


def _drop_reason(state: _State, reason: str) -> None:
    """残す理由を 1 つ取り下げて、消せる帯を消す。"""
    for name, band in list(state.bands.items()):
        band.kept.discard(reason)
        _hide_if_over(state, name)


def _stop_keeping(state: _State) -> None:
    """残す理由を全部取り下げて、消せる帯を消す。次の begin_voices() まで、残さない。"""
    state.voices_turn = None
    for name, band in list(state.bands.items()):
        band.kept.clear()
        _hide_if_over(state, name)


def _set_mark(state: _State, voice: str, now: float) -> None:
    """その人に印を付け直す。道の不調の間も付ける（後で一人だけの不調に戻ったとき、続きと分かるように）。"""
    _enter_trouble(state, voice_unit(voice), now)
    state.marks[voice] = state.paths[STUDIO].ok_serial


def _judge_success(state: _State, path: str, voice: str, kind: str) -> None:
    """声が 1 つ作れた。その人の印と、道の不調を直す。"""
    now = _monotonic()
    _prune(state, now)
    line = state.paths[path]
    line.ok_serial += 1
    # 声が作れたなら、サーバは応答している。見守りの取りこぼしで、次の合成を止めない。
    line.unresponsive = False
    line.misses = 0
    if kind == "probe":
        _log_state(state, path, "probe_ok", voice=voice)
    if path == STUDIO:
        state.last_ok[voice] = line.ok_serial
        if state.missed == voice:
            state.missed = None
            _hide_if_over(state, _MISSED_BAND)
            _log_state(state, voice_unit(voice), "recovered")
        _clear_mark(state, voice, now)
    recovered = line.down
    # 「数えた」は、印と同じ時に外す。ターンの番号は問わない（背景の声は、前のターンの番号で終わることがある）。
    for key, counted_path in list(state.counted.items()):
        if counted_path == path and (recovered or key[1] == voice):
            del state.counted[key]
    if recovered:
        line.down = False
        _hide_if_over(state, _DOWN_BAND[path])
        _log_state(state, path, "recovered")
        if path == STUDIO:
            # WHY 全員の印を消す: 回復の前の失敗は、道のせいだったかもしれない。残すと、回復のあとに
            #     別の人が 1 回失敗しただけで、また道の不調に上がる。
            for marked in list(state.marks):
                _clear_mark(state, marked, now)
        _leave_trouble(state, path, now)


def _clear_mark(state: _State, voice: str, now: float) -> None:
    """その人の印を消し、帳簿に回復した時刻を入れる。"""
    if state.marks.pop(voice, None) is not None:
        _leave_trouble(state, voice_unit(voice), now)


# ─── 歯止めの帳簿 ──────────────────────────────────────────────────


def _in_trouble(state: _State, unit: str) -> bool:
    """単位が今、不調か（道は down、一人の声は印の有無）。"""
    line = state.paths.get(unit)
    return line.down if line is not None else unit.removeprefix("voice:") in state.marks


def _is_back(state: _State, path: str, made_at: int | None) -> bool:
    """is_back の中身。"""
    if not state.paths[path].down:
        return True
    band = state.bands.get(_DOWN_BAND[path])
    # 不調のままで帯が無いのは、直近の失敗の後にできた声を鳴らして消した時（about_to_play）
    return made_at is not None and (band is None or band.since <= made_at)


def _enter_trouble(state: _State, unit: str, now: float) -> bool:
    """単位が不調に入った。窓の中の再発なら帳簿を引き継ぎ、そうでなければ新しい帳簿にする。

    Returns:
        窓の中の再発（同じ不調の続き）なら True
    """
    ledger = state.ledgers.get(unit)
    if ledger is None:
        state.ledgers[unit] = _Ledger()
        return False
    if ledger.recovered_at is None:
        return False
    if ledger.reserved:
        # 直ったと言う前に、また壊れた。窓の中なら、次に回復した時に予約し直される。
        ledger.reserved = False
        _log_state(state, unit, "recovery_dropped")
    if _expired(ledger, now):
        # 復旧の声の予約のために残っていた、前の不調の帳簿。
        state.ledgers[unit] = _Ledger()
        return False
    ledger.recovered_at = None
    return True


def _leave_trouble(state: _State, unit: str, now: float) -> None:
    """単位が回復した。道なら、知らせてあって、まだ鳴らしていないときだけ、復旧の声を予約する。"""
    ledger = state.ledgers.get(unit)
    if ledger is None:
        return
    ledger.recovered_at = now
    if ledger.told:
        _reserve_recovery(state, unit, ledger)


def _reserve_recovery(state: _State, unit: str, ledger: _Ledger) -> None:
    """復旧の声を予約する。道の単位だけで、もう鳴らした、予約がある、だれかが鳴らそうとしている、なら何もしない。"""
    if unit in state.paths and not (ledger.played or ledger.reserved or ledger.claimed):
        ledger.reserved = True
        _log_state(state, unit, "recovery_reserved")


def _expired(ledger: _Ledger, now: float) -> bool:
    """回復して、窓を過ぎたか。"""
    return ledger.recovered_at is not None and now - ledger.recovered_at > _relapse_window_sec()


def _told(ledger: _Ledger | None, now: float) -> bool:
    """「知らせた」を読む。窓を過ぎた分は、復旧の声の予約のために帳簿が残っていても、知らせていないものとする。"""
    return ledger is not None and ledger.told and not _expired(ledger, now)


def _prune(state: _State, now: float) -> None:
    """回復して窓が過ぎた単位の帳簿を消す（次の不調は、新しい不調として 1 回目から知らせる）。

    復旧の声の予約がある間は消さない。次のターンが何分後でも、知らせた不調には「戻りました」と言うため。
    """
    for unit, ledger in list(state.ledgers.items()):
        if _expired(ledger, now) and not (ledger.reserved or ledger.claimed):
            del state.ledgers[unit]


def _relapse_window_sec() -> float:
    """回復してから何秒以内の再発を「同じ不調の続き」とするか。壊れた値と負の値は既定（180 秒）に戻す。

    WHY 例外にしない: 合成の失敗の後始末の中で読む。ここで落ちると、もとの失敗が隠れる。
         壊れた値そのものは、起動の点検（preflight の flag/<名前>）が知らせる。
    """
    try:
        value = float(os.environ.get("L2_VOICE_RELAPSE_WINDOW_SEC", "180"))
    except ValueError:
        return 180.0
    return value if math.isfinite(value) and value >= 0 else 180.0


def _health_interval_sec() -> float:
    """見守りの間隔（秒）。壊れた値と 0 以下は既定（5 秒）に戻す（0 だと休まずに叩き続けてしまう）。"""
    try:
        value = float(os.environ.get("L2_VOICE_HEALTH_INTERVAL_SEC", "5"))
    except ValueError:
        return 5.0
    return value if math.isfinite(value) and value > 0 else 5.0


# ─── 帯とログを、判定した順に流す ──────────────────────────────────


def _log_state(state: _State, unit: str, event: str, **extra: object) -> None:
    """VOICE STATE の 1 行を順番待ちに積む（ロックを持って呼ぶ）。"""
    tail = "".join(f" {key}={_token(value)}" for key, value in extra.items())
    state.outbox.append(("log", f"VOICE STATE unit={_token(unit)} event={event}{tail}"))


def tick() -> None:
    """続いている帯を送り直す（degradation.tick）。声の帯の出し入れと同じ列に並べて、順番を守る。

    WHY 直に degradation.tick を呼ばない: tick は「まだ続いている」と読んでから送るので、その間に別の
         スレッドが回復を送ると、消えた帯が出し直される。
    """
    state = _state
    with _lock:
        if ("tick",) not in state.outbox:
            state.outbox.append(("tick",))
    _flush(state)


def _flush(state: _State) -> None:
    """順番待ちを、積まれた順に流す。ロックを持たずに呼ぶ。

    流すのは一度に 1 つのスレッドだけ。ほかのスレッドは積むだけで戻り、自分の分も、流しているスレッドに任せる。
    WHY: 判定した順のまま帯を出すため。それぞれのスレッドが自分の分を流すと、回復のあとに、先に判定した
         失敗が届いて、直っているのに帯が残る。
    """
    with _lock:
        if state.flushing:
            return
        state.flushing = True
    while True:
        with _lock:
            # 空かを見るのと、流すのをやめるのを、同じロックの中でする（間に積まれた分を取りこぼさない）。
            if not state.outbox or state is not _state:
                state.outbox.clear()
                state.flushing = False
                return
            op = state.outbox.popleft()
        try:
            if op[0] == "fail":
                degradation.record_failure(op[1], model=op[2], status=op[3])
            elif op[0] == "ok":
                degradation.record_ok(op[1])
            elif op[0] == "tick":
                degradation.tick()
            else:
                logger.info("%s", op[1])
        except Exception as exc:  # noqa: BLE001 - 帯の失敗で、合成の後始末を止めない。残りも流す
            logger.warning("声の帯を出し入れできませんでした: %s", type(exc).__name__)


# ─── 見守りと試し合成 ──────────────────────────────────────────────


def used_paths() -> list[str]:
    """登録の話すキャラが使っている、見張る道を返す。使っていない道に「不調」を出さないため。"""
    from .characters import get_all_characters

    used = {path_of(char.tts_provider) for char in get_all_characters() if char.speaks}
    return [path for path in (STUDIO, SENDER) if path in used]


def start_watch(paths: Iterable[str] | None = None) -> bool:
    """見守りのスレッドを 1 本始める。本物の TTS（L2_USE_REAL_TTS）のときだけ呼ぶこと。

    Args:
        paths: 見守る道。None なら used_paths()

    Returns:
        見守っていれば True（もう始まっていた場合も）。見守る道が無ければ始めずに False
    """
    global _watcher
    targets = list(used_paths() if paths is None else paths)
    if not targets:
        return False
    with _lock:
        if _watcher is None:
            _watcher = _Watcher(_state, targets)
            _watcher.start()
    return True


def stop_watch() -> None:
    """見守りを止める。始まっていなければ何もしない。動いている試し合成は待たない（デーモンなので残らない）。"""
    global _watcher
    with _lock:
        watcher, _watcher = _watcher, None
    if watcher is not None:
        watcher.stop()


class _Watcher(threading.Thread):
    """道のサーバを、決まった間隔で見守るスレッド。"""

    def __init__(self, state: _State, paths: list[str]) -> None:
        super().__init__(name="voice-path-watch", daemon=True)
        self._state = state
        self._paths = paths
        self._stopped = threading.Event()

    def run(self) -> None:
        """止められるまで、見守りを回す。"""
        logger.info("声の道の見守りを始めます: %s", ", ".join(self._paths))
        while not self._stopped.is_set():
            try:
                _watch_once(self._state, self._paths, self._stopped)
            except Exception as exc:  # noqa: BLE001 - 1 周の失敗で、配信の終わりまで見守りを失わない
                logger.warning("声の道の見守りに失敗しました（次の周で続けます）: %s", type(exc).__name__)
            self._stopped.wait(_health_interval_sec())

    def stop(self) -> None:
        """止めて、終わるのを少しだけ待つ（見守りの問い合わせの途中なら、その時間切れまで）。"""
        self._stopped.set()
        if self is not threading.current_thread():
            self.join(timeout=_HEALTH_TIMEOUT_SEC * len(self._paths) + 1.0)


def _watch_once(state: _State, paths: list[str], stopped: threading.Event) -> None:
    """見守りの 1 周: 応答を見て、続いている帯を送り直し、要れば試し合成を始める。"""
    for path in paths:
        started = time.monotonic()
        up = _is_responding(path)
        if stopped.is_set():
            return
        _note_health(state, path, up, time.monotonic() - started)
        _maybe_probe(state, path)
    tick()


def _is_responding(path: str) -> bool:
    """道のサーバが応答するか。HTTP のエラーでも、応答があれば True。

    WHY エラーの応答も True: ここが False だと、合成を試さずに失敗にする。サーバがいるなら、作れるかどうかは
         合成で確かめる。
    """
    from . import tts

    if path == STUDIO:
        url = tts._irodori_url().removesuffix("/synthesize") + "/health"
    else:
        url = tts._voicevox_url().rstrip("/") + "/version"
    try:
        with urllib.request.urlopen(url, timeout=_HEALTH_TIMEOUT_SEC):  # noqa: S310 - 設定された URL のみ
            return True
    except urllib.error.HTTPError as exc:
        exc.close()
        return True
    except Exception:  # noqa: BLE001 - 届かない理由は問わない
        return False


def _note_health(state: _State, path: str, up: bool, latency: float) -> None:
    """見守り 1 回の結果を入れる。2 回続けて応答がなければ「応答なし」にして、道の不調の帯を出す。

    応答が戻っても、帯は消さない（合成をまた試せるようにするだけ）。消すのは、声が実際に作れたときだけ。
    """
    with _lock:
        line = state.paths[path]
        if up != line.responding:
            line.responding = up
            state.outbox.append(
                ("log", f"VOICE HEALTH path={path} up={'yes' if up else 'no'} latency_s={latency:.2f}"),
            )
        if up:
            line.misses = 0
            line.unresponsive = False
        else:
            line.misses += 1
            if line.misses >= _HEALTH_MISSES and not line.unresponsive:
                line.unresponsive = True
                if not line.down:
                    now = _monotonic()
                    _prune(state, now)
                    _path_down(state, path, now, None, state.turn)
    _flush(state)


def _maybe_probe(state: _State, path: str) -> None:
    """道が不調で、応答はあるなら、間隔を空けて試し合成を始める。道ごとに 1 本だけ、別のスレッドで。"""
    with _lock:
        line = state.paths[path]
        now = _monotonic()
        if not line.down or not line.responding or line.probing:
            return
        if line.probed_at is not None and now - line.probed_at < _PROBE_INTERVAL_SEC:
            return
        last_ok, marks = dict(state.last_ok), set(state.marks)
    voice = _probe_voice(path, last_ok, marks)
    if voice is None:
        return
    with _lock:
        # 始めるのは見守りのスレッドだけなので、上で確かめてからここまでの間に、別の 1 本が始まることはない。
        line.probing = True
        line.probed_at = now
    threading.Thread(target=_run_probe, args=(state, path, voice), name=f"voice-probe-{path}", daemon=True).start()


def _probe_voice(path: str, last_ok: dict[str, int], marks: set[str]) -> str | None:
    """試し合成に使う声（slug）を選ぶ。

    studio:
      1. 候補（_PROBE_STUDIO_VOICES）のうち、最後に作れた声。ただし印があれば使わない
      2. 候補の順で、印の無い最初の声
      3. 全員に印があれば、候補の最初の声
    WHY 印のある声を飛ばす: その人の声の定義だけが壊れていると、試し合成が通らず、道が戻っても回復できない。

    Returns:
        声の slug。登録に、使える声が無ければ None（試し合成をしない。次に声が作れた時に回復する）
    """
    from .characters import get_all_characters

    usable = [char.slug for char in get_all_characters() if char.speaks and path_of(char.tts_provider) == path]
    if path == SENDER:
        return usable[0] if usable else None
    candidates = [slug for slug in _PROBE_STUDIO_VOICES if slug in usable]
    if not candidates:
        return None
    made = [slug for slug in candidates if slug in last_ok]
    latest = max(made, key=last_ok.__getitem__, default=None)
    if latest is not None and latest not in marks:
        return latest
    return next((slug for slug in candidates if slug not in marks), candidates[0])


def _run_probe(state: _State, path: str, voice: str) -> None:
    """短い決まった文を 1 回作り、音は捨てる。作れたら、合成の入口が道の回復にする。"""
    from . import tts
    from .characters import get_character

    try:
        char = get_character(voice)
        with tempfile.TemporaryDirectory(prefix="aibyss-voice-probe-") as out_dir:
            tts.synthesize(
                _PROBE_TEXT, provider=char.tts_provider, voice=char.tts_voice, speaker=char.slug,
                output_dir=out_dir, kind="probe",
            )
    except Exception as exc:  # noqa: BLE001 - 直っていないだけ。次の間隔でまた試す
        logger.info("試し合成は通りませんでした: path=%s voice=%s %s", path, voice, type(exc).__name__)
    finally:
        with _lock:
            state.paths[path].probing = False
