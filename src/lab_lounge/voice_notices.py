"""
voice_notices.py — 声が地上に届かないときの、声の知らせ

声の道（スタジオのマイクと、オクタメイドの送り出し）が不調のとき、決まった役が短く知らせる。
  - オクタメイドの声が届かない     → アルカが知らせる
  - スタジオの人の声が届かない     → オクタメイドが知らせる
届かなかった話の中身は、協働を頼んだキャラ（話し手）か、知らせる人が代わりに伝える。

責務:
  - 知らせに使う文を持つ（LLM への指示、話し手へ返す文、決まった言い方）
  - 文に、読む人から見た呼び方を入れる（characters.get_call_name の表）
  - 知らせを LLM で作り、配信に乗せてよいかを確かめ、声にして再生の列へ流す
  - 知らせの前に置く静けさの長さを決める（quiet_before、quiet_left。待つのは再生の側）
  - だれの声が、いつからいつまで鳴ったかを持つ（sounding、last_voice。静けさの長さと、判定の記録に使う）
  - 復旧の声の予約があれば、取って、鳴らして、始末する（play_reserved_recovery。鳴らす時は、呼ぶ側が決める）
しないこと:
  - いつ、だれが知らせるかを決めること（voice_paths の判定を読んで、呼ぶ側が決める）
  - 「知らせた」と帳簿に付けること（voice_paths.mark_told は、呼ぶ側）
  - 背景のスレッドを立てること（呼ばれたスレッドの中で、順に作って流す）

使い方::

    outlet = VoiceOutlet(output_dir=..., on_tts_chunk=..., status_manager=..., is_cancelled=flag.is_set)
    told = tell_voice_unheard("octamaid", "mimi", outlet)          # アルカが知らせる
    if told.spoken:
        answer = relay_first("mimi", "octamaid", told.speaker, response_text)
    else:
        answer = relay_untold("mimi", "octamaid", response_text)   # だれも知らせていない

知らせの文の確かめ（どれかに当たれば、その文は声にしない）:
  1. 声にできない（空、切れた JSON、拒否、出力の上限で切れた。協働の導入セリフと同じ基準）
  2. 言わせない言葉がある（仕組みの言葉と、確かめていない「正常」「戻りました」。一人の声だけのときは「不調」なども）
  3. オクタメイドの応答に、読み上げる行（SAY:）が無い
捨てたとき、アルカは話さず、オクタメイドは決まった言い方に替える。

ログ: 行の頭は「VOICE NOTICE」。知らせの本文と、渡された話の中身は、このモジュールのログには出さない
（LLM と合成の入口は、ほかの発話と同じように、本文の頭だけを手元のログに出す）。
"""

from __future__ import annotations

import logging
import math
import os
import re
import threading
import time
import unicodedata
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, Callable, Protocol

from . import degradation, voice_paths
from .character_status import CharacterStatus
from .characters import CharacterConfig, get_call_name, get_character, load_system_prompt

if TYPE_CHECKING:
    from .character_status import CharacterStatusManager
    from .tts import TTSResult

logger = logging.getLogger(__name__)

ARUKA = "aruka"
OCTAMAID = "octamaid"
RUKA = "ruka"

# 声が届かなかった人のカードに残す印。話し手（graph）と協働の相手（ask_character）が使う。
# V2 の /status は、metadata の項目をそのまま描く。
CARD_NOT_HEARD = "届いていません"
CARD_CUT_OFF = "途中で切れました"

# ─── 知らせに使う文 ───────────────────────────────────────────────
#
# 知らせる人と話し手の文は、続けて流れる 1 組として決めてある。言い回しを変えるときは、前後の文も一緒に読み直す。
# {…} と、文の中の「ルカ」は、_fill が、その文を読む人から見た呼び方に置き換える（さくらなら「ルカさん」）。
# SAY / LOG の形の文は、SAY の行だけを声にする。

# 話し手（協働を頼んだキャラ）へ返す文
RELAY_FIRST = """\
{協働の相手}は、スタジオであなたに答えました。あなたはその答えを聞いています。
ただし、その声は地上のアビスメイトとルカには届いていません。いま、{知らせた人}がそのことを知らせました。
次の順に話してください。
1. {協働の相手}の答えを、あなたの言葉で短く伝える。{協働の相手}が言っていないことは足さない。
2. そのあとで、あなた自身の考えを話す。どこからが自分の考えかが分かるように区切る。
声が届かない理由は言わないでください。{協働の相手}を責めないでください。
{協働の相手}の答え: {答えの中身}"""

RELAY_UNTOLD = """\
{協働の相手}は、スタジオであなたに答えました。あなたはその答えを聞いています。
ただし、その声は地上のアビスメイトとルカには届いていません。そのことは、まだ誰も知らせていません。
次の順に話してください。
1. {協働の相手}の声が地上に届いていないので、あなたが代わりに伝える、という意味の一言。
2. {協働の相手}の答えを、あなたの言葉で短く伝える。{協働の相手}が言っていないことは足さない。
3. そのあとで、あなた自身の考えを話す。どこからが自分の考えかが分かるように区切る。
声が届かない理由は言わないでください。{協働の相手}を責めないでください。
{協働の相手}の答え: {答えの中身}"""

RELAY_AGAIN = """\
{協働の相手}の声は、まだ地上に届いていません。アビスメイトにはすでに知らせてあります。
「{協働の相手}の声はまだ届いていないので、代わりに伝えます」という意味の一言を添えてから、
答えを短く伝え、そのあとで自分の考えを話してください。どこからが自分の考えかが分かるように区切ってください。
{協働の相手}の答え: {答えの中身}"""

# アルカへの指示
ARUKA_NOTICE = """\
{協働の相手}の声が、いま地上に届いていません。あなたはタブレットでそれを確かめました。
次の 3 つを、あなた自身の言葉で、2〜3 文で伝えてください。
1. {協働の相手}の声が地上に届いていないこと。
2. {協働の相手}は、スタジオでは答えていること。
3. {代弁するキャラ}に、その答えを代わりに伝えてほしいこと。
原因は分かっていません。原因や見通しは言わないでください。
あなたに渡されていない状態も言わないでください。
言い回しは毎回変えて構いません。責める言い方はしないでください。"""

ARUKA_ANSWER_FIRST = """\
{協働の相手}の声が、いま地上に届いていません。あなたはタブレットでそれを確かめました。
ルカが {協働の相手} に直接たずねたので、あなたが橋渡しをします。次の順に、短く話してください。
1. {協働の相手}の声が地上に届いていないこと。
2. {協働の相手}は、スタジオでは答えていること。
3. {協働の相手}の答えを、あなたの言葉で短く伝える。{協働の相手}が言っていないことは足さない。
原因や見通しは言わないでください。あなたに渡されていない状態も言わないでください。
{協働の相手}の答え: {答えの中身}"""

ARUKA_ANSWER_AGAIN = """\
{協働の相手}の声は、まだ地上に届いていません。アビスメイトにはすでに知らせてあります。
ルカが {協働の相手} に直接たずねたので、あなたが橋渡しをします。
「{協働の相手}の声はまだ届いていないので、代わりに伝えます」という意味の一言を添えてから、答えを短く伝えてください。
{協働の相手}が言っていないことは足さないでください。原因や見通しは言わないでください。
{協働の相手}の答え: {答えの中身}"""

ARUKA_ASKED = """\
{協働の相手}の声が、いま地上に届いていません。あなたはタブレットでそれを確かめました。
あなたが {協働の相手} にたずねたので、あなたがそのまま伝えます。次の順に、短く話してください。
1. {協働の相手}の声が地上に届いていないこと。
2. {協働の相手}は、スタジオでは答えていること。
3. {協働の相手}の答えを、あなたの言葉で短く伝える。{協働の相手}が言っていないことは足さない。
4. そのあとで、あなた自身の考えを話す。どこからが自分の考えかが分かるように区切る。
原因や見通しは言わないでください。あなたに渡されていない状態も言わないでください。
{協働の相手}の答え: {答えの中身}"""

# オクタメイドへの指示と、LLM を通さない決まった言い方
# スタジオのマイクの不調は、先に決まった一言（LINE_STUDIO_DOWN）を言い、続けて話の要点（OCTAMAID_STUDIO_REMARK）を
# 伝える。全部を 1 回で言う下の文は、オクタメイド自身がスタジオの人に聞いたとき（本人の答えが知らせを兼ねる）だけに使う。
OCTAMAID_STUDIO_DOWN = """\
スタジオのマイクが不調で、{話した人}の声が地上に届きませんでした。
SAY で、次の順に伝えてください。
1. スタジオのマイクが不調で、{話した人}の声が届いていないこと。
2. {話した人}の発言の要点。記録から 1〜2 文で読む。足さない。
3. ルカに対応を求める一言。
LOG には状態と確度を書いてください。症状は確定、原因は不明です。
{話した人}の発言: {発言の中身}"""

OCTAMAID_STUDIO_REMARK = """\
スタジオのマイクが不調で、{話した人}の声が地上に届きませんでした。そのことは、たったいまあなたが知らせました。
その続きとして、SAY で、次の順に伝えてください。
1. {話した人}の発言の要点。「{話した人}の発言を、記録から読みます」のように、だれの発言かが分かる言い方で始め、1〜2 文で読む。足さない。
2. ルカに対応を求める一言。
マイクが不調なことと、声が届いていないことは、もう言わないでください。
LOG には状態と確度を書いてください。症状は確定、原因は不明です。
{話した人}の発言: {発言の中身}"""

LINE_STUDIO_STILL_DOWN = """\
SAY: {話した人}の声は、まだ地上に届いていません。
LOG: 状態=マイク不調 / 確度=確定、原因は不明 (相談)"""

LINE_STUDIO_DOWN_AGAIN = """\
SAY: {話した人}の声が、また地上に届いていません。
LOG: 状態=マイク不調 / 確度=確定、原因は不明 (相談)"""

OCTAMAID_VOICE_MISSED = """\
スタジオのマイクが、{話した人}の声を拾えませんでした。マイクそのものは動いています。
SAY で、次の順に伝えてください。
1. スタジオのマイクが、{話した人}の声を拾えなかったこと。
2. {話した人}の発言の要点。記録から 1〜2 文で読む。足さない。
3. ルカに確認を求める一言。
「マイクが不調」「マイクが止まった」とは言わないでください。分かっているのは、この声を拾えなかったことだけです。
拾えなかった理由は言わないでください。
LOG には状態と確度を書いてください。起きたことは確定、原因は不明です。
{話した人}の発言: {発言の中身}"""

LINE_TARGET_MISSED = """\
SAY: スタジオのマイクが、{協働の相手}の声を拾えませんでした。{代弁するキャラ}、代わりに伝えてください。
LOG: 状態={協働の相手}の声を拾えず / 確度=確定、原因は不明 (相談)"""

LINE_STUDIO_DOWN = """\
SAY: スタジオのマイクが不調です。{話した人}の声が、地上に届いていません。
LOG: 状態=マイク不調 / 確度=確定、原因は不明 (相談)"""

LINE_STUDIO_REMARK = """\
SAY: 発言は、ディスプレイに残しています。ルカ、対応をお願いします。
LOG: 状態=マイク不調 / 確度=確定、原因は不明 (相談)"""

# 不調が続いている間の、2 回目からの要点。1 回目の文から、ルカへのお願いだけを外す（お願いは、もう伝わっている）。
OCTAMAID_STUDIO_REMARK_STILL = OCTAMAID_STUDIO_REMARK.replace(
    "2. ルカに対応を求める一言。\n", "ルカに対応を求めることは、もう伝えてあるので、言わないでください。\n",
)
LINE_STUDIO_REMARK_STILL = LINE_STUDIO_REMARK.replace("ルカ、対応をお願いします。", "")

LINE_VOICE_MISSED = """\
SAY: スタジオのマイクが、{話した人}の声を拾えませんでした。発言は、ディスプレイに残しています。ルカ、確認をお願いします。
LOG: 状態={話した人}の声を拾えず / 確度=確定、原因は不明 (相談)"""

LINE_VOICE_STILL_MISSED = """\
SAY: {話した人}の声を、まだ拾えていません。
LOG: 状態={話した人}の声を拾えず / 確度=確定、原因は不明 (相談)"""

LINE_SENDER_RECOVERED = """\
SAY: 送り出しが戻りました。
LOG: 状態=復旧 / 確度=確定 (えらい)"""

LINE_STUDIO_RECOVERED = """\
SAY: スタジオのマイクが戻りました。
LOG: 状態=復旧 / 確度=確定"""

# 同じ人の声が続けて拾えないときの指示。1 番だけを差し替え、ほかは 1 回目と同じにする。
_MISSED_FIRST = "1. スタジオのマイクが、{話した人}の声を拾えなかったこと。"
_MISSED_STILL = "1. {話した人}の声を、まだ拾えていないこと。"
OCTAMAID_VOICE_STILL_MISSED = OCTAMAID_VOICE_MISSED.replace(_MISSED_FIRST, _MISSED_STILL)

# ─── 言わせない言葉 ───────────────────────────────────────────────

# 配信で声にしない言葉。仕組みの言葉と、見張りの結果だけでは言い切れない言葉。
_BANNED_WORDS: tuple[str, ...] = (
    "エラー", "エンジン", "TTS", "VOICEVOX", "irodori", "LLM", "API", "サーバー", "コンテナ", "プロセス",
    "再起動", "ヘルスチェック", "HUD", "ack", "echo", "正常", "戻りました",
)
# 一人の声だけが拾えなかったときに、足して禁じる言葉。
# WHY: 分かっているのは「この声を拾えなかった」ことだけ。マイクが壊れたと言うと、事実より大きく伝わる。
_BANNED_FOR_ONE_VOICE: tuple[str, ...] = ("不調", "止まった")

# オクタメイドの応答の、行の目印。声にする文に残っていたら、取り出しに失敗している。
_OCTAMAID_LABELS = ("SAY:", "LOG:", "MODE:")

_DEFAULT_TIMEOUT_SEC = 8.0


# ─── 知らせの前の静けさ ────────────────────────────────────────────

# 最後の音が鳴り終わってから、知らせを鳴らすまでの、いちばん短い間（秒）。
# WHY: 声が聞こえたすぐ後に「声が届いていません」と言うと、いま聞こえた声のことに聞こえる。
QUIET_BEFORE_NOTICE_SEC = 3.0
# 「マイクが不調です」に続けて、同じ人が話の要点か「戻りました」を言うときの間（秒）。続きなので短い。
QUIET_BEFORE_REMARK_SEC = 1.0

# 知らせの最初の一切れを再生の列へ渡す間だけ、その前に置く間（秒）を入れる。run_loop が読んで、鳴らす直前に待つ。
# WHY 引数にしない: filler.ready_made_kind と同じ（on_tts_chunk の 4 つの引数を変えずに済む）。
quiet_before: ContextVar[float | None] = ContextVar("quiet_before", default=None)

# 時計。テストが差し替えて、待たずに確かめる。
_monotonic = time.monotonic


@dataclass(frozen=True)
class _Sound:
    """鳴らした声 1 つ。まだ鳴っていれば、ended_at は inf。"""

    speaker: str
    started_at: float
    ended_at: float = math.inf


# 最近の声を、鳴らし始めた順に持つ。last_voice が少し前 (判定にかかった時間だけ前) の様子を見られるだけの数があればよい。
_KEEP_SOUNDS = 32
_sounds: tuple[_Sound, ...] = ()
_sounds_lock = threading.Lock()  # 鳴らすスレッドは 1 つではない (再生の列、つなぎの言葉、挙手の一声)


def now() -> float:
    """quiet_left に渡す、今の時刻。"""
    return _monotonic()


@contextmanager
def sounding(speaker: str) -> Iterator[None]:
    """speaker の声を 1 つ鳴らす間を囲む。再生の列と、列を通らずに直接鳴らす声（つなぎの言葉、挙手の一声）の、鳴らす側が使う。

    例外で抜けたら、鳴らなかったことにする。音が出せなかっただけのときは例外にならない（audio_io.play_audio_file は
    False を返す）ので、すぐに鳴り終わった声として数える。
    """
    global _sounds
    sound = _Sound(speaker, _monotonic())
    with _sounds_lock:
        _sounds = (*_sounds, sound)[-_KEEP_SOUNDS:]
    ended = None
    try:
        yield
        ended = replace(sound, ended_at=_monotonic())
    finally:
        with _sounds_lock:
            _sounds = tuple(ended if s is sound else s for s in _sounds if s is not sound or ended is not None)


def last_voice(seconds_ago: float = 0.0) -> tuple[str | None, float | None]:
    """seconds_ago 秒前の時点で、直前に話していたのがだれで、その声が終わってから何秒たっていたか。

    その時点で鳴っていた声があれば、その人と 0 秒。まだだれも話していなければ (None, None)。
    """
    at = _monotonic() - seconds_ago
    begun = [sound for sound in _sounds if sound.started_at <= at]
    if not begun:
        return None, None
    last = max(begun, key=lambda sound: (sound.ended_at, sound.started_at))
    return last.speaker, max(0.0, at - last.ended_at)


def quiet_left(seconds: float, turn_started_at: float) -> float:
    """知らせの前の間が、あと何秒足りないか。足りていれば 0。

    Args:
        seconds:         置きたい間
        turn_started_at: ターンの頭の時刻（now()）。このターンでまだ何も鳴っていなければ、ここから数える
    """
    ended_at = max((sound.ended_at for sound in _sounds if sound.ended_at < math.inf), default=-math.inf)
    return max(0.0, max(ended_at, turn_started_at) + seconds - _monotonic())


# ─── 声の出し先と、結果 ───────────────────────────────────────────


@dataclass(frozen=True)
class VoiceOutlet:
    """声の出し先。協働の背景のスレッドからも呼ぶので、contextvars に頼らず、呼ぶ側がまとめて渡す。

    Attributes:
        output_dir:     音声ファイルの置き場所
        on_tts_chunk:   再生の列へ渡す関数 (audio_url, chunk_text, is_last, slug)。None なら列には入れない。
                        False を返せば、列に入れずに捨てた印で、取り消しと同じ (カードは、捨てた側が戻しておく)
        on_pose_ready:  立ち絵の予約の関数 (slug, pose)。最初のチャンクの直前に呼ぶ。None なら予約しない
        status_manager: 話す人のカードを、文つきの TALKING にする先。None なら触らない
        is_cancelled:   取り消されたか（挙手の却下など）を返す関数。None なら取り消しなし
        may_start:      最初のチャンクができた時に、カードも列も変える前に 1 回だけ呼ぶ関数。待ってもよい。
                        False を返せば取り消しと同じ。None なら、できしだい流す
    """

    output_dir: str
    on_tts_chunk: Callable[[str, str, bool, str], bool | None] | None = None
    on_pose_ready: Callable[[str, str], None] | None = None
    status_manager: "CharacterStatusManager | None" = None
    is_cancelled: Callable[[], bool] | None = None
    may_start: Callable[[], bool] | None = None

    def cancelled(self) -> bool:
        """取り消されていれば True。"""
        return self.is_cancelled is not None and bool(self.is_cancelled())


@dataclass(frozen=True)
class NoticeResult:
    """知らせ 1 回の結果。

    Attributes:
        speaker:   知らせる役の slug
        text:      声にした文（tts.done に載せる）。途中で切れたら、列に入った所まで。話さなかったら空文字
        source:    "llm"（その場で作った文）か "fixed"（決まった言い方）
        reason:    最後まで話せなかった理由の種類。最後まで話せたら None
                     "unregistered" 知らせる役が登録にない / "path_down" 知らせる役の声の道も不調 /
                     "unfilled" 名前か中身を入れられない / "cancelled" 取り消された /
                     "llm_off" 本物の LLM を使わない設定 / "llm_error" LLM の失敗（時間切れを含む） /
                     "unspeakable" 声にできない応答 / "banned_word" 言わせない言葉 / "no_say_line" SAY: が無い /
                     "synth_failed" 合成の失敗
        discarded: LLM の文をあきらめて決まった言い方に替えたときの、あきらめた理由の種類。替えていなければ None
        pose:      LLM が選んだ立ち絵（無ければ None）
        tts:       合成の結果。最後まで作れなかったら None
    """

    speaker: str
    text: str = ""
    source: str = "llm"
    reason: str | None = None
    discarded: str | None = None
    pose: str | None = None
    tts: "TTSResult | None" = None

    @property
    def spoken(self) -> bool:
        """声が届き始めたか（1 チャンクでも列に入ったか）。途中で切れたときも True（reason も入る）。"""
        return bool(self.text)

    def followed_by(self, rest: "NoticeResult") -> "NoticeResult":
        """続けて話した 2 つを、1 つの結果にまとめる（tts.done は 1 ターンに 1 つなので）。話せなかった分は入れない。"""
        if not rest.spoken:
            return self
        tts = rest.tts
        if self.tts is not None and tts is not None:
            tts = replace(
                tts, duration_ms=self.tts.duration_ms + tts.duration_ms,
                chunk_audio_urls=[*self.tts.chunk_audio_urls, *tts.chunk_audio_urls],
            )
        return replace(rest, text=self.text + rest.text, tts=tts)


@dataclass(frozen=True)
class _Script:
    """声にする前の 1 本。voiced は合成へ渡す文字列（JSON のままのこともある）、text は聞こえる文。"""

    voiced: str
    text: str
    pose: str | None = None


class _NotSpoken(Exception):
    """知らせを作るのをやめた。kind は NoticeResult.reason の種類。本文は入れない（ログに出るため）。"""

    def __init__(self, kind: str) -> None:
        super().__init__(kind)
        self.kind = kind


# ─── 名前と中身を入れる ───────────────────────────────────────────

# {…} か、地の「ルカ」。「アルカ」の中の「ルカ」には当てない。
_BLANK = re.compile(r"\{([^{}]*)\}|(?<!ア)ルカ")


def _plain(content: str) -> str:
    """届かなかった話から、聞こえるはずだった文だけを取り出す（JSON の response、オクタメイドなら SAY の行）。"""
    from .tts import _extract_say_lines, _parse_voicepeak_json

    return _extract_say_lines(_parse_voicepeak_json(content or "")[0]).strip()


def _fill(template: str, reader: str, people: dict[str, str], contents: dict[str, str] | None = None) -> str:
    """文の {…} と「ルカ」を、読む人から見た呼び方と、話の中身で埋める。

    WHY 1 回の置き換えで済ませる: 中身を先に入れてから名前を置き換えると、話の中身に出てくる「ルカ」や {…} まで
    書き換えてしまう。

    Args:
        template: 上の文の 1 つ
        reader:   その文を読む人の slug（LLM へ渡すならそのキャラ、決まった言い方なら話すオクタメイド）
        people:   {…} の名前 → 相手の slug
        contents: {…} の名前 → 話の中身（_plain を通したもの）

    Raises:
        _NotSpoken: 埋められない {…} がある、登録にない人、または中身が空（"unfilled"）。
                    空のまま LLM へ渡すと、言っていないことを作って伝えかねない
    """
    contents = contents or {}

    def value(match: re.Match) -> str:
        blank = match.group(1)
        if blank is None:
            return get_call_name(reader, RUKA)
        if blank in people:
            return get_call_name(reader, people[blank])
        return contents[blank]

    if not all(contents.values()):
        raise _NotSpoken("unfilled")
    try:
        return _BLANK.sub(value, template)
    except KeyError:
        raise _NotSpoken("unfilled") from None


# ─── 話し手へ返す文 ───────────────────────────────────────────────


def _reply(template: str, reader: str, people: dict[str, str], contents: dict[str, str]) -> str | None:
    """話し手（道具を呼んだキャラ）へ返す文を作る。作れなければ None。"""
    try:
        return _fill(template, reader, people, {name: _plain(text) for name, text in contents.items()})
    except _NotSpoken as stop:
        logger.warning("VOICE NOTICE reader=%s result=no_reply reason=%s", reader, stop.kind)
        return None


def relay_first(reader: str, target: str, teller: str, answer: str) -> str | None:
    """協働の相手の声が届かず、だれかが知らせた直後に、話し手へ返す文。

    Args:
        reader: 話し手（協働を頼んだキャラ）の slug
        target: 声が届かなかった相手の slug
        teller: 知らせた人の slug（アルカかオクタメイド）
        answer: 相手の答え。LLM の応答のままでよい（聞こえるはずだった文だけを取り出して使う）

    Returns:
        返す文。名前や中身を入れられなければ None（呼ぶ側は、今までの文を返す）
    """
    return _reply(RELAY_FIRST, reader, {"協働の相手": target, "知らせた人": teller}, {"答えの中身": answer})


def relay_untold(reader: str, target: str, answer: str) -> str | None:
    """協働の相手の声が届かず、だれも知らせられなかったときに、話し手へ返す文。引数と戻り値は relay_first と同じ。"""
    return _reply(RELAY_UNTOLD, reader, {"協働の相手": target}, {"答えの中身": answer})


def relay_again(reader: str, target: str, answer: str) -> str | None:
    """もう知らせたあとで、まだ相手の声が届かないときに、話し手へ返す文。引数と戻り値は relay_first と同じ。

    話し手がアルカのときも、2 回目以降はこの文を使う。
    """
    return _reply(RELAY_AGAIN, reader, {"協働の相手": target}, {"答えの中身": answer})


def aruka_asked(target: str, answer: str) -> str | None:
    """アルカ自身が聞いた相手の声が届かなかったときに、アルカへ返す文（1 回目）。知らせも答えもアルカが話す。"""
    return _reply(ARUKA_ASKED, ARUKA, {"協働の相手": target}, {"答えの中身": answer})


def octamaid_asked(target: str, answer: str, *, path_down: bool) -> str | None:
    """オクタメイド自身が聞いたスタジオの人の声が届かなかったときに、オクタメイドへ返す文。

    Args:
        target:    声が届かなかった人の slug
        answer:    その人の答え
        path_down: スタジオのマイクごと不調なら True、その人の声だけなら False
    """
    template = OCTAMAID_STUDIO_DOWN if path_down else OCTAMAID_VOICE_MISSED
    return _reply(template, OCTAMAID, {"話した人": target}, {"発言の中身": answer})


# ─── 知らせる ─────────────────────────────────────────────────────


def tell_voice_unheard(target: str, relayer: str, outlet: VoiceOutlet) -> NoticeResult:
    """協働の相手（オクタメイド）の声が届かないことを、アルカが知らせる（1 回目だけ）。作れなければ話さない。

    Args:
        target:  声が届かなかった相手の slug
        relayer: 答えを代わりに伝えるキャラ（協働を頼んだ話し手）の slug
        outlet:  声の出し先
    """
    return _tell(ARUKA, ARUKA_NOTICE, {"協働の相手": target, "代弁するキャラ": relayer}, "", outlet)


def tell_answer(target: str, answer: str, outlet: VoiceOutlet, *, again: bool = False) -> NoticeResult:
    """ルカが直接聞いた相手（オクタメイド）の声が届かないとき、アルカが知らせて、答えも伝える。作れなければ話さない。

    Args:
        target: 声が届かなかった相手の slug
        answer: その人の答え
        outlet: 声の出し先
        again:  もう知らせたあとなら True
    """
    template = ARUKA_ANSWER_AGAIN if again else ARUKA_ANSWER_FIRST
    return _tell(ARUKA, template, {"協働の相手": target}, answer, outlet, content_name="答えの中身")


def say_studio_down(speaker: str, outlet: VoiceOutlet) -> NoticeResult:
    """スタジオのマイクが不調で話し手の声が届かないことを、オクタメイドが決まった一言で知らせる（1 回目だけ）。

    LLM を通さないので、話し手の答えができる前にも言える。話の中身は、続けて tell_studio_remark が伝える。
    """
    return _say(LINE_STUDIO_DOWN, {"話した人": speaker}, outlet)


def tell_studio_remark(speaker: str, remark: str, outlet: VoiceOutlet, *, still: bool = False) -> NoticeResult:
    """say_studio_down か say_studio_still_down に続けて、オクタメイドが発言の要点を伝え、ルカに対応を求める。

    起きたことは、もう言わない。

    Args:
        speaker: 声が届かなかった話し手の slug
        remark:  その人の発言
        outlet:  声の出し先
        still:   「まだ届いていません」に続けて言うなら True。要点だけにして、ルカに対応を求めない
    """
    return _tell(
        OCTAMAID, OCTAMAID_STUDIO_REMARK_STILL if still else OCTAMAID_STUDIO_REMARK, {"話した人": speaker}, remark, outlet,
        content_name="発言の中身", fallback=LINE_STUDIO_REMARK_STILL if still else LINE_STUDIO_REMARK,
        quiet=QUIET_BEFORE_REMARK_SEC,
    )


def tell_voice_missed(speaker: str, remark: str, outlet: VoiceOutlet, *, again: bool = False) -> NoticeResult:
    """一人の声だけ拾えなかったことを、オクタメイドが知らせて、発言の要点も伝える。

    Args:
        speaker: 声が届かなかった話し手の slug
        remark:  その人の発言
        outlet:  声の出し先
        again:   同じ人の分を、もう知らせたあとなら True
    """
    return _tell(
        OCTAMAID, OCTAMAID_VOICE_STILL_MISSED if again else OCTAMAID_VOICE_MISSED, {"話した人": speaker}, remark, outlet,
        content_name="発言の中身", fallback=LINE_VOICE_STILL_MISSED if again else LINE_VOICE_MISSED,
        banned=_BANNED_WORDS + _BANNED_FOR_ONE_VOICE,
    )


def say_studio_still_down(speaker: str, outlet: VoiceOutlet, *, again: bool = False) -> NoticeResult:
    """スタジオのマイクの不調が続いていることを、オクタメイドが決まった一言で言う（鳴らすかは呼ぶ側が決める）。

    Args:
        speaker: 声が届かなかった話し手の slug
        outlet:  声の出し先
        again:   「戻りました」と言った後に、また壊れたなら True（「まだ」ではなく「また」と言う）
    """
    return _say(LINE_STUDIO_DOWN_AGAIN if again else LINE_STUDIO_STILL_DOWN, {"話した人": speaker}, outlet)


def say_target_missed(target: str, relayer: str, outlet: VoiceOutlet) -> NoticeResult:
    """協働の相手（スタジオの人）の声だけ拾えなかったことを、オクタメイドが決まった言い方で知らせる（1 回目だけ）。

    Args:
        target:  声が届かなかった相手の slug
        relayer: 答えを代わりに伝えるキャラの slug
        outlet:  声の出し先
    """
    return _say(LINE_TARGET_MISSED, {"協働の相手": target, "代弁するキャラ": relayer}, outlet)


def say_recovery(path: str, outlet: VoiceOutlet) -> NoticeResult:
    """声の道が直ったことを、オクタメイドが決まった言い方で知らせる。

    予約は見ない。予約を取って始末までするのは play_reserved_recovery。

    Args:
        path:   直った道（voice_paths.STUDIO か SENDER）
        outlet: 声の出し先

    Raises:
        KeyError: 知らない道
    """
    line = {voice_paths.STUDIO: LINE_STUDIO_RECOVERED, voice_paths.SENDER: LINE_SENDER_RECOVERED}[path]
    return _say(line, {}, outlet, kind="recovery", quiet=None)


def play_reserved_recovery(path: str, outlet: VoiceOutlet, *, made_at: int | None = None) -> NoticeResult | None:
    """復旧の声の予約があれば、取って、鳴らして、始末する。無ければ何もしない。

    いつ鳴らすかは、呼ぶ側が決める（ターンの最初と最後は run_loop、オクタメイドが答える直前は ask_character）。
    例外は外へ出さない。

    始末（voice_paths の予約）:
      - 話せた:       鳴らした（1 つの不調で 1 回だけ）
      - 取り消された: 次のターンへ持ち越す
      - それ以外:     捨てる（送り出しが使えないなど。次に回復した時に予約し直される）。made_at を渡したときは、
                      捨てずに残す（答えの前に言う形なので、ターンの終わりにもう一度言える）

    Args:
        path:    直った道（voice_paths.STUDIO か SENDER）
        outlet:  声の出し先
        made_at: 直った印になる声ができた時の番号（voice_paths.claim_recovery と同じ）

    Returns:
        鳴らそうとした結果。予約が無かったか、思わぬ例外なら None
    """
    if not voice_paths.claim_recovery(path, made_at):
        return None
    settle = voice_paths.drop_recovery if made_at is None else voice_paths.release_recovery
    try:
        result = say_recovery(path, outlet)
        if result.spoken:
            settle = voice_paths.mark_recovery_played
        elif result.reason == "cancelled":
            settle = voice_paths.release_recovery
        return result
    except Exception as exc:  # noqa: BLE001 - 復旧の声が鳴らないだけで、届いた話のターンを落とさない
        logger.warning("VOICE NOTICE speaker=%s recovery_exception=%s", OCTAMAID, type(exc).__name__)
        return None
    finally:
        # 取った予約を、どの道でも必ず始末する。残すと、次の予約が立たなくなる。
        settle(path)


# ─── 答えを待つ間の知らせ ──────────────────────────────────────────


class WaitingNotice(Protocol):
    """答えを待つ間に「スタジオのマイクが不調です」と言う役（run_loop が作る）。"""

    def settle(self) -> NoticeResult | None:
        """まだ作り始めていなければ、やめさせる。作っている途中なら、列に入るまで待つ。言ったなら、その結果を返す。

        言った後に直っていて「戻りました」を作っている途中なら、それもやめさせる。
        """


# このターンの、答えを待つ間の知らせ役。いなければ None。
waiting_notice: ContextVar[WaitingNotice | None] = ContextVar("waiting_notice", default=None)


# 再生の列に入っている声が、全部鳴り終わるまで待つ関数（run_loop が渡す）。返すのは、待てたか（ターンが
# 終わっていれば False）。渡されていなければ None。
wait_until_played: ContextVar[Callable[[], bool] | None] = ContextVar("wait_until_played", default=None)


def settle_waiting_notice() -> NoticeResult | None:
    """答えを待つ間の知らせを片づける。話し手の声が届かなかったと分かって、次に何を言うかを決める前に呼ぶ。

    WHY: 片づけずに決めると、同じ知らせを 2 回言ったり、続きの要点が先に並んだりする。

    Returns:
        このターンで、答えを待つ間に言った知らせ。言っていなければ None
    """
    notice = waiting_notice.get()
    return notice.settle() if notice is not None else None


# ─── 作る、確かめる ───────────────────────────────────────────────


def _tell(
    speaker: str, template: str, people: dict[str, str], content: str, outlet: VoiceOutlet, *,
    content_name: str | None = None, fallback: str | None = None, banned: tuple[str, ...] = _BANNED_WORDS,
    quiet: float = QUIET_BEFORE_NOTICE_SEC,
) -> NoticeResult:
    """LLM で知らせを作り、確かめて、声にする。

    Args:
        speaker:      知らせる人の slug
        template:     LLM への指示の文
        people:       指示の {…} の名前 → 相手の slug
        content:      届かなかった話（content_name が None なら使わない）
        content_name: 話の中身を入れる {…} の名前
        fallback:     LLM で作れないときの、決まった言い方。None なら話さない
        banned:       言わせない言葉
        quiet:        知らせの前に置く間（秒）
    """
    discarded = None
    try:
        character = _ready_speaker(speaker, outlet)
        plain = _plain(content) if content_name else ""
        try:
            instruction = _fill(template, speaker, people, {content_name: plain} if content_name else None)
            script = _compose(character, instruction, plain, banned)
            source = "llm"
        except _NotSpoken as stop:
            if fallback is None:
                raise
            discarded = stop.kind
            script, source = _fixed_script(fallback, people), "fixed"
    except _NotSpoken as stop:
        return _finish(NoticeResult(speaker, reason=stop.kind, discarded=discarded))
    return _finish(_speak(character, script, outlet, kind="notice", source=source, quiet=quiet, discarded=discarded))


def _say(
    line: str, people: dict[str, str], outlet: VoiceOutlet, *,
    kind: str = "notice", quiet: float | None = QUIET_BEFORE_NOTICE_SEC,
) -> NoticeResult:
    """オクタメイドの決まった言い方を、LLM を通さずに声にする。"""
    try:
        character = _ready_speaker(OCTAMAID, outlet)
        script = _fixed_script(line, people)
    except _NotSpoken as stop:
        return _finish(NoticeResult(OCTAMAID, source="fixed", reason=stop.kind))
    return _finish(_speak(character, script, outlet, kind=kind, source="fixed", quiet=quiet))


def _ready_speaker(slug: str, outlet: VoiceOutlet) -> CharacterConfig:
    """知らせる人が話せるかを、LLM も合成も試す前に確かめる。

    Raises:
        _NotSpoken: 登録にない（アルカを外した構成など）、声の道が不調、または取り消された
    """
    try:
        character = get_character(slug)
    except KeyError:
        raise _NotSpoken("unregistered") from None
    path = voice_paths.path_of(character.tts_provider)
    if path is not None and voice_paths.is_down(path):
        raise _NotSpoken("path_down")
    if outlet.cancelled():
        raise _NotSpoken("cancelled")
    return character


def _fixed_script(line: str, people: dict[str, str]) -> _Script:
    """決まった言い方（SAY / LOG）に名前を入れ、SAY の行だけを取り出す。"""
    text = _plain(_fill(line, OCTAMAID, people))
    return _Script(voiced=text, text=text)


def _compose(character: CharacterConfig, instruction: str, content: str, banned: tuple[str, ...]) -> _Script:
    """知らせる人自身のモデルと人格の指示で文を作り、配信に乗せてよいかを確かめる。

    Args:
        character:   知らせる人
        instruction: 名前と中身を入れた指示
        content:     渡した話の中身（この中にある言葉は、言わせない言葉に数えない）
        banned:      言わせない言葉

    Raises:
        _NotSpoken: 作れなかった、または使えない文だった
    """
    from .llm import call_llm
    from .mcp_servers.ask_character import _intro_problem  # WHY ここで: 協働の道具も、このモジュールを読むため（互いに読み合う）
    from .pipeline import _get_llm_mode
    from .tts import _parse_voicepeak_json

    use_real, provider, model = _get_llm_mode(character)
    if not use_real:
        raise _NotSpoken("llm_off")  # ダミーの LLM で動かしているときに、課金の要る呼び出しをしない
    try:
        result = call_llm(
            instruction,
            model=model,
            provider=provider,
            system_prompt=load_system_prompt(character),
            caller_slug=character.slug,
            timeout=_notice_timeout_sec(),
            # 再試行しない。知らせは早さが大事で、遅れて鳴ると話の流れを切る。
            # WHY google だけ 1: google genai は 0 を「既定の回数だけ再試行する」と読む（1 が「1 回だけ」）。
            max_retries=1 if provider == "google" else 0,
        )
        raw = result.text.strip()
        problem = _intro_problem(result, raw)
    except Exception as exc:  # noqa: BLE001 - 知らせを作れないだけで、ターンを落とさない
        # 例外の文は出さない（渡した中身が混ざりうる）。型の名前で、時間切れかどうかは分かる。
        logger.warning("VOICE NOTICE speaker=%s llm_exception=%s", character.slug, type(exc).__name__)
        raise _NotSpoken("llm_error") from None
    if problem is not None:
        raise _NotSpoken("unspeakable")

    if character.slug == OCTAMAID:
        text = _plain(raw)
        # WHY 取り出した後の文も見る: 取り出しは、SAY: の行が無い（か空の）とき全文を返す。そのまま声にすると、
        #     画面用の LOG まで読み上げる。
        if "SAY:" not in raw or any(label in text for label in _OCTAMAID_LABELS):
            raise _NotSpoken("no_say_line")
        script = _Script(voiced=text, text=text, pose=_parse_voicepeak_json(raw)[3])
    else:
        text, _, _, pose = _parse_voicepeak_json(raw)
        # voiced は応答のまま渡す。話す速さと表情（speed、pose）を、合成の側が JSON から読むため。
        script = _Script(voiced=raw, text=text.strip(), pose=pose)
    if _has_banned_word(script.text, content, banned):
        raise _NotSpoken("banned_word")
    return script


def _has_banned_word(text: str, content: str, banned: tuple[str, ...]) -> bool:
    """声になる文に、言わせない言葉があるか。渡した話の中身に初めからある言葉は数えない。

    WHY 中身を除く: 知らせは、届かなかった話の要点も伝える。話題が「API」や「エラー」だと、正しく伝えた知らせまで
    捨ててしまう。
    """
    return any(_mentions(text, word) and not _mentions(content, word) for word in banned)


def _mentions(text: str, word: str) -> bool:
    """文に言葉があるか。全角と半角、大文字と小文字はそろえて比べる。

    英字の言葉は、単語として当てる（"feedback" の中の "ack" や、"echoes" の中の "echo" には当てない）。
    WHY \\b を使わない: Python の \\b は日本語も単語の文字とみなすので、「APIが」の API に当たらない。
    """
    text, word = _normalized(text), _normalized(word)
    if word.isascii():
        return re.search(rf"(?<![a-z0-9]){re.escape(word)}(?![a-z0-9])", text) is not None
    return word in text


def _normalized(text: str) -> str:
    """全角と半角、大文字と小文字をそろえる。"""
    return unicodedata.normalize("NFKC", text).casefold()


def _notice_timeout_sec() -> float:
    """知らせの LLM の時間切れ（秒）。壊れた値と 0 以下は既定（8 秒）に戻す。

    WHY 例外にしない: 声の失敗の後始末の中で読む。壊れた値そのものは、起動の点検（preflight）が知らせる。
    """
    try:
        value = float(os.environ.get("L2_VOICE_NOTICE_TIMEOUT_SEC", _DEFAULT_TIMEOUT_SEC))
    except ValueError:
        return _DEFAULT_TIMEOUT_SEC
    return value if math.isfinite(value) and value > 0 else _DEFAULT_TIMEOUT_SEC


# ─── 声にする ─────────────────────────────────────────────────────


def _speak(
    character: CharacterConfig, script: _Script, outlet: VoiceOutlet, *,
    kind: str, source: str, quiet: float | None, discarded: str | None = None,
) -> NoticeResult:
    """1 本を合成し、できたチャンクから再生の列へ流す。quiet は、最初の一切れの前に置く間（秒。None なら置かない）。

    カードを TALKING にするのは、最初のチャンクを列に入れる直前。READY へ戻すのは、ふだんは再生の側
    （is_last のチャンクを鳴らし終えたとき）。最後のチャンクが列に入らなかったときだけ、ここで戻す。
    """
    from .tts import synthesize

    slug = character.slug
    queued: list[str] = []
    state = {"talking": False, "last": False, "cancelled": False}

    def on_chunk(url: str, chunk_text: str, is_last: bool, _speaker: str) -> None:
        # 合成は途中で止められないので、列に入れる直前に毎回見る。
        may_start = outlet.may_start if not state["talking"] else None
        if state["cancelled"] or outlet.cancelled() or (may_start is not None and not may_start()):
            state["cancelled"] = True
            return
        if not state["talking"]:
            state["talking"] = True
            if outlet.on_pose_ready is not None and script.pose:
                _quietly(slug, "pose", outlet.on_pose_ready, slug, script.pose)
            _set_status(outlet, slug, CharacterStatus.TALKING, {"pose": script.pose, "text": script.text})
        if outlet.on_tts_chunk is not None:
            mark = quiet_before.set(None if queued else quiet)
            try:
                accepted = outlet.on_tts_chunk(url, chunk_text, is_last, slug)
            finally:
                quiet_before.reset(mark)
            if accepted is False:
                # 上で見てから渡すまでの間に、取り消された。だれも聞いていないので、話したことにしない。
                state["cancelled"], state["talking"] = True, False
                return
        queued.append(chunk_text)
        state["last"] = state["last"] or is_last

    if outlet.cancelled():
        return NoticeResult(slug, source=source, reason="cancelled", discarded=discarded, pose=script.pose)
    watched = voice_paths.path_of(character.tts_provider) is not None
    tts_result, reason = None, None
    try:
        tts_result = synthesize(
            script.voiced,
            provider=character.tts_provider,
            voice=character.tts_voice,
            speaker=slug,
            output_dir=outlet.output_dir,
            on_chunk_ready=on_chunk,
            kind=kind,
        )
        if not watched:
            degradation.record_ok("tts_error")
    except Exception as exc:  # noqa: BLE001 - 知らせが鳴らないだけで、ターンを落とさない
        reason = "synth_failed"
        logger.warning("VOICE NOTICE speaker=%s synth_exception=%s", slug, type(exc).__name__)
        # 見張る声の帯は、合成の入口が voice_paths に渡して出す。見張らない声（VOICEPEAK など）だけ、ここで数える。
        if not watched:
            degradation.record_failure(
                "tts_error", model=character.tts_provider, status=degradation.http_status_of(exc),
            )
    if state["cancelled"]:
        tts_result, reason = None, "cancelled"
    if state["talking"] and not state["last"]:
        _set_status(outlet, slug, CharacterStatus.READY)
    return NoticeResult(
        slug,
        # 全部流せたら元の文を、途中で切れたら列に入った所までを載せる（聞こえなかった文を、話したことにしない）。
        text=script.text if reason is None else "".join(queued),
        source=source, reason=reason, discarded=discarded, pose=script.pose, tts=tts_result,
    )


def _set_status(outlet: VoiceOutlet, slug: str, status: CharacterStatus, metadata: dict[str, Any] | None = None) -> None:
    """話す人のカードを変える。失敗しても声は止めない。"""
    if outlet.status_manager is not None:
        _quietly(slug, "status", outlet.status_manager.set_status, slug, status, metadata=metadata)


def _quietly(slug: str, what: str, fn: Callable[..., None], *args: Any, **kwargs: Any) -> None:
    """表示まわりの関数を呼ぶ。例外は型の名前だけをログに残し、声を続ける。"""
    try:
        fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001
        logger.warning("VOICE NOTICE speaker=%s %s_exception=%s", slug, what, type(exc).__name__)


def _finish(result: NoticeResult) -> NoticeResult:
    """結果を 1 行のログに残して返す。本文は載せない。"""
    trouble = result.reason or result.discarded
    logger.log(
        logging.WARNING if trouble else logging.INFO,
        "VOICE NOTICE speaker=%s spoken=%s source=%s reason=%s discarded=%s",
        result.speaker, result.spoken, result.source, result.reason or "-", result.discarded or "-",
    )
    return result
