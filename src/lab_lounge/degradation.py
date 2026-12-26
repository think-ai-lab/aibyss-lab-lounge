"""
degradation.py — 劣化の数え方と、V2 の /status への知らせ（system.degraded）

責務:
  - LLM / TTS / OBS / Redis の失敗を種類ごとに数え、連続の回数を system.degraded として送る
  - 送る頻度を抑える。C2 はすべてのイベントを保存するので、1 種類あたり 1 分に 1 件ほどにする
  - 例外の本文は受け取らない。payload は kind / count / model / status の 4 項目だけ
    （例外の文面には API の応答や発話の断片が混ざりうる。C2 の正史に残るので入れない）

使い方（run_loop が起動時に 1 回 configure し、各経路が record_* を呼ぶ）::

    from lab_lounge import degradation

    degradation.configure(publisher)   # publisher(event_type, payload) -> None。セッション ID は呼び出し側が閉じ込める
    degradation.clear_leftovers()      # 起動時に 1 回。前の L2 が残した帯を消す
    degradation.tick()                  # ターンの頭で
    degradation.record_failure("router_none", model="claude-haiku-4-5", status=429)
    degradation.record_ok("router_none")

送る頻度:
  - 失敗が始まったとき（0 → 1）と回復（count 0）は、すぐ送る
  - 失敗が続く間は、同じ種類で 30 秒に 1 回まで
  - router_none と filler_none は 2 回続いてから送る（1 回だけの失敗は普段も起きうるので、帯を出さない）
  - tick() は、続いている種類を 60 秒ごとに送り直す（V2 は 180 秒更新の無い帯を消すので、続いている間は残す）
  - publish_fail は Redis が止まっている間は送らない（送れないので、記録だけ）。戻って最初の publish が
    通った後に、回数を 1 回だけ送る。回復の 0 は送らない（V2 の 180 秒の失効で消える）
  - publisher を登録する前に記録した失敗（起動の途中など）は、登録した時点で送る（configure）
  - 起動のときは、続いていない種類の count 0 を 1 回ずつ送る（clear_leftovers）

スレッド:
  - 録音、再生、Dispatcher、Agent の各スレッドから呼ばれる。状態はロック 1 本で守る
  - publish はロックの外で行い、例外を外へ出さない（帯のために配信のターンを止めない）
  - degradation 自身の publish の中で起きた bus の失敗と成功は、publish_fail に数えない（再入しない）

このモジュールは標準ライブラリだけに依存する。bus.py が import の時点で読むので、重い依存を持ち込まない。
"""

from __future__ import annotations

import logging
import re
import threading
import time
from dataclasses import dataclass
from typing import Callable

logger = logging.getLogger(__name__)

# system.degraded の type。V2 はこの type だけを /status の帯に使う。
EVENT_TYPE = "system.degraded"

# 劣化の種類（payload.kind）。V2 が受け取る種類と同じ 13 種。V2 は、知らない種類を捨てる。
KINDS: tuple[str, ...] = (
    "router_none",       # router の LLM（宛先・意図・承認の判定）が答えを返さなかった
    "filler_none",       # filler の LLM（待ち時間の独り言）が答えを返さなかった
    "agent_fallback",    # Agent（道具つき）の道が失敗し、道具なしの単一ノードへ回った
    "collab_error",      # 協働（ask_character）の相手が答えられなかった
    "empty_response",    # 話す本文が空のまま生成が終わった
    "refusal",           # モデルが応答を拒んだ
    "tts_error",         # 音声合成に失敗した（voice_paths が見張らない声だけ。VOICEPEAK など）
    "pipeline_error",    # ターンが例外で終わった（run_loop の最後の砦）
    "publish_fail",      # Redis への publish に失敗した
    "obs_disconnected",  # OBS に繋がらない
    # 声の道の 3 種。出し入れするのは voice_paths だけ（ほかの所から record_* を呼ばない）。
    "voice_studio_down",    # スタジオのマイク（irodori）が不調。model は irodori_vd
    "voice_sender_down",    # オクタメイドの送り出し（VOICEVOX）が不調。model は voicevox
    "voice_studio_missed",  # スタジオのマイクが、一人の声だけ拾えない。model は声のキー（キャラの slug）
)
_KIND_SET = frozenset(KINDS)

# 何回続いたら送り始めるか（既定は 1 回目から）。
_SEND_AFTER: dict[str, int] = {"router_none": 2, "filler_none": 2}
# 失敗が続く間、同じ種類を送り直す最短の間隔（秒）。
_MIN_INTERVAL_SEC = 30.0
# tick() が、続いている種類を送り直す間隔（秒）。V2 の失効（180 秒）より十分短くする。
_TICK_INTERVAL_SEC = 60.0

# model に許す文字と長さ。モデル ID（claude-haiku-4-5、models/gemini-3.1-flash-lite など）が通る形だけ。
# WHY: model は呼び出し側の設定（env）から来る。崩れた値や発話の混入を C2 に残さないよう、形の合わないものは null にする。
_MODEL_PATTERN = re.compile(r"[A-Za-z0-9._:/-]+")
_MODEL_MAX_CHARS = 64

Publisher = Callable[[str, dict], None]


@dataclass
class _Streak:
    """1 種類の、いま続いている失敗。

    Attributes:
        count:   連続の回数
        model:   直近の失敗のモデル ID（形を整えた後）
        status:  直近の失敗の HTTP status
        sent_at: この連続で最後に送った時刻（time.monotonic）。None なら、まだ 1 度も送っていない
    """

    count: int = 0
    model: str | None = None
    status: int | None = None
    sent_at: float | None = None


_lock = threading.Lock()
_streaks: dict[str, _Streak] = {}
_publisher: Publisher | None = None
# degradation 自身の publish の最中かどうか（スレッドごと）。bus の失敗と成功を数えないために見る。
_local = threading.local()
# 時計。テストが差し替えて、30 秒や 60 秒を待たずに確かめる。
_monotonic = time.monotonic


# ─── 値の形を整える（events.build_system_degraded も使う）──────────────


def clean_model(model: object) -> str | None:
    """model を payload に載せてよい形にする。

    Args:
        model: モデル ID（呼び出し側の設定の値）

    Returns:
        英数字と ``.-_:/`` だけの文字列なら、先頭 64 字。それ以外（None、空、ほかの文字を含む）は None
    """
    if not isinstance(model, str):
        return None
    model = model.strip()
    if not model or not _MODEL_PATTERN.fullmatch(model):
        return None
    return model[:_MODEL_MAX_CHARS]


def clean_status(status: object) -> int | None:
    """status を payload に載せてよい形にする。

    Returns:
        100〜599 の int（HTTP の status）ならそのまま、それ以外（文字列、真偽値、範囲外）は None
    """
    if isinstance(status, bool) or not isinstance(status, int):
        return None
    return status if 100 <= status <= 599 else None


def http_status_of(exc: BaseException | None) -> int | None:
    """例外から HTTP の status（int）だけを取り出す。例外の文面は読まない。

    見る属性（各社の SDK の例外の形）:
      - ``status_code``: anthropic / openai の APIStatusError
      - ``code``: google-genai の APIError、urllib の HTTPError
      - ``response.status_code``: httpx の HTTPStatusError
    見つからなければ ``__cause__`` / ``__context__`` をたどる（LangChain が包み直す場合のため、4 段まで）。

    Returns:
        100〜599 の int。見つからなければ None（例外を外へ出さない）
    """
    try:
        for _ in range(4):
            if exc is None:
                return None
            for attr in ("status_code", "code"):
                found = clean_status(getattr(exc, attr, None))
                if found is not None:
                    return found
            found = clean_status(getattr(getattr(exc, "response", None), "status_code", None))
            if found is not None:
                return found
            exc = exc.__cause__ or exc.__context__
    except Exception:  # noqa: BLE001 - 帯のための補助。status が読めなくても失敗の記録は続ける
        return None
    return None


# ─── 公開 API ────────────────────────────────────────────────────


def configure(publisher: Publisher | None) -> None:
    """system.degraded を送る関数を登録する。run_loop が起動時に 1 回呼ぶ。

    Args:
        publisher: ``(event_type, payload) -> None``。event_type は常に ``"system.degraded"``、
                   payload は ``{"kind", "count", "model", "status"}``。セッション ID などの識別子は、
                   呼び出し側のクロージャに閉じ込める（このモジュールは ID を持たない）。
                   None で登録を外す（数えるだけになる）

    WHY 登録制か: 劣化は router、filler、graph、bus など多くの場所で起きる。各所が Redis とセッションを
    知らなくて済むように、送り方は 1 か所（run_loop）で決める。登録が無ければ（テスト、preflight、probe）送らない。

    登録の前に記録した失敗（起動の途中の OBS など）のうち、送る規則に届いていてまだ送っていないものは、
    登録した時点ですぐ送る（publish_fail を除く）。登録の後の失敗を待たずに帯へ出すため。
    """
    global _publisher
    now = _monotonic()
    pending: list[dict] = []
    with _lock:
        _publisher = publisher
        if publisher is not None:
            for kind, streak in _streaks.items():
                if kind == "publish_fail" or streak.sent_at is not None:
                    continue
                if streak.count >= _SEND_AFTER.get(kind, 1):
                    pending.append(_payload(kind, streak.count, streak.model, streak.status))
                    streak.sent_at = now
    for payload in pending:
        _publish(payload)


def clear_leftovers() -> None:
    """前の L2 が残した帯を消す。run_loop が起動時に 1 回、configure のすぐ後に呼ぶ。

    WHY: V2 が帯を消すのは、回復（count 0）が届いたときと、更新が 180 秒ないときだけ。止めた L2 は回復を
    送れないので、起こし直した後も、もう直っている不調の帯が残る（声の道の 3 種は、配信に出る吹き出しも赤いまま）。
    失敗の数はプロセスの中にしかなく、起動したばかりの L2 ではどの種類も続いていない。それを V2 に伝える。

    いま続いている種類（起動の途中で繋がらなかった OBS など）は送らない。configure が出した帯を消さないため。
    本当はまだ続いている不調は、この L2 で失敗が始まったとき（声の道は、見守りが気づいたとき）にまた帯になる。

    送れなければ、残りの種類は送らずに戻る。Redis に届かないときに、種類の数だけ警告を並べないため
    （残った帯は、V2 の 180 秒の失効で消える）。
    """
    for kind in KINDS:
        if kind in _streaks:
            continue
        if not _publish(_payload(kind, 0, None, None)):
            return


def record_failure(kind: str, *, model: str | None = None, status: int | None = None) -> None:
    """失敗を 1 回数える。送る頻度の規則に当たれば system.degraded を送る。

    Args:
        kind:   KINDS のどれか。知らない種類はログ（ERROR）に残して無視する
        model:  失敗した呼び出しのモデル ID（無ければ None）
        status: HTTP の status（int だけ。呼び出し側が ``http_status_of(exc)`` などで取る）

    例外の本文は受け取らない（モジュールの説明を参照）。例外は外へ出さない。
    """
    if not _is_known(kind):
        return
    if kind == "publish_fail" and _in_own_publish():
        return
    model = clean_model(model)
    status = clean_status(status)
    now = _monotonic()
    payload: dict | None = None
    started = False
    with _lock:
        streak = _streaks.setdefault(kind, _Streak())
        streak.count += 1
        streak.model = model
        streak.status = status
        if kind == "publish_fail":
            # Redis が止まっている間は送れない。記録だけにして、戻った後の record_ok で回数を送る。
            started = streak.count == 1
        elif streak.count >= _SEND_AFTER.get(kind, 1):
            if streak.sent_at is None:
                started = True
                # 送り先が無いうちは「送った」にしない。登録したとき (configure) に送る。
                if _publisher is not None:
                    payload = _payload(kind, streak.count, model, status)
                    streak.sent_at = now
            elif now - streak.sent_at >= _MIN_INTERVAL_SEC:
                payload = _payload(kind, streak.count, model, status)
                streak.sent_at = now
    if started:
        if kind == "publish_fail":
            logger.warning("劣化を数え始めました: kind=publish_fail（Redis が戻るまで帯へは送りません）")
        else:
            logger.warning(
                "劣化を記録しました: kind=%s count=%d model=%s status=%s",
                kind, _SEND_AFTER.get(kind, 1), model or "-", status if status is not None else "-",
            )
    if payload is not None:
        _publish(payload)


def record_ok(kind: str) -> None:
    """成功を記録する。失敗が残っていれば連続を終え、回復を 1 回送る。

    回復の送り方:
      - 帯を出していた種類（1 度でも送った連続）は count 0 を送る。V2 はそれで帯を消す
      - まだ送っていなかった連続（router_none の 1 回だけなど）は、送らずに消す（消す帯が無いため）
      - publish_fail は count 0 ではなく、止まっていた間の回数を 1 回送る（モジュールの説明を参照）

    失敗が残っていなければ、ロックを取らずに戻る（bus の publish の成功のたびに呼ばれる、よく通る道のため）。
    """
    if not _is_known(kind):
        return
    # WHY ロックの外で見る: dict の in は GIL の下で 1 つの操作として終わる。違っても、下でロックを取って確かめ直す。
    if kind not in _streaks:
        return
    if kind == "publish_fail" and _in_own_publish():
        return
    with _lock:
        streak = _streaks.pop(kind, None)
    if streak is None:
        return
    if kind == "publish_fail":
        logger.warning("Redis へ届くようになりました: publish_fail count=%d を帯へ 1 回送ります", streak.count)
        _publish(_payload(kind, streak.count, streak.model, streak.status))
    elif streak.sent_at is not None:
        logger.info("劣化から回復しました: kind=%s（連続 %d 回の後）", kind, streak.count)
        _publish(_payload(kind, 0, None, None))


def tick() -> None:
    """続いている種類を、60 秒ごとに送り直す。run_loop がターンの頭で呼ぶ。

    WHY: V2 は 180 秒更新の無い帯を消し、起動の直後は 60 秒より古いイベントを捨てる。失敗が続いていても、
    次の呼び出しが来なければ（router を使わない会話が続くなど）record_failure は送らないので、ここで送り直す。
    publish_fail と、まだ 1 度も送っていない連続は送らない。
    """
    if not _streaks:
        return
    now = _monotonic()
    payloads: list[dict] = []
    with _lock:
        for kind, streak in _streaks.items():
            if kind == "publish_fail" or streak.sent_at is None:
                continue
            if now - streak.sent_at >= _TICK_INTERVAL_SEC:
                payloads.append(_payload(kind, streak.count, streak.model, streak.status))
                streak.sent_at = now
    for payload in payloads:
        _publish(payload)


def snapshot() -> dict[str, dict]:
    """いま続いている失敗の写しを返す（テストと調査用）。

    Returns:
        ``{kind: {"count": int, "model": str | None, "status": int | None, "sent": bool}}``。
        sent は、この連続で 1 度でも送ったかどうか
    """
    with _lock:
        return {
            kind: {"count": s.count, "model": s.model, "status": s.status, "sent": s.sent_at is not None}
            for kind, s in _streaks.items()
        }


def reset() -> None:
    """数えた状態と登録した publisher を消す。テスト用（tests/conftest.py の autouse fixture から呼ぶ）。"""
    global _publisher
    with _lock:
        _streaks.clear()
        _publisher = None
    _local.active = False


# ─── 中身 ────────────────────────────────────────────────────────


def _is_known(kind: str) -> bool:
    """kind が KINDS にあるかを返す。無ければ ERROR を残す。

    WHY 例外にしない: 呼び出し元の多くは失敗の except の中にいる。打ち間違いで例外を出すと、
    帯のためにターンを落とす。テストが snapshot() で記録を確かめるので、打ち間違いはそこで見つかる。
    """
    if kind in _KIND_SET:
        return True
    logger.error("知らない劣化の種類です（無視します）: kind=%r", kind)
    return False


def _in_own_publish() -> bool:
    """このスレッドが degradation 自身の publish の最中なら True。"""
    return bool(getattr(_local, "active", False))


def _payload(kind: str, count: int, model: str | None, status: int | None) -> dict:
    """system.degraded の payload を組む（4 項目だけ）。"""
    return {"kind": kind, "count": count, "model": model, "status": status}


def _publish(payload: dict) -> bool:
    """登録された publisher で送る。登録が無ければ何もしない。例外は WARNING にして外へ出さない。

    ロックの外で呼ぶこと（publisher は Redis を待つことがある。ほかのスレッドの記録を待たせない）。

    Returns:
        送れたら True。登録が無いときと、例外になったときは False
    """
    publisher = _publisher
    if publisher is None:
        return False
    previous = _in_own_publish()
    _local.active = True
    try:
        publisher(EVENT_TYPE, dict(payload))
    except Exception as exc:  # noqa: BLE001 - 帯の送信の失敗で、配信のターンを止めない
        logger.warning(
            "system.degraded を送れませんでした（publish_fail には数えません）: kind=%s %s: %s",
            payload.get("kind"), type(exc).__name__, exc,
        )
        return False
    finally:
        _local.active = previous
    return True
