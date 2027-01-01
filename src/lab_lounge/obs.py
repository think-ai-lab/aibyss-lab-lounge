"""
obs.py — OBS WebSocket クライアント（立ち絵切り替え用）

責務:
  - OBS Studio の WebSocket に接続し、立ち絵ソースを show/hide する
  - LLM が返す pose 値（base + キャラ別 special）に応じて、
    指定キャラクターの対応ソースを表示、他ポーズのソースを非表示にする
  - OBS 未接続時・obsws-python 未インストール時・URL の形が崩れているときは no-op（warning ログのみ）
    で L2 の主機能はクラッシュしない
  - 配信の途中で切れても、声を待たせない。裏でつなぎ直し、戻ったら立ち絵も直す（下の【切れたときの動き】）
  - URL を設定したのに繋がらない（接続失敗・途中の切断・URL の誤り・パッケージなし）ときは、degradation の
    obs_disconnected に数え、V2 の /status に「OBS 未接続」の帯を出す。URL を設定していない
    （OBS を使わない）構成は、選んだ状態なので数えない

【切れたときの動き】
  OBS とのやり取りは、裏のスレッド 1 本（obs-link）が受け持つ。
  - set_pose は、立ち絵を頼んだら、替わるのを最大 _APPLY_WAIT_SEC だけ待って戻る。声を鳴らす直前に呼ばれるので、
    OBS の返事が来なくても、声の始まりはそれ以上遅れない
  - 依頼の失敗か、_PING_INTERVAL_SEC ごとの確かめで切断に気づき、帯を出して、間をあけながらつなぎ直す
  - 戻ったら帯を消し、話した全員の立ち絵を、最後に頼まれた pose へ直す。OBS を起動し直しても、L2 はそのままでよい
  - L2 の起動の時に OBS が動いていなければ、OBS が動き出した時につながる

【OBS 側の構成】
  Scene: (任意、親シーン名は L2 から意識しない)
  ├── Group: mimi              ← グループ名 = キャラクター slug
  │   ├── mimi_{neutral|happy|angry|sad|fun}              # base 5
  │   └── mimi_special_{sulky|pondering|amused}            # mimi 固有
  ├── Group: chisame
  │   ├── chisame_{neutral|happy|angry|sad|fun}
  │   └── chisame_special_{overdrive|doya|bosoboso}
  ├── Group: sakura
  │   ├── sakura_{neutral|happy|angry|sad|fun}
  │   └── sakura_special_{whisper|cool}
  ├── Group: aruka
  │   ├── aruka_{neutral|happy|angry|sad|fun}
  │   └── aruka_special_misty
  ├── Group: ruka
  │   └── ruka_{neutral|happy|angry|sad|fun}
  └── Group: octamaid
      └── octamaid_{neutral|happy|angry|sad|fun}

  ※ OBS WebSocket API では Group は内部的に "Scene" として扱われるため、
     API 呼び出し時の scene_name にはキャラクター slug（グループ名）を渡す。
  ※ OBS でグループを複製すると、「aruka 2」のように番号の付いた写しができる（中のソースの名前は同じ）。
     どの場面に置いても替わるように、元と写しの全部を替える。
  ※ 各キャラの利用可能 pose 集合は system_prompts/system_*.txt が真実源。
     LLM が pose を出力する範囲は system_prompt のスキーマで縛られているため、
     VALID_POSES は全キャラの和集合をフラットに保持する（キャラ違反は
     構造的に発生しない）。OBS にソースが存在しない場合は _get_item_id が
     None を返し、set_pose は安全に no-op で fall through する。

【ソース命名規則】
  `{character_slug}_{pose}`
  例: mimi_neutral, mimi_happy, mimi_special_sulky, chisame_special_overdrive

【環境変数】
  L2_OBS_WS_URL      — OBS WebSocket URL (ws://host:port 形式)
  L2_OBS_WS_PASSWORD — OBS WebSocket のパスワード

【前提パッケージ】
  uv sync --extra obsws  # obsws-python が必要
"""

import functools
import logging
import os
import re
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any
from urllib.parse import urlparse

from . import degradation

logger = logging.getLogger(__name__)

# 全キャラ共通の base 5 個 + キャラ別 special pose の和集合。
# 真実源は system_prompts/system_*.txt のスキーマで、ここはそれに同期する。
# special pose を追加した際は system_prompt と本セット両方を更新する。
VALID_POSES: frozenset[str] = frozenset({
    # 全キャラ共通の base
    "neutral", "happy", "angry", "sad", "fun",
    # mimi 固有
    "special_sulky", "special_pondering", "special_amused",
    # chisame 固有
    "special_overdrive", "special_doya", "special_bosoboso",
    # sakura 固有
    "special_whisper", "special_cool",
    # aruka 固有
    "special_misty",
    # サンプルの設定文 (system_prompts/samples/) のもの
    "special_focus", "special_gentle",
})

# OBS の返事を待つ上限（秒）。接続にも、依頼の 1 つずつにも使う。
_REQUEST_TIMEOUT_SEC = 3
# set_pose が、立ち絵の替わるのを待つ上限（秒）。つながっていれば、ふつうはこれよりずっと早く終わる。
# WHY 待つ: 声より先に立ち絵を替えたい。WHY 短く切る: 1 回の切り替えは、立ち絵の枚数だけの依頼でできている。
#     返事の来ない OBS を全部待つと、声が「_REQUEST_TIMEOUT_SEC × 枚数」だけ遅れる（8 枚なら 24 秒）。
_APPLY_WAIT_SEC = 0.2
# 立ち絵の依頼が無い間、つながっているかを確かめる間隔（秒）。
_PING_INTERVAL_SEC = 10.0
# つなぎ直すまでの間隔（秒）。失敗のたびに次の値へ進み、最後の値をくり返す。
_RETRY_DELAYS_SEC = (1.0, 2.0, 5.0, 10.0, 20.0, 30.0)
# OBS が「まだ準備ができていない」と断るときの番号 (obs-websocket の RequestStatus::NotReady)。
# 起動の途中（接続だけは受け付ける）と、シーンコレクションを替えている間に返る。
_NOT_READY = 207

# モジュールレベル状態（プロセス内シングルトン）
_client: Any = None
_connected: bool = False
_init_attempted: bool = False
# 接続を開く関数。つなぎ直すときにも使う。None なら OBS を使わない（URL 未設定・部品なし・URL の誤り）。
_connect: Callable[[], Any] | None = None
# キー: (group_name, source_name) → SceneItemId。存在するソースのみ登録される。
# group の全 item を 1 度の API 呼び出し (GetGroupSceneItemList) で一括取得して
# 投入するため、未登録 source への単発問合せ (= OBSSDKRequestError code 600) は
# 発生しない。
_item_id_cache: dict[tuple[str, str], int] = {}
# 既に GetGroupSceneItemList を呼んだ group の集合。同 group への再ロードを防ぐ。
# OBS 側にソースが動的に追加されることは想定しない。動的追加時は disconnect_obs()
# でクリアできる。つなぎ直したときと、番号を断られたとき (OBS でソースを作り直した) は、調べ直すために消す。
_loaded_groups: set[str] = set()
# OBS にあるグループの名前の一覧 (GetGroupList)。None なら、まだ聞いていない。上の 2 つと同じときに消す。
_group_names: list[str] | None = None

# やり取りのスレッドとの受け渡し。下の 4 つと、起動の後の _client / _connected の書き換えは、_cond で守る。
_cond = threading.Condition()
_wanted: dict[str, str] = {}  # キャラごとの、いま出しておきたい pose（最後に頼まれたもの）
_unsent: list[str] = []  # まだ OBS へ送っていないキャラ（頼まれた順）
_asked: int = 0  # 立ち絵を頼まれた回数
_handled: int = 0  # そのうち、送り終えた（か、失敗した）所
# いまのスレッドと、それを止める合図。合図はスレッドごとに作り直す（止めた古いスレッドが、新しい状態を触らないため）。
_worker: threading.Thread | None = None
_worker_stop: threading.Event = threading.Event()


def _parse_ws_url(url: str) -> tuple[str, int]:
    """
    ws://host:port または host:port 形式を (host, port) に分解する。

    port 省略時はデフォルト 4455。

    Raises:
        ValueError: URL の形が崩れている（port が数字でない・範囲外、IPv6 の括弧が閉じていない等）。
            例外の文面には port の文字列などの値が入るので、呼び出し側は型の名前だけをログへ出すこと
    """
    if "://" not in url:
        url = "ws://" + url
    parsed = urlparse(url)
    host = parsed.hostname or "localhost"
    port = parsed.port or 4455
    return host, port


def init_obs(*, watch: bool = True) -> None:
    """
    OBS WebSocket に接続する。起動時に一度呼ぶ。

    L2_OBS_WS_URL 未設定 / obsws-python 未インストール / URL の形が不正 / 接続失敗時は
    no-op（_client=None のまま）。例外は外へ出さない。再呼び出しは無視される。

    URL を設定したのに使えない場合（未インストール・形が不正・接続失敗）は obs_disconnected を数え、
    接続できたら回復を記録する。URL 未設定は、OBS を使わないという選択なので数えない。

    Args:
        watch: つながりの見張りも始めるか。始めると、いま繋がらなくても、途中で切れても、裏でつなぎ直す。
               1 回つないですぐ閉じるだけの点検（preflight）は False にする
    """
    global _client, _connected, _connect, _init_attempted
    if _init_attempted:
        return
    _init_attempted = True

    url = os.environ.get("L2_OBS_WS_URL")
    if not url:
        logger.info("L2_OBS_WS_URL 未設定。OBS 連携は無効。")
        return

    try:
        import obsws_python as _obsws  # noqa: F401
    except ImportError:
        logger.warning(
            "obsws-python 未インストール。OBS 連携は無効。"
            " uv sync --extra obsws でインストール可能。"
        )
        degradation.record_failure("obs_disconnected")
        return

    # WHY try: URL の形が崩れていると ValueError になり、以前は run_loop の起動が止まっていた。
    #      OBS は立ち絵のための任意の連携なので、無効にして配信は続ける。
    #      例外の文面に port などの値が入るため、host / port / URL は出さず、型の名前だけをログへ。
    try:
        host, port = _parse_ws_url(url)
    except ValueError as exc:
        logger.warning(
            "L2_OBS_WS_URL の形が不正です。OBS 連携は無効 (%s)。ws://host:port の形で指定してください。",
            type(exc).__name__,
        )
        degradation.record_failure("obs_disconnected")
        return
    _connect = functools.partial(
        _obsws.ReqClient,
        host=host, port=port, password=os.environ.get("L2_OBS_WS_PASSWORD"), timeout=_REQUEST_TIMEOUT_SEC,
    )

    try:
        _client = _connect()
        _connected = True
        # 配信中のコンソール表示で host/port を漏らさないため env var 名のみログ
        logger.info("OBS 接続成功 (env: L2_OBS_WS_URL)")
        degradation.record_ok("obs_disconnected")
    except Exception as exc:  # noqa: BLE001
        # 例外メッセージに host/port が含まれる可能性があるため type 名のみ表示
        logger.warning("OBS 接続失敗: %s%s", type(exc).__name__, "。裏でつなぎ直します" if watch else "")
        _client = None
        _connected = False
        degradation.record_failure("obs_disconnected")
    if watch:
        _start_worker()


# ─── やり取りのスレッド ──────────────────────────────────────────


def _start_worker() -> None:
    """やり取りのスレッドを始める。もう動いていれば何もしない。"""
    global _worker, _worker_stop
    with _cond:
        if _worker is not None and _worker.is_alive():
            return
        _worker_stop = threading.Event()
        _worker = threading.Thread(target=_run_worker, args=(_worker_stop,), name="obs-link", daemon=True)
        _worker.start()


def _stop_worker() -> None:
    """やり取りのスレッドを止める。OBS の返事を待っている途中なら、1 秒だけ待って戻る（合図は残るので、後で自分で終わる）。"""
    global _worker
    with _cond:
        worker, _worker = _worker, None
        _worker_stop.set()
        _cond.notify_all()
    if worker is not None:
        worker.join(timeout=1.0)


def _run_worker(stop: threading.Event) -> None:
    """OBS とのやり取りを受け持つスレッドの本体。

    WHY 1 本だけ: WebSocket の接続は 1 本で、返事を順に読む。2 つのスレッドから使うと、相手の返事を読んでしまう。

    - つながっている間は、頼まれた立ち絵を送る。頼まれなければ、_PING_INTERVAL_SEC ごとに、つながりを確かめる
    - 切れている間は、間をあけながらつなぎ直す

    Args:
        stop: 止める合図。立っていたら、モジュールの状態には触らずに終わる
    """
    global _handled
    tries = 0
    while not stop.is_set():
        if not _connected:
            if _connect is None:
                return
            with _cond:
                _cond.wait_for(stop.is_set, timeout=_RETRY_DELAYS_SEC[min(tries, len(_RETRY_DELAYS_SEC) - 1)])
            if stop.is_set():
                return
            if _reconnect(stop):
                tries = 0
            else:
                tries += 1
                # V2 は、180 秒更新の無い帯を消す。話しかけていない間も、切れている間は残す（送り直すのは 60 秒ごと）
                degradation.tick()
            continue

        with _cond:
            _cond.wait_for(lambda: stop.is_set() or bool(_unsent), timeout=_PING_INTERVAL_SEC)
            if stop.is_set():
                return
            jobs = [(slug, _wanted[slug]) for slug in _unsent]
            _unsent.clear()
            ticket = _asked
        try:
            for slug, pose in jobs:
                _apply_pose(slug, pose)
            if not jobs:
                _client.get_version()
        except Exception as exc:  # noqa: BLE001 - 切れ方によって例外の型がちがう。どれも、つなぎ直しに回す
            _lose_connection(exc, stop)
        with _cond:
            if not stop.is_set():
                _handled = ticket
                _cond.notify_all()


def _lose_connection(exc: Exception, stop: threading.Event) -> None:
    """つながりが切れたと記録し、古い接続を閉じる。自分で止めたとき（stop）は、何もしない。"""
    global _client, _connected
    with _cond:
        if stop.is_set():
            return
        client, _client, _connected = _client, None, False
        _cond.notify_all()  # 立ち絵を待っている set_pose を、すぐ帰す
    # 例外の文面には接続先が入りうるので、型の名前だけを出す
    logger.warning("OBS との接続が切れました (%s)。裏でつなぎ直します。戻るまで、立ち絵は替わりません", type(exc).__name__)
    degradation.record_failure("obs_disconnected")
    _close(client)


def _reconnect(stop: threading.Event) -> bool:
    """1 回だけ、つなぎ直してみる。つながったら帯を消し、話した全員の立ち絵を送り直すことにする。

    WHY 版を聞く: OBS は、起動の途中でも接続を受け付ける。依頼に答えるようになるまでは、つながったと見なさない。

    Returns:
        つながったか
    """
    global _client, _connected, _group_names
    client = None
    try:
        with _quiet_library():
            client = _connect()
            client.get_version()
    except Exception as exc:  # noqa: BLE001
        logger.debug("OBS へつなぎ直せませんでした: %s", type(exc).__name__)
        if client is not None:
            _close(client)
        return False
    with _cond:
        stopped = stop.is_set()
        if not stopped:
            _client, _connected = client, True
            # OBS が起動し直していると、ソースの番号や、写しのグループが変わっていることがある
            _item_id_cache.clear()
            _loaded_groups.clear()
            _group_names = None
            _unsent[:] = _wanted
    if stopped:
        _close(client)
        return False
    logger.info("OBS へつなぎ直しました。立ち絵を、最後に頼まれたものへ直します")
    degradation.record_ok("obs_disconnected")
    return True


@contextmanager
def _quiet_library() -> Iterator[None]:
    """obsws-python の ERROR のログを、つなぎ直しの間だけ止める。

    WHY: 接続に失敗するたびに、例外の長い記録（traceback）が出る。OBS を閉じたまま配信すると、それが何十回も
         コンソールに並ぶ。つながっていないことは、このファイルの WARNING と /status の帯で分かる。
    """
    loggers = [logging.getLogger(name) for name in ("obsws_python.baseclient", "obsws_python.reqs")]
    levels = [lib.level for lib in loggers]
    for lib in loggers:
        lib.setLevel(logging.CRITICAL)
    try:
        yield
    finally:
        for lib, level in zip(loggers, levels, strict=True):
            lib.setLevel(level)


def _close(client: Any) -> None:
    """接続を閉じる。切れた接続を閉じるときの失敗は、気にしない。"""
    try:
        client.disconnect()
    except Exception:  # noqa: BLE001
        pass


def _is_refusal(exc: Exception) -> bool:
    """OBS が「その依頼はできない」と答えただけか。True なら、接続は生きていて、頼み直しても答えは同じ。

    「まだ準備ができていない」は False。断りとして覚えると、準備ができた後も、立ち絵が無いままになる。
    WHY 名前で見る: obsws-python は任意の部品で、入れていない環境でも、このファイルは読み込める必要がある。
    """
    return type(exc).__name__ == "OBSSDKRequestError" and getattr(exc, "code", None) != _NOT_READY


# ─── 立ち絵の切り替え ────────────────────────────────────────────


def _ensure_group_loaded(group_name: str) -> None:
    """
    指定 group の全 scene item を一括取得してキャッシュする (初回のみ API 呼び出し)。

    OBS WebSocket v5 では Group は内部的に Scene として扱われるが、
    GetGroupSceneItemList が group 専用 API として用意されている。1 回の呼び出しで
    その group の全ソース (sourceName, sceneItemId) を取得できるため、
    未登録ソースへの単発 GetSceneItemId (= OBSSDKRequestError code 600 を発生させる)
    を完全に避けられる。

    group が無いと答えられたとき (OBSSDKRequestError) も _loaded_groups に登録し、以降のリトライをスキップする。
    その記録は obsws-python のロガーが ERROR レベルで自動出力するため、本関数では握り潰すしかない。

    Raises:
        Exception: 返事が来ない・接続が切れたなど、OBS が答えていない失敗 (型は切れ方による)
    """
    if group_name in _loaded_groups:
        return
    _loaded_groups.add(group_name)  # 失敗時もリトライしない (= ERROR ログを 1 回に抑える)

    if _client is None:
        return

    try:
        resp = _client.get_group_scene_item_list(group_name)
    except Exception as exc:  # noqa: BLE001
        if not _is_refusal(exc):
            _loaded_groups.discard(group_name)
            raise
        logger.debug("group %s の item list 取得失敗 (group 不在等): %s", group_name, exc)
        return

    # response.scene_items は list of dict (各 dict は camelCase キー)
    items = getattr(resp, "scene_items", None) or []
    registered = 0
    for item in items:
        if not isinstance(item, dict):
            continue
        source_name = item.get("sourceName")
        scene_item_id = item.get("sceneItemId")
        if source_name and scene_item_id is not None:
            _item_id_cache[(group_name, source_name)] = scene_item_id
            registered += 1
    logger.debug("group %s: %d ソースをキャッシュ", group_name, registered)


def _forget_group(group_name: str) -> None:
    """覚えた番号と、グループの一覧を捨て、次に使うときに調べ直す。"""
    global _group_names
    _group_names = None
    _loaded_groups.discard(group_name)
    for key in [key for key in _item_id_cache if key[0] == group_name]:
        del _item_id_cache[key]


def _get_item_id(group_name: str, source_name: str) -> int | None:
    """
    グループ内のソースの SceneItemId を取得する（キャッシュ付き）。

    初回呼び出し時に GetGroupSceneItemList で group 全体を一括取得してキャッシュ。
    以降は API を呼ばず cache lookup のみ。存在しないソースは None を返す。

    Raises:
        Exception: OBS が答えなかった (_ensure_group_loaded)
    """
    _ensure_group_loaded(group_name)
    return _item_id_cache.get((group_name, source_name))


def _groups_of(character_slug: str) -> list[str]:
    """
    キャラクターの立ち絵が入っているグループの名前を、元（slug と同じ名前）、写し（「aruka 2」など）の順に返す。

    WHY 写しも: OBS でグループを複製すると、番号の付いた別のグループになり、中のソースの名前は元と同じまま残る。
        元だけを替えると、写しを映している場面では立ち絵が替わらない。それでも OBS は成功と答えるので、ログでは
        気づけない。

    Raises:
        Exception: OBS が答えなかった (型は切れ方による)
    """
    global _group_names
    if _group_names is None:
        try:
            names = getattr(_client.get_group_list(), "groups", None)
        except Exception as exc:  # noqa: BLE001
            if not _is_refusal(exc):
                raise
            names = None  # 一覧を断られたら、元のグループだけを替える
        _group_names = names if isinstance(names, list) else []
    copy = re.compile(rf"{re.escape(character_slug)} \d+")
    return [character_slug, *(name for name in _group_names if copy.fullmatch(name))]


def set_pose(character_slug: str, pose: str) -> None:
    """
    指定キャラクターの立ち絵を pose に切り替える。

    同キャラクターの他 pose ソースは非表示にし、target のみ表示する。
    OBS Group 構成前提: グループ名 = キャラクター slug（写しのグループがあれば、それも替える）。
    未知 pose 値は "neutral" にフォールバック。例外は外へ出さない。

    送るのは裏のスレッドで、ここでは替わるのを最大 _APPLY_WAIT_SEC だけ待つ。間に合わなくても、依頼は残る。
    init_obs をまだ呼んでいなければ、最初の 1 回だけは、ここで接続を待つ（run_loop は起動の時に呼んである）。
    つながっていない間は、待たずに戻る。頼まれた pose は覚えておき、つなぎ直したときに出す。
    OBS を使わない構成では no-op（警告なし）。

    Args:
        character_slug: キャラクター slug (e.g., "mimi") — グループ名としても使用される
        pose:           立ち絵 slug。base (neutral/happy/angry/sad/fun) と各キャラの
                        system_prompt に定義された special_* (e.g., special_pondering)。
    """
    global _asked

    # 遅延初期化: 未呼び出しならここで接続を試みる
    if not _init_attempted:
        init_obs()

    if not _connected and _connect is None:
        return

    # pose 値をサニタイズ
    if pose not in VALID_POSES:
        if pose:
            logger.warning("不明な pose 値: %r → 'neutral' にフォールバック", pose)
        pose = "neutral"

    with _cond:
        _wanted[character_slug] = pose
        if character_slug not in _unsent:
            _unsent.append(character_slug)
        _asked += 1
        ticket = _asked
        _cond.notify_all()
    if not _connected:
        return
    _start_worker()
    with _cond:
        in_time = _cond.wait_for(lambda: _handled >= ticket or not _connected, timeout=_APPLY_WAIT_SEC)
    if not in_time:
        logger.info("OBS の返事を待たずに進みます: %s → %s", character_slug, pose)


def _apply_pose(character_slug: str, pose: str) -> None:
    """1 人分の立ち絵を、OBS へ送る。やり取りのスレッドだけが呼ぶ。

    Raises:
        Exception: OBS が答えなかった (型は切れ方による)。ソースが無い・断られたときは、ログだけで続ける
    """
    # グループの名前を、場面の名前として API に渡す
    # (OBS WebSocket API v5 では Group が Scene として扱われるため)
    target_name = f"{character_slug}_{pose}"

    # ターゲットソース存在確認
    groups = [name for name in _groups_of(character_slug) if _get_item_id(name, target_name) is not None]
    if not groups:
        logger.info("OBS pose 切替スキップ: %s_%s が存在しません", character_slug, pose)
        return

    # WHY 全部を試してから見る: 1 つのグループで断られても、ほかのグループは替える
    if all([_show_only(name, character_slug, pose) for name in groups]):
        several = f" (グループ {len(groups)} つ)" if len(groups) > 1 else ""
        logger.info("OBS pose 切替完了: %s → %s%s", character_slug, pose, several)


def _show_only(group_name: str, character_slug: str, pose: str) -> bool:
    """1 つのグループの中で、pose のソースだけを表示し、同じキャラクターのほかの pose を隠す。

    Returns:
        替えられたか。OBS に断られたら、ログに残して False

    Raises:
        Exception: OBS が答えなかった (型は切れ方による)
    """
    for p in VALID_POSES:
        source_name = f"{character_slug}_{p}"
        item_id = _get_item_id(group_name, source_name)
        if item_id is None:
            continue

        try:
            _client.set_scene_item_enabled(group_name, item_id, (p == pose))
        except Exception as exc:  # noqa: BLE001
            if not _is_refusal(exc):
                raise
            logger.warning("%s 切替失敗: %s", source_name, exc)
            # OBS でソースを作り直すと、番号が変わる。次に頼まれたときに、調べ直す
            _forget_group(group_name)
            return False
    return True


def _clear_state() -> Any:
    """スレッドを止め、起動の前と同じ状態に戻す。

    Returns:
        手放した接続（無ければ None）。閉じるのは、呼ぶ側
    """
    global _client, _connected, _connect, _init_attempted, _asked, _handled, _group_names
    # WHY 先に止める: 止めた後は、裏のスレッドが新しい接続を _client へ入れない。その前に読むと、入れ違いで閉じ残る
    _stop_worker()
    with _cond:
        client, _client = _client, None
        _connected = False
        _connect = None
        _init_attempted = False
        _item_id_cache.clear()
        _loaded_groups.clear()
        _group_names = None
        _wanted.clear()
        _unsent.clear()
        _asked = _handled = 0
    return client


def disconnect_obs() -> None:
    """OBS WebSocket 接続を閉じ、つなぎ直しもやめる（シャットダウン時）。"""
    client = _clear_state()
    if client is not None:
        _close(client)


# ─── テスト用 internal ──────────────────────────────────────────

def _reset_for_tests() -> None:
    """テスト用: 内部状態を完全リセット。"""
    _clear_state()


def _set_client_for_tests(
    client: Any, connected: bool = True, connect: Callable[[], Any] | None = None,
) -> None:
    """テスト用: モッククライアントを注入し init_attempted=True にする。connect は、つなぎ直すときに呼ばれる関数。"""
    global _client, _connected, _connect, _init_attempted
    _clear_state()
    _client = client
    _connected = connected
    _connect = connect
    _init_attempted = True
