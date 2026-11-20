"""
obs.py — OBS WebSocket クライアント（立ち絵切り替え用）

責務:
  - OBS Studio の WebSocket に接続し、立ち絵ソースを show/hide する
  - LLM が返す pose 値（base + キャラ別 special）に応じて、
    指定キャラクターの対応ソースを表示、他ポーズのソースを非表示にする
  - OBS 未接続時・obsws-python 未インストール時・URL の形が崩れているときは no-op（warning ログのみ）
    で L2 の主機能はクラッシュしない
  - URL を設定したのに繋がらない（接続失敗・URL の誤り・パッケージなし）ときは、degradation の
    obs_disconnected に数え、V2 の /status に「OBS 未接続」の帯を出す。URL を設定していない
    （OBS を使わない）構成は、選んだ状態なので数えない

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
  ├── Group: ruka
  │   └── ruka_{neutral|happy|angry|sad|fun}
  └── Group: octamaid
      └── octamaid_{neutral|happy|angry|sad|fun}

  ※ OBS WebSocket API では Group は内部的に "Scene" として扱われるため、
     API 呼び出し時の scene_name にはキャラクター slug（グループ名）を渡す。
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

import logging
import os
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
})

# モジュールレベル状態（プロセス内シングルトン）
_client: Any = None
_connected: bool = False
_init_attempted: bool = False
# キー: (group_name, source_name) → SceneItemId。存在するソースのみ登録される。
# group の全 item を 1 度の API 呼び出し (GetGroupSceneItemList) で一括取得して
# 投入するため、未登録 source への単発問合せ (= OBSSDKRequestError code 600) は
# 発生しない。
_item_id_cache: dict[tuple[str, str], int] = {}
# 既に GetGroupSceneItemList を呼んだ group の集合。同 group への再ロードを防ぐ。
# OBS 側にソースが動的に追加されることは想定しない。動的追加時は disconnect_obs()
# でクリアできる。
_loaded_groups: set[str] = set()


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


def init_obs() -> None:
    """
    OBS WebSocket に接続する。起動時に一度呼ぶ。

    L2_OBS_WS_URL 未設定 / obsws-python 未インストール / URL の形が不正 / 接続失敗時は
    no-op（_client=None のまま）。例外は外へ出さない。再呼び出しは無視される。

    URL を設定したのに使えない場合（未インストール・形が不正・接続失敗）は obs_disconnected を数え、
    接続できたら回復を記録する。URL 未設定は、OBS を使わないという選択なので数えない。
    """
    global _client, _connected, _init_attempted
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
    password = os.environ.get("L2_OBS_WS_PASSWORD")

    try:
        _client = _obsws.ReqClient(host=host, port=port, password=password, timeout=3)
        _connected = True
        # 配信中のコンソール表示で host/port を漏らさないため env var 名のみログ
        logger.info("OBS 接続成功 (env: L2_OBS_WS_URL)")
        degradation.record_ok("obs_disconnected")
    except Exception as exc:  # noqa: BLE001
        # 例外メッセージに host/port が含まれる可能性があるため type 名のみ表示
        logger.warning("OBS 接続失敗: %s", type(exc).__name__)
        _client = None
        _connected = False
        degradation.record_failure("obs_disconnected")


def _ensure_group_loaded(group_name: str) -> None:
    """
    指定 group の全 scene item を一括取得してキャッシュする (初回のみ API 呼び出し)。

    OBS WebSocket v5 では Group は内部的に Scene として扱われるが、
    GetGroupSceneItemList が group 専用 API として用意されている。1 回の呼び出しで
    その group の全ソース (sourceName, sceneItemId) を取得できるため、
    未登録ソースへの単発 GetSceneItemId (= OBSSDKRequestError code 600 を発生させる)
    を完全に避けられる。

    エラー時 (group 不在等) も _loaded_groups に登録し、以降のリトライをスキップする。
    OBSSDKRequestError は obsws-python のロガーが ERROR レベルで自動出力するため、
    本関数の except では握り潰すしかない。
    """
    if group_name in _loaded_groups:
        return
    _loaded_groups.add(group_name)  # 失敗時もリトライしない (= ERROR ログを 1 回に抑える)

    if _client is None:
        return

    try:
        resp = _client.get_group_scene_item_list(group_name)
    except Exception as exc:  # noqa: BLE001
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


def _get_item_id(group_name: str, source_name: str) -> int | None:
    """
    グループ内のソースの SceneItemId を取得する（キャッシュ付き）。

    初回呼び出し時に GetGroupSceneItemList で group 全体を一括取得してキャッシュ。
    以降は API を呼ばず cache lookup のみ。存在しないソースは None を返す。
    """
    _ensure_group_loaded(group_name)
    return _item_id_cache.get((group_name, source_name))


def set_pose(character_slug: str, pose: str) -> None:
    """
    指定キャラクターの立ち絵を pose に切り替える。

    同キャラクターの他 pose ソースは非表示にし、target のみ表示する。
    OBS Group 構成前提: グループ名 = キャラクター slug。
    OBS 未接続時は no-op（警告なし）。
    未知 pose 値は "neutral" にフォールバック。

    Args:
        character_slug: キャラクター slug (e.g., "mimi") — グループ名としても使用される
        pose:           立ち絵 slug。base (neutral/happy/angry/sad/fun) と各キャラの
                        system_prompt に定義された special_* (e.g., special_pondering)。
    """
    global _init_attempted

    # 遅延初期化: 未呼び出しならここで接続を試みる
    if not _init_attempted:
        init_obs()

    if _client is None or not _connected:
        return

    # pose 値をサニタイズ
    if pose not in VALID_POSES:
        if pose:
            logger.warning("不明な pose 値: %r → 'neutral' にフォールバック", pose)
        pose = "neutral"

    # グループ名 = キャラクター slug として API を呼ぶ
    # (OBS WebSocket API v5 では Group が Scene として扱われるため)
    group_name = character_slug
    target_name = f"{character_slug}_{pose}"

    # ターゲットソース存在確認
    target_id = _get_item_id(group_name, target_name)
    if target_id is None:
        logger.info("OBS pose 切替スキップ: %s_%s が存在しません", character_slug, pose)
        return

    # 同キャラクターの全 pose ソースを enabled=(p == pose) に設定
    for p in VALID_POSES:
        source_name = f"{character_slug}_{p}"
        item_id = _get_item_id(group_name, source_name)
        if item_id is None:
            continue

        try:
            _client.set_scene_item_enabled(group_name, item_id, (p == pose))
        except Exception as exc:  # noqa: BLE001
            logger.warning("%s 切替失敗: %s", source_name, exc)

    logger.info("OBS pose 切替完了: %s → %s", character_slug, pose)


def disconnect_obs() -> None:
    """OBS WebSocket 接続を閉じる（シャットダウン時）。"""
    global _client, _connected, _init_attempted
    if _client is not None:
        try:
            _client.disconnect()
        except Exception:  # noqa: BLE001
            pass
    _client = None
    _connected = False
    _init_attempted = False
    _item_id_cache.clear()
    _loaded_groups.clear()


# ─── テスト用 internal ──────────────────────────────────────────

def _reset_for_tests() -> None:
    """テスト用: 内部状態を完全リセット。"""
    global _client, _connected, _init_attempted
    _client = None
    _connected = False
    _init_attempted = False
    _item_id_cache.clear()
    _loaded_groups.clear()


def _set_client_for_tests(client: Any, connected: bool = True) -> None:
    """テスト用: モッククライアントを注入し init_attempted=True にする。"""
    global _client, _connected, _init_attempted
    _client = client
    _connected = connected
    _init_attempted = True
    _item_id_cache.clear()
    _loaded_groups.clear()
