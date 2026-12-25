"""
ask_character.py — MCP AITuber 協働ツール

他の AITuber キャラクターに質問し、応答を TTS 合成して再生キューに即座に投入する。
「話しながら考える」設計: 協働先の音声はメイン Agent の最終応答を待たずに再生される。

Phase 3: AITuber 掛け合い

【再帰防止】
  協働先は ReAct Agent として実行されるが、ツールセットから ask_character のみ除外。
  retrieve_memory / web_search は利用可能（品質維持）。
  ask_character → ask_character の再帰は構造的に不可能。

【contextvars】
  on_tts_chunk コールバック等は _generation_node から contextvars で注入される。
  これにより ask_character 内の TTS チャンクが run_loop の再生キューに直接投入され、
  フィラー停止・立ち絵切替・bubble.update が既存メカニズムでそのまま動く。

【協働先の声が届かないとき】
  協働先の声が最初から作れなければ、決まった役が短く知らせ、caller には「代わりに伝える」ための文を返す。
  だれが知らせ、何を返すかの表は _reply_for_unheard_target の docstring にある。

【使い方】
  graph.py の _load_mcp_tools() が自動的にツール登録する。
"""

import contextvars
import dataclasses
import functools
import logging
import os
import threading
import time
from datetime import datetime
from typing import Any, Callable

from .. import degradation, voice_notices, voice_paths

logger = logging.getLogger(__name__)

# ─── セッションコンテキスト (contextvars) ────────────────────────────
# _generation_node がターンごとにセットし、ツール関数が読む。

_on_tts_chunk_var: contextvars.ContextVar[Callable | None] = contextvars.ContextVar(
    "ask_char_on_tts_chunk", default=None,
)
_tts_output_dir_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "ask_char_tts_output_dir", default="./data/audio",
)
_common_var: contextvars.ContextVar[dict] = contextvars.ContextVar(
    "ask_char_common", default={},
)
_caller_slug_var: contextvars.ContextVar[str] = contextvars.ContextVar(
    "ask_char_caller_slug", default="",
)
# Phase 3: 導入セリフ再生完了同期用。on_tts_chunk → playback_worker が set() する。
_chunk_done_event_var: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "ask_char_chunk_done_event", default=None,
)
# 立ち絵切替予約コールバック (run_loop.py の _on_pose_ready)。target 応答の本応答
# TTS 投入時に呼び出すことで、playback worker が target chunk 1 再生直前に
# target キャラの pose (例: special_doya / special_overdrive) で立ち絵切替する。
# graph.py の _generation_node で _tts_node の on_pose_ready と同じものをここでも
# セットする。
_on_pose_ready_var: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "ask_char_on_pose_ready", default=None,
)
# Phase 0.5-B-β-1 commit 4: target キャラのステータスを HUD dashboard (V2 /status)
# に反映するための CharacterStatusManager 参照。set_ask_character_context で
# graph._generation_node から注入される。bridge filler 投入時に target を THINKING、
# 本応答 chunk 1 投入時に TALKING (metadata: pose + full response_text)、
# bg_tts 合成完了時に READY に反映する。
#
# 【WHY: caller でなく target だけ反映する】
# caller (= mimi が ask_character を起動する側) のステータスは通常応答経路の
# graph._generation_node (THINKING) / BubbleToolCallbackHandler (TOOL_CALLING) /
# graph._tts_node (TALKING) で既に反映される。target (= chisame の音声が ask_character
# 経由で playback queue に入って流れている数十秒) のステータスは Phase 0.5-B-α では
# 未配線 (= ask_character.py に set_status 呼出が 0 件) で、HUD カードが READY のまま
# だった。本 commit でこの穴を埋める。
_status_manager_var: contextvars.ContextVar[Any] = contextvars.ContextVar(
    "ask_char_status_manager", default=None,
)
# 協働先の声が届かないときの知らせと、復旧の声を作るか。点検 (preflight) は False を渡す。
# WHY: 点検は音を鳴らす先が無く、本物の LLM を使う。知らせを作ると、点検のたびに余分な課金になる。
_tell_lost_voice_var: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "ask_char_tell_lost_voice", default=True,
)
# 配信文脈 (今日の配信のメモ)。協働先の設定文にも、話し手と同じ並びで入れる。ログには本文を出さない。
_stream_context_var: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "ask_char_stream_context", default=None,
)
# ─── ターン状態 (session_id をキーにした module-level dict) ──────────
# contextvars ではなく dict + Lock で管理する理由:
#   LangGraph の ToolNode は asyncio.create_task() などで子 context を生成して
#   ツール関数を実行する。contextvars.set() で書き換えた値は親 context に
#   伝搬しないため、複数回の ask_character_tool 呼出し間でカウントが共有
#   できなかった (S999 で ask_index が常に 1 にリセットされる事象)。
#
# session_id (= run_loop の 1 セッション = 配信 1 回 ≒ 1 ターン群) をキーに
# して、process グローバルな状態を Lock 付きで保持する。set_ask_character_context()
# で session 開始時にリセットする。
_ask_state_lock = threading.Lock()
_ask_counts: dict[str, int] = {}        # session_id → 同一ターン内の呼出し回数
_previous_targets: dict[str, str] = {}  # session_id → 直前 target の slug
# 同一 session 内の協働応答 TTS バックグラウンドスレッドの完了 event リスト。
# graph.py の _tts_node (caller の最終応答 TTS 投入前) と run_loop.py の playback
# queue close 前で wait_bg_tts_complete() で待つ。これにより:
#   - caller の最終応答 TTS が target TTS と同時に VOICEPEAK ワーカーキューに
#     投入されて交互合成・再生になるのを防ぐ (順序保証)
#   - playback queue の close sentinel が target chunks 投入完了前に送られて
#     残りの chunks が再生されないのを防ぐ (途中切れ防止)
_bg_tts_events: dict[str, list[threading.Event]] = {}

# Phase 0.5-B-β-2: 却下/lapse 時の bg_tts キャンセルフラグ。run_loop の
# on_handraise_close callback が cancel_bg_tts(session_id) を呼ぶと、該当
# session の Event が set される。導入セリフ TTS / _wrapped_on_chunk_ready /
# _bg_tts_synthesize の各箇所で is_set() チェックして以降の処理を skip する。
#
# 【WHY: VOICEPEAK 合成中の subprocess は止められない】
# 既に subprocess.run(voicepeak.exe ...) で合成中の chunk は OS レベルで止め
# られない。本フラグで阻止できるのは「未起動の bg_tts thread」「未投入の
# chunk」「導入セリフ TTS の起動」の 3 種類。再生中の chunk は最後まで流れる
# が、バッファ済の未再生 chunks は β-2-3 の playback queue drain で破棄する。
_bg_cancel_flags: dict[str, threading.Event] = {}

# 協働先の Agent を待つ上限 (秒)。導入セリフの合成と再生の裏で走るので、多くは待つ前に終わっている。
# 超えたら協働先は話さず、caller には応答がなかったことだけを返す (_ask_character_impl を参照)。
# 値は以前と同じ 120 秒。協働先の Agent の壁時計の上限 (L2_AGENT_INVOKE_TIMEOUT_SEC、既定 90 秒) より
# 長いので、Agent が時間切れになっても、その後のフォールバックが残りの 30 秒で終われば応答を拾える。
# テストでは短くする。
_COLLAB_JOIN_TIMEOUT_SEC = 120.0

# 協働先の声 (応答の TTS) の最初の一切れが再生キューに入るまで、caller へ返すのを待つ上限 (秒)。
# WHY: いつもの戻り値は「この応答はすでに協働先の声で視聴者に再生されています」と伝える。声づくりが最初から
#      失敗したのにそう伝えると、caller が視聴者の聞いていない発言を受けて話してしまう。そこで、最初の一切れが
#      入ったか (または合成が終わったか) を見てから返す。1 切れ目は irodori / VOICEVOX で数秒、VOICEPEAK で
#      約 22 秒なので、30 秒で切る。切れたら今までどおり返す (遅いだけなら、後から声が流れるため)。
#      caller の締めの声は協働先の声が流れ終わってから鳴るので、この待ちは多くの場合、聞こえ方に出ない。
# 協働先の声が届かないことの知らせも、最初の一切れが入るまで同じ秒数だけ待つ (_tell_in_background)。
# テストでは短くする。
_TARGET_FIRST_CHUNK_WAIT_SEC = 30.0

# 1 ターンに協働先へ聞ける回数。道具の説明と Skills に書いてある「1 応答で最大 2 回まで」と同じ数。
# WHY 道具の側でも止める: 指示文だけでは守られないことがある。軽いモデルが 11 回呼び続けて、答えを出せずに
#      終わったことがあった。
_MAX_ASKS_PER_TURN = 2
_ASK_LIMIT_REPLY = "もう聞けません。ここまでの答えでまとめてください"


def _collab_response_problem(response_text: str | None) -> str | None:
    """協働先の応答が、声にできない理由を返す。声にできるなら None を返す。

    次のものは、協働先の声にも caller への戻り値にもしない（失敗として扱う）:
      - 空、空白だけ、構造化 JSON の response が空 ({"response": ""}) や null ({"response": null})
      - 切れた JSON ({"response": "切れ ...、max_tokens で切れたもの)、response のない JSON、
        list の repr (thinking のブロックの list が文字列にされたもの)、「エラー:」で始まる文、文字列の「None」
    TTS と caller へ渡すのは _parse_voicepeak_json で取り出した本文なので、本文を取り出してから見る。
    判定は本応答の読み上げの判定 (graph._spoken_text / graph._unspeakable_reason) と同じ。
    以前は空だけを弾いていたため、切れた JSON の断片が、そのまま協働先の声で読み上げられていた。

    Args:
        response_text: 協働先の Agent の生の出力。None は未完了か失敗

    Returns:
        声にできない理由の説明 (ログに出す。応答の本文は含めない)。声にできるなら None
    """
    if not response_text or not response_text.strip():
        return "応答が空でした"
    # 遅延 import: graph は ask_character を読み込む側なので、関数の中で読む（この関数の外でも同じ流儀）
    from ..graph import _spoken_text, _unspeakable_reason

    reason = _unspeakable_reason(_spoken_text(response_text))
    return None if reason is None else f"読み上げられる本文がありません: {reason}"


def _finish_problem(result: Any) -> str | None:
    """LLMResult の終わった理由が、拒否か出力の上限での打ち切りなら、その説明を返す。普通の終わり方なら None。

    各社の綴りのまま比べる (graph の _REFUSAL_FINISH / _TRUNCATED_FINISH。preflight の点検と同じ集合)。
    読めない値 (文字列でない、属性がない) は、問題なしとして通す: 判定の都合で、使える応答を捨てない。
    """
    from ..graph import _REFUSAL_FINISH, _TRUNCATED_FINISH

    finish = getattr(result, "finish_reason", None)
    if not isinstance(finish, str):
        return None
    if finish in _REFUSAL_FINISH:
        return f"モデルが応答を拒みました (finish_reason={finish})"
    if finish in _TRUNCATED_FINISH:
        return f"応答が出力の上限で切れました (finish_reason={finish})"
    return None


def _collab_reply_text(result: Any) -> str:
    """協働先の LLMResult から本文を取り出す。拒否と、出力の上限で切れた応答は例外にする。

    WHY: 協働先の Agent は _run_agent が空・打ち切り・拒否を見て、失敗ならフォールバックの単一ノードへ回る。
         フォールバックとツールなしの単一ノードの応答は、終わった理由を見ないまま本文だけを返していた。
         構造化 JSON の打ち切りは _collab_response_problem が断片として弾くが、プレーンな文の打ち切りは、
         途中で切れた文を協働先の声で話してしまう。

    Raises:
        RuntimeError: 拒否、または出力の上限で切れた応答 (_ask_character_impl の失敗の道へ流れる)
    """
    problem = _finish_problem(result)
    if problem is not None:
        raise RuntimeError(f"協働先の{problem}")
    return result.text


def _reset_session_state(session_id: str) -> None:
    """セッション状態をリセットする (set_ask_character_context から呼ばれる)。"""
    if not session_id:
        return
    with _ask_state_lock:
        _ask_counts[session_id] = 0
        _previous_targets[session_id] = ""


def _next_ask_state(session_id: str) -> tuple[int, str]:
    """カウントをインクリメントし、(新しい ask_index, インクリメント前の直前 target の slug) を返す。

    session_id が空の場合は (1, "") を返し、状態は保持しない。
    """
    if not session_id:
        return (1, "")
    with _ask_state_lock:
        idx = _ask_counts.get(session_id, 0) + 1
        _ask_counts[session_id] = idx
        prev = _previous_targets.get(session_id, "")
    return (idx, prev)


def _record_target(session_id: str, target_slug: str) -> None:
    """ask_character 完了後に直前 target の slug を記録する。

    WHY slug: 2 人目以降の導入セリフに入れる「先ほど…に同じ問いを振りました」の相手の名前を、話し手の
    呼び方の表 (characters.get_call_name) から引くため。display_name を覚えると、表を引けない。
    """
    if not session_id:
        return
    with _ask_state_lock:
        _previous_targets[session_id] = target_slug


def _register_bg_tts_event(session_id: str, event: threading.Event) -> None:
    """協働応答 TTS バックグラウンドスレッドの完了 event を session に登録する。

    `wait_bg_tts_complete` (= graph._tts_node の caller 最終応答 TTS 投入前 +
    run_loop の playback queue close 前) で完了を待つために使用する。
    """
    if not session_id:
        return
    with _ask_state_lock:
        _bg_tts_events.setdefault(session_id, []).append(event)


def cancel_bg_tts(session_id: str) -> int:
    """指定 session の bg_tts cancel flag を set する (Phase 0.5-B-β-2)。

    run_loop の on_handraise_close callback (= 却下/lapse 時) から呼ばれる。
    本関数で阻止できるのは以下 3 種類:
      - 未起動の _bg_tts_synthesize daemon thread の tts_synthesize 呼出
      - _wrapped_on_chunk_ready の on_tts_chunk 投入
      - 導入セリフ TTS の起動 (set_ask_character_context 後の最初の _ask_character_impl
        呼出より前にキャンセルされた場合)

    既に subprocess.run(voicepeak.exe ...) で合成中の chunk は OS レベルで止め
    られない。再生中の chunk も止められない (playback worker が play_audio_file で
    block 中)。これらは β-2-3 の playback queue drain でも破棄できないが、未投入
    の chunks (= まだ queue に乗っていない、もしくは合成中の VOICEPEAK の次の
    chunk) は本フラグで阻止できる。

    Args:
        session_id: cancel 対象の session_id (空文字なら no-op で 0 返却)

    Returns:
        cancel flag set 時点で session に登録されていた bg_tts event 数
        (= 影響を受ける可能性のある bg_tts thread 数の指標)。0 は「未登録」または
        「対象なし」を示す (= 呼出側が「効果なかった」と判別する用途、現状ログのみ)。
    """
    if not session_id:
        return 0
    with _ask_state_lock:
        flag = _bg_cancel_flags.get(session_id)
        if flag is None:
            return 0
        flag.set()
        # 影響範囲は登録済 bg_tts event 数で示す (= 起動済 bg_tts thread の概数)。
        n = len(_bg_tts_events.get(session_id, []))
    logger.info(
        "ask_character cancel_bg_tts: session=%s pending_bg_tts=%d",
        session_id, n,
    )
    return n


def wait_bg_tts_complete(session_id: str, timeout: float = 180.0) -> None:
    """指定 session の全 bg_tts (協働応答 TTS バックグラウンド合成) の完了を待つ。

    graph.py の _tts_node (caller の最終応答 TTS 投入前) と run_loop.py の
    playback queue close 前で呼び出される。完了を待ち終わった events は dict から
    取り除かれるため、複数回呼んでも問題ない (空リストになる)。

    Args:
        session_id: 待機対象の session_id (空文字なら no-op)
        timeout:    1 event あたりの最大待機秒数 (default: 180)
    """
    if not session_id:
        return
    with _ask_state_lock:
        events = _bg_tts_events.pop(session_id, [])
    if not events:
        return
    logger.info(
        "wait_bg_tts_complete: session=%s pending=%d events 待機開始",
        session_id, len(events),
    )
    for ev in events:
        ev.wait(timeout=timeout)
    logger.info("wait_bg_tts_complete: session=%s 全 events 完了", session_id)


def set_ask_character_context(
    *,
    on_tts_chunk: Callable | None = None,
    tts_output_dir: str = "./data/audio",
    common: dict | None = None,
    caller_slug: str = "",
    on_pose_ready: Callable | None = None,
    status_manager: Any = None,
    tell_lost_voice: bool = True,
    stream_context: str | None = None,
) -> None:
    """Agent 実行前にコンテキストをセットする。graph.py の _generation_node から呼ばれる。

    Args:
        on_pose_ready: target 応答の pose 切替予約コールバック。
                       (slug: str, pose: str) -> None。
                       graph.py の _tts_node が caller の pose 切替で使うものと
                       同じ関数 (_on_pose_ready) を渡す想定。
        status_manager: Phase 0.5-B-β-1 commit 4 で追加。target キャラの HUD
                       ステータス反映に使う CharacterStatusManager。None なら
                       ステータス反映 no-op (= 後方互換、Phase 0.5-B-α 以前と同じ)。
        tell_lost_voice: 協働先の声が届かないときの知らせと、復旧の声を作るか。点検は False を渡す。
        stream_context: 配信文脈 (今日の配信のメモ)。協働先の設定文に入れる。None か空なら、見出しも入れない。
    """
    _on_tts_chunk_var.set(on_tts_chunk)
    _tts_output_dir_var.set(tts_output_dir)
    _common_var.set(common or {})
    _caller_slug_var.set(caller_slug)
    _on_pose_ready_var.set(on_pose_ready)
    _status_manager_var.set(status_manager)
    _tell_lost_voice_var.set(tell_lost_voice)
    _stream_context_var.set(stream_context)
    # ターン開始時に呼出し回数と直前 target をリセット (各ターン独立にカウント)。
    # graph.py の _generation_node がターン開始時に 1 回呼ぶ前提。
    session_id = (common or {}).get("session_id", "")
    _reset_session_state(session_id)
    # Phase 0.5-B-β-2: cancel flag を session_id 単位でクリーンに作る。前ターンで
    # set されていた flag を継承すると、今ターンの bg_tts が起動直後に skip され
    # てしまうため、新規 Event で上書きする。session_id 空文字なら no-op (= 後方
    # 互換、テスト等で session_id 未指定パターンに対応)。
    if session_id:
        with _ask_state_lock:
            _bg_cancel_flags[session_id] = threading.Event()


def reset_ask_character_context() -> None:
    """テスト用: contextvars と session 状態をデフォルトにリセットする。"""
    _on_tts_chunk_var.set(None)
    _tts_output_dir_var.set("./data/audio")
    _common_var.set({})
    _caller_slug_var.set("")
    _chunk_done_event_var.set(None)
    _on_pose_ready_var.set(None)
    _status_manager_var.set(None)
    _tell_lost_voice_var.set(True)
    _stream_context_var.set(None)
    with _ask_state_lock:
        _ask_counts.clear()
        _previous_targets.clear()
        _bg_tts_events.clear()
        _bg_cancel_flags.clear()


# ─── MCP サーバー ──────────────────────────────────────────────────

_mcp = None


def _get_mcp():
    """FastMCP インスタンスを遅延初期化する。"""
    global _mcp
    if _mcp is None:
        from fastmcp import FastMCP
        _mcp = FastMCP(
            "aibyss-ask-character",
            instructions=(
                "他の AITuber キャラクターに質問するツール。"
                "自分の専門外の質問や、別の視点が欲しい場合に使用してください。"
            ),
        )
        _register_tools(_mcp)
    return _mcp


def _register_tools(mcp):
    """ツールを MCP サーバーに登録する。"""

    @mcp.tool()
    def ask_character(character_slug: str, question: str) -> str:
        """
        他の AITuber キャラクターに質問する。

        自分の専門外の質問や、別の視点が欲しい場合に使用する。
        character_slug は相手のキャラクター識別子:
        - "mimi": ミミ・オクタヴィア（美学・価値観）
        - "chisame": 波心ちさめ（データ・論理）
        - "sakura": 八重笠さくら（感情・心理安全）
        - "octamaid": オクタメイド（補助・進行）

        自分自身の slug は指定しないこと。1 応答で最大 2 回まで。
        """
        return _ask_character_impl(character_slug, question)


def _ask_character_impl(character_slug: str, question: str) -> str:
    """
    協働先キャラクターの Agent を実行し、TTS 合成 + 再生キュー投入を行い、
    応答テキストを返す。

    協働先は ReAct Agent として実行されるが、ツールセットから ask_character のみ除外
    (再帰防止)。retrieve_memory / web_search は利用可能。

    協働先から応答を得られなかったとき (例外、空の応答、読み上げられない形の応答、拒否、出力の上限での打ち切り、
    _COLLAB_JOIN_TIMEOUT_SEC 秒の時間切れ) は、協働先の TTS も吹き出しも出さず、caller には
    「<協働先の呼び方>から応答を得られませんでした」とだけ返す (旧実装は「エラー: ...」を協働先の声で読み上げていた)。
    協働先の呼び方は、caller の呼び方の表から引く (characters.get_call_name。例: アルカからちさめさんは「ちさめさん」)。
    協働先は定型句も話さない (話すと、caller が実在しない発話に反応してしまう)。
    失敗は劣化の種類 collab_error に数え (V2 の /status の帯)、応答が得られたら回復を記録する。

    応答は得られたのに、協働先の声が最初から作れなかったときは、決まった役が知らせ、caller には代わりに伝える
    ための文を返す (_reply_for_unheard_target)。

    聞けるのは 1 ターンに _MAX_ASKS_PER_TURN 回まで。それを越えた呼び出しは、協働先を呼ばずにすぐ返す
    (自分自身や知らない相手を指定した呼び出しは数えない)。
    """
    # 遅延 import で循環参照を回避
    from ..characters import get_call_name, get_character, load_system_prompt
    from ..graph import _compose_system_prompt
    from ..skill_loader import build_skills_prompt

    caller_slug = _caller_slug_var.get()

    # 自己呼出し防止
    if character_slug == caller_slug:
        logger.warning("自分自身 (%s) への ask_character は禁止です。", character_slug)
        return f"エラー: 自分自身 ({character_slug}) には質問できません。別のキャラクターを指定してください。"

    # 1. キャラクター設定の取得
    try:
        target_char = get_character(character_slug)
    except KeyError:
        logger.warning("未知のキャラクター slug: %s", character_slug)
        return f"エラー: キャラクター '{character_slug}' は存在しません。"

    # 声で話さないキャラ (speaks=False。例: 配信者本人の ruka) には質問しない。
    # WHY: 協働先の答えは、そのキャラの声で視聴者へ読み上げる。声の無いキャラに答えさせると、合成に
    #      失敗するか、無い声のまま黙っているのに caller だけが「答えがあった」と受け取ってしまう。
    if not target_char.speaks:
        logger.warning("声で話さないキャラ (%s) への ask_character は受け付けません。", character_slug)
        return f"エラー: {target_char.display_name}は声で話さない設定なので、質問できません。別のキャラクターを指定してください。"

    # 呼び出し元キャラ (話し手) を取得する。分からないとき (caller_slug が空、または未登録) は、ルカが聞いた扱い。
    try:
        caller_char = get_character(caller_slug) if caller_slug else None
    except KeyError:
        caller_char = None

    # LLM への指示に入れる名前は、決まった呼び方の表 (characters.get_call_name) から取る。
    # WHY: 以前は、導入セリフが相手を通り名 (nickname) で呼ぶよう指示していた。通り名には敬称がなく、その指示が
    #      設定文の呼び方の決まりより強く効いて、アルカの導入セリフが、さくらを「さくらさん」でなく「さくら」と呼んだ。
    #      表示名で書くと、フルネームで呼ばせてしまう。呼び方は「だれが、だれを」で決まるので、見る側を取り違えない:
    #        - 協働先へ渡す文: 協働先から見た、話し手 (分からないときはルカ) とルカの呼び方
    #        - 話し手へ返す文: 話し手から見た、協働先とルカの呼び方
    speaker_slug = caller_char.slug if caller_char else None  # 話し手が分からないときは None (表を持たない扱い)
    caller_called_by_target = get_call_name(character_slug, speaker_slug or "ruka")
    ruka_called_by_target = get_call_name(character_slug, "ruka")
    target_called_by_caller = get_call_name(speaker_slug, character_slug)
    ruka_called_by_caller = get_call_name(speaker_slug, "ruka")

    # ターン内 ask_character 呼出し回数をカウントアップ + 直前の target を読み出す。
    # 2 回目以降は _generate_intro が「ルカへの受け止めコメント」を省くプロンプトに
    # 切り替えるため、ask_index と previous_target_slug を後段に渡す。
    # session_id をキーにした module-level dict を使う (contextvars だと
    # LangGraph の ToolNode 子 context で値が伝搬しないため)。
    common_dict = _common_var.get() or {}
    session_id = common_dict.get("session_id", "")
    # WHY 待ちより先に数える: もう聞けないと分かっている呼び出しで、前の協働先の合成を待たせないため。
    ask_index, previous_target_slug = _next_ask_state(session_id)
    if ask_index > _MAX_ASKS_PER_TURN:
        logger.warning(
            "ask_character は 1 ターンに %d 回までです。協働先を呼ばずに返します [caller=%s target=%s %d 回目]",
            _MAX_ASKS_PER_TURN, caller_slug, character_slug, ask_index,
        )
        return _ASK_LIMIT_REPLY

    # 直前の ask_character の協働応答 TTS バックグラウンド合成完了を待つ。
    # これがないと、2 回目の ask_character が始まる際 (caller LLM が次の判断を
    # 出した直後) に「caller の問いかけ TTS」が VOICEPEAK FIFO ワーカーキューに
    # 直前 target の chunks と並行で投入され、再生順序が乱れる
    # (例: 「ちさめ chunk1 → mimi のさくらへの問いかけ → ちさめ chunk2,3 → さくら」)。
    # caller LLM 推論時間が直前 target の TTS 合成と並行で進むため、ここで待つ
    # 時間は実用上ゼロ〜数十秒に収まる。直前 target が再生中なら配信上の空白は
    # 発生しない (= 直前の発話が続いている間に wait する形になる)。
    wait_bg_tts_complete(session_id)

    # Phase 0.5-B-β-2: cancel flag を取得して closure に保持する。run_loop の
    # on_handraise_close callback から cancel_bg_tts(session_id) で set される可能性が
    # ある。導入セリフ TTS / _wrapped_on_chunk_ready / _bg_tts_synthesize の
    # 各箇所で is_set() チェックして以降の処理を skip する。
    # _bg_tts_synthesize は別 thread (= contextvars 引き継ぎ問題あり) で走るため、
    # ここでメインスレッドの dict から取得して closure 経由で渡す。
    with _ask_state_lock:
        cancel_flag = _bg_cancel_flags.get(session_id)

    logger.info(
        "ask_character 実行: caller=%s target=%s ask_index=%d previous=%s question=%r",
        caller_slug, character_slug, ask_index, previous_target_slug or "(none)",
        question[:80],
    )

    # 2. モデル決定
    model_override = os.environ.get("L2_ASK_CHARACTER_MODEL_OVERRIDE", "")
    if model_override:
        model = model_override
        provider = os.environ.get("L2_LLM_PROVIDER", "openai")
    elif target_char.llm_model:
        model = target_char.llm_model
        provider = target_char.llm_provider
    else:
        provider = os.environ.get("L2_LLM_PROVIDER", "openai")
        model = os.environ.get("L2_LLM_MODEL", "gpt-5.4-mini")

    # 3. システムプロンプト + 配信文脈 + 日付 + Skills
    # 並びは、同じキャラが話し手のとき (graph の _routing_node と _build_agent_graph) と同じにする。
    # WHY: 今日の日付と、ネタバレや先取りを避けるリストを、協働先も知って答えるため。Skills の手前まで同じ文字列
    #      なので、提供元の自動のキャッシュも、話し手のときと共有できる見込み。
    try:
        system_prompt = load_system_prompt(target_char)
    except FileNotFoundError:
        system_prompt = None

    system_prompt = _compose_system_prompt(system_prompt, _stream_context_var.get(), now=datetime.now())
    # 協働先は ask_character を持たないので、その使い方は渡さない (書いてあると、無い道具を呼ぼうとする)。
    skills_text = build_skills_prompt(character_slug, as_partner=True)
    parts = [p for p in [system_prompt, skills_text] if p]
    combined_prompt = "\n\n".join(parts) if parts else None

    # 4. 導入セリフ TTS (再生完了待ち) + 協働先 Agent 実行
    import threading
    common = _common_var.get()
    on_tts_chunk = _on_tts_chunk_var.get()
    tts_output_dir = _tts_output_dir_var.get()
    use_real_tts = os.environ.get("L2_USE_REAL_TTS", "false").lower() in ("true", "1", "yes")
    # 知らせと復旧の声の出し先。協働先の声と同じ列、同じ立ち絵の予約、同じカードを使い、挙手の却下では黙る。
    # WHY ここで作る: 知らせは背景のスレッドで作る。そこには contextvars が写らないので、先に取り出しておく。
    outlet = None
    if on_tts_chunk and _tell_lost_voice_var.get():
        outlet = voice_notices.VoiceOutlet(
            output_dir=tts_output_dir,
            on_tts_chunk=on_tts_chunk,
            on_pose_ready=_on_pose_ready_var.get(),
            status_manager=_status_manager_var.get(),
            is_cancelled=cancel_flag.is_set if cancel_flag is not None else None,
        )

    # 4a. 導入セリフを LLM 生成 (emotion JSON 付き) → TTS → 再生完了を待つ
    #     + 並行してちさめ LLM を開始 (待ち時間を最小化)
    #
    #     導入セリフ = ルカへのクッション + ちさめへの問いかけ (キャラの口調で一体生成)
    #     例: 「面白い質問ですわね。ちさめ、AIエージェントの最新動向について教えてちょうだい」

    # 4a-1. 導入セリフ LLM 生成 (軽量モデル、emotion JSON 付き)
    intro_response_text = ""
    if caller_char:
        intro_response_text = _generate_intro(
            caller_char=caller_char,
            target_char=target_char,
            user_question=question,
            ask_index=ask_index,
            previous_target_slug=previous_target_slug,
        )

    # 4a-2. 協働先に渡す文を作る (ちさめは会話の全体像を把握した上で応答できる。名前は協働先から見た呼び方)
    contextualized_question = _question_for_target(
        question, intro_response_text, caller_name=caller_called_by_target, ruka_name=ruka_called_by_target,
    )

    # 4a-3. 協働先 LLM を別スレッドで並行開始
    collab_result: list[str | None] = [None]
    collab_error: list[Exception | None] = [None]

    def _run_collab():
        try:
            collab_result[0] = _run_collaboration_agent(
                question=contextualized_question,
                model=model,
                provider=provider,
                combined_prompt=combined_prompt,
                character_slug=character_slug,
                common=common,
            )
        except Exception as exc:
            collab_error[0] = exc

    collab_thread = threading.Thread(target=_run_collab, daemon=True)
    collab_thread.start()
    logger.info("ask_character 協働先 LLM 並行開始: %s", character_slug)

    # 4a-4. 導入セリフ TTS → 再生完了を待つ (並行して協働先 LLM が走る)
    if on_tts_chunk and use_real_tts and caller_char and intro_response_text:
        # Phase 0.5-B-β-2: cancel flag set されていれば導入セリフ TTS スキップ。
        # 既に却下/lapse されている場合 (= 稀だが、_generate_intro 中に挙手中
        # キャラが lapse する等) は導入セリフを流す意味がない。
        if cancel_flag is not None and cancel_flag.is_set():
            logger.info(
                "ask_character 導入セリフ TTS skip (cancel flag set): session=%s",
                session_id,
            )
        else:
            try:
                from ..tts import synthesize as tts_synthesize

                # Phase 0.5-D-2-α: 導入セリフ TTS の合成完了 chunks を投入する直前で
                # cancel_flag check するラッパー。
                #
                # 【WHY: cancel ガードは起動前 check だけでは不十分】
                # tts_synthesize 起動前 (= 上の cancel_flag check) では未 set だった
                # cancel_flag が、subprocess.run(voicepeak.exe...) で合成中に
                # lapse/却下で set されることがある (= 実走テスト 2026-05-09
                # logs/runs/run_loop_20260509_150431.log で観察)。chunks 投入直前
                # (= 合成完了後) でもう一度 check することで漏れを完全に阻止する。
                def _wrapped_intro_chunk_ready(
                    url: str, chunk_text: str, is_last: bool, character: str,
                ) -> None:
                    if cancel_flag is not None and cancel_flag.is_set():
                        logger.info(
                            "ask_character 導入セリフ chunk skip (cancel flag set): "
                            "session=%s character=%s",
                            session_id, character,
                        )
                        return
                    # Phase 0.5-F-3-fix (= 中間実走 14 シナリオ 1 で発覚した HUD 早期 READY 遷移修正):
                    # 導入セリフ chunk は **caller 応答全体の中の中間 chunk** であって、
                    # 真の最後ではない。VOICEPEAK の合成単位で is_last=True が立つが、
                    # 後続する caller まとめ TTS の最後 chunk が真の caller 応答最終。
                    # is_last=False に強制することで、`_run_playback_worker` の
                    # 「is_last=True chunk 物理再生完了時に set_status(READY)」ロジック
                    # (= run_loop.py:1897、Phase 0.5-B-β-3 commit 2 導入) の誤発火を防ぐ。
                    #
                    # 【WHY: F-3 wiring 切替で顕在化したが本質的に F-3 以前から潜在】
                    # 本バグは Phase 0.5-B-β-3 commit 2 から潜在していたタイミング依存
                    # バグ。callout 経路では caller まとめ LLM が ask_character 完了より
                    # 遅く完了する場合が多く偶然顕在化していなかったが、Gemini 多段階
                    # ask_character の高速ケース (= 中間実走 14 シナリオ 1) で顕在化。
                    # 案 R wiring (F-3) で raisehand 承認経路も callout 経路と同じ
                    # `run_pipeline` を通るようになり、同じ条件で顕在化しやすくなった。
                    is_last_safe = False
                    on_tts_chunk(url, chunk_text, is_last_safe, character)

                logger.info("ask_character 導入セリフ TTS: [%s] %s", caller_slug, intro_response_text[:60])
                tts_synthesize(
                    intro_response_text,
                    provider=caller_char.tts_provider,
                    voice=caller_char.tts_voice,
                    speaker=caller_char.slug,
                    output_dir=tts_output_dir,
                    on_chunk_ready=_wrapped_intro_chunk_ready,
                    kind="intro",
                )
                if voice_paths.path_of(caller_char.tts_provider) is None:
                    degradation.record_ok("tts_error")

                # 順序保証 (= 「導入セリフ → 本応答」の合成完了順) は VOICEPEAK FIFO
                # worker (= tts.py:_voicepeak_worker_fn) の直列合成 + playback queue の
                # FIFO 投入順 + ask_character.py 冒頭の wait_bg_tts_complete で実現する。
            except Exception as exc:
                # この行の文言は preflight が協働の TTS の失敗の判定に使う (test_preflight で固定)。
                logger.warning("導入セリフ TTS 失敗: %s", exc)
                # 導入の一言が鳴らないだけなので、caller への戻り値は変えない。劣化の帯 (V2 の /status) は、
                # 見張る声なら合成の入口が voice_paths に渡して出す。見張らない声 (VOICEPEAK など) だけ、ここで数える。
                if voice_paths.path_of(caller_char.tts_provider) is None:
                    degradation.record_failure(
                        "tts_error", model=caller_char.tts_provider, status=degradation.http_status_of(exc),
                    )

    # 4a-5. 協働先 LLM の完了を待つ (導入再生中に並行実行されていたので大部分は完了済み)
    collab_thread.join(timeout=_COLLAB_JOIN_TIMEOUT_SEC)
    if collab_thread.is_alive():
        failure = f"{_COLLAB_JOIN_TIMEOUT_SEC:g} 秒で終わりませんでした"
    elif collab_error[0] is not None:
        failure = f"{type(collab_error[0]).__name__}: {collab_error[0]}"
    else:
        failure = _collab_response_problem(collab_result[0])
    if failure is not None:
        # 協働先の声も吹き出しも状態の更新も出さず、caller には応答がなかったことだけを返す。
        # WHY: 旧実装は失敗の文 (「エラー: ...」) を協働先の声で読み上げていた (2026-11-01 の実 API の点検で再現:
        #      provider を渡し忘れて gemini のモデル名を OpenAI へ送り 404)。caller は導入セリフで相手に
        #      振った後なので、この戻り値を受けて自分の言葉でつなげる。時間切れのスレッドは止められないが、
        #      戻り値を読む人がいないので、後から終わっても声にはならない。
        #      ログの文言は preflight が協働の失敗の判定に使う (test_preflight で固定)。
        logger.error("ask_character 協働先 Agent 失敗: %s", f"[target={character_slug}] {failure}")
        # 劣化の帯 (V2 の /status) に数える。例外の本文は渡さない (C2 の正史に残るため)。status は例外の HTTP status
        # だけ (時間切れや空の応答には無い)。協働先の _run_agent は帯に数えないので、二重にならない。
        degradation.record_failure(
            "collab_error", model=model, status=degradation.http_status_of(collab_error[0]),
        )
        # 導入セリフで相手の名前を出した事実は残るので、次の呼び出しの「直前の相手」は更新する。
        _record_target(session_id, target_char.slug)
        return f"{target_called_by_caller}から応答を得られませんでした"
    degradation.record_ok("collab_error")
    response_text = collab_result[0]

    # 協働先の声が最初から作れず、視聴者に届かなかったら、その例外 (下の 5-d で決める)。caller への戻り値を変える。
    lost_voice: BaseException | None = None

    # 5. 協働先の応答を TTS 合成 + 再生キュー投入
    if on_tts_chunk and use_real_tts:
        from ..pipeline import _publish_bubble

        # 5-a. target の "考え中" bubble を発行する (filler 再生中のテロップ用)。
        # graph.py の _generation_node が caller の thinking bubble を出すのと同じ仕組みで、
        # filler が target の声で再生されている間、V2 HUD には target の thinking テキスト
        # (例: chisame「分析しています」/ sakura「んー……考え中ですよぉ」) を表示する。
        if common:
            try:
                _publish_bubble("thinking", target_char.slug, common)
            except Exception as exc:
                logger.warning(
                    "協働先 bubble.update(thinking) 発行失敗 (%s): %s",
                    target_char.slug, exc,
                )

        # Phase 0.5-B-β-1 commit 4: target キャラの HUD ステータスを THINKING に反映。
        # 上の _publish_bubble("thinking") と対になる V2 SSE event (= /status の
        # CharacterStatusManager 経由) を発火する。bridge filler が再生されている
        # 間 HUD カードが「考え中」(黄色) で表示される。bg_tts 合成失敗時は
        # _bg_tts_synthesize の finally で READY に戻る (= ステータス stuck 防止)。
        _status_manager_for_target = _status_manager_var.get()
        if _status_manager_for_target is not None:
            try:
                from ..character_status import CharacterStatus
                _status_manager_for_target.set_status(
                    target_char.slug, CharacterStatus.THINKING,
                )
            except Exception as exc:
                logger.warning(
                    "ask_character target THINKING 反映失敗 (%s): %s",
                    target_char.slug, exc,
                )

        # 5-b. target の bridge filler を再生キュー投入する (応答 TTS の合成中の空白を埋める)。
        # 「caller の問いかけ完了 → 即 target の応答が始まる」と target の VOICEPEAK 合成
        # (1 チャンク目 ~22 秒) を待つ間に視聴者の耳が空白を感じる。bridge filler
        # (例: chisame の「ええと……」/ sakura の「えっとぉ……」) を 1 つ挟むことで、
        # 受け止めの一言を経て自然に応答へ繋がる。bridge は事前生成キャッシュから取るため、
        # LLM/TTS のレイテンシも上乗せしない。
        # 相手の声の道が直ったばかりなら、つなぎの代わりに、本人が「戻りました」と言ってから答える。
        recovered = _play_sender_recovery(target_char.tts_provider, outlet)
        try:
            from ..filler import copy_for_playback, ready_made_kind, select_filler_path
            bridge_path, _ = select_filler_path(target_char.slug, "bridge")
            if recovered:
                pass
            elif bridge_path:
                # Phase 0.5-D-2-α: bridge filler 投入前に cancel_flag check。
                # 却下/lapse 後 or fallback 起動後に bridge filler が
                # _playback_queue に投入されないようにガードする (= 実走テスト
                # 2026-05-09 logs/runs/run_loop_20260509_155109.log で観察された
                # 「fallback パス後に sakura bridge filler が漏れて再生」現象の対処)。
                if cancel_flag is not None and cancel_flag.is_set():
                    logger.info(
                        "ask_character target bridge filler skip (cancel flag set): "
                        "[%s] session=%s",
                        target_char.slug, session_id,
                    )
                else:
                    # キャッシュの WAV は写してから渡す。そのまま渡すと、再生の後始末で
                    # キャッシュから消える (2026-11 に chisame と octamaid の bridge が消えていた。
                    # WHY は filler.copy_for_playback を参照)。写せなければ下の except でつなぎを省く。
                    playback_copy = copy_for_playback(
                        bridge_path, tts_output_dir, f"bridge_{target_char.slug}",
                    )
                    # chunk_text を空文字にする理由:
                    #   playback worker (run_loop.py:_run_playback_worker) は task["text"] を
                    #   bubble.update step="speaking" の表示テキストにそのまま流す。
                    #   filler 用の内部識別ラベル (e.g., "(target bridge filler)") をここに
                    #   渡すと HUD にそのまま出てしまうため、空文字を渡し、playback worker
                    #   側で「空文字なら speaking publish をスキップ」して直前の thinking
                    #   テロップを維持させる。
                    # 作り置きの声だと伝える。相手の声が届いていなければ、鳴らす直前に run_loop が飛ばす。
                    # WHY ここで決めない: 列に入れてから鳴るまでの間に、不調が分かることも、直ることもある。
                    mark = ready_made_kind.set("bridge")
                    try:
                        on_tts_chunk(
                            playback_copy.resolve().as_uri(),
                            "",
                            False,  # is_last=False — 本応答が続く
                            target_char.slug,
                        )
                    finally:
                        ready_made_kind.reset(mark)
                    logger.info(
                        "ask_character target bridge filler 投入: [%s] %s",
                        target_char.slug, bridge_path.name,
                    )
            else:
                logger.debug("target bridge filler なし: %s", target_char.slug)
        except Exception as exc:
            logger.warning("target bridge filler 投入失敗 (%s): %s", target_char.slug, exc)

        # 5-c. 協働応答 TTS 合成 + 再生キュー投入 (バックグラウンド実行)。
        #
        # tts_synthesize は VOICEPEAK の全チャンク合成完了まで同期ブロックする
        # (1 chunk あたり ~20 秒 × 数チャンク = 数十秒)。これを別スレッドに逃すことで、
        # _ask_character_impl は ToolNode 戻り値を即時 return → caller の Agent が
        # すぐ次の LLM 推論 (例: 次の ask_character の呼出し判断) に進める。
        #
        # 完了 event を session_id に紐付けて登録する。graph.py の _tts_node
        # (caller の最終応答 TTS 投入前) と run_loop.py の playback queue close
        # 前で wait_bg_tts_complete() を呼び順序を保証する。これが無いと:
        #   - caller の最終応答 TTS と target TTS が VOICEPEAK FIFO に同時投入されて
        #     交互合成・再生になる (= 「ちさめ chunk1 → mimi → ちさめ chunk2」)
        #   - playback queue の close sentinel が target chunks 投入前に送られて
        #     target が途中で切れる
        #
        # answering bubble は本応答 TTS の最初のチャンクが再生キュー投入される
        # 直前に発火させる (on_chunk_ready ラッパー経由)。これにより:
        #   - bridge filler 再生中は thinking テロップが維持される
        #   - 本応答 TTS の最初のチャンクが鳴り始めるタイミングで answering テロップ
        #     に切替
        bg_tts_done = threading.Event()
        first_chunk_seen = [False]
        # 声の最初の一切れが再生キューに入ったか、合成が終わった (成功・失敗・打ち切りのどれでも) ときに立てる。
        # caller へ返す前に、これを _TARGET_FIRST_CHUNK_WAIT_SEC まで待つ (定数の WHY を参照)。
        voice_started_or_ended = threading.Event()
        chunks_queued = [0]
        synth_error: list[BaseException | None] = [None]
        # contextvars はバックグラウンドスレッドの context isolation で値が
        # 引き継がれない可能性があるため、ここで値を取得してクロージャ経由で
        # _bg_tts_synthesize に渡す。
        on_pose_ready = _on_pose_ready_var.get()
        # Phase 0.5-B-β-1 commit 4: status_manager も同じく contextvars 引き継ぎ
        # 問題に対処するためメインスレッドで取得し、クロージャ経由で
        # _wrapped_on_chunk_ready / _bg_tts_synthesize から参照する。
        status_manager_capture = _status_manager_var.get()

        # response_text から pose と say_text を事前に抽出 (_wrapped_on_chunk_ready
        # で使用)。本応答 chunk 1 が投入される直前に on_pose_ready を呼ぶことで、
        # _pending_poses に予約するタイミングと _on_tts_chunk で pop されるタイミング
        # の順序が保証される (= bridge filler 投入時には予約がなく neutral、本応答
        # chunk 1 投入時に target_pose が予約されている状態を作る)。
        # Phase 0.5-B-β-3 commit 1: say_text も同時に取得し、TALKING metadata.text
        # に渡すことで HUD ダッシュボードに「response 部分のみ」を表示する
        # (= JSON 全文 ({"emotion":..., "response":..., ...}) が HUD に出てしまう
        # 不具合の修正、シナリオ 2 で観察)。通常応答経路の graph._tts_node も
        # 同じ前処理を行っており、metadata 形を統一する。
        from ..tts import _parse_voicepeak_json
        target_say_text, _, _, target_pose = _parse_voicepeak_json(response_text)

        def _wrapped_on_chunk_ready(url: str, chunk_text: str, is_last: bool, character: str) -> None:
            # Phase 0.5-B-β-2: cancel flag set されていれば chunk 投入 skip。
            # bg_tts thread の合成は止められないが、playback queue への投入を阻止
            # することで「却下後に target の応答音声が流れ続ける」状況を防ぐ。
            # answering bubble / pose 予約 / TALKING ステータスも合わせて skip する
            # (= これらは「target が話す」前提の演出なので、cancel 後は不要)。
            if cancel_flag is not None and cancel_flag.is_set():
                return

            # 本応答 TTS の最初のチャンクが投入される直前のフック
            if not first_chunk_seen[0]:
                first_chunk_seen[0] = True
                # answering bubble を発行
                if common:
                    try:
                        _publish_bubble("answering", target_char.slug, common)
                    except Exception as exc:
                        logger.warning(
                            "協働先 bubble.update(answering) 発行失敗 (%s): %s",
                            target_char.slug, exc,
                        )
                # target pose 予約 (= _pending_poses[target_char.slug] に格納)。
                # 直後の on_tts_chunk で _pending_poses.pop され、本応答 chunk 1 の
                # task["pose"] にセットされる。playback worker が再生直前に
                # set_pose で立ち絵切替。
                if on_pose_ready and target_pose:
                    try:
                        on_pose_ready(target_char.slug, target_pose)
                        logger.info(
                            "ask_character target pose 予約: %s → %s",
                            target_char.slug, target_pose,
                        )
                    except Exception as exc:
                        logger.warning(
                            "ask_character target pose 予約失敗 (%s): %s",
                            target_char.slug, exc,
                        )
                # Phase 0.5-B-β-1 commit 4: target の HUD ステータスを TALKING に
                # 反映。本応答 chunk 1 が playback queue に投入されるタイミングで
                # 反映 → V2 HUD カードが緑色 + 発話全文 (response_text) と pose
                # を metadata に表示。closure キャプチャ (status_manager_capture)
                # で contextvars の daemon thread 引継ぎ問題を回避済み。
                #
                # metadata の構造は graph._tts_node が通常応答経路で渡す形と統一
                # (= V2 SSE 受信側で同じ shape として扱える):
                #   - pose: target_pose (None なら null、HUD 側で fallback 描画)
                #   - text: response_text (= 協働先 LLM の full レスポンス)
                if status_manager_capture is not None:
                    try:
                        from ..character_status import CharacterStatus
                        # Phase 0.5-B-β-3 commit 1: text は say_text (= JSON parse 後の
                        # response 部分) を優先する。parse 失敗時は元の response_text に
                        # fallback (= 旧挙動、JSON 全文だが視認可能性は維持)。
                        talking_metadata: dict[str, Any] = {
                            "pose": target_pose if target_pose else None,
                            "text": target_say_text or response_text,
                        }
                        status_manager_capture.set_status(
                            target_char.slug,
                            CharacterStatus.TALKING,
                            metadata=talking_metadata,
                        )
                    except Exception as exc:
                        logger.warning(
                            "ask_character target TALKING 反映失敗 (%s): %s",
                            target_char.slug, exc,
                        )
            on_tts_chunk(url, chunk_text, is_last, character)
            # 声が再生キューに入った。ここから先の合成の失敗は「途中で切れた」なので、caller への戻り値は変えない
            # (視聴者は協働先の声を聞き始めている)。
            chunks_queued[0] += 1
            voice_started_or_ended.set()

        def _bg_tts_synthesize() -> None:
            # Phase 0.5-D-d-6 (= 中間実走 8 回目 take 1-2 hang 調査用ログ追加):
            # _bg_tts_synthesize daemon thread のライフサイクルを詳細追跡する。
            #
            # take 1-2 で sakura TTS が 50 秒走る間に mimi Agent が hang。本ログで
            # thread 起動 / 完了タイミングを正確に把握 → 「mimi Agent hang と sakura
            # TTS 合成」の時系列の関連性を切り分ける。
            _bg_tts_start = time.monotonic()
            logger.info(
                "_bg_tts_synthesize 開始 [target=%s]: session=%s thread_id=%d "
                "active_threads=%d",
                character_slug, session_id or "(none)",
                threading.get_ident(), threading.active_count(),
            )
            synthesize_failed = False
            cancelled = False
            try:
                # Phase 0.5-B-β-2: cancel flag set されていれば tts_synthesize 起動
                # を skip。VOICEPEAK の subprocess.run は止められないが、起動前なら
                # 完全に阻止できる (= 一番早い cancel タイミング、CPU/GPU 浪費なし)。
                if cancel_flag is not None and cancel_flag.is_set():
                    cancelled = True
                    logger.info(
                        "ask_character 協働応答 TTS skip (cancel flag set): "
                        "target=%s session=%s",
                        character_slug, session_id,
                    )
                    return
                from ..tts import synthesize as tts_synthesize
                tts_synthesize(
                    response_text,
                    provider=target_char.tts_provider,
                    voice=target_char.tts_voice,
                    speaker=target_char.slug,
                    output_dir=tts_output_dir,
                    on_chunk_ready=_wrapped_on_chunk_ready,
                    kind="target",
                )
                if voice_paths.path_of(target_char.tts_provider) is None:
                    degradation.record_ok("tts_error")
            except Exception as exc:
                synthesize_failed = True
                synth_error[0] = exc
                logger.warning(
                    "ask_character 協働応答 TTS 合成失敗 (%s): %s",
                    character_slug, exc,
                )
                # 劣化の帯 (V2 の /status) は、見張る声なら合成の入口が voice_paths に渡して出す。見張らない声
                # (VOICEPEAK など) だけ、ここで数える。例外の本文は渡さない (status は HTTP の値だけ)。
                if voice_paths.path_of(target_char.tts_provider) is None:
                    degradation.record_failure(
                        "tts_error", model=target_char.tts_provider, status=degradation.http_status_of(exc),
                    )
            finally:
                # Phase 0.5-B-β-3 commit 2: 正常系の READY 反映は playback worker
                # (= is_last chunk 物理再生完了時、run_loop._run_playback_worker)
                # に移動した。bg_tts 合成完了 != 物理再生完了の不整合を解消する
                # ため (= シナリオ 2 で観察、HUD で発話途中に灰色化する不具合)。
                #
                # ただし例外時 (= 合成失敗) と cancel 時は chunks が playback queue
                # に入らないため、playback worker 経由の READY 反映が走らない。
                # その場合は本 finally で READY を反映して UI stuck を防ぐ
                # (= fallback 経路、HUD カードが talking のまま残らないようにする)。
                #
                # 声が届かなかったときは、届かなかった文と印をカードに残す (ルカが見て読み上げられるように)。
                # 取り消しと、見張らない声の失敗では、今までどおり何も付けない。
                if (synthesize_failed or cancelled) and status_manager_capture is not None:
                    try:
                        from ..character_status import CharacterStatus
                        lost = voice_paths.failure_of(synth_error[0])
                        if lost is not None and not (cancel_flag is not None and cancel_flag.is_set()):
                            mark = voice_notices.CARD_CUT_OFF if lost.chunks else voice_notices.CARD_NOT_HEARD
                            status_manager_capture.set_status(
                                target_char.slug, CharacterStatus.READY,
                                metadata={"voice": mark, "text": target_say_text or response_text},
                            )
                        else:
                            status_manager_capture.set_status(
                                target_char.slug, CharacterStatus.READY,
                            )
                    except Exception as exc:
                        logger.warning(
                            "ask_character target READY 反映失敗 (%s): %s",
                            target_char.slug, exc,
                        )
                # Phase 0.5-D-d-6: thread 完了タイミングログ。take 1-2 で sakura TTS
                # 完了時刻 (= 本ログ) と mimi Agent 完了時刻のギャップを測るシグナル。
                _bg_tts_latency_ms = int((time.monotonic() - _bg_tts_start) * 1000)
                logger.info(
                    "_bg_tts_synthesize 完了 [target=%s]: session=%s "
                    "latency_ms=%d failed=%s cancelled=%s active_threads=%d",
                    character_slug, session_id or "(none)",
                    _bg_tts_latency_ms,
                    synthesize_failed, cancelled, threading.active_count(),
                )
                voice_started_or_ended.set()
                bg_tts_done.set()

        _register_bg_tts_event(session_id, bg_tts_done)
        threading.Thread(target=_bg_tts_synthesize, daemon=True).start()
        logger.info(
            "ask_character 協働応答 TTS 合成をバックグラウンド開始: target=%s session=%s",
            character_slug, session_id or "(none)",
        )

        # 5-d. 声の最初の一切れが再生キューに入るか、合成が終わるまで待ってから caller へ返す
        # (上限 _TARGET_FIRST_CHUNK_WAIT_SEC。WHY は定数を参照)。
        if not voice_started_or_ended.wait(timeout=_TARGET_FIRST_CHUNK_WAIT_SEC):
            logger.warning(
                "協働先の声の最初の一切れが %.0f 秒でできませんでした。今までどおり返します [target=%s]",
                _TARGET_FIRST_CHUNK_WAIT_SEC, character_slug,
            )
        elif synth_error[0] is not None and chunks_queued[0] == 0:
            lost_voice = synth_error[0]
            logger.warning(
                "協働先の声が視聴者に届いていません。caller にそう伝えます [target=%s]", character_slug,
            )

    # Phase 0.5-D-d-6: ask_character return 直前の active_threads を記録。
    # take 1-2 で「return 後 mimi Agent が走らない」現象の原因切り分け用 (= thread
    # 数の急増 / Lock contention の兆候を検出するベースライン値)。
    logger.info(
        "ask_character 完了: target=%s response_len=%d active_threads=%d",
        character_slug, len(response_text), threading.active_count(),
    )

    # 直前 target を更新 (次回 ask_character 呼出し時の導入セリフ生成で参照される)
    _record_target(session_id, target_char.slug)

    # Agent への戻り値: 応答元と再生済みであることを明確に伝える。
    # response_text は生の構造化 JSON のことがあるため、クリーンな発話文に整形して渡す
    # (= caller の暴走生成を防ぐ。_format_collab_result_for_caller の docstring 参照)。
    # 文中の相手とルカの名前は、caller から見た呼び方 (表から引いた target_called_by_caller / ruka_called_by_caller)。
    # caller 自身の名前 (caller_name) は「〜として述べてください」の自称で、呼び方の表の対象ではない。
    caller_name = caller_char.display_name if caller_char else "あなた"
    if lost_voice is not None:
        reply = _reply_for_unheard_target(
            voice_paths.failure_of(lost_voice), speaker_slug, target_char.slug, response_text, outlet, session_id,
        )
        return reply or _format_collab_voice_failed_for_caller(
            target_called_by_caller, caller_name, response_text,
        )
    return _format_collab_result_for_caller(
        target_called_by_caller, caller_name, response_text, ruka_called_by_caller,
    )


def _question_for_target(question: str, intro_response_text: str, *, caller_name: str, ruka_name: str) -> str:
    """協働先の Agent に渡す文を作る。名前は、どちらも協働先から見た呼び方。

    WHY 役割の一文: 協働先の設定文は、ルカと話す前提で書いてある。だれに答え、その声がどう流れるかを伝えないと、
         ルカへの返事や、話を締める言葉を作ってしまう。
    WHY 導入セリフは声にした文だけ: LLM の応答は emotion などの付いた JSON のことがある。視聴者が聞くのは response の
         文だけなので、協働先にも同じものを渡す (オクタメイドの画面用の LOG も入れない)。

    Args:
        question:            話し手の Agent が道具に渡した文 (ルカの発話そのものではない)
        intro_response_text: 導入セリフの LLM の応答。無ければ空文字
        caller_name:         話し手の呼び方 (話し手が分からないときは、ルカの呼び方)
        ruka_name:           ルカの呼び方
    """
    from ..graph import _spoken_text

    role = (
        f"あなたは今、{caller_name}から話を振られて答える役です。"
        f"あなたの答えは、そのままあなたの声で視聴者に流れ、そのあと{caller_name}が話を続けます。\n\n"
    )
    intro = _spoken_text(intro_response_text).strip()
    if not intro:
        return f"{role}{caller_name}からの質問です。{caller_name}に対して回答してください。\n質問: {question}"
    return (
        f"{role}{ruka_name}との会話の中で、{caller_name}があなたに聞いたこと: 「{question}」\n\n"
        f"{caller_name}は、あなたにこう語りかけました:\n"
        f"「{intro}」\n\n"
        f"{caller_name}に対して回答してください。"
    )


def _format_collab_result_for_caller(
    target_call_name: str,
    caller_name: str,
    response_text: str,
    ruka_call_name: str,
) -> str:
    """ask_character の協働応答を caller(Agent) へ返すツール結果文字列を組み立てる。

    WHY (生 JSON を渡さない): 協働先 Agent の生出力は構造化 JSON
    (```json{"emotion":{...}, "response":"..."}```) のことが多い。これをそのまま
    ツール結果として caller に渡すと、caller (特に gpt-5.5 等 reasoning 系) が
    「自分とは別スキーマの構造化 JSON」を入力に受け取り、推論が膨張・暴走する
    (実走 run_loop_20260531_164001 で mimi step3 が ~128k トークン出力 → 数分フリーズ +
    巨額課金。対照: 同じ生 JSON を claude-sonnet は正常処理)。そこで _parse_voicepeak_json
    で response 本文のみ抽出し、クリーンな発話文を渡す。TTS / HUD 経路と同じ抽出器を再利用
    し、プレーン文とエラー文字列はそのまま、octamaid の SAY / LOG 形式は SAY の行だけになる。

    Args:
        target_call_name: 協働先キャラの、caller (話し手) からの呼び方 (例 "ちさめ"。characters.get_call_name で引く)
        caller_name:      呼出元キャラの表示名 (例 "ミミ・オクタヴィア")。「〜として述べてください」の自称で使う
        response_text:    協働先 Agent の生出力 (構造化 JSON or プレーン文)
        ruka_call_name:   caller からの配信者ルカの呼び方 (例 "ルカ"、さくらなら "ルカさん"。characters.get_call_name で引く)。
                          既定値は持たない: 省略できると、さくらさんにも「ルカ」と書いた文が黙って出てしまうため

    Returns:
        caller の Agent に渡すツール結果文字列 (クリーンな発話文 + 振る舞い指示)。
    """
    from ..tts import _parse_voicepeak_json

    say_text, _, _, _ = _parse_voicepeak_json(response_text)
    clean = say_text or response_text  # 抽出が空振りしたら元テキストにフォールバック
    return (
        f"【{target_call_name}からの応答】\n"
        f"{clean}\n\n"
        f"【重要な指示】\n"
        f"- 上記は{target_call_name}が話した内容です（{ruka_call_name}からの応答ではありません）。\n"
        f"- この応答はすでに{target_call_name}の声で視聴者に直接再生されています。\n"
        f"- 逐語的な要約や繰り返しは不要です。「聞いてまいりました」「こう言っていました」"
        f"「○○さんによると」のような第三者報告調も不要です。\n"
        f"- まず{target_call_name}の発言に直接リアクション（同意・補足・関連付け・異論など）を返してください。\n"
        f"  例: 「そうですわね、構造としてはまさにその通り」"
        f"「{target_call_name}の言う『◯◯』、まさに核心ですわね」のような直接的な呼応。\n"
        f"- そのリアクションを起点に、{caller_name}として自分の視点・感想・次の展開を述べてください。\n"
        f"- 振った相手の発言を無視して独白的に締めることは避けてください"
        f"（視聴者には『振った意味がない』と映ります）。\n"
        f"- {target_call_name}がすでに話し終えた前提で、自然に会話を続けてください。"
    )


def _format_collab_voice_failed_for_caller(
    target_call_name: str,
    caller_name: str,
    response_text: str,
) -> str:
    """協働先の声が作れず、視聴者に届かなかったときに、caller(Agent) へ返すツール結果を組み立てる。

    WHY: いつもの戻り値 (_format_collab_result_for_caller) は「この応答はすでに協働先の声で視聴者に
    再生されています」と伝え、協働先の発言に直接呼応させる。声が出ていないのにそう伝えると、caller は
    視聴者が聞いていない発言を受けて話してしまう (「さくらの言う◯◯」など)。そこで中身は渡したうえで、
    話した前提にしないこと、要るなら自分の言葉で短く紹介することを伝え、会話を途切れさせない。
    声や仕組みの不調には触れさせない (配信でエラーを読み上げない、という方針と同じ)。

    Args:
        target_call_name: 協働先キャラの、caller (話し手) からの呼び方 (例 "さくら"。characters.get_call_name で引く)
        caller_name:      呼出元キャラの表示名 (例 "ミミ・オクタヴィア")。「〜として述べてください」の自称で使う
        response_text:    協働先 Agent の生出力 (構造化 JSON or プレーン文)

    Returns:
        caller の Agent に渡すツール結果文字列 (協働先の考え + 振る舞い指示)。
    """
    from ..tts import _parse_voicepeak_json

    say_text, _, _, _ = _parse_voicepeak_json(response_text)
    clean = say_text or response_text  # 抽出が空振りしたら元テキストにフォールバック
    return (
        f"【{target_call_name}の考え（声は視聴者に届いていません）】\n"
        f"{clean}\n\n"
        f"【重要な指示】\n"
        f"- 上記は{target_call_name}の考えですが、声にできず、視聴者には聞こえていません。\n"
        f"- {target_call_name}が話した前提で返さないでください"
        f"（「{target_call_name}の言う◯◯」「今の{target_call_name}の話」のような呼応はしない）。\n"
        f"- 必要なら、上の内容を{caller_name}として自分の言葉で短く紹介してから"
        f"（例: 「{target_call_name}は◯◯と考えているそうです」）、自分の視点・感想を続けてください。\n"
        f"- 声や機械の不調には触れないでください。"
    )


# ─── 協働先の声が届かないとき ─────────────────────────────────────


def _play_sender_recovery(target_provider: str, outlet: voice_notices.VoiceOutlet | None) -> bool:
    """オクタメイドが答える直前に呼ぶ。「送り出しが戻りました」の予約があれば、答えの前に鳴らす。

    Args:
        target_provider: 協働の相手の TTS エンジン (オクタメイドの送り出しでなければ何もしない)
        outlet:          声の出し先。None なら作らない (点検)

    Returns:
        鳴らしたか。False なら、呼ぶ側はいつものつなぎを鳴らす

    言うかどうかは、前の声 (話し手の導入セリフ) が鳴り終わった時に決める。
    WHY: 先に列へ入れると、鳴るまでの間にまた壊れても「戻りました」と言ってしまう。待っても無音は増えない
         (答えは、復旧の声が鳴っている間に作る)。

    WHY カードに触らず、is_last の印も外す: 続けて本人が答える。印を付けると、鳴り終わった時に再生の側がカードを
         READY にし、答えを作っている間に灰色になる。
    """
    if outlet is None or voice_paths.path_of(target_provider) != voice_paths.SENDER:
        return False
    put, wait_until_played = outlet.on_tts_chunk, voice_notices.wait_until_played.get()

    def may_start() -> bool:
        if wait_until_played is not None and not wait_until_played():
            return False
        return not outlet.cancelled() and not voice_paths.is_down(voice_paths.SENDER)

    result = voice_notices.play_reserved_recovery(voice_paths.SENDER, dataclasses.replace(
        outlet, status_manager=None, may_start=may_start,
        on_tts_chunk=lambda url, chunk_text, _is_last, slug: put(url, chunk_text, False, slug),
    ))
    return result is not None and result.spoken


def _reply_for_unheard_target(
    failure: voice_paths.VoiceFailure | None,
    caller_slug: str | None,
    target_slug: str,
    answer: str,
    outlet: voice_notices.VoiceOutlet | None,
    session_id: str,
) -> str | None:
    """協働先の声が 1 つも届かなかったとき、決まった役に知らせてもらい、caller へ返す文を作る。

    上から順に見て、最初に当たった行にする。

      1. 判定が無い (見張らない声)、caller が分からない、知らせを作らない設定、取り消し
                                        → だれも知らせない。None
      2. caller 自身の声の道が不調      → だれも知らせない。None (代弁も届かない。caller の番で graph が知らせる)
      3. この不調は、もう知らせてある   → だれも知らせない。「まだ届いていないので、代わりに伝えます」の文
      4. アルカがオクタメイドに聞いた   → アルカ自身が、知らせも答えも話す文
      5. オクタメイドが聞いた           → オクタメイド自身が、知らせも答えも話す文
      6. オクタメイドの声が届かない     → アルカが知らせる
      7. スタジオの人の声が届かない     → オクタメイドが知らせる
      6 と 7 は、知らせが始まれば「いま知らせました」の文、始まらなければ「まだだれも知らせていない」の文

    3 のほかは、不調を「知らせた」と帳簿に付ける (caller が話して知らせる 4、5 と、だれも知らせていない文も同じ。
    どれも、次に話す caller が、声が届いていないことを伝えるため)。

    Args:
        failure:     協働先の合成の失敗の判定
        caller_slug: 協働を頼んだキャラ。分からなければ None
        target_slug: 声が届かなかった協働先
        answer:      協働先の答え (LLM の応答のままでよい)
        outlet:      知らせの声の出し先。None なら知らせを作らない
        session_id:  知らせが終わるのを caller の最後の声に待たせるための session

    Returns:
        caller へ返す文。None なら、呼び出し側は今までの文 (_format_collab_voice_failed_for_caller) を返す
    """
    from ..characters import get_character

    # WHY 取り消しも見る: 挙手の却下や Agent の時間切れの後は、caller の声も捨てられる。ここで「知らせた」にすると、
    #      だれも聞いていないのに、次からの知らせが止まる。
    if failure is None or not caller_slug or outlet is None or outlet.cancelled():
        return None
    caller_path = voice_paths.path_of(get_character(caller_slug).tts_provider)
    if caller_path is not None and voice_paths.is_down(caller_path):
        return None
    if failure.told:
        return voice_notices.relay_again(caller_slug, target_slug, answer)

    if caller_slug == voice_notices.ARUKA and failure.path == voice_paths.SENDER:
        scene, reply = "aruka_asked", voice_notices.aruka_asked(target_slug, answer)
    elif caller_slug == voice_notices.OCTAMAID:
        scene = "octamaid_asked"
        reply = voice_notices.octamaid_asked(target_slug, answer, path_down=failure.scope == "path")
    else:
        if failure.path == voice_paths.SENDER:
            scene, teller, tell = "tell_voice_unheard", voice_notices.ARUKA, voice_notices.tell_voice_unheard
        else:
            scene, teller, tell = "say_target_missed", voice_notices.OCTAMAID, voice_notices.say_target_missed
        if _tell_in_background(functools.partial(tell, target_slug, caller_slug), outlet, session_id):
            voice_paths.mark_told(failure.unit, scene=scene)
            return voice_notices.relay_first(caller_slug, target_slug, teller, answer)
        if outlet.cancelled():
            return None
        scene, reply = "relay_untold", voice_notices.relay_untold(caller_slug, target_slug, answer)
    if reply is not None:  # 名前や中身を入れられなければ、今までの文になる。その文では、だれも知らせない
        voice_paths.mark_told(failure.unit, scene=scene)
    return reply


def _tell_in_background(
    tell: Callable[[voice_notices.VoiceOutlet], voice_notices.NoticeResult],
    outlet: voice_notices.VoiceOutlet,
    session_id: str,
) -> bool:
    """知らせを背景のスレッドで作り、最初の一切れが再生の列に入るか、作れずに終わるまで待つ。

    WHY 背景: 知らせの残りを合成している間に、caller の LLM を次へ進めるため。caller の最後の声は、協働先の声と同じ
         完了の印 (_register_bg_tts_event) を待つので、知らせの後に並ぶ。
    WHY 最初の一切れを待つ: caller へ返す文が「知らせました」か「だれも知らせていません」かは、それで決まる。

    _TARGET_FIRST_CHUNK_WAIT_SEC 秒を越えたら、その知らせはあきらめる。合成は途中で止められないが、後からできた
    声は列に入れない (「だれも知らせていない」と伝えた後に鳴ると、話が食い違うため)。

    Args:
        tell:       出し先を受け取って、知らせを作って流す関数
        outlet:     声の出し先
        session_id: 完了の印を登録する session

    Returns:
        知らせが始まった (一切れでも列に入った) か
    """
    lock = threading.Lock()  # 「列に入れる」と「あきらめる」を、必ずどちらか先に決める
    started, abandoned = False, False
    settled, done = threading.Event(), threading.Event()

    def on_tts_chunk(url: str, chunk_text: str, is_last: bool, slug: str) -> None:
        nonlocal started
        with lock:
            if not abandoned:
                outlet.on_tts_chunk(url, chunk_text, is_last, slug)
                started = True
                settled.set()
                return
        # あきらめたのと入れ違いに届いた一切れ。もう TALKING になっているカードを戻す (鳴らないので、再生の側は戻さない)。
        if outlet.status_manager is not None:
            from ..character_status import CharacterStatus
            outlet.status_manager.set_status(slug, CharacterStatus.READY)

    def run() -> None:
        try:
            tell(dataclasses.replace(
                outlet, on_tts_chunk=on_tts_chunk, is_cancelled=lambda: abandoned or outlet.cancelled(),
            ))
        except Exception as exc:  # noqa: BLE001 - 知らせが出ないだけで、協働を落とさない
            logger.warning("協働先の声が届かないことの知らせに失敗: %s", type(exc).__name__)
        finally:
            settled.set()
            done.set()

    _register_bg_tts_event(session_id, done)
    threading.Thread(target=run, daemon=True).start()
    settled.wait(timeout=_TARGET_FIRST_CHUNK_WAIT_SEC)
    with lock:
        if not started:
            abandoned = True
            done.set()  # もう列には何も入らないので、caller の最後の声を待たせない
        return started


def _run_collaboration_agent(
    *,
    question: str,
    model: str,
    provider: str,
    combined_prompt: str | None,
    character_slug: str,
    common: dict,
) -> str:
    """
    協働先の ReAct Agent を構築・実行する。

    ask_character を除外したツールセット (retrieve_memory + web_search) を持つ。
    BubbleToolCallbackHandler も接続し、ツール呼び出し時の bubble 表示を維持。

    応答の終わり方も見る (_collab_reply_text): 拒否と、出力の上限で切れた応答は、どの経路 (Agent、そのフォールバック、
    ツールなし、langgraph なし) でも例外にする。読み上げられない本文の判定は、呼び出し側の _collab_response_problem。

    Raises:
        RuntimeError: 拒否、または出力の上限で切れた応答。ほかの例外は Agent と LLM の呼び出しのもの
    """
    from ..graph import (
        _load_mcp_tools,
        _get_llm_for_agent,
        _run_agent,
        BubbleToolCallbackHandler,
    )

    try:
        from langgraph.prebuilt import create_react_agent
    except ImportError:
        # LangGraph なし → 単純 LLM 呼出しにフォールバック
        # ログ強化 L-3: caller_slug=character_slug (target = 応答する側) でログ識別
        from ..llm import call_llm
        result = call_llm(
            question, model=model, provider=provider,
            system_prompt=combined_prompt,
            caller_slug=character_slug,
        )
        return _collab_reply_text(result)

    # ツールセットから ask_character を除外 (再帰防止)
    # ログ強化 L-3: ask_character のターゲット (= target、応答する側) を渡してログ識別
    all_tools = _load_mcp_tools(character_slug=character_slug)
    collab_tools = [t for t in all_tools if t.name != "ask_character_tool"]

    if not collab_tools:
        # ツールなし → 単純 LLM 呼出し
        from ..llm import call_llm
        result = call_llm(
            question, model=model, provider=provider,
            system_prompt=combined_prompt,
            caller_slug=character_slug,
        )
        return _collab_reply_text(result)

    # retrieve_memory 用の contextvars をセット (協働先も記憶検索できるように)
    from .retrieve_memory import set_retrieval_context
    set_retrieval_context(
        stream_id=common.get("stream_id"),
        exclude_event_ids=[],
    )

    llm = _get_llm_for_agent(provider, model)
    # 並列ツール呼び出しを抑制 (graph.py と同じ理由: S999 対策)。
    # 協働先 Agent は ask_character を呼べないため再帰並列の懸念は無いが、
    # web_search / retrieve_memory も同時実行されると音声レイテンシが乱れるため
    # 抑制しておく。
    bound_llm = (
        llm.bind_tools(collab_tools, parallel_tool_calls=False)
        if provider in ("openai", "anthropic")
        else llm
    )
    agent = create_react_agent(bound_llm, collab_tools, prompt=combined_prompt)

    # Agent 実行 (BubbleToolCallbackHandler で bubble.update を発行)
    # provider と system_prompt は、Agent が失敗したときの単一ノードのフォールバックが使う。
    # WHY: 渡さないと provider が既定の "openai" になり、協働先のモデル名 (gemini など) を OpenAI へ
    #      送って 404 になる。人格もない状態で呼ぶ (2026-11-01 の実 API の点検で再現)。
    result = _run_agent(
        agent,
        question,
        model,
        provider=provider,
        character_slug=character_slug,
        common=common,
        system_prompt=combined_prompt,
    )
    return _collab_reply_text(result)


def _intro_problem(result: Any, intro: str) -> str | None:
    """導入セリフが、caller の声にできない理由を返す。声にできるなら None を返す。

    導入セリフは caller の声でそのまま読み上げられる。次のものは使わない:
      - 拒否、出力の上限で切れた応答 (終わった理由で見る。プレーンな文の打ち切りは、本文だけでは分からない)
      - 空、切れた JSON、response のない JSON、list の repr、エラー文 (本文で見る。本応答の読み上げの判定と同じ)

    Args:
        result: call_llm の LLMResult
        intro:  result.text を strip したもの

    Returns:
        声にできない理由の説明 (ログに出す。本文は含めない)。声にできるなら None
    """
    from ..graph import _spoken_text, _unspeakable_reason

    problem = _finish_problem(result)
    if problem is not None:
        return problem
    reason = _unspeakable_reason(_spoken_text(intro))
    return None if reason is None else f"読み上げられる本文がありません: {reason}"


def _generate_intro(
    caller_char,
    target_char,
    user_question: str,
    ask_index: int = 1,
    previous_target_slug: str = "",
) -> str:
    """
    導入セリフを軽量 LLM で動的生成する。

    呼び出し元キャラの口調で、以下を生成する:

      ask_index == 1 (1 人目への振り):
        1. ルカの質問を受け止めるコメント (クッション)
        2. 協働先キャラへの問いかけ
        を 1〜3 文で一体生成。

      ask_index >= 2 (2 人目以降):
        ルカへのコメントは省略 (1 人目への振りで既に発話済みのため繰り返しを避ける)。
        直前 target (previous_target_slug) との対比 / 補完を意識しつつ、
        現 target に直接語りかける 1〜2 文。

    プロンプトに入れる相手とルカの名前は、呼び出し元キャラの呼び方の表から引く
    (characters.get_call_name。例: アルカはさくらを「さくらさん」と呼ぶ)。
    表示名や通り名を直接入れると、設定文で決めた呼び方 (敬称の有無) と食い違う。
    「フルネームは使わない」の一文は、相手の表示名が呼び方の中に含まれないときだけ入れる
    (アルカ・オクタメイドは、表示名がそのまま呼び方の字なので、入れると指示が矛盾する)。

    emotion/speed/pose 付き JSON で返すため、TTS で感情が反映される。

    Args:
        caller_char:           呼び出し元キャラ
        target_char:           協働先キャラ
        user_question:         ルカからの元の質問
        ask_index:             同一ターン内の ask_character 呼出し回数 (1 始まり)
        previous_target_slug:  直前に呼び出した target の slug (なければ空文字)

    Returns:
        生成された JSON テキスト (emotion 付き)。声にできない応答 (切れた JSON、エラー文、拒否など) と
        LLM の失敗のときは固定文 (data/bubble_messages.json の ask_character)。それも読めなければ空文字。
    """
    from ..llm import call_llm
    from ..characters import get_call_name, load_system_prompt

    # フィラー用の軽量モデルを使用
    filler_model = getattr(caller_char, "filler_model", "") or "gpt-5.4-mini"
    filler_provider = caller_char.llm_provider or "openai"

    # 呼び出し元キャラの system_prompt を使用 (口調・キャラクター性を反映)
    try:
        caller_system_prompt = load_system_prompt(caller_char)
    except FileNotFoundError:
        caller_system_prompt = None

    # 名前は、呼び出し元キャラ (話し手) の呼び方の表から引く (characters.get_call_name)。
    # WHY: 以前は相手の通り名 (nickname) で「親しみのある呼び方で語りかけ」と指示していた。通り名には敬称が
    #      なく、この指示が設定文の呼び方の決まりより強く効いて、アルカが、さくらを「さくらさん」でなく「さくら」と呼んだ。
    #      フルネーム ("波心ちさめ" / "八重笠さくら") は固いので、決まった呼び方で呼ばせ、フルネームは禁じる。
    target_call_name = get_call_name(caller_char.slug, target_char.slug)
    ruka_call_name = get_call_name(caller_char.slug, "ruka")
    try:
        previous_call_name = get_call_name(caller_char.slug, previous_target_slug) if previous_target_slug else ""
    except KeyError:
        # 直前の相手が引けない (登録にない slug) ときは、「先ほど〜に振りました」の一文を省く。
        # 導入セリフは補助なので、名前が引けないだけで協働を落とさない。
        previous_call_name = ""

    # 「決まった呼び方で呼びかけ」の指示。表示名が呼び方の中に含まれる相手 (アルカ・オクタメイド) には、
    # 「フルネームは使わない」の節を付けない。
    # WHY: 表示名と通り名が同じ字のキャラでは、「決まった呼び方「オクタメイド」で呼びかけ、フルネーム (オクタメイド) は
    #      使わない」のように、呼ばせる名前と禁じる名前が同じ字になり、指示が矛盾する (「アルカさん」と呼ばせるときも、
    #      禁じる「アルカ」が呼び方の中に入っている)。条件は、キャラの名前 (slug) でなく、字の包含で書く。
    #      後から登録するキャラも、同じ字の組なら同じように扱われる。
    if target_char.display_name in target_call_name:
        first_call_rule = f"{target_call_name}には、決まった呼び方「{target_call_name}」で呼びかけてください。\n"
        later_call_rule = f"- 決まった呼び方「{target_call_name}」で呼びかける\n"
    else:
        first_call_rule = (
            f"{target_call_name}には、決まった呼び方「{target_call_name}」で呼びかけ、"
            f"フルネーム ({target_char.display_name}) は使わないでください。\n"
        )
        later_call_rule = (
            f"- 決まった呼び方「{target_call_name}」で呼びかけ、"
            f"フルネーム ({target_char.display_name}) は使わない\n"
        )

    if ask_index <= 1:
        # 1 人目への振り: ルカへの受け止めコメント + target への問いかけ
        intro_prompt = (
            f"{ruka_call_name}から「{user_question}」と聞かれました。"
            f"これに対して:\n"
            f"1. まず{ruka_call_name}の質問を受け止めるコメントを一言\n"
            f"2. 続けて、{target_call_name}に直接語りかけて同じ内容を聞く\n"
            f"を、あなたの口調で自然に繋げて 1〜3 文で返答してください。\n"
            f"{first_call_rule}"
            f"通常の応答と同じ JSON フォーマット (emotion/speed/pose/response) で返してください。"
        )
    else:
        # 2 人目以降: 「ルカへのコメント」は 1 人目で済ませているため繰り返さない。
        # 直前 target (previous) と現 target (target_char) の対比/補完を意識し、
        # 短く現 target に直接語りかける。冒頭をルカ呼びかけ (例: 「ふふ、ルカ」)
        # で始めない。
        prev_phrase = (
            f"先ほど{previous_call_name}に同じ問いを振りました。"
            if previous_call_name
            else ""
        )
        intro_prompt = (
            f"{ruka_call_name}からの元の質問「{user_question}」について、"
            f"続けて{target_call_name}にも視点を聞きたい場面です。\n"
            f"{prev_phrase}\n"
            f"指示:\n"
            f"- {ruka_call_name}への受け止めコメントは入れない (1 人目で既に済んでいるため繰り返さない)\n"
            f"- 「ふふ、{ruka_call_name}」「その問いは…」のような{ruka_call_name}呼びかけや感想で始めない\n"
            f"- 「では」「次に」「続いて」などの繋ぎ語、または{target_call_name}の名前から始める\n"
            f"- {target_call_name}に直接語りかけて同じ内容を聞く (1〜2 文)\n"
            f"{later_call_rule}"
            f"あなたの口調で自然に書いてください。\n"
            f"通常の応答と同じ JSON フォーマット (emotion/speed/pose/response) で返してください。"
        )

    try:
        # ログ強化 L-3: 導入セリフは caller (= 質問する側) が target に対して話すもの
        # なので、caller_slug=caller_char.slug でログ識別する。
        result = call_llm(
            intro_prompt,
            model=filler_model,
            provider=filler_provider,
            system_prompt=caller_system_prompt,
            caller_slug=caller_char.slug,
        )
        intro = result.text.strip()
        problem = _intro_problem(result, intro)
        if problem is None:
            logger.info("導入セリフ生成完了: [%s] %s", caller_char.slug, intro[:80])
            return intro
        # 声にできない導入セリフは使わず、固定文へ落とす。理由だけを残し、本文はログに載せない。
        # ログの文言は preflight が読む (test_preflight で固定)。
        logger.warning("導入セリフ LLM 生成失敗: %s", problem)
    except Exception as exc:
        logger.warning("導入セリフ LLM 生成失敗: %s", exc)

    # フォールバック: 固定テキスト。読み込みに失敗しても、導入セリフなしで協働は続ける。
    try:
        from ..pipeline import _load_bubble_messages
        fallback = _load_bubble_messages().get(caller_char.slug, {}).get("ask_character", "")
    except Exception as exc:  # noqa: BLE001 - 壊れた bubble_messages.json などで、協働の道具を落とさない
        logger.warning("導入セリフの固定文を読めません: %s", type(exc).__name__)
        return ""
    return fallback if isinstance(fallback, str) else ""


# 直接呼び出し用のエイリアス
ask_character = _ask_character_impl


def get_server():
    """MCP サーバーインスタンスを返す（遅延初期化）。"""
    return _get_mcp()


if __name__ == "__main__":
    server = get_server()
    server.run()
