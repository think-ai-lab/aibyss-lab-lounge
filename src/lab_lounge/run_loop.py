"""
run_loop.py — ウェイクワード → 録音 → STT → Pipeline → TTS → 再生 の連続ループ

使い方:
    # 基本 (バックエンド自動選択 → 録音 → 応答)
    uv run python -m lab_lounge.run_loop

    # バックエンド指定
    uv run python -m lab_lounge.run_loop --wake-backend speech
    uv run python -m lab_lounge.run_loop --wake-backend porcupine
    uv run python -m lab_lounge.run_loop --wake-backend keyboard

    # 3 ターンで停止
    uv run python -m lab_lounge.run_loop --max-turns 3

    # TTS 再生スキップ
    uv run python -m lab_lounge.run_loop --no-play

前提:
    uv sync --extra wake --extra mic --extra stt --extra llm --extra tts

バックエンド自動選択順序:
    1. L2_PORCUPINE_ACCESS_KEY 設定済み + .ppn ファイルあり → porcupine
    2. sounddevice + openai インストール済み → speech (VAD + STT)
    3. 上記不可 → keyboard (Enter キー)

動作フロー (porcupine / keyboard):
    1. ウェイクワード or Enter キー待機 → speaker_hint 取得
    2. マイク録音 → STT → Pipeline(speaker_hint) → TTS → 再生
    3. ステップ 1 に戻る

動作フロー (speech):
    1. VAD で発話開始検知 → 録音 → STT → キャラクター判定 → transcript 取得
    2. transcript を直接 Pipeline へ (録音・STT を二重実行しない)
    3. ステップ 1 に戻る

フォールバック:
    - 無音 / 録音失敗 → 次のループへ
    - STT 失敗 → 警告ログ → 次のループへ
    - LLM / TTS 失敗 → キャラの定型句 (data/filler_phrases の [degraded]) で会話を続ける。
      ターンが例外で終わっても (Pipeline 失敗)、定型句を鳴らしてから次のループへ
    - 話し手の声だけが届かない (irodori と VOICEVOX の失敗) → 定型句は鳴らさず、決まった役が声で知らせる。
      届かなかった文は、話し手のカードに、次に考え始めるまで残す (graph._tts_node、voice_notices.py)
    - スタジオのマイクの不調を、まだ知らせていなければ、答えを待たずにオクタメイドが一言だけ言う (_WaitingNotice)。
      話の要点は、答えができてから graph が続ける。言ったターンのうちに直ったら、本人の声より先に「戻りました」と言う
      (_BackBeforeAnswer)
    - 不調について話している間は、途中で直っても、画面の帯を残す (voice_paths.begin_voices から end_voices まで)。
      その人の声が鳴る直前には消す (_run_playback_worker)
    - 知らせの前には、最後の音が鳴り終わってから 3 秒の間を置く (_run_playback_worker)
    - 劣化 (失敗の連続) は system.degraded として V2 の /status の赤い帯に出す (degradation.py)
    - 声の道 (スタジオのマイクと、オクタメイドの送り出し) は、本物の TTS のときだけ別のスレッドで見守る
      (voice_paths.py)。応答が無ければ帯を出し、直ったかは短い試し合成で確かめる
    - 声で知らせた不調が直ったら、オクタメイドが「戻りました」と一度だけ言う (_Recovery)。呼ばれたのがオクタメイドなら、
      送り出しの分はターンの最初。不調と言ったターンのうちに直った分は、本人の声の前 (上の _BackBeforeAnswer)。
      ほかは、そのターンの声が全部鳴り終わってから (_play_recoveries_after_turn)。
      オクタメイドに聞く協働の中では、本人が答える直前に ask_character が鳴らす。
      3 秒で声ができなければ鳴らさず、その次のターンへ持ち越す
"""

import argparse
import contextlib
import functools
import logging
import os
import queue
import threading
import time
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv

load_dotenv()

from . import degradation, qos, voice_notices, voice_paths
from .audio_io import RecordError, SilenceError, play_audio_file, record_to_file
from .bus import publish
from .character_status import CharacterStatus, CharacterStatusManager
from .emitter import _transcribe_audio
from .events import build_bubble_update, build_character_status_update, build_system_degraded
from .log_setup import setup_logging
from .persona_hash import describe_persona_hashes
from .pipeline import PipelineResult, _get_tts_mode, run_pipeline
from .stream_context import load_stream_context
from .stt import warm_up as warm_up_stt
from .wake_word import WakeWordResult

setup_logging(session_name="run_loop")

logger = logging.getLogger(__name__)


def _new_uuid() -> str:
    return str(uuid4())


# ─── Phase 0.5-B-α: CharacterStatusManager 連携ヘルパー ──────────────


def _extract_llm_response_text(events: list[dict]) -> str:
    """events から llm.final の payload.text を取得し、JSON 形式なら response 部分のみ抽出する。

    Phase 0.5-B-α: character.status.update の metadata.text として送る発話全文を
    取得するためのヘルパー。Phase 0.5-A バグ 4 修正で確立した _parse_voicepeak_json
    による response 抽出ロジックを再利用して、HUD dashboard に生 JSON が出ないように
    する (= bubble.update でも同じ抽出をしている)。

    WHY: llm.final.text は Pydantic JSON 文字列 ({"response":"...","emotion":...,
    "speed":...,"pose":"..."}) なので、character.status.update の text に生 JSON を
    詰めると HUD で読めなくなる。response 部分のみを抽出して人が読める text にする。

    Args:
        events: PipelineResult.events または bg_result.result.events のリスト

    Returns:
        LLM response text。llm.final が無い / text が空 の場合は空文字を返す
        (= caller 側で「if llm_text:」で判定可能)。
    """
    from .tts import _parse_voicepeak_json

    for ev in events:
        if ev.get("type") == "llm.final":
            text_raw = ev.get("payload", {}).get("text", "")
            if text_raw:
                # JSON でない応答でも、声にした文が返る (オクタメイドの "SAY: …\nLOG: …" なら SAY の行だけ。
                # 目印の無い文は元のまま)
                response_text, _, _, _ = _parse_voicepeak_json(text_raw)
                return response_text or ""
            break
    return ""


def _build_talking_metadata(
    character: str,
    llm_text: str | None,
    pose: str | None,
) -> dict:
    """Talking 状態の metadata を構築する (Phase 0.5-B-α)。

    HUD dashboard で立ち絵 + 発話全文を表示するため、両方を含める (= ルカ追加要件)。
    どちらも None / 空の場合は metadata から omit する設計:
    - 「空 string や None キー」を含めるより HUD 側で「未取得」を判定しやすい
    - publish payload も小さく抑えられる

    Args:
        character: キャラ slug (= 現状 metadata 内には含めず、log 用識別のみ。
                   character は status.update event の payload top-level にある)
        llm_text:  発話全文 (= _extract_llm_response_text 等で取得した response text)
        pose:      現在の立ち絵 (= chunk task の pose / _pending_poses 等から取得)

    Returns:
        {"pose": str, "text": str} のうち、値がある field のみ含む dict。
        両方 None / 空 の場合は空 dict (= "metadata なし" と区別したい場合は呼出側で
        判定して None を渡す方針)。
    """
    metadata: dict = {}
    if pose:
        metadata["pose"] = pose
    if llm_text:
        metadata["text"] = llm_text
    return metadata


def _set_ready(status_manager: "CharacterStatusManager", slug: str) -> None:
    """カードを READY に戻す。もう READY なら触らない。

    WHY 触らない: 声が届かなかった人のカードは、届かなかった文を付けて READY にする (graph._tts_node)。
    ここで何も付いていない READY を送り直すと、ルカが読み上げる前に、その文が消える
    (set_status は、状態が同じでも、付いているものが違えば書き換える)。
    """
    if status_manager.get_status(slug) is not CharacterStatus.READY:
        status_manager.set_status(slug, CharacterStatus.READY)


# ─── Phase 0.5-A フェーズ 7: 挙手 BG LLM + handraise 再生統合 ────────


def _get_handraise_responding_padding_sec() -> float:
    """応答完了 → 保留 handraise wav 再生までの空白秒数 (Phase 0.5-A フェーズ 7)。

    RESPONDING 中に挙手したキャラの handraise wav を IDLE 復帰直後に再生すると、
    視聴者には立て続けに 2 つの音声が聞こえて品位を損ねる。間に padding_sec の
    sleep を入れて自然な間を作る。

    環境変数 ``L2_HANDRAISE_RESPONDING_PADDING_SEC`` (default 1.5 秒) で調整可。
    """
    return float(os.environ.get("L2_HANDRAISE_RESPONDING_PADDING_SEC", "1.5"))


def _spawn_handraise_phrase_playback(
    slug: str,
    phrase_path: "Path | None",
    padding_sec: float = 0.0,
    *,
    play_audio_fn=None,
) -> "threading.Thread | None":
    """handraise wav を別 daemon スレッドで再生する (Phase 0.5-A フェーズ 7)。

    sounddevice は global state なので、通常応答 TTS と同時実行すると競合する。
    そのため dispatcher 側で「IDLE 中のみ即再生 / RESPONDING 中は se_pending=True で
    保留 → on_pipeline_complete で release callback 経由で再生」の経路を選択する。
    本関数は実際の物理 IO のみを担当し、排他制御は呼出側の責任。

    Args:
        slug:        挙手キャラ slug (ログ用)
        phrase_path: 再生する wav のパス。None なら no-op (テスト時の安全策)
        padding_sec: 再生前の sleep 秒数。RESPONDING 完了直後の連続再生を回避する
                     用途で 1.5 秒程度の値が渡される (default 0 = IDLE 即時再生時)
        play_audio_fn: テスト差し替え用。None なら ``audio_io.play_audio_file``

    その人の声が地上に届いていない間は、鳴らさない (should_skip_ready_made)。吹き出しと合図の音は、
    別の所で出しているので変わらない。

    Returns:
        起動した daemon thread。phrase_path=None なら None。
    """
    if phrase_path is None:
        return None
    if play_audio_fn is None:
        play_audio_fn = play_audio_file

    def _body() -> None:
        if padding_sec > 0:
            time.sleep(padding_sec)
        try:
            from .filler import should_skip_ready_made
            if should_skip_ready_made(slug, "handraise"):
                return
            with voice_notices.sounding(slug):
                play_audio_fn(str(phrase_path))
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "handraise phrase 再生失敗: slug=%s err=%s", slug, exc,
            )

    t = threading.Thread(
        target=_body,
        name=f"handraise-phrase-{slug}",
        daemon=True,
    )
    t.start()
    return t


# ─── Phase 0.5-F-2: 案 R 用 callback factory (raisehand → callout 統合) ────


def _create_replay_runner_and_callbacks(
    *,
    session_stream_id: str,
    session_id_root: str,
    stream_context: "str | None" = None,
    status_manager: "CharacterStatusManager | None" = None,
    dispatcher_ref: "list | None" = None,
):
    """Phase 0.5-F-2: 案 R 用の 4 つの callback を生成する factory。

    ``_create_handraise_runner_and_callbacks`` の置き換え候補。中間実走 13
    シナリオ γ (= raisehand 承認後の沈黙 5 分以上、配信事故レベル) への根本対処。

    【WHY: 案 R = raisehand を callout 経路に統合】
    Phase 0.5-A 案 W'-1 の「LLM 先行計算 (= bg_runner)」設計が、多段階 ask_character
    で破綻 (= 60s 超 latency で fallback 起動 → TTS 4 系統廃棄経路)。callout 経路
    では同じワークロードが廃棄経路を持たず正常動作するため、raisehand 承認時に
    callout 経路と同じ ``run_pipeline`` (= LLM + TTS 一体) を起動する設計に統合。

    【F-2 では wiring しない】
    本 factory は **opt-in 用** に併設するだけで、F-2 commit では既存
    ``_create_handraise_runner_and_callbacks`` を使い続ける。F-3 commit で
    ``run_loop`` 内の ``Dispatcher(...)`` 引数を切替えると初めて案 R 経路が
    起動する。これにより partial revert の柔軟性を最大化 (= F-3 wiring 戻しで
    完全復元可能)。

    【返り値の signature 設計】
    既存 factory の 6 callable から:
      - ``bg_runner`` 削除 (= 案 R で LLM 先行計算なし、Dispatcher に None 渡す)
      - ``on_handraise_approved`` 削除 (= ``on_approval_replay`` で代替)
      - ``on_approval_progressing`` 削除 (= R-1-b: 通常応答 filler に統合、
        ``run_pipeline`` 経由で filler が自然に起動するため不要)
      - ``on_handraise_started`` / ``on_handraise_phrase_pending_release`` 維持
      - ``on_handraise_close`` 維持 (ただし内部は no-op、bg_runner 起動なしのため)
      - ``on_approval_replay`` 新規追加 (= F-1 で導入した dispatcher 側 callback)

    Args:
        session_stream_id: 当該セッションの stream_id (= 既存 factory と互換)
        session_id_root:   当該セッションの session_id (= 同上)
        stream_context:    配信文脈 markdown (案 R では未使用、互換のため受領)
        status_manager:    ステータス管理 (案 R では未使用、互換のため受領)
        dispatcher_ref:    ``list[Dispatcher | None]`` の mutable list (= late binding)。
                           ``on_approval_replay`` 内で ``ref[0].on_wake_detected(...)``
                           で queue に inject する用。F-3 wiring 時に
                           ``dispatcher_ref[0] = dispatcher`` を設定する。

    Returns:
        (on_handraise_started, on_handraise_phrase_pending_release,
         on_handraise_close, on_approval_replay) の 4-tuple。
    """

    def on_handraise_started(
        slug: str, phrase_path: "Path | None", se_pending: bool,
    ) -> None:
        """挙手検知時の handraise wav 即再生 (= 既存と同等の演出)。

        IDLE 中なら即再生、RESPONDING 中 (= se_pending=True) は IDLE 復帰時の
        ``on_handraise_phrase_pending_release`` を待つ。
        """
        if se_pending:
            # 通常応答中なので handraise wav は保留 → on_pipeline_complete 後に release
            logger.info(
                "挙手検知 [character=%s]: RESPONDING 中のため wav 保留 (= phrase_pending_release で再生)",
                slug,
            )
            return
        if phrase_path is None:
            logger.debug("挙手検知 [character=%s]: phrase wav なし (= filler 未生成)", slug)
            return
        try:
            _spawn_handraise_phrase_playback(slug, phrase_path)
            logger.info(
                "挙手検知 handraise wav 即再生 [character=%s]: %s",
                slug, phrase_path.name,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "挙手検知 handraise wav 起動失敗 [character=%s]: %s",
                slug, exc,
            )

    def on_handraise_phrase_pending_release(
        slug: str, phrase_path: "Path | None",
    ) -> None:
        """答えの途中で挙がった手の一言を、答えが鳴り終わってから鳴らす。

        答えに続けて聞こえないように、間を置く (L2_HANDRAISE_RESPONDING_PADDING_SEC)。
        """
        if phrase_path is None:
            return
        try:
            _spawn_handraise_phrase_playback(
                slug, phrase_path, padding_sec=_get_handraise_responding_padding_sec(),
            )
            logger.info(
                "挙手 phrase pending release [character=%s]: %s",
                slug, phrase_path.name,
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "挙手 phrase pending release 起動失敗 [character=%s]: %s",
                slug, exc,
            )

    def on_handraise_close(slug: str, reason: str) -> None:
        """却下/lapse 時の close 通知 (Phase 0.5-F-2、no-op 化)。

        【WHY: no-op】
        案 R では bg_runner._body が起動しない (= LLM 先行計算なし) ため、
        cancel 対象の bg_tts thread / buffer が **存在しない**。よって
        ``cancel_bg_tts(session_id)`` 呼出は無効、playback queue drain も
        通常応答経路の TTS を誤って drain する害があるため呼ばない。

        ログのみ残して却下/lapse の事実を記録する (= 配信事故再発時のトレース用)。
        """
        logger.info(
            "挙手 close [character=%s reason=%s]: 案 R 経路では no-op "
            "(bg_runner 起動なしのため cancel 不要)",
            slug, reason,
        )

    def on_approval_replay(slug: str, transcript_snapshot) -> None:
        """承認時に callout 経路に inject する (Phase 0.5-F-2 案 R の中核)。

        ``dispatcher.on_wake_detected(WakeWordResult(transcript=...))`` で wake_event
        queue にエンキューし、run_loop の ``wait_for_next_event`` が次ターンとして
        取り出す。次ターンでは callout 経路と同じ ``run_pipeline`` (= LLM + TTS
        一体) が走り、視聴者に音声が届く。

        【WHY: queue 経由の inject】
        - 通常応答ターン中の挙手承認 → IDLE 復帰時に自然に次ターンとして処理される
        - VOICEPEAK FIFO 順序が保たれる (= 1 ターン内で 1 直列)
        - callout 経路と完全に同じコードパスを通る (= 廃棄経路の構造的消滅)

        Args:
            slug:                承認された target キャラ slug
            transcript_snapshot: 挙手判定時の TranscriptBuffer 文字列に、そのあとの話
                                 (承認の発話まで) を足したもの
                                 (= 通常 callout の wake_word 転写と同じ役割)
        """
        if dispatcher_ref is None or dispatcher_ref[0] is None:
            logger.warning(
                "on_approval_replay: dispatcher_ref 未設定 [character=%s] "
                "(= F-3 wiring 未完了の可能性、no-op で skip)",
                slug,
            )
            return
        # transcript_snapshot は文字列前提 (= 通常 callout 経路の transcript と同型)。
        # None / 空文字なら空文字でキューに inject (= run_pipeline は空文字でも処理可能)。
        transcript_text = str(transcript_snapshot) if transcript_snapshot else ""
        wake_result = WakeWordResult(
            keyword="<approval>",  # 専用識別子 (= 通常 wake と区別、ログで判別容易)
            character_slug=slug,
            keyword_index=-1,
            transcript=transcript_text,
        )
        try:
            dispatcher_ref[0].on_wake_detected(wake_result)
            logger.info(
                "on_approval_replay: callout 経路 inject 完了 "
                "[character=%s] transcript_len=%d",
                slug, len(transcript_text),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                "on_approval_replay: on_wake_detected inject 失敗 [character=%s]: %s",
                slug, exc,
            )

    return (
        on_handraise_started,
        on_handraise_phrase_pending_release,
        on_handraise_close,
        on_approval_replay,
    )


def _init_listener(
    *,
    backend: str | None,
    audio_device: int | str | None,
    tmp_dir: str | None,
    stt_provider: str = "openai",
) -> tuple:
    """
    ウェイクワードリスナーを初期化する。

    Returns:
        (listener_or_None, effective_backend_name)
        effective_backend_name: "porcupine" | "speech" | "keyboard"
    """
    requested = backend or os.environ.get("L2_WAKE_BACKEND")

    # porcupine バックエンド
    if requested in (None, "porcupine"):
        try:
            from .wake_word import PorcupineListener
            listener = PorcupineListener()
            logger.info("ウェイクワードバックエンド: porcupine")
            return listener, "porcupine"
        except Exception as exc:
            if requested == "porcupine":
                raise
            logger.warning("Porcupine 初期化失敗。speech バックエンドへフォールバック: %s", exc)

    # continuous バックエンド (明示指定のみ)
    if requested == "continuous":
        try:
            from .wake_word import ContinuousListener
            listener = ContinuousListener(
                device=audio_device,
                tmp_dir=tmp_dir,
                stt_provider=stt_provider,
            )
            logger.info("ウェイクワードバックエンド: continuous (常時文字起こし + バッファ)")
            return listener, "continuous"
        except Exception as exc:
            raise

    # bg-continuous バックエンド (Block 0: 録音常時化)
    # 応答パイプライン実行中もマイクを OFF にしないリスナー。
    # BackgroundContinuousListener が別スレッドで録音を継続し、検知した
    # wake_event は Dispatcher (run_loop 本体で生成) の queue に積まれる。
    if requested == "bg-continuous":
        try:
            from .wake_word import BackgroundContinuousListener
            listener = BackgroundContinuousListener(
                device=audio_device,
                tmp_dir=tmp_dir,
                stt_provider=stt_provider,
            )
            logger.info(
                "ウェイクワードバックエンド: bg-continuous (常時録音 + Dispatcher queue)"
            )
            return listener, "bg-continuous"
        except Exception as exc:
            raise

    # sherpa バックエンド (明示指定のみ)
    if requested == "sherpa":
        try:
            from .wake_word import SherpaStreamingListener
            listener = SherpaStreamingListener(device=audio_device)
            logger.info("ウェイクワードバックエンド: sherpa (Sherpa-ONNX)")
            return listener, "sherpa"
        except Exception as exc:
            raise

    # speech バックエンド
    if requested in (None, "speech"):
        try:
            from .wake_word import SpeechActivatedListener
            listener = SpeechActivatedListener(
                device=audio_device,
                tmp_dir=tmp_dir,
                stt_provider=stt_provider,
            )
            logger.info("ウェイクワードバックエンド: speech (VAD + STT, provider=%s)", stt_provider)
            return listener, "speech"
        except Exception as exc:
            if requested == "speech":
                raise
            logger.warning("speech バックエンド初期化失敗。keyboard モードへフォールバック: %s", exc)

    # keyboard フォールバック
    logger.info("ウェイクワードバックエンド: keyboard (Enter キー)")
    return None, "keyboard"


def _wait_for_enter() -> None:
    """Enter キー待機（keyboard モード）。"""
    try:
        input("Enter を押して話しかけてください (q で終了): ")
    except EOFError:
        pass


def _is_filler_enabled() -> bool:
    """フィラー音声が有効かどうかを返す。"""
    from .filler import is_filler_enabled
    return is_filler_enabled()


def _run_filler_safe(
    slug: str, stop_event: threading.Event, user_text: str = "", recovery: "_Recovery | None" = None,
) -> None:
    """フィラー再生ループ（例外を握り潰してログに出す）。

    recovery があれば、復旧の声が鳴り終わってから始める。待っている間に本編が来たら、フィラーは鳴らさない。
    """
    try:
        if recovery is not None and not recovery.wait_played(stop_event):
            return
        from .filler import run_filler_loop
        run_filler_loop(slug, stop_event, user_text=user_text)
    except Exception as exc:
        logger.warning("フィラー再生エラー: %s", exc)


# ─── 劣化の帯と、失敗のターンの定型句 ───────────────────────────────


def _make_degraded_publisher(stream_id: str, session_id: str):
    """degradation.configure に渡す publisher を作る。セッションの識別子はこのクロージャに閉じ込める。

    WHY ここで閉じ込める: degradation は router、filler、graph、bus などから呼ばれ、セッションを知らない
    (知らせるために引数を各所へ通すと、呼び出しの形が全部変わる)。送り方は run_loop の 1 か所で決める。

    publish の例外 (Redis が落ちているなど) は degradation が受けて WARNING にし、publish_fail には数えない。
    trace_id は毎回新しくする (劣化は特定のターンに紐付かない。dispatcher.queue.update などと同じ)。
    """

    def publish_degraded(event_type: str, payload: dict) -> None:
        if event_type != degradation.EVENT_TYPE:
            raise ValueError(f"知らない event_type です: {event_type!r}")
        publish(build_system_degraded(
            payload["kind"], payload["count"], payload["model"], payload["status"],
            stream_id=stream_id, session_id=session_id, trace_id=_new_uuid(),
        ))

    return publish_degraded


def _degraded_speaker(speaker_hint: str | None) -> str:
    """失敗のターンで定型句を話すキャラの slug。wake の結果が無い・知らない名前なら既定のキャラ。"""
    from .characters import get_character, get_default_character

    if speaker_hint:
        try:
            return get_character(speaker_hint).slug
        except KeyError:
            pass
    return get_default_character().slug


def _apply_voice_change(task: dict) -> None:
    """答えの途中で話し方が替わる一切れ (tts.chunk_cue) なら、再生の列に入れる task へ、立ち絵と間を書きこむ。

    立ち絵は、予約の値より優先する。再生の側は "voice_change" の印を見て、立ち絵を替えてから間を置く。
    TTS の合成が on_chunk_ready を呼んでいるスレッドで呼ぶこと (ContextVar なので、ほかのスレッドからは見えない)。

    Args:
        task: 再生の列に入れる dict (書きかえる)
    """
    from .tts import chunk_cue

    cue = chunk_cue.get()
    if cue is None:
        return
    task["voice_change"] = True
    if cue.pose:
        task["pose"] = cue.pose
    if cue.quiet_sec is not None:
        task["quiet_sec"] = cue.quiet_sec


def _queue_degraded_line(speaker_hint: str | None, on_tts_chunk) -> str:
    """ターンが例外で終わったとき (最後の砦) に、キャラの定型句を再生キューへ渡す。

    音声は filler.prepare_degraded_audio で用意する (前もって作った WAV の写し。無ければ、本物の TTS のときだけ
    文面を合成する)。定型句も音も無ければ何もしない (ログと帯だけ)。例外は外へ出さない。
    前もって作った WAV は、その人の声が地上に届いていない間は鳴らさない (should_skip_ready_made)。代わりの声も無い。

    Args:
        speaker_hint: wake で分かったキャラ (無ければ既定のキャラが話す)
        on_tts_chunk: このターンの _on_tts_chunk (フィラーを止めてから再生キューへ入れる)。None (再生しない) なら何もしない

    Returns:
        再生キューへ渡した文面。渡せなければ空文字
    """
    if on_tts_chunk is None:
        return ""
    try:
        from .filler import as_ready_made, prepare_degraded_audio, select_degraded_line, should_skip_ready_made

        slug = _degraded_speaker(speaker_hint)
        line = select_degraded_line(slug)
        if line is None:
            logger.warning("定型句がありません [character=%s]。音なしで続けます。", slug)
            return ""
        ready_made = line.audio is not None
        if ready_made and should_skip_ready_made(slug, "degraded"):
            return ""
        use_real_tts, _, _, _, output_dir = _get_tts_mode()
        audio = prepare_degraded_audio(slug, line, output_dir, allow_synthesis=use_real_tts)
        if audio is None:
            logger.warning("定型句の音声を用意できませんでした [character=%s]。音なしで続けます。", slug)
            return ""
        with as_ready_made("degraded" if ready_made else None):
            on_tts_chunk(audio.url, line.text, True, slug)
        logger.info("定型句で続けます [character=%s]: kind=pipeline_error text=%r", slug, line.text)
        return line.text
    except Exception as exc:  # noqa: BLE001 - 最後の砦の中の失敗で、ループを止めない
        logger.warning("定型句を鳴らせませんでした: %s: %s", type(exc).__name__, exc)
        return ""


# ─── 本編を待たせずに、裏で作って鳴らす声 ─────────────────────────────

# 列に入れ始めた声の残り (または、作っている途中の知らせ) を、本編が待つ上限。越えたらあきらめて、先へ進む。
_SIDE_VOICE_WAIT_SEC = 30.0
_SIDE_VOICE_POLL_SEC = 0.05


class _SideVoice:
    """別のスレッドで作り、本編と同じ再生の列に入れる声の、共通の部分。1 ターンに 1 つ作る。

    「列に入れる」と「あきらめる」を、錠 1 つで必ずどちらか先に決める。あきらめた後にできた分は列に入れない
    (もう始まったつなぎの言葉や本編と、声が重なったり、順番が入れ替わったりするため)。

    「片づいた」は、最後の一切れまで列に入ったか、このターンではもう鳴らさないと決まったこと。

    WHY _on_tts_chunk を通さない: あちらはフィラーを止め、鳴らした本編の数を数える。ここの声をその数に入れると、
    チャンクを出さない TTS の本編を最後に鳴らす道が動かなくなる。
    """

    _label = "裏で作る声"  # ログに出す名前

    def __init__(
        self, playback_queue: "queue.Queue[dict | None]", *, output_dir: str,
        status_manager: "CharacterStatusManager | None",
    ) -> None:
        """
        Args:
            playback_queue: このターンの再生の列
            output_dir:     音声ファイルの置き場所
            status_manager: カードの状態の管理役 (触らないなら None)
        """
        self._queue = playback_queue
        self._output_dir = output_dir
        self._status_manager = status_manager
        self._lock = threading.Lock()
        self._given_up = False
        self._wait_since: float | None = None  # 列に入り始めた声の残りを、本編が待ち始めた時刻
        self._settled = threading.Event()
        # 列に入れた一切れごとの「鳴り終わった」の印。最後の一切れが欠けても、入った所までを待てるように全部に付ける。
        self._played: list[threading.Event] = []

    def _deadline(self) -> float | None:
        """この時刻を過ぎたらあきらめる。None なら、まだ期限は無い。錠を持って呼ばれる。"""
        raise NotImplementedError

    def _task(self, is_last: bool) -> dict:
        """列に入れる一切れに足す項目。錠を持って呼ばれる。"""
        return {"is_last": is_last}

    def _is_given_up(self) -> bool:
        """このターンではもう鳴らさないか。期限を過ぎていれば、ここであきらめる。"""
        with self._lock:
            limit = self._deadline()
            if not self._given_up and not self._settled.is_set() and limit is not None and time.monotonic() >= limit:
                self._given_up = True
                self._settled.set()
                logger.info("%sを待つのをやめました [列に入った数=%d]", self._label, len(self._played))
            return self._given_up

    def _enqueue(self, url: str, chunk_text: str, is_last: bool, character: str) -> bool:
        """一切れを列に入れる。あきらめた後に届いた分は捨てる。

        Returns:
            列に入れたか。捨てたら False (voice_notices が、話したことに数えないため)
        """
        with self._lock:
            if not self._given_up:
                played = threading.Event()
                task = {
                    "url": url, "text": chunk_text, "character": character, "pose": None, "done_event": played,
                    **self._task(is_last),
                }
                _apply_voice_change(task)  # 知らせの声も LLM の答えをそのまま読むので、途中で話し方が替わる
                self._queue.put(task)
                self._played.append(played)
                logger.info("%sを再生キューに投入 [character=%s]: is_last=%s", self._label, character, is_last)
                return True
        # あきらめたのと入れ違いに届いた一切れ。もう TALKING になっているカードを戻す (鳴らないので、再生の側は戻さない)。
        if self._status_manager is not None:
            self._status_manager.set_status(character, CharacterStatus.READY)
        return False

    def _give_up(self) -> None:
        """このターンではもう言わないと決める。錠を持って呼ぶ。"""
        self._given_up = True
        self._settled.set()

    def give_way(self) -> bool:
        """ほかの声か終わりの印を、列に入れる直前に呼ぶ。まだ列に入っていなければ言うのをやめ、入り始めていれば残りを待つ。

        Returns:
            一切れでも列に入ったか
        """
        with self._lock:
            if not self._played:
                self._give_up()
                return False
            self._wait_since = self._wait_since or time.monotonic()
        return self.wait_queued()

    def wait_queued(self) -> bool:
        """片づくまで待つ。本編のチャンクと終わりの印を、列に入れる直前に呼ぶ。

        Returns:
            一切れでも列に入ったか
        """
        while not self._settled.wait(_SIDE_VOICE_POLL_SEC):
            self._is_given_up()
        return bool(self._played)


# ─── スタジオのマイクの不調を、答えを待つ間に知らせる ──────────────────


def _path_of(slug: str | None) -> str | None:
    """その人の声の道 (voice_paths.STUDIO か SENDER)。見張らない声と、知らない slug は None。"""
    from .characters import get_character

    try:
        return voice_paths.path_of(get_character(slug).tts_provider) if slug else None
    except KeyError:
        return None


class _WaitingNotice(_SideVoice):
    """答えを待っている間にスタジオのマイクの不調が分かったら、答えを待たずに、オクタメイドが一言だけ知らせる。

    言うのは、次の全部がそろったとき:
      - 呼ばれた人の声が、スタジオの道 (start_if_studio)
      - スタジオの道の不調で、まだ声で知らせていない。言う直前にもう一度見て、直っていれば言わない
      - このターンの声 (導入セリフ、協働の相手、本編) が、まだ 1 つも列に入っていない
      - 最後の音 (何も鳴っていなければ、ターンの頭) から 3 秒たっている。鳴っているつなぎは最後まで待つ
    言えなければ (送り出しも不調、など)、このターンではやり直さない。

    言ったターンのうちに道が直ったら、続けて「戻りました」と言う (_BackBeforeAnswer が受け持つ)。

    呼ぶ側の約束:
      - 本編のチャンクを列に入れる前に、give_way() を呼ぶ。まだ列に入っていなければ、言うのをやめる。
        列に入れるのは before_voice() の中で
      - 終わりの印を列に入れる前に、close() を呼ぶ
      - 話し手の声が届かなかったと分かって、次に言うことを決める前に、settle() を呼ぶ (graph が voice_notices 経由で)。
        作っている途中なら、列に入るまで待つ
    """

    _label = "答えを待つ間の知らせ"

    def __init__(self, playback_queue: "queue.Queue[dict | None]", *, speaker: str, hush, **kwargs) -> None:
        """
        Args:
            speaker: 呼ばれた人の slug
            hush:    つなぎの言葉を止め、鳴っている分が終わるまで待つ関数
        """
        super().__init__(playback_queue, **kwargs)
        self._speaker = speaker
        self._hush = hush
        self._started_at = voice_notices.now()
        self._begun = False  # 言うと決めて、作り始めたか
        self._result: "voice_notices.NoticeResult | None" = None
        self._ended = threading.Event()  # 言い終わったか
        self._back = _BackBeforeAnswer(
            playback_queue, output_dir=self._output_dir, status_manager=self._status_manager,
        )
        self.before_voice = self._back.before_voice

    @classmethod
    def start_if_studio(
        cls, playback_queue: "queue.Queue[dict | None]", *, speaker_hint: str | None, **kwargs,
    ) -> "_WaitingNotice | None":
        """呼ばれた人の声がスタジオの道なら、別のスレッドで見張り始めて返す。違うか、分からなければ None。"""
        if _path_of(speaker_hint) != voice_paths.STUDIO:
            return None
        notice = cls(playback_queue, speaker=speaker_hint, **kwargs)
        threading.Thread(target=notice._run, name="waiting-notice", daemon=True).start()
        return notice

    def _deadline(self) -> float | None:
        return None if self._wait_since is None else self._wait_since + _SIDE_VOICE_WAIT_SEC

    def _task(self, is_last: bool) -> dict:
        # 間は _may_start で待ち終わっている。その後に別の音が入り込んだときのために、再生の側にも頼んでおく。
        first = {} if self._played else {"quiet_sec": voice_notices.QUIET_BEFORE_NOTICE_SEC}
        return {"is_last": is_last, **first}

    @staticmethod
    def _needed() -> bool:
        """知らせる必要があるか (道の不調で、まだ知らせていない)。"""
        return voice_paths.is_down(voice_paths.STUDIO) and not voice_paths.is_told(voice_paths.STUDIO)

    def _run(self) -> None:
        try:
            while not self._needed():
                if self._settled.wait(_SIDE_VOICE_POLL_SEC):
                    return
            with self._lock:
                if self._given_up:
                    return
                self._begun = True
            result = voice_notices.say_studio_down(self._speaker, voice_notices.VoiceOutlet(
                output_dir=self._output_dir, on_tts_chunk=self._enqueue, status_manager=self._status_manager,
                is_cancelled=self._is_given_up, may_start=self._may_start,
            ))
            if result.spoken:
                voice_paths.mark_told(voice_paths.STUDIO, scene="say_studio_down")
                self._result = result
                self._back.allow()
        except Exception as exc:  # noqa: BLE001 - 知らせが出ないだけで、本編は続ける (答えができた時に graph が知らせる)
            logger.warning("%sに失敗しました: %s", self._label, type(exc).__name__)
        finally:
            self._queue.put({"_reached": self._on_ended})
            self._settled.set()
        self._back.watch(self._ended)

    def _on_ended(self) -> None:
        """言い終わった (再生の側が呼ぶ)。画面の「不調」を残すのをやめる。"""
        voice_paths.release_band(self._label)
        self._ended.set()

    def _may_start(self) -> bool:
        """つなぎを止め、前の音からの間が空くのを待ってから、まだ言う必要があるかを見る。言うなら、画面の「不調」も残す。"""
        self._hush()
        while (left := voice_notices.quiet_left(voice_notices.QUIET_BEFORE_NOTICE_SEC, self._started_at)) > 0:
            if self._settled.wait(left):
                return False
        return self._needed() and voice_paths.keep_band(voice_paths.STUDIO, self._label)

    def close(self) -> bool:
        """ターンの声が出そろった。give_way() をして、「戻りました」を作っている途中なら、それも列に入るまで待つ。

        Returns:
            知らせが一切れでも列に入ったか
        """
        told = self.give_way()
        self._back.finish()
        return told

    def settle(self) -> "voice_notices.NoticeResult | None":
        """作り始めていなければやめ、作っている途中なら列に入るまで待つ。言ったなら、その結果を返す。

        「戻りました」は、まだ列に入っていなければ、このターンではもう言わない。
        WHY: この後に話すのは、届かなかった話の要点。そこへ「戻りました」を挟むと、話が合わない。
        """
        with self._lock:
            if not self._begun:
                self._give_up()
                return None
            self._wait_since = self._wait_since or time.monotonic()
        self.wait_queued()
        self._back.give_way()
        return self._result


class _BackBeforeAnswer:
    """不調と言ったターンのうちにスタジオのマイクが直ったら、スタジオの人の声より先に「戻りました」と言う。

    WHY: 言わずに本人が話すと、「声が届いていません」が間違いだったように聞こえる。

    言う時は、次の早いほう。上で言えなければ、下でもう一度だけ試す (2 回言わないことは、予約が守る):
      - 知らせが鳴り終わっていて、直ったと分かった時 (watch)。その前にほかの声が列に入っていれば、割り込まない
      - 次の声を列に入れる直前 (before_voice)。スタジオの人の、その場で作った声なら、まだ「不調」の判定でも、
        一切れできたことを直った印と見る
    言えなければ (間に合わない、送り出しも不調、また壊れた) 予約を残し、_play_recoveries_after_turn に任せる。
    """

    def __init__(self, playback_queue: "queue.Queue[dict | None]", **kwargs) -> None:
        """引数は _Recovery と同じ。知らせを言うまでは何もしない (allow)。"""
        self._start = functools.partial(
            _Recovery.start_if_reserved, playback_queue, path=voice_paths.STUDIO, **kwargs,
        )
        # 声を列に並べる順番。「戻りました」を作っている間、ほかの声は後ろで待つ。
        self._order = threading.Lock()
        self._lock = threading.Lock()  # 「言うと決める」と「もう言わない」を、どちらか先に決める
        self._open = False  # このターンで、まだ言えるか
        self._recovery: "_Recovery | None" = None
        self._others = threading.Event()  # 見張りを終えるか (ほかの声が並んだ、もう言わない)

    def allow(self) -> None:
        """不調を知らせた。ここから言えるようにする。"""
        self._open = True

    def watch(self, notice_ended: threading.Event) -> None:
        """知らせが鳴り終わるのを待ち、直ったら言う。ほかの声が並ぶか、もう言わないと決まるまで続ける。

        WHY 鳴り終わりを待つ: 先に作っておくと、鳴るまでの間に、また壊れることがある。
        """
        while self._open and not self._others.wait(_SIDE_VOICE_POLL_SEC):
            if not notice_ended.is_set() or not voice_paths.recovery_reserved(voice_paths.STUDIO):
                continue
            with self._order:
                if not self._others.is_set():
                    self._say()

    @contextlib.contextmanager
    def before_voice(self, character: str, made_at: int, *, ready_made: bool):
        """声の一切れを列に入れる所を、この with で包む。必要なら、その前に「戻りました」を並べる。

        Args:
            character:  その声の人の slug
            made_at:    その一切れの voice_paths.made_now()
            ready_made: 作り置きの声か (道が直った印にならない)
        """
        studio = _path_of(character) == voice_paths.STUDIO
        with self._order:
            first = not self._others.is_set()
            self._others.set()
            # ほかの道の人の話の途中には挟まない。その人が話し始める前なら、直ったと分かっている分は先に言う。
            if studio or first:
                self._say(made_at if studio and not ready_made else None)
            if studio and not ready_made:
                self._open = False  # 言えずに本人が話し始めたら、話の途中には挟まない
            yield

    def _say(self, made_at: int | None = None) -> None:
        """「戻りました」を列に入れ終わるか、言えないと決まるまで待つ。直っていなければ何もしない。順番を持って呼ぶ。"""
        with self._lock:
            now = voice_paths.made_now()  # 予約を見る前に取る。見た後の新しい失敗と区別するため
            if voice_paths.recovery_reserved(voice_paths.STUDIO):
                made_at = now
            elif made_at is None or not voice_paths.is_back(voice_paths.STUDIO, made_at):
                return
            if not self._open:
                return
            self._recovery = recovery = self._start(made_at=made_at)
        self._others.set()
        if recovery is not None:
            recovery.wait_queued()

    def give_way(self) -> None:
        """このターンではもう言わない。まだ列に入っていなければやめさせ、入り始めていれば残りを待つ。"""
        with self._lock:
            self._open, recovery = False, self._recovery
        self._others.set()
        if recovery is not None:
            recovery.give_way()

    def finish(self) -> None:
        """このターンではもう言わない。作っている途中なら、列に入るまで待つ。"""
        self._others.set()
        with self._order:
            self._open = False


# ─── 復旧の声 ─────────────────────────────────────────────────────

# 復旧の声の最初の一切れを待つ上限 (作り始めてから)。越えたら、そのターンでは鳴らさない。
_RECOVERY_WAIT_SEC = 3.0
# 全部が列に入ってから、鳴り終わるのをつなぎの言葉が待つ上限。
# WHY: 挙手の片づけが列の中身を捨てると、「鳴り終わった」の印が立たない。待ち続けないための上限。
_RECOVERY_PLAY_SEC = 15.0


class _Recovery(_SideVoice):
    """直った道の「戻りました」を、オクタメイドの声で一度だけ鳴らす。間に合わなければ、次のターンへ持ち越す。

    ターンの最初に使うとき (呼ばれたのがオクタメイドで、送り出しが直っていた) は、合成は別のスレッドで進み、
    本編 (run_pipeline) を待たせない。鳴る順は、復旧の声 → つなぎの言葉 → 本編。
    答えの前に使うとき (made_at。_BackBeforeAnswer) は、鳴らせなくても予約を捨てず、画面の「不調」を消してから鳴る。

      - つなぎの言葉 (フィラー) は再生の列を通らずに直接鳴るので、wait_played() で鳴り終わるのを待ってから始める
      - 本編のチャンクと、列の終わりの印は、wait_queued() で復旧の声が片づくのを待ってから列に入れる
    """

    _label = "復旧の声"

    def __init__(
        self, playback_queue: "queue.Queue[dict | None]", *, path: str, output_dir: str,
        status_manager: "CharacterStatusManager | None" = None, before_answer: bool = False, made_at: int | None = None,
    ) -> None:
        """
        Args:
            playback_queue: このターンの再生の列
            path:           直った道 (voice_paths.STUDIO か SENDER)
            output_dir:     音声ファイルの置き場所
            status_manager: カードの状態の管理役 (無ければ None)
            before_answer:  この後に、オクタメイド本人の答えが続くか
            made_at:        不調と言ったターンの、答えの前に言うとき、直った印になる声の voice_paths.made_now()
        """
        # 本人の答えが続くなら、考え中のカードに触らない。鳴り終わっても READY にせず (is_last の印を付けない)、
        # 考えている間にカードが灰色になるのを防ぐ。
        self._path = path
        self._before_answer = before_answer
        self._made_at = made_at
        super().__init__(
            playback_queue, output_dir=output_dir, status_manager=None if before_answer else status_manager,
        )
        self._give_up_at = time.monotonic() + _RECOVERY_WAIT_SEC

    @classmethod
    def start_if_reserved(
        cls, playback_queue: "queue.Queue[dict | None]", *, path: str, made_at: int | None = None, **kwargs,
    ) -> "_Recovery | None":
        """復旧の声の予約があれば、別のスレッドで作り始めて返す。無ければ None (引数は __init__ と同じ)。

        made_at を渡したときは、呼ぶ側が直ったことを見てある。予約が立つ前でも作り始める。
        """
        if made_at is None and not voice_paths.recovery_reserved(path):
            return None
        recovery = cls(playback_queue, path=path, made_at=made_at, **kwargs)
        threading.Thread(target=recovery._run, daemon=True).start()
        return recovery

    def _run(self) -> None:
        """復旧の声を作って列に入れる。予約の始末 (鳴らした、持ち越す、捨てる) は voice_notices がする。"""
        try:
            voice_notices.play_reserved_recovery(self._path, voice_notices.VoiceOutlet(
                output_dir=self._output_dir,
                on_tts_chunk=self._enqueue,
                status_manager=self._status_manager,
                is_cancelled=self._is_given_up,
                may_start=self._may_start,
            ), made_at=self._made_at)
        finally:
            self._settled.set()

    def _may_start(self) -> bool:
        """作っている間に、また壊れていれば言わない。答えの前に言うときは、鳴る前に画面の「不調」を消すようにもする。"""
        if not voice_paths.is_back(self._path, self._made_at):
            return False
        if self._made_at is not None:
            # 直ったと分かる前や、届かなかった話を続けている間は、帯が残っている。「戻りました」とは合わない
            self._queue.put({"_reached": functools.partial(
                voice_paths.about_to_play, self._path, voice_notices.OCTAMAID, self._made_at,
            )})
        return True

    def _deadline(self) -> float:
        return self._give_up_at + (_SIDE_VOICE_WAIT_SEC if self._played else 0.0)

    def _task(self, is_last: bool) -> dict:
        # 同じ人が「不調です」と言ったすぐ後なので、少し間を空ける。
        first = self._made_at is not None and not self._played
        quiet = {"quiet_sec": voice_notices.QUIET_BEFORE_REMARK_SEC} if first else {}
        return {"is_last": is_last and not self._before_answer, **quiet}

    def wait_played(self, stop_event: threading.Event) -> bool:
        """復旧の声が鳴り終わるか、鳴らさないと決まるまで待つ。つなぎの言葉を始める前に呼ぶ。

        Args:
            stop_event: フィラーの止めの合図。待っている間に立ったら、すぐ戻る
                        (本編の側が、フィラーのスレッドの終わりを最大 30 秒待っているため)

        Returns:
            つなぎの言葉を始めてよいか (止めの合図が立っていれば False)
        """
        while not self._settled.is_set():
            self._is_given_up()
            if stop_event.wait(_SIDE_VOICE_POLL_SEC):
                return False
        play_limit = time.monotonic() + _RECOVERY_PLAY_SEC
        while self._played and not self._played[-1].is_set() and time.monotonic() < play_limit:
            if stop_event.wait(_SIDE_VOICE_POLL_SEC):
                return False
        return not stop_event.is_set()


def _wait_until_played(playback_queue: "queue.Queue[dict | None]", playback_thread: threading.Thread) -> bool:
    """いま再生の列に入っている声が、全部鳴り終わるまで待つ。再生の側が先に終わっていたら False。"""
    reached = threading.Event()
    playback_queue.put({"_reached": reached.set})
    while not reached.wait(_SIDE_VOICE_POLL_SEC):
        if not playback_thread.is_alive():
            return False
    return True


def _play_recoveries_after_turn(
    playback_queue: "queue.Queue[dict | None]", playback_thread: threading.Thread, voices_heard: set[str], *,
    sender: bool, output_dir: str, status_manager: "CharacterStatusManager | None",
) -> None:
    """直った道の「戻りました」を鳴らす。そのターンの声が全部鳴り終わってから、終わりの印 (None) を入れる前に呼ぶ。

    順は、オクタメイドの送り出し → スタジオのマイク。1 つ目が鳴り終わってから、2 つ目を言うかどうかを決める。
    WHY 前の声を待つ: 先に作っておくと、それが鳴るまでの間に、また壊れることがある。
    スタジオのマイクの分は、このターンで、スタジオの人の声が届いたときだけ。届いていなければ次へ持ち越す。

    Args:
        playback_queue:  このターンの再生の列
        playback_thread: 再生の側のスレッド
        voices_heard:    このターンで声が鳴った人の slug (再生の側が足す)
        sender:          送り出しの分も鳴らすか (ターンの最初に鳴らすターンなら False)
        output_dir:      音声ファイルの置き場所
        status_manager:  カードの状態の管理役 (無ければ None)
    """
    for path in (voice_paths.SENDER, voice_paths.STUDIO) if sender else (voice_paths.STUDIO,):
        if path == voice_paths.STUDIO and not any(_path_of(slug) == path for slug in voices_heard):
            continue
        recovery = _Recovery.start_if_reserved(
            playback_queue, path=path, output_dir=output_dir, status_manager=status_manager,
        )
        if recovery is not None:
            recovery.wait_queued()
            _wait_until_played(playback_queue, playback_thread)


def _run_playback_worker(
    q: queue.Queue,
    *,
    publish_bubble_fn,
    play_audio_fn,
    cleanup_audio_fn,
    set_pose_fn=None,
    done_delay_seconds: float = 5.0,
    on_last_chunk_played=None,
    status_manager: "CharacterStatusManager | None" = None,
    voices_heard: set[str] | None = None,
) -> None:
    """
    再生ワーカー: キューから task dict を受け取り、音声再生と bubble publish を調停する。

    動作:
    1. task dict 受信時 (作り置きの声の印 "ready_made" があり、その人の声が地上に届いていなければ、
       後始末だけして次へ進む。前の声の続きとして扱うので、間も立ち絵も変えない):
       - 間を置く。不調の知らせの最初の一切れ ("quiet_sec" がある) は、最後の音が鳴り終わってからその秒数に
         足りない分だけ。それ以外は、話す人が替わるときに 0.5 秒
       - キャラクターが変わったら set_pose_fn で立ち絵切替 (再生直前、正確なタイミング)
       - 答えの途中で話し方が替わる一切れ ("voice_change" がある) だけは、立ち絵を先に替えてから間を置く
       - 前に話していた人の最後のチャンクに is_last の印が無く (声が途中で切れた)、立ち絵が neutral で
         ないままなら、その人を done_delay_seconds 秒後に neutral へ戻す
       - その人の声の不調の帯が残っていれば消す (voice_paths.about_to_play。作り置きの声では消さない)
       - publish_bubble_fn(character, "speaking", chunk_text) を呼ぶ
       - play_audio_fn(url) で再生（ブロッキング）
       - cleanup_audio_fn(url) で後始末
    2. None sentinel 受信時:
       - 最後に鳴らしたチャンクに is_last の印が無ければ (声が途中で切れた)、その人の立ち絵を
         done_delay_seconds 秒後に neutral へ戻す
       - speaking を 1 回以上 publish 済みなら:
         - on_last_chunk_played() callback を発火 (Phase 0.5-A 8-11、done_delay の前)
         - done_delay_seconds 秒待って publish_bubble_fn(last_character, "done", "") を呼ぶ
         - break
       - 未 publish なら即 break（bubble は V2 安全弁で消える）
    3. {"_reached": 関数} 受信時: その関数を呼ぶだけ（ここまでの声が、全部鳴り終わったことを知らせる）

    Sprint Axis D Block 1: OBS セリフテロップ表示
    Phase 3: 立ち絵切替を再生時点に移動 (TTS 生成時点ではなく)
    Phase 0.5-A 8-11: on_last_chunk_played callback で挙手 wav 早期再生を実現

    Args:
        q:                   queue.Queue[dict | None] — task dict または None sentinel
            task dict: {"url": str, "text": str, "is_last": bool, "character": str,
                        "pose": str (optional),
                        "ready_made": str (optional。作り置きの声の種類),
                        "quiet_sec": float (optional。最後の音からこれだけ間を空けて鳴らす),
                        "made_at": int (本編と協働の声だけ。その声ができた時の voice_paths.made_now()),
                        "voice_change": bool (optional。答えの途中で話し方が替わる一切れ)}
        publish_bubble_fn:   (character: str, step: str, text: str) -> None
        play_audio_fn:       (url: str) -> None  — ブロッキング再生
        cleanup_audio_fn:    (url: str) -> None  — 再生後のファイル削除等
        set_pose_fn:         (character: str, pose: str) -> None  — OBS 立ち絵切替 (optional)
        done_delay_seconds:  最終チャンク再生完了から done publish までの待機秒数
        on_last_chunk_played: () -> None  — Phase 0.5-A 8-11: 最終 chunk 物理再生完了直後
                              (done_delay sleep の前) に発火する callback。
                              dispatcher.flush_pending_handraise_releases を渡すことで
                              RESPONDING 中保留された挙手 wav を 5 秒早く release する。
                              None (default) なら従来挙動 (= done_delay → done bubble の直列)。
        status_manager:       Phase 0.5-B-β-3 commit 2 で追加。is_last=True chunk の
                              **物理再生完了時** に ``set_status(character, READY)`` を
                              呼ぶ。HUD UX で「発話完了 = READY」を視覚化するため
                              (= シナリオ 2 で観察した「発話途中で灰色化する」不具合の
                              修正、ask_character target キャラ用に追加)。冪等性
                              により、通常応答 caller の最終応答経路では既存の
                              ``_bg_cleanup_pipeline`` 経由 READY 反映と二重発火するが
                              CharacterStatusManager.set_status の同 status no-op で
                              害なし。もう READY のカードには触らない (_set_ready。
                              届かなかった文を消さないため)。
                              None (default) なら反映スキップ (= 後方互換)。
        voices_heard:         鳴らした声の人の slug を足していく set。作り置きの声は、道が直った証しにならないので
                              足さない。None なら何もしない。
    """
    speaking_published = False
    last_character: str | None = None
    current_pose_character: str | None = None
    current_pose: str | None = None
    # Phase 0.5-D-3 follow-up 3: 話者切替時に間を入れるための追跡変数。
    # last_character は speaking publish 時のみ更新 (= text 非空 chunks のみ、done bubble 用)
    # だが、本変数は物理再生完了時に毎回更新する (= text="" の bridge filler 含む)。
    # これにより「caller chunk → bridge filler → 本応答 chunks」で正しくキャラ切替
    # 判定ができる。
    prev_played_character: str | None = None
    # 直前に鳴らしたチャンクが、その人の最後のチャンクだったか。False のまま列が終われば、声が途中で切れている。
    prev_played_is_last = True
    # 再生の側はターンの頭に始まる。このターンでまだ何も鳴っていないときの、知らせの前の間の起点。
    started_at = voice_notices.now()

    def _return_to_neutral_later(character_slug: str) -> None:
        """done_delay_seconds 秒後に、立ち絵を neutral へ戻す (set_pose_fn が None なら何もしない)。"""
        if set_pose_fn is None:
            return

        def _delayed_neutral() -> None:
            try:
                set_pose_fn(character_slug, "neutral")
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "playback worker delayed pose neutral 戻し失敗 [character=%s]: %s",
                    character_slug, exc,
                )

        threading.Timer(done_delay_seconds, _delayed_neutral).start()

    def _skip_if_unheard(task: dict) -> bool:
        """協働の相手のつなぎ (作り置きの声) を、その人の声が地上に届いていなければ、後始末だけして飛ばす。

        Returns:
            飛ばしたか。その場で作った声 ("ready_made" の印が無い task) は、いつも False
        """
        if not task.get("ready_made"):
            return False
        from .filler import should_skip_ready_made
        if not should_skip_ready_made(task["character"], task["ready_made"]):
            return False
        cleanup_audio_fn(task["url"])
        return True

    while True:
        task = q.get()
        # Phase 0.5-B-β-2 commit 3: drain task の処理 (= 却下/lapse 時の残 chunks 破棄)。
        # run_loop の on_handraise_close callback が q.put({"_drain": True}) で
        # 投入する。q.queue (= 内部 deque) を q.mutex 保護下で iterate し、None
        # sentinel と _drain task 自体は維持して、通常 task のみ破棄する。
        # 「現在再生中の chunk」(= play_audio_fn block 中) は止められないが、
        # まだ playback worker が pop していない queue 内の未再生 chunks は本処理で
        # 破棄できる。drain 後 continue で通常処理続行 (= ターン全体は続ける、
        # 後続の None sentinel まで待つ)。
        if isinstance(task, dict) and task.get("_drain"):
            discarded = 0
            with q.mutex:
                # 内部 deque を直接操作。queue.Queue の標準的な「peek/iter」イディオム。
                # collections.deque と異なり queue.Queue 自体は iter API を提供しない
                # ため、mutex 保護下で popleft → 維持 list に振り分けて再構築する。
                kept: list = []
                while q.queue:
                    item = q.queue.popleft()
                    if item is None or (
                        isinstance(item, dict) and (item.get("_drain") or item.get("_reached"))
                    ):
                        # sentinel と他の drain task と、待っている人のいる目印は維持 (= 後続の cleanup 経路で消費)
                        kept.append(item)
                    else:
                        discarded += 1
                q.queue.extend(kept)
            logger.info(
                "playback worker drain: discarded=%d remaining=%d",
                discarded, len(q.queue),
            )
            continue
        if task is None:
            # 声が途中で切れた人には is_last のチャンクが来ないので、下の「is_last で戻す」に当たらない。
            # ここで戻さないと、特別なポーズのまま残る。
            if prev_played_character is not None and not prev_played_is_last:
                _return_to_neutral_later(prev_played_character)
            # 最終チャンク再生完了後: speaking を発行していれば done_delay 秒待って done publish
            if speaking_published and last_character is not None:
                # Phase 0.5-A 8-11: done_delay の "前" に flush callback を発火する。
                # 通常応答の最終 chunk 物理再生完了直後に挙手 wav を release することで、
                # 視聴者体感を「応答終了 → 6.5 秒空 → 挙手 wav」から「応答終了 → 1.5 秒
                # → 挙手 wav」へ短縮する (実走 C-1 で観察した遅延の解消)。
                # done bubble の発行タイミング (5 秒後) は維持し、V2 HUD UX への影響なし。
                if on_last_chunk_played is not None:
                    try:
                        on_last_chunk_played()
                    except Exception as exc:  # noqa: BLE001
                        logger.warning(
                            "_run_playback_worker on_last_chunk_played failed: %s", exc,
                        )
                time.sleep(done_delay_seconds)
                publish_bubble_fn(last_character, "done", "")
            break

        if task.get("_reached") is not None:
            task["_reached"]()
            continue

        # 声が届いていない人のつなぎは鳴らさず、無かったものとして進む。もう分かっているなら、下の間も入れない。
        if _skip_if_unheard(task):
            continue

        # chunk dict に inline metadata (`_pre_play_status` / `_pre_play_bubble`) が
        # 埋め込まれていれば、worker が pop した直後 (= 物理再生開始の直前) に発火する。
        # 通常 chunks にはこのキーが含まれないため、本 dispatch の影響なし
        # (= 既存挙動完全維持)。
        if isinstance(task, dict):
            pre_play_status = task.get("_pre_play_status")
            if pre_play_status and status_manager is not None:
                try:
                    status_manager.set_status(
                        pre_play_status["slug"],
                        CharacterStatus[pre_play_status["status"]],
                        metadata=pre_play_status.get("metadata"),
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "playback worker pre_play_status 反映失敗 [character=%s]: %s",
                        pre_play_status.get("slug"), exc,
                    )
            pre_play_bubble = task.get("_pre_play_bubble")
            if pre_play_bubble:
                try:
                    publish_bubble_fn(
                        pre_play_bubble["slug"],
                        pre_play_bubble["step"],
                        pre_play_bubble.get("text", ""),
                    )
                except Exception as exc:  # noqa: BLE001
                    logger.warning(
                        "playback worker pre_play_bubble 発行失敗 [character=%s]: %s",
                        pre_play_bubble.get("slug"), exc,
                    )

        # Phase 0.5-D-3 follow-up 3: 話者切替時に 0.5 秒の間を挿入。
        #
        # 【WHY】
        # 中間実走 5 回目 (logs/runs/run_loop_20260509_194304.log) で「フローが
        # 滑らかすぎて畳み掛けられている感じ」が観察された。streaming spawn 設計
        # (= follow-up 2) で「caller 導入セリフ → bridge filler → target 応答 →
        # caller 〆」の連続再生が実現したが、話者切替境界に間がないため、視聴者の
        # 認知的に「会話のターン交代」が知覚しにくくなっていた。0.5 秒の間は人間の
        # 自然な会話の間 (= 互いの発言を受け止める無音時間) に近い値で、聞きやすさを
        # 向上させる。
        #
        # 初回 chunk (= prev_played_character is None) では sleep しない (=
        # approval → 即時音声再生の効果を維持、follow-up 2 設計の趣旨を壊さない)。
        # 同一キャラ連続 chunks (= caller の長い応答を分割した chunk 2, 3, ...) では
        # 間を入れない (= 同じキャラが続けて話している自然な流れを保つ)。
        character = task["character"]
        speaker_changed = prev_played_character is not None and character != prev_played_character
        quiet_sec = task.get("quiet_sec")
        # 答えの途中で話し方が替わる一切れは、間を立ち絵の切り替えの後に置く (下)。
        # WHY: 顔が先に変わり、一拍おいて話すほうが「我に返った」と見える。
        voice_change = bool(task.get("voice_change"))

        def _pause_before_voice() -> None:
            """この一切れの前の間を置く (足りない分だけ待つ)。"""
            if quiet_sec is not None:
                # 知らせや話し方が替わる前の間。話す人が替わる間もこの中に入っているので、足し合わせない。
                pause = voice_notices.quiet_left(quiet_sec, started_at)
            else:
                pause = 0.5 if speaker_changed else 0.0
            if pause > 0:
                time.sleep(pause)

        if not voice_change:
            _pause_before_voice()
        if speaker_changed:
            # WHY もう一度見る: 相手の答えの合成は裏で進んでいて、この間に失敗することがある。見ないと、不調の帯が
            # 出た直後に、つなぎが鳴る。
            if _skip_if_unheard(task):
                continue
            # 声が途中で切れた協働の相手には is_last のチャンクが来ないので、話す人が替わったここで戻す。
            # WHY 立ち絵も見る: 導入セリフと、相手のつなぎの言葉も is_last の印が無い。どちらも neutral のまま
            # 話すので、余分な切り替えを送らない。
            if (
                not prev_played_is_last
                and current_pose_character == prev_played_character
                and current_pose != "neutral"
            ):
                _return_to_neutral_later(prev_played_character)

        if "made_at" in task and not task.get("ready_made"):
            voice_paths.about_to_play(_path_of(character), character, task["made_at"])

        # Phase 3: 再生直前にキャラクターが変わったら立ち絵切替 + HUD 通知
        # task["pose"] の値:
        #   - 文字列 (e.g., "special_doya")  → その pose に切替 (chunk 1 など、新規予約時)
        #   - None                           → 切替しない (chunk 2 以降。現在の pose を維持)
        #
        # 「キャラが変わった + pose=None」 のみ neutral にフォールバック。
        # これがないと、chunk 1 で special_doya に切替えた後の chunk 2/3 で neutral
        # に逆戻りしてしまう (chunk 1 だけが pose 値を持ち、後続は None になるため)。
        pose = task.get("pose")  # None or str

        if set_pose_fn:
            should_switch = False
            new_pose: str | None = None
            if character != current_pose_character:
                # キャラ変化 → 必ず切替 (pose 指定があればそれ、無ければ neutral)
                new_pose = pose if pose else "neutral"
                should_switch = True
            elif pose is not None and pose != current_pose:
                # 同キャラだが新しい pose 値が指定された (= bridge filler → 本応答 等)
                new_pose = pose
                should_switch = True
            # else: 同キャラ + pose=None or 同 pose → 切替不要

            if should_switch and new_pose is not None:
                try:
                    set_pose_fn(character, new_pose)
                    logger.info("playback pose 切替: %s → %s", character, new_pose)
                except Exception as exc:
                    logger.warning("playback pose 切替失敗: %s (%s)", character, exc)
                # HUD に立ち絵変更を通知 (publish_bubble_fn 経由)
                # bubble.html は STEP_ORDER 外の "pose_change" を無視するため bubble 表示に影響なし
                publish_bubble_fn(character, "pose_change", f"pose: {new_pose}")
                current_pose_character = character
                current_pose = new_pose
        if voice_change:
            _pause_before_voice()
        # speaking publish → 再生 → クリーンアップ → done_event 通知
        # task["text"] が空文字の場合は speaking publish をスキップする。
        # ask_character の target bridge filler が「テロップを出さず直前の
        # thinking テロップを維持したい」ケースでこのパターンを使う
        # (chunk_text="" を on_tts_chunk に渡してくる)。
        chunk_text = task["text"]
        if chunk_text:
            publish_bubble_fn(character, "speaking", chunk_text)
            speaking_published = True
            last_character = character
        with voice_notices.sounding(character):
            play_audio_fn(task["url"])
        if voices_heard is not None and not task.get("ready_made"):
            voices_heard.add(character)
        cleanup_audio_fn(task["url"])

        # Phase 0.5-D-3 follow-up 3: 物理再生完了後に prev_played_character を更新。
        # text 有無 (= bridge filler 含む) に関わらず毎回更新することで、次の chunk
        # で正しくキャラ切替判定 (= 上の time.sleep(0.5)) ができる。
        prev_played_character = character
        prev_played_is_last = bool(task.get("is_last"))

        # Phase 0.5-B-β-3 commit 2: is_last=True chunk の **物理再生完了時** に
        # status_manager で READY 反映。bg_tts 合成完了 != 再生完了の不整合を
        # 解消する (= シナリオ 2 で観察、HUD で発話途中に灰色化する不具合)。
        # status_manager.set_status の冪等性 (同 status no-op) により、通常応答
        # caller の最終応答経路で _bg_cleanup_pipeline と二重発火しても害なし。
        # ask_character target キャラ用に追加した経路がメインの想定。
        if task.get("is_last") and status_manager is not None:
            try:
                _set_ready(status_manager, character)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "playback worker is_last READY 反映失敗 [character=%s]: %s",
                    character, exc,
                )
        # Phase 0.5-K-4: is_last chunk の物理再生完了時に立ち絵を neutral に戻す。
        # 旧設計では speaking 中の pose (= special_overdrive / special_pondering 等) が
        # 発話終了後もそのまま残り、配信中に「無言の特殊ポーズ」状態が継続していた
        # (= run_loop_20260516_045722.log で観察)。 ask_character の caller / target
        # それぞれ独立に is_last chunk を持つため、各キャラ自然に neutral に戻る。
        # set_pose_fn が None (= OBS 接続なし test 環境等) なら no-op。
        #
        # Phase 0.5-K-4-2: 即時 reset では表情の切替が硬く感じるため、done_delay_seconds
        # (= 5 秒、done bubble publish と同 timing) 後に遅延させて「感情を引きずる
        # 余韻」を残す (= run_loop_20260516_052247.log 実走時のルカ feedback)。
        # threading.Timer で非同期発火、playback worker 本体は引き続き次 task を処理する。
        if task.get("is_last"):
            _return_to_neutral_later(character)
        # Phase 3: 再生完了通知 (ask_character の導入セリフ同期用)
        done_event = task.get("done_event")
        if done_event is not None:
            done_event.set()


def _preload_anthropic() -> None:
    """Anthropic の SDK を、マイクを開く前に読み込んでおく。

    WHY: SDK の読み込みは、開発機で 2 秒あまりかかる (2.x は型の定義だけで 3,000 を超えるファイルがある)。読み込みは
         最初に使う所で起きるので、そのままだと、起動して最初の発話の判定 (呼びかけかどうか、誰が答えるか) が、
         その分だけ遅れる。
    WHY 別のスレッドで読まない: 読み込みの途中で、判定のスレッドが同じ SDK を読み始めると、読みかけの部品に触れて
         落ちることがある (google.genai で起きた。router.py の先頭のコメントを参照)。

    鍵 (ANTHROPIC_API_KEY) が無い環境では呼ばれないので、何もしない。パッケージが無くても起動は続ける。
    """
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return
    t0 = time.monotonic()
    try:
        import anthropic  # noqa: F401 - 読み込むことだけが目的
    except ImportError as exc:
        logger.warning("Anthropic の SDK を読み込めません (Anthropic のモデルを使う判定と応答が動きません): %s", exc)
        return
    logger.info("Anthropic の SDK を読み込みました (%.1f 秒)", time.monotonic() - t0)


def _preload_stt(backend: str, stt_provider: str) -> None:
    """手元の文字起こしのモデルを、マイクを開く前に読み込んでおく (faster-whisper のときだけ働く)。

    どの設定で文字起こしするかは、聞き方で違う。実際に使うほうに合わせる。
      speech / continuous / bg-continuous: 聞き取る側が、起動の引数の provider と、既定のモデルで書き起こす
      porcupine / keyboard: 録音した後で emitter._transcribe_audio が、環境変数の provider とモデルで書き起こす
                            (L2_USE_REAL_STT がオフならダミーなので、読まない)
      sherpa: 自前の認識器を使うので、読まない

    WHY 別のスレッドで読まない: _preload_anthropic と同じ考え方。聞き取りのスレッドが動き出す前に、同じスレッドで読み終える。

    Args:
        backend:      実際に使う聞き方 (_init_listener が返した名前)
        stt_provider: 起動の引数で決まった STT プロバイダ
    """
    if backend in ("speech", "continuous", "bg-continuous"):
        warm_up_stt(stt_provider)
    elif backend in ("porcupine", "keyboard") and os.environ.get("L2_USE_REAL_STT", "false").lower() in (
        "true", "1", "yes",
    ):
        warm_up_stt(os.environ.get("L2_STT_PROVIDER", "openai"), model=os.environ.get("L2_STT_MODEL"))


def run_loop(
    *,
    max_turns: int | None = None,
    record_seconds: float = 5.0,
    skip_playback: bool = False,
    wake_timeout: float = 30.0,
    audio_device: int | str | None = None,
    tmp_dir: str | None = None,
    wake_backend: str | None = None,
    stt_provider: str = "openai",
) -> None:
    """
    ウェイクワード → 録音 → 応答 の連続ループ。

    Args:
        max_turns:      最大ターン数 (None = 無制限)
        record_seconds: 録音秒数 (speech バックエンドでは使用しない)
        skip_playback:  TTS 再生をスキップする
        wake_timeout:   ウェイクワード待機タイムアウト秒数
        audio_device:   録音デバイスのインデックスまたは名前
        tmp_dir:        録音一時ファイルの保存先
        wake_backend:   "porcupine" | "speech" | "keyboard" | None (自動選択)
    """
    _preload_anthropic()
    listener, effective_backend = _init_listener(
        backend=wake_backend,
        audio_device=audio_device,
        tmp_dir=tmp_dir,
        stt_provider=stt_provider,
    )
    # 聞き方が決まってから読む (聞き方で使う設定が違う)。マイクは、この後の listener が開くまで閉じている
    _preload_stt(effective_backend, stt_provider)

    # OBS WebSocket 初期化（L2_OBS_WS_URL 未設定時は no-op）
    from .obs import init_obs as _init_obs
    _init_obs()

    mode_msg = {
        "porcupine": "ウェイクワードモード (Porcupine)。キャラクター名を呼んでください。",
        "speech": "音声認識モード (VAD + STT)。キャラクター名を含めて話しかけてください。",
        "sherpa": "音声認識モード (Sherpa-ONNX)。キャラクター名を含めて話しかけてください。",
        "continuous": "常時文字起こしモード。会話の文脈を含めてキャラクター名で呼びかけてください。",
        "bg-continuous": "常時録音モード (BG + Dispatcher)。応答中もマイクが OFF にならず、検知した発話は queue で順次処理されます。",
        "keyboard": "Enter キーモードで起動しました。",
    }
    print(mode_msg.get(effective_backend, "起動しました。"))

    # ─── セッション識別子を run_loop 全体で 1 回だけ生成 ──────────────────
    # stream_id:  音声ストリーム (= この run_loop 実行全体で 1 つ、全ターン共有)
    #             RecentC2Retriever が同一ストリーム内の過去発話を取得するため
    #             ターンごとに再生成すると会話履歴が全て別セッションに分散してしまう
    # session_id: ユーザーセッション (= ここでも同様に run_loop 単位で 1 つ)
    # trace_id:   分散トレース (= ターンごとに再生成、個々のリクエストを追跡)
    session_stream_id = _new_uuid()
    session_id_root = _new_uuid()
    logger.info(
        "run_loop セッション開始: stream_id=%s session_id=%s",
        session_stream_id, session_id_root,
    )

    # ─── 人格 (設定文と Skills) の版を、実行ログへ 1 行だけ残す ──────────────
    # 食べ比べや聴き比べの記録に、「どの版の設定文で話したか」を残すため。出すのはハッシュだけで、本文は出さない。
    # WHY 起動時の 1 回: 設定文はターンごとにファイルから読み直されるが、配信中に書き換えない運用なので、
    #     起動時の版を 1 行残せば足りる (ターンごとに出すとログが太る)。計算に失敗しても起動は止めない
    #     (describe_persona_hashes が、失敗した人だけ unavailable と書く)。
    logger.info("人格のハッシュ (起動時): %s", describe_persona_hashes())

    # ─── 劣化の帯 (system.degraded → V2 の /status) の送り先 ──────────────
    # router / filler / graph / bus などが記録した劣化を、このセッションの識別子で publish する。
    # 登録より前に記録した失敗 (起動の途中など) は、ここで送られる (degradation.configure を参照)。
    degradation.configure(_make_degraded_publisher(session_stream_id, session_id_root))
    # 前の L2 が出したままの帯を消す (止めた L2 は回復を送れないので、V2 に 180 秒残る)。
    degradation.clear_leftovers()

    # ─── 配信文脈の読み込み (起動時1回) ────────────────────────────
    # 「今日の配信内容」(data/stream_context/current.md) を読み込み、
    # 全ターンの run_pipeline() に同じ値を渡す。
    # 配信中にファイルを編集しても反映されない (再起動が必要)。
    # ファイル未存在 / 空時は None で従来通り動作 (後方互換)。
    stream_context = load_stream_context()

    # ─── Dispatcher の生成 (Block 0: bg-continuous バックエンド時のみ) ─────
    # 状態管理 (IDLE / RESPONDING) と wake_event_queue を担う。
    # listener (BackgroundContinuousListener) からの on_wake_detected コールバック
    # で queue に event が積まれ、メインスレッドの dispatcher.wait_for_next_event()
    # で取り出される。応答中も録音は継続される。
    dispatcher = None
    # Phase 0.5-B-α: 全キャラ状態を一元管理する CharacterStatusManager は
    # bg-continuous モードのみで生成。他 backend (porcupine / speech / sherpa /
    # continuous / keyboard) では None で動作 (= status 反映スキップ、後方互換)。
    # WHY: 挙手機能 (= Raisehand 状態) や bg LLM (= Thinking) は bg-continuous
    # でしか動かないため、Manager 自体も bg-continuous 限定。それ以外の backend で
    # 「Talking 状態を出したい」要件が出たら別途対応。
    status_manager: "CharacterStatusManager | None" = None
    # ターンごとの closure (_on_tts_chunk / _on_pose_ready / _playback_queue) の置き場所。
    # WHY 分岐の外: ターンのループは、どの起動方式でもここへ書き込む (下の _current_on_tts_chunk[0] = ...)。
    #      以前は bg-continuous の分岐の中でしか作っておらず、keyboard / continuous などの起動方式は、
    #      最初のターンで UnboundLocalError になって止まっていた (本番は bg-continuous なので、配信には効かなかった)。
    _current_on_tts_chunk: list = [None]
    _current_on_pose_ready: list = [None]
    _current_playback_queue: list = [None]
    if effective_backend == "bg-continuous":
        from .dispatcher import (
            DRAIN_MAX_AGE_SEC,
            DRAIN_MAX_EVENTS,
            Dispatcher,
        )
        from .events import (
            build_dispatcher_handraise_update,
            build_dispatcher_queue_update,
        )

        def _publish_queue_update(queue_copy):
            """``dispatcher.queue.update`` イベントを Redis Stream に publish する。

            HUD のデバッグ dashboard で「現在スタックしている応答」を可視化する用途
            (配信画面非表示)。queue 変化時 (add / dequeue / evict) に呼ばれる。
            """
            try:
                now = time.monotonic()
                queue_dicts = [
                    {
                        "character_slug": q.event.character_slug,
                        "keyword": q.event.keyword,
                        "transcript": q.event.transcript,
                        "age_sec": now - q.enqueued_at,
                    }
                    for q in queue_copy
                ]
                event = build_dispatcher_queue_update(
                    queue=queue_dicts,
                    max_size=DRAIN_MAX_EVENTS,
                    ttl_sec=DRAIN_MAX_AGE_SEC,
                    stream_id=session_stream_id,
                    session_id=session_id_root,
                    # queue.update イベントは特定ターンに紐付かないため、毎回新 trace_id
                    trace_id=_new_uuid(),
                    state=dispatcher.get_state().value if dispatcher else "idle",
                )
                publish(event)
            except Exception as exc:
                logger.warning("dispatcher.queue.update publish 失敗: %s", exc)

        # ─── Phase 0.5-A フェーズ 6: handraise 関連の publish helper ───
        # Dispatcher は状態機械として純粋に保つため、bus.publish への接続は run_loop の
        # closure 側で実装する。queue.update と同じく、handraise 関連イベントは特定の
        # ターンに紐付かないため毎回新 trace_id を生成する。
        def _publish_handraise_update(states_copy, cooldowns_copy):
            """``dispatcher.handraise.update`` イベントを Redis Stream に publish する。

            Phase 0.5-A の挙手機能で、HandraiseState / CooldownState の dict が
            変化した瞬間 (start / approval / denial / lapse) に呼ばれる。HUD の
            デバッグ dashboard で「現在挙手中のキャラ」「連続却下回数」を可視化する
            (配信画面非表示)。

            Args:
                states_copy:    {target_slug: HandraiseState} の shallow copy
                cooldowns_copy: {target_slug: CooldownState} の shallow copy
            """
            try:
                now = time.monotonic()
                states_payload = [
                    {
                        "target_slug": s.target_slug,
                        "started_at_age_sec": now - s.started_at,
                        "phrase": s.phrase,
                        "se_pending": s.se_pending,
                        "utterance_count_since": s.utterance_count_since,
                        "trace_id": s.trace_id,
                    }
                    for s in states_copy.values()
                ]
                cooldowns_payload = {
                    slug: {
                        "cooldown_until": cd.cooldown_until,
                        "consecutive_denials": cd.consecutive_denials,
                        "threshold_multiplier": cd.threshold_multiplier,
                    }
                    for slug, cd in cooldowns_copy.items()
                }
                event = build_dispatcher_handraise_update(
                    handraise_states=states_payload,
                    cooldowns=cooldowns_payload,
                    stream_id=session_stream_id,
                    session_id=session_id_root,
                    trace_id=_new_uuid(),
                )
                publish(event)
            except Exception as exc:
                logger.warning("dispatcher.handraise.update publish 失敗: %s", exc)

        def _publish_bubble_from_dispatcher(character, step, text, ttl_ms, category):
            """Dispatcher 発の ``bubble.update`` を Redis Stream に publish する。

            通常応答中の bubble.update (ターン毎 trace_id) と区別するため、
            handraise 関連の bubble は毎回新 trace_id で発行する (= ターンに紐付か
            ない概念)。Dispatcher 側から ``handraise / denied / lapsed`` の 3 種類が
            発行される。``answering`` は run_loop が承認時に別経路で発行する
            (フェーズ 7 で接続)。

            Phase 0.5-A 8-10: ``category`` は dispatcher 側で "handraise" を明示して
            渡してくる。本 callback はそのまま forward する (ロジック非介入)。
            """
            try:
                event = build_bubble_update(
                    character=character,
                    step=step,
                    text=text,
                    stream_id=session_stream_id,
                    session_id=session_id_root,
                    trace_id=_new_uuid(),
                    ttl_ms=ttl_ms,
                    category=category,
                )
                publish(event)
            except Exception as exc:
                logger.warning("bubble.update(%s) from dispatcher publish 失敗: %s", step, exc)

        # ─── Phase 0.5-B-α: CharacterStatusManager 生成 + publish closure 接続 ──
        # 全キャラ状態 (Ready/Thinking/ToolCalling/Raisehand/Talking) を一元管理。
        # subscribe で character.status.update event を Redis Stream に publish し、
        # HUD dashboard (= V2 nautilus-v2、別リポ) が状態を可視化する土台を作る。
        status_manager = CharacterStatusManager()

        def _publish_character_status(
            slug: str,
            new_status: "CharacterStatus",
            old_status: "CharacterStatus",
            metadata: "dict | None",
        ) -> None:
            """状態変化時に character.status.update event を bus に publish する。

            queue.update / handraise.update と同じく、状態変化は特定ターンに紐付か
            ないため毎回新 trace_id を生成。失敗は warning ログのみで状態管理本体は
            続行 (= bus 障害でアプリが止まらない fail-open)。

            Args:
                slug:        キャラ slug
                new_status:  遷移後の CharacterStatus
                old_status:  遷移前の CharacterStatus
                metadata:    Talking 時の {"pose": str, "text": str} 等。他状態は None。
            """
            try:
                event = build_character_status_update(
                    character=slug,
                    status=new_status.value,
                    stream_id=session_stream_id,
                    session_id=session_id_root,
                    trace_id=_new_uuid(),
                    previous_status=old_status.value,
                    metadata=metadata,
                )
                publish(event)
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "character.status.update publish 失敗 [character=%s]: %s",
                    slug, exc,
                )

        status_manager.subscribe(_publish_character_status)

        # Phase 0.5-A フェーズ 7: BG LLM 起動 + handraise 物理通知の 4 callback を
        # factory 経由で生成 (session 識別子 + 配信文脈を closure として捕捉)。
        # Phase 0.5-B-α: status_manager も factory に注入し、挙手承認応答経路で
        # Talking + Ready を反映できるようにする。
        # Phase 0.5-B-β-1 commit 3: ask_character の対話 TTS を BG LLM 経路でも
        # Phase 0.5-F-3: 案 R wiring 切替 ★大きな挙動変更点★
        # 既存 `_create_handraise_runner_and_callbacks` (= 6-callable factory) から
        # `_create_replay_runner_and_callbacks` (= 4-callable factory) に切替える。
        #
        # 【WHY: 案 R に切替えると何が変わる】
        # - bg_runner=None: 挙手中の LLM 先行計算を停止 (= Phase 0.5-A 案 W'-1 の破棄)
        # - on_handraise_approved=None: 承認時の専用経路を廃止
        # - on_approval_replay=replay_callback: 承認時に dispatcher.on_wake_detected で
        #   wake_event queue に inject → 次ターンとして callout 経路 (= run_pipeline) で
        #   処理 → 視聴者に音声が確実に届く
        # - on_approval_progressing=None: bridge filler 専用経路を廃止 (= R-1-b、
        #   通常応答 filler に統合される、F-8 で詳細実装予定)
        #
        # この commit 以降、raisehand 承認の挙動は callout 経路と完全統合される。
        # 中間実走 13 シナリオ γ で観察された「TTS 4 系統廃棄経路 → 5 分以上沈黙」は
        # 構造的に解消される (= callout 経路は廃棄経路を持たない)。
        #
        # 【既存 mutable list ラッパー (= _current_on_tts_chunk 等) の維持】
        # F-3 では削除しない (= F-4 で旧 factory + bg_runner / on_handraise_approved
        # 経路の dead code を一括削除する設計)。F-3 完了時点では旧 factory も module
        # に残るが、wiring されないので呼ばれない。partial revert は wiring 戻しで瞬時。
        # (この 3 つの list は、ターンのループが全方式で書き込むので、この分岐の前で作っている)
        # 案 R 用 dispatcher_ref (= late binding、Dispatcher 構築直後に [0] にセット)
        _dispatcher_ref: list = [None]
        (
            _on_handraise_started,
            _on_handraise_phrase_pending_release,
            _on_handraise_close,
            _on_approval_replay,
        ) = _create_replay_runner_and_callbacks(
            session_stream_id=session_stream_id,
            session_id_root=session_id_root,
            stream_context=stream_context,
            status_manager=status_manager,
            dispatcher_ref=_dispatcher_ref,
        )

        dispatcher = Dispatcher(
            on_queue_update=_publish_queue_update,
            on_handraise_update=_publish_handraise_update,
            on_bubble_update=_publish_bubble_from_dispatcher,
            # Phase 0.5-F-3: 案 R wiring (= F-4-f-2 で旧引数完全削除済、案 R 経路のみ)
            on_handraise_started=_on_handraise_started,
            on_handraise_phrase_pending_release=_on_handraise_phrase_pending_release,
            on_handraise_close=_on_handraise_close,
            on_approval_replay=_on_approval_replay,  # ★ 案 R の中核 (= callout 経路統合)
            status_manager=status_manager,
        )
        # 案 R: dispatcher_ref に Dispatcher 自身を late binding で設定。
        # on_approval_replay 内で `_dispatcher_ref[0].on_wake_detected(...)` 呼出に使う。
        _dispatcher_ref[0] = dispatcher
        # BackgroundContinuousListener を起動。録音スレッドが回り始め、
        # 検知された wake_event は dispatcher.on_wake_detected で queue に積まれる。
        # Phase 0.5-A フェーズ 6: 全 segment を dispatcher.on_segment_added に流して
        # 挙手判定 (interjection_candidate) と承認判定 (check_approval) を担わせる。
        listener.start(
            on_wake_detected=dispatcher.on_wake_detected,
            on_segment_added=dispatcher.on_segment_added,
        )
        logger.info("Block 0 + Phase 0.5-A: Dispatcher + BackgroundContinuousListener 起動完了")

    def _bg_cleanup_pipeline(completed_slug: str | None = None) -> None:
        """bg-continuous モードでの pipeline 終了処理。

        - listener の routing_paused を解除して wake 判定を再開
        - dispatcher を IDLE 状態に戻し、期限切れ event を破棄、queue 残りがあれば
          メインスレッドを起こす

        Pipeline 成功・失敗を問わず必ず呼ぶ必要がある (routing_paused が True のまま
        放置されると wake 検知が永続的に止まり、wait_for_next_event が無限待機する)。

        Args:
            completed_slug: 完了したターンのキャラ slug。ログ強化 L-4 で追加。
                            dispatcher.on_pipeline_complete のログに渡して識別容易に。
                            失敗 path で slug 不明な場合は None で OK。
        """
        if effective_backend == "bg-continuous":
            listener.set_routing_paused(False)
            if dispatcher is not None:
                dispatcher.on_pipeline_complete(completed_slug=completed_slug)
        # Phase 0.5-B-α: 通常応答完了 → Ready (Thinking / Talking のいずれからでも)
        # bg-continuous 以外の backend (porcupine 等) では status_manager=None で no-op。
        # WHY: completed_slug 不明時 (= pipeline 例外で speaker 不明) は status 反映
        # スキップ (= 誤って他キャラを Ready にするのを防ぐ fail-safe)。
        if status_manager is not None and completed_slug:
            _set_ready(status_manager, completed_slug)

    turn = 0
    try:
        # 声の道の見守り。ダミーの TTS では声を作らないので、起動していないサーバの不調を出さない。
        if _get_tts_mode()[0]:
            voice_paths.start_watch()
        while max_turns is None or turn < max_turns:
            # ─── 0. 続いている劣化の帯を送り直す (60 秒ごと) ─────────
            # WHY ループの頭: V2 は 180 秒更新の無い帯を消す。wake を待つ間 (wake_timeout ごとに 1 周) も含めて、
            # 失敗が続いている帯を残す。本物の TTS のときは、声の道の見守りも同じことをする (長いターンの間も残す)。
            # voice_paths を通すのは、別のスレッドの声の帯の出し入れと、送る順番が入れ替わらないようにするため。
            voice_paths.tick()

            # ─── 1. 起動トリガー ────────────────────────────────
            speaker_hint: str | None = None
            input_text: str | None = None
            utterance_meta = None

            if effective_backend in ("porcupine", "speech", "sherpa", "continuous", "bg-continuous"):
                # bg-continuous は dispatcher の queue から取り出す (応答中も録音継続)
                # その他のバックエンドは listener.listen_once で同期ブロッキング待機
                if effective_backend == "bg-continuous":
                    wake_result = dispatcher.wait_for_next_event(timeout=wake_timeout)
                else:
                    wake_result = listener.listen_once(timeout_seconds=wake_timeout)
                if wake_result is None:
                    # タイムアウト → 再度待機
                    continue
                speaker_hint = wake_result.character_slug
                logger.info("ウェイクワード検知: %s", speaker_hint)
                print(f"ウェイクワード検知: {speaker_hint}")

                # speech / sherpa / continuous / bg-continuous バックエンドは
                # transcript がそのまま発話テキスト (録音 + STT 完了済み)
                if (
                    effective_backend in ("speech", "sherpa", "continuous", "bg-continuous")
                    and wake_result.transcript
                ):
                    input_text = wake_result.transcript
                    logger.info("STT 認識結果: %s", input_text)
                    print(f"認識結果: {input_text}")
            else:
                # keyboard モード
                _wait_for_enter()

            # bg-continuous: pipeline 開始前に listener の routing_paused を True に。
            # これにより応答中は新規 wake_event の通知が止まる (録音とバッファ蓄積は継続)。
            # _bg_cleanup_pipeline() を必ず呼んで False に戻すことを忘れない。
            if effective_backend == "bg-continuous":
                listener.set_routing_paused(True)

            # ─── 2. マイク録音 (porcupine / keyboard のみ) ───────
            if input_text is None:
                logger.info("マイク録音開始 (record_seconds=%d)", record_seconds)
                print("録音中...")
                try:
                    recorded_path = record_to_file(
                        record_seconds,
                        tmp_dir=tmp_dir,
                        device=audio_device,
                    )
                except SilenceError:
                    logger.info("無音検出。次のループへ。")
                    continue
                except RecordError as exc:
                    logger.error("録音失敗: %s", exc)
                    continue

                # ─── 3. STT ─────────────────────────────────────
                try:
                    input_text, utterance_meta = _transcribe_audio(recorded_path)
                except Exception as exc:
                    logger.error("STT 失敗: %s", exc)
                    Path(recorded_path).unlink(missing_ok=True)
                    continue
                finally:
                    Path(recorded_path).unlink(missing_ok=True)

                print(f"認識結果: {input_text}")

            # ─── 4. Pipeline（フィラー + ストリーミング TTS 再生）────
            # 本ターン固有の trace_id を先に生成 (worker 内の bubble.update 発行で使う)
            turn_trace_id = _new_uuid()
            # 声の失敗を束ねるターンの番号を進める。フィラーのスレッドを始める前に呼ぶこと (フィラーの声の失敗を、
            # 前のターンの失敗にしないため)。このターンが失敗で終わっても、番号は進んだままにする。
            voice_paths.begin_turn(turn_trace_id)
            turn_common = {
                "stream_id": session_stream_id,
                "session_id": session_id_root,
                "trace_id": turn_trace_id,
            }

            _chunk_count = [0]
            _playback_queue: queue.Queue[dict | None] | None = None
            _playback_thread: threading.Thread | None = None
            _filler_stop = threading.Event()
            _filler_thread: threading.Thread | None = None
            _recovery: _Recovery | None = None
            _voices_heard: set[str] = set()
            _waiting: _WaitingNotice | None = None

            def _hush_filler() -> None:
                """つなぎの言葉を止め、鳴っている分が終わるまで待つ。"""
                _filler_stop.set()
                if _filler_thread is not None:
                    _filler_thread.join(timeout=30)

            def _publish_bubble_safe(character: str, step: str, text: str) -> None:
                """bubble.update を publish する。失敗は warning log のみ。

                通常応答 playback worker から呼ばれる (speaking/done/pose_change)。
                step ごとに category を判定して 2 系統に振り分ける (Phase 0.5-E):
                  - speaking → category="speech_content" (= 発話内容、chunk text を動的に表示)
                  - done / pose_change / その他 → category="speech_status" (= ステータス遷移)
                挙手系の bubble はこの経路を通らない (= dispatcher 経由で category="raisehand")。
                """
                # Phase 0.5-E: speaking は発話内容 (= chunk text)、それ以外は status 系。
                # bubble 3 系統分離設計により speech_content と speech_status を分け、
                # V2 HUD 側で 3 つの独立 bubble エリアに振り分ける。
                category = "speech_content" if step == "speaking" else "speech_status"
                try:
                    event = build_bubble_update(
                        character=character,
                        step=step,
                        text=text,
                        category=category,
                        **turn_common,
                    )
                    publish(event)
                except Exception as exc:
                    logger.warning("bubble.update(%s) publish 失敗: %s", step, exc)

            if not skip_playback:
                _playback_queue = queue.Queue()

                def _cleanup_audio(url: str) -> None:
                    """再生済み WAV をディスクから削除する (ディスク節約)。"""
                    try:
                        from .audio_io import _uri_to_path
                        p = Path(_uri_to_path(url))
                        if p.is_file():
                            p.unlink()
                    except Exception:
                        pass  # 削除失敗は無視 (配信中断を防ぐ)

                # OBS 立ち絵切替関数 (Phase 3: playback worker が再生直前に呼ぶ)
                def _set_pose_safe(character_slug: str, pose: str) -> None:
                    try:
                        from .obs import set_pose
                        set_pose(character_slug, pose)
                    except Exception as exc:
                        logger.warning("OBS pose 切替失敗: %s → %s (%s)", character_slug, pose, exc)

                # Phase 0.5-A 8-11: bg-continuous モード時のみ flush callback を渡す。
                # WHY: dispatcher が存在しない backend (continuous / speech-activated) では
                # 挙手機能自体が動かないため flush 対象が無く、None でよい (= 従来挙動)。
                _on_last_chunk_played_cb = (
                    dispatcher.flush_pending_handraise_releases
                    if dispatcher is not None
                    else None
                )
                _playback_thread = threading.Thread(
                    target=_run_playback_worker,
                    args=(_playback_queue,),
                    kwargs={
                        "publish_bubble_fn": _publish_bubble_safe,
                        "play_audio_fn": play_audio_file,
                        "cleanup_audio_fn": _cleanup_audio,
                        "set_pose_fn": _set_pose_safe,
                        "on_last_chunk_played": _on_last_chunk_played_cb,
                        # Phase 0.5-B-β-3 commit 2: ask_character target キャラの
                        # READY 反映を playback worker 経由に移すため status_manager を渡す。
                        # caller の最終応答経路では _bg_cleanup_pipeline が READY 反映する
                        # 経路と二重になるが、status_manager の冪等性で害なし。
                        "status_manager": status_manager,
                        "voices_heard": _voices_heard,
                    },
                    daemon=True,
                )
                _playback_thread.start()
                voice_paths.begin_voices()

                # 呼ばれたのがオクタメイドで、送り出しが直っていたら、「戻りました」をこのターンの最初に鳴らす。
                # WHY ほかの人のターンでは最後: 呼ばれていない人が、答えの前に割り込む形になるため。
                if speaker_hint == voice_notices.OCTAMAID:
                    _recovery = _Recovery.start_if_reserved(
                        _playback_queue, path=voice_paths.SENDER, output_dir=_get_tts_mode()[4], before_answer=True,
                    )

                # フィラー再生開始
                if speaker_hint and _is_filler_enabled():
                    _filler_thread = threading.Thread(
                        target=_run_filler_safe,
                        args=(speaker_hint, _filler_stop, input_text or "", _recovery),
                        daemon=True,
                    )
                    _filler_thread.start()

                # 答えを待つ間に、スタジオのマイクの不調が分かったら知らせる。
                # WHY フィラーの後: 知らせは、始まっているフィラーを止めてから鳴る。
                if _get_tts_mode()[0]:
                    _waiting = _WaitingNotice.start_if_studio(
                        _playback_queue, speaker_hint=speaker_hint, hush=_hush_filler,
                        output_dir=_get_tts_mode()[4], status_manager=status_manager,
                    )
            # graph が、話し手の声が届かなかったときに、この知らせを片づけてから次に言うことを決める
            voice_notices.waiting_notice.set(_waiting)
            # ask_character が、オクタメイドの「戻りました」を言うかどうかを、導入セリフが鳴り終わってから決める
            voice_notices.wait_until_played.set(
                functools.partial(_wait_until_played, _playback_queue, _playback_thread)
                if _playback_thread is not None else None
            )

            # OBS 立ち絵 pose の予約 (キャラ別 dict)。パイプラインが on_pose_ready で
            # キャラごとに pose を予約し、対応するキャラの最初の TTS チャンクが
            # 再生キューに入る時に task["pose"] として付与する。
            # Phase 3: 立ち絵切替は playback worker が再生直前に実行 (TTS 生成時ではなく)。
            #
            # 旧設計 (list[1]) では複数キャラの予約が衝突した:
            # - ask_character が target=sakura 用に special_whisper を予約
            # - その後 caller=mimi が最終応答用に special_pondering を予約 → 上書き
            # - sakura chunk 1 再生時に _pending_pose の slug が mimi で一致せず neutral に
            #   フォールバックしてしまう
            # キャラ別 dict にすることで、各キャラの予約が独立に保持される。
            _pending_poses: dict[str, str] = {}

            def _on_pose_ready(slug: str, pose: str) -> None:
                """パイプラインから呼ばれる。pose を予約して実際の切替を遅延させる。"""
                if pose:
                    _pending_poses[slug] = pose

            def _on_tts_chunk(url: str, chunk_text: str, is_last: bool, character: str) -> None:
                made_at = voice_paths.made_now()  # 下で待つ前に取る。待つ間の失敗より、この声のほうが先にできている
                if _waiting is not None:
                    _waiting.give_way()  # 本編の声が先に決まったら、答えを待つ間の知らせはもう言わない
                # フィラーを停止してから本編を再生
                if _filler_thread is not None and _filler_thread.is_alive():
                    _hush_filler()
                    time.sleep(0.5)
                if _recovery is not None:
                    _recovery.wait_queued()  # 復旧の声が先に並ぶまで待つ
                _chunk_count[0] += 1
                _audio_name = url.rsplit("/", 1)[-1] if "/" in url else url
                # ログ強化 L-4: character を含めて、ask_character や挙手承認応答中に
                # 並行する複数 chunk のうちどのキャラのか識別容易に
                logger.info(
                    "TTS チャンク再生キュー投入 [character=%s]: %s (chunk %d, is_last=%s, len=%d)",
                    character, _audio_name, _chunk_count[0], is_last, len(chunk_text),
                )
                if _playback_queue is not None:
                    # 該当キャラの pose 予約があれば付与 (playback worker が再生直前に
                    # set_pose する)。一度使ったら dict から削除して、同キャラの後続
                    # チャンクには pose=None を渡す (= 「切替不要、現在の pose を維持」)。
                    # これがないと、chunk 1 で special_doya に切り替わった後、
                    # chunk 2/3 で neutral に逆戻りしてしまう。
                    chunk_pose = _pending_poses.pop(character, None)
                    # Phase 0.5-B-α (commit 9): 通常応答経路の Talking 反映は graph._tts_node
                    # 内に集約 (= full LLM response を metadata.text に含めるため)。
                    # 旧 commit 4 ではここで chunk_count == 1 時に reflect していたが、
                    # chunk_text のみで full text を含められなかったため graph 側に移動。
                    task = {
                        "url": url,
                        "text": chunk_text,
                        "is_last": is_last,
                        "character": character,
                        "pose": chunk_pose,  # None or pose value
                        "made_at": made_at,
                    }
                    from .filler import ready_made_kind
                    ready_made = ready_made_kind.get()
                    if ready_made:
                        task["ready_made"] = ready_made  # 鳴らす直前に、鳴らしてよいかを見る
                    quiet_sec = voice_notices.quiet_before.get()
                    if quiet_sec is not None:
                        task["quiet_sec"] = quiet_sec  # 不調の知らせ。鳴らす直前に、前の音からの間を空ける
                    _apply_voice_change(task)  # 答えの途中で話し方が替わる一切れ
                    # Phase 3: done_event があれば task に付与 (ask_character 導入セリフ同期用)
                    try:
                        from .mcp_servers.ask_character import _chunk_done_event_var
                        done_event = _chunk_done_event_var.get(None)
                        if done_event is not None and is_last:
                            task["done_event"] = done_event
                            _chunk_done_event_var.set(None)
                    except ImportError:
                        pass
                    if _waiting is None:
                        _playback_queue.put(task)
                    else:
                        with _waiting.before_voice(character, made_at, ready_made=bool(ready_made)):
                            _playback_queue.put(task)

            # Phase 0.5-B-β-1 commit 3: 最新ターンの closure を mutable list ref に
            # 書き込み、bg_runner._body から ref[0] 経由で参照可能にする。
            # これにより通常応答ターンと並行する挙手 BG LLM の ask_character ツールが
            # 同じ _playback_queue (= 通常応答用) に対話 TTS chunk を投入できる。
            # Phase 0.5-B-β-2 commit 3: 同パターンで _current_playback_queue も
            # 更新。on_handraise_close callback が drain task を投入する先となる。
            _current_on_tts_chunk[0] = _on_tts_chunk
            _current_on_pose_ready[0] = _on_pose_ready
            _current_playback_queue[0] = _playback_queue

            try:
                result = run_pipeline(
                    input_text,
                    # stream_id / session_id は run_loop セッション全体で固定
                    # (RecentC2Retriever が同一ストリーム内の過去発話を引けるように)
                    stream_id=session_stream_id,
                    session_id=session_id_root,
                    # trace_id はリクエスト単位 (分散トレース用、個々のターンを識別)
                    trace_id=turn_trace_id,
                    utterance_meta=utterance_meta,
                    speaker_hint=speaker_hint,
                    on_tts_chunk_ready=_on_tts_chunk if not skip_playback else None,
                    on_pose_ready=_on_pose_ready if not skip_playback else None,
                    # 配信文脈は起動時1回ロード済み、全ターン同じ値を渡す
                    stream_context=stream_context,
                    # Phase 0.5-B-α: graph._generation_node + BubbleToolCallbackHandler
                    # で Thinking / ToolCalling 反映に使う (= 通常応答経路)。
                    # bg-continuous 以外の backend では status_manager=None で no-op。
                    status_manager=status_manager,
                )
            except Exception as exc:
                logger.error("Pipeline 失敗: %s", exc)
                # 最後の砦: 無音でターンを消さず、キャラの定型句を話す (帯は pipeline_error)。
                # graph の中で受けきれなかった失敗 (ツール無効時の単一ノードの例外、routing の失敗など) がここへ来る。
                degradation.record_failure("pipeline_error", status=degradation.http_status_of(exc))
                spoken = _queue_degraded_line(
                    speaker_hint, _on_tts_chunk if _playback_queue is not None else None,
                )
                _filler_stop.set()
                if _filler_thread is not None:
                    _filler_thread.join(timeout=0.5)
                # 復旧の声が片づく前に終わりの印を入れると、鳴らないまま「鳴らした」になる
                recovered = _recovery is not None and _recovery.wait_queued()
                # 答えを待つ間の知らせも同じ。まだ列に入っていなければ言わない
                told = _waiting is not None and _waiting.close()
                if _playback_queue is not None:
                    _playback_queue.put(None)
                if _playback_thread is not None:
                    # 定型句、復旧の声、知らせのどれかを渡したときは、鳴り終わって done の吹き出しを出すまで待つ (次のターンの音と重ねない)。
                    # 上限を置くのは、再生の装置が詰まってもループを止めないため。
                    _playback_thread.join(timeout=30 if spoken or recovered or told else 5)
                voice_paths.end_voices()
                # Pipeline 例外時の bubble 閉じは V2 の 30 秒安全弁に委ねる
                # (speaker_hint が不確定なケースもあり、補填 done は見送り。定型句を鳴らしたときは再生の後始末が done を出す)
                # bg-continuous: routing_paused を解除して dispatcher を IDLE に戻す。
                # これがないと次ターンの wait_for_next_event が永続的に blocking する。
                # ログ強化 L-4: 失敗 path でも speaker_hint があれば slug context として渡す
                _bg_cleanup_pipeline(completed_slug=speaker_hint)
                continue
            degradation.record_ok("pipeline_error")

            # LLM 応答を表示 + ログ記録
            llm_ev = next((ev for ev in result.events if ev["type"] == "llm.final"), None)
            if llm_ev:
                _resp = llm_ev["payload"]["text"]
                logger.info("LLM 応答 [%s]: %s", result.speaker, _resp)
                print(f"[{result.speaker}] {_resp}")

            # ─── 5. TTS 再生完了待機 ────────────────────────────
            # ask_character の協働応答 TTS バックグラウンド合成完了を待つ。
            # これがないと、caller の最終応答 TTS が完了した直後に sentinel が
            # 投げられて、target の chunks がまだ playback queue に投入される前に
            # playback worker が break し、target の発話が途中で切れる
            # (例: 「ちさめ chunk1 だけ再生されて chunks 2-5 が再生されない」)。
            try:
                from .mcp_servers.ask_character import wait_bg_tts_complete
                wait_bg_tts_complete(session_id_root)
            except Exception as exc:
                logger.warning("wait_bg_tts_complete 失敗 (続行): %s", exc)

            if _recovery is not None:
                _recovery.wait_queued()  # 終わりの印を先に入れると、復旧の声が鳴らないまま「鳴らした」になる
            told = _waiting is not None and _waiting.close()
            if _playback_thread is not None:
                _wait_until_played(_playback_queue, _playback_thread)
            # 不調について話した声も、ここまでに鳴り終わった。残していた帯は、直っていれば消える (「戻りました」より前)。
            voice_paths.end_voices()
            # WHY 一切れも無ければ持ち越す: 一切れずつ渡さない TTS の本編は、終わりの印の後に鳴る。その前に並んでしまう。
            if _playback_thread is not None and (_chunk_count[0] > 0 or told):
                _play_recoveries_after_turn(
                    _playback_queue, _playback_thread, _voices_heard, sender=speaker_hint != voice_notices.OCTAMAID,
                    output_dir=_get_tts_mode()[4], status_manager=status_manager,
                )
            if _playback_queue is not None:
                _playback_queue.put(None)
            if _playback_thread is not None:
                _playback_thread.join()

            # ストリーミング未使用時のフォールバック再生（voicevox / edge_tts 等）
            # WHY told を見る: 答えを待つ間の知らせは _chunk_count に数えない。その知らせだけで終わったターンの tts.done は
            # 知らせの声を指すので、見ないと同じ知らせが 2 回鳴る。
            if _chunk_count[0] == 0 and not skip_playback and not told:
                # フィラースレッドの完了を待つ（sounddevice 競合防止）
                if _filler_thread is not None and _filler_thread.is_alive():
                    _hush_filler()
                    time.sleep(0.5)

                tts_ev = next((ev for ev in result.events if ev["type"] == "tts.done"), None)
                if tts_ev:
                    audio_url = tts_ev["payload"].get("audio_url", "")
                    fallback_text = tts_ev["payload"].get("text", "")
                    if audio_url:
                        # 非ストリーミング fallback: 再生直前に speaking publish
                        # → 再生 → 5 秒後に done publish
                        _publish_bubble_safe(result.speaker, "speaking", fallback_text)
                        with voice_notices.sounding(result.speaker):
                            play_audio_file(audio_url)
                        time.sleep(5.0)
                        _publish_bubble_safe(result.speaker, "done", "")
            elif skip_playback:
                # skip_playback=True: worker が走らないので done を直接 publish
                # (pipeline は done を発行しなくなったため)
                _publish_bubble_safe(result.speaker, "done", "")

            # bg-continuous: pipeline 成功 path の終端。
            # routing_paused 解除 + dispatcher 状態を IDLE に戻す + 期限切れ event を破棄。
            # queue に残っている event があれば次の wait_for_next_event で取り出される。
            # ログ強化 L-4: result.speaker を slug context として渡す (= 完了応答の識別)
            _bg_cleanup_pipeline(completed_slug=result.speaker)

            turn += 1

    except KeyboardInterrupt:
        print("\n終了します。")
    finally:
        # ターンごとに入れ直しているが、最後のターンの分は残る。止まった再生の列につながった物を、後で使わせない。
        voice_notices.waiting_notice.set(None)
        voice_notices.wait_until_played.set(None)
        voice_paths.stop_watch()
        if listener is not None:
            listener.cleanup()


# ─── CLI エントリポイント ────────────────────────────────────────

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="A.I.byss Lab Lounge — ウェイクワード連続ループ",
    )
    parser.add_argument(
        "--max-turns",
        type=int,
        default=None,
        metavar="N",
        help="最大ターン数 (省略時は無制限)",
    )
    parser.add_argument(
        "--record-seconds",
        type=float,
        default=None,
        metavar="N",
        help="録音秒数 (デフォルト 5)",
    )
    parser.add_argument(
        "--no-play",
        action="store_true",
        help="TTS 再生をスキップする",
    )
    parser.add_argument(
        "--wake-timeout",
        type=float,
        default=None,
        metavar="N",
        help="ウェイクワード待機タイムアウト秒数 (デフォルト 30)",
    )
    parser.add_argument(
        "--device",
        default=None,
        metavar="IDX_OR_NAME",
        help="オーディオデバイスのインデックスまたは名前",
    )
    parser.add_argument(
        "--tmp-dir",
        default=None,
        metavar="DIR",
        help="録音一時ファイルの保存先",
    )
    parser.add_argument(
        "--wake-backend",
        choices=["porcupine", "speech", "sherpa", "continuous", "bg-continuous", "keyboard"],
        default=None,
        metavar="BACKEND",
        help=(
            "ウェイクワードバックエンド: porcupine / speech / sherpa / continuous / "
            "bg-continuous (応答中も録音継続) / keyboard (省略時は自動選択)"
        ),
    )
    parser.add_argument(
        "--stt-provider",
        choices=["openai", "faster-whisper"],
        default=None,
        metavar="PROVIDER",
        help="STT プロバイダ: openai (デフォルト) / faster-whisper (ローカル)",
    )
    parser.add_argument(
        "--inject-invalid-key",
        choices=["openai", "anthropic", "google"],
        default=None,
        metavar="PROVIDER",
        help=(
            "故障注入 (配信前の確かめ用): 指定した提供元の API キーを、このプロセスの中だけ無効な値に差し替える。"
            "dev のプロファイルと dev のストリームのときだけ受け付け、本番の環境では起動せずに終了コード 2 で止まる。"
            "選択肢: openai / anthropic / google"
        ),
    )
    args = parser.parse_args(argv)

    if args.inject_invalid_key:
        # 故障注入 (fault_injection.py)。LLM の呼び出しが始まる前 (run_loop の前) に差し替える。
        # 本番の環境なら何も差し替えず、引数の誤りと同じ終了コード 2 で止める。
        from .fault_injection import FaultInjectionRefused, inject_invalid_key

        try:
            inject_invalid_key(args.inject_invalid_key)
        except FaultInjectionRefused as exc:
            parser.error(str(exc))

    record_seconds = args.record_seconds or float(
        os.environ.get("L2_RECORD_SECONDS", "5")
    )
    skip_playback = args.no_play or os.environ.get("L2_NO_PLAY", "false").lower() in (
        "true", "1", "yes"
    )
    wake_timeout = args.wake_timeout or float(
        os.environ.get("L2_WAKE_TIMEOUT", "30")
    )

    device: int | str | None = None
    raw_device = args.device or os.environ.get("L2_AUDIO_DEVICE")
    if raw_device is not None:
        device = int(raw_device) if raw_device.lstrip("-").isdigit() else raw_device

    # 配信中、L2 の窓はいつもゲームの後ろにある。後ろでも、文字起こしを遅くしない
    told = qos.keep_full_speed()
    if told:
        logger.info("後ろの窓でも遅くしないように、Windows へ伝えました")
    elif told is False:
        logger.warning("Windows に「後ろの窓でも遅くしない」と伝えられませんでした。ゲームの後ろでは、文字起こしが遅くなることがあります")

    run_loop(
        max_turns=args.max_turns,
        record_seconds=record_seconds,
        skip_playback=skip_playback,
        wake_timeout=wake_timeout,
        audio_device=device,
        tmp_dir=args.tmp_dir or os.environ.get("L2_TMP_DIR"),
        wake_backend=args.wake_backend or os.environ.get("L2_WAKE_BACKEND"),
        stt_provider=args.stt_provider or os.environ.get("L2_STT_PROVIDER", "openai"),
    )


if __name__ == "__main__":
    main()
