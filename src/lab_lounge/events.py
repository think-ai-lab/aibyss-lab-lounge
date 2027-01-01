"""
events.py — Event Envelope ビルダー + スキーマ検証

責務:
  - Event Envelope (v0.1) を組み立てる
  - publish 前に event-envelope-0.1.schema.json で検証する
  - stream_idx は C2 の専権フィールドのため、絶対に含めない (Guardrail G-1)

【スキーマ解決順序】
  1. 環境変数 AIBYSS_SCHEMA_PATH が指定されていればそれを使う
  2. 兄弟ディレクトリ aibyss-workspace/specs/ を自動探索する
  どちらも見つからなければ RuntimeError を送出する

【trace_id 注意】
  v0.1 では UUIDv4 を仮使用。将来 W3C Trace Context に揃える予定 (Guardrail G-7)。
"""

import json
import os
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any
from uuid import uuid4

import jsonschema
import jsonschema.protocols

from .degradation import KINDS as _DEGRADED_KINDS
from .degradation import clean_model, clean_status


# ---------------------------------------------------------------------------
# スキーマ管理
# ---------------------------------------------------------------------------

def _load_schema() -> dict:
    """スキーマ JSON を読み込んで返す。"""
    env_path = os.environ.get("AIBYSS_SCHEMA_PATH", "")
    if env_path:
        p = Path(env_path)
        if p.is_file():
            return json.loads(p.read_text(encoding="utf-8"))
        raise RuntimeError(f"AIBYSS_SCHEMA_PATH が指定されていますが見つかりません: {env_path}")

    # 兄弟ディレクトリ自動探索 (src/lab_lounge/ から 5 階層上まで遡る)
    here = Path(__file__).resolve().parent
    for ancestor in [here, *here.parents[:5]]:
        candidate = ancestor.parent / "aibyss-workspace" / "specs" / "event-envelope-0.1.schema.json"
        if candidate.is_file():
            return json.loads(candidate.read_text(encoding="utf-8"))

    raise RuntimeError(
        "event-envelope-0.1.schema.json が見つかりません。"
        "AIBYSS_SCHEMA_PATH を設定するか、aibyss-workspace を兄弟ディレクトリに配置してください。"
    )


@lru_cache(maxsize=1)
def _get_validator() -> jsonschema.protocols.Validator:
    schema = _load_schema()
    cls = jsonschema.validators.validator_for(schema)
    cls.check_schema(schema)
    return cls(schema)


def _reset_validator_cache() -> None:
    """テスト用: キャッシュをクリアする。"""
    _get_validator.cache_clear()


# ---------------------------------------------------------------------------
# 共通ヘルパー
# ---------------------------------------------------------------------------

def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.") + \
           f"{datetime.now(timezone.utc).microsecond // 1000:03d}Z"


def _new_uuid() -> str:
    return str(uuid4())


# ---------------------------------------------------------------------------
# 検証
# ---------------------------------------------------------------------------

def validate_event(event: dict) -> None:
    """スキーマ検証。違反があれば jsonschema.ValidationError を送出。"""
    _get_validator().validate(event)


# ---------------------------------------------------------------------------
# イベントビルダー
# ---------------------------------------------------------------------------

def build_utterance_final(
    *,
    text: str,
    stream_id: str,
    session_id: str,
    trace_id: str,
    seq: int = 0,
    lang: str = "ja-JP",
    confidence: float = 0.95,
    duration_ms: int = 0,
    words: list | None = None,
) -> dict[str, Any]:
    """utterance.final イベントを組み立てて検証する。

    Args:
        lang:        音声認識言語コード (デフォルト: "ja-JP")
        confidence:  書き起こし信頼度 (デフォルト: 0.95)
        duration_ms: 音声ファイルの時間長 [ms] (デフォルト: 0)
        words:       単語タイムスタンプ (optional)
                     [{"word": str, "start": float, "end": float}, ...]
    """
    payload: dict[str, Any] = {
        "text": text,
        "lang": lang,
        "confidence": confidence,
        "duration_ms": duration_ms,
    }
    if words is not None:
        payload["words"] = words

    event: dict[str, Any] = {
        "ver": "0.1",
        "event_id": _new_uuid(),
        "ts": _now_iso(),
        "stream_id": stream_id,
        "session_id": session_id,
        "trace_id": trace_id,
        "type": "utterance.final",
        "source": "lab-lounge",
        "seq": seq,
        "payload": payload,
    }
    validate_event(event)
    return event


def build_llm_final(
    *,
    text: str,
    stream_id: str,
    session_id: str,
    trace_id: str,
    links: list[str],
    seq: int = 1,
    model: str = "dummy-1.0",
    input_tokens: int = 0,
    output_tokens: int = 0,
    latency_ms: int = 0,
    finish_reason: str = "stop",
    rag_used: bool = False,
    answer_mode: str = "fallback",
    retrieval_latency_ms: int = 0,
    retrieved_doc_count: int = 0,
    retrieved_doc_ids: list[str] | None = None,
    character: str | None = None,
) -> dict[str, Any]:
    """llm.final イベントを組み立てて検証する。

    Args:
        character: 応答キャラクター slug (mimi/chisame/sakura/octamaid/ruka 等)。
                   ログ強化 L-2 (Phase 0.5-A 後) で payload に追加。受信側 V2 や
                   bus.publish ログで「どのキャラの llm.final か」を直接読めるよう
                   にする。None 時は payload に含めない (受信側 default 解釈、後方
                   互換)。schema は payload 内に追加制約なしのため変更不要。
    """
    payload: dict[str, Any] = {
        "text": text,
        "model": model,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "latency_ms": latency_ms,
        "finish_reason": finish_reason,
        "rag_used": rag_used,
        "answer_mode": answer_mode,
        "retrieval_latency_ms": retrieval_latency_ms,
        "retrieved_doc_count": retrieved_doc_count,
        "retrieved_doc_ids": retrieved_doc_ids if retrieved_doc_ids is not None else [],
    }
    # character はオプション。None 時は payload に含めない (後方互換)。
    if character is not None:
        payload["character"] = character
    event: dict[str, Any] = {
        "ver": "0.1",
        "event_id": _new_uuid(),
        "ts": _now_iso(),
        "stream_id": stream_id,
        "session_id": session_id,
        "trace_id": trace_id,
        "type": "llm.final",
        "source": "lab-lounge",
        "seq": seq,
        "links": links,
        "payload": payload,
    }
    validate_event(event)
    return event


def build_tts_done(
    *,
    text: str,
    stream_id: str,
    session_id: str,
    trace_id: str,
    links: list[str],
    seq: int = 2,
    audio_url: str = "file://dummy/audio.opus",
    chunk_audio_urls: list[str] | None = None,
    duration_ms: int = 3000,
    voice: str = "dummy-voice",
    format: str = "opus",
    sample_rate: int = 24000,
    speaker: str = "dummy",
    character: str | None = None,
) -> dict[str, Any]:
    """tts.done イベントを組み立てて検証する。

    Args:
        speaker:   音声合成エンジンの voice/narrator (e.g., "Haruno Sora", キャラ slug
                   と同等の場合もある)。既存フィールド、後方互換維持。
        character: aibyss キャラ slug (mimi/chisame/sakura/octamaid/ruka 等)。
                   ログ強化 L-2 (Phase 0.5-A 後) で payload に追加。speaker と概念が
                   異なるケース (= voicepeak narrator がキャラ slug と異なる将来の
                   構成) に備えて独立フィールドとして持つ。None 時は payload に
                   含めない (受信側 default 解釈、後方互換)。schema は payload 内に
                   追加制約なしのため変更不要。
    """
    payload: dict[str, Any] = {
        "text": text,
        "audio_url": audio_url,
        "duration_ms": duration_ms,
        "voice": voice,
        "format": format,
        "sample_rate": sample_rate,
        "speaker": speaker,
    }
    if chunk_audio_urls:
        payload["chunk_audio_urls"] = chunk_audio_urls
    # character はオプション。None 時は payload に含めない (後方互換)。
    if character is not None:
        payload["character"] = character
    event: dict[str, Any] = {
        "ver": "0.1",
        "event_id": _new_uuid(),
        "ts": _now_iso(),
        "stream_id": stream_id,
        "session_id": session_id,
        "trace_id": trace_id,
        "type": "tts.done",
        "source": "lab-lounge",
        "seq": seq,
        "links": links,
        "payload": payload,
    }
    validate_event(event)
    return event


def build_bubble_update(
    *,
    character: str,
    step: str,
    text: str,
    stream_id: str,
    session_id: str,
    trace_id: str,
    links: list[str] | None = None,
    ttl_ms: int | None = None,
    category: str | None = None,
) -> dict[str, Any]:
    """
    bubble.update イベントを組み立てて検証する。

    パイプライン実行中の進捗を視聴者に伝えるイベント。
    キャラ口調の短い一言を OBS 吹き出しに表示する。

    Args:
        character: キャラクター slug (e.g., "mimi")
        step:      進捗ステップ。次のいずれかを想定:
                     - 通常応答: "searching" / "thinking" / "answering" / "done"
                     - Phase 0.5 (挙手): "handraise" / "denied" / "lapsed" / "cancelled"
                   (events.py は文字列の中身に介入しない。受信側 V2 が解釈する)
        text:      表示テキスト（キャラクター口調の固定文字列）
        ttl_ms:    表示後の自動消去ミリ秒数。None なら受信側で next step まで保持。
                   Phase 0.5 では denied/lapsed=2000ms を想定し、handraise 自体は
                   None (承認/却下/lapse まで保持) で発行する。
                   payload 内に追加するため event-envelope-0.1 の schema 変更は不要。
        category:  V2 HUD 側で表示エリアを分岐させるための種別フィールド。
                   Phase 0.5-E (= bubble 3 系統分離) で 5 種類に拡張:
                     - "speech_status":   通常応答のステータス遷移 (thinking/searching/
                                          answering/done)、bubble_messages.json の固定
                                          メッセージを表示
                     - "speech_content":  発話内容 (= chunk text、speaking 中のみ更新)、
                                          各 chunk 物理再生時に動的更新
                     - "raisehand":       挙手系 (handraise/denied/lapsed/cancelled)、
                                          approval/denied/timeout まで独立 lifecycle で
                                          他カテゴリの影響を受けない
                     - "speech" (旧):     Phase 0.5-A 8-10 で導入、speech_status/
                                          speech_content の前身。V2 側で speech_status に
                                          mapping (後方互換)
                     - "handraise" (旧):  Phase 0.5-A で導入、raisehand の前身。V2 側で
                                          raisehand に mapping (後方互換)
                   None 時は payload に含めない (= 受信側 default で speech_status 解釈)。
                   step は「進捗状態」、category は「分岐軸」として独立した概念。step 拡張で
                   将来の bubble 種別が増えても category 固定で受信側ロジックを単純に保てる。
                   payload 内に追加するため event-envelope-0.1 の schema 変更は不要。

                   【3 系統分離の経緯】
                   中間実走 4 回目 (= 2026-05-09、logs/runs/run_loop_20260509_190927.log)
                   で raisehand と speech (thinking) が同 ms 内に publish され、HUD で
                   raisehand bubble が thinking で上書きされる現象を観察。bubble エリアを
                   category 別に分離することで、event stream の競合があっても表示は独立に
                   保たれる設計とする。詳細: Phase 0.5-E 実装 plan 参照。
    """
    payload: dict[str, Any] = {
        "character": character,
        "step": step,
        "text": text,
    }
    # ttl_ms / category はオプション。None 時は payload に含めない (受信側 default 挙動を維持)。
    if ttl_ms is not None:
        payload["ttl_ms"] = ttl_ms
    if category is not None:
        payload["category"] = category
    event: dict[str, Any] = {
        "ver": "0.1",
        "event_id": _new_uuid(),
        "ts": _now_iso(),
        "stream_id": stream_id,
        "session_id": session_id,
        "trace_id": trace_id,
        "type": "bubble.update",
        "source": "lab-lounge",
        "payload": payload,
    }
    if links:
        event["links"] = links
    validate_event(event)
    return event


def build_dispatcher_queue_update(
    *,
    queue: list[dict[str, Any]],
    max_size: int,
    ttl_sec: float,
    stream_id: str,
    session_id: str,
    trace_id: str,
    state: str = "idle",
) -> dict[str, Any]:
    """
    dispatcher.queue.update イベントを組み立てて検証する。

    Block 0 (録音常時化) で導入。Dispatcher の wake_event_queue が変化したとき
    (add / dequeue / evict) に発行され、HUD のデバッグ dashboard で「現在
    スタックしている応答」を可視化するためのイベント。

    配信画面には出さない想定（運用デバッグ用途）。Phase 0.5 では同じパターンで
    ``dispatcher.handraise.update`` を兄弟イベントとして追加できる。

    Args:
        queue:    queue 内の各 event を表す dict のリスト。各要素は
                  ``{"character_slug": str, "keyword": str | None,
                     "transcript": str | None, "age_sec": float}`` を含む想定
                  （events.py は中身に介入せず、payload にそのまま載せる）
        max_size: queue の最大保持件数 (Dispatcher.DRAIN_MAX_EVENTS と一致)
        ttl_sec:  期限切れ閾値秒数 (Dispatcher.DRAIN_MAX_AGE_SEC と一致)
        state:    Dispatcher の現在状態 ("idle" / "responding" / "handraising")
    """
    event: dict[str, Any] = {
        "ver": "0.1",
        "event_id": _new_uuid(),
        "ts": _now_iso(),
        "stream_id": stream_id,
        "session_id": session_id,
        "trace_id": trace_id,
        "type": "dispatcher.queue.update",
        "source": "lab-lounge",
        "payload": {
            "queue": queue,
            "max_size": max_size,
            "ttl_sec": ttl_sec,
            "state": state,
        },
    }
    validate_event(event)
    return event


def build_dispatcher_handraise_update(
    *,
    handraise_states: list[dict[str, Any]],
    cooldowns: dict[str, dict[str, Any]],
    stream_id: str,
    session_id: str,
    trace_id: str,
) -> dict[str, Any]:
    """
    dispatcher.handraise.update イベントを組み立てて検証する。

    Phase 0.5 (挙手システム) で導入。Dispatcher の挙手中キャラ状態 + 連続却下
    cooldown 状態が変化したとき (start / approval / denial / lapse) に発行され、
    HUD のデバッグ dashboard で「現在挙手中のキャラ」「連続却下回数」を可視化する。
    配信画面には出さない想定 (運用デバッグ用途)。Phase 0.5-B で V2 側 UI が
    本イベントを購読して可視化する予定。

    `dispatcher.queue.update` (Block 0 で導入) の兄弟イベント。両者は別々の payload
    を持つが、HUD 側は同じ「dispatcher の内部状態スナップショット」として扱う。

    Args:
        handraise_states: 挙手中キャラ各々の dict のリスト。各要素は次を含む想定:
                            {"target_slug": str,
                             "started_at_age_sec": float,
                             "phrase": str,
                             "se_pending": bool,
                             "utterance_count_since": int,
                             "trace_id": str}
                          (events.py は中身に介入せず、payload にそのまま載せる)
        cooldowns:        slug → cooldown 状態の dict。各値は次を含む想定:
                            {"cooldown_until": float,
                             "consecutive_denials": int,
                             "threshold_multiplier": float}
                          cooldown_until は L2 の time.monotonic() の時刻で、残りの秒数ではない。
                          Phase 0.5-A は threshold_multiplier=1.0 固定で発行する。
    """
    event: dict[str, Any] = {
        "ver": "0.1",
        "event_id": _new_uuid(),
        "ts": _now_iso(),
        "stream_id": stream_id,
        "session_id": session_id,
        "trace_id": trace_id,
        "type": "dispatcher.handraise.update",
        "source": "lab-lounge",
        "payload": {
            "handraise_states": handraise_states,
            "cooldowns": cooldowns,
        },
    }
    validate_event(event)
    return event


def build_character_status_update(
    *,
    character: str,
    status: str,
    stream_id: str,
    session_id: str,
    trace_id: str,
    previous_status: str | None = None,
    metadata: dict[str, Any] | None = None,
    snapshot: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    character.status.update イベントを組み立てて検証する。

    Phase 0.5-B-α で導入。CharacterStatusManager の subscribe callback から発行され、
    HUD dashboard が「全キャラの現在状態」(Ready/Thinking/ToolCalling/Raisehand/Talking)
    を可視化するためのイベント。bubble.update (進捗 step) とは概念的に分離され、
    こちらは「内部状態」を表す (= Ready 状態も明示 publish 可能)。

    Args:
        character:        対象キャラ slug (mimi/chisame/sakura/octamaid/ruka)
        status:           遷移後の状態文字列 (CharacterStatus.value:
                          "ready"/"thinking"/"tool_calling"/"raisehand"/"talking")
        previous_status:  遷移前の状態 (= デバッグ用、HUD で「どこから来たか」可視化)。
                          None 時は payload に含めない (後方互換、初期遷移ケース等)。
        metadata:         status 固有の追加情報。
                          - Talking 時: {"pose": str, "text": str} を含める想定
                            (= ルカ要件: HUD で立ち絵 + 発話全文を表示)
                          - 他 status: 本 phase では None 想定 (将来 Thinking 時の
                            prompt_summary や Raisehand 時の phrase 等を入れる余地)
                          None 時は payload に含めない (受信側 default 挙動を維持)。
        snapshot:         全キャラの状態 dict ({slug: {"status": str, "metadata": dict}})。
                          HUD 起動時 / 同期ズレ修復時に「全状態を一括反映」する目的。
                          毎 publish に含めると payload が肥大化するため、通常は None で
                          差分のみ送る。Phase 0.5-C の観察 2 で「現在状態 snapshot を
                          文脈に渡す」用途も想定。None 時は payload に含めない。

    payload schema:
        {
            "character": str,                     # required
            "status": str,                        # required, CharacterStatus.value
            "previous_status": str (optional),
            "metadata": dict (optional),          # Talking 時の {pose, text} 等
            "snapshot": dict (optional),          # 全キャラ状態の atomic dict
        }

    bubble.update の category や ttl_ms 拡張パターンを踏襲し、event-envelope-0.1
    の schema は変更不要 (payload は open-ended)。
    """
    payload: dict[str, Any] = {
        "character": character,
        "status": status,
    }
    # オプションフィールドは None 時に payload に含めない (= 受信側 default 挙動維持)
    if previous_status is not None:
        payload["previous_status"] = previous_status
    if metadata is not None:
        payload["metadata"] = metadata
    if snapshot is not None:
        payload["snapshot"] = snapshot
    event: dict[str, Any] = {
        "ver": "0.1",
        "event_id": _new_uuid(),
        "ts": _now_iso(),
        "stream_id": stream_id,
        "session_id": session_id,
        "trace_id": trace_id,
        "type": "character.status.update",
        "source": "lab-lounge",
        "payload": payload,
    }
    validate_event(event)
    return event


def build_system_degraded(
    kind: str,
    count: int,
    model: str | None,
    status: int | None,
    *,
    stream_id: str,
    session_id: str,
    trace_id: str,
) -> dict[str, Any]:
    """
    system.degraded イベントを組み立てて検証する。

    LLM / TTS / OBS / Redis の劣化（失敗の連続）を V2 の /status に知らせるイベント。
    degradation.py が送る頻度を決め、run_loop の publisher がこの関数で組んで publish する。
    V2 は種類ごとに最新の状態を持ち、count 0 か 180 秒の更新の無さで帯を消す。声の道の 3 種
    (voice_studio_down、voice_sender_down、voice_studio_missed) だけは、V2 が当たるキャラの状態の吹き出し
    (OBS に映る) にも出す。ほかの種類は /status だけに出し、OBS の吹き出しには出さない。

    Args:
        kind:   劣化の種類（degradation.KINDS の 13 種のどれか）
        count:  連続の回数（0 以上の int）。**0 は回復**
        model:  失敗した呼び出しのモデル ID（声の道の 3 種では、TTS の provider か声のキー）。英数字と ``.-_:/`` だけの 64 字までに整え、合わなければ null
        status: HTTP の status（100〜599 の int）。それ以外は null

    payload は上の 4 項目だけ（例外の本文は入れない。C2 の正史に残るため）::

        {"kind": "router_none", "count": 3, "model": "claude-haiku-4-5", "status": 429}

    Raises:
        ValueError: kind が 13 種のどれでもない、または count が 0 以上の int でない
                    （呼び出し側の誤り。degradation.py は正しい値しか渡さない）
    """
    if kind not in _DEGRADED_KINDS:
        raise ValueError(f"知らない劣化の種類です: {kind!r}")
    if isinstance(count, bool) or not isinstance(count, int) or count < 0:
        raise ValueError(f"count は 0 以上の int にしてください: {count!r}")
    event: dict[str, Any] = {
        "ver": "0.1",
        "event_id": _new_uuid(),
        "ts": _now_iso(),
        "stream_id": stream_id,
        "session_id": session_id,
        "trace_id": trace_id,
        "type": "system.degraded",
        "source": "lab-lounge",
        "payload": {
            "kind": kind,
            "count": count,
            "model": clean_model(model),
            "status": clean_status(status),
        },
    }
    validate_event(event)
    return event


