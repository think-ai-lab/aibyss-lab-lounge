"""
失敗のターンの契約テスト（Agent もフォールバックも答えられないとき、定型句で会話を続ける）

本物の LangChain と SDK を偽の LLM サーバへ向け、run_pipeline を 1 ターン流す。課金切れや無効な鍵のように
Agent とフォールバックが同じ理由で続けて失敗しても、例外でターンを消さず（以前は run_loop の「Pipeline 失敗」で
無音のまま消えた）、キャラの定型句を llm.final と tts.done に載せて、再生キューへ 1 チャンク渡すことを確かめる。

定型句の WAV はテストの中の置き場所に作る（手元の data/filler_cache は見ない）。合成は呼ばない。
"""

from __future__ import annotations

import wave
from pathlib import Path

import pytest

from lab_lounge import degradation
from lab_lounge.characters import get_character
from lab_lounge.filler import load_filler_phrases
from lab_lounge.pipeline import run_pipeline

_COMMON = dict(stream_id="s-1", session_id="sess-degraded", trace_id="trace-degraded")


def _write_wav(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(b"\x00\x00" * 2400)


@pytest.fixture
def degraded_turn(agent_env, monkeypatch, tmp_path):
    """本物の LLM と TTS の道 (L2_USE_REAL_*) で、定型句の WAV を置いた状態にする。"""
    monkeypatch.setenv("L2_USE_REAL_LLM", "true")
    monkeypatch.setenv("L2_USE_REAL_TTS", "true")
    monkeypatch.setenv("L2_TTS_OUTPUT_DIR", str(tmp_path / "audio"))
    monkeypatch.setattr("lab_lounge.filler._FILLER_CACHE_DIR", tmp_path / "cache")
    for slug in ("mimi", "sakura", "chisame"):
        for idx in range(3):
            _write_wav(tmp_path / "cache" / slug / f"degraded_{idx:02d}.wav")
    return agent_env


def _event(result, type_: str) -> dict:
    (event,) = [e for e in result.events if e["type"] == type_]
    return event


@pytest.mark.parametrize("slug, provider", [("mimi", "openai"), ("sakura", "anthropic"), ("chisame", "google")])
def test_invalid_key_turn_speaks_the_degraded_line(degraded_turn, monkeypatch, slug, provider):
    """無効な鍵 (401) で Agent もフォールバックも失敗しても、そのキャラの定型句で 1 ターンを終える。"""
    degraded_turn.llm.scene(provider, "http_error", status=401, message="fake invalid key")
    chunks: list[tuple] = []

    result = run_pipeline(
        "こんにちは", speaker_hint=slug,
        on_tts_chunk_ready=lambda url, text, is_last, character: chunks.append((url, text, is_last, character)),
        **_COMMON,
    )

    lines = [p.text for p in load_filler_phrases(slug).degraded]
    llm_final = _event(result, "llm.final")
    assert llm_final["payload"]["answer_mode"] == "degraded"
    assert llm_final["payload"]["text"] in lines
    assert _event(result, "tts.done")["payload"]["text"] == llm_final["payload"]["text"]
    ((url, text, is_last, character),) = chunks
    assert (text, is_last, character) == (llm_final["payload"]["text"], True, slug)
    assert url.startswith("file:///") and "degraded_" in url
    assert degradation.snapshot()["agent_fallback"]["status"] == 401


def test_degraded_turn_sends_the_band_once(degraded_turn):
    """帯 (system.degraded) は始まりの 1 回だけ。payload は 4 項目で、例外の文面は入らない。"""
    sent: list[dict] = []
    degradation.configure(lambda _event_type, payload: sent.append(payload))
    degraded_turn.llm.scene("openai", "http_error", status=401, message="fake invalid key")

    run_pipeline("こんにちは", speaker_hint="mimi", **_COMMON)

    assert sent == [{"kind": "agent_fallback", "count": 1, "model": get_character("mimi").llm_model, "status": 401}]
