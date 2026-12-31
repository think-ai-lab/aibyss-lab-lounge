"""
OpenAI の、文を作らせる以外の 2 つの呼び出し（埋め込み、書き起こし）の契約テスト

ほかのテストは、どちらの関数も差し替えて使う。本物の SDK を通すのは、ここだけ。
    - 埋め込み（retriever._embed）: 記憶を検索するたびに、発話を 1 回送る
    - 書き起こし（stt._call_openai_transcription）: GPU の無い環境で使う STT。音のファイルを multipart で送る
"""

from __future__ import annotations

import wave

import openai

from lab_lounge.llm import open_openai
from lab_lounge.retriever import _embed
from lab_lounge.stt import _call_openai_transcription


def test_embed_sends_the_text_and_reads_the_vector(fake_llm):
    """発話をそのまま送り、base64 で返る数の並びを、float の list に戻す。"""
    fake_llm.scene("openai", "embedding", vector=(0.5, -1.0, 0.25))

    assert _embed("深海の話") == [0.5, -1.0, 0.25]

    (request,) = fake_llm.requests_for("openai")
    assert request.route == "/v1/embeddings"
    assert request.body == {"input": "深海の話", "model": "text-embedding-3-small", "encoding_format": "base64"}


def test_transcription_uploads_the_file_and_reads_the_text(fake_llm, tmp_path):
    """音のファイルを名前ごと送り、文を読む。言語は渡したもの、長さ（ミリ秒）は音のファイルから取る。

    WHY 欄の名前まで見る: gpt-transcribe は、前のモデルの language と verbose_json を受け付けない。
    """
    audio = tmp_path / "turn.wav"
    with wave.open(str(audio), "wb") as file:
        file.setparams((1, 2, 16000, 0, "NONE", ""))
        file.writeframes(b"\0\0" * 24000)
    fake_llm.scene("openai", "transcription", text="ミミ様、こんにちは")

    result = _call_openai_transcription(str(audio), lang="ja", prompt="ミミ様、ちさめさん")

    assert (result.text, result.lang, result.duration_ms, result.words) == ("ミミ様、こんにちは", "ja", 1500, None)
    (request,) = fake_llm.requests_for("openai")
    assert request.route == "/v1/audio/transcriptions"
    assert request.body == {
        "model": "gpt-transcribe",
        "languages[]": "ja",
        "prompt": "ミミ様、ちさめさん",
        "response_format": "json",
        "file": {"filename": "turn.wav", "bytes": audio.stat().st_size},
    }


def test_transcription_falls_back_to_the_billed_seconds(fake_llm, tmp_path):
    """長さを読めないファイルでは、返事にある長さ（1 秒きざみ）を使う。"""
    audio = tmp_path / "voice.mp3"
    audio.write_bytes(b"not really an mp3")
    fake_llm.scene("openai", "transcription")

    assert _call_openai_transcription(str(audio), lang="ja").duration_ms == 2000


def test_open_openai_keeps_the_sdk_defaults():
    """時間切れや再試行の回数を渡さなければ、SDK の既定のまま。HTTP クライアントを渡したことでは変わらない。"""
    with openai.OpenAI(api_key="dummy") as plain, open_openai(api_key="dummy") as ours:
        assert (ours.timeout, ours.max_retries) == (plain.timeout, plain.max_retries)
