"""
OpenAI の、文を作らせる以外の 2 つの呼び出し（埋め込み、書き起こし）の契約テスト

ほかのテストは、どちらの関数も差し替えて使う。本物の SDK を通すのは、ここだけ。
    - 埋め込み（retriever._embed）: 記憶を検索するたびに、発話を 1 回送る
    - 書き起こし（stt._call_openai_whisper）: GPU の無い環境で使う STT。音のファイルを multipart で送る
"""

from __future__ import annotations

import openai

from lab_lounge.llm import open_openai
from lab_lounge.retriever import _embed
from lab_lounge.stt import _call_openai_whisper


def test_embed_sends_the_text_and_reads_the_vector(fake_llm):
    """発話をそのまま送り、base64 で返る数の並びを、float の list に戻す。"""
    fake_llm.scene("openai", "embedding", vector=(0.5, -1.0, 0.25))

    assert _embed("深海の話") == [0.5, -1.0, 0.25]

    (request,) = fake_llm.requests_for("openai")
    assert request.route == "/v1/embeddings"
    assert request.body == {"input": "深海の話", "model": "text-embedding-3-small", "encoding_format": "base64"}


def test_whisper_uploads_the_file_and_reads_the_text(fake_llm, tmp_path):
    """音のファイルを名前ごと送り、文と、言語と、長さ（ミリ秒）を読む。"""
    audio = tmp_path / "turn.wav"
    audio.write_bytes(b"RIFF0000WAVE")
    fake_llm.scene("openai", "transcription", text="ミミ様、こんにちは")

    result = _call_openai_whisper(str(audio), lang="ja", prompt="ミミ様、ちさめさん")

    assert (result.text, result.lang, result.duration_ms, result.words) == ("ミミ様、こんにちは", "japanese", 1500, None)
    (request,) = fake_llm.requests_for("openai")
    assert request.route == "/v1/audio/transcriptions"
    assert request.body == {
        "model": "whisper-1",
        "language": "ja",
        "prompt": "ミミ様、ちさめさん",
        "response_format": "verbose_json",
        "file": {"filename": "turn.wav", "bytes": 12},
    }


def test_open_openai_keeps_the_sdk_defaults():
    """時間切れや再試行の回数を渡さなければ、SDK の既定のまま。HTTP クライアントを渡したことでは変わらない。"""
    with openai.OpenAI(api_key="dummy") as plain, open_openai(api_key="dummy") as ours:
        assert (ours.timeout, ours.max_retries) == (plain.timeout, plain.max_retries)
