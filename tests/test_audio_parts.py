"""
音の部品（faster-whisper、av、sherpa-onnx、webrtcvad、soundfile）を、本物のまま少しだけ動かすテスト

ほかのテストは、音の部品を差し替えて使う。そのため、部品どうしの版が合わなくなっても、全部緑のまま、配信の最初の
ひと言で止まりうる。ここでは、モデルもマイクも要らない所だけを、入っている部品で本当に動かす。
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")


def _write_tone(path: Path, *, rate: int, channels: int, seconds: float = 1.0) -> None:
    """440 Hz の音を、L2 が使う soundfile で WAV に書く。"""
    sf = pytest.importorskip("soundfile")
    times = np.arange(int(rate * seconds)) / rate
    tone = (0.3 * np.sin(2 * np.pi * 440 * times)).astype(np.float32)
    sf.write(str(path), np.stack([tone] * channels, axis=1), rate, subtype="PCM_16")


@pytest.mark.parametrize("rate, channels", [(16000, 1), (48000, 2)], ids=["マイクの録音と同じ形", "48 kHz のステレオ"])
def test_faster_whisper_can_open_a_wav(tmp_path, rate, channels):
    """faster-whisper が、音のファイルを開いて 16 kHz の 1 本の音に直せる。

    WHY: ファイルを開くのは av で、faster-whisper は av の版の上限を書いていない。av が開き方の設定を 1 つ消したとき
    （19）、書き起こしが毎回 TypeError になった。モデルを読む前に通る所なので、ここだけなら GPU もモデルも要らない。
    """
    audio = pytest.importorskip("faster_whisper.audio")
    path = tmp_path / "turn.wav"
    _write_tone(path, rate=rate, channels=channels)

    sound = audio.decode_audio(str(path), sampling_rate=16000)

    assert sound.dtype == np.float32 and sound.ndim == 1
    assert abs(len(sound) - 16000) <= 200  # 1 秒ぶん（変換の端で、少し伸び縮みする）
    assert 0.25 < float(np.abs(sound).max()) < 0.35


def test_sherpa_onnx_finds_a_matching_onnxruntime():
    """sherpa-onnx が、自分に合う onnxruntime をつかんでいる。

    WHY: 古い sherpa-onnx の Windows 用の wheel は onnxruntime.dll を同梱していなくて、Windows に付いてくる古い版を
    つかんだ。import は通り、待ち受けを組み立てた所で、例外も出さずにプロセスごと落ちた。
    WHY 別のプロセス: 警告は、Python を通らずに画面へ直接書かれる。落ちても、ほかのテストを巻き込まない。
    """
    pytest.importorskip("sherpa_onnx")

    result = subprocess.run(
        [sys.executable, "-c", "import sherpa_onnx"], capture_output=True, stdin=subprocess.DEVNULL, timeout=60,
    )

    output = (result.stdout + result.stderr).decode("utf-8", "replace")
    assert result.returncode == 0, output
    assert "API version" not in output


def test_webrtcvad_tells_a_buzz_from_silence():
    """webrtcvad が、L2 の組み立て方で動く。無音は発話にせず、声の高さのうなり（150 Hz）は発話にする。"""
    pytest.importorskip("webrtcvad")
    from lab_lounge.wake_word import _create_vad_checker

    is_speech, frame_samples, _ = _create_vad_checker("webrtc", 0.01)
    times = np.arange(frame_samples) / 16000
    buzz = (0.3 * 32767 * np.sign(np.sin(2 * np.pi * 150 * times))).astype(np.int16)

    assert [is_speech(np.zeros(frame_samples, dtype=np.int16)) for _ in range(5)] == [False] * 5
    assert [is_speech(buzz) for _ in range(5)] == [True] * 5
