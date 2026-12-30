"""
audio_out.py — irodori の本体が返した音を、HTTP で返す WAV にするまでの部品

どの版 (engine_v5.py / engine_vd.py) からも使う。torch や irodori の本体を import しないので、
GPU の無い環境でもテストできる。
"""

from __future__ import annotations

import io

# 最後に離れて付いた短い音 (drop_trailing_blip) の決まり。秒。
_BLIP_MAX_SEC = 0.1      # これより短い音だけを落とす。ふつうの速さの 1 拍 (0.12 秒ほど) より短い
_BLIP_MIN_GAP_SEC = 0.3  # 前の声から、これ以上あいているときだけ落とす
_KEEP_TAIL_SEC = 0.3     # 落としたあと、前の声の後ろに残す無音

# 小さい所を持ち上げるとき (lift_quiet_parts) の決まり
_LIFT_PEAK = 0.5         # 持ち上げたあとの、いちばん大きい所の上限。1.0 を超えると音が割れる
_LIFT_STEP_SEC = 0.005   # 倍率を決める細かさ。秒
_LIFT_SPREAD = 4         # 倍率の変わり目を、前後のこまにならす幅。急に変えると音が濁る


def to_numpy(audio):
    """本体が返した torch のテンソル (チャンネル数, サンプル数) を、WAV に書ける numpy 配列へ直す。

    モノラルは (サンプル数,)、それ以外は (サンプル数, チャンネル数) になる。
    """
    audio = audio.detach().cpu().float()
    if audio.ndim == 2 and audio.shape[0] == 1:
        return audio.squeeze(0).numpy()
    if audio.ndim == 2:
        return audio.T.numpy()
    return audio.numpy()


def wav_bytes(audio, sample_rate: int) -> bytes:
    """numpy 配列を PCM16 の WAV のバイト列へ変換する。

    WHY PCM16: L2 側 (tts.py) は VOICEVOX と同じく標準ライブラリの `wave` で長さを読む。`wave` は
         浮動小数の WAV を扱えないので、PCM16 で返して読み方をそろえる。
    """
    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, audio, int(sample_rate), format="WAV", subtype="PCM_16")
    return buf.getvalue()


def lift_quiet_parts(audio, sample_rate: int, lift_db: float):
    """小さい所を lift_db (dB) だけ大きくし、大きい所は上限 (_LIFT_PEAK) までに抑える。

    WHY: v5 のささやきは、「サ」「シ」の息の音だけが大きく、ほかの所はそれより 20 dB ほど小さい (作った文で計測)。
         そのまま流すと、言葉がゲームの音や BGM に埋もれる。全体を同じだけ大きくすると、先に「サ」の音が割れる。

    Args:
        audio:       (サンプル数,) か (サンプル数, チャンネル数) の numpy 配列
        sample_rate: 1 秒あたりのサンプル数
        lift_db:     持ち上げる量。6 で約 2 倍、12 で約 4 倍。0 以下なら、受け取った配列をそのまま返す
    """
    import numpy as np

    if lift_db <= 0 or len(audio) == 0:
        return audio
    size = np.abs(audio) if audio.ndim == 1 else np.abs(audio).max(axis=1)
    hop = max(1, int(sample_rate * _LIFT_STEP_SEC))
    peaks = np.maximum.reduceat(size, np.arange(0, len(size), hop))  # こまごとの、いちばん大きい所
    gains = np.minimum(10 ** (lift_db / 20), _LIFT_PEAK / np.maximum(peaks, 1e-9))
    # 前後のこまの、いちばん小さい倍率を取ってから、平均でならす。取る幅を、ならす幅より 1 こま広くしてあるので、
    # ならしたあとも上限を超えない
    reach = _LIFT_SPREAD + 1
    lowest = np.lib.stride_tricks.sliding_window_view(
        np.pad(gains, _LIFT_SPREAD + reach, mode="edge"), 2 * reach + 1,
    ).min(axis=1)
    width = 2 * _LIFT_SPREAD + 1
    smooth = np.convolve(lowest, np.full(width, 1 / width), mode="valid")
    curve = np.interp(np.arange(len(size)), (np.arange(len(gains)) + 0.5) * hop, smooth).astype(audio.dtype)
    return audio * (curve if audio.ndim == 1 else curve[:, None])


def drop_trailing_blip(audio, sample_rate: int):
    """声の最後に、離れて付いた短い音を落とす。無ければ、受け取った配列をそのまま返す。

    WHY: v5 は、まれに (作った文 480 個で 2 個)、言い終えて 1 秒ほどたってから 0.01〜0.03 秒の音を付ける。
         2 つ続くこともある。耳には「プツッ」と聞こえ、その手前の無音も残るので、次の声までの間が延びる。

    Args:
        audio:       (サンプル数,) か (サンプル数, チャンネル数) の numpy 配列
        sample_rate: 1 秒あたりのサンプル数
    """
    import numpy as np

    mono = audio if audio.ndim == 1 else audio.mean(axis=1)
    hop = max(1, int(sample_rate * 0.005))  # 0.005 秒ごとに音の大きさを見る
    frames = len(mono) // hop
    if frames == 0:
        return audio
    level = np.sqrt(np.mean(mono[: frames * hop].reshape(frames, hop) ** 2, axis=1))
    # その声の大きい所の 3 % (約 -30 dB) を超える所を「音がある」とみなす
    loud = np.flatnonzero(level > 0.03 * np.percentile(level, 95))
    if len(loud) == 0:
        return audio
    # 最後の、大きくあいた無音を後ろから探す。そこから後ろが、離れて付いた音 (短い音が続いていれば、まとめて 1 つ)
    start = len(loud) - 1
    while start > 0 and (loud[start] - loud[start - 1] - 1) * hop / sample_rate < _BLIP_MIN_GAP_SEC:
        start -= 1
    blip_sec = (loud[-1] - loud[start] + 1) * hop / sample_rate
    if start == 0 or blip_sec >= _BLIP_MAX_SEC:
        return audio
    end = (loud[start - 1] + 1) * hop + int(_KEEP_TAIL_SEC * sample_rate)
    return audio[: min(end, loud[start] * hop)]
