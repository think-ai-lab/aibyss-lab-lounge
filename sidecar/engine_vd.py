"""
engine_vd.py — ひとつ前の版 (Irodori-TTS-600M-v3-VoiceDesign) で声を作る部品

irodori_server.py が `--models vd` のときに使う。v5 (engine_v5.py) へ移ったあとも、声を戻したいときと、
この版に頼む道具のために残してある。

【声の決め方】
  「caption (声質と話し方の説明) + 見本の声 (ref_wav) + seed + sway + cfg_scale_speaker」。感情は、呼ぶ側が
  本文の末尾の絵文字と caption の後ろの文に直して渡す。見本の声が無いと、台詞ごとに声が変わる。

【依頼の項目】
  {
    "text": "合成するテキスト (本文末に正規絵文字が付くことがある)",
    "caption": "気品のある若い女性の声。… (＋感情サフィックス)",  # 必須
    "ref_wav": "<見本の声の絶対パス>",
    "duration_scale": 1.0,          # 0.85 より小さくしない (早口が崩れる)
    "num_steps": 24,
    "t_schedule_mode": "sway",
    "cfg_scale_speaker": 5.0,
    "seed": 3,                      # キャラ毎に固定
    "seconds": 2.16                 # 任意: 長さの指定。指定すると、本体の長さの予測を使わない
                                    #   (短い文の終わりの余分な声を抑える)
  }
"""

from __future__ import annotations

import logging
from pathlib import Path

from audio_out import to_numpy

logger = logging.getLogger("irodori_server")

WEIGHTS_REPO = "Aratako/Irodori-TTS-600M-v3-VoiceDesign"


def build_request(form: dict):
    """依頼の項目を、本体の SamplingRequest に直す。1 件ずつの口と、まとめて作る口の両方で使う。"""
    from irodori_tts.inference_runtime import SamplingRequest

    caption = form.get("caption")
    if not caption or not str(caption).strip():
        raise ValueError("vd モードは caption が必須です")
    ref_wav = form.get("ref_wav")
    seed = form.get("seed")
    seconds = form.get("seconds")
    return SamplingRequest(
        text=str(form["text"]),
        caption=str(caption),
        ref_wav=str(ref_wav) if ref_wav else None,
        no_ref=(not ref_wav),
        duration_scale=float(form.get("duration_scale", 1.0)),
        num_steps=int(form.get("num_steps", 24)),
        t_schedule_mode=str(form.get("t_schedule_mode", "sway")),
        cfg_scale_speaker=float(form.get("cfg_scale_speaker", 5.0)),
        seed=None if seed is None else int(seed),
        seconds=None if seconds is None else float(seconds),
    )


class VdEngine:
    """VoiceDesign (v3) の本体と重みを持ち、依頼を声にする。load 以降は、同じ 1 本のスレッドから呼ぶ。"""

    name = "vd"
    repo_env = "L2_IRODORI_REPO"
    default_repo = r"T:\irodori-tts\Irodori-TTS"
    tested_code = ""  # この版は、本体の commit を確かめない (手元の本体は、もう上流を追わない)

    def __init__(self) -> None:
        self._runtime = None
        self.weights = ""  # 読んだ重みの revision。/health に出す

    def load(self) -> None:
        """重みを GPU へ読み込み、1 回だけ試しに作って慣らす。

        WHY get_cached_runtime を使わない: あちらは 1 つしか覚えないキャッシュで、別の重みを頼むと
             いまの物を捨てて読み直す。from_key で 1 つ作って持ち続ける。
        """
        from huggingface_hub import hf_hub_download
        from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey, SamplingRequest

        checkpoint = hf_hub_download(repo_id=WEIGHTS_REPO, filename="model.safetensors")
        self._runtime = InferenceRuntime.from_key(
            RuntimeKey(
                checkpoint=checkpoint,
                model_device="cuda",
                model_precision="bf16",
                codec_device="cuda",
                codec_precision="bf16",
            )
        )
        self.weights = Path(checkpoint).parent.name  # 取得済みの置き場所では、revision がフォルダの名前になる
        try:
            self._runtime.synthesize(
                SamplingRequest(
                    text="ウォームアップ。",
                    caption="落ち着いた女性の声。",
                    no_ref=True,
                    num_steps=24,
                    t_schedule_mode="sway",
                    seed=0,
                ),
                log_fn=None,
            )
        except Exception as exc:  # noqa: BLE001 — 慣らしに失敗しても、最初の声が少し遅くなるだけ
            logger.warning("ウォームアップ合成に失敗 (無視して継続): %s", exc)

    def synthesize(self, form: dict):
        """1 件を声にして (numpy 配列, サンプルレート) を返す。"""
        result = self._runtime.synthesize(build_request(form), log_fn=None)
        return to_numpy(result.audio), int(result.sample_rate)

    def synthesize_batch(self, forms: list[dict]):
        """同じ声 (caption、見本、種などが同じ) の依頼を 1 回の計算でまとめて作り、(配列のリスト, サンプルレート) を返す。

        声をそろえて送るのは、呼ぶ側の役目。中身は batch.py (上流の本体は変えていない)。
        """
        import batch

        audios, sample_rate = batch.synthesize_batch(self._runtime, [build_request(form) for form in forms])
        return [to_numpy(audio) for audio in audios], sample_rate
