"""
engine_v5.py — irodori-tts v5 (Irodori-TTS-v5-Small) で声を作る部品

irodori_server.py が `--models v5`（既定）のときに使う。ここに置くのは、この版の本体の呼び方だけ。
HTTP の受け答えは irodori_server.py、WAV への変換は audio_out.py にある。

【声の決め方（ひとつ前の版 vd とのちがい）】
  - 声の質は、見本の声 (ref_wav) から取る。声の質を文で説明する欄は、見本と一緒には使えないので使わない
  - 話し方は、日本語の説明 (style) と、読む文の中の英語のタグ ([warm] など) で伝える。絵文字は使わない
  - 長さは本体が決める。duration_scale は、その長さを伸び縮みさせる倍率

【依頼の項目】
  {
    "text": "[warm]こんばんは。",       # 必須。[…] と <…> は、読まずに「話し方の指示」として扱われる
    "style": "上品で落ち着いた話し方。",  # 任意
    "ref_wav": "<見本の声の絶対パス>",    # 任意。省くと、声の質は種 (seed) しだいになる
    "seed": 3,                          # 任意。省くと、頼むたびにちがう声になる
    "duration_scale": 1.0,              # 任意
    "num_steps": 24,                    # 任意
    "t_schedule_mode": "nonuniform",    # 任意
    "lift_db": 16                       # 任意。声の小さい所を、この分だけ大きくする
  }

【版の固定】
  重みは revision を指定して読む。本体が、声を確かめた commit とちがうときは、irodori_server.py が警告を出す。
  WHY: 本体や重みが変わると、同じ設定でも声が変わる。気づかないまま配信に出るのを防ぐ。
"""

from __future__ import annotations

import logging
from pathlib import Path

from audio_out import drop_trailing_blip, lift_quiet_parts, to_numpy

logger = logging.getLogger("irodori_server")

WEIGHTS_REPO = "Aratako/Irodori-TTS-v5-Small"
WEIGHTS_REVISION = "041d283300abd513046421c706165700e0b2c1dd"


def build_request(form: dict):
    """依頼の項目を、本体の SamplingRequest に直す。1 件ずつの口と、まとめて作る口の両方で使う。"""
    from irodori_tts.inference_runtime import SamplingRequest

    ref_wav = form.get("ref_wav")
    seed = form.get("seed")
    return SamplingRequest(
        text=str(form["text"]),
        style_caption=str(form.get("style") or "").strip() or None,
        ref_wav=str(ref_wav) if ref_wav else None,
        duration_scale=float(form.get("duration_scale", 1.0)),
        num_steps=int(form.get("num_steps", 24)),
        t_schedule_mode=str(form.get("t_schedule_mode", "nonuniform")),
        seed=None if seed is None else int(seed),
    )


class V5Engine:
    """v5 の本体と重みを持ち、依頼を声にする。load 以降は、同じ 1 本のスレッドから呼ぶ。

    WHY 同じスレッド: 依頼ごとに新しいスレッドから呼ぶと、声は同じでも、かかる時間が約 1.5 倍になる
         (作った文 12 個で 11.2 秒。決まった 1 本からだと 7.6 秒。RTX 5090)。
    """

    name = "v5"
    repo_env = "L2_IRODORI_V5_REPO"
    default_repo = r"T:\irodori-tts\Irodori-TTS-v5"
    # 4 人の声を聴いて決めたときの、本体の commit
    tested_code = "039f695e2b05b9fa907e082eaf636ab9039635da"

    def __init__(self) -> None:
        self._runtime = None
        self.weights = ""  # 読んだ重みの revision。/health に出す

    def load(self) -> None:
        """重みを GPU へ読み込み、1 回だけ試しに作って慣らす。"""
        from huggingface_hub import snapshot_download
        from irodori_tts.inference_runtime import InferenceRuntime, RuntimeKey

        # 字の読み方の部品 (tokenizer) も、重みと同じ revision の物を使う
        folder = snapshot_download(
            repo_id=WEIGHTS_REPO,
            revision=WEIGHTS_REVISION,
            allow_patterns=["model.safetensors", "tokenizer/*"],
        )
        self._runtime = InferenceRuntime.from_key(
            RuntimeKey(
                checkpoint=str(Path(folder) / "model.safetensors"),
                model_device="cuda",
                model_precision="bf16",
                codec_device="cuda",
                codec_precision="bf16",
            )
        )
        self.weights = WEIGHTS_REVISION
        try:
            self._runtime.synthesize(build_request({"text": "ウォームアップ。", "seed": 0}))
        except Exception as exc:  # noqa: BLE001 — 慣らしに失敗しても、最初の声が少し遅くなるだけ
            logger.warning("ウォームアップ合成に失敗 (無視して継続): %s", exc)

    def synthesize(self, form: dict):
        """1 件を声にして (numpy 配列, サンプルレート) を返す。"""
        return self._finish(self._runtime.synthesize(build_request(form)), form)

    def synthesize_batch(self, forms: list[dict]):
        """複数の依頼をまとめて声にし、(配列のリスト, サンプルレート) を、依頼の順で返す。

        本体がまとめて作れるのは、ステップ数や「話し方の説明があるか」などがそろった依頼だけなので、
        そろう物どうしの組に分けて作る。1 件ずつ作ったときとは、計算の丸めで声が少しちがうことがある。
        """
        from irodori_tts.request import batch_compatibility_key, shared_tag_scale

        requests = [build_request(form) for form in forms]
        tag_scale = shared_tag_scale(requests)
        groups: dict[tuple, list[int]] = {}
        for index, request in enumerate(requests):
            groups.setdefault(batch_compatibility_key(request, plain_tag_scale=tag_scale), []).append(index)
        voices: list = [None] * len(requests)
        sample_rate = 0
        for members in groups.values():
            results = self._runtime.synthesize_batch([requests[index] for index in members])
            for index, result in zip(members, results):
                voices[index], sample_rate = self._finish(result, forms[index])
        return voices, sample_rate

    @staticmethod
    def _finish(result, form: dict):
        """本体の結果を numpy 配列に直し、頼まれたら小さい所を持ち上げ、最後に離れて付いた短い音を落とす。

        WHY 先に持ち上げる: ささやきの小さい言葉は、そのままだと、短い音を落とす処理が無音とみなす。すると、文の
             終わりの「す」などが「離れて付いた短い音」に見えて、切られることがある。
        """
        for message in result.messages:
            if message.startswith("warning"):
                logger.warning("irodori: %s", message)
        sample_rate = int(result.sample_rate)
        audio = lift_quiet_parts(to_numpy(result.audio), sample_rate, float(form.get("lift_db") or 0))
        return drop_trailing_blip(audio, sample_rate), sample_rate
