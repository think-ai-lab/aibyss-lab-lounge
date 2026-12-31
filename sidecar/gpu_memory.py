"""
gpu_memory.py — GPU メモリの後片づけと、使っている量

irodori_server.py が、声を作り終えるたびに free_unused を呼ぶ。どちらの版でも同じように効く。

【なぜ毎回返すのか】
  PyTorch は、一度使った GPU メモリを、次のために持ち続ける。声は 1 つずつ長さがちがい、持っている分では足りない
  大きさの置き場所を、そのたびに新しく取る。だんだん長くなる声を 48 個続けただけで 12〜13 GB まで増え、まだ
  伸びていた（1 つの声に要るのは 5 GB ほど。RTX 5090）。同じ GPU でゲームも動かす配信では、メモリが足りなくなる。
  毎回返すと、同じ並びでも、作っている間で 7 GB、声と声の間で 4 GB までに収まった。1 つの声にかかる時間は 2% ほど
  延びるだけで、声は 1 ビットも変わらない。
"""

from __future__ import annotations

import logging

logger = logging.getLogger("irodori_server")

_GB = 1 << 30


def free_unused() -> None:
    """使い終わった GPU メモリを、ほかのソフトが使えるように返す。失敗しても、声づくりは続ける。"""
    try:
        import torch  # irodori の環境にだけある部品なので、使うときに読む

        torch.cuda.empty_cache()
    except Exception as exc:  # noqa: BLE001 — 返せなくても、声は作れる
        logger.warning("GPU メモリを返せませんでした: %s", type(exc).__name__)


def usage() -> dict:
    """使っている量。/health に出し、配信のあとで、最大どれだけ使ったかを見られるようにする。

    Returns:
        {"now_gb": いま持っている量, "max_gb": 起動してからの最大}。どちらも、このプロセスの PyTorch の分だけ
        （ほかに、GPU を使う準備の分として、数百 MB を使う）。読めなければ空
    """
    try:
        import torch

        return {
            "now_gb": round(torch.cuda.memory_reserved() / _GB, 1),
            "max_gb": round(torch.cuda.max_memory_reserved() / _GB, 1),
        }
    except Exception:  # noqa: BLE001 — /health は、声の道の生死の合図でもある。量が読めないだけで失敗にしない
        return {}
