"""
qos.py — 窓が後ろに回っても、このプロセスを遅くしないように Windows へ伝える

責務:
  - 起動のときに、このプロセスを「電力スロットリング」の対象から外す
  - いま外れているかを、OS に聞いて返す（声のサーバーの /health に出す）

L2 の run_loop と、声のサーバー（sidecar/irodori_server.py）が使う。声のサーバーは別の Python（irodori の環境）で
動くので、このファイルは標準ライブラリだけで書く。

【なぜ要るのか】
  Windows は、後ろに回った窓のプログラムを、省電力のコアで、控えめな速さで動かすことがある。配信中はゲームが前に
  あるので、L2 も声のサーバーも、いつも後ろにいる。
  作者の PC（Core Ultra 9 285K と RTX 5090）で窓を最小化すると、1 つの声を作る時間は平均 0.66 秒から 0.82 秒へ、
  1 つの発話を文字にする時間は 0.26 秒から 0.29 秒へ延びた。対象から外すと、最小化したままでも元の速さに戻った。

【優先度の引き上げや、コアの指定をしない理由】
  優先度を上げると、ゲームや配信ソフトから CPU の時間を奪う。コアの番号は、CPU ごとにちがう。
  ここで使う宣言は OS が用意しているもので、「控えめにしなくてよい」と伝えるだけ。
"""

from __future__ import annotations

import ctypes
import functools
import sys

# Win32 の定数 (processthreadsapi.h)
_PROCESS_POWER_THROTTLING = 4  # PROCESS_INFORMATION_CLASS の ProcessPowerThrottling
_VERSION = 1
_EXECUTION_SPEED = 0x1


class _State(ctypes.Structure):
    """Win32 の PROCESS_POWER_THROTTLING_STATE。

    ControlMask は「どの仕組みを自分で決めるか」、StateMask は「その仕組みを使うか」。
      ControlMask=1, StateMask=0: 自分で決める・使わない = 遅くしない
      ControlMask=1, StateMask=1: 自分で決める・使う     = いつも省電力
      ControlMask=0:              OS に任せる（既定）
    """

    _fields_ = [("Version", ctypes.c_uint32), ("ControlMask", ctypes.c_uint32), ("StateMask", ctypes.c_uint32)]


def _is_windows() -> bool:
    return sys.platform == "win32"


@functools.lru_cache(maxsize=None)
def _kernel32():
    """使う関数の型を決めた kernel32。型を決めないと、64 bit の番号 (HANDLE) が 32 bit に切り詰められる。"""
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    for function in (kernel32.SetProcessInformation, kernel32.GetProcessInformation):
        function.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p, ctypes.c_uint32]
        function.restype = ctypes.c_int
    return kernel32


def _set_state(control_mask: int, state_mask: int) -> bool:
    """このプロセスの扱いを書きかえる。できたら True。古い Windows では OSError か AttributeError。"""
    kernel32, state = _kernel32(), _State(_VERSION, control_mask, state_mask)
    return bool(kernel32.SetProcessInformation(
        kernel32.GetCurrentProcess(), _PROCESS_POWER_THROTTLING, ctypes.byref(state), ctypes.sizeof(state),
    ))


def keep_full_speed() -> bool | None:
    """後ろに回っても遅くしないように、OS へ伝える。効くのは、このプロセスが終わるまで。例外は出さない。

    Returns:
        True: 伝わった / False: 伝えられなかった（古い Windows など。動くが、後ろでは遅くなりうる）/ None: Windows でない
    """
    if not _is_windows():
        return None
    try:
        return _set_state(_EXECUTION_SPEED, 0)
    except (OSError, AttributeError):
        return False


def is_full_speed() -> bool | None:
    """いま、遅くしない扱いになっているかを、OS に聞いて返す。Windows でないときと、聞けなかったときは None。"""
    if not _is_windows():
        return None
    try:
        kernel32, state = _kernel32(), _State(_VERSION, 0, 0)
        answered = kernel32.GetProcessInformation(
            kernel32.GetCurrentProcess(), _PROCESS_POWER_THROTTLING, ctypes.byref(state), ctypes.sizeof(state),
        )
    except (OSError, AttributeError):
        return None
    if not answered:
        return None
    return bool(state.ControlMask & _EXECUTION_SPEED) and not state.StateMask & _EXECUTION_SPEED
