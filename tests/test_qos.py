"""
test_qos.py — 窓が後ろに回っても遅くしない宣言 (qos) のテスト

本物の OS に聞くテスト (Windows だけ) と、OS を偽物にして分岐を見るテストに分けてある。
声のサーバー (sidecar) が使う所のテストは、test_irodori_sidecar.py にある。
"""

import sys

import pytest

from lab_lounge import qos, run_loop

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="Windows の API を実際に呼ぶ")


@pytest.fixture
def left_to_the_os():
    """テストの前後で「OS に任せる」に戻す。扱いはプロセスに残るので、戻さないと、流す順で結果が変わる。"""
    qos._set_state(0, 0)
    yield
    qos._set_state(0, 0)


@windows_only
def test_it_is_applied_and_read_back(left_to_the_os):
    assert qos.is_full_speed() is False  # 伝える前。いつも同じ値を返しているだけではないことも確かめる
    assert qos.keep_full_speed() is True
    assert qos.keep_full_speed() is True  # 2 回伝えても同じ
    assert qos.is_full_speed() is True


@windows_only
def test_always_saving_power_is_not_full_speed(left_to_the_os):
    """「いつも省電力」も自分で決めた扱いなので、StateMask まで見ないと取りちがえる。"""
    assert qos._set_state(qos._EXECUTION_SPEED, qos._EXECUTION_SPEED) is True
    assert qos.is_full_speed() is False


def test_nothing_is_done_outside_windows(monkeypatch):
    monkeypatch.setattr(qos, "_is_windows", lambda: False)
    monkeypatch.setattr(qos, "_kernel32", lambda: pytest.fail("Windows でないのに OS を呼んだ"))
    assert qos.keep_full_speed() is None and qos.is_full_speed() is None


class _OldWindows:
    """どの頼みにも「できない (0)」と答える kernel32。"""

    def GetCurrentProcess(self):
        return -1

    def SetProcessInformation(self, *args):
        return 0

    GetProcessInformation = SetProcessInformation


@pytest.mark.parametrize("error", [None, OSError("読めない"), AttributeError("その関数が無い")])
def test_a_failure_never_stops_the_start(monkeypatch, error):
    """速さの問題で、起動を止めない。伝えられなかったことは、戻り値で分かる。"""

    def kernel32():
        if error is not None:
            raise error
        return _OldWindows()

    monkeypatch.setattr(qos, "_is_windows", lambda: True)
    monkeypatch.setattr(qos, "_kernel32", kernel32)
    assert qos.keep_full_speed() is False and qos.is_full_speed() is None


@pytest.mark.parametrize("told,level", [(True, "INFO"), (False, "WARNING"), (None, None)])
def test_l2_asks_before_the_loop_starts(monkeypatch, caplog, told, level):
    """L2 は、聞き始める前に伝える。伝えられなくても、遅くなりうることをログに残して、会話は始める。"""
    order = []
    monkeypatch.setattr(run_loop.qos, "keep_full_speed", lambda: order.append("伝えた") or told)
    monkeypatch.setattr(run_loop, "run_loop", lambda **kwargs: order.append("始めた"))
    with caplog.at_level("INFO", logger="lab_lounge.run_loop"):
        run_loop.main(["--max-turns", "1"])
    assert order == ["伝えた", "始めた"]
    assert [record.levelname for record in caplog.records if "後ろの窓" in record.getMessage()] == [level][: level is not None]
