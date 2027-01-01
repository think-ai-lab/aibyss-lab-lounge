"""
test_obs_link.py — OBS との接続が切れたときの動き (obs.py の裏のスレッド) のテスト

本物の obsws-python を、手元に立てた小さな偽の OBS (obs-websocket v5 の決まりの、使う所だけ) につなぐ。
WHY 本物の部品を通す: 切断の気づき方は、部品が出す例外の型で決まる。偽のクライアントでは、その型を思い込みで書いてしまう。

見る切れ方は 2 つ:
  - 閉じられた (OBS を終了した・落ちた)
  - 黙った (LAN が抜けた・PC が眠った)。接続は残って見えるのに、返事だけが来ない。前は、このとき声が遅れた
"""

import json
import logging
import threading
import time
from collections.abc import Callable, Iterator

import pytest

pytest.importorskip("obsws_python")
sync_server = pytest.importorskip("websockets.sync.server")

from lab_lounge import degradation  # noqa: E402
from lab_lounge import obs as obs_mod  # noqa: E402

_POSES = ("neutral", "happy", "sad", "special_sulky")


class FakeObs:
    """立ち絵の出し入れだけができる、偽の OBS。

    Attributes:
        shown:  グループごとの、いま表示されているソース名
        silent: True の間、依頼に答えない (接続は保つ)
        loading: True の間、どの依頼も「まだ準備ができていない」と断る (起動の途中の OBS。接続は受け付ける)
        first_id: ソースの番号の始まり。起動し直した OBS で番号が変わるのをまねるために変える
        groups: あるグループの名前。「mimi 2」は、mimi を複製したもの（中のソースの名前は同じ）
    """

    def __init__(self) -> None:
        self.shown: dict[str, set[str]] = {}
        self.silent = False
        self.loading = False
        self.first_id = 1
        self.groups = ["mimi", "chisame"]
        self.pings = 0
        self._server = None
        self.port = 0

    def start(self) -> None:
        """待ち受けを始める。2 回目からは、同じポートを使う。"""
        self._server = sync_server.serve(self._talk, "127.0.0.1", self.port, close_timeout=0.2)
        self.port = self._server.socket.getsockname()[1]
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def quit(self) -> None:
        """OBS を終了する。つながっている相手との接続も閉じる。"""
        if self._server is not None:
            self._server.shutdown()
            self._server = None

    def _talk(self, connection) -> None:
        connection.send(json.dumps({"op": 0, "d": {"obsWebSocketVersion": "5.5.0", "rpcVersion": 1}}))
        json.loads(connection.recv())
        connection.send(json.dumps({"op": 2, "d": {"negotiatedRpcVersion": 1}}))
        for message in connection:
            if self.silent:
                continue
            asked = json.loads(message)["d"]
            data = self._answer(asked["requestType"], asked.get("requestData") or {})
            if self.loading:
                data, status = None, {"result": False, "code": 207, "comment": "OBS is not ready"}
            elif data is None:
                status = {"result": False, "code": 600, "comment": "x"}
            else:
                status = {"result": True, "code": 100}
            answer = {"requestType": asked["requestType"], "requestId": asked["requestId"], "requestStatus": status}
            if data:
                answer["responseData"] = data
            connection.send(json.dumps({"op": 7, "d": answer}))

    def _answer(self, kind: str, data: dict) -> dict | None:
        """依頼への答え。答えの中身が無い依頼は {}、断るときは None。"""
        if kind == "GetVersion":
            self.pings += 1
            return {"obsVersion": "32.0.0", "obsWebSocketVersion": "5.5.0", "rpcVersion": 1}
        if kind == "GetGroupList":
            return {"groups": self.groups}
        group = data["sceneName"]  # グループの中身を頼むときも、項目の名前は sceneName
        if group not in self.groups:
            return None
        names = [f"{group.split()[0]}_{pose}" for pose in _POSES]
        if kind == "GetGroupSceneItemList":
            return {"sceneItems": [
                {"sourceName": name, "sceneItemId": self.first_id + index} for index, name in enumerate(names)
            ]}
        if data["sceneItemId"] not in range(self.first_id, self.first_id + len(names)):
            return None
        name = names[data["sceneItemId"] - self.first_id]
        shown = self.shown.setdefault(group, set())
        shown.add(name) if data["sceneItemEnabled"] else shown.discard(name)
        return {}


@pytest.fixture
def fake() -> Iterator[FakeObs]:
    server = FakeObs()
    server.start()
    yield server
    obs_mod.disconnect_obs()
    server.quit()


@pytest.fixture
def sent() -> list[dict]:
    """/status の帯へ送ったもの (system.degraded の payload)。"""
    payloads: list[dict] = []
    degradation.configure(lambda _type, payload: payloads.append(payload))
    return payloads


@pytest.fixture(autouse=True)
def quick(monkeypatch) -> None:
    """待つ時間を縮める。立ち絵を待つ上限だけは長くして、遅い機械でも「待てば替わっている」を確かめられるようにする。"""
    monkeypatch.setattr(obs_mod, "_REQUEST_TIMEOUT_SEC", 0.5)
    monkeypatch.setattr(obs_mod, "_RETRY_DELAYS_SEC", (0.05,))
    monkeypatch.setattr(obs_mod, "_PING_INTERVAL_SEC", 0.1)
    monkeypatch.setattr(obs_mod, "_APPLY_WAIT_SEC", 10.0)


def _connect(monkeypatch, port: int) -> None:
    monkeypatch.setenv("L2_OBS_WS_URL", f"ws://127.0.0.1:{port}")
    monkeypatch.delenv("L2_OBS_WS_PASSWORD", raising=False)
    obs_mod.init_obs()


def _until(ready: Callable[[], bool], what: str) -> None:
    """ready になるまで待つ。10 秒でならなければ失敗。"""
    limit = time.monotonic() + 10
    while not ready():
        assert time.monotonic() < limit, f"待っても、{what}"
        time.sleep(0.01)


def test_the_pose_is_shown_before_the_voice_starts(fake, monkeypatch):
    """つながっていれば、set_pose が戻った時には、立ち絵が替わっている (この直後に声が鳴る)。"""
    _connect(monkeypatch, fake.port)
    obs_mod.set_pose("mimi", "happy")
    assert fake.shown["mimi"] == {"mimi_happy"}
    obs_mod.set_pose("mimi", "special_sulky")
    assert fake.shown["mimi"] == {"mimi_special_sulky"}


def test_a_refusal_is_not_a_lost_connection(fake, monkeypatch, sent):
    """グループが無いなど、OBS が「できない」と答えただけなら、つなぎ直さず、帯も出さない。"""
    _connect(monkeypatch, fake.port)
    client = obs_mod._client
    obs_mod.set_pose("sakura", "happy")
    obs_mod.set_pose("mimi", "happy")
    assert fake.shown["mimi"] == {"mimi_happy"}
    assert obs_mod._client is client and sent == []


def test_sources_made_again_are_looked_up_again(fake, monkeypatch, sent):
    """つながったまま、OBS でソースを作り直して番号が変わっても、次に頼まれた立ち絵から直る。"""
    _connect(monkeypatch, fake.port)
    obs_mod.set_pose("mimi", "happy")
    fake.shown, fake.first_id = {"mimi": {"mimi_neutral"}}, 40
    obs_mod.set_pose("mimi", "sad")  # 古い番号を断られて、番号が変わったと分かる
    obs_mod.set_pose("mimi", "neutral")
    obs_mod.set_pose("mimi", "special_sulky")
    assert fake.shown["mimi"] == {"mimi_special_sulky"} and sent == []


def test_a_group_copied_while_obs_was_closed_follows(fake, monkeypatch, sent):
    """複製したグループ（「mimi 2」）の立ち絵も、一緒に替わる。つなぎ直したときは、グループの一覧も聞き直す。"""
    _connect(monkeypatch, fake.port)
    obs_mod.set_pose("mimi", "happy")
    fake.quit()
    _until(lambda: not obs_mod._connected, "切断に気づかない")
    fake.groups.append("mimi 2")
    fake.start()
    _until(lambda: fake.shown.get("mimi 2") == {"mimi_happy"}, "写しの立ち絵が戻らない")
    obs_mod.set_pose("mimi", "sad")
    assert fake.shown == {"mimi": {"mimi_sad"}, "mimi 2": {"mimi_sad"}}


def test_silent_obs_does_not_hold_the_voice(fake, monkeypatch, sent):
    """返事が来なくなっても、set_pose は決めた時間で戻る。切断と分かった後は、まったく待たない。"""
    _connect(monkeypatch, fake.port)
    obs_mod.set_pose("mimi", "neutral")
    monkeypatch.setattr(obs_mod, "_PING_INTERVAL_SEC", 60.0)
    monkeypatch.setattr(obs_mod, "_APPLY_WAIT_SEC", 0.1)
    monkeypatch.setattr(obs_mod, "_REQUEST_TIMEOUT_SEC", 60.0)
    fake.silent = True
    started = time.monotonic()
    obs_mod.set_pose("mimi", "happy")
    assert time.monotonic() - started < 0.4, "OBS の返事 (この接続では 0.5 秒で打ち切り) まで待っている"
    _until(lambda: not obs_mod._connected, "切断に気づかない")
    monkeypatch.setattr(obs_mod, "_APPLY_WAIT_SEC", 60.0)
    started = time.monotonic()
    obs_mod.set_pose("mimi", "sad")
    assert time.monotonic() - started < 5
    _until(lambda: [(p["kind"], p["count"]) for p in sent] == [("obs_disconnected", 1)], "帯が出ない")


def test_restarted_obs_gets_the_latest_poses_back(fake, monkeypatch, sent, caplog):
    """OBS を終了して起動し直すと、自分でつながり、話した全員の立ち絵が、最後に頼まれたものになる。帯も消える。

    起動し直した OBS では、ソースの番号も、表示の状態も変わっている。
    """
    _connect(monkeypatch, fake.port)
    obs_mod.set_pose("mimi", "happy")
    obs_mod.set_pose("chisame", "neutral")
    fake.quit()
    _until(lambda: [p["count"] for p in sent] == [1], "立ち絵を頼まないと、切断に気づかない")

    started = time.monotonic()
    obs_mod.set_pose("chisame", "sad")  # 切れている間に頼まれた分
    assert time.monotonic() - started < 5
    fake.shown, fake.first_id = {"mimi": {"mimi_neutral"}, "chisame": set()}, 40
    with caplog.at_level(logging.INFO, logger="lab_lounge.obs"):
        fake.start()
        _until(lambda: fake.shown == {"mimi": {"mimi_happy"}, "chisame": {"chisame_sad"}}, "立ち絵が戻らない")
        _until(lambda: [p["count"] for p in sent] == [1, 0], "帯が消えない")
    assert sum("つなぎ直しました" in r.getMessage() for r in caplog.records) == 1


def test_obs_started_after_l2_is_connected(fake, monkeypatch, sent):
    """L2 の起動の時に OBS が動いていなくても、OBS が動き出せばつながる。"""
    fake.quit()
    _connect(monkeypatch, fake.port)
    assert not obs_mod._connected and [p["count"] for p in sent] == [1]
    obs_mod.set_pose("mimi", "sad")
    fake.start()
    _until(lambda: fake.shown.get("mimi") == {"mimi_sad"}, "つながらない")
    _until(lambda: [p["count"] for p in sent] == [1, 0], "帯が消えない")


def test_obs_that_is_still_starting_is_waited_for(fake, monkeypatch, sent, caplog):
    """起動の途中の OBS は、接続だけ受け付けて、依頼は断る。立ち絵が無いと取りちがえず、起動が終わったら出す。"""
    fake.loading = True
    _connect(monkeypatch, fake.port)
    tried = []
    real = obs_mod._reconnect
    monkeypatch.setattr(obs_mod, "_reconnect", lambda stop: tried.append(1) or real(stop))
    with caplog.at_level(logging.INFO, logger="lab_lounge.obs"):
        obs_mod.set_pose("mimi", "happy")
        _until(lambda: len(tried) >= 3, "つなぎ直しを試さない")
        assert "mimi" not in fake.shown and not obs_mod._connected
        fake.loading = False
        _until(lambda: fake.shown.get("mimi") == {"mimi_happy"}, "起動が終わっても、立ち絵が出ない")
    _until(lambda: [p["count"] for p in sent] == [1, 0], "帯が消えない")
    assert sum("つなぎ直しました" in r.getMessage() for r in caplog.records) == 1


def test_retrying_does_not_fill_the_console_nor_show_the_address(fake, monkeypatch, caplog):
    """つなぎ直しをくり返しても、WARNING 以上のログは、切れたことの分だけ。接続先は、どのログにも出ない。"""
    _connect(monkeypatch, fake.port)
    tried = []
    real = obs_mod._reconnect
    monkeypatch.setattr(obs_mod, "_reconnect", lambda stop: tried.append(1) or real(stop))
    with caplog.at_level(logging.DEBUG, logger="lab_lounge.obs"):
        fake.quit()
        _until(lambda: len(tried) >= 5, "つなぎ直しを試さない")
        obs_mod.disconnect_obs()
    loud = [r for r in caplog.records if r.levelno >= logging.WARNING and r.name.startswith(("lab_lounge.obs", "obsws"))]
    assert len(loud) == 1 and "切れました" in loud[0].getMessage()
    # 接続先を探すのは、L2 が出した行だけ。
    #   obsws-python: WARNING 以上が無いことは、上で見た。INFO では接続先を出すが、本番では log_setup が止める
    #   偽の OBS (websockets): 待ち受けを始めると、自分の住所を出す。機械が忙しいと、遅れてここに混ざる
    ours = [caplog.handler.format(r) for r in caplog.records if r.name.startswith("lab_lounge")]
    assert str(fake.port) not in "\n".join(ours)


def test_the_band_is_kept_while_nobody_speaks(fake, monkeypatch, sent):
    """話しかけない間も、切れている間は、帯を送り直す (V2 は 180 秒更新の無い帯を消す)。"""
    clock = [1000.0]
    monkeypatch.setattr(degradation, "_monotonic", lambda: clock[0])
    fake.quit()
    _connect(monkeypatch, fake.port)
    clock[0] += 61
    _until(lambda: len(sent) == 2, "帯を送り直さない")
    assert {p["kind"] for p in sent} == {"obs_disconnected"} and all(p["count"] for p in sent)


def test_disconnect_closes_a_connection_made_at_the_last_moment(fake, monkeypatch):
    """つなぎ直しができた、ちょうどその時に終わっても、新しい接続を閉じ残さない。"""
    fake.quit()
    _connect(monkeypatch, fake.port)
    stopping = obs_mod._stop_worker

    def reconnected_while_stopping():
        fake.start()
        _until(lambda: obs_mod._connected, "つながらない")
        made.append(obs_mod._client)
        stopping()

    made = []
    monkeypatch.setattr(obs_mod, "_stop_worker", reconnected_while_stopping)
    obs_mod.disconnect_obs()
    assert obs_mod._client is None and not made[0].base_client.ws.connected
    monkeypatch.setattr(obs_mod, "_stop_worker", stopping)


def test_disconnect_stops_the_watch(fake, monkeypatch, sent):
    """disconnect_obs の後は、つなぎ直さない。自分で閉じたのは、不調に数えない。"""
    _connect(monkeypatch, fake.port)
    worker = obs_mod._worker
    obs_mod.disconnect_obs()
    worker.join(timeout=5)
    assert not worker.is_alive()
    assert obs_mod._client is None and sent == []


def test_check_only_connection_starts_no_thread(fake, monkeypatch):
    """点検 (watch=False) は、見張りのスレッドを残さない。"""
    monkeypatch.setenv("L2_OBS_WS_URL", f"ws://127.0.0.1:{fake.port}")
    obs_mod.init_obs(watch=False)
    assert obs_mod._connected and obs_mod._worker is None
