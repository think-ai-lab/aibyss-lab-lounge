"""
test_irodori_sidecar.py — irodori サイドカー (sidecar/) のテスト

本物の irodori / torch / GPU は使わない。声を作る部品だけを偽物にして、サーバは空いているポートで本物を立てる。
固定すること:
  - 依頼の中から、動かしている版の頼み方だけを使う。無ければ、理由の分かる 400 を返す
  - 声づくりは、決まった 1 本のスレッドで行う。作っている間も /health は答える
  - 声を作り終えるたびに、使い終わった GPU メモリを返す。返すのは、声を渡した後
  - v5 の重みは、決めた revision の物を読む。本体が確かめた版とちがうときは、起動時に知らせる
  - 声の最後に離れて付いた短い音だけを落とす
"""

import base64
import io
import json
import logging
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
import wave
import weakref
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

# sidecar/ は L2 のパッケージではなく、irodori の Python で動かすスクリプトの置き場所なので、探し先に足して読む
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "sidecar"))

import audio_out  # noqa: E402
import engine_v5  # noqa: E402
import engine_vd  # noqa: E402
import irodori_server  # noqa: E402

_SR = 48000


class _FakeEngine:
    """声の代わりに、文の長さに応じた無音を返す部品。呼ばれた依頼とスレッドを覚える。"""

    name = "v5"
    repo_env = "L2_IRODORI_V5_REPO"
    default_repo = "no-such-folder"
    tested_code = "a" * 40
    weights = "w" * 40

    def __init__(self):
        self.forms, self.threads = [], []
        self.entered, self.gate = threading.Event(), threading.Event()
        self.gate.set()

    def load(self):
        self.threads.append(threading.get_ident())

    def synthesize(self, form):
        self.threads.append(threading.get_ident())
        self.forms.append(form)
        self.entered.set()
        assert self.gate.wait(10)
        if "失敗" in form["text"]:
            raise RuntimeError("作れません")
        return np.zeros(len(form["text"]) * 480, dtype=np.float32), _SR

    def synthesize_batch(self, forms):
        return [self.synthesize(form)[0] for form in forms], _SR


@pytest.fixture
def gpu(monkeypatch):
    """torch の代わり。後片づけをしたスレッドを gpu.freed に残す。gpu.gate を下ろすと、後片づけが終わらなくなる。"""
    freed, gate = [], threading.Event()
    gate.set()

    def empty_cache():
        assert gate.wait(10)
        freed.append(threading.get_ident())

    cuda = SimpleNamespace(
        empty_cache=empty_cache, memory_reserved=lambda: 3_865_470_566, max_memory_reserved=lambda: 7 * 2**30,
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda))
    return SimpleNamespace(freed=freed, gate=gate, cuda=cuda)


@pytest.fixture
def sidecar(gpu):
    """偽の部品を積んだ本物のサーバ。sidecar.post(path, body) と sidecar.get(path) で (状態, 本体, ヘッダ) を返す。"""
    engine = _FakeEngine()
    worker = ThreadPoolExecutor(max_workers=1)
    server = irodori_server._IrodoriServer(("127.0.0.1", 0), engine, worker, {"code": "c", "weights": "w"})
    # poll_interval: 止めるときに待つ時間。既定 (0.5 秒) だと、テストの数だけ積み上がる
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    # 環境のプロキシの設定に左右されないよう、直接つなぐ
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def call(path, data=None):
        try:
            with opener.open(urllib.request.Request(base + path, data=data), timeout=10) as answer:
                return answer.status, answer.read(), answer.headers
        except urllib.error.HTTPError as exc:
            return exc.code, exc.read(), exc.headers

    def post(path, body):
        return call(path, body if isinstance(body, bytes) else json.dumps(body).encode("utf-8"))

    yield SimpleNamespace(engine=engine, worker=worker, address=server.server_address, get=call, post=post)
    engine.gate.set()
    gpu.gate.set()
    server.shutdown()
    server.server_close()
    worker.shutdown()


def _error(answer) -> str:
    return json.loads(answer[1])["error"]


class TestPickForm:
    """L2 は、両方の版の頼み方を 1 つの依頼に入れて送る。サーバは自分の版の分だけを使う。"""

    _BOTH = {"mode": "vd", "text": "前の版の文🤭", "caption": "声", "v5": {"text": "[warm]新しい版の文"}}

    def test_each_version_takes_its_own_part(self):
        assert irodori_server.pick_form(self._BOTH, "v5")["text"] == "[warm]新しい版の文"
        assert irodori_server.pick_form(self._BOTH, "vd")["text"] == "前の版の文🤭"

    def test_a_request_for_one_version(self):
        assert irodori_server.pick_form({"mode": " V5 ", "text": "はい"}, "v5")["text"] == "はい"

    @pytest.mark.parametrize("payload,running", [
        ({"mode": "vd", "text": "はい", "caption": "声"}, "v5"),
        ({"mode": "v5", "text": "はい"}, "vd"),
        ({"text": "はい"}, "v5"),
        ({"mode": "vd", "v5": "はい"}, "v5"),
    ])
    def test_the_other_version_is_refused_with_a_way_out(self, payload, running):
        with pytest.raises(irodori_server.BadRequest, match=f"動いているのは {running}.*-Models"):
            irodori_server.pick_form(payload, running)

    @pytest.mark.parametrize("text", [None, "", "  "])
    def test_empty_text(self, text):
        with pytest.raises(irodori_server.BadRequest, match="text is required"):
            irodori_server.pick_form({"mode": "v5", "text": text}, "v5")


class TestHttp:
    def test_health_names_the_version(self, sidecar, monkeypatch):
        monkeypatch.setattr(irodori_server.qos, "is_full_speed", lambda: True)
        status, body, _ = sidecar.get("/health")
        assert status == 200
        assert json.loads(body) == {
            "status": "ok", "models": ["v5"], "version": {"code": "c", "weights": "w"},
            "gpu_memory": {"now_gb": 3.6, "max_gb": 7.0}, "full_speed": True,
        }

    def test_health_answers_even_if_the_gpu_memory_is_unknown(self, sidecar, gpu):
        """L2 の見守りは、この返事で声の道の生死を決める。量が読めないだけで、声が出ないことにしない。"""
        del gpu.cuda.memory_reserved
        status, body, _ = sidecar.get("/health")
        assert status == 200 and json.loads(body)["gpu_memory"] == {}

    def test_a_voice_is_pcm16_wav(self, sidecar):
        """L2 は標準ライブラリの wave で長さを読む。浮動小数の WAV だと読めない。"""
        status, body, headers = sidecar.post("/synthesize", {"mode": "v5", "text": "はい。"})
        assert (status, headers["Content-Type"], headers["X-Sample-Rate"]) == (200, "audio/wav", "48000")
        with wave.open(io.BytesIO(body)) as wav:
            assert (wav.getsampwidth(), wav.getframerate(), wav.getnframes()) == (2, _SR, 3 * 480)

    def test_a_batch_keeps_the_order(self, sidecar):
        """版は、外側の mode でも 1 件ずつの mode でも指定できる。"""
        requests = [{"text": "あ"}, {"mode": "vd", "caption": "声", "text": "x", "v5": {"text": "いいい"}}, {"text": "うう"}]
        status, body, _ = sidecar.post("/synthesize_batch", {"mode": "v5", "requests": requests})
        answer = json.loads(body)
        assert (status, answer["sample_rate"]) == (200, _SR)
        lengths = [wave.open(io.BytesIO(base64.b64decode(wav))).getnframes() // 480 for wav in answer["wavs"]]
        assert lengths == [1, 3, 2]

    @pytest.mark.parametrize("path,body,message", [
        ("/synthesize", b"{", "invalid JSON"),
        ("/synthesize", b"\xff\xfe", "invalid JSON"),
        ("/synthesize", ["x"], "JSON object"),
        ("/synthesize", {"mode": "vd", "text": "x", "caption": "y"}, "v5"),
        ("/synthesize_batch", {"mode": "v5"}, "non-empty list"),
        ("/synthesize_batch", {"mode": "v5", "requests": ["x"]}, r"requests[0]"),
        ("/synthesize_batch", {"mode": "v5", "requests": [{"text": "a"}, {"text": ""}]}, r"requests[1]"),
    ])
    def test_a_bad_request_is_400(self, sidecar, path, body, message):
        answer = sidecar.post(path, body)
        assert answer[0] == 400 and message in _error(answer)
        assert sidecar.engine.forms == []

    def test_a_failed_voice_is_500_and_the_next_one_works(self, sidecar):
        answer = sidecar.post("/synthesize", {"mode": "v5", "text": "失敗"})
        assert answer[0] == 500 and _error(answer) == "RuntimeError: 作れません"
        assert sidecar.post("/synthesize", {"mode": "v5", "text": "はい"})[0] == 200

    def test_unknown_paths_are_404(self, sidecar):
        assert sidecar.get("/nothing")[0] == 404
        assert sidecar.post("/nothing", {})[0] == 404

    def test_a_second_server_on_the_same_port_is_refused(self, sidecar):
        """Windows では既定のままだと 2 つ目も立ち、依頼は 1 つ目へ行き続ける (版を替えたつもりで、替わらない)。"""
        with pytest.raises(OSError), ThreadPoolExecutor(1) as worker:
            irodori_server._IrodoriServer(sidecar.address, _FakeEngine(), worker, {})
        assert irodori_server.port_problem(*sidecar.address)

    def test_every_voice_is_made_on_the_same_thread(self, sidecar):
        """依頼ごとのスレッドで作ると、v5 は約 1.5 倍の時間がかかる。"""
        with ThreadPoolExecutor(5) as callers:
            answers = list(callers.map(
                lambda i: sidecar.post("/synthesize", {"mode": "v5", "text": "はい"})[0], range(5),
            ))
        sidecar.post("/synthesize_batch", {"mode": "v5", "requests": [{"text": "a"}, {"text": "b"}]})
        assert answers == [200] * 5
        assert len(sidecar.engine.threads) == 7 and len(set(sidecar.engine.threads)) == 1

    def test_gpu_memory_is_given_back_after_every_voice(self, sidecar, gpu):
        """返さないと、声を作るほど増える。失敗した声の分も返す。声を作るのと同じスレッドで行う (同時に触らない)。"""
        sidecar.post("/synthesize", {"mode": "v5", "text": "はい"})
        sidecar.post("/synthesize", {"mode": "v5", "text": "失敗"})
        sidecar.post("/synthesize_batch", {"mode": "v5", "requests": [{"text": "a"}, {"text": "b"}]})
        sidecar.worker.submit(lambda: None).result()  # 並んでいる後片づけが、全部終わるまで待つ
        assert len(gpu.freed) == 3 and set(gpu.freed) == set(sidecar.engine.threads)

    def test_a_failed_voice_is_let_go_before_the_cleanup(self, sidecar, gpu):
        """GPU メモリが足りずに失敗したときこそ返したい。例外が作りかけの声をつかんだままだと、返せない。"""
        class HalfMade:
            """作りかけの声の代わり。"""

        made, left = [], []

        def synthesize(form):
            half = HalfMade()
            made.append(weakref.ref(half))
            raise RuntimeError("out of memory")

        sidecar.engine.synthesize = synthesize
        gpu.cuda.empty_cache = lambda: left.append(made[0]())
        assert sidecar.post("/synthesize", {"mode": "v5", "text": "はい"})[0] == 500
        sidecar.worker.submit(lambda: None).result()
        assert left == [None]

    def test_the_cleanup_comes_before_the_voices_in_line(self, sidecar, gpu):
        """先に並んでいる声があっても、1 つ作るごとに返す。後に回すと、声 2 つ分まで増える。"""
        order, make = [], sidecar.engine.synthesize
        sidecar.engine.synthesize = lambda form: order.append("声") or make(form)
        gpu.cuda.empty_cache = lambda: order.append("片づけ")
        sidecar.engine.gate.clear()
        with ThreadPoolExecutor(3) as callers:
            voices = [callers.submit(sidecar.post, "/synthesize", {"mode": "v5", "text": "はい"}) for _ in range(3)]
            limit = time.monotonic() + 10
            while sidecar.worker._work_queue.qsize() < 2 and time.monotonic() < limit:  # 残りの 2 つが並ぶまで
                time.sleep(0.01)
            sidecar.engine.gate.set()
            assert [voice.result()[0] for voice in voices] == [200] * 3
        sidecar.worker.submit(lambda: None).result()
        assert order == ["声", "片づけ"] * 3

    def test_the_voice_does_not_wait_for_the_cleanup(self, sidecar, gpu):
        gpu.gate.clear()
        assert sidecar.post("/synthesize", {"mode": "v5", "text": "はい"})[0] == 200
        assert gpu.freed == []

    def test_a_failed_cleanup_does_not_stop_the_next_voice(self, sidecar, gpu, caplog):
        del gpu.cuda.empty_cache
        with caplog.at_level(logging.WARNING, logger="irodori_server"):
            answers = [sidecar.post("/synthesize", {"mode": "v5", "text": "はい"})[0] for _ in range(2)]
            sidecar.worker.submit(lambda: None).result()
        assert answers == [200, 200] and "GPU メモリを返せませんでした" in caplog.text

    def test_health_answers_while_a_voice_is_being_made(self, sidecar):
        """L2 の見守りは /health の返事で声の道の生死を決めるので、長い声の間に待たせない。"""
        sidecar.engine.gate.clear()
        with ThreadPoolExecutor(1) as caller:
            voice = caller.submit(sidecar.post, "/synthesize", {"mode": "v5", "text": "はい"})
            assert sidecar.engine.entered.wait(10)
            assert sidecar.get("/health")[0] == 200
            assert not voice.done()
            sidecar.engine.gate.set()
            assert voice.result()[0] == 200


class TestStart:
    @pytest.fixture
    def start(self, monkeypatch, tmp_path):
        """main() を、待ち受けの直前まで動かして、(作られたサーバ, 部品) を返す。"""
        made = []

        class Engine(_FakeEngine):
            pass

        def serve_forever(server):
            made.append(server)

        monkeypatch.setattr(irodori_server, "_ENGINES", {"v5": Engine})
        monkeypatch.setattr(irodori_server._IrodoriServer, "serve_forever", serve_forever)
        monkeypatch.setattr(irodori_server, "_use_utf8_console", lambda: None)
        monkeypatch.setattr(irodori_server.qos, "keep_full_speed", lambda: True)  # テストのプロセスの扱いは変えない
        monkeypatch.setattr(sys, "path", list(sys.path))

        def run(*args, code="a" * 40):
            monkeypatch.setattr(irodori_server, "repo_commit", lambda repo: code)
            monkeypatch.setattr(sys, "argv", ["irodori_server.py", "--port", "0", *args])
            irodori_server.main()
            return made.pop()

        return run

    def test_loads_and_shows_the_version(self, start, tmp_path, caplog):
        with caplog.at_level(logging.WARNING, logger="irodori_server"):
            server = start("--repo", str(tmp_path))
        assert server.version == {"code": "a" * 40, "weights": "w" * 40}
        assert len(server.engine.threads) == 1 and server.engine.threads[0] != threading.get_ident()
        assert sys.path[0] == str(tmp_path)
        assert caplog.records == []

    @pytest.mark.parametrize("told,warned", [(True, 0), (None, 0), (False, 1)])
    def test_asks_not_to_be_slowed_behind_the_game(self, start, monkeypatch, tmp_path, caplog, told, warned):
        """モデルを読む前に、1 度だけ伝える。伝えられなくても、遅くなりうることを知らせて、起動は続ける。"""
        order = []
        monkeypatch.setattr(irodori_server.qos, "keep_full_speed", lambda: order.append("伝えた") or told)
        monkeypatch.setattr(_FakeEngine, "load", lambda self: order.append("モデルを読んだ"))
        with caplog.at_level(logging.WARNING, logger="irodori_server"):
            start("--repo", str(tmp_path))
        assert order == ["伝えた", "モデルを読んだ"] and len(caplog.records) == warned

    @pytest.mark.parametrize("code,shown", [("b" * 40, "いま bbbbbbb"), ("", "いま 不明")])
    def test_another_code_is_a_warning(self, start, tmp_path, caplog, code, shown):
        """本体を更新すると、同じ設定でも声が変わる。止めはせず、気づけるようにする。"""
        with caplog.at_level(logging.WARNING, logger="irodori_server"):
            start("--repo", str(tmp_path), code=code)
        [record] = caplog.records
        assert "声を確かめた版とちがいます" in record.getMessage() and shown in record.getMessage()

    def test_the_folder_may_come_from_the_environment(self, start, monkeypatch, tmp_path):
        monkeypatch.setenv("L2_IRODORI_V5_REPO", str(tmp_path))
        start()
        assert sys.path[0] == str(tmp_path)

    def test_a_missing_folder_stops_with_the_name_to_set(self, start, capsys):
        with pytest.raises(SystemExit):
            start("--repo", "no-such-folder")
        assert "L2_IRODORI_V5_REPO" in capsys.readouterr().err

    def test_a_port_in_use_stops_before_loading_the_model(self, start, monkeypatch, tmp_path, capsys):
        monkeypatch.setattr(_FakeEngine, "load", lambda self: pytest.fail("モデルを読み込んだ"))
        with socket.create_server(("127.0.0.1", 0)) as other, pytest.raises(SystemExit):
            start("--repo", str(tmp_path), "--port", str(other.getsockname()[1]))
        assert "先に動いているサイドカー" in capsys.readouterr().err

    def test_commit_of_a_folder_without_git_is_empty(self, tmp_path):
        assert irodori_server.repo_commit(str(tmp_path / "nothing")) == ""

    def test_the_two_versions(self):
        assert irodori_server._ENGINES == {"v5": engine_v5.V5Engine, "vd": engine_vd.VdEngine}
        assert engine_v5.V5Engine.repo_env != engine_vd.VdEngine.repo_env


@pytest.fixture
def fake_irodori(monkeypatch):
    """irodori の本体の代わり。頼まれた SamplingRequest と、重みの取り方を覚える。"""
    seen = SimpleNamespace(requests=[], batches=[], downloads=[], keys=[], messages=[], sound=None)

    class Audio:
        """torch のテンソルの代わり。to_numpy が使う分だけ。"""

        def __init__(self, samples):
            self._samples, self.ndim, self.shape = samples, samples.ndim, samples.shape

        def detach(self):
            return self

        cpu = float = detach

        def squeeze(self, axis):
            return Audio(self._samples.squeeze(axis))

        def numpy(self):
            return self._samples

    def answer(request):
        samples = np.full((1, len(request.text) * 480), 0.5, dtype=np.float32) if seen.sound is None else seen.sound
        return SimpleNamespace(audio=Audio(samples), sample_rate=_SR, messages=list(seen.messages))

    class Runtime:
        @classmethod
        def from_key(cls, key):
            seen.keys.append(key)
            return cls()

        def synthesize(self, request, log_fn=None):
            seen.requests.append(request)
            return answer(request)

        def synthesize_batch(self, requests):
            seen.batches.append([request.text for request in requests])
            return [answer(request) for request in requests]

    def download(**kwargs):
        seen.downloads.append(kwargs)
        folder = Path("cache") / "snapshots" / "rev123"
        return str(folder / kwargs["filename"]) if "filename" in kwargs else str(folder)

    package = ModuleType("irodori_tts")
    runtime = ModuleType("irodori_tts.inference_runtime")
    runtime.InferenceRuntime = Runtime
    runtime.RuntimeKey = runtime.SamplingRequest = lambda **kwargs: SimpleNamespace(**kwargs)
    request = ModuleType("irodori_tts.request")
    request.shared_tag_scale = lambda requests: "shared"
    request.batch_compatibility_key = lambda req, *, plain_tag_scale: (req.style_caption is None, plain_tag_scale)
    hub = ModuleType("huggingface_hub")
    hub.snapshot_download = hub.hf_hub_download = download
    for module in (package, runtime, request, hub):
        monkeypatch.setitem(sys.modules, module.__name__, module)
    return seen


class TestV5Engine:
    def test_loads_the_pinned_weights(self, fake_irodori):
        engine = engine_v5.V5Engine()
        engine.load()
        [download] = fake_irodori.downloads
        assert download["repo_id"] == "Aratako/Irodori-TTS-v5-Small"
        assert download["revision"] == engine_v5.WEIGHTS_REVISION and len(download["revision"]) == 40
        assert engine.weights == engine_v5.WEIGHTS_REVISION
        assert Path(fake_irodori.keys[0].checkpoint).name == "model.safetensors"

    def test_the_request(self, fake_irodori):
        form = {"mode": "v5", "text": "[warm]はい。", "style": "上品に。", "ref_wav": "a.wav", "seed": 3,
                "duration_scale": 0.95, "num_steps": 20, "t_schedule_mode": "nonuniform"}
        assert vars(engine_v5.build_request(form)) == {
            "text": "[warm]はい。", "style_caption": "上品に。", "ref_wav": "a.wav", "duration_scale": 0.95,
            "num_steps": 20, "t_schedule_mode": "nonuniform", "seed": 3,
        }

    def test_the_request_with_only_a_text(self, fake_irodori):
        assert vars(engine_v5.build_request({"text": "はい。", "style": " "})) == {
            "text": "はい。", "style_caption": None, "ref_wav": None, "duration_scale": 1.0,
            "num_steps": 24, "t_schedule_mode": "nonuniform", "seed": None,
        }

    def test_a_batch_is_split_into_groups_and_put_back_in_order(self, fake_irodori):
        """話し方の説明がある依頼と無い依頼は、本体が一緒に作れない。"""
        engine = engine_v5.V5Engine()
        engine.load()
        forms = [{"text": "あ", "style": "s"}, {"text": "いい"}, {"text": "ううう", "style": "s"}, {"text": "ええええ"}]
        voices, sample_rate = engine.synthesize_batch(forms)
        assert fake_irodori.batches == [["あ", "ううう"], ["いい", "ええええ"]]
        assert [len(voice) // 480 for voice in voices] == [1, 2, 3, 4] and sample_rate == _SR

    def test_quiet_parts_are_lifted_only_when_asked(self, fake_irodori):
        """1 件ずつでも、まとめてでも、lift_db のある依頼の声だけが変わる。"""
        engine = engine_v5.V5Engine()
        engine.load()
        fake_irodori.sound = np.full((1, 4800), 0.1, dtype=np.float32)
        forms = [{"text": "あ", "lift_db": 6}, {"text": "いい"}]
        alone = [engine.synthesize(form)[0] for form in forms]
        together, _ = engine.synthesize_batch(forms)
        for voices in (alone, together):
            assert [float(voice.max()) for voice in voices] == pytest.approx([0.1995, 0.1], abs=0.001)

    def test_the_end_of_a_whisper_is_not_cut(self, fake_irodori):
        """小さい言葉のあとの短い「す」は、離れて付いた音ではない。持ち上げてから見るので、切られない。"""
        engine = engine_v5.V5Engine()
        engine.load()
        loud, quiet = np.full(2400, 0.8, dtype=np.float32), np.full(24000, 0.01, dtype=np.float32)
        fake_irodori.sound = np.concatenate([loud, quiet, loud])[None, :]
        assert len(engine.synthesize({"text": "ささやきです", "lift_db": 16})[0]) == 28800

    def test_only_warnings_of_the_body_are_logged(self, fake_irodori, caplog):
        engine = engine_v5.V5Engine()
        engine.load()
        fake_irodori.messages[:] = ["info: いつもの知らせ", "warning: 文が長すぎます"]
        with caplog.at_level(logging.INFO, logger="irodori_server"):
            engine.synthesize({"text": "はい"})
        assert [record.getMessage() for record in caplog.records] == ["irodori: warning: 文が長すぎます"]


class TestVdEngine:
    def test_the_request_is_as_before(self, fake_irodori):
        """この版の頼み方は、同じサーバを使う道具との約束なので、変えない。"""
        form = {"mode": "vd", "text": "はい。🤭", "caption": "声。", "ref_wav": "a.wav", "duration_scale": 0.9,
                "num_steps": 24, "t_schedule_mode": "sway", "cfg_scale_speaker": 5.0, "seed": 3, "seconds": 2.16,
                "v5": {"text": "x"}}
        assert vars(engine_vd.build_request(form)) == {
            "text": "はい。🤭", "caption": "声。", "ref_wav": "a.wav", "no_ref": False, "duration_scale": 0.9,
            "num_steps": 24, "t_schedule_mode": "sway", "cfg_scale_speaker": 5.0, "seed": 3, "seconds": 2.16,
        }

    def test_caption_is_required(self, fake_irodori):
        with pytest.raises(ValueError, match="caption"):
            engine_vd.build_request({"text": "はい。"})

    def test_the_revision_of_the_weights_is_known(self, fake_irodori):
        engine = engine_vd.VdEngine()
        engine.load()
        assert engine.weights == "rev123"


class TestLiftQuietParts:
    def test_quiet_words_come_up_and_a_loud_breath_is_held(self):
        """0.01 の大きさで話す間に、0.9 の「サ」が 0.1 秒はさまる。"""
        audio = np.full(_SR, 0.01, dtype=np.float32)
        audio[20000:24800] = 0.9
        lifted = audio_out.lift_quiet_parts(audio, _SR, 16)
        assert lifted[:17000] == pytest.approx(0.0631, abs=0.0001)  # 16 dB = 6.31 倍
        assert lifted[20000:24800] == pytest.approx(0.5) and lifted.dtype == np.float32

    def test_no_sound_goes_over_the_limit(self):
        """大きさが急に変わる音でも、変わり目で上限を超えない。"""
        rng = np.random.default_rng(1)
        steps = np.repeat(rng.choice([0.001, 0.03, 0.4, 1.0], 400), rng.integers(20, 900, 400))
        audio = (steps * rng.choice([-1.0, 1.0], len(steps))).astype(np.float32)
        assert 0.49 < np.abs(audio_out.lift_quiet_parts(audio, _SR, 20)).max() <= 0.5 + 1e-6

    def test_both_channels_change_together(self):
        """左右で倍率がちがうと、声の位置が動いて聞こえる。"""
        audio = np.stack([np.full(4800, 0.9), np.full(4800, 0.09)], axis=1).astype(np.float32)
        assert audio_out.lift_quiet_parts(audio, _SR, 12)[2400] == pytest.approx([0.5, 0.05])

    @pytest.mark.parametrize("samples,lift", [([0.5], 0), ([], 12)])
    def test_nothing_to_lift(self, samples, lift):
        audio = np.array(samples, dtype=np.float32)
        assert audio_out.lift_quiet_parts(audio, _SR, lift) is audio


class TestDropTrailingBlip:
    @staticmethod
    def _sound(*parts) -> np.ndarray:
        """(秒, 大きさ) を並べた音。大きさ 0 は無音。"""
        return np.concatenate([
            level * np.sin(np.arange(int(sec * _SR)) * 0.05).astype(np.float32) for sec, level in parts
        ])

    def test_a_short_sound_far_behind_the_voice_is_cut(self):
        audio = self._sound((1.0, 0.5), (1.2, 0), (0.01, 0.2), (0.05, 0))
        cut = audio_out.drop_trailing_blip(audio, _SR)
        assert len(cut) / _SR == pytest.approx(1.3, abs=0.01)  # 声の後ろに 0.3 秒の無音を残す
        assert np.array_equal(cut, audio[: len(cut)])

    def test_two_short_sounds_in_a_row_are_cut_together(self):
        """0.03 秒の音が 2 つ続くことがある。最後の 1 つだけを見ると、手前の音がすぐ近くにあるので、両方残る。"""
        audio = self._sound((1.0, 0.5), (1.0, 0), (0.03, 0.5), (0.03, 0), (0.03, 0.5), (0.02, 0))
        assert len(audio_out.drop_trailing_blip(audio, _SR)) / _SR == pytest.approx(1.3, abs=0.01)

    def test_the_silence_left_never_reaches_the_cut_sound(self):
        audio = self._sound((1.0, 0.5), (0.31, 0), (0.05, 0.5))
        cut = audio_out.drop_trailing_blip(audio, _SR)
        assert np.abs(cut[int(1.0 * _SR):]).max() == 0

    @pytest.mark.parametrize("parts", [
        ((1.0, 0.5), (0.4, 0)),                               # ふつうの声
        ((1.0, 0.5), (0.5, 0), (0.12, 0.3), (0.1, 0)),        # 離れていても、1 拍より長い ("…ね")
        ((1.0, 0.5), (0.2, 0), (0.05, 0.3), (0.1, 0)),        # 短くても、すぐ後ろ (つまる音の後など)
        ((1.0, 0.5), (0.5, 0), (0.04, 0.3), (0.05, 0), (0.04, 0.3)),  # 離れていても、合わせて 1 拍より長い
        ((0.05, 0.5), (0.4, 0)),                              # 音が 1 つだけ
        ((1.0, 0.0),),                                        # 無音
        ((0.001, 0.5),),                                      # 1 こまに満たない
    ])
    def test_everything_else_is_left_alone(self, parts):
        audio = self._sound(*parts)
        assert audio_out.drop_trailing_blip(audio, _SR) is audio

    def test_two_channels(self):
        one = self._sound((1.0, 0.5), (1.0, 0), (0.01, 0.3))
        cut = audio_out.drop_trailing_blip(np.stack([one, one], axis=1), _SR)
        assert cut.shape[1] == 2 and len(cut) / _SR == pytest.approx(1.3, abs=0.01)
