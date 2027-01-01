"""
irodori_server.py — Irodori-TTS サイドカー HTTP サーバ

責務:
  - 重い irodori-tts (torch + CUDA + git 依存) を L2 本体から切り離し、
    別プロセス (irodori の uv venv) で常駐させる。
  - モデルを起動時に 1 回ロードしてウォーム保持し、L2 からの HTTP 合成要求に
    低レイテンシで応答する (実測 ~0.6s/合成 @ RTX 5090)。
  - キャラクター / 感情ロジックは一切持たない「generic な TTS エンドポイント」に
    徹する。声の同一性 (見本の声 / 種) も感情 (話し方の説明、タグ、絵文字) も呼出側
    (L2 の tts._call_irodori) が組み立てて送ってくる。これにより本サーバは他ツール
    からも再利用できる (疎結合・高凝集)。

【なぜ HTTP サイドカーか】
  irodori は torch 2.10 + CUDA + git 依存 (dacvae / silentcipher) の重いスタックで
  独自の uv venv を持つ。軽量な L2 (Python 3.12 / stdlib 中心) にこれを混ぜると uv
  解決が脆くなり GPU メモリも常時占有する。VOICEVOX が Docker コンテナ + HTTP で
  分離されているのと同じ発想で、irodori も別プロセス + HTTP で疎結合にする。

【動かせる版】 1 つのプロセスで動かすのは 1 つだけ (版ごとに Python も部品もちがうため)
  "v5" : Irodori-TTS-v5-Small。既定。項目は engine_v5.py
  "vd" : ひとつ前の版 (Irodori-TTS-600M-v3-VoiceDesign)。項目は engine_vd.py

【エンドポイント】
  GET  /health     → {"status":"ok","models":["v5"],"version":{"code":"…","weights":"…"},
                      "gpu_memory":{"now_gb":3.6,"max_gb":6.7},"full_speed":true}
                     (答えが返る = モデルのロード完了)
  POST /synthesize → audio/wav (PCM16) bytes。X-Sample-Rate ヘッダに 48000 を付与。
       {"mode": "v5", …v5 の項目…}
       {"mode": "vd", …vd の項目…}
       {"mode": "vd", …vd の項目…, "v5": {…v5 の項目…}}   ← 両方の版の頼み方を 1 つに入れた形
       両方を入れて送ると、サーバが自分の版の分だけを使う。どちらの版で話すかが、どちらのサーバを
       立てたかだけで決まるので、版を戻すときに、頼む側の設定も再起動も要らない。
  POST /synthesize_batch → {"mode": "…", "requests": [ …上と同じ項目… ]}
       返す形は {"sample_rate": 48000, "wavs": ["<base64 の WAV>", …]}

【起動方法】
  scripts/run_irodori_sidecar.ps1 から起動するのが通常。直接起動する場合:

    $env:HF_HOME = "T:\\irodori-tts\\hf-cache"
    uv run --directory "T:\\irodori-tts\\Irodori-TTS-v5" --no-sync `
      python <repo>/aibyss-lab-lounge/sidecar/irodori_server.py `
      --port 18080 --models v5 --repo "T:\\irodori-tts\\Irodori-TTS-v5"

  irodori_tts パッケージは --repo のフォルダから import する。weights は HF_HOME (= hf-cache) からロードされる。
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import socket
import subprocess
import sys
import time
import traceback
from concurrent.futures import Future, ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import gpu_memory
from audio_out import wav_bytes
from engine_v5 import V5Engine
from engine_vd import VdEngine

# L2 の部品を 1 つだけ使う (標準ライブラリだけで書いてあるので、irodori の Python でも動く)。
# WHY 後ろに足す: 名前がぶつかったときに、irodori の部品を先に見つけさせるため
sys.path.append(str(Path(__file__).resolve().parents[1] / "src"))
from lab_lounge import qos  # noqa: E402

logger = logging.getLogger("irodori_server")

_ENGINES = {engine.name: engine for engine in (V5Engine, VdEngine)}


class BadRequest(ValueError):
    """依頼の形がおかしい。400 で、理由を添えて返す。"""


def pick_form(payload: dict, engine_name: str) -> dict:
    """依頼の中から、動かしている版の頼み方だけを取り出す。

    Args:
        payload:     依頼の JSON
        engine_name: 動かしている版 ("v5" / "vd")

    Raises:
        BadRequest: この版の頼み方が入っていないか、読む文が空
    """
    mode = str(payload.get("mode", "")).strip().lower()
    form = payload if mode == engine_name else payload.get(engine_name)
    if not isinstance(form, dict):
        raise BadRequest(
            f"この依頼には {engine_name} の頼み方がありません (mode={mode!r})。"
            f"いま動いているのは {engine_name} です。ほかの版に頼むときは、"
            "run_irodori_sidecar.ps1 -Models <版> で立て直してください"
        )
    text = form.get("text")
    if not text or not str(text).strip():
        raise BadRequest("text is required and must be non-empty")
    return form


class _Handler(BaseHTTPRequestHandler):
    """irodori サイドカーのリクエストハンドラ。声づくりは server.make / make_batch に任せる。"""

    # アクセスログを logging 経由に統一 (デフォルトの stderr 直書きを抑制)。
    def log_message(self, fmt: str, *args) -> None:  # noqa: A003
        logger.debug("%s - %s", self.address_string(), fmt % args)

    # ── ヘルパ ──────────────────────────────────────────────
    def _send(self, code: int, body: bytes, headers: dict) -> None:
        self.send_response(code)
        for name, value in headers.items():
            self.send_header(name, value)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, code: int, payload: dict) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send(code, body, {"Content-Type": "application/json; charset=utf-8"})

    # ── GET /health ─────────────────────────────────────────
    def do_GET(self) -> None:  # noqa: N802
        if self.path.rstrip("/") in ("/health", ""):
            self._send_json(200, {
                "status": "ok", "models": [self.server.engine.name], "version": self.server.version,
                "gpu_memory": gpu_memory.usage(), "full_speed": qos.is_full_speed(),
            })
        else:
            self._send_json(404, {"error": f"unknown path: {self.path}"})

    # ── POST /synthesize（単発）/ /synthesize_batch（まとめて）──────────────
    def do_POST(self) -> None:  # noqa: N802
        path = self.path.rstrip("/")
        try:
            length = int(self.headers.get("Content-Length", "0"))
            # 宛先が違うときも、本文は読み切ってから答える。
            # WHY: 読み残したまま閉じると、Windows では、答えが届く前に接続が切れることがある。
            raw = self.rfile.read(length) if length > 0 else b""
            if path not in ("/synthesize", "/synthesize_batch"):
                self._send_json(404, {"error": f"unknown path: {self.path}"})
                return
            payload = json.loads(raw.decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("the body must be a JSON object")
        except ValueError as exc:  # JSON の誤りも、文字コードの誤りも ValueError の仲間
            self._send_json(400, {"error": f"invalid JSON body: {exc}"})
            return

        try:
            body, headers = self._single(payload) if path == "/synthesize" else self._batch(payload)
        except BadRequest as exc:
            self._send_json(400, {"error": str(exc)})
            return
        except Exception as exc:  # noqa: BLE001 — どんな失敗も 500 で返し配信を止めない
            logger.exception("合成失敗 (%s, 版=%s)", path, self.server.engine.name)
            self._send_json(500, {"error": f"{type(exc).__name__}: {exc}"})
            return
        self._send(200, body, headers)

    def _single(self, payload: dict) -> tuple[bytes, dict]:
        """/synthesize の答え (WAV のバイト列, ヘッダ) を作る。"""
        form = pick_form(payload, self.server.engine.name)
        wav, sample_rate, synth_sec = self.server.make(form)
        logger.info(
            "synth ok: mode=%s chars=%d wav=%d bytes synth=%.3fs",
            self.server.engine.name, len(str(form["text"])), len(wav), synth_sec,
        )
        return wav, {"Content-Type": "audio/wav", "X-Sample-Rate": str(sample_rate)}

    def _batch(self, payload: dict) -> tuple[bytes, dict]:
        """/synthesize_batch の答え (JSON のバイト列, ヘッダ) を作る。"""
        requests = payload.get("requests")
        if not isinstance(requests, list) or not requests:
            raise BadRequest("requests must be a non-empty list")
        forms = []
        for index, request in enumerate(requests):
            if not isinstance(request, dict):
                raise BadRequest(f"requests[{index}] must be a JSON object")
            try:
                # 版は、外側の mode か、1 件ずつの mode で指定する
                forms.append(pick_form({"mode": payload.get("mode", ""), **request}, self.server.engine.name))
            except BadRequest as exc:
                raise BadRequest(f"requests[{index}]: {exc}") from exc
        wavs, sample_rate, synth_sec = self.server.make_batch(forms)
        logger.info(
            "synth_batch ok: mode=%s n=%d wav=%d bytes synth=%.3fs (%.3fs/item)",
            self.server.engine.name, len(forms), sum(len(w) for w in wavs), synth_sec, synth_sec / len(forms),
        )
        body = {"sample_rate": sample_rate, "wavs": [base64.b64encode(w).decode("ascii") for w in wavs]}
        return json.dumps(body).encode("ascii"), {"Content-Type": "application/json; charset=utf-8"}


class _IrodoriServer(ThreadingHTTPServer):
    """声の部品 (engine) を 1 つ持つ HTTP サーバ。

    受け答えは依頼ごとのスレッドで行うので、声を作っている間も /health は待たされない。声づくりだけは、
    決まった 1 本のスレッド (worker) へ渡す。GPU の仕事はどのみち 1 つずつで、v5 は、作るスレッドが毎回
    変わると遅くなるため (理由と数字は V5Engine)。
    """

    daemon_threads = True
    # WHY Windows では False: Windows の「使い回し」は、ほかのサーバが待ち受けているポートにも 2 つ目を立てられる。
    #     依頼は 1 つ目へ行き続けるので、前の版を止め忘れると、立て直しても声が替わらない。
    allow_reuse_address = os.name != "nt"

    def __init__(self, addr, engine, worker: ThreadPoolExecutor, version: dict):
        super().__init__(addr, _Handler)
        self.engine = engine
        self.version = version
        self._worker = worker

    def _on_worker(self, work):
        """work を声づくりのスレッドで行って、結果を返す。答えを渡したら、続けて GPU メモリの後片づけをする。

        WHY 答えが先: 後片づけの時間 (10〜20 ミリ秒) を、声を待っている側に待たせない。
        WHY 続けて: 別の仕事として後から頼むと、先に並んでいた声が間に入り、前の声の分を持ったまま次を作る。
        """
        answer = Future()

        def work_then_clean():
            try:
                answer.set_result(work())
            except BaseException as exc:  # noqa: BLE001 — 待っている側で、同じ例外を上げる
                # WHY: 例外は、止まった場所の変数 (GPU にある、作りかけの声) をつかんだまま渡っていく。
                #      ここで手放さないと、GPU メモリが足りなくて失敗したときに限って、返せない。
                traceback.clear_frames(exc.__traceback__)
                answer.set_exception(exc)
            gpu_memory.free_unused()

        self._worker.submit(work_then_clean)
        return answer.result()

    def make(self, form: dict) -> tuple[bytes, int, float]:
        """1 件を声にして (WAV, サンプルレート, かかった秒数) を返す。順番待ちの時間は秒数に入れない。"""

        def work():
            started = time.perf_counter()
            audio, sample_rate = self.engine.synthesize(form)
            return wav_bytes(audio, sample_rate), sample_rate, time.perf_counter() - started

        return self._on_worker(work)

    def make_batch(self, forms: list[dict]) -> tuple[list[bytes], int, float]:
        """複数の依頼をまとめて声にして (WAV のリスト, サンプルレート, かかった秒数) を、依頼の順で返す。"""

        def work():
            started = time.perf_counter()
            audios, sample_rate = self.engine.synthesize_batch(forms)
            return [wav_bytes(a, sample_rate) for a in audios], sample_rate, time.perf_counter() - started

        return self._on_worker(work)


def port_problem(host: str, port: int) -> str:
    """このポートで待ち受けられない理由を返す。待ち受けられるなら空文字。

    WHY: モデルを読み込んだ後 (数十秒後) ではなく、起動してすぐ知らせる。
    """
    with socket.socket() as probe:
        if os.name != "nt":  # 止めた直後のポートを「使用中」と間違えない (Windows では要らない)
            probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            probe.bind((host, port))
        except OSError as exc:
            return str(exc)
    return ""


def repo_commit(repo: str) -> str:
    """irodori の本体が、どの commit かを返す。git が無いか、git の管理の外なら空文字。"""
    try:
        done = subprocess.run(
            ["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10, check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout.strip()


def _use_utf8_console() -> None:
    """ログを UTF-8 で出す。Windows の画面は既定が cp932 で、別ウィンドウの日本語のログが化けるため。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:  # noqa: BLE001 — 特殊なストリームでも起動は続ける
            pass


def main() -> None:
    _use_utf8_console()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")

    parser = argparse.ArgumentParser(description="Irodori-TTS sidecar HTTP server")
    parser.add_argument("--host", default="127.0.0.1", help="bind host (既定 127.0.0.1 = localhost のみ)")
    parser.add_argument("--port", type=int, default=18080, help="bind port (既定 18080)")
    parser.add_argument("--models", default="v5", type=str.lower, choices=sorted(_ENGINES),
                        help="動かす版。1 つだけ (既定 v5。vd はひとつ前の版)")
    parser.add_argument("--repo", default="", help="irodori の本体のフォルダ (省くと、版ごとの環境変数か既定の場所)")
    args = parser.parse_args()

    engine = _ENGINES[args.models]()
    repo = args.repo or os.environ.get(engine.repo_env) or engine.default_repo
    if not Path(repo).is_dir():
        parser.error(f"irodori の本体が見つかりません: {repo} ({engine.repo_env} か --repo で指定)")
    problem = port_problem(args.host, args.port)
    if problem:
        parser.error(f"ポート {args.port} で待ち受けられません。先に動いているサイドカーがあれば、止めてください ({problem})")
    # 本スクリプトは L2 リポにあり、irodori_tts は別のフォルダにあるので、import できるようにする
    # (uv run --directory でも、import の探し先には載らない)。
    sys.path.insert(0, repo)

    if qos.keep_full_speed() is False:
        logger.warning("Windows に「後ろの窓でも遅くしない」と伝えられませんでした。ゲームの後ろでは、声づくりが遅くなることがあります")
    logger.info("HF_HOME=%s", os.environ.get("HF_HOME", "(未設定)"))
    logger.info("版: %s、本体: %s", engine.name, repo)
    code = repo_commit(repo)
    if engine.tested_code and code != engine.tested_code:
        logger.warning(
            "irodori の本体が、声を確かめた版とちがいます (確かめた版 %s、いま %s)。同じ設定でも声が変わることがあります",
            engine.tested_code[:7], code[:7] or "不明",
        )

    worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="irodori-voice")
    started = time.perf_counter()
    logger.info("モデルロード中 (cuda / bf16)...")
    worker.submit(engine.load).result()
    logger.info("ロードと慣らしが完了 (%.1f 秒)", time.perf_counter() - started)

    server = _IrodoriServer((args.host, args.port), engine, worker, {"code": code, "weights": engine.weights})
    logger.info("════════════════════════════════════════════════════")
    logger.info(" Irodori-TTS サイドカー起動完了")
    logger.info("   listening : http://%s:%d", args.host, args.port)
    logger.info("   model     : %s (本体 %s、重み %s)", engine.name, code[:7] or "不明", engine.weights[:7] or "不明")
    logger.info("   health    : GET  /health")
    logger.info("   synth     : POST /synthesize")
    logger.info("════════════════════════════════════════════════════")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info("停止要求を受信。シャットダウンします。")
    finally:
        server.server_close()
        worker.shutdown(wait=False, cancel_futures=True)


if __name__ == "__main__":
    main()
