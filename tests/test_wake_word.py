"""
test_wake_word.py — ウェイクワード検知のテスト

pvporcupine をモックして、キャラクターマッピングとエラーハンドリングを検証する。
"""

import contextlib
import logging
import queue
import sys
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from lab_lounge.wake_word import (
    WakeWordResult,
    _create_vad_checker,
    _find_keyword_paths,
    _get_platform_suffix,
    _get_vad_backend,
    _DEFAULT_FRAME_SAMPLES,
    _DEFAULT_SILENCE_FRAMES,
    _WEBRTC_FRAME_SAMPLES,
    _WEBRTC_SILENCE_FRAMES,
)


class TestFindKeywordPaths:
    @pytest.fixture
    def model_dir(self, tmp_path):
        """全キャラの .ppn を空ファイルで置いたディレクトリを返す。

        WHY: 実物の porcupine/ は git に入らない。置いてある人だけ流れるテストにすると、
             新しい clone では skip になり、同じテストの結果が手元と食い違う。
             _find_keyword_paths はファイルの有無しか見ないので、空ファイルで足りる。
        """
        from lab_lounge.characters import get_all_characters

        for character in get_all_characters():
            if character.porcupine_model:
                (tmp_path / character.porcupine_model).touch()
        return tmp_path

    def test_finds_existing_models(self, model_dir):
        """porcupine ディレクトリに .ppn ファイルがあればリストに含まれる。"""
        from lab_lounge.characters import get_all_characters

        chars = get_all_characters()
        entries = _find_keyword_paths(chars, model_dir)
        slugs = [c.slug for c, _ in entries]

        assert slugs == [c.slug for c in chars if c.porcupine_model]
        assert "octamaid" in slugs

    def test_skips_missing_models(self, tmp_path):
        """存在しないディレクトリではモデルが見つからない。"""
        from lab_lounge.characters import get_all_characters

        chars = get_all_characters()
        entries = _find_keyword_paths(chars, tmp_path)
        assert len(entries) == 0

    def test_ruka_has_no_model(self, model_dir):
        """ruka は porcupine_model=None なので常にスキップ。"""
        from lab_lounge.characters import get_all_characters

        chars = get_all_characters()
        entries = _find_keyword_paths(chars, model_dir)
        slugs = [c.slug for c, _ in entries]
        assert "ruka" not in slugs


class TestGetPlatformSuffix:
    def test_returns_string(self):
        suffix = _get_platform_suffix()
        assert suffix in ("windows", "mac", "linux")


class TestPorcupineListenerInit:
    def test_missing_access_key_raises(self, monkeypatch):
        """アクセスキーなしで ValueError。"""
        monkeypatch.delenv("L2_PORCUPINE_ACCESS_KEY", raising=False)
        from lab_lounge.wake_word import PorcupineListener

        with pytest.raises((ValueError, ImportError)):
            PorcupineListener(access_key="")


class TestWakeWordResult:
    def test_dataclass(self):
        result = WakeWordResult(
            keyword="ミミ様",
            character_slug="mimi",
            keyword_index=0,
        )
        assert result.keyword == "ミミ様"
        assert result.character_slug == "mimi"
        assert result.keyword_index == 0


class TestWakeWordResultTranscript:
    def test_transcript_defaults_to_none(self):
        result = WakeWordResult(keyword="ミミ様", character_slug="mimi", keyword_index=0)
        assert result.transcript is None

    def test_transcript_can_be_set(self):
        result = WakeWordResult("ミミ様", "mimi", 0, transcript="ミミ様、こんにちは")
        assert result.transcript == "ミミ様、こんにちは"

    def test_frozen_dataclass_immutable(self):
        result = WakeWordResult("ミミ様", "mimi", 0)
        with pytest.raises(Exception):
            result.transcript = "x"  # type: ignore[misc]


# ═══════════════════════════════════════════════════════════════════
# VAD バックエンド選択 + ファクトリ
# ═══════════════════════════════════════════════════════════════════


class TestGetVadBackend:
    """_get_vad_backend() の env 制御テスト。"""

    def test_default_returns_rms(self, monkeypatch):
        monkeypatch.delenv("L2_VAD_BACKEND", raising=False)
        assert _get_vad_backend() == "rms"

    def test_webrtc_when_env_set(self, monkeypatch):
        monkeypatch.setenv("L2_VAD_BACKEND", "webrtc")
        assert _get_vad_backend() == "webrtc"

    def test_arbitrary_value_returned_as_is(self, monkeypatch):
        """env はそのまま返す (バリデーションは下流の責任)。"""
        monkeypatch.setenv("L2_VAD_BACKEND", "unknown_backend")
        assert _get_vad_backend() == "unknown_backend"


def _make_mock_webrtcvad(*, is_speech_returns: bool = True) -> MagicMock:
    """webrtcvad モジュールのモックを作成する。"""
    mock_vad_instance = MagicMock()
    mock_vad_instance.is_speech.return_value = is_speech_returns

    mock_webrtcvad = MagicMock()
    mock_webrtcvad.Vad = MagicMock(return_value=mock_vad_instance)
    return mock_webrtcvad


class TestCreateVadCheckerRMS:
    """_create_vad_checker('rms', ...) の戻り値検証。"""

    def test_returns_512_frame_samples(self):
        is_speech, frame_samples, silence_frames = _create_vad_checker("rms", 0.01)
        assert frame_samples == _DEFAULT_FRAME_SAMPLES
        assert frame_samples == 512

    def test_returns_24_silence_frames(self):
        is_speech, frame_samples, silence_frames = _create_vad_checker("rms", 0.01)
        assert silence_frames == _DEFAULT_SILENCE_FRAMES
        assert silence_frames == 24

    def test_rms_checker_detects_loud_and_silent_frames(self):
        """実 numpy で RMS 計算。閾値 0.01 で 800 値は超え、0 値は超えない。"""
        is_speech, _, _ = _create_vad_checker("rms", 0.01)
        # 値 800 → RMS ≈ 800/32768 ≈ 0.0244 > 0.01 → True
        loud = np.full(512, 800, dtype=np.int16)
        assert is_speech(loud) is True
        # 値 0 → RMS = 0 < 0.01 → False
        silent = np.zeros(512, dtype=np.int16)
        assert is_speech(silent) is False


class TestCreateVadCheckerWebRTC:
    """_create_vad_checker('webrtc', ...) の戻り値検証 (webrtcvad モック使用)。"""

    def test_returns_320_frame_samples(self):
        mock_webrtcvad = _make_mock_webrtcvad()
        with patch.dict(sys.modules, {"webrtcvad": mock_webrtcvad}):
            _, frame_samples, _ = _create_vad_checker("webrtc", 0.01)
        assert frame_samples == _WEBRTC_FRAME_SAMPLES
        assert frame_samples == 320

    def test_returns_75_silence_frames(self):
        mock_webrtcvad = _make_mock_webrtcvad()
        with patch.dict(sys.modules, {"webrtcvad": mock_webrtcvad}):
            _, _, silence_frames = _create_vad_checker("webrtc", 0.01)
        assert silence_frames == _WEBRTC_SILENCE_FRAMES
        assert silence_frames == 75

    def test_aggressiveness_default_2(self, monkeypatch):
        """L2_VAD_AGGRESSIVENESS 未設定で webrtcvad.Vad(2)。"""
        monkeypatch.delenv("L2_VAD_AGGRESSIVENESS", raising=False)
        mock_webrtcvad = _make_mock_webrtcvad()
        with patch.dict(sys.modules, {"webrtcvad": mock_webrtcvad}):
            _create_vad_checker("webrtc", 0.01)
        mock_webrtcvad.Vad.assert_called_once_with(2)

    def test_aggressiveness_from_env(self, monkeypatch):
        """L2_VAD_AGGRESSIVENESS=3 で webrtcvad.Vad(3)。"""
        monkeypatch.setenv("L2_VAD_AGGRESSIVENESS", "3")
        mock_webrtcvad = _make_mock_webrtcvad()
        with patch.dict(sys.modules, {"webrtcvad": mock_webrtcvad}):
            _create_vad_checker("webrtc", 0.01)
        mock_webrtcvad.Vad.assert_called_once_with(3)

    def test_webrtc_checker_calls_vad_is_speech(self):
        """is_speech() がモック VAD オブジェクトの is_speech() に委譲される。"""
        mock_webrtcvad = _make_mock_webrtcvad(is_speech_returns=True)
        with patch.dict(sys.modules, {"webrtcvad": mock_webrtcvad}):
            is_speech, _, _ = _create_vad_checker("webrtc", 0.01)

        # is_speech 呼び出し
        pcm = np.zeros(320, dtype=np.int16)
        result = is_speech(pcm)

        assert result is True
        mock_vad = mock_webrtcvad.Vad.return_value
        mock_vad.is_speech.assert_called_once()
        # bytes と sample_rate=16000 が渡される
        call_args = mock_vad.is_speech.call_args
        assert isinstance(call_args.args[0], bytes)
        assert call_args.kwargs.get("sample_rate") == 16000


class TestVadFallback:
    """webrtcvad 未インストール時の RMS フォールバック検証。"""

    def test_webrtc_falls_back_to_rms_on_import_error(self):
        """webrtcvad import 失敗 → RMS パラメータ (512/24) を返す。"""
        import builtins
        real_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name == "webrtcvad":
                raise ImportError("mocked: webrtcvad not installed")
            return real_import(name, *args, **kwargs)

        with patch.object(builtins, "__import__", side_effect=mock_import):
            _, frame_samples, silence_frames = _create_vad_checker("webrtc", 0.01)

        # RMS パラメータにフォールバック
        assert frame_samples == _DEFAULT_FRAME_SAMPLES
        assert silence_frames == _DEFAULT_SILENCE_FRAMES

    def test_fallback_logs_warning(self, caplog):
        """フォールバック時に warning ログが出る。"""
        import builtins
        real_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name == "webrtcvad":
                raise ImportError("mocked: webrtcvad not installed")
            return real_import(name, *args, **kwargs)

        with patch.object(builtins, "__import__", side_effect=mock_import):
            with caplog.at_level(logging.WARNING, logger="lab_lounge.wake_word"):
                _create_vad_checker("webrtc", 0.01)

        warning_msgs = [
            r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING
        ]
        assert any("webrtcvad" in m for m in warning_msgs)


# ─── BackgroundContinuousListener (Block 0) ──────────────────────


def _make_mock_sounddevice():
    """sounddevice のモック。InputStream の read() は silent PCM を返す
    (onset 未検知 → segment 生成なし → STT 呼ばれず副作用なし)。"""
    mock_sd = MagicMock()
    mock_stream = MagicMock()
    mock_stream.__enter__ = MagicMock(return_value=mock_stream)
    mock_stream.__exit__ = MagicMock(return_value=None)
    silent_pcm = np.zeros((_DEFAULT_FRAME_SAMPLES, 1), dtype=np.int16)
    mock_stream.read.return_value = (silent_pcm, False)
    mock_sd.InputStream.return_value = mock_stream
    return mock_sd


class TestBackgroundContinuousListenerInit:
    """初期化系テスト (スレッド起動なし)。"""

    def test_buffer_property_is_transcript_buffer(self):
        from lab_lounge.transcript_buffer import TranscriptBuffer
        from lab_lounge.wake_word import BackgroundContinuousListener
        listener = BackgroundContinuousListener()
        assert isinstance(listener.buffer, TranscriptBuffer)

    def test_initial_no_thread(self):
        from lab_lounge.wake_word import BackgroundContinuousListener
        listener = BackgroundContinuousListener()
        assert listener._thread is None

    def test_initial_routing_not_paused(self):
        from lab_lounge.wake_word import BackgroundContinuousListener
        listener = BackgroundContinuousListener()
        assert not listener._routing_paused.is_set()

    def test_custom_window_and_max_chars(self):
        from lab_lounge.wake_word import BackgroundContinuousListener
        listener = BackgroundContinuousListener(
            context_window_sec=60.0,
            context_max_chars=500,
        )
        assert listener.buffer._window_sec == 60.0
        assert listener.buffer._max_chars == 500


class TestBackgroundContinuousListenerLifecycle:
    """start / stop / cleanup のライフサイクルテスト。

    sounddevice をモックし、silent PCM のみ返すことで実マイク入力なしで
    スレッドのライフサイクル動作を検証する (onset 検知に至らないため
    STT / numpy 演算等の重い処理は走らない)。
    """

    def test_start_starts_thread(self):
        from lab_lounge.wake_word import BackgroundContinuousListener
        import time as _time

        mock_sd = _make_mock_sounddevice()
        with patch.dict(sys.modules, {"sounddevice": mock_sd}):
            listener = BackgroundContinuousListener()
            listener.start(on_wake_detected=lambda r: None)

            _time.sleep(0.1)  # スレッドが回ることを確認する短い待機
            assert listener._thread is not None
            assert listener._thread.is_alive()

            listener.stop(timeout=2.0)

    def test_stop_terminates_thread(self):
        from lab_lounge.wake_word import BackgroundContinuousListener
        import time as _time

        mock_sd = _make_mock_sounddevice()
        with patch.dict(sys.modules, {"sounddevice": mock_sd}):
            listener = BackgroundContinuousListener()
            listener.start(on_wake_detected=lambda r: None)
            _time.sleep(0.05)
            listener.stop(timeout=2.0)
            assert listener._thread is None

    def test_double_start_raises(self):
        from lab_lounge.wake_word import BackgroundContinuousListener

        mock_sd = _make_mock_sounddevice()
        with patch.dict(sys.modules, {"sounddevice": mock_sd}):
            listener = BackgroundContinuousListener()
            listener.start(on_wake_detected=lambda r: None)
            try:
                with pytest.raises(RuntimeError, match="既に起動中"):
                    listener.start(on_wake_detected=lambda r: None)
            finally:
                listener.stop(timeout=2.0)

    def test_stop_without_start_is_noop(self):
        from lab_lounge.wake_word import BackgroundContinuousListener
        listener = BackgroundContinuousListener()
        # 例外なく動く
        listener.stop()
        assert listener._thread is None

    def test_cleanup_stops_and_clears_buffer(self):
        from lab_lounge.transcript_buffer import TranscriptSegment
        from lab_lounge.wake_word import BackgroundContinuousListener

        mock_sd = _make_mock_sounddevice()
        with patch.dict(sys.modules, {"sounddevice": mock_sd}):
            listener = BackgroundContinuousListener()
            listener.start(on_wake_detected=lambda r: None)

            # buffer に直接 segment を入れて、cleanup で消えることを確認
            listener.buffer.add(TranscriptSegment(
                text="前のテスト残骸", timestamp=100.0, duration_ms=500,
            ))
            assert len(listener.buffer) == 1

            listener.cleanup()
            assert listener._thread is None
            assert len(listener.buffer) == 0


class _HandFedMic:
    """テストが 1 コマずつ渡すマイク。読む側が追いつかなければ、feed() が時間切れ (queue.Full) で落ちる。"""

    def __init__(self):
        self._hand: queue.Queue = queue.Queue(maxsize=1)

    def __enter__(self):
        return self

    def __exit__(self, *_exc):
        return None

    def read(self, _frame_samples):
        item = self._hand.get()
        if isinstance(item, Exception):
            raise item
        return np.full((_DEFAULT_FRAME_SAMPLES, 1), item, dtype=np.int16), False

    def feed(self, *levels, timeout=5.0):
        """音の大きさの列を渡す (0 は無音)。大きさをコマごとに変えておくと、どこから録れたかが分かる。"""
        for level in levels:
            self._hand.put(level, timeout=timeout)


class TestMicKeepsListening:
    """文字起こしと判定の間も、マイクを読み続ける (_SteadyMic)。"""

    SILENCE = (0,) * _DEFAULT_SILENCE_FRAMES

    @pytest.fixture
    def mic(self, monkeypatch):
        mic = _HandFedMic()
        monkeypatch.setitem(sys.modules, "sounddevice", SimpleNamespace(InputStream=lambda **_settings: mic))
        return mic

    @staticmethod
    def _stop(listener, mic, **options):
        """リスナーを止める。止まるまで、マイクは音を届け続ける。"""
        stopping = threading.Thread(target=listener.stop, kwargs=options)
        stopping.start()
        while stopping.is_alive():
            with contextlib.suppress(queue.Full):  # 読む糸が先に終われば、受け取る人がいない
                mic.feed(0, timeout=0.01)

    @staticmethod
    def _is_reading():
        return "BackgroundContinuousListener-mic" in [thread.name for thread in threading.enumerate()]

    @pytest.fixture
    def stuck(self, monkeypatch, mic):
        """1 つめの発話の判定で止まっているリスナー。go_on を立てると進む。"""
        import soundfile as sf
        from lab_lounge import wake_word

        recorded: queue.Queue = queue.Queue()
        judging, go_on = threading.Event(), threading.Event()

        def transcribe(path, **_options):
            recorded.put(sf.read(path, dtype="int16")[0][::_DEFAULT_FRAME_SAMPLES].tolist())  # コマごとの大きさ
            return SimpleNamespace(text="作った発話", duration_ms=1000)

        def judge(*_args, **_options):
            judging.set()
            assert go_on.wait(30)

        monkeypatch.setattr(wake_word, "_stt", SimpleNamespace(transcribe_audio_file=transcribe))
        listener = wake_word.BackgroundContinuousListener()
        listener.start(on_wake_detected=lambda _result: None, on_segment_added=judge)
        thread = listener._thread
        try:
            mic.feed(*range(5001, 5021), *self.SILENCE)
            assert judging.wait(10)
            yield SimpleNamespace(listener=listener, recorded=recorded, go_on=go_on)
        finally:
            go_on.set()
            self._stop(listener, mic)
            thread.join(10)

    def test_speech_that_starts_during_the_judgement_keeps_its_beginning(self, stuck, mic):
        """判定を待っている間に話し始めても、次の発話は頭から録れる。"""
        mic.feed(*range(7001, 7021), *self.SILENCE)
        stuck.go_on.set()

        stuck.recorded.get(timeout=10)
        assert stuck.recorded.get(timeout=10) == [*range(7001, 7021), *self.SILENCE]

    def test_stop_ends_the_reading_while_the_judgement_is_stuck(self, stuck, mic):
        """判定が止まったままでも、stop() はマイクを読む糸を終わらせる。"""
        assert self._is_reading()
        self._stop(stuck.listener, mic, timeout=0.1)
        assert not self._is_reading()

    def test_stop_wakes_the_listener_that_waits_for_sound(self, mic, caplog):
        """音を待っているところで止めても、録音の糸は時間切れにならずに終わる。"""
        from lab_lounge.wake_word import BackgroundContinuousListener

        listener = BackgroundContinuousListener()
        listener.start(on_wake_detected=lambda _result: None)
        mic.feed(0, 0, 0)
        with caplog.at_level(logging.WARNING, logger="lab_lounge.wake_word"):
            self._stop(listener, mic)

        assert not self._is_reading()
        assert [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING] == []

    def test_old_sound_goes_first_when_the_wait_is_too_long(self, monkeypatch, mic, caplog):
        """読まれないまま上限を超えたら、古いほうから捨てて、ログに 1 回だけ残す。"""
        from lab_lounge import wake_word

        monkeypatch.setattr(wake_word._SteadyMic, "_MAX_SEC", 10 * _DEFAULT_FRAME_SAMPLES / 16000)  # 10 コマ分
        with caplog.at_level(logging.WARNING, logger="lab_lounge.wake_word"), \
                wake_word._SteadyMic(mic, _DEFAULT_FRAME_SAMPLES) as steady:
            mic.feed(*range(1, 31))
            mic.feed(RuntimeError("マイクが外れた"))
            steady._thread.join(5)
            kept = [int(steady.read(_DEFAULT_FRAME_SAMPLES)[0][0, 0]) for _ in range(9)]
            with pytest.raises(RuntimeError, match="マイクが外れた"):  # マイクの失敗は、ためた音のあとに届く
                steady.read(_DEFAULT_FRAME_SAMPLES)

        assert kept == list(range(22, 31))
        assert len([r for r in caplog.records if "マイクの音が欠けました" in r.getMessage()]) == 1

    def test_listener_ends_when_the_mic_fails(self, mic, caplog):
        """マイクが失敗したら、録音の糸は、待ち続けずに終わって理由をログに残す。"""
        from lab_lounge.wake_word import BackgroundContinuousListener

        listener = BackgroundContinuousListener()
        with caplog.at_level(logging.ERROR, logger="lab_lounge.wake_word"):
            listener.start(on_wake_detected=lambda _result: None)
            mic.feed(0, 0, RuntimeError("マイクが外れた"))
            listener._thread.join(5)

        assert not listener._thread.is_alive()
        assert any("マイクが外れた" in r.getMessage() for r in caplog.records)


class TestBackgroundContinuousListenerOnSegmentAdded:
    """on_segment_added callback の引数仕様。

    callback は ``(segment, buffer_full_text, is_call=...)`` で呼び出される。
    全文は listener が 1 回だけ取って渡す (Dispatcher が後で取り直すと、その間に中身が変わりうる)。
    """

    @pytest.mark.parametrize("text, called", [("アルカ、どう思う？", True), ("今日はいい天気だね", None)])
    def test_callback_gets_the_segment_the_full_text_and_the_call_check(self, monkeypatch, text, called):
        """足したばかりの発話、バッファの全文、呼びかけかを返す関数の 3 つが届く。名前の無い発話では、関数は None。"""
        from lab_lounge.wake_word import BackgroundContinuousListener
        from lab_lounge.transcript_buffer import TranscriptSegment

        monkeypatch.delenv("L2_USE_INTENT_GATE", raising=False)
        listener = BackgroundContinuousListener()
        received: list[tuple] = []

        def callback(segment, buffer_full_text, *, is_call):
            received.append((segment, buffer_full_text, is_call and is_call()))

        listener._on_segment_added = callback
        listener._buffer.add(TranscriptSegment(text="前の発話", timestamp=99.0, duration_ms=500))
        seg = TranscriptSegment(text=text, timestamp=100.0, duration_ms=500)
        listener._buffer.add(seg)
        listener._handle_segment(seg)

        assert received == [(seg, f"前の発話\n{text}", called)]

    def test_callback_default_is_none(self):
        """start() で on_segment_added を渡さなければ default は None (Block 0 互換)。"""
        from lab_lounge.wake_word import BackgroundContinuousListener
        listener = BackgroundContinuousListener()
        assert listener._on_segment_added is None

    def test_start_stores_on_segment_added_callback(self):
        """start(on_segment_added=...) で渡した callback がインスタンス属性に保存される。"""
        from lab_lounge.wake_word import BackgroundContinuousListener

        mock_sd = _make_mock_sounddevice()
        with patch.dict(sys.modules, {"sounddevice": mock_sd}):
            listener = BackgroundContinuousListener()
            cb = lambda seg, full_text, is_call: None
            listener.start(on_wake_detected=lambda r: None, on_segment_added=cb)
            try:
                assert listener._on_segment_added is cb
            finally:
                listener.stop(timeout=2.0)


class TestOrdinaryWordsDoNotWake:
    """花の「桜」のような、名前と同じ文字が入ったふだんの言葉で、キャラクターを起こさない。"""

    def test_talk_about_flowers_does_not_ask_the_llm(self, monkeypatch):
        """呼びかけかどうかを LLM に聞かずに、発話を残して次を待つ。"""
        from lab_lounge.transcript_buffer import TranscriptSegment
        from lab_lounge.wake_word import BackgroundContinuousListener

        monkeypatch.setenv("L2_USE_INTENT_GATE", "true")
        listener = BackgroundContinuousListener()
        woken = []
        listener._on_wake_detected = woken.append
        segment = TranscriptSegment(text="桜が咲きました", timestamp=100.0, duration_ms=500)
        listener._buffer.add(segment)
        with patch("lab_lounge.router.check_intent") as mock_check:
            listener._handle_segment(segment)
        mock_check.assert_not_called()
        assert woken == []
        assert len(listener.buffer) == 1

    def test_spelling_hint_keeps_every_name(self):
        """聞き取りに渡す綴りのヒントは、変えない（「桜」を消すと、花の話が「さくらが」と書かれやすくなる）。"""
        from lab_lounge.wake_word import _build_character_prompt

        assert "、さくらさん、八重笠さくら、さくら、桜さん、桜、オクタメイド、" in _build_character_prompt()
        assert "ミミズ" not in _build_character_prompt()


class TestBackgroundContinuousListenerSkipsWakeOnHandraiseProcessed:
    """on_segment_added が True を返した発話では、キャラクターを起こさない。

    「(キャラ名)、どうぞ」は名前を含むので、挙手の続きが始まったあとで呼びかけとしても数えると、同じ人が 2 回答える。
    """

    @pytest.fixture
    def listener(self, monkeypatch):
        """「ちさめさん、どうぞ」が 1 つたまった listener。名前があれば、LLM に聞かずに呼びかけとする。"""
        from lab_lounge.transcript_buffer import TranscriptSegment
        from lab_lounge.wake_word import BackgroundContinuousListener

        monkeypatch.delenv("L2_USE_INTENT_GATE", raising=False)
        listener = BackgroundContinuousListener()
        listener.woken = []
        listener._on_wake_detected = lambda call: listener.woken.append(call.character_slug)
        listener.segment = TranscriptSegment(text="ちさめさん、どうぞ", timestamp=100.0, duration_ms=500)
        listener._buffer.add(listener.segment)
        return listener

    @pytest.mark.parametrize("asked", [False, True])
    def test_nobody_wakes_when_callback_returns_true(self, listener, asked):
        """挙手の処理で使い切った発話では起こさず、バッファも空にする (次の発話で、名前を拾い直さないように)。

        呼びかけかどうかを先に聞いていても (asked)、使い切ったという答えのほうに従う。
        """
        listener._on_segment_added = lambda segment, full_text, is_call: (is_call() if asked else True) or True
        listener._handle_segment(listener.segment)
        assert listener.woken == []
        assert len(listener._buffer) == 0

    @pytest.mark.parametrize("answer", [False, None])
    def test_the_called_one_wakes_when_callback_leaves_it(self, listener, answer):
        """Dispatcher が触らなかった発話は、呼びかけとして見る。"""
        listener._on_segment_added = lambda segment, full_text, is_call: answer
        listener._handle_segment(listener.segment)
        assert listener.woken == ["chisame"]
        assert len(listener._buffer) == 0

    def test_the_called_one_wakes_when_callback_raises(self, listener):
        """on_segment_added が例外を投げても、呼びかけは届く。

        WHY: 挙手の側の不具合で、ふつうの応答まで止めない。
        """
        def broken(segment, full_text, is_call):
            raise RuntimeError("simulated dispatcher bug")

        listener._on_segment_added = broken
        listener._handle_segment(listener.segment)
        assert listener.woken == ["chisame"]

    def test_buffer_is_kept_when_nobody_was_called(self, listener):
        """だれも呼ばれていない発話は、文脈としてバッファに残す。"""
        from lab_lounge.transcript_buffer import TranscriptSegment

        listener._buffer.clear()
        talk = TranscriptSegment(text="今日はいい天気だね", timestamp=101.0, duration_ms=500)
        listener._buffer.add(talk)
        listener._on_segment_added = lambda segment, full_text, is_call: False
        listener._handle_segment(talk)
        assert listener.woken == []
        assert len(listener._buffer) == 1


class TestBackgroundContinuousListenerRoutingPause:
    """set_routing_paused のフラグ動作テスト (スレッド起動なし)。"""

    def test_set_routing_paused_true(self):
        from lab_lounge.wake_word import BackgroundContinuousListener
        listener = BackgroundContinuousListener()
        listener.set_routing_paused(True)
        assert listener._routing_paused.is_set()

    def test_set_routing_paused_false(self):
        from lab_lounge.wake_word import BackgroundContinuousListener
        listener = BackgroundContinuousListener()
        listener.set_routing_paused(True)
        listener.set_routing_paused(False)
        assert not listener._routing_paused.is_set()

    def test_set_routing_paused_idempotent(self):
        """同じ値を複数回設定しても問題ない。"""
        from lab_lounge.wake_word import BackgroundContinuousListener
        listener = BackgroundContinuousListener()
        listener.set_routing_paused(True)
        listener.set_routing_paused(True)
        assert listener._routing_paused.is_set()
        listener.set_routing_paused(False)
        listener.set_routing_paused(False)
        assert not listener._routing_paused.is_set()
