"""
test_filler.py — フィラー音声のテスト
"""

import logging
import re
import sys
import threading
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from lab_lounge.filler import (
    FillerPhrase,
    FillerPhraseSet,
    _generate_filler_text,
    _parse_emotion,
    _select_waiting_filler,
    get_cached_filler_paths,
    get_filler_duration_ms,
    is_filler_enabled,
    load_filler_phrases,
    run_filler_loop,
    select_filler_path,
    select_filler_phrase,
)


# ─── TestParseEmotion ─────────────────────────────────────────────

class TestParseEmotion:
    def test_single_value(self):
        assert _parse_emotion("happy=80") == {"happy": 80}

    def test_multiple_values(self):
        result = _parse_emotion("happy=80,sad=0,angry=20")
        assert result == {"happy": 80, "sad": 0, "angry": 20}

    def test_empty_string(self):
        assert _parse_emotion("") == {}

    def test_invalid_format_skipped(self):
        assert _parse_emotion("invalid") == {}


# ─── TestFillerPhraseSet ──────────────────────────────────────────

class TestFillerPhraseSet:
    def test_empty_set(self):
        ps = FillerPhraseSet()
        assert len(ps) == 0
        assert ps.all_phrases == []

    def test_len_counts_all_categories(self):
        ps = FillerPhraseSet(
            opener=[FillerPhrase("a"), FillerPhrase("b")],
            continue_=[FillerPhrase("c")],
            closer=[FillerPhrase("d")],
        )
        assert len(ps) == 4

    def test_all_phrases_preserves_category(self):
        ps = FillerPhraseSet(
            opener=[FillerPhrase("op")],
            continue_=[FillerPhrase("cont")],
            closer=[FillerPhrase("cl")],
        )
        items = ps.all_phrases
        assert items[0] == ("opener", FillerPhrase("op"))
        assert items[1] == ("continue", FillerPhrase("cont"))
        assert items[2] == ("closer", FillerPhrase("cl"))


# ─── TestLoadFillerPhrases ────────────────────────────────────────

class TestLoadFillerPhrases:
    def test_load_existing_phrases(self):
        result = load_filler_phrases("mimi")
        assert isinstance(result, FillerPhraseSet)
        assert len(result) >= 8  # opener 4+ continue 4+

    def test_load_nonexistent_slug_returns_empty(self):
        result = load_filler_phrases("nonexistent_character")
        assert isinstance(result, FillerPhraseSet)
        assert len(result) == 0

    def test_all_characters_have_phrases(self):
        for slug in ("mimi", "chisame", "sakura", "octamaid"):
            result = load_filler_phrases(slug)
            assert len(result.opener) >= 3, f"{slug} の opener が少なすぎます"
            assert len(result.continue_) >= 5, f"{slug} の continue が少なすぎます"

    def test_opener_and_continue_separated(self):
        result = load_filler_phrases("mimi")
        assert len(result.opener) >= 3
        assert len(result.continue_) >= 5

    def test_mimi_has_emotion(self):
        result = load_filler_phrases("mimi")
        all_phrases = [p for _, p in result.all_phrases]
        with_emotion = [p for p in all_phrases if p.emotion is not None]
        assert len(with_emotion) >= 3

    def test_octamaid_no_emotion(self):
        result = load_filler_phrases("octamaid")
        for _, p in result.all_phrases:
            assert p.emotion is None

    def test_legacy_file_without_sections(self, tmp_path):
        """セクションヘッダーなしのファイル → 全て opener に入る。"""
        legacy = tmp_path / "legacy.txt"
        legacy.write_text("フレーズA\nフレーズB\n", encoding="utf-8")

        with patch("lab_lounge.filler._FILLER_PHRASES_DIR", tmp_path):
            result = load_filler_phrases("legacy")

        assert len(result.opener) == 2
        assert len(result.continue_) == 0

    def test_emotion_parsed_correctly(self):
        result = load_filler_phrases("mimi")
        all_phrases = [p for _, p in result.all_phrases]
        first_with_emotion = next(p for p in all_phrases if p.emotion)
        assert "happy" in first_with_emotion.emotion
        assert isinstance(first_with_emotion.emotion["happy"], int)


# ─── TestIsFillerEnabled ──────────────────────────────────────────

class TestIsFillerEnabled:
    def test_default_is_true(self):
        assert is_filler_enabled() is True

    def test_disabled_by_env(self, monkeypatch):
        monkeypatch.setenv("L2_FILLER_ENABLED", "false")
        assert is_filler_enabled() is False

    def test_enabled_by_env(self, monkeypatch):
        monkeypatch.setenv("L2_FILLER_ENABLED", "true")
        assert is_filler_enabled() is True


# ─── TestSelectFillerPath ─────────────────────────────────────────

class TestSelectFillerPath:
    def test_nonexistent_slug_returns_none(self):
        path, idx = select_filler_path("nonexistent", "opener")
        assert path is None
        assert idx == -1

    def test_returns_valid_path_from_cache(self, tmp_path):
        cache_dir = tmp_path / "test_slug"
        cache_dir.mkdir()
        for i in range(3):
            (cache_dir / f"opener_{i:02d}.wav").touch()

        with patch("lab_lounge.filler._FILLER_CACHE_DIR", tmp_path):
            path, idx = select_filler_path("test_slug", "opener")
            assert path is not None
            assert path.name.startswith("opener_")
            assert 0 <= idx < 3

    def test_selects_correct_category(self, tmp_path):
        cache_dir = tmp_path / "test_slug"
        cache_dir.mkdir()
        (cache_dir / "opener_00.wav").touch()
        (cache_dir / "continue_00.wav").touch()

        with patch("lab_lounge.filler._FILLER_CACHE_DIR", tmp_path):
            path, _ = select_filler_path("test_slug", "continue")
            assert path is not None
            assert path.name.startswith("continue_")

    def test_avoids_last_index(self, tmp_path):
        cache_dir = tmp_path / "test_slug"
        cache_dir.mkdir()
        for i in range(3):
            (cache_dir / f"continue_{i:02d}.wav").touch()

        with patch("lab_lounge.filler._FILLER_CACHE_DIR", tmp_path):
            for _ in range(100):
                _, idx = select_filler_path("test_slug", "continue", last_index=1)
                assert idx != 1


# ─── TestSelectWaitingFiller ──────────────────────────────────────

class TestSelectWaitingFiller:
    """待機中フィラー選択: bridge 優先、未生成なら continue で代替 (無音化防止)。"""

    def test_prefers_bridge_when_present(self, tmp_path):
        cache_dir = tmp_path / "x"
        cache_dir.mkdir()
        (cache_dir / "bridge_00.wav").touch()
        (cache_dir / "continue_00.wav").touch()
        with patch("lab_lounge.filler._FILLER_CACHE_DIR", tmp_path):
            path, _idx, category = _select_waiting_filler("x", -1)
        assert category == "bridge"
        assert path is not None and path.name.startswith("bridge_")

    def test_falls_back_to_continue_when_bridge_missing(self, tmp_path):
        """bridge 音声が無いキャラ (mimi/chisame/sakura の実状況) は continue で代替する。

        実走 run_loop_20260531_212346 で観測した「bridge 音声欠落 → 待機中無音」への対処の回帰防止。
        """
        cache_dir = tmp_path / "x"
        cache_dir.mkdir()
        for i in range(3):
            (cache_dir / f"continue_{i:02d}.wav").touch()  # bridge 無し、continue のみ
        with patch("lab_lounge.filler._FILLER_CACHE_DIR", tmp_path):
            path, _idx, category = _select_waiting_filler("x", -1)
        assert category == "continue"
        assert path is not None and path.name.startswith("continue_")

    def test_none_when_both_missing(self, tmp_path):
        cache_dir = tmp_path / "x"
        cache_dir.mkdir()
        (cache_dir / "opener_00.wav").touch()  # opener のみ (bridge も continue も無し)
        with patch("lab_lounge.filler._FILLER_CACHE_DIR", tmp_path):
            path, idx, category = _select_waiting_filler("x", -1)
        assert path is None
        assert idx == -1
        assert category == ""


# ─── TestGetFillerDurationMs ──────────────────────────────────────

class TestGetFillerDurationMs:
    def test_nonexistent_file_returns_zero(self, tmp_path):
        assert get_filler_duration_ms(tmp_path / "nope.wav") == 0

    def test_valid_wav_returns_duration(self, tmp_path):
        import wave
        wav_path = tmp_path / "test.wav"
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(16000)
            wf.writeframes(b"\x00" * 32000)
        duration = get_filler_duration_ms(wav_path)
        assert duration == pytest.approx(1000, abs=10)


# ─── TestRunFillerLoop ────────────────────────────────────────────

class TestRunFillerLoop:
    def test_immediate_stop_exits(self, tmp_path):
        cache_dir = tmp_path / "mimi"
        cache_dir.mkdir()
        (cache_dir / "opener_00.wav").touch()

        stop = threading.Event()
        stop.set()

        # WHY _generate_filler_text も止める: 準備のスレッドはループが抜けた後も走る。本物を呼ぶと、テストの後で
        # filler の LLM の失敗 (鍵なし) を劣化として数え、次のテストの記録に混ざる。
        with patch("lab_lounge.filler._FILLER_CACHE_DIR", tmp_path), \
             patch("lab_lounge.filler._generate_filler_text", return_value=None), \
             patch("lab_lounge.audio_io.play_audio_file"):
            run_filler_loop("mimi", stop)

    def test_no_cache_exits(self):
        stop = threading.Event()
        with patch("lab_lounge.filler._FILLER_CACHE_DIR", Path("/nonexistent")):
            run_filler_loop("mimi", stop)

    def test_plays_opener_then_llm_continue(self, tmp_path):
        """opener → LLM 生成 continue の順序で再生される。"""
        cache_dir = tmp_path / "mimi"
        cache_dir.mkdir()
        (cache_dir / "opener_00.wav").touch()

        stop = threading.Event()
        played = []

        def mock_play(path):
            played.append(str(path))
            # 2 回再生後に stop（Phase 4 のブロック防止）
            if len(played) >= 2:
                stop.set()
            return True

        mock_tts_result = MagicMock()
        mock_tts_result.audio_url = "file:///tmp/filler_runtime/test.wav"

        with patch("lab_lounge.filler._FILLER_CACHE_DIR", tmp_path), \
             patch("lab_lounge.audio_io.play_audio_file", side_effect=mock_play), \
             patch("lab_lounge.filler._generate_filler_text", return_value="えーと、そうですわねぇ"), \
             patch("lab_lounge.tts.synthesize", return_value=mock_tts_result), \
             patch.object(Path, "unlink"), \
             patch("time.sleep"):
            run_filler_loop("mimi", stop)

        assert len(played) == 2
        assert "opener_00" in played[0]

    def test_llm_failure_falls_back_to_cached(self, tmp_path):
        """LLM 失敗 → 事前生成 continue にフォールバック。"""
        cache_dir = tmp_path / "mimi"
        cache_dir.mkdir()
        (cache_dir / "opener_00.wav").touch()
        (cache_dir / "continue_00.wav").touch()

        stop = threading.Event()
        played = []

        def mock_play(path):
            played.append(Path(path).name)
            if len(played) >= 2:
                stop.set()
            return True

        with patch("lab_lounge.filler._FILLER_CACHE_DIR", tmp_path), \
             patch("lab_lounge.audio_io.play_audio_file", side_effect=mock_play), \
             patch("lab_lounge.filler._generate_filler_text", return_value=None), \
             patch("time.sleep"):
            run_filler_loop("mimi", stop)

        assert len(played) == 2
        assert played[0].startswith("opener_")
        assert played[1].startswith("continue_")

    def test_opener_only_when_no_continue_and_no_llm(self, tmp_path):
        """continue なし + LLM 失敗 → opener のみ再生して終了。"""
        cache_dir = tmp_path / "mimi"
        cache_dir.mkdir()
        (cache_dir / "opener_00.wav").touch()

        stop = threading.Event()
        played = []

        def mock_play(path):
            played.append(Path(path).name)
            stop.set()  # Phase 4 ブロック防止
            return True

        with patch("lab_lounge.filler._FILLER_CACHE_DIR", tmp_path), \
             patch("lab_lounge.audio_io.play_audio_file", side_effect=mock_play), \
             patch("lab_lounge.filler._generate_filler_text", return_value=None):
            run_filler_loop("mimi", stop)

        assert len(played) == 1
        assert played[0].startswith("opener_")

    def test_no_loop_after_llm_continue(self, tmp_path):
        """LLM continue は 1 回のみ。ループしない。"""
        cache_dir = tmp_path / "mimi"
        cache_dir.mkdir()
        (cache_dir / "opener_00.wav").touch()

        stop = threading.Event()
        played = []

        def mock_play(path):
            played.append(str(path))
            if len(played) >= 2:
                stop.set()  # Phase 4 ブロック防止
            return True

        mock_tts_result = MagicMock()
        mock_tts_result.audio_url = "file:///tmp/filler_runtime/test.wav"

        with patch("lab_lounge.filler._FILLER_CACHE_DIR", tmp_path), \
             patch("lab_lounge.audio_io.play_audio_file", side_effect=mock_play), \
             patch("lab_lounge.filler._generate_filler_text", return_value="テスト"), \
             patch("lab_lounge.tts.synthesize", return_value=mock_tts_result), \
             patch.object(Path, "unlink"), \
             patch("time.sleep"):
            run_filler_loop("mimi", stop)

        # opener + LLM continue の計 2 回のみ
        assert len(played) == 2

    def test_parser_error_falls_back_to_cached_without_killing_the_thread(self, tmp_path):
        """parser が例外を出しても、キャッシュの continue へ落とす。

        WHY: 以前は parser の呼び出しが try の外にあり、準備のスレッドが例外で止まって filler_ready が立たなかった
        (待ちのフィラーが本応答まで繰り返される)。speed や emotion の読めない値は parser が捨てるようになり、
        この例外は出なくなったので、parser を差し替えて例外の道そのものを確かめる。
        """
        cache_dir = tmp_path / "mimi"
        cache_dir.mkdir()
        (cache_dir / "opener_00.wav").touch()
        (cache_dir / "continue_00.wav").touch()

        stop = threading.Event()
        played = []
        thread_errors = []

        def mock_play(path):
            played.append(Path(path).name)
            if len(played) >= 2:
                stop.set()
            return True

        with patch("lab_lounge.filler._FILLER_CACHE_DIR", tmp_path), \
             patch("lab_lounge.audio_io.play_audio_file", side_effect=mock_play), \
             patch("lab_lounge.filler._generate_filler_text", return_value='{"response": "ふふ"}'), \
             patch("lab_lounge.tts._parse_voicepeak_json", side_effect=ValueError("parser が壊れた")), \
             patch("lab_lounge.tts.synthesize") as synthesize, \
             patch("threading.excepthook", lambda args: thread_errors.append(args.exc_type)), \
             patch("time.sleep"):
            run_filler_loop("mimi", stop)

        assert played == ["opener_00.wav", "continue_00.wav"]
        assert thread_errors == []
        synthesize.assert_not_called()

    def test_unexpected_error_in_preparation_does_not_escape_the_thread(self, tmp_path):
        """準備の途中の想定外の例外も、準備のスレッドの中で受ける (finally で filler_ready を立てる)。"""
        cache_dir = tmp_path / "mimi"
        cache_dir.mkdir()
        (cache_dir / "opener_00.wav").touch()

        stop = threading.Event()
        played = []
        thread_errors = []
        created: list[threading.Thread] = []
        real_thread = threading.Thread

        def spy_thread(*args, **kwargs):
            thread = real_thread(*args, **kwargs)
            created.append(thread)
            return thread

        def mock_play(path):
            played.append(Path(path).name)
            stop.set()  # opener の後で止める (Phase 4 の長い待ちに入らない)
            return True

        with patch("lab_lounge.filler._FILLER_CACHE_DIR", tmp_path), \
             patch("lab_lounge.audio_io.play_audio_file", side_effect=mock_play), \
             patch("lab_lounge.filler._generate_filler_text", side_effect=RuntimeError("想定外")), \
             patch("threading.Thread", side_effect=spy_thread), \
             patch("threading.excepthook", lambda args: thread_errors.append(args.exc_type)):
            run_filler_loop("mimi", stop)
            # 準備のスレッドが終わるのを、excepthook の差し替えが効いている間に待つ
            for thread in created:
                thread.join(timeout=5)

        assert played == ["opener_00.wav"]
        assert len(created) == 1
        assert thread_errors == []


# ─── TestGetCachedFillerPaths ─────────────────────────────────────

class TestGetCachedFillerPaths:
    def test_empty_dir_returns_empty_dict(self, tmp_path):
        cache_dir = tmp_path / "test"
        cache_dir.mkdir()
        with patch("lab_lounge.filler._FILLER_CACHE_DIR", tmp_path):
            result = get_cached_filler_paths("test")
            # handraise (Phase 0.5-A フェーズ 2) と degraded (失敗のときの定型句) を含む全カテゴリが空 list
            assert result == {
                "opener": [], "continue": [], "bridge": [],
                "closer": [], "handraise": [], "degraded": [],
            }

    def test_returns_categorized_paths(self, tmp_path):
        cache_dir = tmp_path / "test"
        cache_dir.mkdir()
        (cache_dir / "opener_00.wav").touch()
        (cache_dir / "opener_01.wav").touch()
        (cache_dir / "continue_00.wav").touch()

        with patch("lab_lounge.filler._FILLER_CACHE_DIR", tmp_path):
            result = get_cached_filler_paths("test")
            assert len(result["opener"]) == 2
            assert len(result["continue"]) == 1
            assert len(result["closer"]) == 0
            # 5 カテゴリ全部が dict に存在 (Phase 0.5-A フェーズ 2 の対応漏れ修正で追加)
            assert "handraise" in result

    def test_ignores_old_naming(self, tmp_path):
        """旧形式の 00.wav は無視される。"""
        cache_dir = tmp_path / "test"
        cache_dir.mkdir()
        (cache_dir / "00.wav").touch()
        (cache_dir / "opener_00.wav").touch()

        with patch("lab_lounge.filler._FILLER_CACHE_DIR", tmp_path):
            result = get_cached_filler_paths("test")
            assert len(result["opener"]) == 1

    def test_recognizes_handraise_paths(self, tmp_path):
        """Phase 0.5-A フェーズ 2: handraise_*.wav が dict に取り込まれる。"""
        cache_dir = tmp_path / "test"
        cache_dir.mkdir()
        (cache_dir / "handraise_00.wav").touch()
        (cache_dir / "handraise_01.wav").touch()
        (cache_dir / "handraise_02.wav").touch()
        (cache_dir / "opener_00.wav").touch()  # 別カテゴリの混入確認

        with patch("lab_lounge.filler._FILLER_CACHE_DIR", tmp_path):
            result = get_cached_filler_paths("test")
            assert len(result["handraise"]) == 3
            assert len(result["opener"]) == 1
            # ファイル名末尾が handraise_NN.wav パターン以外は混入しない
            for p in result["handraise"]:
                assert p.name.startswith("handraise_")
                assert p.name.endswith(".wav")


class TestEnsureFillerCacheHandraise:
    """Phase 0.5-A フェーズ 2 対応漏れ修正: ensure_filler_cache が handraise
    セクションの phrase で KeyError を起こさず、result_paths に格納される。

    実走 (2026-05-07) で ``KeyError: 'handraise'`` が判明したため回帰テストとして
    追加。原因は ``counters`` / ``result_paths`` dict に "handraise" キーが
    無かったこと (5 箇所の対応漏れ)。
    """

    def test_handraise_phrase_does_not_cause_key_error(self, tmp_path, monkeypatch):
        """handraise エントリがある phrase_set でも KeyError なく完了する。"""
        from lab_lounge.filler import (
            FillerPhrase,
            FillerPhraseSet,
            ensure_filler_cache,
        )

        # ダミー phrase_set: opener と handraise を 1 つずつ
        fake_phrase_set = FillerPhraseSet(
            opener=[FillerPhrase(text="oa", emotion=None)],
            handraise=[FillerPhrase(text="ha", emotion=None)],
        )
        monkeypatch.setattr(
            "lab_lounge.filler.load_filler_phrases", lambda slug: fake_phrase_set,
        )
        monkeypatch.setattr("lab_lounge.filler._FILLER_CACHE_DIR", tmp_path)

        # 既存 wav を準備して TTS 呼出をスキップさせる (target.is_file() and not force)
        cache_dir = tmp_path / "mimi"
        cache_dir.mkdir()
        (cache_dir / "opener_00.wav").write_bytes(b"\x00\x00")
        (cache_dir / "handraise_00.wav").write_bytes(b"\x00\x00")

        # KeyError なく完了 (修正前は handraise エントリ反復時に KeyError)
        result = ensure_filler_cache("mimi")

        # 全カテゴリが dict に存在
        assert set(result.keys()) == {
            "opener", "continue", "bridge", "closer", "handraise", "degraded",
        }
        # handraise の wav パスが正しく格納される
        assert len(result["handraise"]) == 1
        assert result["handraise"][0].name == "handraise_00.wav"
        # opener も同時に格納
        assert len(result["opener"]) == 1
        assert result["opener"][0].name == "opener_00.wav"

    def test_empty_phrase_set_returns_all_categories(self, tmp_path, monkeypatch):
        """phrase_set が空でも返り値 dict はすべてのカテゴリを含む。"""
        from lab_lounge.filler import CATEGORIES, FillerPhraseSet, ensure_filler_cache

        empty_set = FillerPhraseSet()
        monkeypatch.setattr(
            "lab_lounge.filler.load_filler_phrases", lambda slug: empty_set,
        )
        monkeypatch.setattr("lab_lounge.filler._FILLER_CACHE_DIR", tmp_path)

        result = ensure_filler_cache("mimi")
        assert set(result.keys()) == set(CATEGORIES)
        for cat_paths in result.values():
            assert cat_paths == []

    def test_degraded_phrase_is_cached_like_the_others(self, tmp_path, monkeypatch):
        """degraded の節も degraded_NN.wav に作る (どの節が欠けても、どの節を足しても KeyError にならない)。"""
        from lab_lounge.filler import FillerPhrase, FillerPhraseSet, ensure_filler_cache

        phrase_set = FillerPhraseSet(degraded=[FillerPhrase(text="失礼いたしましたわ", emotion=None)])
        monkeypatch.setattr("lab_lounge.filler.load_filler_phrases", lambda slug: phrase_set)
        monkeypatch.setattr("lab_lounge.filler._FILLER_CACHE_DIR", tmp_path)
        (tmp_path / "mimi").mkdir()
        (tmp_path / "mimi" / "degraded_00.wav").write_bytes(b"\x00\x00")

        result = ensure_filler_cache("mimi")

        assert [p.name for p in result["degraded"]] == ["degraded_00.wav"]


# ─── 失敗のときの定型句 ([degraded]) ─────────────────────────────────


def _write_wav(path: Path, *, seconds: float = 0.5, rate: int = 24000) -> None:
    """無音の WAV を書く (長さと sample rate を確かめるため、中身のある WAV にする)。"""
    import wave

    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"\x00\x00" * int(rate * seconds))


class TestDegradedPhrases:
    """data/filler_phrases の [degraded] の節 (失敗のときの定型句)。"""

    @pytest.mark.parametrize("slug", ["mimi", "chisame", "sakura", "octamaid", "aruka", "ruka"])
    def test_characters_have_degraded_lines(self, slug):
        phrases = load_filler_phrases(slug).degraded
        assert len(phrases) == 3
        assert all(p.text for p in phrases)

    @pytest.mark.parametrize("slug,expected", [
        # アルカは挙手をしないので、handraise だけが無い。ruka は声で話さないので、定型句だけを置く。
        ("aruka", {"opener": 4, "continue": 7, "bridge": 3, "closer": 0, "handraise": 0, "degraded": 3}),
        ("ruka", {"opener": 0, "continue": 0, "bridge": 0, "closer": 0, "handraise": 0, "degraded": 3}),
    ])
    def test_optional_characters_have_the_expected_lines(self, slug, expected):
        phrases = load_filler_phrases(slug)
        assert {cat: len(lst) for cat, lst in phrases.by_category().items()} == expected
        assert all(p.text and p.emotion is None for _, p in phrases.all_phrases)

    def test_degraded_only_file_does_not_warn_about_continue(self, tmp_path, caplog):
        """opener の無いファイルでは、continue が無くても警告しない（フィラーのループ自体が鳴らないため）。"""
        (tmp_path / "only.txt").write_text("[degraded]\n失礼しました\n", encoding="utf-8")
        with patch("lab_lounge.filler._FILLER_PHRASES_DIR", tmp_path), \
                caplog.at_level(logging.WARNING, logger="lab_lounge.filler"):
            load_filler_phrases("only")
        assert "セクションなし" not in caplog.text

    def test_opener_without_continue_still_warns(self, tmp_path, caplog):
        """opener があって continue が無いときは、今までどおり警告する（ループが opener の 1 本で終わるため）。"""
        (tmp_path / "half.txt").write_text("[opener]\nええと\n", encoding="utf-8")
        with patch("lab_lounge.filler._FILLER_PHRASES_DIR", tmp_path), \
                caplog.at_level(logging.WARNING, logger="lab_lounge.filler"):
            load_filler_phrases("half")
        assert "[continue] セクションなし" in caplog.text

    def test_emotion_is_read_like_the_other_sections(self):
        phrases = load_filler_phrases("mimi").degraded
        assert phrases[0].emotion == {"happy": 30}

    def test_other_sections_are_unchanged(self):
        """節を足しても、既存の節の数は変わらない (読み込みの対応づけを 1 か所にまとめた後の確かめ)。"""
        result = load_filler_phrases("mimi")
        counts = {cat: len(lst) for cat, lst in result.by_category().items()}
        assert counts == {"opener": 4, "continue": 7, "bridge": 3, "closer": 0, "handraise": 3, "degraded": 3}


class TestSelectDegradedLine:
    def test_returns_text_and_cached_wav(self, tmp_path, monkeypatch):
        from lab_lounge.filler import select_degraded_line

        monkeypatch.setattr("lab_lounge.filler._FILLER_CACHE_DIR", tmp_path)
        for idx in range(3):
            _write_wav(tmp_path / "chisame" / f"degraded_{idx:02d}.wav")

        line = select_degraded_line("chisame")

        phrases = [p.text for p in load_filler_phrases("chisame").degraded]
        assert line.text in phrases
        assert line.audio == tmp_path / "chisame" / f"degraded_{phrases.index(line.text):02d}.wav"

    def test_no_wav_means_audio_none(self, tmp_path, monkeypatch):
        from lab_lounge.filler import select_degraded_line

        monkeypatch.setattr("lab_lounge.filler._FILLER_CACHE_DIR", tmp_path)

        line = select_degraded_line("sakura")

        assert line.text and line.audio is None

    def test_character_without_the_section_is_none(self, tmp_path):
        """[degraded] の節が無いキャラ (ファイルの無いキャラを含む) は None。呼び出し元は音なしで続ける。

        WHY 一時的なフォルダで: 実在の 6 キャラはどれも [degraded] を持つので、節の無いファイルと、
        ファイルの無いキャラを、ここで作って確かめる。
        """
        from lab_lounge.filler import select_degraded_line

        (tmp_path / "no_section.txt").write_text("[opener]\nええと\n[continue]\nつまり\n", encoding="utf-8")
        with patch("lab_lounge.filler._FILLER_PHRASES_DIR", tmp_path):
            assert select_degraded_line("no_section") is None
            assert select_degraded_line("no_file_at_all") is None

    def test_same_line_is_not_repeated(self, monkeypatch):
        """同じ文面が続けて流れないようにする。"""
        from lab_lounge.filler import select_degraded_line

        seen = [select_degraded_line("octamaid").text for _ in range(30)]
        assert all(a != b for a, b in zip(seen, seen[1:]))


class TestCopyForPlayback:
    """再生キューへ渡すキャッシュの音は写す。再生の後始末 (run_loop の _cleanup_audio) で消えるのは写しだけ。"""

    def test_copies_into_the_output_dir_and_leaves_the_cache(self, tmp_path):
        from lab_lounge.filler import copy_for_playback

        cache = tmp_path / "cache" / "bridge_00.wav"
        cache.parent.mkdir()
        cache.write_bytes(b"RIFFdata")
        out = tmp_path / "audio"  # まだ無い置き場所も作る

        copied = copy_for_playback(cache, out, "bridge_mimi")

        assert copied.parent == out
        assert copied.name.startswith("bridge_mimi_") and copied.suffix == ".wav"
        assert copied.read_bytes() == b"RIFFdata"
        copied.unlink()  # 再生の後始末と同じ
        assert cache.exists()

    def test_each_copy_has_its_own_name(self, tmp_path):
        """同じ音を続けて渡しても、写しは別の名前 (先に渡した写しが後始末で消されても、次の写しは残る)。"""
        from lab_lounge.filler import copy_for_playback

        cache = tmp_path / "bridge_00.wav"
        cache.write_bytes(b"RIFFdata")
        first = copy_for_playback(cache, tmp_path / "audio", "bridge_mimi")
        second = copy_for_playback(cache, tmp_path / "audio", "bridge_mimi")
        assert first != second

    def test_missing_source_raises_oserror(self, tmp_path):
        """写せなければ OSError (呼び出し側がつなぎを省く)。"""
        from lab_lounge.filler import copy_for_playback

        with pytest.raises(OSError):
            copy_for_playback(tmp_path / "nope.wav", tmp_path / "audio", "bridge_mimi")


class TestPrepareDegradedAudio:
    def test_cached_wav_is_copied_not_handed_over(self, tmp_path):
        """キャッシュの WAV そのものは渡さない (再生の後始末が消すので、次の失敗から鳴らなくなる)。"""
        from lab_lounge.filler import DegradedLine, prepare_degraded_audio

        cached = tmp_path / "cache" / "degraded_00.wav"
        _write_wav(cached, seconds=0.5, rate=24000)
        out_dir = tmp_path / "audio"

        with patch("lab_lounge.tts.synthesize") as synthesize:
            audio = prepare_degraded_audio("mimi", DegradedLine(text="失礼", audio=cached), out_dir)

        synthesize.assert_not_called()
        from lab_lounge.audio_io import _uri_to_path

        copied = Path(_uri_to_path(audio.url))
        assert copied.parent == out_dir.resolve()
        assert copied != cached and copied.read_bytes() == cached.read_bytes()
        assert (audio.duration_ms, audio.sample_rate, audio.format) == (500, 24000, "wav")
        assert cached.is_file()

    def test_synthesizes_when_no_wav(self, tmp_path):
        from lab_lounge import degradation
        from lab_lounge.filler import DegradedLine, prepare_degraded_audio

        result = MagicMock(audio_url="file:///T:/x/phrase.wav", duration_ms=1200, sample_rate=24000, format="wav")
        with patch("lab_lounge.tts.synthesize", return_value=result) as synthesize:
            audio = prepare_degraded_audio("chisame", DegradedLine(text="失礼しました"), tmp_path)

        assert audio.url == "file:///T:/x/phrase.wav"
        assert synthesize.call_args.args[0] == "失礼しました"
        assert (synthesize.call_args.kwargs["speaker"], synthesize.call_args.kwargs["kind"]) == ("chisame", "phrase")
        assert "tts_error" not in degradation.snapshot()

    def test_synthesis_failure_is_silent(self, tmp_path):
        """合成も失敗したら音なし (None)。例外は外へ出さない。

        chisame は見張る声 (irodori) なので、tts_error には数えない (帯は合成の入口が出す。見張らない声の
        tts_error と、入口の帯は test_voice_paths_wiring.py が見る)。
        """
        from lab_lounge import degradation
        from lab_lounge.filler import DegradedLine, prepare_degraded_audio

        with patch("lab_lounge.tts.synthesize", side_effect=RuntimeError("TTS が止まっている")):
            audio = prepare_degraded_audio("chisame", DegradedLine(text="失礼しました"), tmp_path)

        assert audio is None
        assert "tts_error" not in degradation.snapshot()

    def test_no_synthesis_when_not_allowed(self, tmp_path):
        """本文の合成が失敗した直後は、同じ TTS をもう一度待たない。"""
        from lab_lounge.filler import DegradedLine, prepare_degraded_audio

        with patch("lab_lounge.tts.synthesize") as synthesize:
            audio = prepare_degraded_audio("chisame", DegradedLine(text="失礼しました"), tmp_path, allow_synthesis=False)

        assert audio is None
        synthesize.assert_not_called()


# ─── TestGenerateFillerText ───────────────────────────────────────

def _make_openai_mock(response_text: str = "えーと、そうですわねぇ……"):
    """openai モジュールのモックを生成する。"""
    mock_openai = MagicMock()
    mock_resp = MagicMock()
    mock_resp.choices = [MagicMock()]
    mock_resp.choices[0].message.content = response_text
    mock_openai.OpenAI.return_value.__enter__.return_value.chat.completions.create.return_value = mock_resp
    return mock_openai


class TestGenerateFillerText:
    def test_returns_text_on_success(self):
        mock_openai = _make_openai_mock("えーと、そうですわねぇ……")

        with patch.dict(sys.modules, {"openai": mock_openai}):
            result = _generate_filler_text("mimi")

        assert result == "えーと、そうですわねぇ……"

    def test_returns_none_on_api_error(self):
        mock_openai = MagicMock()
        client = mock_openai.OpenAI.return_value.__enter__.return_value
        client.chat.completions.create.side_effect = RuntimeError("API error")

        with patch.dict(sys.modules, {"openai": mock_openai}):
            result = _generate_filler_text("mimi")

        assert result is None

    def test_returns_none_for_unknown_slug(self):
        # get_character() raises KeyError for unknown slugs
        result = _generate_filler_text("nonexistent_character")
        # _generate_filler_text catches the exception and returns None
        assert result is None

    def test_returns_none_on_empty_response(self):
        mock_openai = _make_openai_mock("")

        with patch.dict(sys.modules, {"openai": mock_openai}):
            result = _generate_filler_text("mimi")

        assert result is None

    def test_json_response_not_stripped(self):
        """LLM が JSON (emotion 付き) を返した場合、ストリップされずそのまま返る。"""
        import json as _json
        json_resp = _json.dumps({"response": "ふふ、お調べしますわ", "emotion": {"happy": 50}})
        mock_openai = _make_openai_mock(json_resp)

        with patch.dict(sys.modules, {"openai": mock_openai}):
            result = _generate_filler_text("mimi")

        assert result == json_resp
        # JSON が壊れていないことを確認
        parsed = _json.loads(result)
        assert parsed["response"] == "ふふ、お調べしますわ"
        assert parsed["emotion"]["happy"] == 50

    def test_plain_text_fallback_still_stripped(self):
        """LLM がプレーンテキストを返した場合、従来通りクォートが除去される。"""
        mock_openai = _make_openai_mock('"ふむ、考え中ですわ"')

        with patch.dict(sys.modules, {"openai": mock_openai}):
            result = _generate_filler_text("mimi")

        assert result == "ふむ、考え中ですわ"  # 外側の " が strip される


class TestBuildFillerPrompt:
    """_build_filler_prompt のテスト。"""

    def test_emotion_character_includes_emotion_and_pose(self, monkeypatch):
        """voicepeak_emotion_keys を持つキャラの filler は emotion + pose の JSON 指示を含む
        (将来の VOICEPEAK 採用キャラ用に機構を温存)。"""
        from lab_lounge import characters
        from lab_lounge.characters import CharacterConfig
        fake = CharacterConfig(
            slug="vptest", display_name="VP", wake_word=None,
            tts_provider="voicepeak", tts_voice="X", system_prompt_file="system_mimi.txt",
            voicepeak_emotion_keys=("happy", "fun", "sulky"),
        )
        monkeypatch.setattr(characters, "get_character", lambda s: fake)
        from lab_lounge.filler import _build_filler_prompt
        prompt = _build_filler_prompt("vptest")
        assert "JSON" in prompt
        assert '"happy"' in prompt and '"fun"' in prompt and '"sulky"' in prompt
        assert '"pose"' in prompt and "neutral" in prompt
        assert "テキストのみ出力" not in prompt

    def test_voicevox_character_skips_json(self):
        """octamaid (voicevox) は JSON 形式指示なし、プレーンテキストプロンプトのまま。"""
        from lab_lounge.filler import _build_filler_prompt
        prompt = _build_filler_prompt("octamaid")
        assert '"emotion"' not in prompt  # emotion JSON 指示が無い
        assert "テキストのみ出力" in prompt  # 旧指示が残っている

    def test_pose_only_character_is_plain_text(self):
        """irodori 化した mimi (emotion 軸オフ) はプレーンテキスト filler (emotion JSON なし)。"""
        from lab_lounge.filler import _build_filler_prompt
        prompt = _build_filler_prompt("mimi")
        assert '"emotion"' not in prompt
        assert "テキストのみ出力" in prompt

    @pytest.mark.parametrize("json_form", [False, True])
    def test_everyone_knows_how_to_call_the_others(self, monkeypatch, json_form):
        """話すキャラ全員の指示に、その人の表の呼び方（ほかの話すキャラとルカ）が、決まった形で 1 行入る。

        WHY: 表が無いと、質問の文に出てきた呼び方（ルカの言う「ちさめさん」）を、そのまま使うことがある。
        """
        import dataclasses

        from lab_lounge.characters import CHARACTER_REGISTRY, get_all_characters, get_call_name
        from lab_lounge.filler import _build_filler_prompt

        speakers = [char.slug for char in get_all_characters() if char.speaks]
        for slug in speakers:
            if json_form:
                keyed = dataclasses.replace(CHARACTER_REGISTRY[slug], voicepeak_emotion_keys=("happy",))
                monkeypatch.setitem(CHARACTER_REGISTRY, slug, keyed)
            lines = _build_filler_prompt(slug).splitlines()
            (names,) = [line for line in lines if line.startswith("名前は出さなくてかまいません。")]
            expected = {get_call_name(slug, other) for other in [*speakers, "ruka"] if other != slug}
            assert set(re.findall("「(.+?)」", names)) == expected
            # 出力の形の指示は、いちばん最後のまま
            assert lines[-1] == ("JSON のみ出力。" if json_form else "30文字以内。テキストのみ出力。JSON不要。")

    def test_an_unknown_slug_gets_the_default(self):
        from lab_lounge.filler import _FILLER_DEFAULT_PROMPT, _build_filler_prompt
        assert _build_filler_prompt("nobody") == _FILLER_DEFAULT_PROMPT


# ─── TestHandraiseSection (Phase 0.5-A フェーズ 2) ─────────────────


class TestHandraiseSection:
    """data/filler_phrases/<slug>.txt の [handraise] セクションが読み込まれる。

    Phase 0.5-A で追加された挙手機能用のフレーズ。
    """

    def test_handraise_loaded_for_mimi(self):
        """mimi の [handraise] セクションが読み込まれる。"""
        phrase_set = load_filler_phrases("mimi")
        assert len(phrase_set.handraise) > 0
        texts = [p.text for p in phrase_set.handraise]
        # Phase 0.5-A で追加した代表フレーズが含まれる
        assert any("わたくし" in t for t in texts)

    def test_handraise_loaded_for_chisame(self):
        """chisame の [handraise] セクションが読み込まれる。"""
        phrase_set = load_filler_phrases("chisame")
        assert len(phrase_set.handraise) > 0

    def test_handraise_loaded_for_sakura(self):
        """sakura の [handraise] セクションが読み込まれる。"""
        phrase_set = load_filler_phrases("sakura")
        assert len(phrase_set.handraise) > 0

    def test_handraise_in_all_phrases(self):
        """all_phrases プロパティに handraise カテゴリが含まれる。"""
        phrase_set = load_filler_phrases("mimi")
        cats = {cat for cat, _ in phrase_set.all_phrases}
        assert "handraise" in cats

    def test_handraise_counted_in_len(self):
        """__len__ に handraise の数が含まれる。"""
        empty = FillerPhraseSet()
        assert len(empty) == 0

        # handraise だけのセット
        only_handraise = FillerPhraseSet(
            handraise=[FillerPhrase(text="testA"), FillerPhrase(text="testB")]
        )
        assert len(only_handraise) == 2


# ─── TestSelectFillerPhrase (Phase 0.5-A フェーズ 2) ─────────────────


class TestSelectFillerPhrase:
    """select_filler_phrase は Path と FillerPhrase の両方を返す。

    handraise wav 再生時に bubble.text として元フレーズを取得する用途。
    """

    def test_returns_none_when_no_cache(self):
        """wav cache が空のキャラなら (None, None, -1) を返す。"""
        result = select_filler_phrase("nonexistent_slug_xyz", "handraise")
        assert result == (None, None, -1)

    def test_returns_none_when_no_phrases(self):
        """phrase 定義もキャッシュも空なら (None, None, -1)。"""
        # nonexistent slug は filler_phrases ファイルもないので空
        result = select_filler_phrase("nonexistent_slug_xyz", "opener")
        assert result == (None, None, -1)
