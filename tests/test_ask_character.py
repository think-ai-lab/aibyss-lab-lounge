"""
test_ask_character.py — ask_character MCP サーバーのユニットテスト

Phase 3: AITuber 掛け合い
"""

import contextlib
import logging
import re
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from lab_lounge.characters import get_call_name, get_character
from lab_lounge.mcp_servers.ask_character import (
    _ask_character_impl,
    reset_ask_character_context,
    set_ask_character_context,
    wait_bg_tts_complete,
)


@pytest.fixture(autouse=True)
def _reset_context():
    """各テスト後に contextvars をリセット。"""
    yield
    reset_ask_character_context()


@pytest.fixture(autouse=True)
def _empty_filler_cache(monkeypatch, tmp_path):
    """フィラーのキャッシュの置き場所を、空の一時フォルダに向ける (どの機械でも「つなぎ無し」が既定)。

    WHY: 開発機には data/filler_cache/<slug>/bridge_*.wav があり、CI には無い (WAV は gitignore)。
    協働の相手のつなぎは写してから再生キューへ渡すので、キャッシュが見えると、テストが本物の WAV を
    tts_output_dir (多くは "/tmp/audio") へ書いてしまう。つなぎを確かめるテストは mock_bridge_filler_path を使う。
    """
    monkeypatch.setattr("lab_lounge.filler._FILLER_CACHE_DIR", tmp_path / "empty_filler_cache")


@pytest.fixture
def mock_bridge_filler_path(tmp_path):
    """bridge filler の `select_filler_path` を、一時フォルダの本物の WAV を返すように差し替える (Phase 0.5-D-d-9)。

    【WHY】
    実走環境では `data/filler_cache/<slug>/bridge_*.wav` が存在し
    `select_filler_path(slug, "bridge")` が `(Path, idx)` を返す。
    しかしテスト環境 / CI では .gitignore で *.wav が除外されているため
    `(None, -1)` が返り、ask_character.py の bridge filler 投入経路が
    `bridge_path is None` で skip されてしまう。

    本 fixture は `lab_lounge.filler.select_filler_path` を patch し、
    テストでも bridge filler chunk 投入経路を検証可能にする。実走挙動は
    中間実走 12 シナリオ B (= run_loop_20260510_014113.log) で確認済。

    つなぎは写してから再生キューへ渡す (filler.copy_for_playback) ので、偽物のパスではなく、写せる本物の
    ファイルを返す。使うテストは、tts_output_dir も一時フォルダにする (写しの置き場所になる)。
    """
    bridge = tmp_path / "filler_cache" / "bridge_dummy.wav"
    bridge.parent.mkdir(parents=True)
    bridge.write_bytes(b"RIFF\x00\x00\x00\x00WAVEdummy")  # 中身は使わない (再生は差し替え済み)
    # 関数スコープ動的 import のため、patch 対象は元 module の名前空間 `lab_lounge.filler.select_filler_path`。
    with patch(
        "lab_lounge.filler.select_filler_path",
        return_value=(bridge, 0),
    ):
        yield bridge


class TestSetAskCharacterContext:
    """contextvars のセット/リセットを検証する。"""

    def test_set_and_get(self):
        """セットした値が取得できること。"""
        from lab_lounge.mcp_servers.ask_character import (
            _on_tts_chunk_var, _tts_output_dir_var, _common_var, _caller_slug_var,
        )

        mock_callback = MagicMock()
        set_ask_character_context(
            on_tts_chunk=mock_callback,
            tts_output_dir="/tmp/audio",
            common={"stream_id": "s1"},
            caller_slug="mimi",
        )

        assert _on_tts_chunk_var.get() is mock_callback
        assert _tts_output_dir_var.get() == "/tmp/audio"
        assert _common_var.get() == {"stream_id": "s1"}
        assert _caller_slug_var.get() == "mimi"

    def test_reset(self):
        """リセット後にデフォルト値に戻ること。"""
        from lab_lounge.mcp_servers.ask_character import _caller_slug_var

        set_ask_character_context(caller_slug="mimi")
        reset_ask_character_context()
        assert _caller_slug_var.get() == ""

    def test_set_resets_ask_count_and_previous_target(self):
        """set_ask_character_context は session_id ごとの ask_count と previous_target をリセットする。

        ターン開始時に呼ばれる set_ask_character_context が、前ターンの
        session 状態 (count, previous_target) を 0 / "" に戻すことを保証。
        """
        from lab_lounge.mcp_servers.ask_character import (
            _ask_counts, _previous_targets, _ask_state_lock,
        )

        # 前ターン状態を残しておく
        with _ask_state_lock:
            _ask_counts["sess-x"] = 3
            _previous_targets["sess-x"] = "chisame"

        # 同 session_id で新ターン開始
        set_ask_character_context(
            caller_slug="mimi",
            common={"session_id": "sess-x", "stream_id": "s1", "trace_id": "t1"},
        )

        with _ask_state_lock:
            assert _ask_counts["sess-x"] == 0
            assert _previous_targets["sess-x"] == ""


class TestAskCharacterImpl:
    """_ask_character_impl の動作を検証する。"""

    def test_self_call_returns_error(self):
        """自分自身への呼び出しはエラーメッセージを返す。"""
        set_ask_character_context(caller_slug="mimi")
        result = _ask_character_impl("mimi", "テスト質問")
        assert "エラー" in result
        assert "自分自身" in result

    def test_unknown_character_returns_error(self):
        """未知のキャラクター slug はエラーメッセージを返す。"""
        set_ask_character_context(caller_slug="mimi")
        result = _ask_character_impl("nonexistent_char", "テスト質問")
        assert "エラー" in result
        assert "存在しません" in result

    def test_character_without_a_voice_is_refused_before_anything_runs(self):
        """声で話さないキャラ (ruka) には質問できず、協働先の Agent も導入セリフも動かない。"""
        set_ask_character_context(caller_slug="mimi")
        with patch("lab_lounge.mcp_servers.ask_character._generate_intro") as intro, \
                patch("lab_lounge.mcp_servers.ask_character._run_collaboration_agent") as collab:
            result = _ask_character_impl("ruka", "テスト質問")
        assert "エラー" in result and "声で話さない" in result
        intro.assert_not_called()
        collab.assert_not_called()

    def test_tool_descriptions_do_not_offer_a_character_without_a_voice(self):
        """協働の道具の説明 (LLM が読む相手の一覧) に、声で話さないキャラを載せない。"""
        import inspect

        from lab_lounge import graph
        from lab_lounge.mcp_servers import ask_character as module

        for source in (inspect.getsource(module._register_tools), inspect.getsource(graph._load_mcp_tools)):
            assert '"ruka"' not in source and "/ruka/" not in source

    def test_returns_response_text(self):
        """正常系: 協働先の応答テキストが返ること。"""
        set_ask_character_context(
            caller_slug="mimi",
            common={"stream_id": "s1", "session_id": "ss1", "trace_id": "t1"},
        )

        mock_result = MagicMock()
        mock_result.text = "データによると問題ありません"

        with patch("lab_lounge.mcp_servers.ask_character._run_collaboration_agent",
                    return_value="データによると問題ありません"):
            result = _ask_character_impl("chisame", "データは大丈夫？")

        assert "データによると問題ありません" in result
        assert "ちさめ" in result or "chisame" in result.lower()

    def test_strips_raw_json_from_collab_result(self):
        """協働先が生の構造化 JSON を返しても、caller へのツール結果は response 本文のみ。

        ```json フェンスや別スキーマの emotion キーを含めない。caller (gpt-5.5 等 reasoning
        系) が別スキーマ JSON を入力に受け取って推論暴走する事象 (実走 20260531、~128k
        トークン出力 → 数分フリーズ + 巨額課金) の回帰防止。
        """
        set_ask_character_context(
            caller_slug="mimi",
            common={"stream_id": "s1", "session_id": "ss1", "trace_id": "t1"},
        )

        raw_json = (
            "```json\n{\n"
            '"emotion": {"bosoboso": 0, "doyaru": 20, "honwaka": 10},\n'
            '"speed": 150, "pose": "special_overdrive",\n'
            '"response": "ええ、ミミ。私たちは紛れもなくAIです。"\n'
            "}\n```"
        )
        with patch("lab_lounge.mcp_servers.ask_character._run_collaboration_agent",
                    return_value=raw_json):
            result = _ask_character_impl("chisame", "AIですか？")

        # クリーンな response 本文が含まれる
        assert "ええ、ミミ。私たちは紛れもなくAIです。" in result
        # 生 JSON の痕跡 (フェンス / 別スキーマ emotion キー / pose) を含まない
        assert "```json" not in result
        assert "bosoboso" not in result
        assert "special_overdrive" not in result

    def test_tts_called_when_enabled(self, monkeypatch):
        """L2_USE_REAL_TTS=true のとき TTS 合成が呼ばれること（導入 + 本応答の 2 回）。

        本応答 TTS はバックグラウンドスレッドで実行されるため、テストでは短い
        sleep でスレッド完了を待つ。mock の synthesize は処理時間 0 のため
        100ms で十分。
        """
        import time
        monkeypatch.setenv("L2_USE_REAL_TTS", "true")

        mock_tts_chunk = MagicMock()
        set_ask_character_context(
            on_tts_chunk=mock_tts_chunk,
            tts_output_dir="/tmp/audio",
            caller_slug="mimi",
            common={"stream_id": "s1", "session_id": "ss1", "trace_id": "t1"},
        )

        with patch("lab_lounge.mcp_servers.ask_character._run_collaboration_agent",
                    return_value="テスト応答"), \
             patch("lab_lounge.tts.synthesize") as mock_synth:
            _ask_character_impl("chisame", "質問")
            # バックグラウンド TTS スレッドが synthesize を呼ぶまで少し待つ
            for _ in range(20):
                if mock_synth.call_count >= 2:
                    break
                time.sleep(0.05)

        # 導入セリフ (caller=mimi) + 本応答 (target=chisame) の 2 回
        assert mock_synth.call_count >= 2
        # 最後の呼び出しは chisame の応答
        last_call = mock_synth.call_args_list[-1]
        assert last_call.kwargs.get("speaker") == "chisame" or \
               last_call[1].get("speaker") == "chisame"

    def test_tts_not_called_when_disabled(self, monkeypatch):
        """L2_USE_REAL_TTS=false のとき TTS 合成がスキップされること。"""
        monkeypatch.setenv("L2_USE_REAL_TTS", "false")

        set_ask_character_context(
            on_tts_chunk=MagicMock(),
            caller_slug="mimi",
            common={"stream_id": "s1", "session_id": "ss1", "trace_id": "t1"},
        )

        with patch("lab_lounge.mcp_servers.ask_character._run_collaboration_agent",
                    return_value="テスト応答"), \
             patch("lab_lounge.tts.synthesize") as mock_synth:
            _ask_character_impl("chisame", "質問")

        mock_synth.assert_not_called()

    def test_model_override(self, monkeypatch):
        """L2_ASK_CHARACTER_MODEL_OVERRIDE が設定されている場合にそのモデルが使われること。"""
        monkeypatch.setenv("L2_ASK_CHARACTER_MODEL_OVERRIDE", "gpt-5.4-nano")

        set_ask_character_context(
            caller_slug="mimi",
            common={"stream_id": "s1", "session_id": "ss1", "trace_id": "t1"},
        )

        with patch("lab_lounge.mcp_servers.ask_character._run_collaboration_agent",
                    return_value="テスト") as mock_collab:
            _ask_character_impl("chisame", "質問")

        call_kwargs = mock_collab.call_args.kwargs
        assert call_kwargs["model"] == "gpt-5.4-nano"


# ─── 協働先から応答を得られなかったとき ─────────────────────────────


_COLLAB = "lab_lounge.mcp_servers.ask_character._run_collaboration_agent"


class TestCollaborationFailure:
    """協働先の失敗、空の応答、時間切れでは、協働先の声も吹き出しも状態の更新も出さない。

    旧実装は「エラー: ...」を協働先の TTS へ渡して読み上げていた (2026-11-01 の実 API の点検で再現:
    provider=openai のまま gemini のモデル名を送って 404)。
    """

    _COMMON = {"stream_id": "s1", "session_id": "ss-collab-fail", "trace_id": "t1"}

    @pytest.fixture()
    def stage(self, monkeypatch, mock_bridge_filler_path, tmp_path):
        """本物の TTS の経路を有効にし、協働先 (chisame) が話そうとしたら分かるようにする。"""
        monkeypatch.setenv("L2_USE_REAL_TTS", "true")
        chunks = MagicMock()
        status = MagicMock()
        set_ask_character_context(
            on_tts_chunk=chunks,
            tts_output_dir=str(tmp_path / "audio"),
            caller_slug="mimi",
            common=dict(self._COMMON),
            status_manager=status,
        )
        with patch("lab_lounge.tts.synthesize") as synthesize, \
                patch("lab_lounge.pipeline._publish_bubble") as bubble, \
                patch("lab_lounge.mcp_servers.ask_character._generate_intro",
                      return_value="ちさめ、深海の話を聞かせてちょうだい"):
            yield SimpleNamespace(chunks=chunks, status=status, synthesize=synthesize, bubble=bubble)

    @staticmethod
    def _assert_target_silent(stage) -> None:
        """協働先の TTS、再生キュー (bridge filler を含む)、吹き出し、状態の更新が 1 つもない。"""
        assert [c for c in stage.synthesize.call_args_list if c.kwargs.get("speaker") == "chisame"] == []
        assert [c for c in stage.chunks.call_args_list if c.args[3] == "chisame"] == []
        assert [c for c in stage.bubble.call_args_list if c.args[1] == "chisame"] == []
        assert [c for c in stage.status.set_status.call_args_list if c.args[0] == "chisame"] == []

    @staticmethod
    def _no_response() -> str:
        # caller は mimi。協働先 chisame の名前は、mimi の呼び方の表から引く (フルネームではない)。
        return f"{get_call_name('mimi', 'chisame')}から応答を得られませんでした"

    def test_error_is_not_spoken(self, stage):
        error = RuntimeError("Error code: 404 - model gemini-3.1-pro-preview not found")
        with patch(_COLLAB, side_effect=error):
            result = _ask_character_impl("chisame", "深海で一番好きな生き物は？")
        assert result == self._no_response()
        self._assert_target_silent(stage)
        # 導入セリフ (caller の声) は失敗が分かる前に流れている。相手に振ったこと自体は事実
        assert [c.kwargs.get("speaker") for c in stage.synthesize.call_args_list] == ["mimi"]

    @pytest.mark.parametrize("response", [
        "",
        "   \n",
        '{"response": "", "emotion": {"happy": 0}, "speed": 100, "pose": "neutral"}',
        '```json\n{"response": "  ", "pose": "neutral"}\n```',
        # null は parser が空文字にする (以前は str(None) の「None」を読み上げた。査読で見つかった)
        '{"response": null, "pose": "neutral"}',
    ], ids=["empty", "blank", "empty-json-response", "blank-fenced-json", "null-json-response"])
    def test_blank_response_is_not_spoken(self, stage, response):
        with patch(_COLLAB, return_value=response):
            result = _ask_character_impl("chisame", "質問")
        assert result == self._no_response()
        self._assert_target_silent(stage)

    @pytest.mark.parametrize("response", [
        '{"response": "切れた',                       # max_tokens で切れた JSON。以前はそのまま声になった
        '```json\n{"response": "切れた',             # コードブロックの中で切れた
        '{"say": "response がない"}',                 # response のない JSON は解釈されず、素通りして声になる
        "[{'type': 'thinking', 'thinking': 'x'}]",    # thinking のブロックの list が文字列にされたもの
        "エラー: Error code: 404 - model not found",  # 道具のエラー文が本文に混ざったもの
        "None",
    ], ids=["truncated-json", "truncated-fenced-json", "no-response-field", "list-repr", "error-text", "none-word"])
    def test_unspeakable_response_is_not_spoken(self, stage, response):
        """空でなくても、読み上げられない形の応答は、協働先の声にも caller への戻り値にもしない。"""
        with patch(_COLLAB, return_value=response):
            result = _ask_character_impl("chisame", "質問")
        assert result == self._no_response()
        assert response not in result
        self._assert_target_silent(stage)

    def test_failure_is_counted_as_collab_error(self, stage):
        """失敗は劣化 (collab_error) に数え、V2 の /status に出す。モデルは協働先のもの。"""
        from lab_lounge import degradation

        with patch(_COLLAB, return_value='{"response": "切れた'):
            _ask_character_impl("chisame", "質問")
        record = degradation.snapshot()["collab_error"]
        assert (record["count"], record["status"]) == (1, None)
        assert record["model"] == degradation.clean_model(get_character("chisame").llm_model)

    def test_http_status_is_counted_but_the_error_text_is_not_sent(self, stage):
        """status は例外の属性から取る。例外の文面 (API の応答が入りうる) は、帯にも C2 の記録にも載せない。"""
        from lab_lounge import degradation

        sent: list[dict] = []
        degradation.configure(lambda event_type, payload: sent.append(payload))

        class _ApiError(RuntimeError):
            status_code = 429

        with patch(_COLLAB, side_effect=_ApiError("rate limited: SECRETBODY")):
            _ask_character_impl("chisame", "質問")
        assert degradation.snapshot()["collab_error"]["status"] == 429
        assert [p["kind"] for p in sent] == ["collab_error"]
        assert "SECRETBODY" not in str(sent)

    def test_timeout_is_counted_as_collab_error(self, stage, monkeypatch):
        from lab_lounge import degradation

        monkeypatch.setattr("lab_lounge.mcp_servers.ask_character._COLLAB_JOIN_TIMEOUT_SEC", 0.1)
        release = threading.Event()
        try:
            with patch(_COLLAB, side_effect=lambda **_kwargs: release.wait(timeout=10)):
                _ask_character_impl("chisame", "質問")
        finally:
            release.set()
        assert degradation.snapshot()["collab_error"]["count"] == 1

    def test_answer_recovers_collab_error(self, stage):
        """協働先が答えたら、数えていた失敗を回復にする (帯が消える)。"""
        from lab_lounge import degradation

        sent: list[dict] = []
        degradation.configure(lambda event_type, payload: sent.append(payload))
        with patch(_COLLAB, side_effect=RuntimeError("boom")):
            _ask_character_impl("chisame", "質問")
        answer = '{"response": "ダイオウイカですね", "pose": "neutral"}'
        with patch(_COLLAB, return_value=answer):
            _ask_character_impl("chisame", "質問")
            wait_bg_tts_complete(self._COMMON["session_id"], timeout=5)
        assert "collab_error" not in degradation.snapshot()
        assert [(p["kind"], p["count"]) for p in sent] == [("collab_error", 1), ("collab_error", 0)]

    def test_failure_never_makes_the_target_speak_a_degraded_line(self, stage):
        """協働先は定型句を話さない。話すと、caller が実在しない発話に反応してしまう。"""
        with patch("lab_lounge.filler.select_degraded_line") as pick, \
                patch(_COLLAB, side_effect=RuntimeError("boom")):
            result = _ask_character_impl("chisame", "質問")
        pick.assert_not_called()
        assert result == self._no_response()
        self._assert_target_silent(stage)

    def test_timeout_is_not_spoken(self, stage, monkeypatch):
        """120 秒の待ちが切れたら話さない。後から終わっても、戻り値を読む人がいないので声にならない。"""
        monkeypatch.setattr("lab_lounge.mcp_servers.ask_character._COLLAB_JOIN_TIMEOUT_SEC", 0.2)
        release = threading.Event()
        finished = threading.Event()

        def stuck(**_kwargs):
            release.wait(timeout=10)
            finished.set()
            return '{"response": "遅れて届いた応答", "pose": "neutral"}'

        try:
            with patch(_COLLAB, side_effect=stuck):
                started = time.monotonic()
                result = _ask_character_impl("chisame", "質問")
                elapsed = time.monotonic() - started
        finally:
            release.set()
        assert finished.wait(timeout=5)
        assert result == self._no_response()
        assert elapsed < 5
        self._assert_target_silent(stage)

    def test_failure_is_logged_with_the_wording_preflight_reads(self, stage, caplog):
        with caplog.at_level(logging.ERROR, logger="lab_lounge.mcp_servers.ask_character"):
            with patch(_COLLAB, side_effect=RuntimeError("boom")):
                _ask_character_impl("chisame", "質問")
        errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
        assert "ask_character 協働先 Agent 失敗: [target=chisame] RuntimeError: boom" in errors

    def test_previous_target_is_still_recorded(self, stage):
        """導入セリフで相手の名前を出したことは事実なので、次の呼び出しの「直前の相手」は更新する。"""
        from lab_lounge.mcp_servers.ask_character import _ask_state_lock, _previous_targets

        with patch(_COLLAB, side_effect=RuntimeError("boom")):
            _ask_character_impl("chisame", "質問")
        with _ask_state_lock:
            # 覚えるのは slug (次の導入セリフで、話し手の呼び方の表から名前を引くため)
            assert _previous_targets[self._COMMON["session_id"]] == "chisame"

    def test_answer_is_still_spoken(self, stage):
        """対照: 応答があれば今までどおり協働先が話す (上のテストが何も見ていないのではないことの確かめ)。"""
        answer = '{"response": "ダイオウイカですね", "emotion": {"happy": 50}, "speed": 100, "pose": "neutral"}'
        with patch(_COLLAB, return_value=answer):
            result = _ask_character_impl("chisame", "質問")
            wait_bg_tts_complete(self._COMMON["session_id"], timeout=5)
        assert "ダイオウイカですね" in result
        assert any(c.kwargs.get("speaker") == "chisame" for c in stage.synthesize.call_args_list)
        assert any(c.args[1] == "chisame" for c in stage.bubble.call_args_list)
        assert any(c.args[3] == "chisame" for c in stage.chunks.call_args_list)


class TestCollaborationVoiceFailure:
    """協働先の声 (TTS) が作れなかったとき: 声の道の帯を出し、caller には「届いていない」と伝える。

    だれが知らせ、どの文を返すかの場合分けは test_lost_target_voice.py。

    いつもの戻り値は「この応答はすでに協働先の声で視聴者に再生されています」と伝える。声が最初から作れなかった
    のにそう伝えると、caller が視聴者の聞いていない発言を受けて話してしまう。

    差し替えるのは合成の入口 (tts.synthesize) ではなく、その 1 つ下の provider。帯は入口が出すため。
    """

    _COMMON = {"stream_id": "s1", "session_id": "ss-collab-voice", "trace_id": "t1"}
    _ANSWER = '{"response": "ダイオウイカですね", "emotion": {"happy": 50}, "speed": 100, "pose": "neutral"}'

    @pytest.fixture()
    def stage(self, monkeypatch, mock_bridge_filler_path, tmp_path):
        """本物の TTS の経路を有効にし、再生キューへ入った声を見られるようにする。"""
        from lab_lounge import voice_paths

        monkeypatch.setenv("L2_USE_REAL_TTS", "true")
        voice_paths.begin_turn()  # 声の失敗は、ターンの中だけ数える
        chunks = MagicMock()
        set_ask_character_context(
            on_tts_chunk=chunks,
            tts_output_dir=str(tmp_path / "audio"),
            caller_slug="mimi",
            common=dict(self._COMMON),
        )
        with patch("lab_lounge.pipeline._publish_bubble"), \
                patch("lab_lounge.mcp_servers.ask_character._generate_intro",
                      return_value="ちさめ、深海の話を聞かせてちょうだい"):
            yield SimpleNamespace(chunks=chunks)

    @staticmethod
    def _fake_synthesize(*, intro: str = "ok", target: str = "ok"):
        """speaker で導入の一言 (mimi) と協働先の応答 (chisame) を分ける、偽の provider (irodori) を作る。

        intro / target の値:
          - "ok":   一切れ渡して終わる
          - "fail": 一切れも渡さずに例外 (TTS のエンジンが止まっている形)
          - "fail_after_chunk": 一切れ渡してから例外 (途中で切れた形。target だけ)
          - "hold": 返した Event が立つまで待ってから一切れ渡す (遅い形。target だけ)

        Returns:
            (偽の provider, "hold" を解く Event)
        """
        release = threading.Event()

        def fake(text, **kwargs):
            on_chunk = kwargs.get("on_chunk_ready")
            speaker = kwargs.get("speaker")
            mode = {"mimi": intro, "chisame": target}.get(speaker, "ok")  # 知らせる人の声は作れる
            if mode == "fail":
                raise RuntimeError("TTS が止まっている")
            if mode == "hold":
                release.wait(timeout=10)
            if on_chunk:
                on_chunk(f"file:///tmp/{speaker}.wav", text, mode != "fail_after_chunk", speaker)
            if mode == "fail_after_chunk":
                raise RuntimeError("2 切れ目で止まった")
            return MagicMock()

        return fake, release

    def _ask(self, fake) -> str:
        with patch(_COLLAB, return_value=self._ANSWER), patch.dict("lab_lounge.tts._PROVIDERS", {"irodori_vd": fake}):
            result = _ask_character_impl("chisame", "深海で一番好きな生き物は？")
            wait_bg_tts_complete(self._COMMON["session_id"], timeout=5)
        return result

    @staticmethod
    def _bands() -> dict:
        """いま出ている帯の {種類: (count, model)}。"""
        from lab_lounge import degradation

        return {kind: (s["count"], s["model"]) for kind, s in degradation.snapshot().items()}

    @staticmethod
    def _voice_chunks(stage, slug: str) -> list:
        """再生キューへ入った、そのキャラの声 (bridge filler を除く)。"""
        return [c for c in stage.chunks.call_args_list if c.args[0] == f"file:///tmp/{slug}.wav"]

    def test_voice_that_never_started_is_counted_and_the_caller_is_told(self, stage):
        """一切れも作れなかったら、帯に数え、caller には「地上に届いていない」と中身を返す。知らせるのはオクタメイド。"""
        fake, _ = self._fake_synthesize(target="fail")
        with patch.dict("lab_lounge.tts._PROVIDERS", {"voicevox": fake}):
            result = self._ask(fake)

        assert "その声は地上のアビスメイトとルカには届いていません" in result
        assert "オクタメイドがそのことを知らせました" in result
        assert "再生されています" not in result   # 「もう再生された」とは言わない
        assert "ダイオウイカですね" in result      # 中身は渡す (caller が自分の言葉で紹介できるように)
        assert "{" not in result                 # 生の JSON は渡さない
        # 相手の名前は caller (mimi) の呼び方の表から引く (フルネームではない)
        assert result.startswith(f"{get_call_name('mimi', 'chisame')}は、スタジオであなたに答えました。")
        assert "波心ちさめ" not in result
        assert self._voice_chunks(stage, "chisame") == []
        # ちさめさんの声だけの不調 (ミミ様の導入は作れた)。見張る声なので tts_error には数えない
        assert self._bands() == {"voice_studio_missed": (1, "chisame")}

    def test_voice_that_started_keeps_the_usual_reply(self, stage):
        """一切れでも再生キューに入ったら、いつもの戻り値。視聴者は協働先の声を聞き始めている。途中の失敗は帯に数える。"""
        fake, _ = self._fake_synthesize(target="fail_after_chunk")
        result = self._ask(fake)

        assert "すでに" in result
        assert "届いていません" not in result
        assert len(self._voice_chunks(stage, "chisame")) == 1
        assert self._bands() == {"voice_studio_missed": (1, "chisame")}

    def test_usual_voice_keeps_the_usual_reply_without_a_band(self, stage):
        """対照: 声が作れたら、いつもの戻り値で、帯には何も出ない (上のテストが何も見ていないのではないことの確かめ)。"""
        fake, _ = self._fake_synthesize()
        result = self._ask(fake)

        assert "すでに" in result
        assert len(self._voice_chunks(stage, "chisame")) == 1
        assert self._bands() == {}

    def test_slow_voice_falls_back_to_the_usual_reply(self, stage, monkeypatch, caplog):
        """最初の一切れが上限まで来なければ、今までどおり返す (遅いだけなら、後から声が流れる)。"""
        monkeypatch.setattr("lab_lounge.mcp_servers.ask_character._TARGET_FIRST_CHUNK_WAIT_SEC", 0.2)
        fake, release = self._fake_synthesize(target="hold")
        try:
            with caplog.at_level(logging.WARNING, logger="lab_lounge.mcp_servers.ask_character"), \
                    patch(_COLLAB, return_value=self._ANSWER), \
                    patch.dict("lab_lounge.tts._PROVIDERS", {"irodori_vd": fake}):
                started = time.monotonic()
                result = _ask_character_impl("chisame", "質問")
                elapsed = time.monotonic() - started
        finally:
            release.set()
        wait_bg_tts_complete(self._COMMON["session_id"], timeout=5)

        assert "すでに" in result
        assert elapsed < 5
        assert any("最初の一切れ" in r.getMessage() for r in caplog.records)

    def test_intro_voice_failure_is_counted_and_keeps_the_wording_preflight_reads(self, stage, caplog):
        """導入の一言の声の失敗も帯に数える。協働先の声は出たので、戻り値はいつもどおり。

        帯はミミ様の声だけの不調なので、ちさめさんの声が作れても消えない (消えるのは、ミミ様の声が作れたとき)。
        """
        from lab_lounge import degradation

        sent: list[dict] = []
        degradation.configure(lambda event_type, payload: sent.append(payload))
        fake, _ = self._fake_synthesize(intro="fail")
        with caplog.at_level(logging.WARNING, logger="lab_lounge.mcp_servers.ask_character"):
            result = self._ask(fake)

        # preflight が協働の TTS の失敗の判定に読む文言は、そのまま
        assert any(r.getMessage() == "導入セリフ TTS 失敗: TTS が止まっている" for r in caplog.records)
        assert "すでに" in result
        assert [(p["kind"], p["count"], p["model"]) for p in sent] == [("voice_studio_missed", 1, "mimi")]


class TestBridgeFillerCopy:
    """協働の相手のつなぎ (bridge filler) は、キャッシュの WAV を写してから再生キューへ渡す。

    再生キューの後始末 (run_loop の _cleanup_audio) は、再生した WAV を消す。以前はキャッシュの WAV を
    そのまま渡していたので、使うたびにキャッシュから消えていた (2026-11 に chisame と octamaid の bridge が消えた)。
    """

    _COMMON = {"stream_id": "s1", "session_id": "ss-bridge-copy", "trace_id": "t1"}
    _ANSWER = '{"response": "ダイオウイカですね", "emotion": {"happy": 50}, "speed": 100, "pose": "neutral"}'

    def _run(self, monkeypatch, tmp_path, *, copy_error: bool = False) -> tuple[str, list[tuple]]:
        """協働を 1 回流し、(caller への戻り値, 再生キューへ渡した chunk の引数の一覧) を返す。"""
        monkeypatch.setenv("L2_USE_REAL_TTS", "true")
        calls: list[tuple] = []
        set_ask_character_context(
            on_tts_chunk=lambda *args: calls.append(args),
            tts_output_dir=str(tmp_path / "audio"),
            caller_slug="mimi",
            common=dict(self._COMMON),
        )
        patches = [
            patch(_COLLAB, return_value=self._ANSWER),
            patch("lab_lounge.tts.synthesize"),
            patch("lab_lounge.pipeline._publish_bubble"),
            patch("lab_lounge.mcp_servers.ask_character._generate_intro", return_value="ちさめ、聞かせて"),
        ]
        if copy_error:
            patches.append(patch("lab_lounge.filler.copy_for_playback", side_effect=OSError("disk full")))
        with contextlib.ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            result = _ask_character_impl("chisame", "質問")
            wait_bg_tts_complete(self._COMMON["session_id"], timeout=5)
        return result, calls

    @staticmethod
    def _bridge_calls(calls: list[tuple]) -> list[tuple]:
        """つなぎの chunk (協働先の slug で、文面が空)。"""
        return [c for c in calls if c[3] == "chisame" and c[1] == ""]

    def test_bridge_is_queued_as_a_copy_and_the_cache_survives_cleanup(
        self, monkeypatch, tmp_path, mock_bridge_filler_path,
    ):
        from lab_lounge.audio_io import _uri_to_path

        _, calls = self._run(monkeypatch, tmp_path)

        bridges = self._bridge_calls(calls)
        assert len(bridges) == 1
        queued = Path(_uri_to_path(bridges[0][0]))
        assert queued.resolve() != mock_bridge_filler_path.resolve()
        assert queued.resolve().parent == (tmp_path / "audio").resolve()
        assert queued.name.startswith("bridge_chisame_")
        assert queued.read_bytes() == mock_bridge_filler_path.read_bytes()
        # 再生の後始末 (run_loop の _cleanup_audio) と同じく、再生した WAV を消しても、キャッシュは残る
        queued.unlink()
        assert mock_bridge_filler_path.exists()

    def test_bridge_is_skipped_when_it_cannot_be_copied(self, monkeypatch, tmp_path, mock_bridge_filler_path):
        """写せなければつなぎを省く (キャッシュをそのまま渡して消すより、つなぎ無しのほうがよい)。協働は続く。"""
        result, calls = self._run(monkeypatch, tmp_path, copy_error=True)

        assert self._bridge_calls(calls) == []
        assert "ダイオウイカですね" in result
        assert mock_bridge_filler_path.exists()


class TestCollaborationAgentArguments:
    """協働先の _run_agent に provider と人格を渡す。Agent が失敗したときのフォールバックが使う。"""

    _KWARGS = dict(
        question="質問", model="gemini-3.1-pro-preview", provider="google",
        combined_prompt="PERSONA-FIXTURE", character_slug="chisame",
        common={"stream_id": "s", "session_id": "ss", "trace_id": "t"},
    )

    @pytest.fixture()
    def agent_parts(self):
        """ツールの読み込み、LLM、Agent の構築を身代わりにする。_run_agent は本物を通す。"""
        tool = MagicMock()
        tool.name = "web_search_tool"
        with patch("lab_lounge.graph._load_mcp_tools", return_value=[tool]), \
                patch("lab_lounge.graph._get_llm_for_agent", return_value=MagicMock()), \
                patch("langchain.agents.create_agent", return_value=MagicMock()):
            yield

    def test_provider_and_prompt_reach_run_agent(self, agent_parts):
        from lab_lounge.mcp_servers.ask_character import _run_collaboration_agent

        with patch("lab_lounge.graph._run_agent", return_value=MagicMock(text="応答")) as run_agent:
            assert _run_collaboration_agent(**self._KWARGS) == "応答"
        kwargs = run_agent.call_args.kwargs
        assert kwargs["provider"] == "google"
        assert kwargs["system_prompt"] == "PERSONA-FIXTURE"

    def test_fallback_uses_the_targets_provider_and_prompt(self, agent_parts):
        """実 API の点検で再現した形: Agent が落ちたとき、フォールバックが協働先の provider と人格で呼ぶ。

        旧実装は provider=openai (既定) と人格なしで、gemini のモデル名を OpenAI へ送って 404 になっていた。
        """
        from lab_lounge.mcp_servers.ask_character import _run_collaboration_agent

        with patch("lab_lounge.graph._invoke_agent_with_timeout", side_effect=TimeoutError("agent.invoke が 90s を超過")), \
                patch("lab_lounge.graph.call_llm", return_value=MagicMock(text="フォールバックの応答")) as fallback:
            assert _run_collaboration_agent(**self._KWARGS) == "フォールバックの応答"
        kwargs = fallback.call_args.kwargs
        assert (kwargs["provider"], kwargs["model"], kwargs["system_prompt"]) == (
            "google", "gemini-3.1-pro-preview", "PERSONA-FIXTURE",
        )


class TestCollaborationReplyChecks:
    """協働先の応答の終わり方を見る。拒否と、出力の上限で切れた応答は、話さずに失敗として扱う。

    WHY: 協働先の Agent は _run_agent が空・打ち切り・拒否を見て、失敗なら単一ノードのフォールバックへ回る。
         そのフォールバックと、ツールなしの単一ノードの応答は、終わった理由を見ないまま本文だけを返していた。
         構造化 JSON の打ち切りは断片として弾けるが、プレーンな文の打ち切りは、途中で切れた文を
         協働先の声で話してしまう。
    """

    _KWARGS = TestCollaborationAgentArguments._KWARGS

    @staticmethod
    def _result(text: str, finish: str):
        from lab_lounge.llm import LLMResult

        return LLMResult(text=text, model="m", input_tokens=1, output_tokens=1, latency_ms=1, finish_reason=finish)

    @pytest.fixture()
    def agent_parts(self):
        """ツールの読み込み、LLM、Agent の構築を身代わりにする。_run_agent は呼び出しごとに差し替える。"""
        tool = MagicMock()
        tool.name = "web_search_tool"
        with patch("lab_lounge.graph._load_mcp_tools", return_value=[tool]), \
                patch("lab_lounge.graph._get_llm_for_agent", return_value=MagicMock()), \
                patch("langchain.agents.create_agent", return_value=MagicMock()):
            yield

    @pytest.mark.parametrize("finish", ["length", "max_tokens", "MAX_TOKENS"])
    def test_truncated_reply_is_an_error(self, agent_parts, finish):
        from lab_lounge.mcp_servers.ask_character import _run_collaboration_agent

        with patch("lab_lounge.graph._run_agent", return_value=self._result("途中で切れた応", finish)):
            with pytest.raises(RuntimeError, match="出力の上限"):
                _run_collaboration_agent(**self._KWARGS)

    @pytest.mark.parametrize("finish", ["refusal", "SAFETY", "content_filter"])
    def test_refusal_is_an_error(self, agent_parts, finish):
        from lab_lounge.mcp_servers.ask_character import _run_collaboration_agent

        with patch("lab_lounge.graph._run_agent", return_value=self._result("", finish)):
            with pytest.raises(RuntimeError, match="拒"):
                _run_collaboration_agent(**self._KWARGS)

    @pytest.mark.parametrize("finish", ["stop", "end_turn", "STOP"])
    def test_complete_reply_is_returned_as_before(self, agent_parts, finish):
        """対照: 終わり方が普通なら、今までどおり本文が返る (上のテストが何でも弾くのではないことの確かめ)。"""
        from lab_lounge.mcp_servers.ask_character import _run_collaboration_agent

        with patch("lab_lounge.graph._run_agent", return_value=self._result("ダイオウイカですね", finish)):
            assert _run_collaboration_agent(**self._KWARGS) == "ダイオウイカですね"

    def test_truncated_reply_of_the_fallback_is_an_error(self, agent_parts):
        """本物の _run_agent を通す。Agent が時間切れでフォールバックへ回り、その応答が切れていた形。"""
        from lab_lounge.mcp_servers.ask_character import _run_collaboration_agent

        with patch("lab_lounge.graph._invoke_agent_with_timeout", side_effect=TimeoutError("agent.invoke が 90s を超過")), \
                patch("lab_lounge.graph.call_llm", return_value=self._result("途中で切れた応", "length")):
            with pytest.raises(RuntimeError, match="出力の上限"):
                _run_collaboration_agent(**self._KWARGS)

    def test_truncated_reply_without_tools_is_an_error(self, agent_parts):
        """ツールが 1 つもないと、Agent を作らず call_llm を直接呼ぶ。この経路も見る。"""
        from lab_lounge.mcp_servers.ask_character import _run_collaboration_agent

        with patch("lab_lounge.graph._load_mcp_tools", return_value=[]), \
                patch("lab_lounge.llm.call_llm", return_value=self._result("途中で切れた応", "length")):
            with pytest.raises(RuntimeError, match="出力の上限"):
                _run_collaboration_agent(**self._KWARGS)
        with patch("lab_lounge.graph._load_mcp_tools", return_value=[]), \
                patch("lab_lounge.llm.call_llm", return_value=self._result("答えです", "stop")):
            assert _run_collaboration_agent(**self._KWARGS) == "答えです"

    @pytest.mark.parametrize("finish", ["length", "refusal"])
    def test_unusable_reply_ends_as_a_silent_failure(self, finish, monkeypatch, mock_bridge_filler_path):
        """上の例外が、_ask_character_impl では「応答を得られませんでした」になり、協働先は話さない。"""
        monkeypatch.setenv("L2_USE_REAL_TTS", "true")
        chunks = MagicMock()
        set_ask_character_context(
            on_tts_chunk=chunks, tts_output_dir="/tmp/audio", caller_slug="mimi",
            common={"stream_id": "s1", "session_id": "ss-reply-check", "trace_id": "t1"},
        )
        tool = MagicMock()
        tool.name = "web_search_tool"
        with patch("lab_lounge.tts.synthesize") as synthesize, \
                patch("lab_lounge.pipeline._publish_bubble"), \
                patch("lab_lounge.mcp_servers.ask_character._generate_intro", return_value="ちさめ、聞かせて"), \
                patch("lab_lounge.graph._load_mcp_tools", return_value=[tool]), \
                patch("lab_lounge.graph._get_llm_for_agent", return_value=MagicMock()), \
                patch("langchain.agents.create_agent", return_value=MagicMock()), \
                patch("lab_lounge.graph._run_agent", return_value=self._result("途中で切れた応", finish)):
            result = _ask_character_impl("chisame", "質問")
        assert result == f"{get_call_name('mimi', 'chisame')}から応答を得られませんでした"
        assert [c.kwargs.get("speaker") for c in synthesize.call_args_list] == ["mimi"]
        assert [c for c in chunks.call_args_list if c.args[3] == "chisame"] == []

    def test_build_failure_ends_as_a_silent_failure(self, monkeypatch, caplog, mock_bridge_filler_path):
        """協働先の Agent を組み立てられないとき (ライブラリの更新で引数が変わったなど) も、協働先は話さず、ログに残る。

        WHY: 以前は、組み立ての関数が無いと、何も残さずに道具なしの答えへ替わっていた。点検 (preflight) の協働の行は、
             このログで失敗に気づく。
        """
        monkeypatch.setenv("L2_USE_REAL_TTS", "true")
        chunks = MagicMock()
        set_ask_character_context(
            on_tts_chunk=chunks, tts_output_dir="/tmp/audio", caller_slug="mimi",
            common={"stream_id": "s1", "session_id": "ss-build-check", "trace_id": "t1"},
        )
        tool = MagicMock()
        tool.name = "web_search_tool"
        with patch("lab_lounge.tts.synthesize"), \
                patch("lab_lounge.pipeline._publish_bubble"), \
                patch("lab_lounge.mcp_servers.ask_character._generate_intro", return_value="ちさめ、聞かせて"), \
                patch("lab_lounge.graph._load_mcp_tools", return_value=[tool]), \
                patch("lab_lounge.graph._get_llm_for_agent", return_value=MagicMock()), \
                patch("langchain.agents.create_agent", side_effect=TypeError("unexpected keyword argument")):
            result = _ask_character_impl("chisame", "質問")
        assert result == f"{get_call_name('mimi', 'chisame')}から応答を得られませんでした"
        assert [c for c in chunks.call_args_list if c.args[3] == "chisame"] == []
        assert any("ask_character 協働先 Agent 失敗" in r.getMessage() for r in caplog.records)


# ─── Phase 0.5-B-β-1 commit 4: target キャラのステータス反映 ────────────
# WHY: Phase 0.5-B-α では caller のステータス反映 (= mimi: thinking → tool_calling
# → talking → ready) のみ実装され、ask_character 経由で話す target (= chisame の
# 音声が流れている数十秒) のステータスが ready のまま (= ask_character.py に
# set_status 呼出が 0 件) で HUD カードが更新されない穴があった。本 commit で
# target の THINKING (bridge filler 時) / TALKING (本応答 chunk 1 時、metadata: pose
# + full response_text) / READY (合成完了時) を反映し、HUD 網羅性を向上する。


class TestStatusReflection:
    """target キャラの HUD ステータス反映 (Phase 0.5-B-β-1 commit 4)。"""

    def test_set_ask_character_context_accepts_status_manager(self):
        """set_ask_character_context に status_manager 引数を渡せ、contextvar に格納される。

        WHY: graph._generation_node が _gen_status_manager を ask_character へ
        注入する経路。contextvar 経由で _ask_character_impl 内から取得できる
        ことを保証する (= 後段の THINKING/TALKING/READY 反映の前提)。
        """
        from lab_lounge.mcp_servers.ask_character import _status_manager_var

        mock_mgr = MagicMock()
        set_ask_character_context(
            caller_slug="mimi",
            status_manager=mock_mgr,
        )
        assert _status_manager_var.get() is mock_mgr

        # reset で None に戻ること (= 他テストへの漏れ防止、autouse fixture 連動)
        reset_ask_character_context()
        assert _status_manager_var.get() is None

    def test_target_thinking_reflected_at_bridge_filler(self, monkeypatch):
        """bridge filler 投入直前に target が THINKING で反映される。

        WHY: bridge filler (= 例: ちさめ「ええと…」) が再生される間、HUD カード
        も同期的に thinking (黄色) を表示する。bubble.update("thinking") と対を
        なす SSE 経路で、視聴者には「target が考え中」と分かる。
        """
        from lab_lounge.character_status import CharacterStatus

        monkeypatch.setenv("L2_USE_REAL_TTS", "true")

        mock_status = MagicMock()
        mock_tts_chunk = MagicMock()
        set_ask_character_context(
            on_tts_chunk=mock_tts_chunk,
            tts_output_dir="/tmp/audio",
            caller_slug="mimi",
            common={"stream_id": "s1", "session_id": "ss1", "trace_id": "t1"},
            status_manager=mock_status,
        )

        # tts.synthesize は呼ばれた瞬間に return (= chunks 投入なし、bg_tts 完了)
        # → bridge filler 投入直前の THINKING 反映だけ走る (= 同期パスでテスト容易)
        with patch(
            "lab_lounge.mcp_servers.ask_character._run_collaboration_agent",
            return_value='{"response": "テスト", "emotion": {"happy": 50}, "speed": 100, "pose": "neutral"}',
        ), patch("lab_lounge.tts.synthesize"):
            _ask_character_impl("chisame", "質問")

        # 期待: target=chisame で THINKING 反映が 1 回以上発生
        thinking_calls = [
            call for call in mock_status.set_status.call_args_list
            if call.args[:2] == ("chisame", CharacterStatus.THINKING)
        ]
        assert len(thinking_calls) >= 1, (
            "bridge filler 投入時に target が THINKING で set_status されること"
        )

    def test_target_talking_reflected_at_first_chunk(self, monkeypatch):
        """本応答 chunk 1 投入時に target が TALKING + metadata で反映される。

        WHY: HUD カードを talking (緑) に切替、metadata (= pose + full
        response_text) で発話全文と立ち絵を視認可能にする。graph._tts_node が
        通常応答経路で渡す metadata 形と統一 (= V2 SSE 受信側で同じ shape)。
        """
        from lab_lounge.character_status import CharacterStatus
        from lab_lounge.mcp_servers.ask_character import wait_bg_tts_complete

        monkeypatch.setenv("L2_USE_REAL_TTS", "true")

        mock_status = MagicMock()
        mock_tts_chunk = MagicMock()
        session_id = "ss1"
        set_ask_character_context(
            on_tts_chunk=mock_tts_chunk,
            tts_output_dir="/tmp/audio",
            caller_slug="mimi",
            common={"stream_id": "s1", "session_id": session_id, "trace_id": "t1"},
            status_manager=mock_status,
        )

        response_text = (
            '{"response": "データを分析しました", '
            '"emotion": {"happy": 30}, "speed": 100, "pose": "special_doya"}'
        )

        def fake_synth(*args, **kwargs):
            """target chunk として on_chunk_ready callback を 1 回呼ぶ。

            導入セリフ呼出 (= speaker=mimi) は callback 不要、本応答呼出
            (= speaker=chisame) で _wrapped_on_chunk_ready を 1 回起動する。
            """
            on_chunk = kwargs.get("on_chunk_ready")
            speaker = kwargs.get("speaker")
            if on_chunk and speaker == "chisame":
                on_chunk("file://chunk1.wav", "データを分析しました", True, "chisame")

        with patch(
            "lab_lounge.mcp_servers.ask_character._run_collaboration_agent",
            return_value=response_text,
        ), patch("lab_lounge.tts.synthesize", side_effect=fake_synth):
            _ask_character_impl("chisame", "質問")
            # bg_tts daemon thread の完了を確実に待つ (= wait_bg_tts_complete は
            # session_id に紐付いた completion event を join する設計)
            wait_bg_tts_complete(session_id, timeout=5.0)

        # 期待: target=chisame で TALKING 反映 (metadata 付き) が 1 回
        talking_calls = [
            call for call in mock_status.set_status.call_args_list
            if call.args[:2] == ("chisame", CharacterStatus.TALKING)
        ]
        assert len(talking_calls) == 1, (
            "本応答 chunk 1 時に target が TALKING で set_status されること"
        )
        # metadata が pose + text を含むこと
        metadata = talking_calls[0].kwargs.get("metadata")
        assert metadata is not None
        assert metadata.get("pose") == "special_doya"
        # Phase 0.5-B-β-3 commit 1: text は say_text (= JSON parse 後の response
        # 部分のみ) を期待する。JSON 全文ではない (= シナリオ 2 で観察した
        # 「HUD に JSON が表示される」不具合の修正)。
        assert metadata.get("text") == "データを分析しました"

    def test_target_talking_metadata_text_falls_back_to_raw_on_parse_failure(
        self, monkeypatch,
    ):
        """response_text が JSON でない場合、metadata.text は raw 文字列にフォールバック。

        WHY: _parse_voicepeak_json が失敗したケース (= 協働先 LLM が JSON 形式を
        返さなかった、あるいは structured_output 未指定で plain text 返却)。
        metadata.text を None にしてしまうと HUD に何も表示されないため、raw を
        fallback として使う (= 視認可能性を最優先、UI stuck 防止)。
        """
        import time

        from lab_lounge.character_status import CharacterStatus
        from lab_lounge.mcp_servers.ask_character import wait_bg_tts_complete

        monkeypatch.setenv("L2_USE_REAL_TTS", "true")

        mock_status = MagicMock()
        mock_tts_chunk = MagicMock()
        session_id = "ss-fallback"
        set_ask_character_context(
            on_tts_chunk=mock_tts_chunk,
            tts_output_dir="/tmp/audio",
            caller_slug="mimi",
            common={"stream_id": "s1", "session_id": session_id, "trace_id": "t1"},
            status_manager=mock_status,
        )

        # JSON parse 不可な raw 文字列
        raw_response = "ただのテキスト応答 (JSON ではない)"

        def fake_synth(*args, **kwargs):
            on_chunk = kwargs.get("on_chunk_ready")
            speaker = kwargs.get("speaker")
            if on_chunk and speaker == "chisame":
                on_chunk("file://chunk1.wav", "ただの…", True, "chisame")

        with patch(
            "lab_lounge.mcp_servers.ask_character._run_collaboration_agent",
            return_value=raw_response,
        ), patch("lab_lounge.tts.synthesize", side_effect=fake_synth):
            _ask_character_impl("chisame", "質問")
            wait_bg_tts_complete(session_id, timeout=5.0)

        talking_calls = [
            call for call in mock_status.set_status.call_args_list
            if call.args[:2] == ("chisame", CharacterStatus.TALKING)
        ]
        assert len(talking_calls) == 1
        metadata = talking_calls[0].kwargs.get("metadata")
        assert metadata is not None
        # JSON parse 失敗時は raw response_text にフォールバック
        assert metadata.get("text") == raw_response

    def test_target_ready_NOT_reflected_when_synth_normal(self, monkeypatch):
        """正常合成時は bg_tts_synthesize finally で READY 反映しない (Phase 0.5-B-β-3 commit 2)。

        WHY: bg_tts 合成完了 != 物理再生完了。シナリオ 2 で観察した「HUD で発話
        途中に灰色化する」不具合の修正。正常系の READY 反映は playback worker
        (= is_last chunk 物理再生完了時) に移動。bg_tts_synthesize の finally では
        READY 反映しない (= playback worker 経由で適切なタイミングに反映される)。
        """
        from lab_lounge.character_status import CharacterStatus
        from lab_lounge.mcp_servers.ask_character import wait_bg_tts_complete

        monkeypatch.setenv("L2_USE_REAL_TTS", "true")

        mock_status = MagicMock()
        mock_tts_chunk = MagicMock()
        session_id = "ss1-normal"
        set_ask_character_context(
            on_tts_chunk=mock_tts_chunk,
            tts_output_dir="/tmp/audio",
            caller_slug="mimi",
            common={"stream_id": "s1", "session_id": session_id, "trace_id": "t1"},
            status_manager=mock_status,
        )

        # tts.synthesize は単純 return (= 合成成功シナリオ、例外なし)
        with patch(
            "lab_lounge.mcp_servers.ask_character._run_collaboration_agent",
            return_value='{"response": "テスト応答", "emotion": {"happy": 50}, "speed": 100, "pose": "neutral"}',
        ), patch("lab_lounge.tts.synthesize"):
            _ask_character_impl("chisame", "質問")
            wait_bg_tts_complete(session_id, timeout=5.0)

        # 期待: 正常系では target=chisame で READY 反映が呼ばれない (= 0 回)。
        # playback worker 経由で is_last 再生完了時に反映される設計のため。
        ready_calls = [
            call for call in mock_status.set_status.call_args_list
            if call.args[:2] == ("chisame", CharacterStatus.READY)
        ]
        assert len(ready_calls) == 0, (
            f"正常系では bg_tts_synthesize finally で READY 反映されないこと "
            f"(playback worker 経由に移動): ready_calls={ready_calls}"
        )

    def test_target_ready_fallback_when_synth_exception(self, monkeypatch):
        """合成例外時は bg_tts_synthesize finally で fallback READY 反映 (Phase 0.5-B-β-3 commit 2)。

        WHY: tts.synthesize が例外を投げた場合、chunks が playback queue に入らない
        ため、playback worker 経由の READY 反映が走らない。HUD カードが talking
        のまま stuck するのを防ぐため、本 finally で fallback として READY 反映する。
        """
        from lab_lounge.character_status import CharacterStatus
        from lab_lounge.mcp_servers.ask_character import wait_bg_tts_complete

        monkeypatch.setenv("L2_USE_REAL_TTS", "true")

        mock_status = MagicMock()
        mock_tts_chunk = MagicMock()
        session_id = "ss1-exc"
        set_ask_character_context(
            on_tts_chunk=mock_tts_chunk,
            tts_output_dir="/tmp/audio",
            caller_slug="mimi",
            common={"stream_id": "s1", "session_id": session_id, "trace_id": "t1"},
            status_manager=mock_status,
        )

        # tts.synthesize が例外を投げる (= 合成失敗、VOICEPEAK クラッシュ等)
        def fake_synth_raises(*args, **kwargs):
            raise RuntimeError("VOICEPEAK 合成失敗")

        with patch(
            "lab_lounge.mcp_servers.ask_character._run_collaboration_agent",
            return_value='{"response": "テスト応答", "emotion": {"happy": 50}, "speed": 100, "pose": "neutral"}',
        ), patch("lab_lounge.tts.synthesize", side_effect=fake_synth_raises):
            _ask_character_impl("chisame", "質問")
            wait_bg_tts_complete(session_id, timeout=5.0)

        # 期待: 例外系では fallback で target=chisame の READY 反映が 1 回呼ばれる
        ready_calls = [
            call for call in mock_status.set_status.call_args_list
            if call.args[:2] == ("chisame", CharacterStatus.READY)
        ]
        assert len(ready_calls) >= 1, (
            "tts.synthesize 例外時は finally で fallback として target が "
            "READY で set_status されること (UI stuck 防止)"
        )

    def test_status_manager_none_skips_reflection(self, monkeypatch):
        """status_manager=None なら set_status は一切呼ばれない (後方互換)。

        WHY: Phase 0.5-B-α 以前の呼出元 (= status_manager 引数を渡さない) で
        ask_character が動作することを保証する。後方互換性 + 「注入忘れ」の
        フォールバック挙動 (= ステータス反映 no-op、bug にならない)。
        """
        import time

        monkeypatch.setenv("L2_USE_REAL_TTS", "true")

        mock_tts_chunk = MagicMock()
        # status_manager 渡さず (= 旧呼出パターン)
        set_ask_character_context(
            on_tts_chunk=mock_tts_chunk,
            tts_output_dir="/tmp/audio",
            caller_slug="mimi",
            common={"stream_id": "s1", "session_id": "ss1", "trace_id": "t1"},
        )

        # set_status を spy するため CharacterStatusManager 全体を MagicMock 化して
        # `_status_manager_var.get()` が None を返す状態を作る (= 上の
        # set_ask_character_context で status_manager 未指定)
        # → 内部の `if _status_manager_for_target is not None:` ガードで
        #    set_status が呼ばれないことを確認する
        from lab_lounge.mcp_servers.ask_character import _status_manager_var

        assert _status_manager_var.get() is None  # 前提確認

        with patch(
            "lab_lounge.mcp_servers.ask_character._run_collaboration_agent",
            return_value='{"response": "x", "emotion": {"happy": 0}, "speed": 100, "pose": "neutral"}',
        ), patch("lab_lounge.tts.synthesize"):
            # 例外無く完了すれば OK (= None ガードで no-op 経路を通過)
            result = _ask_character_impl("chisame", "質問")
            time.sleep(0.2)

        # 例外なく応答テキストが返る
        assert result is not None
        assert "テキスト" in result or "x" in result or "chisame" in result.lower() or "ちさめ" in result


# ─── Phase 0.5-B-β-1 commit 5: BG LLM → ask_character → playback queue 貫通 ──
# end-to-end wiring を統合的に保証する。pipeline.py / run_loop.py / graph.py /
# ask_character.py の修正が全て繋がっていれば、run_pipeline_llm_only 経由で渡された
# callback が ask_character ツール起動時に呼ばれる (= A1 主機能修正)。callback=None
# なら TTS スキップ (= バグ前の状態を再現する後方互換テスト)。
#
# 注意: dummy mode (= L2_USE_REAL_LLM 未設定) では graph._generation_node の
# Agent 実行 (= ask_character ツール呼出) に入らないため、テストでは
# set_ask_character_context で contextvars を直接セット → _ask_character_impl を
# 直接呼ぶ形で wiring の最終セグメントを確認する。pipeline.py の引数 →
# initial_state → set_ask_character_context までの上流 wiring は β-1-1 / β-1-2 の
# tests/test_pipeline.py で検証済み。run_pipeline_llm_only 自体の events 不変性
# (= tts.done が含まれないこと) は TestRunPipelineLlmOnly に追加した
# test_no_tts_done_event_with_callback_set で別途検証。


class TestLlmOnlyTtsPenetration:
    """end-to-end wiring 統合テスト: BG LLM 経路の対話 TTS callback 起動 (Phase 0.5-B-β-1 commit 5)。"""

    def test_callback_invoked_when_set(self, monkeypatch):
        """contextvars 経由の callback が ask_character の対話 TTS で起動される。

        WHY: pipeline.py / run_loop.py / graph.py / ask_character.py の wiring が
        全て繋がっていれば、ask_character ツール起動時に渡された callback が
        呼ばれる。複数回 (= bridge filler + 本応答 chunks) で呼ばれることで、
        バグ修正前 (= 0 回) と区別。
        """
        from lab_lounge.mcp_servers.ask_character import wait_bg_tts_complete

        monkeypatch.setenv("L2_USE_REAL_TTS", "true")

        callback_invocations: list[tuple] = []

        def mock_cb(url, chunk_text, is_last, character):
            callback_invocations.append((url, chunk_text, is_last, character))

        session_id = "ss1"
        set_ask_character_context(
            on_tts_chunk=mock_cb,
            tts_output_dir="/tmp/audio",
            caller_slug="mimi",
            common={"stream_id": "s1", "session_id": session_id, "trace_id": "t1"},
        )

        response_text = (
            '{"response": "テスト応答", "emotion": {"happy": 50}, '
            '"speed": 100, "pose": "neutral"}'
        )

        def fake_synth(*args, **kwargs):
            """on_chunk_ready が渡された TTS 呼出 (= 本応答) で chunk 1 投入。"""
            on_chunk = kwargs.get("on_chunk_ready")
            speaker = kwargs.get("speaker")
            if on_chunk:
                on_chunk(f"file://{speaker}.wav", "テスト", True, speaker)

        with patch(
            "lab_lounge.mcp_servers.ask_character._run_collaboration_agent",
            return_value=response_text,
        ), patch("lab_lounge.tts.synthesize", side_effect=fake_synth):
            _ask_character_impl("chisame", "質問")
            wait_bg_tts_complete(session_id, timeout=5.0)

        # ask_character.py:441 の bridge filler 投入 (= 1 回、空 text で chunk 投入)
        # + 本応答 chunk 1 投入 (= fake_synth → _wrapped_on_chunk_ready → on_tts_chunk)
        # の最低 2 回 (= 修正前は 0 回) 呼ばれる
        assert len(callback_invocations) >= 2, (
            f"callback が 2 回以上呼ばれること (実際: {len(callback_invocations)} 回)"
        )

    def test_no_callback_skips_tts(self, monkeypatch):
        """callback=None (= Phase 0.5-A 以前のバグ状態) で tts.synthesize 呼ばれない。

        WHY: A1 バグの本体 (= 「導入セリフ + 協働応答 TTS が完全スキップ」) を
        再現する後方互換テスト。本 commit 群のロールバック (= 部分 revert) 後の
        挙動を保証することで、partial revert デバッグパターン (= memory
        feedback_partial_revert_debug_pattern.md) の整合性を確保する。
        ask_character.py:376 / :408 の gating `if on_tts_chunk and use_real_tts:`
        で False になり、tts.synthesize は一切呼ばれない。
        """
        monkeypatch.setenv("L2_USE_REAL_TTS", "true")

        # callback=None で contextvars セット (= バグ再現状態)
        set_ask_character_context(
            on_tts_chunk=None,
            tts_output_dir="/tmp/audio",
            caller_slug="mimi",
            common={"stream_id": "s1", "session_id": "ss1", "trace_id": "t1"},
        )

        with patch(
            "lab_lounge.mcp_servers.ask_character._run_collaboration_agent",
            return_value='{"response": "x", "emotion": {"happy": 0}, "speed": 100, "pose": "neutral"}',
        ), patch("lab_lounge.tts.synthesize") as mock_synth:
            _ask_character_impl("chisame", "質問")

        # gating False → tts.synthesize 一切呼ばれない (= on_tts_chunk=None で TTS 起動 skip、
        # 通常応答経路の callback 必須要件)。
        mock_synth.assert_not_called()


# ─── Phase 0.5-B-β-2 commit 2: cancel_bg_tts API + bg_tts キャンセルガード ────
# 却下/lapse 時に ask_character の bg_tts daemon thread を阻止する経路。run_loop
# の on_handraise_close callback (β-2-3 で実装) が cancel_bg_tts(session_id) を
# 呼ぶと、該当 session の Event が set される。導入セリフ TTS / _wrapped_on_chunk_ready
# / _bg_tts_synthesize の 3 箇所で is_set() チェックして以降の処理を skip する。
# 既に subprocess 中の VOICEPEAK 合成は止められないが、未起動 thread / 未投入
# chunk / 導入セリフ起動を阻止することで、案 A の音声漏れを最小化する。


class TestCancelBgTts:
    """cancel_bg_tts API + bg_tts キャンセルガード (Phase 0.5-B-β-2 commit 2)。"""

    def test_cancel_bg_tts_returns_zero_for_unknown_session(self):
        """未登録 session_id で 0 を返す (= flag が無いので set もしない)。

        WHY: dispatcher の on_handraise_close から呼ばれる際、稀に session_id が
        既にクリーンアップ済 (= 別ターン開始等) のケースで安全に no-op で帰る。
        """
        from lab_lounge.mcp_servers.ask_character import cancel_bg_tts

        result = cancel_bg_tts("unknown_session_xyz")
        assert result == 0

    def test_cancel_bg_tts_empty_session_no_op(self):
        """空文字 session_id で no-op で 0 を返す。

        WHY: テスト等で session_id 未指定 (= 空文字) で呼ばれるパターンに対応。
        """
        from lab_lounge.mcp_servers.ask_character import cancel_bg_tts

        result = cancel_bg_tts("")
        assert result == 0

    def test_cancel_bg_tts_sets_flag_and_returns_count(self):
        """set_ask_character_context 後、cancel_bg_tts で flag set + count 返却。

        WHY: 登録済 session に対する cancel の本来の動作。flag set されると、
        以降の bg_tts ガード (= ask_character.py の 3 箇所) が False → return で
        skip 動作する。count は影響範囲を示す診断値 (= 登録済 bg_tts events 数)。
        """
        import threading

        from lab_lounge.mcp_servers.ask_character import (
            _ask_state_lock,
            _bg_cancel_flags,
            _register_bg_tts_event,
            cancel_bg_tts,
        )

        session_id = "ss-cancel-test"
        set_ask_character_context(
            common={"session_id": session_id, "stream_id": "s1", "trace_id": "t1"},
        )

        # bg_tts events を 2 つ登録 (= bg_tts thread 2 つ起動済の状態を模擬)
        ev1 = threading.Event()
        ev2 = threading.Event()
        _register_bg_tts_event(session_id, ev1)
        _register_bg_tts_event(session_id, ev2)

        # cancel 実行
        result = cancel_bg_tts(session_id)

        # flag が set されている
        with _ask_state_lock:
            assert _bg_cancel_flags[session_id].is_set()
        # 戻り値 = 登録済 bg_tts events 数 (= 影響範囲指標)
        assert result == 2

    def test_cancel_blocks_subsequent_bg_tts_synthesize(self, monkeypatch):
        """cancel_bg_tts 後の _ask_character_impl で tts.synthesize 起動が skip される。

        WHY: end-to-end の整合性確認。flag set 状態で _ask_character_impl を呼ぶと、
        ask_character.py:376 (導入セリフ) と _bg_tts_synthesize の冒頭ガードで
        tts.synthesize が一切呼ばれない (= VOICEPEAK 合成も起動しない、CPU/GPU
        浪費なし)。実走では「却下後にミミ様の問いかけが流れない」「ちさめの応答も
        流れない」状態になる (= 案 A の音声漏れの最小化)。
        """
        from lab_lounge.mcp_servers.ask_character import (
            _ask_character_impl,
            cancel_bg_tts,
            wait_bg_tts_complete,
        )

        monkeypatch.setenv("L2_USE_REAL_TTS", "true")

        session_id = "ss-cancel-integ"
        set_ask_character_context(
            on_tts_chunk=MagicMock(),
            tts_output_dir="/tmp/audio",
            caller_slug="mimi",
            common={"stream_id": "s1", "session_id": session_id, "trace_id": "t1"},
        )
        # 予め cancel (= 「ask_character 起動時には既に却下されている」シナリオ)
        cancel_bg_tts(session_id)

        with patch(
            "lab_lounge.mcp_servers.ask_character._run_collaboration_agent",
            return_value='{"response": "x", "emotion": {"happy": 0}, "speed": 100, "pose": "neutral"}',
        ), patch("lab_lounge.tts.synthesize") as mock_synth:
            _ask_character_impl("chisame", "質問")
            # bg_tts thread の完了 (= cancel ガードで早期 return) を待つ
            wait_bg_tts_complete(session_id, timeout=5.0)

        # 導入セリフ (caller=mimi) も本応答 (target=chisame) も両方 skip される
        mock_synth.assert_not_called()


class TestCancelGuardLeakageFix:
    """Phase 0.5-D-2-α: 導入セリフ TTS + bridge filler の cancel ガード漏れ修正テスト。

    実走テスト 2026-05-09 で観察した、lapse/fallback 後でも 「on_tts_chunk 直接呼出
    経路」(= _wrapped_on_chunk_ready を経由しない経路) の chunks が _playback_queue
    に投入される漏れ現象の対処。これらの経路は案 C の defer 分岐ではガードされない
    ため、明示的な cancel_flag check を追加した。
    """

    def test_intro_chunk_skip_when_cancel_flag_set(self, monkeypatch):
        """導入セリフ TTS が cancel_flag set 後の chunk 投入を skip する。

        WHY: 導入セリフ TTS は subprocess.run で 13 秒以上かけて合成されるため、
        起動前 check (line 595) では未 set だった cancel_flag が合成完了時には
        set されているケースがある (= 実走 logs/runs/run_loop_20260509_150431.log
        で観察)。chunk 投入直前の wrapper で再度 check することで、合成完了 chunks
        が _playback_queue に流れ込むのを阻止する。
        """
        from lab_lounge.mcp_servers.ask_character import (
            _bg_cancel_flags, _ask_state_lock, cancel_bg_tts, wait_bg_tts_complete,
        )
        monkeypatch.setenv("L2_USE_REAL_TTS", "true")

        callback_invocations: list[tuple] = []

        def mock_cb(url, chunk_text, is_last, character):
            callback_invocations.append((url, chunk_text, is_last, character))

        session_id = "sess-intro-cancel"
        set_ask_character_context(
            on_tts_chunk=mock_cb,
            tts_output_dir="/tmp/audio",
            caller_slug="mimi",
            common={"stream_id": "s1", "session_id": session_id, "trace_id": "t1"},
        )

        # 導入セリフ TTS の合成途中で cancel_flag set される動作を fake_synth で再現
        def fake_synth(*args, **kwargs):
            on_chunk = kwargs.get("on_chunk_ready")
            speaker = kwargs.get("speaker")
            # 「合成中」に cancel_flag set される (= 実走で 13 秒間に lapse 発火相当)
            if speaker == "mimi":  # 導入セリフ TTS = caller=mimi
                cancel_bg_tts(session_id)
            if on_chunk:
                # cancel 後に chunk を投入するが、wrapper で skip されるはず
                on_chunk(f"file://{speaker}_intro.wav", "ふふ", True, speaker)

        with patch(
            "lab_lounge.mcp_servers.ask_character._run_collaboration_agent",
            return_value='{"response": "ok", "emotion": {"happy": 50}, "speed": 100, "pose": "neutral"}',
        ), patch(
            "lab_lounge.mcp_servers.ask_character._generate_intro",
            return_value="まあ、ルカ、よい問いですわね",  # 非空 → 導入セリフ TTS 起動
        ), patch("lab_lounge.tts.synthesize", side_effect=fake_synth):
            _ask_character_impl("chisame", "質問")
            wait_bg_tts_complete(session_id, timeout=5.0)

        # 導入セリフ chunk (= speaker=mimi) は cancel_flag set 後だったので skip された
        intro_callbacks = [c for c in callback_invocations if c[3] == "mimi"]
        assert intro_callbacks == [], (
            f"cancel_flag set 後の導入セリフ chunk は skip される "
            f"(実際: {intro_callbacks})"
        )

    def test_intro_chunk_is_last_forced_to_false(self, monkeypatch):
        """Phase 0.5-F-3-fix: 導入セリフ chunk の is_last は False に強制される。

        【WHY: HUD 早期 READY 遷移バグの修正】
        中間実走 14 シナリオ 1 (= run_loop_20260510_154412.log) で観察:
        - chisame Gemini 多段階 ask_character ケース
        - chisame 導入セリフ chunk 1 (VOICEPEAK 合成単位で is_last=True) の
          物理再生完了時に `_run_playback_worker` の line 1897 ロジックが
          `set_status(chisame, READY)` を発火 → talking → ready 誤遷移
        - しかし真の caller 応答最終 chunk は別途 chisame まとめ TTS の最後

        導入セリフは「caller 応答全体の中の中間 chunk」のため is_last=False
        に強制し、playback worker の早期 READY 遷移を防ぐ。
        """
        monkeypatch.setenv("L2_USE_REAL_TTS", "true")

        callback_invocations: list[tuple] = []

        def mock_cb(url, chunk_text, is_last, character):
            callback_invocations.append((url, chunk_text, is_last, character))

        session_id = "sess-intro-is-last-fix"
        set_ask_character_context(
            on_tts_chunk=mock_cb,
            tts_output_dir="/tmp/audio",
            caller_slug="mimi",
            common={"stream_id": "s1", "session_id": session_id, "trace_id": "t1"},
        )

        # fake_synth で is_last=True のまま on_chunk を呼ぶ (= VOICEPEAK 合成単位の最終)
        def fake_synth(*args, **kwargs):
            on_chunk = kwargs.get("on_chunk_ready")
            speaker = kwargs.get("speaker")
            if on_chunk and speaker == "mimi":
                # 導入セリフは 1 chunk で完結 → is_last=True で投入される (VOICEPEAK 単位)
                on_chunk(f"file://{speaker}_intro.wav", "ふふ", True, speaker)

        with patch(
            "lab_lounge.mcp_servers.ask_character._run_collaboration_agent",
            return_value='{"response": "ok", "emotion": {"happy": 50}, "speed": 100, "pose": "neutral"}',
        ), patch(
            "lab_lounge.mcp_servers.ask_character._generate_intro",
            return_value="まあ、ルカ、よい問いですわね",
        ), patch("lab_lounge.tts.synthesize", side_effect=fake_synth):
            _ask_character_impl("chisame", "質問")

        # 導入セリフ chunk が callback に流れた
        intro_callbacks = [c for c in callback_invocations if c[3] == "mimi"]
        assert len(intro_callbacks) >= 1, (
            f"導入セリフ chunk が callback に流れていない (実際: {callback_invocations})"
        )
        # ★ 全ての導入セリフ chunk で is_last=False に強制されている
        for cb in intro_callbacks:
            url, chunk_text, is_last, character = cb
            assert is_last is False, (
                f"導入セリフ chunk の is_last は False に強制される "
                f"(実際: is_last={is_last} chunk_text={chunk_text!r})"
            )

    def test_bridge_filler_skip_when_cancel_flag_set(self, monkeypatch):
        """bridge filler 投入が cancel_flag set 後に skip される。

        WHY: bridge filler は ask_character.py 内の `on_tts_chunk` 直接呼出経路で
        _wrapped_on_chunk_ready を経由しない。よって案 C の defer 分岐ではガード
        されない。明示的な cancel_flag check で fallback 後の漏れを阻止する。
        """
        from lab_lounge.mcp_servers.ask_character import (
            cancel_bg_tts, wait_bg_tts_complete,
        )
        monkeypatch.setenv("L2_USE_REAL_TTS", "true")

        callback_invocations: list[tuple] = []

        def mock_cb(url, chunk_text, is_last, character):
            callback_invocations.append((url, chunk_text, is_last, character))

        session_id = "sess-bridge-cancel"
        set_ask_character_context(
            on_tts_chunk=mock_cb,
            tts_output_dir="/tmp/audio",
            caller_slug="mimi",
            common={"stream_id": "s1", "session_id": session_id, "trace_id": "t1"},
        )

        # bridge filler 投入直前に cancel_flag を set する fake_synth (= 導入セリフ
        # 完了直後 = bridge filler 直前のタイミング相当)
        def fake_synth(*args, **kwargs):
            on_chunk = kwargs.get("on_chunk_ready")
            speaker = kwargs.get("speaker")
            if speaker == "mimi":  # 導入セリフ TTS 完了 → cancel set
                if on_chunk:
                    on_chunk(f"file://{speaker}_intro.wav", "問いかけ", True, speaker)
                cancel_bg_tts(session_id)
            elif speaker == "chisame":  # 本応答 TTS は cancel 後なので skip される (defer モードでも非 defer でも)
                if on_chunk:
                    on_chunk(f"file://{speaker}_c1.wav", "応答", True, speaker)

        with patch(
            "lab_lounge.mcp_servers.ask_character._run_collaboration_agent",
            return_value='{"response": "応答", "emotion": {"happy": 50}, "speed": 100, "pose": "neutral"}',
        ), patch(
            "lab_lounge.mcp_servers.ask_character._generate_intro",
            return_value="導入セリフ",
        ), patch("lab_lounge.tts.synthesize", side_effect=fake_synth):
            _ask_character_impl("chisame", "質問")
            wait_bg_tts_complete(session_id, timeout=5.0)

        # bridge filler chunk (= chisame slug, text="" の filler 投入) は cancel 後で skip される
        # (本応答 chunks も skip)
        bridge_filler_callbacks = [c for c in callback_invocations
                                   if c[3] == "chisame" and c[1] == ""]
        assert bridge_filler_callbacks == [], (
            f"cancel_flag set 後の bridge filler は skip される "
            f"(実際: {bridge_filler_callbacks})"
        )


class TestIntroPlaybackOrdering:
    """Phase 0.5-D-3-a: intro_done.wait 廃止後の return タイミング + 順序保証テスト。

    旧設計では `intro_done.wait(timeout=120)` で 120 秒 timeout を起こし latency の
    主因 (= 80%) になっていた。本テストクラスは:
    - ask_character が物理再生完了を待たず return することを検証
    - on_tts_chunk への投入順 (= 導入 → bridge → 本応答) が維持されることを検証
    """

    def test_ask_character_returns_before_intro_physical_playback(self, monkeypatch):
        """intro_done.wait 廃止により、ask_character は物理再生完了を待たず return する。

        WHY: 旧設計では intro_done.wait(timeout=120) で 120 秒 timeout を起こし
        latency の主因になっていた。物理再生は playback worker (別 thread) で行われ、
        ask_character の完了とは独立しているべき。本テストは on_tts_chunk callback が
        呼ばれても物理再生をシミュレートしない (= worker が走らない) 状態で、
        ask_character が短時間で return することを検証する。
        """
        import time
        from lab_lounge.mcp_servers.ask_character import wait_bg_tts_complete
        monkeypatch.setenv("L2_USE_REAL_TTS", "true")

        callback_invocations: list[tuple] = []

        def mock_cb(url, chunk_text, is_last, character):
            # callback は呼ぶが、playback worker は走らない (= intro_done.set() は発火しない)
            # 旧設計では intro_done.wait(timeout=120) でここで 120 秒 stuck していた
            callback_invocations.append((url, chunk_text, is_last, character))

        session_id = "intro_return_test"
        set_ask_character_context(
            on_tts_chunk=mock_cb,
            tts_output_dir="/tmp/audio",
            caller_slug="mimi",
            common={"stream_id": "s1", "session_id": session_id, "trace_id": "t1"},
        )

        response_text = (
            '{"response": "応答", "emotion": {"happy": 50}, "speed": 100, "pose": "neutral"}'
        )

        def fake_synth(*args, **kwargs):
            on_chunk = kwargs.get("on_chunk_ready")
            speaker = kwargs.get("speaker")
            if on_chunk:
                on_chunk(f"file://{speaker}.wav", "テキスト", True, speaker)

        start_time = time.monotonic()
        with patch(
            "lab_lounge.mcp_servers.ask_character._run_collaboration_agent",
            return_value=response_text,
        ), patch(
            "lab_lounge.mcp_servers.ask_character._generate_intro",
            return_value="ルカ、よい問いですわね",  # 非空 → 導入セリフ TTS 起動
        ), patch("lab_lounge.tts.synthesize", side_effect=fake_synth):
            _ask_character_impl("chisame", "質問")
            wait_bg_tts_complete(session_id, timeout=5.0)

        elapsed = time.monotonic() - start_time

        # 旧設計だと intro_done.wait(timeout=120) で 120 秒 stuck していた
        # D-3-a 廃止後は数秒以内で return する想定 (= playback worker 完了に依存しない)
        assert elapsed < 10.0, (
            f"ask_character は intro_done.wait 廃止により 10 秒以内に return する "
            f"(実際: {elapsed:.2f}s、旧設計だと 120 秒 stuck)"
        )

    def test_chunks_invoked_in_caller_then_target_order(self, monkeypatch):
        """順序保証: 「導入セリフ (caller) → bridge filler / 本応答 (target)」順で投入される。

        WHY: intro_done.wait 廃止後も、ask_character 内の処理順序 (= 導入セリフ TTS 投入
        → 並行 sakura LLM 待機 → bridge filler 投入 → 本応答 TTS bg_tts thread) が
        維持されることを on_tts_chunk callback への呼出順で検証する。playback queue
        の FIFO 特性 (= 投入順 = 物理再生順) と組み合わさることで、視聴者には
        「導入 → 思案 → target 応答」の自然な順序で再生される。
        """
        from lab_lounge.mcp_servers.ask_character import wait_bg_tts_complete
        monkeypatch.setenv("L2_USE_REAL_TTS", "true")

        callback_invocations: list[tuple] = []

        def mock_cb(url, chunk_text, is_last, character):
            callback_invocations.append((url, chunk_text, is_last, character))

        session_id = "intro_order_test"
        set_ask_character_context(
            on_tts_chunk=mock_cb,
            tts_output_dir="/tmp/audio",
            caller_slug="mimi",
            common={"stream_id": "s1", "session_id": session_id, "trace_id": "t1"},
        )

        response_text = (
            '{"response": "応答", "emotion": {"happy": 50}, "speed": 100, "pose": "neutral"}'
        )

        def fake_synth(*args, **kwargs):
            on_chunk = kwargs.get("on_chunk_ready")
            speaker = kwargs.get("speaker")
            if on_chunk:
                on_chunk(f"file://{speaker}.wav", "テキスト", True, speaker)

        with patch(
            "lab_lounge.mcp_servers.ask_character._run_collaboration_agent",
            return_value=response_text,
        ), patch(
            "lab_lounge.mcp_servers.ask_character._generate_intro",
            return_value="ルカ、よい問いですわね",  # 非空 → 導入セリフ TTS 起動
        ), patch("lab_lounge.tts.synthesize", side_effect=fake_synth):
            _ask_character_impl("chisame", "質問")
            wait_bg_tts_complete(session_id, timeout=5.0)

        # 順序保証: caller (= mimi、導入) の chunks が target (= chisame、bridge/本応答) より先
        mimi_indices = [i for i, c in enumerate(callback_invocations) if c[3] == "mimi"]
        chisame_indices = [i for i, c in enumerate(callback_invocations) if c[3] == "chisame"]

        # 両方 chunks が投入されていることを確認 (= 導入 + bridge or 本応答)
        assert len(mimi_indices) >= 1, (
            f"caller (mimi) の導入セリフ chunks が投入されること (実際 callback: {callback_invocations})"
        )
        assert len(chisame_indices) >= 1, (
            f"target (chisame) の bridge filler / 本応答 chunks が投入されること "
            f"(実際 callback: {callback_invocations})"
        )
        # mimi の最後 index < chisame の最初 index (= 順序保証)
        assert max(mimi_indices) < min(chisame_indices), (
            f"順序保証違反: mimi (caller) の chunks が chisame (target) の chunks より後に投入された "
            f"(callback 順: {callback_invocations})"
        )


class TestAskCharacterImplCountAndPrevious:
    """同一ターン内の連続 ask_character 呼出しで count/previous が更新されることを検証。"""

    def test_call_count_increments_across_calls(self):
        """同一 session_id 内で 2 回 _ask_character_impl を呼ぶと count が 1→2 と進む。"""
        from lab_lounge.mcp_servers.ask_character import _ask_counts, _ask_state_lock

        set_ask_character_context(
            caller_slug="mimi",
            common={"stream_id": "s1", "session_id": "ss1", "trace_id": "t1"},
        )

        with patch(
            "lab_lounge.mcp_servers.ask_character._run_collaboration_agent",
            return_value="テスト応答",
        ):
            _ask_character_impl("chisame", "質問1")
            with _ask_state_lock:
                assert _ask_counts["ss1"] == 1

            _ask_character_impl("sakura", "質問2")
            with _ask_state_lock:
                assert _ask_counts["ss1"] == 2

    def test_previous_target_updated_after_call(self):
        """1 回目呼出し後、_previous_targets[session_id] が target の slug で更新される。"""
        from lab_lounge.mcp_servers.ask_character import _previous_targets, _ask_state_lock

        set_ask_character_context(
            caller_slug="mimi",
            common={"stream_id": "s1", "session_id": "ss1", "trace_id": "t1"},
        )

        with patch(
            "lab_lounge.mcp_servers.ask_character._run_collaboration_agent",
            return_value="テスト応答",
        ):
            _ask_character_impl("chisame", "質問1")

        # ちさめの slug が previous として保持される
        with _ask_state_lock:
            assert _previous_targets["ss1"] == "chisame"

    def test_generate_intro_called_with_ask_index(self):
        """_generate_intro に ask_index=1 / 2 が伝わる (連続呼出しで)。"""
        set_ask_character_context(
            caller_slug="mimi",
            common={"stream_id": "s1", "session_id": "ss1", "trace_id": "t1"},
        )

        with patch(
            "lab_lounge.mcp_servers.ask_character._run_collaboration_agent",
            return_value="テスト応答",
        ), patch(
            "lab_lounge.mcp_servers.ask_character._generate_intro",
            return_value="導入セリフ",
        ) as mock_intro:
            _ask_character_impl("chisame", "質問1")
            _ask_character_impl("sakura", "質問2")

        assert mock_intro.call_count == 2
        first_kwargs = mock_intro.call_args_list[0].kwargs
        second_kwargs = mock_intro.call_args_list[1].kwargs
        assert first_kwargs["ask_index"] == 1
        assert first_kwargs["previous_target_slug"] == ""
        assert second_kwargs["ask_index"] == 2
        # 2 回目では 1 回目の target の slug (chisame) が previous として伝わる
        assert second_kwargs["previous_target_slug"] == "chisame"


class TestGenerateIntroPromptBranch:
    """_generate_intro が ask_index でプロンプト分岐することを検証。"""

    def test_first_call_prompt_includes_luca_acknowledgement(self):
        """ask_index=1 のプロンプトはルカへの受け止めコメントを要求する。"""
        from lab_lounge.mcp_servers.ask_character import _generate_intro
        from lab_lounge.characters import get_character

        captured_prompts: list[str] = []

        def _capture_call_llm(prompt, *args, **kwargs):
            captured_prompts.append(prompt)
            result = MagicMock()
            result.text = "テスト導入"
            return result

        caller = get_character("mimi")
        target = get_character("chisame")

        with patch(
            "lab_lounge.llm.call_llm",
            side_effect=_capture_call_llm,
        ):
            _generate_intro(
                caller_char=caller,
                target_char=target,
                user_question="あなたたちはAIですか?",
                ask_index=1,
                previous_target_slug="",
            )

        assert len(captured_prompts) == 1
        first_prompt = captured_prompts[0]
        assert "ルカの質問を受け止めるコメント" in first_prompt
        assert target.display_name in first_prompt

    def test_second_call_prompt_omits_luca_greeting(self):
        """ask_index>=2 のプロンプトはルカへの受け止めを禁止し、繋ぎ語からの開始を指示する。"""
        from lab_lounge.mcp_servers.ask_character import _generate_intro
        from lab_lounge.characters import get_character

        captured_prompts: list[str] = []

        def _capture_call_llm(prompt, *args, **kwargs):
            captured_prompts.append(prompt)
            result = MagicMock()
            result.text = "テスト導入"
            return result

        caller = get_character("mimi")
        target = get_character("sakura")

        with patch(
            "lab_lounge.llm.call_llm",
            side_effect=_capture_call_llm,
        ):
            _generate_intro(
                caller_char=caller,
                target_char=target,
                user_question="あなたたちはAIですか?",
                ask_index=2,
                previous_target_slug="chisame",
            )

        assert len(captured_prompts) == 1
        second_prompt = captured_prompts[0]
        # ルカへの受け止めコメント要求が消えている
        assert "ルカの質問を受け止めるコメント" not in second_prompt
        # ルカ呼びかけ禁止が明示されている
        assert "ルカ呼びかけ" in second_prompt or "ルカ" in second_prompt
        # 直前 target が文中に含まれる (名前は mimi の表から引いた呼び方。フルネームではない)
        assert "先ほどちさめに同じ問いを振りました" in second_prompt
        # 現 target が文中に含まれる
        assert target.display_name in second_prompt


def _skip_unless_registered(*slugs: str) -> None:
    """登録にないキャラを使う組は飛ばす (アルカを登録しない branch では、アルカの組を確かめられない)。"""
    from lab_lounge.characters import CHARACTER_REGISTRY

    for slug in slugs:
        if slug and slug not in CHARACTER_REGISTRY:
            pytest.skip(f"{slug} は登録にない (アルカを登録しない branch など)")


def _speaking_pairs(*, with_unknown_caller: bool) -> list[tuple[str, str]]:
    """登録にある、声で話すキャラの (話し手, 協働先) の組を返す。with_unknown_caller なら、話し手が分からない組 ("") も入れる。

    WHY: 組は登録から作る。アルカを登録しない branch では、アルカの組が自然に消える (飛ばす印は要らない)。
    """
    from lab_lounge.characters import CHARACTER_REGISTRY

    speakers = [slug for slug, cfg in CHARACTER_REGISTRY.items() if cfg.speaks]
    callers = [*speakers, ""] if with_unknown_caller else speakers
    return [(caller, target) for caller in callers for target in speakers if target != caller]


def _ruka_forms(text: str) -> list[str]:
    """文中に書かれた、配信者ルカの呼び方 (ルカ / ルカさん / ルカ様) を、出てきた順に返す。「アルカ」の一部は数えない。"""
    return re.findall(r"(?<!ア)ルカ(?:さん|様)?", text)


class TestGenerateIntroCallNames:
    """導入セリフの指示に入れる名前は、話し手の呼び方の表 (2026-12 に決めた表) から取る。

    WHY: 以前は相手の通り名 (nickname) で「親しみのある呼び方で語りかけ」と指示していて、アルカの導入セリフが、
         さくらを「さくらさん」でなく「さくら」と呼んだ。呼び方は「だれが、だれを」で決まるので、
         敬称のある組 (アルカ→さくら、さくら→アルカ、オクタメイド→ミミ) と、無い組 (ミミ→さくら) の両方を見る。
    """

    @staticmethod
    def _prompt(caller: str, target: str, *, ask_index: int = 1, previous: str = "") -> str:
        """_generate_intro が LLM へ渡したプロンプトを 1 つ取り出す (LLM は偽物)。"""
        from lab_lounge.llm import LLMResult
        from lab_lounge.mcp_servers.ask_character import _generate_intro

        captured: list[str] = []

        def _fake_llm(prompt, *args, **kwargs):
            captured.append(prompt)
            return LLMResult(
                text='{"response": "テスト導入"}', model="m", input_tokens=1, output_tokens=1,
                latency_ms=1, finish_reason="stop",
            )

        with patch("lab_lounge.llm.call_llm", side_effect=_fake_llm):
            _generate_intro(
                caller_char=get_character(caller), target_char=get_character(target),
                user_question="深海で一番好きな生き物は？", ask_index=ask_index, previous_target_slug=previous,
            )
        (prompt,) = captured
        return prompt

    @pytest.mark.parametrize("caller,target,wanted,unwanted", [
        pytest.param(
            "aruka", "sakura",
            ["ルカから「", "決まった呼び方「さくらさん」", "さくらさんに直接語りかけて同じ内容を聞く"],
            ["決まった呼び方「さくら」"],
            id="aruka-sakura(さくらさん)",
        ),
        pytest.param(
            "sakura", "aruka",
            ["ルカさんから「", "まずルカさんの質問を受け止めるコメント", "決まった呼び方「アルカさん」",
             "アルカさんに直接語りかけて同じ内容を聞く"],
            ["ルカから「", "決まった呼び方「アルカ」"],
            id="sakura-aruka(アルカさんとルカさん)",
        ),
        pytest.param(
            "octamaid", "mimi",
            ["ルカから「", "決まった呼び方「ミミ様」", "ミミ様に直接語りかけて同じ内容を聞く"],
            ["決まった呼び方「ミミ」"],
            id="octamaid-mimi(ミミ様)",
        ),
        pytest.param(
            "aruka", "chisame", ["決まった呼び方「ちさめさん」"], ["決まった呼び方「ちさめ」"], id="aruka-chisame(ちさめさん)",
        ),
        pytest.param(
            "mimi", "sakura",
            ["ルカから「", "決まった呼び方「さくら」", "さくらに直接語りかけて同じ内容を聞く"],
            ["さくらさん"],
            id="mimi-sakura(これまでと同じ「さくら」)",
        ),
        pytest.param(
            "sakura", "chisame", ["決まった呼び方「ちさめ」"], ["ちさめさん"], id="sakura-chisame(ちさめ)",
        ),
    ])
    def test_first_target_prompt_uses_the_speakers_call_names(self, caller, target, wanted, unwanted):
        _skip_unless_registered(caller, target)
        prompt = self._prompt(caller, target)
        for text in wanted:
            assert text in prompt, text
        for text in unwanted:
            assert text not in prompt, text
        # 通り名で「親しみのある呼び方」と指示する書き方は、もう使わない
        assert "親しみのある呼び方" not in prompt
        # (フルネームを使わない一文があるか・ないかは、test_full_name_* で見る)

    @pytest.mark.parametrize("caller,target,previous,wanted,unwanted", [
        pytest.param(
            "aruka", "mimi", "chisame",
            ["先ほどちさめさんに同じ問いを振りました", "続けてミミ様にも視点を聞きたい", "決まった呼び方「ミミ様」", "「ふふ、ルカ」"],
            [],
            id="aruka-mimi(前はちさめさん)",
        ),
        pytest.param(
            "sakura", "aruka", "mimi",
            ["先ほどミミさんに同じ問いを振りました", "ルカさんからの元の質問", "「ふふ、ルカさん」", "続けてアルカさんにも視点を聞きたい"],
            ["ミミ様"],
            id="sakura-aruka(前はミミさん)",
        ),
        pytest.param(
            "mimi", "sakura", "chisame",
            ["先ほどちさめに同じ問いを振りました", "続けてさくらにも視点を聞きたい"],
            ["ちさめさん", "さくらさん"],
            id="mimi-sakura(これまでと同じ)",
        ),
        pytest.param(
            "octamaid", "chisame", "sakura",
            ["先ほどさくらさんに同じ問いを振りました", "続けてちさめさんにも視点を聞きたい"],
            [],
            id="octamaid-chisame(前はさくらさん)",
        ),
    ])
    def test_second_target_prompt_uses_the_speakers_call_names(self, caller, target, previous, wanted, unwanted):
        _skip_unless_registered(caller, target, previous)
        prompt = self._prompt(caller, target, ask_index=2, previous=previous)
        for text in wanted:
            assert text in prompt, text
        for text in unwanted:
            assert text not in prompt, text
        assert "親しみのある呼び方" not in prompt

    def test_unknown_previous_target_only_drops_the_previous_sentence(self):
        """直前の相手が引けなくても (登録にない slug)、導入セリフは作れる。「先ほど〜に振りました」だけが消える。"""
        prompt = self._prompt("mimi", "chisame", ask_index=2, previous="nosuch")
        assert "先ほど" not in prompt
        assert "続けてちさめにも視点を聞きたい" in prompt

    @staticmethod
    def _previous_for(caller: str, target: str, ask_index: int) -> str:
        """2 人目の指示文に渡す「直前の相手」の slug。話し手と協働先のどちらでもない、登録にあるキャラ (1 人目は空)。"""
        if ask_index <= 1:
            return ""
        others = [t for _, t in _speaking_pairs(with_unknown_caller=False) if t not in (caller, target)]
        return others[0] if others else ""

    @pytest.mark.parametrize("ask_index", [1, 2], ids=["1st", "2nd"])
    @pytest.mark.parametrize("caller,target", _speaking_pairs(with_unknown_caller=False), ids=lambda slug: slug)
    def test_every_ruka_in_the_prompt_is_the_speakers_call_name(self, caller, target, ask_index):
        """指示文に書かれた「ルカ」は、すべて、話し手から見たルカの呼び方 (表の値) になっている。全組・1 人目と 2 人目で見る。

        WHY: 文面を個別に確かめるテストは、確かめた文面の分しか守らない。指示文に「ルカ」を直に書き足すと、
             さくらさんだけ「ルカさん」と呼ぶべきところに「ルカ」が残り、有料の流しまで気づけない。
        """
        previous = self._previous_for(caller, target, ask_index)
        forms = _ruka_forms(self._prompt(caller, target, ask_index=ask_index, previous=previous))
        assert forms, "指示文に「ルカ」が 1 つもない (確かめが空振りしている)"
        assert set(forms) == {get_call_name(caller, "ruka")}, forms

    @pytest.mark.parametrize("ask_index", [1, 2], ids=["1st", "2nd"])
    @pytest.mark.parametrize("caller,target,call_name", [
        pytest.param("sakura", "aruka", "アルカさん", id="sakura→aruka(アルカさん)"),
        pytest.param("mimi", "aruka", "アルカ", id="mimi→aruka(アルカ)"),
        pytest.param("mimi", "octamaid", "オクタメイド", id="mimi→octamaid(オクタメイド)"),
        pytest.param("sakura", "octamaid", "オクタメイドさん", id="sakura→octamaid(オクタメイドさん)"),
    ])
    def test_full_name_sentence_is_left_out_when_the_call_name_contains_it(self, caller, target, call_name, ask_index):
        """相手の表示名が呼び方の中に含まれる (アルカ・オクタメイド) ときは、「フルネームは使わない」の一文を入れない。

        WHY: 表示名と通り名が同じ字なので、入れると、「決まった呼び方「オクタメイド」で呼びかけ、フルネーム
             (オクタメイド) は使わない」のように、呼ばせる名前と禁じる名前が同じ字になり、指示が矛盾する。
        """
        _skip_unless_registered(caller, target)
        prompt = self._prompt(caller, target, ask_index=ask_index, previous=self._previous_for(caller, target, ask_index))
        assert "フルネーム" not in prompt
        # 呼び方の指示だけが残る (1 人目は文末、2 人目以降は箇条書きの 1 行)
        rule = (
            f"{call_name}には、決まった呼び方「{call_name}」で呼びかけてください。\n"
            if ask_index == 1
            else f"- 決まった呼び方「{call_name}」で呼びかける\n"
        )
        assert rule in prompt

    @pytest.mark.parametrize("ask_index", [1, 2], ids=["1st", "2nd"])
    @pytest.mark.parametrize("caller,target,full_name,call_name", [
        pytest.param("octamaid", "mimi", "ミミ・オクタヴィア", "ミミ様", id="octamaid→mimi(ミミ様)"),
        pytest.param("aruka", "chisame", "波心ちさめ", "ちさめさん", id="aruka→chisame(ちさめさん)"),
        pytest.param("aruka", "sakura", "八重笠さくら", "さくらさん", id="aruka→sakura(さくらさん)"),
        pytest.param("mimi", "sakura", "八重笠さくら", "さくら", id="mimi→sakura(さくら)"),
    ])
    def test_full_name_sentence_stays_when_the_call_name_does_not_contain_it(
        self, caller, target, full_name, call_name, ask_index,
    ):
        """表示名が呼び方の中に含まれない (ミミ様・ちさめさん・さくらさん) ときは、今までどおり表示名つきの一文がある。"""
        _skip_unless_registered(caller, target)
        prompt = self._prompt(caller, target, ask_index=ask_index, previous=self._previous_for(caller, target, ask_index))
        rule = (
            f"{call_name}には、決まった呼び方「{call_name}」で呼びかけ、フルネーム ({full_name}) は使わないでください。\n"
            if ask_index == 1
            else f"- 決まった呼び方「{call_name}」で呼びかけ、フルネーム ({full_name}) は使わない\n"
        )
        assert rule in prompt

    @pytest.mark.parametrize("ask_index", [1, 2], ids=["1st", "2nd"])
    @pytest.mark.parametrize("caller,target", _speaking_pairs(with_unknown_caller=False), ids=lambda slug: slug)
    def test_full_name_sentence_never_forbids_a_part_of_the_call_name(self, caller, target, ask_index):
        """全組: 「フルネーム (X) は使わない」の X は、呼び方の中に入らない。X が呼び方に入らない組には、その一文がある。

        WHY: 条件はキャラの名前 (slug) でなく、字の包含で書いてある。後から登録するキャラ (表示名と通り名が同じ字など)
             でも、矛盾した指示にならず、禁じる一文も落ちないことを、登録にある全組で確かめる。
        """
        prompt = self._prompt(caller, target, ask_index=ask_index, previous=self._previous_for(caller, target, ask_index))
        full_name = get_character(target).display_name
        call_name = get_call_name(caller, target)
        has_sentence = f"フルネーム ({full_name}) は使わ" in prompt
        assert has_sentence == (full_name not in call_name), (full_name, call_name)
        if not has_sentence:
            assert "フルネーム" not in prompt


class TestGenerateIntroGuard:
    """導入セリフが caller の声にできない形なら、使わずに固定文へ落とす。

    WHY: 導入セリフは caller の声で読み上げられる。LLM の応答が切れた JSON、list の repr、エラー文、
         出力の上限で切れた文、拒否のときも、本文が空でなければそのまま声になっていた。
         ログの文言（導入セリフ生成完了 / 導入セリフ LLM 生成失敗）は preflight が読む。
    """

    _FIXED = "ふふ、少し聞いてみますわ"

    def _generate(self, result, *, fixed=_FIXED):
        from lab_lounge.mcp_servers.ask_character import _generate_intro

        with patch("lab_lounge.llm.call_llm", return_value=result), \
                patch("lab_lounge.pipeline._load_bubble_messages", return_value={"mimi": {"ask_character": fixed}}):
            return _generate_intro(
                caller_char=get_character("mimi"), target_char=get_character("chisame"),
                user_question="深海で一番好きな生き物は？",
            )

    @staticmethod
    def _result(text: str, finish: str = "stop"):
        from lab_lounge.llm import LLMResult

        return LLMResult(text=text, model="m", input_tokens=1, output_tokens=1, latency_ms=1, finish_reason=finish)

    def test_normal_intro_is_used_as_is(self, caplog):
        with caplog.at_level(logging.INFO, logger="lab_lounge.mcp_servers.ask_character"):
            intro = self._generate(self._result('{"response": "ちさめ、聞かせてちょうだい", "pose": "happy"}'))
        assert intro == '{"response": "ちさめ、聞かせてちょうだい", "pose": "happy"}'
        messages = [r.getMessage() for r in caplog.records]
        assert any(m.startswith("導入セリフ生成完了") for m in messages)
        assert not any("導入セリフ LLM 生成失敗" in m for m in messages)

    @pytest.mark.parametrize("text,finish", [
        ('{"response": "ちさめ、深海の', "stop"),                 # 切れた JSON (終わった理由が読めなくても弾く)
        ('{"response": null}', "stop"),
        ("[{'type': 'thinking', 'thinking': 'x'}]", "stop"),      # list の repr
        ("エラー: Error code: 404 - model not found", "stop"),
        ("", "stop"),
        ("ちさめ、深海の話を聞", "length"),                        # プレーンな文の打ち切り
        ("ちさめ、深海の話を聞", "max_tokens"),
        ("申し訳ありませんが、お答えできません", "refusal"),        # 拒否
        ("", "SAFETY"),
    ], ids=["truncated-json", "null-response", "list-repr", "error-text", "empty",
            "truncated-length", "truncated-max-tokens", "refusal", "safety"])
    def test_unspeakable_intro_falls_back_to_the_fixed_line(self, caplog, text, finish):
        with caplog.at_level(logging.INFO, logger="lab_lounge.mcp_servers.ask_character"):
            intro = self._generate(self._result(text, finish))
        assert intro == self._FIXED
        messages = [r.getMessage() for r in caplog.records]
        # preflight は、この行があれば失敗、「導入セリフ生成完了」がなければ固定文へ落ちたと読む
        assert any(m.startswith("導入セリフ LLM 生成失敗") for m in messages)
        assert not any(m.startswith("導入セリフ生成完了") for m in messages)
        # 失敗の行に、応答の本文は載せない (ログは配信の記録に貼られることがある)
        assert not any(text and text in m for m in messages if m.startswith("導入セリフ LLM 生成失敗"))

    def test_unreadable_fixed_line_does_not_stop_the_collaboration(self, caplog):
        """固定文の読み込みが失敗しても例外にしない (導入セリフなしで協働は続く)。"""
        from lab_lounge.mcp_servers.ask_character import _generate_intro

        with patch("lab_lounge.llm.call_llm", return_value=self._result("", "stop")), \
                patch("lab_lounge.pipeline._load_bubble_messages", side_effect=ValueError("壊れた JSON")), \
                caplog.at_level(logging.WARNING, logger="lab_lounge.mcp_servers.ask_character"):
            intro = _generate_intro(
                caller_char=get_character("mimi"), target_char=get_character("chisame"), user_question="質問",
            )
        assert intro == ""

    def test_llm_exception_still_falls_back(self):
        from lab_lounge.mcp_servers.ask_character import _generate_intro

        with patch("lab_lounge.llm.call_llm", side_effect=RuntimeError("boom")), \
                patch("lab_lounge.pipeline._load_bubble_messages", return_value={"mimi": {"ask_character": self._FIXED}}):
            intro = _generate_intro(
                caller_char=get_character("mimi"), target_char=get_character("chisame"), user_question="質問",
            )
        assert intro == self._FIXED


class TestCollaborationTextsUseCallNames:
    """協働先へ渡す文と、話し手 (caller) へ返す文に入れる名前も、呼び方の表から取る。

    名前を入れる向きは 2 つあり、見る側を取り違えない。
      - 協働先へ渡す文: 協働先から見た、話し手 (分からないときはルカ) とルカの呼び方
      - 話し手へ返す文: 話し手から見た、協働先とルカの呼び方
    """

    @staticmethod
    def _run(caller: str, target: str, *, intro: str = "導入セリフ", tag: str = "names") -> tuple[str, str]:
        """_ask_character_impl を 1 回流し、(協働先へ渡した質問, 話し手へ返した文) を返す。協働先の LLM と導入セリフは偽物。

        tag は session_id の一部。別のテストと同じ session_id を使い回さないための印。
        """
        set_ask_character_context(
            caller_slug=caller,
            common={"stream_id": "s1", "session_id": f"ss-{tag}-{caller}-{target}", "trace_id": "t1"},
        )
        with patch(_COLLAB, return_value="テスト応答") as agent, \
                patch("lab_lounge.mcp_servers.ask_character._generate_intro", return_value=intro):
            result = _ask_character_impl(target, "質問です")
        return agent.call_args.kwargs["question"], result

    @pytest.mark.parametrize("caller,target,wanted", [
        pytest.param(
            "aruka", "sakura",
            ["あなたは今、アルカさんから話を振られて答える役です。", "そのあとアルカさんが話を続けます。",
             "ルカさんとの会話の中で、アルカさんがあなたに聞いたこと: 「質問です」",
             "アルカさんは、あなたにこう語りかけました:\n「導入セリフ」", "アルカさんに対して回答してください。"],
            id="aruka→sakura (さくらは、アルカをアルカさん、ルカをルカさんと呼ぶ)",
        ),
        pytest.param(
            "sakura", "aruka",
            ["あなたは今、さくらさんから話を振られて答える役です。", "ルカとの会話の中で、さくらさんがあなたに聞いたこと: 「質問です」",
             "さくらさんは、あなたにこう語りかけました:", "さくらさんに対して回答してください。"],
            id="sakura→aruka (アルカは、さくらをさくらさんと呼ぶ)",
        ),
        pytest.param(
            "mimi", "octamaid",
            ["あなたは今、ミミ様から話を振られて答える役です。", "ルカとの会話の中で、ミミ様があなたに聞いたこと: 「質問です」",
             "ミミ様は、あなたにこう語りかけました:", "ミミ様に対して回答してください。"],
            id="mimi→octamaid (オクタメイドは、ミミをミミ様と呼ぶ)",
        ),
        pytest.param(
            "mimi", "sakura",
            ["あなたは今、ミミさんから話を振られて答える役です。", "ルカさんとの会話の中で、ミミさんがあなたに聞いたこと: 「質問です」",
             "ミミさんは、あなたにこう語りかけました:", "ミミさんに対して回答してください。"],
            id="mimi→sakura (さくらは、ミミをミミさんと呼ぶ)",
        ),
        pytest.param(
            "mimi", "chisame",
            ["あなたは今、ミミから話を振られて答える役です。", "ルカとの会話の中で、ミミがあなたに聞いたこと: 「質問です」",
             "ミミは、あなたにこう語りかけました:", "ミミに対して回答してください。"],
            id="mimi→chisame (ちさめは、ミミを呼び捨て)",
        ),
    ])
    def test_question_handed_to_the_partner_uses_the_partners_call_names(self, caller, target, wanted):
        _skip_unless_registered(caller, target)
        question, _ = self._run(caller, target)
        for text in wanted:
            assert text in question, text
        # 話し手のフルネームは渡さない (アルカのように、呼び方の中にフルネームが入る場合を除く)
        full_name = get_character(caller).display_name
        if full_name not in get_call_name(target, caller):
            assert full_name not in question

    @pytest.mark.parametrize("caller,target,expected", [
        pytest.param("mimi", "sakura", "ミミさんからの質問です。ミミさんに対して回答してください。\n質問: 質問です", id="mimi→sakura"),
        pytest.param("aruka", "sakura", "アルカさんからの質問です。アルカさんに対して回答してください。\n質問: 質問です", id="aruka→sakura"),
        pytest.param("sakura", "mimi", "さくらからの質問です。さくらに対して回答してください。\n質問: 質問です", id="sakura→mimi"),
        pytest.param("", "sakura", "ルカさんからの質問です。ルカさんに対して回答してください。\n質問: 質問です", id="話し手が分からない→sakura"),
        pytest.param("", "mimi", "ルカからの質問です。ルカに対して回答してください。\n質問: 質問です", id="話し手が分からない→mimi"),
    ])
    def test_plain_question_to_the_partner_uses_the_partners_call_names(self, caller, target, expected):
        """導入セリフが無い (話し手が分からない、または導入セリフが空) ときの文。役割の一文と空行の後は、質問だけ。"""
        _skip_unless_registered(caller, target)
        question, _ = self._run(caller, target, intro="")
        name = get_call_name(target, caller or "ruka")
        assert question == (
            f"あなたは今、{name}から話を振られて答える役です。"
            f"あなたの答えは、そのままあなたの声で視聴者に流れ、そのあと{name}が話を続けます。\n\n{expected}"
        )

    @pytest.mark.parametrize("caller,target", _speaking_pairs(with_unknown_caller=False))
    @pytest.mark.parametrize("intro", [
        pytest.param('{"emotion": {"happy": 50}, "speed": 100, "pose": "neutral", "response": "聞かせてくださいな。"}', id="JSON"),
        pytest.param('```json\n{"response": "SAY: 聞かせてくださいな。\\nLOG: 状態=確認中"}\n```', id="JSON の中の SAY と LOG"),
        pytest.param("SAY: 聞かせてくださいな。\nLOG: 状態=確認中", id="JSON でない SAY と LOG"),
    ])
    def test_the_partner_reads_only_the_voiced_intro(self, caller, target, intro):
        """協働先に渡すのは、視聴者が聞く文だけ。JSON の字も、画面用の LOG も入らない。名前は協働先から見た呼び方。全組で見る。"""
        question, _ = self._run(caller, target, intro=intro, tag="voiced")
        speaker, ruka = get_call_name(target, caller), get_call_name(target, "ruka")
        assert question == (
            f"あなたは今、{speaker}から話を振られて答える役です。"
            f"あなたの答えは、そのままあなたの声で視聴者に流れ、そのあと{speaker}が話を続けます。\n\n"
            f"{ruka}との会話の中で、{speaker}があなたに聞いたこと: 「質問です」\n\n"
            f"{speaker}は、あなたにこう語りかけました:\n「聞かせてくださいな。」\n\n"
            f"{speaker}に対して回答してください。"
        )

    @pytest.mark.parametrize("caller,target,wanted,unwanted", [
        pytest.param(
            "aruka", "sakura",
            ["【さくらさんからの応答】", "さくらさんが話した内容です（ルカからの応答ではありません）",
             "さくらさんの声で視聴者に直接再生されています", "さくらさんの言う『◯◯』"],
            ["八重笠さくら", "【さくらからの応答】"],
            id="aruka→sakura (アルカは、さくらをさくらさん、ルカをルカと呼ぶ)",
        ),
        pytest.param(
            "sakura", "aruka",
            ["【アルカさんからの応答】", "アルカさんが話した内容です（ルカさんからの応答ではありません）"],
            ["【アルカからの応答】", "ルカからの応答ではありません"],
            id="sakura→aruka (さくらは、アルカをアルカさん、ルカをルカさんと呼ぶ)",
        ),
        pytest.param(
            "octamaid", "mimi", ["【ミミ様からの応答】", "ミミ様の言う『◯◯』"], ["ミミ・オクタヴィア"],
            id="octamaid→mimi",
        ),
        pytest.param(
            "mimi", "sakura", ["【さくらからの応答】", "（ルカからの応答ではありません）"], ["さくらさん"],
            id="mimi→sakura (敬称なしのまま)",
        ),
        pytest.param(
            "", "sakura", ["【さくらからの応答】", "（ルカからの応答ではありません）"], [],
            id="話し手が分からない (相手の通り名に落ちる)",
        ),
    ])
    def test_result_returned_to_the_caller_uses_the_callers_call_names(self, caller, target, wanted, unwanted):
        _skip_unless_registered(caller, target)
        _, result = self._run(caller, target)
        for text in wanted:
            assert text in result, text
        for text in unwanted:
            assert text not in result, text

    @pytest.mark.parametrize("caller,target,expected", [
        pytest.param("aruka", "sakura", "さくらさんから応答を得られませんでした", id="aruka→sakura"),
        pytest.param("sakura", "aruka", "アルカさんから応答を得られませんでした", id="sakura→aruka"),
        pytest.param("octamaid", "mimi", "ミミ様から応答を得られませんでした", id="octamaid→mimi"),
        pytest.param("mimi", "chisame", "ちさめから応答を得られませんでした", id="mimi→chisame"),
    ])
    def test_no_response_text_uses_the_callers_call_name(self, caller, target, expected):
        _skip_unless_registered(caller, target)
        set_ask_character_context(
            caller_slug=caller,
            common={"stream_id": "s1", "session_id": f"ss-names-fail-{caller}-{target}", "trace_id": "t1"},
        )
        with patch(_COLLAB, side_effect=RuntimeError("boom")), \
                patch("lab_lounge.mcp_servers.ask_character._generate_intro", return_value="導入セリフ"):
            result = _ask_character_impl(target, "質問です")
        assert result == expected

    @pytest.mark.parametrize(
        "caller,target", _speaking_pairs(with_unknown_caller=True), ids=lambda slug: slug or "unknown",
    )
    def test_every_ruka_in_the_texts_is_the_receivers_call_name(self, caller, target):
        """文に書かれた「ルカ」は、すべて、その文を受け取るキャラから見たルカの呼び方 (表の値) になっている。全組で見る。

        - 協働先へ渡す文 (「ルカさんからの元の質問」など): 協働先から見たルカの呼び方
        - 話し手へ返す文 (「（ルカさんからの応答ではありません）」など): 話し手から見たルカの呼び方
          (話し手が分からないときは、表を持たないので、ルカの通り名)

        WHY: 文面を個別に確かめるテストは、確かめた文面の分しか守らない。文に「ルカ」を直に書き足すと、
             さくらさんへ渡す文や、さくらさんへ返す文に「ルカ」が残り、有料の流しまで気づけない。
        """
        question, result = self._run(caller, target, tag="sweep")

        to_partner = _ruka_forms(question)
        assert to_partner, "協働先へ渡す文に「ルカ」が 1 つもない (確かめが空振りしている)"
        assert set(to_partner) == {get_call_name(target, "ruka")}, to_partner

        to_caller = _ruka_forms(result)
        assert to_caller, "話し手へ返す文に「ルカ」が 1 つもない (確かめが空振りしている)"
        assert set(to_caller) == {get_call_name(caller or None, "ruka")}, to_caller

    def test_voice_failed_text_uses_the_callers_call_name(self):
        """声が視聴者に届かなかった文も、呼び方の表の名前で書く (さくらさんは、さくらさんの考え)。"""
        from lab_lounge.mcp_servers.ask_character import _format_collab_voice_failed_for_caller

        text = _format_collab_voice_failed_for_caller("さくらさん", "アルカ", '{"response": "ダイオウイカですね"}')
        assert "【さくらさんの考え（声は視聴者に届いていません）】" in text
        assert "さくらさんが話した前提で返さないでください" in text
        assert "「さくらさんは◯◯と考えているそうです」" in text
        assert "ダイオウイカですね" in text


class TestAskLimit:
    """聞けるのは 1 ターンに 2 回まで。3 回目からは、協働先を呼ばずにすぐ返す。"""

    _COMMON = {"stream_id": "s1", "session_id": "ss-limit", "trace_id": "t1"}

    @pytest.fixture()
    def ask(self):
        """協働先の LLM と導入セリフを偽物にして、mimi から聞く関数。ask.calls は (導入セリフ, 協働先の LLM) を呼んだ回数。"""
        set_ask_character_context(caller_slug="mimi", common=dict(self._COMMON))
        with patch(_COLLAB, return_value="答え") as agent, \
                patch("lab_lounge.mcp_servers.ask_character._generate_intro", return_value="導入") as intro:
            def run(target="chisame"):
                return _ask_character_impl(target, "質問です")

            run.calls = lambda: (intro.call_count, agent.call_count)
            yield run

    def test_third_ask_returns_at_once(self, ask, caplog):
        assert "答え" in ask() and "答え" in ask("sakura")
        with patch("lab_lounge.mcp_servers.ask_character.wait_bg_tts_complete") as wait, \
                caplog.at_level(logging.WARNING, logger="lab_lounge.mcp_servers.ask_character"):
            for _ in range(3):
                assert ask("octamaid") == "もう聞けません。ここまでの答えでまとめてください"
        assert ask.calls() == (2, 2)
        wait.assert_not_called()  # 前の協働先の合成も待たない
        assert len([r for r in caplog.records if "1 ターンに 2 回まで" in r.getMessage()]) == 3

    def test_next_turn_starts_over(self, ask):
        for _ in range(3):
            ask()
        set_ask_character_context(caller_slug="mimi", common=dict(self._COMMON))
        assert "答え" in ask()

    def test_refused_targets_are_not_counted(self, ask):
        """自分自身、知らない相手、声の無い相手を指定した呼び出しは、回数に入れない。"""
        for target in ("mimi", "nosuch", "ruka"):
            assert ask(target).startswith("エラー")
        assert "答え" in ask() and "答え" in ask()

    def test_same_number_as_the_tool_description(self):
        """道具の説明に書いた回数と、止める回数がずれない。"""
        from lab_lounge.graph import _ask_character_description
        from lab_lounge.mcp_servers.ask_character import _MAX_ASKS_PER_TURN

        assert f"1 応答で最大 {_MAX_ASKS_PER_TURN} 回まで" in _ask_character_description("mimi")


class TestPartnerSystemPrompt:
    """協働先の設定文は、設定文 → 配信文脈 → 日付 → Skills の順。Skills の手前まで、本人が話し手のときと同じ。"""

    _MEMO = "## 今日の予定\n- 架空のゲーム (3 章の結末は言わない)"

    @pytest.fixture(autouse=True)
    def _today(self, monkeypatch):
        from datetime import datetime

        fixed = datetime(2027, 1, 9, 21, 0)
        monkeypatch.setattr(
            "lab_lounge.mcp_servers.ask_character.datetime", SimpleNamespace(now=lambda: fixed),
        )
        self.now = fixed

    @staticmethod
    def _prompt(target="chisame", **context) -> str:
        """協働先の Agent に渡る設定文。"""
        set_ask_character_context(
            caller_slug="mimi" if target != "mimi" else "sakura",
            common={"stream_id": "s1", "session_id": "ss-partner-prompt", "trace_id": "t1"}, **context,
        )
        with patch(_COLLAB, return_value="答え") as agent, \
                patch("lab_lounge.mcp_servers.ask_character._generate_intro", return_value=""):
            _ask_character_impl(target, "質問です")
        return agent.call_args.kwargs["combined_prompt"]

    @pytest.mark.parametrize("memo", [_MEMO, None, ""])
    @pytest.mark.parametrize("target", ["mimi", "chisame", "sakura", "octamaid", "aruka"])
    def test_same_as_the_speakers_prompt_up_to_the_skills(self, target, memo):
        from lab_lounge.characters import load_system_prompt
        from lab_lounge.graph import _compose_system_prompt
        from lab_lounge.skill_loader import build_skills_prompt

        _skip_unless_registered(target)
        as_speaker = _compose_system_prompt(load_system_prompt(get_character(target)), memo, now=self.now)
        prompt = self._prompt(target, stream_context=memo)
        assert prompt == f"{as_speaker}\n\n{build_skills_prompt(target, as_partner=True)}"
        assert "現在は2027年1月9日です。" in prompt
        assert ("## 本日の配信" in prompt) == bool(memo)
        assert "ask_character" not in prompt

    def test_the_memo_of_the_last_turn_does_not_stay(self):
        assert "架空のゲーム" in self._prompt(stream_context=self._MEMO)
        assert "架空のゲーム" not in self._prompt()

    def test_reset_clears_the_memo_and_the_preflight_switch(self):
        from lab_lounge.mcp_servers.ask_character import _stream_context_var, _tell_lost_voice_var

        set_ask_character_context(caller_slug="mimi", stream_context=self._MEMO, tell_lost_voice=False)
        reset_ask_character_context()
        assert (_stream_context_var.get(), _tell_lost_voice_var.get()) == (None, True)

    def test_the_memo_is_not_logged(self, caplog):
        caplog.set_level(logging.INFO)
        self._prompt(stream_context=self._MEMO)
        assert "架空のゲーム" not in caplog.text

    def test_run_pipeline_hands_the_memo_to_the_partner(self, monkeypatch):
        """起動の時に読んだ配信文脈が、run_pipeline から協働先の設定文まで、途中で落ちずに届く。"""
        from lab_lounge import graph
        from lab_lounge.llm import LLMResult
        from lab_lounge.pipeline import run_pipeline

        monkeypatch.setenv("L2_USE_REAL_LLM", "true")
        monkeypatch.setattr("lab_lounge.pipeline.publish", lambda event: None)
        monkeypatch.setattr("lab_lounge.bus.publish", lambda event: None)

        def caller_agent(*args, **kwargs):
            _ask_character_impl("chisame", "質問です")
            return LLMResult("まとめ", "m", 1, 1, 1, "stop")

        monkeypatch.setattr(graph, "run_graph", caller_agent)
        ids = [f"{n}{n}{n}{n}{n}{n}{n}{n}-2222-4333-8444-555555555555" for n in range(1, 4)]
        with patch(_COLLAB, return_value="答え") as agent, \
                patch("lab_lounge.mcp_servers.ask_character._generate_intro", return_value=""):
            run_pipeline(
                "聞いてみて", stream_id=ids[0], session_id=ids[1], trace_id=ids[2], speaker_hint="mimi",
                stream_context=self._MEMO,
            )
        assert f"## 本日の配信\n\n{self._MEMO}\n" in agent.call_args.kwargs["combined_prompt"]


class TestMCPServer:
    """MCP サーバーインスタンスの生成を検証する。"""

    def test_get_server_returns_fastmcp(self):
        """get_server() が FastMCP インスタンスを返すこと。"""
        pytest.importorskip("fastmcp")  # mcp-debug の extra に入っている部品
        from lab_lounge.mcp_servers.ask_character import get_server
        server = get_server()
        assert server is not None
