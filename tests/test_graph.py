"""
test_graph.py — graph.run_graph テスト

langgraph / LLM 呼び出しをモックして実 API なしで検証する。
langgraph がインストールされていなくても動作する。
"""

import builtins
import pytest
from unittest.mock import MagicMock, patch

from lab_lounge.llm import LLMResult


FAKE_RESULT = LLMResult(
    text="グラフ応答テスト",
    model="gpt-4o-mini",
    input_tokens=20,
    output_tokens=10,
    latency_ms=300,
    finish_reason="stop",
)


class TestRunGraph:
    def test_run_graph_returns_llm_result(self):
        """_build_simple_graph をモックして run_graph が LLMResult を返すことを確認する"""
        mock_graph = MagicMock()
        mock_graph.invoke.return_value = {
            "text": "テスト",
            "model": "gpt-4o-mini",
            "provider": "openai",
            "result": FAKE_RESULT,
        }

        with patch("lab_lounge.graph._build_simple_graph", return_value=mock_graph):
            from lab_lounge.graph import run_graph
            result = run_graph("テスト", model="gpt-4o-mini", provider="openai")

        assert isinstance(result, LLMResult)
        assert result.text == "グラフ応答テスト"

    def test_run_graph_invoke_called_with_correct_state(self):
        """graph.invoke に正しい初期 state が渡る"""
        mock_graph = MagicMock()
        mock_graph.invoke.return_value = {
            "text": "テスト入力",
            "model": "gpt-4o-mini",
            "provider": "openai",
            "result": FAKE_RESULT,
        }

        with patch("lab_lounge.graph._build_simple_graph", return_value=mock_graph):
            from lab_lounge.graph import run_graph
            run_graph("テスト入力", model="gpt-4o-mini", provider="openai")

        call_args = mock_graph.invoke.call_args[0][0]
        assert call_args["text"] == "テスト入力"
        assert call_args["model"] == "gpt-4o-mini"
        assert call_args["provider"] == "openai"
        assert call_args["result"] is None

    def test_run_graph_returns_correct_text(self):
        mock_graph = MagicMock()
        mock_graph.invoke.return_value = {
            "text": "x",
            "model": "m",
            "provider": "openai",
            "result": FAKE_RESULT,
        }

        with patch("lab_lounge.graph._build_simple_graph", return_value=mock_graph):
            from lab_lounge.graph import run_graph
            result = run_graph("x", model="m")

        assert result.text == "グラフ応答テスト"
        assert result.model == "gpt-4o-mini"

    def test_run_graph_raises_if_result_is_none(self):
        """Graph が result=None を返した場合は RuntimeError"""
        mock_graph = MagicMock()
        mock_graph.invoke.return_value = {
            "text": "テスト",
            "model": "gpt-4o-mini",
            "provider": "openai",
            "result": None,
        }

        with patch("lab_lounge.graph._build_simple_graph", return_value=mock_graph):
            from lab_lounge.graph import run_graph
            with pytest.raises(RuntimeError):
                run_graph("テスト", model="gpt-4o-mini")

    def test_build_simple_graph_raises_import_error_without_langgraph(self):
        """langgraph が未インストールの場合、ImportError を送出する"""
        real_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if "langgraph" in name:
                raise ImportError(f"mocked missing: {name}")
            return real_import(name, *args, **kwargs)

        from lab_lounge.graph import _build_simple_graph
        with patch.object(builtins, "__import__", side_effect=mock_import):
            with pytest.raises(ImportError, match="langgraph"):
                _build_simple_graph()


class TestRunGraphWithMetadata:
    """run_metadata を渡したとき config["metadata"] に反映されるテスト"""

    def test_run_metadata_passed_to_invoke_config(self):
        """run_metadata が graph.invoke の config["metadata"] に渡ること"""
        mock_graph = MagicMock()
        mock_graph.invoke.return_value = {
            "text": "x",
            "model": "m",
            "provider": "openai",
            "result": FAKE_RESULT,
        }
        meta = {"aibyss.trace_id": "t1", "aibyss.stream_id": "s1"}

        with patch("lab_lounge.graph._build_simple_graph", return_value=mock_graph):
            from lab_lounge.graph import run_graph
            run_graph("x", model="m", run_metadata=meta)

        positional_args = mock_graph.invoke.call_args[0]
        config_arg = positional_args[1]
        assert config_arg == {"metadata": meta}

    def test_no_run_metadata_passes_none_config(self):
        """run_metadata=None のとき config は None で invoke されること"""
        mock_graph = MagicMock()
        mock_graph.invoke.return_value = {
            "text": "x",
            "model": "m",
            "provider": "openai",
            "result": FAKE_RESULT,
        }

        with patch("lab_lounge.graph._build_simple_graph", return_value=mock_graph):
            from lab_lounge.graph import run_graph
            run_graph("x", model="m")

        positional_args = mock_graph.invoke.call_args[0]
        config_arg = positional_args[1]
        assert config_arg is None

    def test_run_metadata_does_not_affect_result(self):
        """run_metadata を渡しても LLMResult の内容は変わらないこと"""
        mock_graph = MagicMock()
        mock_graph.invoke.return_value = {
            "text": "x",
            "model": "m",
            "provider": "openai",
            "result": FAKE_RESULT,
        }
        meta = {"aibyss.trace_id": "t1"}

        with patch("lab_lounge.graph._build_simple_graph", return_value=mock_graph):
            from lab_lounge.graph import run_graph
            result = run_graph("x", model="m", run_metadata=meta)

        assert result.text == FAKE_RESULT.text
        assert result.model == FAKE_RESULT.model


# ═══════════════════════════════════════════════════════════════════
# Pipeline Graph (マルチノード) テスト
# ═══════════════════════════════════════════════════════════════════


class TestBuildPipelineGraph:
    """_build_pipeline_graph のグラフ構造を検証する。"""

    def test_graph_has_three_nodes(self):
        """Sprint Axis D Block 3: retrieval ノード削除後は 3 ノード。"""
        from lab_lounge.graph import _build_pipeline_graph
        graph = _build_pipeline_graph()
        node_names = set(graph.get_graph().nodes) - {"__start__", "__end__"}
        assert node_names == {"routing", "generation", "tts"}

    def test_graph_has_correct_edge_count(self):
        from lab_lounge.graph import _build_pipeline_graph
        graph = _build_pipeline_graph()
        edges = graph.get_graph().edges
        # __start__→routing, routing→generation,
        # generation→tts, tts→__end__ = 4 edges
        assert len(edges) == 4


class TestPipelineGraphNodes:
    """各ノード関数の単体テスト。"""

    @pytest.fixture()
    def mock_publish(self):
        # 本流の 3 件は bus.publish_best_effort から bus.publish を呼び、吹き出しは pipeline.publish を呼ぶ。
        # どちらも同じモックで止める。
        with patch("lab_lounge.pipeline.publish", return_value="1-0") as m, \
                patch("lab_lounge.bus.publish", m):
            yield m

    @pytest.fixture()
    def base_state(self):
        """ノードテスト用のベース状態。"""
        from lab_lounge.graph import PipelineGraphState
        return PipelineGraphState(
            text="テスト入力",
            common=dict(stream_id="s1", session_id="ss1", trace_id="t1"),
            speaker_hint=None,
            utterance_meta=None,
            use_real_llm=False,
            llm_provider="openai",
            llm_model="gpt-5.4-mini",
            enable_rag=False,
            rag_top_k=3,
            kb_path="./data/index",
            use_real_tts=False,
            tts_provider="voicevox",
            tts_voice="89",
            tts_speaker="octamaid",
            tts_output_dir="./data/audio",
            system_prompt=None,
            stream_context=None,
            on_tts_chunk_ready=None,
            on_pose_ready=None,
            suppress_bubble_answering=False,
            character_slug="",
            rag_context=None,
            rag_used=False,
            retrieved_doc_ids=[],
            retrieval_latency_ms=0,
            answer_mode="fallback",
            llm_text="",
            llm_meta={},
            tts_meta={},
            events=[],
        )

    def test_routing_node_sets_character_slug(self, mock_publish, base_state):
        from lab_lounge.graph import _routing_node
        result = _routing_node(base_state)
        assert result["character_slug"] == "octamaid"

    def test_routing_node_emits_utterance_event(self, mock_publish, base_state):
        from lab_lounge.graph import _routing_node
        result = _routing_node(base_state)
        assert len(result["events"]) == 1
        assert result["events"][0]["type"] == "utterance.final"

    # Sprint Axis D Block 3: _retrieval_node は削除されたためテストも削除
    # RAG 検索は _generation_node 内の Agent がツールとして自律呼び出しする

    def test_generation_node_dummy_mode(self, mock_publish, base_state):
        from lab_lounge.graph import _generation_node
        base_state["character_slug"] = "octamaid"
        base_state["events"] = [{"event_id": "utt-1", "type": "utterance.final"}]
        result = _generation_node(base_state)
        assert result["llm_text"] == "ダミー応答: テスト入力"
        assert len(result["events"]) == 1
        assert result["events"][0]["type"] == "llm.final"

    def test_generation_node_publishes_answering_bubble_by_default(
        self, mock_publish, base_state,
    ):
        """Phase 0.5-A フェーズ 7: suppress_bubble_answering=False (default) なら
        bubble.update("answering") が発行される (既存挙動の回帰防止)。
        """
        from lab_lounge.graph import _generation_node
        base_state["character_slug"] = "octamaid"
        base_state["events"] = [{"event_id": "utt-1", "type": "utterance.final"}]
        # suppress_bubble_answering は base_state で False (default)
        _generation_node(base_state)
        # publish 呼出のうち "bubble.update" + step=="answering" が含まれることを確認
        bubble_answering_calls = [
            call for call in mock_publish.call_args_list
            if call.args[0].get("type") == "bubble.update"
            and call.args[0].get("payload", {}).get("step") == "answering"
        ]
        assert len(bubble_answering_calls) == 1, (
            "answering bubble が default で発行されていない"
        )
        assert bubble_answering_calls[0].args[0]["payload"]["character"] == "octamaid"
        # Phase 0.5-E: 通常応答パスは category="speech_status" (= bubble 3 系統分離)
        assert bubble_answering_calls[0].args[0]["payload"]["category"] == "speech_status"

    def test_generation_node_suppresses_answering_bubble_when_flag_set(
        self, mock_publish, base_state,
    ):
        """Phase 0.5-A フェーズ 7: suppress_bubble_answering=True で answering bubble が
        発行されない (BG LLM 先行生成中は graph 側で発行せず、承認時に run_loop が発行)。
        """
        from lab_lounge.graph import _generation_node
        base_state["character_slug"] = "mimi"
        base_state["events"] = [{"event_id": "utt-1", "type": "utterance.final"}]
        base_state["suppress_bubble_answering"] = True
        _generation_node(base_state)
        # answering bubble は発行されない。llm.final 等の他イベントは発行される
        bubble_answering_calls = [
            call for call in mock_publish.call_args_list
            if call.args[0].get("type") == "bubble.update"
            and call.args[0].get("payload", {}).get("step") == "answering"
        ]
        assert len(bubble_answering_calls) == 0, (
            "suppress_bubble_answering=True なのに answering bubble が発行された"
        )

    def test_tts_node_dummy_mode(self, mock_publish, base_state):
        from lab_lounge.graph import _tts_node
        base_state["character_slug"] = "octamaid"
        base_state["tts_speaker"] = "octamaid"
        base_state["llm_text"] = "ダミー応答: テスト入力"
        base_state["events"] = [
            {"event_id": "utt-1", "type": "utterance.final"},
            {"event_id": "llm-1", "type": "llm.final"},
        ]
        result = _tts_node(base_state)
        assert len(result["events"]) == 1
        assert result["events"][0]["type"] == "tts.done"
        assert result["tts_meta"]["speaker"] == "octamaid"

    def test_tts_node_calls_set_pose_with_pose_from_json(
        self, mock_publish, base_state
    ):
        """LLM JSON に pose=happy が含まれれば set_pose が happy で呼ばれる。"""
        from lab_lounge.graph import _tts_node
        base_state["character_slug"] = "mimi"
        base_state["tts_speaker"] = "mimi"
        base_state["llm_text"] = (
            '{"emotion": {"happy": 80}, "speed": 100, "pose": "happy",'
            ' "response": "うれしいですわ"}'
        )
        base_state["events"] = [
            {"event_id": "utt-1", "type": "utterance.final"},
            {"event_id": "llm-1", "type": "llm.final"},
        ]
        with patch("lab_lounge.obs.set_pose") as mock_set_pose:
            _tts_node(base_state)
        mock_set_pose.assert_called_once_with("mimi", "happy")

    def test_tts_node_calls_set_pose_neutral_when_json_missing_pose(
        self, mock_publish, base_state
    ):
        """LLM JSON に pose フィールドがなければ set_pose が neutral で呼ばれる。"""
        from lab_lounge.graph import _tts_node
        base_state["character_slug"] = "mimi"
        base_state["tts_speaker"] = "mimi"
        base_state["llm_text"] = '{"emotion": {"happy": 50}, "response": "テスト"}'
        base_state["events"] = [
            {"event_id": "utt-1", "type": "utterance.final"},
            {"event_id": "llm-1", "type": "llm.final"},
        ]
        with patch("lab_lounge.obs.set_pose") as mock_set_pose:
            _tts_node(base_state)
        mock_set_pose.assert_called_once_with("mimi", "neutral")

    def test_tts_node_calls_set_pose_neutral_for_non_json_text(
        self, mock_publish, base_state
    ):
        """ダミーモード（非 JSON テキスト）でも neutral で set_pose が呼ばれる。"""
        from lab_lounge.graph import _tts_node
        base_state["character_slug"] = "octamaid"
        base_state["tts_speaker"] = "octamaid"
        base_state["llm_text"] = "ダミー応答: テスト"
        base_state["events"] = [
            {"event_id": "utt-1", "type": "utterance.final"},
            {"event_id": "llm-1", "type": "llm.final"},
        ]
        with patch("lab_lounge.obs.set_pose") as mock_set_pose:
            _tts_node(base_state)
        mock_set_pose.assert_called_once_with("octamaid", "neutral")

    def test_tts_node_does_not_publish_pose_update_event(
        self, mock_publish, base_state
    ):
        """pose.update Redis イベントは発行されない (L2 単独で OBS 制御するため)。"""
        from lab_lounge.graph import _tts_node
        base_state["character_slug"] = "mimi"
        base_state["tts_speaker"] = "mimi"
        base_state["llm_text"] = '{"pose": "happy", "response": "テスト"}'
        base_state["events"] = [
            {"event_id": "utt-1", "type": "utterance.final"},
            {"event_id": "llm-1", "type": "llm.final"},
        ]
        with patch("lab_lounge.obs.set_pose"):
            _tts_node(base_state)
        # publish 呼び出しに pose.update が含まれないことを確認
        published_types = [
            call.args[0].get("type") for call in mock_publish.call_args_list
        ]
        assert "pose.update" not in published_types


class TestPipelineGraphFullInvoke:
    """run_pipeline_graph の統合テスト（ダミーモード）。"""

    @pytest.fixture()
    def mock_publish(self):
        # 本流の 3 件は bus.publish、吹き出しは pipeline.publish を通る。
        with patch("lab_lounge.pipeline.publish", return_value="1-0") as m, \
                patch("lab_lounge.bus.publish", m):
            yield

    def test_full_invoke_returns_three_events(self, mock_publish):
        from lab_lounge.graph import run_pipeline_graph, PipelineGraphState
        state: PipelineGraphState = {
            "text": "統合テスト",
            "common": dict(stream_id="s1", session_id="ss1", trace_id="t1"),
            "speaker_hint": None,
            "utterance_meta": None,
            "use_real_llm": False,
            "llm_provider": "openai",
            "llm_model": "gpt-5.4-mini",
            "enable_rag": False,
            "rag_top_k": 3,
            "kb_path": "./data/index",
            "use_real_tts": False,
            "tts_provider": "voicevox",
            "tts_voice": "89",
            "tts_speaker": "octamaid",
            "tts_output_dir": "./data/audio",
            "system_prompt": None,
            "stream_context": None,
            "on_tts_chunk_ready": None,
            "on_pose_ready": None,
            "character_slug": "",
            "rag_context": None,
            "rag_used": False,
            "retrieved_doc_ids": [],
            "retrieval_latency_ms": 0,
            "answer_mode": "fallback",
            "llm_text": "",
            "llm_meta": {},
            "tts_meta": {},
            "events": [],
        }
        final = run_pipeline_graph(state)
        assert len(final["events"]) == 3
        types = [e["type"] for e in final["events"]]
        assert types == ["utterance.final", "llm.final", "tts.done"]

    def test_full_invoke_sets_character_slug(self, mock_publish):
        from lab_lounge.graph import run_pipeline_graph, PipelineGraphState
        state: PipelineGraphState = {
            "text": "テスト",
            "common": dict(stream_id="s1", session_id="ss1", trace_id="t1"),
            "speaker_hint": None,
            "utterance_meta": None,
            "use_real_llm": False,
            "llm_provider": "openai",
            "llm_model": "gpt-5.4-mini",
            "enable_rag": False,
            "rag_top_k": 3,
            "kb_path": "./data/index",
            "use_real_tts": False,
            "tts_provider": "voicevox",
            "tts_voice": "89",
            "tts_speaker": "octamaid",
            "tts_output_dir": "./data/audio",
            "system_prompt": None,
            "stream_context": None,
            "on_tts_chunk_ready": None,
            "on_pose_ready": None,
            "character_slug": "",
            "rag_context": None,
            "rag_used": False,
            "retrieved_doc_ids": [],
            "retrieval_latency_ms": 0,
            "answer_mode": "fallback",
            "llm_text": "",
            "llm_meta": {},
            "tts_meta": {},
            "events": [],
        }
        final = run_pipeline_graph(state)
        assert final["character_slug"] == "octamaid"

    def test_build_pipeline_graph_raises_import_error_without_langgraph(self):
        """langgraph が未インストールの場合、ImportError を送出する。"""
        real_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if "langgraph" in name:
                raise ImportError(f"mocked missing: {name}")
            return real_import(name, *args, **kwargs)

        from lab_lounge.graph import _build_pipeline_graph
        with patch.object(builtins, "__import__", side_effect=mock_import):
            with pytest.raises(ImportError):
                _build_pipeline_graph()


# ─────────────────────────────────────────────────────────────────
# Stream context (今日の配信内容) の結合テスト
# ─────────────────────────────────────────────────────────────────


class TestComposeSystemPrompt:
    """_compose_system_prompt のユニットテスト。

    キャラ素体プロンプト + 配信文脈 → 拡張 system_prompt の組み立てを検証する。
    """

    def test_no_stream_context_returns_character_prompt_unchanged(self):
        """配信文脈が None なら キャラ素体をそのまま返す (後方互換)。"""
        from lab_lounge.graph import _compose_system_prompt
        assert _compose_system_prompt("キャラ素体", None) == "キャラ素体"

    def test_empty_stream_context_returns_character_prompt_unchanged(self):
        """空文字列の配信文脈も結合しない (空セクションで LLM を惑わせない)。"""
        from lab_lounge.graph import _compose_system_prompt
        assert _compose_system_prompt("キャラ素体", "") == "キャラ素体"

    def test_merges_with_separator_and_heading(self):
        """配信文脈ありなら "## 本日の配信" 見出しで結合される。"""
        from lab_lounge.graph import _compose_system_prompt
        result = _compose_system_prompt("キャラ素体", "今日は大神プレイ")
        assert result is not None
        assert "キャラ素体" in result
        assert "## 本日の配信" in result
        assert "今日は大神プレイ" in result
        # 順序: キャラ素体 → 区切り → 配信文脈
        assert result.index("キャラ素体") < result.index("## 本日の配信")
        assert result.index("## 本日の配信") < result.index("今日は大神プレイ")
        # 既存 "## 参照情報" と同じ "\n\n---\n\n" セパレータを使う
        assert "\n\n---\n\n" in result

    def test_no_character_prompt_returns_stream_context_with_heading(self):
        """キャラ素体が None でも配信文脈だけは見出し付きで返す
        (FileNotFoundError 等のフォールバック動作)。"""
        from lab_lounge.graph import _compose_system_prompt
        result = _compose_system_prompt(None, "今日の配信内容")
        assert result is not None
        assert result.startswith("## 本日の配信")
        assert "今日の配信内容" in result

    def test_both_none_returns_none(self):
        """両方 None なら None (システムプロンプトなしで実行)。"""
        from lab_lounge.graph import _compose_system_prompt
        assert _compose_system_prompt(None, None) is None

    def test_now_none_keeps_legacy_behavior(self):
        """now=None (既定) なら現在日時を足さない (後方互換)。"""
        from lab_lounge.graph import _compose_system_prompt
        assert _compose_system_prompt("キャラ素体", None, now=None) == "キャラ素体"
        assert _compose_system_prompt(None, None, now=None) is None

    def test_now_injects_current_datetime_block(self):
        """now 指定で "## 現在日時" + 和暦日付が末尾に重なる (鮮度判断の基準)。"""
        from datetime import datetime
        from lab_lounge.graph import _compose_system_prompt
        result = _compose_system_prompt("キャラ素体", None, now=datetime(2026, 6, 9))
        assert "## 現在日時" in result
        assert "2026年6月9日" in result
        assert "鮮度" in result
        assert result.startswith("キャラ素体")  # 素体が先、日時は後

    def test_now_layer_order_after_stream_context(self):
        """順序: キャラ素体 → 本日の配信 → 現在日時。"""
        from datetime import datetime
        from lab_lounge.graph import _compose_system_prompt
        result = _compose_system_prompt("素体", "配信内容", now=datetime(2026, 1, 5))
        assert (
            result.index("素体")
            < result.index("## 本日の配信")
            < result.index("## 現在日時")
        )
        assert "2026年1月5日" in result

    def test_now_only_returns_datetime_block(self):
        """素体も配信文脈も無く now だけある場合は現在日時ブロックを返す。"""
        from datetime import datetime
        from lab_lounge.graph import _compose_system_prompt
        result = _compose_system_prompt(None, None, now=datetime(2026, 12, 31))
        assert result is not None
        assert result.startswith("## 現在日時")
        assert "2026年12月31日" in result


class TestRoutingNodeStreamContextMerge:
    """routing ノードが state["stream_context"] を system_prompt にマージする検証。"""

    # キャラ素体の身代わり。実人格の文面は公開の都合で差し替わるので、テストを文言に依存させない。
    _PERSONA = "PERSONA-FIXTURE テスト用のキャラ素体です。"

    @pytest.fixture()
    def mock_publish(self):
        # 本流の 3 件は bus.publish、吹き出しは pipeline.publish を通る。
        with patch("lab_lounge.pipeline.publish", return_value="1-0") as m, \
                patch("lab_lounge.bus.publish", m):
            yield

    @pytest.fixture(autouse=True)
    def fixed_persona(self):
        """_routing_node が読むキャラ素体を固定する。"""
        with patch("lab_lounge.characters.load_system_prompt", return_value=self._PERSONA):
            yield

    def _make_state(self, stream_context: str | None):
        """最小 PipelineGraphState を組み立てる。"""
        from lab_lounge.graph import PipelineGraphState
        return PipelineGraphState(
            text="テスト",
            common=dict(stream_id="s1", session_id="ss1", trace_id="t1"),
            speaker_hint=None,
            utterance_meta=None,
            use_real_llm=False,
            llm_provider="openai",
            llm_model="gpt-5.4-mini",
            enable_rag=False,
            rag_top_k=3,
            kb_path="./data/index",
            use_real_tts=False,
            tts_provider="voicevox",
            tts_voice="89",
            tts_speaker="octamaid",
            tts_output_dir="./data/audio",
            system_prompt=None,
            stream_context=stream_context,
            on_tts_chunk_ready=None,
            on_pose_ready=None,
            character_slug="",
            rag_context=None,
            rag_used=False,
            retrieved_doc_ids=[],
            retrieval_latency_ms=0,
            answer_mode="fallback",
            llm_text="",
            llm_meta={},
            tts_meta={},
            events=[],
        )

    def test_routing_merges_stream_context_into_system_prompt(self, mock_publish):
        """routing 後の system_prompt にキャラ素体と配信文脈の両方が含まれる。"""
        from lab_lounge.graph import _routing_node
        state = self._make_state(stream_context="今日は1年ぶりの配信、大神をプレイ")
        result = _routing_node(state)

        merged = result["system_prompt"]
        assert merged is not None
        # キャラ素体が含まれている
        assert self._PERSONA in merged
        # 配信文脈見出しと本文が含まれている
        assert "## 本日の配信" in merged
        assert "今日は1年ぶりの配信、大神をプレイ" in merged

    def test_routing_without_stream_context_keeps_system_prompt_unchanged(
        self, mock_publish
    ):
        """配信文脈なし時は従来通りキャラ素体のみが system_prompt になる (後方互換)。"""
        from lab_lounge.graph import _routing_node
        state = self._make_state(stream_context=None)
        result = _routing_node(state)

        merged = result["system_prompt"]
        assert merged is not None
        assert self._PERSONA in merged
        # 配信文脈見出しが入っていないこと (= キャラ素体 + 現在日時のみ)
        assert "## 本日の配信" not in merged

    def test_routing_injects_current_datetime(self, mock_publish):
        """routing 後の system_prompt に現在日時ブロックが入る (検索時の鮮度判断の基準)。"""
        from lab_lounge.graph import _routing_node
        state = self._make_state(stream_context=None)
        result = _routing_node(state)
        assert "## 現在日時" in result["system_prompt"]


# ═══════════════════════════════════════════════════════════════════
# Phase 0.5-A 案 W'-3 + バグ 3 修正 (案 A): disable_tools での選択的ツール除外
# ═══════════════════════════════════════════════════════════════════


class TestLoadMcpToolsDisableTools:
    """_load_mcp_tools の disable_tools 引数 (Phase 0.5-A バグ 3 修正、案 A)。

    fallback パス + ask_character + 並行 TTS の deadlock を回避するため、
    fallback パス経由で disable_tools=["ask_character"] が渡されたときに
    Agent ツールリストから ask_character を除外する仕組みを保証する。
    """

    def test_default_includes_ask_character(self, monkeypatch):
        """disable_tools 未指定時は ask_character が登録される (= 既存挙動)。"""
        monkeypatch.setenv("L2_ENABLE_TOOLS", "true")
        from lab_lounge.graph import _load_mcp_tools

        tools = _load_mcp_tools(character_slug="mimi")
        tool_names = {getattr(t, "name", "") for t in tools}
        assert "ask_character_tool" in tool_names

    def test_disable_tools_excludes_ask_character(self, monkeypatch):
        """disable_tools=['ask_character'] で Agent から ask_character が除外される。

        WHY: fallback パス + ask_character + 並行 TTS の deadlock 回避の核心。
        """
        monkeypatch.setenv("L2_ENABLE_TOOLS", "true")
        from lab_lounge.graph import _load_mcp_tools

        tools = _load_mcp_tools(
            character_slug="mimi",
            disable_tools=["ask_character"],
        )
        tool_names = {getattr(t, "name", "") for t in tools}
        assert "ask_character_tool" not in tool_names
        # 他のツール (= web_search) は残る
        assert "web_search_tool" in tool_names

    def test_disable_tools_none_equals_default(self, monkeypatch):
        """disable_tools=None は disable_tools 未指定と同じ挙動。"""
        monkeypatch.setenv("L2_ENABLE_TOOLS", "true")
        from lab_lounge.graph import _load_mcp_tools

        tools_none = _load_mcp_tools(character_slug="mimi", disable_tools=None)
        tools_default = _load_mcp_tools(character_slug="mimi")
        names_none = {getattr(t, "name", "") for t in tools_none}
        names_default = {getattr(t, "name", "") for t in tools_default}
        assert names_none == names_default


class TestWebSearchToolTimeRange:
    """Agent の web_search_tool が、期間の指定 (time_range) を LLM に見せ、検索まで渡すこと。

    WHY: Skills は time_range で直近に絞るよう案内しているのに、道具には query しか無く、LLM は従えなかった。
    """

    @pytest.fixture
    def search(self, monkeypatch):
        """検索の本体を、受け取った引数を記録するものに差し替え、(道具, 記録) を返す。"""
        from lab_lounge.graph import _load_mcp_tools

        calls = []

        def fake_search(query, **kwargs):
            calls.append((query, kwargs))
            return "検索の結果"

        monkeypatch.setattr("lab_lounge.mcp_servers.web_search.web_search", fake_search)
        (tool,) = [t for t in _load_mcp_tools(character_slug="mimi") if t.name == "web_search_tool"]
        return tool, calls

    def test_schema_offers_the_four_ranges_as_an_optional_argument(self, search):
        """LLM に見せる表に 4 つの選択肢と説明が載り、必須なのは query だけである。"""
        tool, _ = search
        schema = tool.tool_call_schema.model_json_schema()
        time_range = schema["properties"]["time_range"]

        assert schema["required"] == ["query"]
        assert {"enum": ["day", "week", "month", "year"], "type": "string"} in time_range["anyOf"]
        assert "直近の期間" in time_range["description"]

    @pytest.mark.parametrize("args, used", [
        ({}, None), ({"time_range": None}, None), ({"time_range": "week"}, "week"),
        # 知らない値でも断らない。断ると、LLM が呼び直すまでの数秒、配信が黙る。
        ({"time_range": "yesterday"}, None), ({"time_range": ""}, None),
    ])
    def test_the_range_reaches_the_search(self, search, args, used):
        tool, calls = search

        assert tool.invoke({"query": "新しいモデル", **args}) == "検索の結果"
        assert calls == [("新しいモデル", {"time_range": used})]


class TestAskCharacterToolTargets:
    """ask_character_tool の説明にある「聞ける相手」の一覧が、キャラの登録から作られること。

    WHY: 一覧が説明文に書き込まれていたときは、後から登録したアルカが載らず、「アルカさんにも聞いてみて」と
    頼んでも別のキャラに聞いていた。
    """

    @pytest.fixture
    def register(self, monkeypatch):
        """キャラの登録を、並びを決めたテスト用のものに差し替える関数を返す。

        WHY 本物の登録を使わない: 登録するキャラは branch によって違う (公開の main にアルカは居ない)。
        """
        from lab_lounge.characters import CharacterConfig

        def _register(*slugs: str) -> None:
            monkeypatch.setattr("lab_lounge.characters.CHARACTER_REGISTRY", {
                slug: CharacterConfig(
                    slug=slug, display_name=slug, wake_word=None,
                    tts_provider="voicevox", tts_voice="0", system_prompt_file=f"system_{slug}.txt",
                    speaks=slug != "ruka",
                )
                for slug in slugs
            })

        return _register

    @staticmethod
    def _description(speaker: str | None) -> str:
        """話し手 speaker の Agent に渡る、協働の道具の説明文を返す。"""
        from lab_lounge.graph import _load_mcp_tools

        tools = _load_mcp_tools(character_slug=speaker)
        return next(tool.description for tool in tools if tool.name == "ask_character_tool")

    @pytest.mark.parametrize(("speaker", "targets"), [
        ("mimi", "chisame/sakura/octamaid/aruka"),
        ("chisame", "mimi/sakura/octamaid/aruka"),
        ("sakura", "mimi/chisame/octamaid/aruka"),
        ("octamaid", "mimi/chisame/sakura/aruka"),
        ("aruka", "mimi/chisame/sakura/octamaid"),
        (None, "mimi/chisame/sakura/octamaid/aruka"),
    ])
    def test_targets_are_the_speaking_characters_except_the_speaker(self, register, speaker, targets):
        """アルカは入り、声で話さない ruka と話し手自身は入らない。並びは登録の順。"""
        register("mimi", "chisame", "sakura", "octamaid", "ruka", "aruka")
        assert f"相手の識別子 ({targets})" in self._description(speaker)

    def test_unregistered_character_is_not_offered(self, register):
        """アルカを登録していない環境 (公開の main) では、居ない相手を案内しない。"""
        register("mimi", "chisame", "sakura", "octamaid", "ruka")
        description = self._description("mimi")
        assert "相手の識別子 (chisame/sakura/octamaid)" in description
        assert "aruka" not in description

    def test_the_rest_of_the_description_is_unchanged(self, register):
        """一覧のほかの文 (使いどころ、自分には聞かないこと、回数の上限) は、そのまま LLM に届く。"""
        register("mimi", "chisame", "sakura", "octamaid", "ruka", "aruka")
        assert self._description("mimi") == (
            "他のAITuberキャラクターに質問する。自分の専門外の質問や、別の視点が欲しい場合に使用する。"
            "character_slug は相手の識別子 (chisame/sakura/octamaid/aruka)。"
            "自分自身には質問しないこと。1 応答で最大 2 回まで。"
        )


# ─── 失敗のときの定型句 (_generation_node / _tts_node) ─────────────────


def _write_wav(path, *, seconds: float = 0.3, rate: int = 24000) -> None:
    import wave

    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(b"\x00\x00" * int(rate * seconds))


class TestDegradedTurn:
    """LLM や TTS が失敗したターンで、本文の代わりに定型句を話す (無音でターンを消さない)。

    定型句は data/filler_phrases/<slug>.txt の [degraded] の節。WAV はテストの中の置き場所に作る。
    """

    @pytest.fixture()
    def published(self):
        events = []

        def record(event):
            events.append(event)
            return "1-0"

        with patch("lab_lounge.pipeline.publish", side_effect=record), patch("lab_lounge.bus.publish", side_effect=record):
            yield events

    @pytest.fixture()
    def cache_dir(self, tmp_path, monkeypatch):
        """mimi の定型句 3 つの WAV を置いたキャッシュ。"""
        monkeypatch.setattr("lab_lounge.filler._FILLER_CACHE_DIR", tmp_path / "cache")
        for idx in range(3):
            _write_wav(tmp_path / "cache" / "mimi" / f"degraded_{idx:02d}.wav")
        return tmp_path / "cache"

    @staticmethod
    def _state(tmp_path, **overrides):
        from lab_lounge.graph import PipelineGraphState

        state = PipelineGraphState(
            text="テスト入力",
            common=dict(stream_id="s1", session_id="ss1", trace_id="t1"),
            speaker_hint="mimi", utterance_meta=None,
            use_real_llm=True, llm_provider="openai", llm_model="gpt-5.5",
            enable_rag=False, rag_top_k=3, kb_path="./data/index",
            use_real_tts=False, tts_provider="irodori_vd", tts_voice="mimi", tts_speaker="mimi",
            tts_output_dir=str(tmp_path / "audio"),
            system_prompt=None, stream_context=None,
            on_tts_chunk_ready=None, on_pose_ready=lambda *_: None,
            suppress_bubble_answering=False, disable_tools=None, status_manager=None,
            character_slug="mimi", rag_context=None, rag_used=False, retrieved_doc_ids=[],
            retrieval_latency_ms=0, answer_mode="fallback", llm_text="", llm_meta={}, tts_meta={},
            degraded=None,
            events=[{"event_id": "11111111-2222-4333-8444-555555555555", "type": "utterance.final"}],
        )
        state.update(overrides)
        return state

    @staticmethod
    def _mimi_lines():
        from lab_lounge.filler import load_filler_phrases

        return [p.text for p in load_filler_phrases("mimi").degraded]

    def _generate(self, tmp_path, result: LLMResult):
        from lab_lounge.graph import _generation_node

        with patch("lab_lounge.graph.run_graph", return_value=result):
            return _generation_node(self._state(tmp_path))

    def test_given_up_result_becomes_a_degraded_line(self, tmp_path, cache_dir, published):
        """run_graph が諦めた結果 (degraded あり) は、定型句の文面で llm.final を出す (answer_mode=degraded)。"""
        given_up = LLMResult("", "gpt-5.5", 0, 0, 10, "error", degraded="agent_fallback")

        update = self._generate(tmp_path, given_up)

        assert update["llm_text"] in self._mimi_lines()
        assert update["degraded"]["kind"] == "agent_fallback"
        assert update["degraded"]["audio"].endswith(".wav")
        (llm_final,) = [e for e in published if e["type"] == "llm.final"]
        assert llm_final["payload"]["text"] == update["llm_text"]
        assert llm_final["payload"]["answer_mode"] == "degraded"
        assert update["answer_mode"] == "degraded"

    @pytest.mark.parametrize("text", ["", '{"response": "", "pose": "neutral"}', '{"response": "切れた', "None"])
    def test_unspeakable_text_becomes_a_degraded_line(self, tmp_path, cache_dir, published, text):
        """話す本文が読み上げられない (空、空の response、JSON の断片、None) ときも定型句にし、empty_response に数える。"""
        from lab_lounge import degradation

        update = self._generate(tmp_path, LLMResult(text, "gpt-5.5", 1, 1, 10, "stop"))

        assert update["llm_text"] in self._mimi_lines()
        assert update["degraded"]["kind"] == "empty_response"
        assert degradation.snapshot()["empty_response"]["model"] == "gpt-5.5"

    def test_normal_text_is_unchanged(self, tmp_path, cache_dir, published):
        """普段のターンの llm.final は今までどおり (answer_mode は既定の値、本文はそのまま)。"""
        text = '{"response": "ごきげんよう", "speed": 100, "pose": "neutral"}'

        update = self._generate(tmp_path, LLMResult(text, "gpt-5.5", 1, 1, 10, "stop"))

        assert update["llm_text"] == text
        assert update["degraded"] is None
        assert "answer_mode" not in update
        (llm_final,) = [e for e in published if e["type"] == "llm.final"]
        assert llm_final["payload"]["answer_mode"] == "fallback"

    def test_character_without_lines_continues_silently(self, tmp_path, published):
        """[degraded] の節が無いキャラは、文面が空のまま続ける (音なし。ログと帯だけ)。

        WHY 定型句の置き場を空のフォルダへ向ける: 実在のキャラはどれも [degraded] を持つ (aruka と ruka も足した)
        ので、節の無いキャラの形をここで作って確かめる。
        """
        from lab_lounge.graph import _generation_node

        state = self._state(tmp_path, character_slug="aruka", speaker_hint="aruka")
        with patch("lab_lounge.filler._FILLER_PHRASES_DIR", tmp_path / "no_phrases"), \
                patch("lab_lounge.graph.run_graph", return_value=LLMResult("", "m", 0, 0, 1, "error", degraded="agent_fallback")):
            update = _generation_node(state)

        assert update["llm_text"] == ""
        assert update["degraded"] == {"kind": "agent_fallback", "text": "", "emotion": None, "audio": None}

    def _tts(self, tmp_path, **overrides):
        from lab_lounge.graph import _tts_node

        state = self._state(tmp_path, use_real_tts=True, **overrides)
        state["events"] = state["events"] + [{"event_id": "22222222-2222-4333-8444-555555555555", "type": "llm.final"}]
        return _tts_node(state)

    def test_degraded_line_is_played_from_the_cache_without_synthesis(self, tmp_path, cache_dir, published):
        """定型句は合成せずに、キャッシュの WAV の写しを再生キューへ渡す。tts.done の text は定型句の文面。"""
        line = self._mimi_lines()[1]
        degraded = {"kind": "agent_fallback", "text": line, "emotion": {"happy": 40},
                    "audio": str(cache_dir / "mimi" / "degraded_01.wav")}
        chunks = []

        with patch("lab_lounge.tts.synthesize") as synthesize:
            update = self._tts(
                tmp_path, llm_text=line, degraded=degraded,
                on_tts_chunk_ready=lambda url, text, is_last, character: chunks.append((url, text, is_last, character)),
            )

        synthesize.assert_not_called()
        ((url, text, is_last, character),) = chunks
        assert (text, is_last, character) == (line, True, "mimi")
        assert "degraded_mimi_" in url and str(cache_dir) not in url
        assert update["events"][0]["payload"]["text"] == line
        assert update["tts_meta"]["audio_url"] == url

    def test_synthesis_failure_plays_the_cached_line(self, tmp_path, cache_dir, published, caplog):
        """声の道の判定が無い失敗なら、定型句の WAV を合成せずに鳴らす (ターンを落とさない)。

        判定は合成の入口 (tts.synthesize) が例外に載せる。ここでは入口そのものを差し替えるので、判定が無い形になる。
        判定がある失敗 (irodori と VOICEVOX) は、定型句を鳴らさずに知らせる (test_lost_voice.py が見る)。
        mimi は見張る声なので、tts_error には数えない。
        """
        from lab_lounge import degradation

        chunks = []
        with patch("lab_lounge.tts.synthesize", side_effect=RuntimeError("TTS が止まっている")) as synthesize:
            update = self._tts(
                tmp_path, llm_text='{"response": "ごきげんよう", "pose": "neutral"}',
                on_tts_chunk_ready=lambda *args: chunks.append(args),
            )

        assert synthesize.call_count == 1  # 本文の 1 回だけ。定型句は合成しない
        assert len(chunks) == 1 and chunks[0][1] in self._mimi_lines()
        assert update["events"][0]["payload"]["text"] == chunks[0][1]
        assert synthesize.call_args.kwargs["kind"] == "main"
        assert "tts_error" not in degradation.snapshot()
        assert any(r.getMessage().startswith("TTS 合成失敗 [character=mimi") for r in caplog.records)

    def test_synthesis_failure_without_wav_is_silent(self, tmp_path, published, monkeypatch):
        """WAV も無ければ音なしで続ける (tts.done は空の文面と空の audio_url)。"""
        monkeypatch.setattr("lab_lounge.filler._FILLER_CACHE_DIR", tmp_path / "empty-cache")
        chunks = []
        with patch("lab_lounge.tts.synthesize", side_effect=RuntimeError("TTS が止まっている")):
            update = self._tts(tmp_path, llm_text="こんにちは", on_tts_chunk_ready=lambda *args: chunks.append(args))

        assert chunks == []
        payload = update["events"][0]["payload"]
        assert (payload["text"], payload["audio_url"], payload["duration_ms"]) == ("", "", 0)

    def test_parser_error_is_treated_as_a_synthesis_failure(self, tmp_path, cache_dir, published):
        """parser が (想定外の理由で) 例外を出しても、合成の失敗と同じく定型句へ (ターンを落とさない)。

        speed や emotion の読めない値は parser が捨てるので、もう例外にならない。例外の道そのものは、
        parser を差し替えて確かめる。
        """
        from lab_lounge import degradation

        with patch("lab_lounge.tts.synthesize") as synthesize, \
             patch("lab_lounge.tts._parse_voicepeak_json", side_effect=ValueError("parser が壊れた")):
            update = self._tts(tmp_path, llm_text='{"response": "こんにちは"}')

        synthesize.assert_not_called()
        assert update["events"][0]["payload"]["text"] in self._mimi_lines()
        # 合成まで来ていないので、声の道の失敗ではない。帯は、本番では _generation_node が同じ文字列を読めずに
        # 出す empty_response だけになる (見張る声は tts_error に数えない)
        assert degradation.snapshot() == {}

    def test_unreadable_speed_does_not_stop_the_synthesis(self, tmp_path, published):
        """speed が数でない JSON でも、本文は合成まで届く (定型句にならず、tts_error も数えない)。"""
        from lab_lounge import degradation

        result = MagicMock(audio_url="file:///T:/a.wav", chunk_audio_urls=[], duration_ms=100, voice="v",
                           format="wav", sample_rate=24000, speaker="mimi")
        text = '{"response": "こんにちは", "speed": "fast"}'
        with patch("lab_lounge.tts.synthesize", return_value=result) as synthesize:
            update = self._tts(tmp_path, llm_text=text)

        synthesize.assert_called_once()
        assert synthesize.call_args.args[0] == text
        assert update["events"][0]["payload"]["text"] == text
        assert "tts_error" not in degradation.snapshot()

    def test_a_watched_voice_does_not_recover_tts_error(self, tmp_path, published):
        """tts_error は見張らない声だけの帯。mimi (irodori) の声が作れても、VOICEPEAK などの不調の帯を消さない。"""
        from lab_lounge import degradation

        degradation.record_failure("tts_error", model="voicepeak")
        result = MagicMock(audio_url="file:///T:/a.wav", chunk_audio_urls=[], duration_ms=100, voice="v",
                           format="wav", sample_rate=24000, speaker="mimi")
        with patch("lab_lounge.tts.synthesize", return_value=result):
            self._tts(tmp_path, llm_text="こんにちは")

        assert degradation.snapshot()["tts_error"]["count"] == 1
