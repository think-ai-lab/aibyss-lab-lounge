"""
test_graph_agent.py — Agent 化した graph のテスト
"""

import os
from unittest.mock import MagicMock, patch

import pytest

from lab_lounge.graph import (
    _is_tools_enabled,
    run_graph,
)
from lab_lounge.llm import LLMResult


class TestToolsEnabled:
    """ツールモードの有効/無効テスト。"""

    def test_default_disabled(self):
        assert _is_tools_enabled() is False

    def test_enabled_by_env(self, monkeypatch):
        monkeypatch.setenv("L2_ENABLE_TOOLS", "true")
        assert _is_tools_enabled() is True

    def test_disabled_by_env(self, monkeypatch):
        monkeypatch.setenv("L2_ENABLE_TOOLS", "false")
        assert _is_tools_enabled() is False


class TestRunGraphSimpleMode:
    """従来互換の単一ノードモード（ツール無効）。"""

    def test_simple_mode_returns_llm_result(self, monkeypatch):
        """ツール無効時は従来の単一ノード構成で動作する。"""
        mock_result = LLMResult(
            text="テスト応答",
            model="test-model",
            input_tokens=10,
            output_tokens=20,
            latency_ms=100,
            finish_reason="stop",
        )

        with patch("lab_lounge.graph.call_llm", return_value=mock_result):
            result = run_graph(
                "テスト入力",
                model="test-model",
                provider="openai",
            )

        assert result.text == "テスト応答"
        assert result.model == "test-model"

    def test_simple_mode_passes_system_prompt(self, monkeypatch):
        """システムプロンプトが LLM に渡される。"""
        mock_result = LLMResult(
            text="応答",
            model="m",
            input_tokens=0,
            output_tokens=0,
            latency_ms=0,
            finish_reason="stop",
        )

        with patch("lab_lounge.graph.call_llm", return_value=mock_result) as mock_llm:
            run_graph(
                "入力",
                model="m",
                provider="openai",
                system_prompt="テストプロンプト",
            )

        call_kwargs = mock_llm.call_args
        assert call_kwargs.kwargs.get("system_prompt") == "テストプロンプト"


class TestRunGraphAgentMode:
    """Agent モード（ツール有効）。"""

    def test_agent_mode_with_no_tools_falls_back(self, monkeypatch):
        """ツール読み込み失敗時は単一ノードにフォールバック。"""
        monkeypatch.setenv("L2_ENABLE_TOOLS", "true")

        mock_result = LLMResult(
            text="フォールバック応答",
            model="test",
            input_tokens=0,
            output_tokens=0,
            latency_ms=0,
            finish_reason="stop",
        )

        with patch("lab_lounge.graph._load_mcp_tools", return_value=[]), \
             patch("lab_lounge.graph.call_llm", return_value=mock_result):
            result = run_graph(
                "テスト",
                model="test",
                provider="openai",
            )

        assert result.text == "フォールバック応答"


# ═══════════════════════════════════════════════════════════════════
# Sprint Axis D Block 3: tool_routing ガイダンス + BubbleToolCallbackHandler
# ═══════════════════════════════════════════════════════════════════
#
# TD-2 の context wrapper テストは削除。Agent 化により RAG context は
# LLM が自分で retrieve_memory ツールを呼んで取得するため、事前注入が不要に。
# 代わりに tool_routing ガイダンスの存在と BubbleToolCallbackHandler の
# 動作を検証する。


class TestToolRoutingGuidance:
    """Skills 定義ファイルベースのガイダンス生成を検証する。

    Sprint Axis D Block 4: _TOOL_ROUTING_GUIDANCE ハードコードを
    skills/common/tool_routing.md に移行。
    """

    def test_skills_contain_retrieve_memory(self):
        """Skills プロンプトに retrieve_memory ガイダンスが含まれる。"""
        from lab_lounge.skill_loader import build_skills_prompt
        result = build_skills_prompt("mimi")
        assert "retrieve_memory" in result
        assert "web_search" in result

    def test_skills_encourage_retrieve_memory_when_unsure(self):
        """「迷ったら retrieve_memory」の指示が Skills に含まれる。"""
        from lab_lounge.skill_loader import build_skills_prompt
        result = build_skills_prompt("mimi")
        assert "迷った" in result


class TestBubbleToolCallbackHandler:
    """BubbleToolCallbackHandler のツール呼び出し時 bubble 発行を検証する。"""

    def test_retrieve_memory_publishes_searching_bubble(self):
        """retrieve_memory_tool → bubble(searching) が発行される。"""
        from lab_lounge.graph import BubbleToolCallbackHandler

        published: list[dict] = []

        handler = BubbleToolCallbackHandler("mimi", {
            "stream_id": "s1", "session_id": "ss1", "trace_id": "t1",
        })

        with patch("lab_lounge.bus.publish", side_effect=lambda e: published.append(e)):
            handler.on_tool_start({"name": "retrieve_memory_tool"}, "test query")

        assert len(published) == 1
        assert published[0]["payload"]["step"] == "searching"
        assert published[0]["payload"]["character"] == "mimi"

    def test_web_search_publishes_searching_bubble(self):
        """web_search_tool → bubble(searching) が発行される (text は web_search キー)。"""
        from lab_lounge.graph import BubbleToolCallbackHandler

        published: list[dict] = []

        handler = BubbleToolCallbackHandler("chisame", {
            "stream_id": "s1", "session_id": "ss1", "trace_id": "t1",
        })

        with patch("lab_lounge.bus.publish", side_effect=lambda e: published.append(e)):
            handler.on_tool_start({"name": "web_search_tool"}, "test query")

        assert len(published) == 1
        assert published[0]["payload"]["step"] == "searching"

    def test_unknown_tool_does_not_publish(self):
        """未知のツール名では bubble を発行しない。"""
        from lab_lounge.graph import BubbleToolCallbackHandler

        published: list[dict] = []

        handler = BubbleToolCallbackHandler("mimi", {
            "stream_id": "s1", "session_id": "ss1", "trace_id": "t1",
        })

        with patch("lab_lounge.bus.publish", side_effect=lambda e: published.append(e)):
            handler.on_tool_start({"name": "unknown_tool"}, "test")

        assert len(published) == 0

    # ─── Phase 0.5-B-α: status_manager 連携テスト ─────────────

    def test_on_tool_start_sets_tool_calling(self):
        """on_tool_start で status_manager に TOOL_CALLING が反映される。"""
        from lab_lounge.character_status import CharacterStatus, CharacterStatusManager
        from lab_lounge.graph import BubbleToolCallbackHandler

        manager = CharacterStatusManager()
        handler = BubbleToolCallbackHandler(
            "mimi",
            {"stream_id": "s1", "session_id": "ss1", "trace_id": "t1"},
            status_manager=manager,
        )

        with patch("lab_lounge.bus.publish", side_effect=lambda e: None):
            handler.on_tool_start({"name": "retrieve_memory_tool"}, "test")

        assert manager.get_status("mimi") == CharacterStatus.TOOL_CALLING

    def test_on_tool_end_is_no_op(self):
        """on_tool_end は status を変化させない (Phase 0.5-B-α follow-up)。

        commit 5 では TOOL_CALLING → THINKING を反映していたが、LangChain Agent
        が web_search 完了後に hang する症状 (実走 TAKE 1/2) を観察したため、本実装
        を no-op に戻した (= commit 5 partial revert)。TOOL_CALLING 状態は次の chunk
        投入で TALKING に上書きされるため、HUD dashboard の表示は連続して動作する。
        """
        from lab_lounge.character_status import CharacterStatus, CharacterStatusManager
        from lab_lounge.graph import BubbleToolCallbackHandler

        manager = CharacterStatusManager()
        manager.set_status("mimi", CharacterStatus.TOOL_CALLING)

        handler = BubbleToolCallbackHandler(
            "mimi",
            {"stream_id": "s1", "session_id": "ss1", "trace_id": "t1"},
            status_manager=manager,
        )
        # LangChain は引数構造が揺れるため *args/**kwargs を受ける設計。引数なしで呼べる
        handler.on_tool_end()

        # status は TOOL_CALLING のまま (= no-op、第 1 chunk 投入で TALKING に上書き)
        assert manager.get_status("mimi") == CharacterStatus.TOOL_CALLING

    def test_unknown_tool_no_status_change(self):
        """TOOL_MESSAGE_KEY に無いツールでは status 変化なし (= bubble.update と同様の判定)。"""
        from lab_lounge.character_status import CharacterStatus, CharacterStatusManager
        from lab_lounge.graph import BubbleToolCallbackHandler

        manager = CharacterStatusManager()
        manager.set_status("mimi", CharacterStatus.THINKING)

        handler = BubbleToolCallbackHandler(
            "mimi",
            {"stream_id": "s1", "session_id": "ss1", "trace_id": "t1"},
            status_manager=manager,
        )

        with patch("lab_lounge.bus.publish", side_effect=lambda e: None):
            handler.on_tool_start({"name": "unknown_tool"}, "test")

        # status は THINKING のまま (= TOOL_CALLING に変化しない)
        assert manager.get_status("mimi") == CharacterStatus.THINKING

    def test_status_manager_none_no_op(self):
        """status_manager=None で例外なく動く (= 既存呼出経路の互換性確認)。"""
        from lab_lounge.graph import BubbleToolCallbackHandler

        handler = BubbleToolCallbackHandler(
            "mimi",
            {"stream_id": "s1", "session_id": "ss1", "trace_id": "t1"},
        )  # status_manager=None (default)

        with patch("lab_lounge.bus.publish", side_effect=lambda e: None):
            handler.on_tool_start({"name": "retrieve_memory_tool"}, "test")
            handler.on_tool_end()
        # 例外なく完了


class TestAskCharacterToolRegistration:
    """ask_character ツール登録を検証する (Phase 3)。"""

    def test_ask_character_registered(self):
        """ask_character_tool がツールリストに含まれる。"""
        from lab_lounge.graph import _load_mcp_tools
        tools = _load_mcp_tools()
        tool_names = {t.name for t in tools}
        assert "ask_character_tool" in tool_names

    def test_bubble_handler_has_ask_character(self):
        """BubbleToolCallbackHandler に ask_character のマッピングがある。"""
        from lab_lounge.graph import BubbleToolCallbackHandler
        assert "ask_character_tool" in BubbleToolCallbackHandler.TOOL_MESSAGE_KEY


class TestRetrieveMemoryToolRegistration:
    """L2_ENABLE_RAG による retrieve_memory ツール登録の制御を検証する。"""

    def test_rag_enabled_registers_retrieve_memory(self, monkeypatch):
        """L2_ENABLE_RAG=true で retrieve_memory_tool が登録される。"""
        monkeypatch.setenv("L2_ENABLE_RAG", "true")
        from lab_lounge.graph import _is_rag_enabled
        assert _is_rag_enabled() is True

    def test_rag_disabled_does_not_register(self, monkeypatch):
        """L2_ENABLE_RAG=false で retrieve_memory は登録されない。"""
        monkeypatch.setenv("L2_ENABLE_RAG", "false")
        from lab_lounge.graph import _is_rag_enabled
        assert _is_rag_enabled() is False

    def test_rag_default_is_disabled(self, monkeypatch):
        """L2_ENABLE_RAG 未設定ではデフォルト false。"""
        monkeypatch.delenv("L2_ENABLE_RAG", raising=False)
        from lab_lounge.graph import _is_rag_enabled
        assert _is_rag_enabled() is False


class TestGetCharacterResponseSchema:
    """Phase 0.5-A フェーズ 8: キャラ別 Pydantic スキーマ動的生成。

    create_agent の response_format に渡すことで、LLM が strict JSON のみを
    返すようにする。VOICEPEAK CLI の引数破壊バグの根本対策。
    """

    def test_irodori_characters_schema_pose_only(self):
        """irodori 化したキャラ (mimi/chisame/sakura) は emotion 軸オフ → pose-only スキーマ。

        途中で話し方を替える欄 (changes) は、設定文に書き方があるちさめだけが、さらに持つ。
        """
        from lab_lounge.graph import _get_character_response_schema
        for slug, cls, extra in (("mimi", "MimiResponse", set()), ("chisame", "ChisameResponse", {"changes"}),
                                 ("sakura", "SakuraResponse", set())):
            schema = _get_character_response_schema(slug)
            assert schema.__name__ == cls
            assert set(schema.model_fields.keys()) == {"response", "speed", "pose"} | extra
            assert "emotion" not in schema.model_fields

    def test_emotion_character_schema_has_emotion_field(self, monkeypatch):
        """voicepeak_emotion_keys を持つキャラは emotion フィールド付きスキーマ (機構は温存)。"""
        from lab_lounge import characters
        from lab_lounge.characters import CharacterConfig
        from lab_lounge.graph import _get_character_response_schema
        fake = CharacterConfig(
            slug="vptest", display_name="VP", wake_word=None,
            tts_provider="voicepeak", tts_voice="X", system_prompt_file="system_mimi.txt",
            voicepeak_emotion_keys=("happy", "angry"),
        )
        monkeypatch.setattr(characters, "get_character", lambda s: fake)
        schema = _get_character_response_schema("vptest")
        assert "emotion" in schema.model_fields
        assert set(schema.model_fields["emotion"].annotation.model_fields.keys()) == {"happy", "angry"}

    def test_octamaid_schema_has_no_emotion(self):
        """octamaid (voicepeak_emotion_keys 空) は emotion フィールド無し。"""
        from lab_lounge.graph import _get_character_response_schema
        schema = _get_character_response_schema("octamaid")
        assert schema.__name__ == "OctamaidResponse"
        assert "emotion" not in schema.model_fields

    @pytest.mark.parametrize("prompt, fields", [
        ('出力は次の形。"pose" : "<neutral|happy>"', {"response", "speed", "pose"}),
        ("立ち絵には触れない設定文", {"response", "speed"}),
    ], ids=["listed", "not-listed"])
    def test_pose_is_asked_only_when_the_persona_lists_them(self, monkeypatch, prompt, fields):
        """設定文に立ち絵の一覧が無いキャラには、立ち絵の名前を書かせない (一覧に無い名前を作るため)。"""
        from lab_lounge import characters
        from lab_lounge.graph import _get_character_response_schema
        monkeypatch.setattr(characters, "load_system_prompt", lambda config: prompt)
        schema = _get_character_response_schema.__wrapped__("octamaid")  # 覚えてある型を使わない
        assert set(schema.model_fields) == fields

    def test_every_pose_in_a_persona_can_be_answered(self):
        """実際の設定文でも、立ち絵の一覧があるキャラだけが、立ち絵の名前を答える。"""
        from lab_lounge.characters import CHARACTER_REGISTRY, load_system_prompt
        from lab_lounge.graph import _get_character_response_schema
        for slug, config in CHARACTER_REGISTRY.items():
            listed = '"pose"' in load_system_prompt(config)
            assert ("pose" in _get_character_response_schema(slug).model_fields) == listed, slug

    def test_ruka_schema_has_no_emotion(self):
        """ruka も emotion 無し (voicepeak_emotion_keys 空)。"""
        from lab_lounge.graph import _get_character_response_schema
        schema = _get_character_response_schema("ruka")
        assert "emotion" not in schema.model_fields

    def test_unknown_slug_returns_generic_schema(self):
        """未登録 slug は GenericResponse でフォールバック (KeyError 吸収)。"""
        from lab_lounge.graph import _get_character_response_schema
        schema = _get_character_response_schema("nonexistent")
        assert schema.__name__ == "GenericResponse"
        assert set(schema.model_fields.keys()) == {"response", "speed", "pose"}

    def test_caches_same_class_for_same_slug(self):
        """@lru_cache で同一 slug は同一クラスを返す (LangChain schema 同一性)。"""
        from lab_lounge.graph import _get_character_response_schema
        s1 = _get_character_response_schema("mimi")
        s2 = _get_character_response_schema("mimi")
        assert s1 is s2

    def test_out_of_range_numbers_are_accepted_and_ranges_stay_in_the_schema(self, monkeypatch):
        """範囲の外の speed や感情でも型は断らず、範囲はモデルへ送る JSON Schema に残る。

        WHY: 型が断ると、本文が正しくても答えを作り直して 1 往復ぶん待つ。外れた値は受け取った後に直す。
        """
        from lab_lounge import characters
        from lab_lounge.characters import CharacterConfig
        from lab_lounge.graph import _get_character_response_schema

        def schema_range(prop):
            return prop["minimum"], prop["maximum"]

        for slug in ("mimi", "octamaid", "nonexistent"):
            schema = _get_character_response_schema(slug)
            assert schema(response="test", speed=500).speed == 500
            assert schema(response="test", speed=1).speed == 1
            assert schema_range(schema.model_json_schema()["properties"]["speed"]) == (50, 200)

        fake = CharacterConfig(
            slug="vprange", display_name="VP", wake_word=None,
            tts_provider="voicepeak", tts_voice="X", system_prompt_file="system_mimi.txt",
            voicepeak_emotion_keys=("happy",),
        )
        monkeypatch.setattr(characters, "get_character", lambda s: fake)
        schema = _get_character_response_schema("vprange")
        answer = schema(response="test", emotion={"happy": 250}, speed=500)
        assert (answer.emotion.happy, answer.speed) == (250, 500)
        json_schema = schema.model_json_schema()
        assert schema_range(json_schema["properties"]["speed"]) == (50, 200)
        assert schema_range(json_schema["$defs"]["VprangeEmotion"]["properties"]["happy"]) == (0, 100)


class TestRunAgentStructuredResponse:
    """Phase 0.5-A フェーズ 8: _run_agent の structured_response 経路検証。

    create_agent (新 API) で response_format=Pydantic を有効化した場合、
    state['structured_response'] に Pydantic instance が入る。これを優先的に
    取得して LLMResult.text に JSON 文字列化することで、既存パイプライン
    (_tts_node の _parse_voicepeak_json) と互換性を維持する。
    """

    def test_structured_response_is_used_as_text(self):
        """state['structured_response'] が Pydantic ならそれを JSON 文字列化して text に。"""
        from lab_lounge.graph import _run_agent, _get_character_response_schema

        Schema = _get_character_response_schema("mimi")
        structured_instance = Schema(
            response="わたくしの見解ですわ",
            speed=100,
            pose="happy",
        )
        # Mock agent: invoke が structured_response 含む dict を返す
        mock_msg = MagicMock()
        mock_msg.type = "ai"
        mock_msg.content = "(無視される)"
        mock_msg.usage_metadata = {"input_tokens": 100, "output_tokens": 50}

        mock_agent = MagicMock()
        mock_agent.invoke.return_value = {
            "messages": [mock_msg],
            "structured_response": structured_instance,
        }

        result = _run_agent(mock_agent, "テスト", "mimi-model")

        # text が JSON 文字列化されている
        assert "わたくしの見解ですわ" in result.text
        assert '"response":' in result.text
        assert '"pose":' in result.text
        # token usage は messages から取得
        assert result.input_tokens == 100
        assert result.output_tokens == 50

    def test_falls_back_to_messages_when_no_structured(self):
        """structured_response 無しなら messages の最後の AI メッセージを使う (旧経路互換)。"""
        from lab_lounge.graph import _run_agent

        mock_msg = MagicMock()
        mock_msg.type = "ai"
        mock_msg.content = "メッセージから取得"
        mock_msg.usage_metadata = {}

        mock_agent = MagicMock()
        mock_agent.invoke.return_value = {
            "messages": [mock_msg],
            # structured_response キー無し
        }

        result = _run_agent(mock_agent, "テスト", "mimi-model")

        assert result.text == "メッセージから取得"

    def test_falls_back_when_structured_serialize_fails(self):
        """structured_response があっても model_dump_json が失敗したらフォールバック。"""
        from lab_lounge.graph import _run_agent

        # model_dump_json も model_dump も無いオブジェクト
        broken_structured = MagicMock(spec=[])  # 属性なし

        mock_msg = MagicMock()
        mock_msg.type = "ai"
        mock_msg.content = "フォールバック値"
        mock_msg.usage_metadata = {}

        mock_agent = MagicMock()
        mock_agent.invoke.return_value = {
            "messages": [mock_msg],
            "structured_response": broken_structured,
        }

        result = _run_agent(mock_agent, "テスト", "mimi-model")

        # フォールバック先 (messages の最後の AI) が使われる
        assert result.text == "フォールバック値"


class TestBuildAgentGraphWithStructuredOutput:
    """Phase 0.5-A フェーズ 8: _build_agent_graph が response_format を渡す。"""

    def test_passes_response_format_when_character_slug_set(self, monkeypatch):
        """character_slug 指定時に、Pydantic スキーマが、渡し方 (道具として渡す ToolStrategy) を決めた形で渡される。"""
        from langchain.agents.structured_output import ToolStrategy

        from lab_lounge import graph as graph_mod

        # _load_mcp_tools が空でない tool list を返すよう mock
        mock_tool = MagicMock()
        mock_tool.name = "fake_tool"
        # ログ強化 L-2 で _load_mcp_tools(character_slug=...) のシグネチャに変わったため
        # **kwargs を受け取れるようにする (mock の引数互換維持)
        monkeypatch.setattr(graph_mod, "_load_mcp_tools", lambda **_kw: [mock_tool])

        # _get_llm_for_agent も mock (実 LLM 呼出を避ける)
        mock_llm = MagicMock()
        monkeypatch.setattr(graph_mod, "_get_llm_for_agent", lambda *a: mock_llm)

        # langchain.agents.create_agent を spy
        captured_kwargs = {}

        def spy_create_agent(**kwargs):
            captured_kwargs.update(kwargs)
            return MagicMock(name="agent")

        with patch("langchain.agents.create_agent", spy_create_agent):
            graph_mod._build_agent_graph(
                provider="anthropic",
                model="claude-test",
                system_prompt="prompt",
                character_slug="mimi",
            )

        # response_format に Pydantic スキーマが渡されている
        response_format = captured_kwargs["response_format"]
        assert isinstance(response_format, ToolStrategy)
        assert response_format.schema.__name__ == "MimiResponse"
        # LLM は、道具を bind せずに渡す (create_agent が自分で bind する)
        assert captured_kwargs["model"] is mock_llm
        mock_llm.bind_tools.assert_not_called()
        # system_prompt も渡される (旧 prompt= からのリネーム)
        assert "system_prompt" in captured_kwargs
        # tools も渡される
        assert "tools" in captured_kwargs
        assert captured_kwargs["tools"] == [mock_tool]

    @pytest.mark.parametrize("model,as_tool", [
        ("gemini-2.5-flash-lite", True), ("models/gemini-2.5-flash-lite", True),
        ("gemini-3.1-flash-lite", False), ("models/gemini-3.1-pro-preview", False), ("gemini-4-neon", False),
    ])
    def test_old_gemini_gets_the_schema_as_a_tool(self, monkeypatch, model, as_tool):
        """Gemini 3 より前は、道具と API の構造化出力を一緒に使えない。送ると断られ、道具なしの答えに落ち続ける。"""
        from langchain.agents.structured_output import ProviderStrategy, ToolStrategy

        from lab_lounge import graph as graph_mod

        monkeypatch.setattr(graph_mod, "_load_mcp_tools", lambda **_kw: [MagicMock()])
        monkeypatch.setattr(graph_mod, "_get_llm_for_agent", lambda *a: MagicMock())
        with patch("langchain.agents.create_agent") as create_agent:
            graph_mod._build_agent_graph(provider="google", model=model, character_slug="octamaid")
        response_format = create_agent.call_args.kwargs["response_format"]
        assert type(response_format) is (ToolStrategy if as_tool else ProviderStrategy)

    def test_no_response_format_when_character_slug_none(self, monkeypatch):
        """character_slug=None なら response_format は渡されない (旧経路互換)。"""
        from lab_lounge import graph as graph_mod

        mock_tool = MagicMock()
        mock_tool.name = "fake_tool"
        # ログ強化 L-2 で _load_mcp_tools(character_slug=...) のシグネチャに変わったため
        # **kwargs を受け取れるようにする (mock の引数互換維持)
        monkeypatch.setattr(graph_mod, "_load_mcp_tools", lambda **_kw: [mock_tool])
        mock_llm = MagicMock()
        mock_llm.bind_tools.return_value = mock_llm
        monkeypatch.setattr(graph_mod, "_get_llm_for_agent", lambda *a: mock_llm)

        captured_kwargs = {}

        def spy_create_agent(**kwargs):
            captured_kwargs.update(kwargs)
            return MagicMock()

        with patch("langchain.agents.create_agent", spy_create_agent):
            graph_mod._build_agent_graph(
                provider="anthropic",
                model="claude-test",
                system_prompt="prompt",
                character_slug=None,
            )

        # response_format が渡されない
        assert "response_format" not in captured_kwargs


# ─── Agent の step 数の上限 ─────────────────────────────────────────


class TestRunAgentRecursionLimit:
    """_run_agent は Agent の step 数に上限を置き、超えたら単一ノードのフォールバックへ落ちる。

    create_agent の既定の上限は 9,999 で、応答が構造化出力の検証に落ち続けると、壁時計の打ち切りの後も
    裏のスレッドが API を呼び続けた (preflight の偽サーバで 764 step)。
    """

    @staticmethod
    def _endless_graph(calls: list):
        """毎回モデルを呼び、自分では終わらない本物の LangGraph。呼んだ回数を calls に積む。"""
        from langchain_core.messages import AIMessage
        from langgraph.graph import START, MessagesState, StateGraph

        def call_model(state):
            calls.append(1)
            return {"messages": [AIMessage(content="まだ終わりません")]}

        builder = StateGraph(MessagesState)
        builder.add_node("model", call_model)
        builder.add_edge(START, "model")
        builder.add_edge("model", "model")
        return builder.compile()

    @staticmethod
    def _invoked_config(agent: MagicMock) -> dict:
        """agent.invoke に渡った config を返す (壁時計のガードが別スレッドで invoke(input, config) を呼ぶ)。"""
        return agent.invoke.call_args.args[1]

    @staticmethod
    def _answer() -> dict:
        """読み上げられる本文のある Agent の結果。

        WHY 空の messages にしない: 本文の無い応答は失敗としてフォールバックへ流れる (本物の LLM を呼びに行く)。
        ここで確かめたいのは config だけなので、成功の形にする。
        """
        from langchain_core.messages import AIMessage

        return {"messages": [AIMessage(content="応答")]}

    def test_default_limit_is_25(self):
        from lab_lounge.graph import _run_agent

        agent = MagicMock()
        agent.invoke.return_value = self._answer()
        _run_agent(agent, "テスト", "model-x")
        assert self._invoked_config(agent)["recursion_limit"] == 25

    def test_limit_follows_the_env(self, monkeypatch):
        from lab_lounge.graph import _run_agent

        monkeypatch.setenv("L2_AGENT_RECURSION_LIMIT", "7")
        agent = MagicMock()
        agent.invoke.return_value = self._answer()
        _run_agent(agent, "テスト", "model-x")
        assert self._invoked_config(agent)["recursion_limit"] == 7

    def test_limit_is_set_together_with_the_callbacks(self):
        """bubble のコールバックやメタデータと同じ config に入る (片方が他方を上書きしない)。"""
        from lab_lounge.graph import _run_agent

        agent = MagicMock()
        agent.invoke.return_value = self._answer()
        with patch("lab_lounge.bus.publish"), patch("lab_lounge.pipeline.publish"):
            _run_agent(
                agent, "テスト", "model-x",
                run_metadata={"stream_id": "s"}, character_slug="mimi",
                common={"stream_id": "s", "session_id": "ss", "trace_id": "t"},
            )
        config = self._invoked_config(agent)
        assert config["recursion_limit"] == 25
        assert config["metadata"] == {"stream_id": "s"}
        assert len(config["callbacks"]) == 1

    def test_endless_agent_stops_at_the_limit_and_falls_back(self, monkeypatch):
        """本物の LangGraph を上限まで回す。フォールバックは元のキャラの provider と人格で呼ぶ。"""
        import time

        from lab_lounge.graph import _run_agent

        monkeypatch.setenv("L2_AGENT_RECURSION_LIMIT", "5")
        calls: list = []
        fallback_result = LLMResult(
            text="フォールバックの応答", model="gemini-x", input_tokens=0, output_tokens=0,
            latency_ms=0, finish_reason="stop",
        )
        with patch("lab_lounge.graph.call_llm", return_value=fallback_result) as fallback:
            result = _run_agent(
                self._endless_graph(calls), "テスト", "gemini-x",
                provider="google", system_prompt="PERSONA-FIXTURE",
            )
        assert len(calls) == 5
        assert result.text == "フォールバックの応答"
        kwargs = fallback.call_args.kwargs
        assert (kwargs["provider"], kwargs["model"], kwargs["system_prompt"]) == ("google", "gemini-x", "PERSONA-FIXTURE")
        # 裏のスレッドも止まっている (壁時計の打ち切りと違い、上限では呼び出しが続かない)
        time.sleep(0.2)
        assert len(calls) == 5

    def test_broken_value_falls_back_instead_of_breaking_the_turn(self, monkeypatch):
        """壊れた値は preflight --static が起動前に FAIL にする。起動してしまっても、ターンは単一ノードで続く。"""
        from lab_lounge.graph import _run_agent

        monkeypatch.setenv("L2_AGENT_RECURSION_LIMIT", "abc")
        agent = MagicMock()
        fallback_result = LLMResult(
            text="単一ノードの応答", model="model-x", input_tokens=0, output_tokens=0,
            latency_ms=0, finish_reason="stop",
        )
        with patch("lab_lounge.graph.call_llm", return_value=fallback_result):
            result = _run_agent(agent, "テスト", "model-x")
        assert result.text == "単一ノードの応答"
        agent.invoke.assert_not_called()


def _ai(content="", *, finish=None, stop=None, refusal=None):
    """Agent の最後の AI メッセージ (本物の AIMessage)。"""
    from langchain_core.messages import AIMessage

    meta = {}
    if finish is not None:
        meta["finish_reason"] = finish
    if stop is not None:
        meta["stop_reason"] = stop
    extra = {"refusal": refusal} if refusal is not None else {}
    return AIMessage(content=content, response_metadata=meta, additional_kwargs=extra)


def _agent_returning(*messages, structured=None) -> MagicMock:
    agent = MagicMock()
    result = {"messages": list(messages)}
    if structured is not None:
        result["structured_response"] = structured
    agent.invoke.return_value = result
    return agent


_FALLBACK = LLMResult(
    text="フォールバックの応答", model="model-x", input_tokens=1, output_tokens=1,
    latency_ms=1, finish_reason="stop",
)


class TestRunAgentChecksTheReply:
    """読み上げられない応答は「Agent 実行完了」の行より前に失敗にし、フォールバックへ流す。

    WHY: preflight と probe は「Agent 実行完了」の行を成功として数える。以前は空の応答 (推論で上限を使い切った
    OpenAI の length) を成功として返し、配信のターンが無音になった。
    """

    @pytest.mark.parametrize("message", [
        pytest.param(_ai(""), id="empty"),
        pytest.param(_ai("", finish="length"), id="empty-length"),
        pytest.param(_ai([{"type": "thinking", "thinking": "考え", "signature": "s"}], stop="max_tokens"), id="thinking-only"),
        pytest.param(_ai("途中で切れた答え", finish="length"), id="truncated-text"),
        pytest.param(_ai('{"response": "切れた JSON', finish="stop"), id="json-fragment"),
        pytest.param(_ai('{"response": "", "pose": "neutral"}'), id="empty-response-field"),
        pytest.param(_ai("None"), id="none-text"),
        pytest.param(_ai("エラー: 検索に失敗しました"), id="error-text"),
    ])
    def test_unspeakable_reply_falls_back(self, caplog, message):
        from lab_lounge.graph import _run_agent

        with patch("lab_lounge.graph.call_llm", return_value=_FALLBACK) as fallback:
            result = _run_agent(_agent_returning(message), "テスト", "model-x", character_slug="mimi")

        assert result.text == "フォールバックの応答"
        fallback.assert_called_once()
        lines = [r.getMessage() for r in caplog.records]
        assert any(line.startswith("Agent 実行失敗 [character=mimi]") for line in lines)
        assert not any(line.startswith("Agent 実行完了 ") for line in lines)

    def test_log_tells_where_the_json_breaks(self, caplog):
        """読めなかった JSON は、崩れの種類と位置をログに残す。答えの文は、この行に書かない。"""
        from lab_lounge.graph import _run_agent

        broken = _ai('{"response": "彼は"バ"と言った。", "pose": "neutral"}')
        with patch("lab_lounge.graph.call_llm", return_value=_FALLBACK):
            _run_agent(_agent_returning(broken), "テスト", "model-x", character_slug="chisame")

        line = next(m for r in caplog.records if (m := r.getMessage()).startswith("Agent 実行失敗 [character=chisame]"))
        assert "Expecting ',' delimiter" in line
        assert "彼は" not in line

    def test_raw_newline_in_the_json_is_not_a_failure(self):
        """文字列の中に生の改行があるだけなら、フォールバックへ落とさず、そのまま答えにする。"""
        from lab_lounge.graph import _run_agent

        reply = _ai('{"response": "一つめです。\n二つめです。", "pose": "neutral"}')
        with patch("lab_lounge.graph.call_llm") as fallback:
            result = _run_agent(_agent_returning(reply), "テスト", "model-x", character_slug="chisame")

        fallback.assert_not_called()
        assert "二つめです。" in result.text

    def test_structured_reply_with_tool_call_finish_is_a_success(self):
        """構造化の応答は最後のメッセージの理由が tool_calls でも完全な応答 (llm.final の finish_reason は stop)。"""
        from lab_lounge.graph import _get_character_response_schema, _run_agent

        schema = _get_character_response_schema("mimi")
        agent = _agent_returning(
            _ai("", finish="tool_calls"), structured=schema(response="わたくしですわ", speed=100, pose="neutral"),
        )

        with patch("lab_lounge.graph.call_llm") as fallback:
            result = _run_agent(agent, "テスト", "model-x")

        assert "わたくしですわ" in result.text
        assert result.finish_reason == "stop"
        fallback.assert_not_called()

    @pytest.mark.parametrize("message", [
        pytest.param(_ai([], stop="refusal"), id="anthropic"),
        pytest.param(_ai("", finish="stop", refusal="I can't help with that."), id="openai"),
        pytest.param(_ai("", finish="SAFETY"), id="gemini"),
    ])
    def test_refusal_is_not_retried_in_the_main_turn(self, message):
        from lab_lounge import degradation
        from lab_lounge.graph import _run_agent

        with patch("lab_lounge.graph.call_llm") as fallback:
            result = _run_agent(_agent_returning(message), "テスト", "model-x", main_turn=True)

        fallback.assert_not_called()
        assert (result.text, result.degraded) == ("", "refusal")
        assert degradation.snapshot()["refusal"]["model"] == "model-x"

    def test_refusal_raises_for_the_collaborator(self):
        """協働先 (main_turn=False) は今までどおり例外にする。ask_character が失敗の道で「応答なし」を返す。"""
        from lab_lounge import degradation
        from lab_lounge.graph import _AgentRefused, _run_agent

        with patch("lab_lounge.graph.call_llm") as fallback, pytest.raises(_AgentRefused):
            _run_agent(_agent_returning(_ai([], stop="refusal")), "テスト", "model-x")

        fallback.assert_not_called()
        assert "refusal" not in degradation.snapshot(), "協働先の失敗を本応答の帯に数えている (ask_character が collab_error で数える)"


class TestFallbackFailure:
    """フォールバックも失敗したとき。本応答のターンは例外にせず諦め、協働先は今までどおり例外にする。"""

    def test_main_turn_gives_up_with_an_empty_degraded_result(self, caplog):
        from lab_lounge import degradation
        from lab_lounge.graph import _run_agent

        agent = MagicMock()
        agent.invoke.side_effect = RuntimeError("Agent が壊れた")
        with patch("lab_lounge.graph.call_llm", side_effect=RuntimeError("フォールバックも壊れた")):
            result = _run_agent(agent, "テスト", "model-x", character_slug="mimi", main_turn=True)

        assert (result.text, result.degraded, result.finish_reason) == ("", "agent_fallback", "error")
        assert degradation.snapshot()["agent_fallback"]["count"] == 1
        assert any("フォールバックも失敗しました" in r.getMessage() for r in caplog.records)

    def test_collaborator_still_raises(self):
        from lab_lounge import degradation
        from lab_lounge.graph import _run_agent

        agent = MagicMock()
        agent.invoke.side_effect = RuntimeError("Agent が壊れた")
        with patch("lab_lounge.graph.call_llm", side_effect=RuntimeError("フォールバックも壊れた")), \
                pytest.raises(RuntimeError, match="フォールバックも壊れた"):
            _run_agent(agent, "テスト", "model-x")

        assert "agent_fallback" not in degradation.snapshot()

    def test_refused_fallback_gives_up_as_refusal(self):
        """フォールバックの応答が拒否 (本文なし、SAFETY など) なら、拒否として諦める。"""
        from dataclasses import replace

        from lab_lounge import degradation
        from lab_lounge.graph import _run_agent

        agent = MagicMock()
        agent.invoke.side_effect = RuntimeError("構造化の読み取りに失敗")
        refused = replace(_FALLBACK, text="", finish_reason="SAFETY")
        with patch("lab_lounge.graph.call_llm", return_value=refused):
            result = _run_agent(agent, "テスト", "model-x", main_turn=True)

        assert (result.text, result.degraded) == ("", "refusal")
        assert {"agent_fallback", "refusal"} <= set(degradation.snapshot())

    def test_main_turn_success_recovers_the_band(self):
        from lab_lounge import degradation
        from lab_lounge.graph import _run_agent

        sent = []
        degradation.configure(lambda _t, payload: sent.append(payload))
        broken = MagicMock()
        broken.invoke.side_effect = RuntimeError("Agent が壊れた")
        with patch("lab_lounge.graph.call_llm", return_value=_FALLBACK):
            _run_agent(broken, "テスト", "model-x", main_turn=True)
        _run_agent(_agent_returning(_ai("答えです")), "テスト", "model-x", main_turn=True)

        assert [(p["kind"], p["count"]) for p in sent] == [("agent_fallback", 1), ("agent_fallback", 0)]


class TestRunGraphBuildFailure:
    def test_build_failure_falls_back(self, monkeypatch):
        """Agent の組み立ての例外も、run_graph の外へ抜けずにフォールバックへ流れる。"""
        from lab_lounge import graph

        monkeypatch.setenv("L2_ENABLE_TOOLS", "true")

        def broken(*_args, **_kwargs):
            raise ValueError("組み立ての失敗")

        monkeypatch.setattr(graph, "_build_agent_graph", broken)
        with patch("lab_lounge.graph.call_llm", return_value=_FALLBACK):
            result = graph.run_graph("テスト", model="model-x", provider="openai", character_slug="mimi")

        assert result.text == "フォールバックの応答"
