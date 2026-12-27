"""
test_llm.py — llm.call_llm と、応答の読み方（extract_text / reason_text / _finish_reason）のテスト

外部 LLM API は呼ばない（_PROVIDERS dict をモックして検証する）。
langchain-openai がインストールされていなくても動作する（SDK の実物のブロックを使うテストは、無ければ skip）。
本物の SDK を偽のサーバへ向けて確かめる契約テストは tests/contract/test_contract_call_llm.py。
"""

import enum
from types import SimpleNamespace

import pytest
from unittest.mock import MagicMock, patch

import lab_lounge.llm as llm_mod
from lab_lounge.llm import LLMResult, call_llm, extract_text, reason_text


FAKE_RESULT = LLMResult(
    text="テスト応答",
    model="gpt-4o-mini",
    input_tokens=10,
    output_tokens=5,
    latency_ms=123,
    finish_reason="stop",
)


def _mock_openai(fake: LLMResult):
    """_PROVIDERS["openai"] に差し込む MagicMock を返す。"""
    m = MagicMock(return_value=fake)
    return m


class TestCallLlm:
    def test_unsupported_provider_raises_value_error(self):
        """未対応 provider は ValueError"""
        with pytest.raises(ValueError, match="未対応"):
            call_llm("hello", model="gpt-4o-mini", provider="unsupported_xyz")

    def test_openai_dispatches_to_openai_adapter(self):
        """provider='openai' のとき _PROVIDERS["openai"] が呼ばれる"""
        mock_fn = _mock_openai(FAKE_RESULT)
        with patch.dict(llm_mod._PROVIDERS, {"openai": mock_fn}):
            result = call_llm("テスト", model="gpt-4o-mini", provider="openai")
        mock_fn.assert_called_once_with("テスト", model="gpt-4o-mini")
        assert result == FAKE_RESULT

    def test_returns_llm_result_instance(self):
        mock_fn = _mock_openai(FAKE_RESULT)
        with patch.dict(llm_mod._PROVIDERS, {"openai": mock_fn}):
            result = call_llm("テスト", model="gpt-4o-mini", provider="openai")
        assert isinstance(result, LLMResult)

    def test_result_text_field(self):
        mock_fn = _mock_openai(FAKE_RESULT)
        with patch.dict(llm_mod._PROVIDERS, {"openai": mock_fn}):
            result = call_llm("テスト", model="gpt-4o-mini", provider="openai")
        assert result.text == "テスト応答"

    def test_result_token_fields(self):
        mock_fn = _mock_openai(FAKE_RESULT)
        with patch.dict(llm_mod._PROVIDERS, {"openai": mock_fn}):
            result = call_llm("テスト", model="gpt-4o-mini", provider="openai")
        assert result.input_tokens == 10
        assert result.output_tokens == 5

    def test_result_latency_ms(self):
        mock_fn = _mock_openai(FAKE_RESULT)
        with patch.dict(llm_mod._PROVIDERS, {"openai": mock_fn}):
            result = call_llm("テスト", model="gpt-4o-mini", provider="openai")
        assert result.latency_ms == 123

    def test_result_finish_reason(self):
        mock_fn = _mock_openai(FAKE_RESULT)
        with patch.dict(llm_mod._PROVIDERS, {"openai": mock_fn}):
            result = call_llm("テスト", model="gpt-4o-mini", provider="openai")
        assert result.finish_reason == "stop"

    def test_kwargs_forwarded_to_adapter(self):
        """**kwargs が adapter に転送される（temperature 等）"""
        mock_fn = _mock_openai(FAKE_RESULT)
        with patch.dict(llm_mod._PROVIDERS, {"openai": mock_fn}):
            call_llm("テスト", model="gpt-4o-mini", provider="openai", temperature=0.7)
        mock_fn.assert_called_once_with("テスト", model="gpt-4o-mini", temperature=0.7)

    def test_model_passed_to_adapter(self):
        """model 引数が adapter に正しく渡る"""
        mock_fn = _mock_openai(FAKE_RESULT)
        with patch.dict(llm_mod._PROVIDERS, {"openai": mock_fn}):
            call_llm("テスト", model="gpt-4o", provider="openai")
        mock_fn.assert_called_once_with("テスト", model="gpt-4o")

    def test_caller_slug_logged(self, caplog):
        """ログ強化 L-3: caller_slug が指定されるとログに [character=...] が含まれる。"""
        import logging
        mock_fn = _mock_openai(FAKE_RESULT)
        with patch.dict(llm_mod._PROVIDERS, {"openai": mock_fn}):
            with caplog.at_level(logging.INFO, logger="lab_lounge.llm"):
                call_llm(
                    "テスト", model="gpt-4o-mini", provider="openai",
                    caller_slug="mimi",
                )
        joined = "\n".join(rec.message for rec in caplog.records)
        assert "[character=mimi]" in joined

    def test_caller_slug_none_logs_question_mark(self, caplog):
        """caller_slug 未指定時はログに [character=?] と表示される (= 旧経路 / 不明)。"""
        import logging
        mock_fn = _mock_openai(FAKE_RESULT)
        with patch.dict(llm_mod._PROVIDERS, {"openai": mock_fn}):
            with caplog.at_level(logging.INFO, logger="lab_lounge.llm"):
                call_llm("テスト", model="gpt-4o-mini", provider="openai")
        joined = "\n".join(rec.message for rec in caplog.records)
        assert "[character=?]" in joined

    def test_caller_slug_not_forwarded_to_adapter(self):
        """caller_slug は llm.py 内のログ用なので adapter には渡らない (= 副作用なし)。"""
        mock_fn = _mock_openai(FAKE_RESULT)
        with patch.dict(llm_mod._PROVIDERS, {"openai": mock_fn}):
            call_llm(
                "テスト", model="gpt-4o", provider="openai", caller_slug="sakura",
            )
        # adapter には caller_slug は渡らない (= 既存 adapter の互換性維持)
        mock_fn.assert_called_once_with("テスト", model="gpt-4o")


class TestExtractText:
    """extract_text: content から本文 (text のブロック) だけを読む。SDK の新旧のブロックの形を両方読む。"""

    def test_none_is_empty(self):
        assert extract_text(None) == ""

    def test_string_is_returned_as_is(self):
        assert extract_text("  こんにちは\n") == "  こんにちは\n"

    def test_dict_blocks_skip_thinking(self):
        """以前は str(content) で、この list の repr (考えの中身を含む) を読み上げていた。"""
        content = [
            {"type": "thinking", "thinking": "考えています", "signature": "s"},
            {"type": "text", "text": "こんにちは"},
            {"type": "tool_use", "id": "t", "name": "web_search_tool", "input": {}},
            {"type": "text", "text": "ですわ"},
        ]
        assert extract_text(content) == "こんにちはですわ"

    def test_string_parts_are_joined(self):
        assert extract_text(["こんにちは", {"type": "text", "text": "ですわ"}]) == "こんにちはですわ"

    def test_dict_without_type_reads_text(self):
        assert extract_text([{"text": "本文"}]) == "本文"

    def test_reasoning_and_unknown_blocks_are_skipped(self):
        content = [{"type": "reasoning", "reasoning": "推論"}, {"type": "image_url", "image_url": "x"}]
        assert extract_text(content) == ""

    def test_output_text_of_the_responses_api(self):
        assert extract_text([{"type": "output_text", "text": "応答", "annotations": []}]) == "応答"

    def test_single_block_is_read_like_a_list(self):
        assert extract_text({"type": "text", "text": "1 つだけ"}) == "1 つだけ"

    @pytest.mark.parametrize("content", [5, 1.5, object(), {"type": "text", "text": None}])
    def test_other_shapes_are_empty_not_repr(self, content):
        """読めない形は空文字にする (repr を本文にして読み上げない)。"""
        assert extract_text(content) == ""

    def test_sdk_objects_with_type(self):
        """SDK のブロック (.type / .text) は type で読む。"""
        content = [
            SimpleNamespace(type="thinking", thinking="考え", signature="s"),
            SimpleNamespace(type="text", text="本文"),
        ]
        assert extract_text(content) == "本文"

    def test_real_anthropic_blocks(self):
        types = pytest.importorskip("anthropic.types")
        content = [
            types.ThinkingBlock(type="thinking", thinking="考え", signature="s"),
            types.TextBlock(type="text", text="こんにちは", citations=None),
        ]
        assert extract_text(content) == "こんにちは"

    def test_real_google_parts_skip_thoughts(self):
        types = pytest.importorskip("google.genai.types")
        content = [types.Part(text="考えの要約", thought=True), types.Part(text="こんにちは")]
        assert extract_text(content) == "こんにちは"

    def test_real_openai_output_text(self):
        responses = pytest.importorskip("openai.types.responses")
        content = [responses.ResponseOutputText(type="output_text", text="こんにちは", annotations=[])]
        assert extract_text(content) == "こんにちは"


class TestReasonText:
    def test_enum_value_is_used(self):
        """(str, Enum) の str() は "FinishReason.MAX_TOKENS" になるので、値 (API の綴り) を使う。"""

        class FinishReason(str, enum.Enum):
            MAX_TOKENS = "MAX_TOKENS"

        assert reason_text(FinishReason.MAX_TOKENS) == "MAX_TOKENS"

    def test_real_google_finish_reason(self):
        types = pytest.importorskip("google.genai.types")
        assert reason_text(types.FinishReason.SAFETY) == "SAFETY"

    @pytest.mark.parametrize("value, expected", [("length", "length"), (None, None), ("", None)])
    def test_plain_values(self, value, expected):
        assert reason_text(value) == expected


class TestFinishReason:
    """_finish_reason: finish_reason か stop_reason (Anthropic) を読む。無ければ "stop"。

    normalized_finish_reason (LangChain がそろえた綴り) は、finish_reason が OpenAI の Responses API の
    状態の名前 (completed など) のときだけ使う。ほかの応答では、提供元の綴りのまま返す。
    """

    @pytest.mark.parametrize("meta, expected", [
        ({"finish_reason": "length"}, "length"),
        ({"stop_reason": "max_tokens"}, "max_tokens"),
        ({"stop_reason": "refusal"}, "refusal"),
        ({"finish_reason": "MAX_TOKENS", "stop_reason": "x"}, "MAX_TOKENS"),
        ({}, "stop"),
        ({"finish_reason": None, "stop_reason": None}, "stop"),
        ({"finish_reason": "completed", "normalized_finish_reason": "stop"}, "stop"),
        ({"finish_reason": "completed", "normalized_finish_reason": "refusal"}, "refusal"),
        ({"finish_reason": "incomplete", "normalized_finish_reason": "length"}, "length"),
        ({"finish_reason": "incomplete", "normalized_finish_reason": "content_filter"}, "content_filter"),
        ({"finish_reason": "incomplete", "normalized_finish_reason": "other"}, "length"),
        ({"finish_reason": "incomplete"}, "length"),
        ({"finish_reason": "completed"}, "completed"),
        ({"finish_reason": "MAX_TOKENS", "normalized_finish_reason": "length"}, "MAX_TOKENS"),
        ({"stop_reason": "tool_use", "normalized_finish_reason": "tool_call"}, "tool_use"),
    ])
    def test_reads_the_metadata(self, meta, expected):
        assert llm_mod._finish_reason(SimpleNamespace(response_metadata=meta)) == expected

    def test_missing_or_broken_metadata_is_stop(self):
        assert llm_mod._finish_reason(SimpleNamespace()) == "stop"
        assert llm_mod._finish_reason(MagicMock()) == "stop"

    def test_openai_refusal_is_read_as_refusal(self):
        """OpenAI の拒否は finish_reason が stop のまま additional_kwargs["refusal"] に入る。refusal に読み替える。"""
        response = SimpleNamespace(
            response_metadata={"finish_reason": "stop"}, additional_kwargs={"refusal": "I can't help with that."},
        )
        assert llm_mod._finish_reason(response) == "refusal"

    @pytest.mark.parametrize("extra", [{}, {"refusal": None}, {"refusal": ""}, MagicMock()])
    def test_no_refusal_keeps_the_api_value(self, extra):
        response = SimpleNamespace(response_metadata={"finish_reason": "stop"}, additional_kwargs=extra)
        assert llm_mod._finish_reason(response) == "stop"


class TestLLMResultDegraded:
    def test_degraded_defaults_to_none(self):
        """既存の呼び出し (6 項目の位置引数) はそのまま。degraded は諦めたときだけ入る。"""
        result = LLMResult("本文", "m", 1, 2, 3, "stop")
        assert result.degraded is None


class TestReadSdkReply:
    """read_sdk_reply: router と filler が SDK を直接呼んだ応答を、SDK の実物の型で読む。"""

    def test_anthropic_skips_leading_thinking(self):
        types = pytest.importorskip("anthropic.types")
        resp = types.Message.model_validate({
            "id": "msg", "type": "message", "role": "assistant", "model": "claude-haiku-4-5",
            "content": [
                {"type": "thinking", "thinking": "考え", "signature": "s"},
                {"type": "text", "text": " Mimi\n"},
            ],
            "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        })
        assert llm_mod.read_sdk_reply("anthropic", resp) == (" Mimi\n", "stop_reason=end_turn")

    def test_anthropic_refusal_has_no_text(self):
        types = pytest.importorskip("anthropic.types")
        resp = types.Message.model_validate({
            "id": "msg", "type": "message", "role": "assistant", "model": "claude-haiku-4-5",
            "content": [], "stop_reason": "refusal", "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 0},
        })
        assert llm_mod.read_sdk_reply("anthropic", resp) == ("", "stop_reason=refusal")

    def test_openai_text_and_finish_reason(self):
        chat = pytest.importorskip("openai.types.chat")
        resp = chat.ChatCompletion.model_validate({
            "id": "c", "object": "chat.completion", "created": 0, "model": "gpt-5.4-mini",
            "choices": [{"index": 0, "finish_reason": "length", "logprobs": None,
                         "message": {"role": "assistant", "content": "", "refusal": None}}],
        })
        assert llm_mod.read_sdk_reply("openai", resp) == ("", "finish_reason=length")

    def test_openai_refusal_is_marked_without_its_text(self):
        """拒否の文面はログに出さない (refusal=true だけ)。"""
        chat = pytest.importorskip("openai.types.chat")
        resp = chat.ChatCompletion.model_validate({
            "id": "c", "object": "chat.completion", "created": 0, "model": "gpt-5.4-mini",
            "choices": [{"index": 0, "finish_reason": "stop", "logprobs": None,
                         "message": {"role": "assistant", "content": None, "refusal": "I can't help."}}],
        })
        text, reason = llm_mod.read_sdk_reply("openai", resp)
        assert (text, reason) == ("", "finish_reason=stop refusal=true")
        assert "help" not in reason

    def test_openai_without_choices(self):
        assert llm_mod.read_sdk_reply("openai", SimpleNamespace(choices=[])) == ("", "finish_reason=-")

    def test_google_skips_thoughts(self):
        types = pytest.importorskip("google.genai.types")
        resp = types.GenerateContentResponse(candidates=[types.Candidate(
            content=types.Content(role="model", parts=[types.Part(text="考え", thought=True), types.Part(text=" Mimi\n")]),
            finish_reason="STOP",
        )])
        assert llm_mod.read_sdk_reply("google", resp) == (" Mimi\n", "finish_reason=STOP")

    def test_google_safety_has_no_text(self):
        """finish_reason は enum の値 (API の綴り) で出す。str() の FinishReason.SAFETY にしない。"""
        types = pytest.importorskip("google.genai.types")
        resp = types.GenerateContentResponse(candidates=[types.Candidate(finish_reason="SAFETY")])
        assert llm_mod.read_sdk_reply("google", resp) == ("", "finish_reason=SAFETY")

    def test_google_blocked_prompt(self):
        types = pytest.importorskip("google.genai.types")
        resp = types.GenerateContentResponse(
            prompt_feedback=types.GenerateContentResponsePromptFeedback(block_reason="SAFETY"),
        )
        assert llm_mod.read_sdk_reply("google", resp) == ("", "finish_reason=- block_reason=SAFETY")
