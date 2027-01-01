"""
test_web_search.py — MCP Web Search サーバーのテスト
"""

import os
from unittest.mock import MagicMock, patch

import pytest


class TestWebSearchTool:
    """web_search ツールの単体テスト。"""

    def test_search_returns_results(self):
        mock_tavily = MagicMock()
        mock_tool = MagicMock()
        mock_tool.invoke.return_value = "検索結果: テスト"
        mock_tavily.TavilySearch.return_value = mock_tool

        with patch.dict("sys.modules", {"langchain_tavily": mock_tavily}), \
             patch.dict(os.environ, {"TAVILY_API_KEY": "test-key"}):
            from lab_lounge.mcp_servers.web_search import web_search
            result = web_search("テスト検索")

        assert "テスト" in result
        mock_tool.invoke.assert_called_once_with("テスト検索")

    def test_search_respects_max_results(self):
        mock_tavily = MagicMock()
        mock_tool = MagicMock()
        mock_tool.invoke.return_value = "results"
        mock_tavily.TavilySearch.return_value = mock_tool

        with patch.dict("sys.modules", {"langchain_tavily": mock_tavily}), \
             patch.dict(os.environ, {"TAVILY_API_KEY": "test-key"}):
            from lab_lounge.mcp_servers.web_search import web_search
            web_search("query", max_results=3)

        mock_tavily.TavilySearch.assert_called_once_with(
            max_results=3,
            topic="general",
            search_depth="basic",
        )

    def test_time_range_passed_when_valid(self):
        """time_range が許容値なら TavilySearch に渡る (鮮度重視の検索)。"""
        mock_tavily = MagicMock()
        mock_tool = MagicMock()
        mock_tool.invoke.return_value = "results"
        mock_tavily.TavilySearch.return_value = mock_tool

        with patch.dict("sys.modules", {"langchain_tavily": mock_tavily}), \
             patch.dict(os.environ, {"TAVILY_API_KEY": "test-key"}):
            from lab_lounge.mcp_servers.web_search import web_search
            web_search("最新モデル", time_range="week")

        mock_tavily.TavilySearch.assert_called_once_with(
            max_results=5,
            topic="general",
            search_depth="basic",
            time_range="week",
        )

    def test_invalid_time_range_ignored(self):
        """不正な time_range は無視され、TavilySearch には渡さない (クラッシュ防止)。"""
        mock_tavily = MagicMock()
        mock_tool = MagicMock()
        mock_tool.invoke.return_value = "results"
        mock_tavily.TavilySearch.return_value = mock_tool

        with patch.dict("sys.modules", {"langchain_tavily": mock_tavily}), \
             patch.dict(os.environ, {"TAVILY_API_KEY": "test-key"}):
            from lab_lounge.mcp_servers.web_search import web_search
            web_search("query", time_range="yesterday")  # 許容外

        mock_tavily.TavilySearch.assert_called_once_with(
            max_results=5,
            topic="general",
            search_depth="basic",
        )

    def test_no_time_range_keeps_legacy_call(self):
        """time_range 未指定なら従来どおりの呼び出し (後方互換)。"""
        mock_tavily = MagicMock()
        mock_tool = MagicMock()
        mock_tool.invoke.return_value = "results"
        mock_tavily.TavilySearch.return_value = mock_tool

        with patch.dict("sys.modules", {"langchain_tavily": mock_tavily}), \
             patch.dict(os.environ, {"TAVILY_API_KEY": "test-key"}):
            from lab_lounge.mcp_servers.web_search import web_search
            web_search("query")

        mock_tavily.TavilySearch.assert_called_once_with(
            max_results=5,
            topic="general",
            search_depth="basic",
        )

    @pytest.mark.parametrize("value, used", [
        ("day", "day"), ("week", "week"), ("month", "month"), ("year", "year"),
        (None, None), ("", None), ("yesterday", None), ("Week", None), (7, None), (["week"], None),
    ])
    def test_known_time_range(self, value, used):
        """使える 4 つの期間だけを通し、ほかの値は、型が違っても例外にせず「期間なし」にする。"""
        from lab_lounge.mcp_servers.web_search import known_time_range

        assert known_time_range(value) == used

    def test_time_range_choices_match_tavily(self):
        """LLM に見せる選択肢が、入っている langchain_tavily の受け付ける値と同じである。

        WHY: langchain_tavily を上げて選択肢が変わったときに、使えない値を LLM に案内し続けないため。
        """
        from typing import get_args

        tavily = pytest.importorskip("langchain_tavily")
        from lab_lounge.mcp_servers.web_search import TimeRange

        accepted = tavily.TavilySearch.model_fields["time_range"].annotation  # Optional[Literal[...]]
        choices = {value for part in get_args(accepted) for value in get_args(part)}
        assert choices == set(get_args(TimeRange))

    def test_missing_api_key_raises(self):
        mock_tavily = MagicMock()

        with patch.dict("sys.modules", {"langchain_tavily": mock_tavily}), \
             patch.dict(os.environ, {}, clear=False):
            # TAVILY_API_KEY を確実に削除
            os.environ.pop("TAVILY_API_KEY", None)
            from lab_lounge.mcp_servers.web_search import web_search
            with pytest.raises(ValueError, match="TAVILY_API_KEY"):
                web_search("test")


def _search(invoke_result=None, *, invoke_error=None, invoke=None, query="テスト検索"):
    """TavilySearch を差し替えて _web_search_impl を 1 回流し、戻り値を返す。"""
    from lab_lounge.mcp_servers.web_search import _web_search_impl

    mock_tavily = MagicMock()
    tool = mock_tavily.TavilySearch.return_value
    if invoke is not None:
        tool.invoke.side_effect = invoke
    elif invoke_error is not None:
        tool.invoke.side_effect = invoke_error
    else:
        tool.invoke.return_value = invoke_result
    with patch.dict("sys.modules", {"langchain_tavily": mock_tavily}), \
         patch.dict(os.environ, {"TAVILY_API_KEY": "test-key"}):
        return _web_search_impl(query)


class TestSearchFailure:
    """検索の失敗を、検索結果のふりをさせず、固定文で LLM へ返す。

    WHY: langchain_tavily は HTTP エラー（キー切れ、クレジット切れ）を例外にせず {"error": <例外>} で返す。
         以前はこれを str() して検索結果として LLM へ渡していたので、エラーの本文（API の応答が入りうる）を
         Agent が読み、配信で声にしてしまうことがあった。
    """

    def _fixed(self) -> str:
        from lab_lounge.mcp_servers.web_search import SEARCH_FAILED_TEXT

        return SEARCH_FAILED_TEXT

    def test_fixed_sentence_says_the_search_did_not_work(self):
        assert "検索できませんでした" in self._fixed()
        # 次にすることも書く。書かないと、モデルが言葉を変えて何度も探し直す。
        assert "もう一度は探さずに" in self._fixed()

    def test_error_dict_becomes_the_fixed_sentence(self, caplog):
        error = ValueError("Error 401: Unauthorized SECRETBODY")
        with caplog.at_level("INFO", logger="lab_lounge.mcp_servers.web_search"):
            result = _search({"error": error})
        assert result == self._fixed()
        logged = " ".join(r.getMessage() for r in caplog.records)
        assert "SECRETBODY" not in logged and "SECRETBODY" not in result
        # 何が起きたかは型と status で残す（本文は残さない）
        assert "ValueError" in logged and "401" in logged
        assert any(r.levelname == "WARNING" for r in caplog.records)

    def test_error_dict_with_a_text_error_becomes_the_fixed_sentence(self, caplog):
        with caplog.at_level("INFO", logger="lab_lounge.mcp_servers.web_search"):
            result = _search({"error": "quota exceeded SECRETBODY"})
        assert result == self._fixed()
        assert "SECRETBODY" not in " ".join(r.getMessage() for r in caplog.records)

    def test_error_dict_that_still_has_results_is_a_failure(self):
        """error のキーがあれば、ほかのキーに何があっても失敗として扱う（preflight の点検と同じ読み方）。"""
        assert _search({"error": "x", "results": [{"title": "t"}]}) == self._fixed()

    def test_exception_from_the_search_becomes_the_fixed_sentence(self, caplog):
        with caplog.at_level("INFO", logger="lab_lounge.mcp_servers.web_search"):
            result = _search(invoke_error=RuntimeError("connection reset SECRETBODY"))
        assert result == self._fixed()
        logged = " ".join(r.getMessage() for r in caplog.records)
        assert "SECRETBODY" not in logged and "RuntimeError" in logged

    @pytest.mark.parametrize("value", [
        {"query": "q", "results": [{"title": "t", "url": "u", "content": "c"}]},  # 本物の形
        "検索結果: テスト",
        {"results": []},  # 空の結果は失敗にしない（error のキーがない）
    ])
    def test_normal_results_are_returned_as_before(self, value):
        assert _search(value) == str(value)


class TestSearchTimeout:
    """検索 1 回の上限（既定 8 秒）。相手が応答を止めても、ターンが無音のまま消えない。

    WHY: TavilySearch は時間切れを持たない。止まると、Agent のツール呼び出しが永久に待つ
         （Agent 全体の壁時計が切るまでの最大 90 秒、配信は無音）。検索は補助なので、短く切って続ける。
    """

    def test_default_is_8_seconds_and_env_changes_it(self, monkeypatch):
        from lab_lounge.mcp_servers import web_search as module

        seen: list[float] = []

        def record(call, seconds):
            seen.append(seconds)
            return call()

        monkeypatch.setattr(module, "_with_deadline", record)
        _search("ok")
        monkeypatch.setenv("L2_WEB_SEARCH_TIMEOUT_SEC", "2.5")
        _search("ok")
        assert seen == [8.0, 2.5]

    def test_a_stalled_search_returns_the_fixed_sentence_in_time(self, monkeypatch, caplog):
        import threading
        import time

        from lab_lounge.mcp_servers.web_search import SEARCH_FAILED_TEXT

        monkeypatch.setenv("L2_WEB_SEARCH_TIMEOUT_SEC", "0.3")
        release = threading.Event()

        def stalled(*_args, **_kwargs):
            release.wait(30)
            return "遅れて届いた結果"

        try:
            with caplog.at_level("INFO", logger="lab_lounge.mcp_servers.web_search"):
                started = time.monotonic()
                result = _search(invoke=stalled)
                elapsed = time.monotonic() - started
        finally:
            release.set()
        assert result == SEARCH_FAILED_TEXT
        assert elapsed < 5
        assert "TimeoutError" in " ".join(r.getMessage() for r in caplog.records)

    def test_deadline_keeps_the_context_of_the_caller(self):
        """LangChain の callbacks などは contextvars で運ばれる。別のスレッドへ流しても引き継ぐ。"""
        import contextvars

        from lab_lounge.mcp_servers.web_search import _with_deadline

        var = contextvars.ContextVar("v", default="unset")
        var.set("set")
        assert _with_deadline(var.get, 5) == "set"

    def test_deadline_keeps_the_timeout_raised_by_the_call_itself(self):
        """呼び出し自身が出した TimeoutError を、壁時計の超過と読み替えない（3.11 以降は同じ型）。"""
        from lab_lounge.mcp_servers.web_search import _with_deadline

        def own_timeout():
            raise TimeoutError("timed out")

        with pytest.raises(TimeoutError, match="timed out"):
            _with_deadline(own_timeout, 5)


class TestMCPServer:
    """MCP サーバーインスタンスのテスト。"""

    def test_get_server_returns_fastmcp(self):
        pytest.importorskip("fastmcp")  # mcp-debug の extra に入っている部品
        from lab_lounge.mcp_servers.web_search import get_server
        server = get_server()
        assert server is not None
        assert server.name == "aibyss-web-search"
