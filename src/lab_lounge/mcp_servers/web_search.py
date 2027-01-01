"""
web_search.py — MCP Web Search サーバー

Tavily Search API を使ったインターネット検索ツールを MCP サーバーとして提供する。
全 AITuber キャラクター（ミミ/ちさめ/さくら）が共有して使用する。

【前提】
  TAVILY_API_KEY 環境変数が必要。
  uv sync --extra tools でインストール。

【使い方】
  # スタンドアロン起動（デバッグ用。MCP サーバーの部品は mcp-debug の extra に入っている）
  uv run --extra tools --extra mcp-debug python -m lab_lounge.mcp_servers.web_search

  # LangGraph Agent から使用（通常はこちら）
  graph.py の _build_agent_graph() が自動的に接続する。

【検索に失敗したとき】
  検索は補助なので、失敗しても会話を止めない。次のとき、LLM へは SEARCH_FAILED_TEXT（固定文）を返す。
    - 時間切れ（L2_WEB_SEARCH_TIMEOUT_SEC、既定 8 秒）
    - 検索の呼び出しが例外になった
    - langchain_tavily が {"error": <例外>} を返した（HTTP エラー、キー切れ、クレジット切れ、接続の失敗）
  例外の本文には API の応答や、モデルが出した検索語のエコーが入りうるので、LLM にも、ログにも出さない
  （ログには型と HTTP status だけを残す）。キーがない、パッケージがないといった設定の誤りは、
  今までどおり例外にする（配信の前に preflight --static が見つける）。
"""

import concurrent.futures
import contextvars
import logging
import os
import re
from typing import Any, Callable, Literal, get_args

logger = logging.getLogger(__name__)

# 検索 1 回の上限（秒）の既定。環境変数 L2_WEB_SEARCH_TIMEOUT_SEC で変える。
# WHY: TavilySearch は時間切れを持たず、相手が応答を止めると、Agent のツール呼び出しが永久に待つ
#      （Agent 全体の壁時計が切るまでの最大 90 秒、配信は無音のまま）。検索は補助なので短く切る。
DEFAULT_TIMEOUT_SEC = 8.0

# 検索できなかったときに LLM へ返す固定文。検索結果のふりをさせない。
# WHY 次にすることも書く: 「できませんでした」だけだと、モデルが言葉を変えて何度も探し直し、その間キャラが黙る。
SEARCH_FAILED_TEXT = (
    "検索できませんでした。もう一度は探さずに、いま知っていることで答えてください。"
    "分からないことは、分からないと言ってください。"
)

# langchain_tavily が HTTP エラーを包む ValueError の書き出し（"Error 401: ..."）。status だけを読む。
_ERROR_STATUS = re.compile(r"Error (\d{3})\b")

_mcp = None


def _get_mcp():
    """FastMCP インスタンスを遅延初期化する。"""
    global _mcp
    if _mcp is None:
        from fastmcp import FastMCP
        _mcp = FastMCP(
            "aibyss-web-search",
            instructions=(
                "インターネット検索ツール。"
                "最新情報や事実確認が必要な質問に対して使用してください。"
            ),
        )
        _register_tools(_mcp)
    return _mcp


def _register_tools(mcp):
    """ツールを MCP サーバーに登録する。"""

    @mcp.tool()
    def web_search(query: str, max_results: int = 5, time_range: str | None = None) -> str:
        """
        インターネットで情報を検索する。

        最新のニュース、天気、事実確認など、リアルタイムの情報が必要な場合に使用する。
        検索クエリは日本語または英語で指定可能。

        Args:
            query:       検索クエリ。
            max_results: 取得件数 (既定 5)。
            time_range:  結果を直近に絞る期間。"day" / "week" / "month" / "year" のいずれか、
                         または None (期間指定なし)。モデル・製品・バージョン・ニュースなど
                         **時事性が高く鮮度が重要な検索では設定を推奨**。不正値は無視される。
        """
        return _web_search_impl(query, max_results, time_range)


# 検索の結果を絞れる期間。Tavily が受け付ける値だけを並べる。Agent の道具 (graph.py の web_search_tool) は、
# これを引数の選択肢として LLM に見せる。
TimeRange = Literal["day", "week", "month", "year"]
_VALID_TIME_RANGES = frozenset(get_args(TimeRange))


def known_time_range(value: object) -> str | None:
    """期間の指定が使える値ならそのまま返し、それ以外 (空文字や知らない言葉など) は None (期間なし) にする。

    WHY 断らない: 検索は補助。期間の値がおかしいだけで断ると、LLM が呼び直すまでの数秒、配信が黙る。
         期間なしで検索すれば、答えの材料は返る。
    """
    return value if isinstance(value, str) and value in _VALID_TIME_RANGES else None


def _with_deadline(call: Callable[[], Any], seconds: float) -> Any:
    """call を別スレッドで流し、seconds を超えたら TimeoutError にする。

    preflight の _with_deadline と同じ形（本番のモジュールは点検を import しないので、ここに写している）。
    止まったスレッドは殺せないので、待つのをやめるだけ（戻り値は捨てる）。contextvars は引き継ぐ。
    WHY: langchain_tavily は時間切れを持たず、相手が応答を止めると呼び出しが永久に待つ。
    """
    ctx = contextvars.copy_context()
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    future = executor.submit(ctx.run, call)
    try:
        return future.result(timeout=seconds)
    except concurrent.futures.TimeoutError:
        # 3.11 以降は組み込みの TimeoutError と同じ型。call 自身が投げたものは、そのまま理由として出す。
        if future.done():
            raise
        raise TimeoutError(f"{seconds:g}s を超過") from None
    finally:
        # 止まったスレッドの終わりは待たない（待つと、時間切れの意味がなくなる）
        executor.shutdown(wait=False)


def search_timeout_sec() -> float:
    """検索 1 回の上限（秒）を返す。L2_WEB_SEARCH_TIMEOUT_SEC（既定 8）。

    読めない値は ValueError（preflight --static が配信の前に FAIL で知らせる。他の数値の設定と同じ扱い）。
    """
    return float(os.environ.get("L2_WEB_SEARCH_TIMEOUT_SEC", str(DEFAULT_TIMEOUT_SEC)))


def _describe_search_error(error: object) -> str:
    """検索の失敗の理由を、ログに出してよい形（型と HTTP status だけ）にする。本文は読まない。

    langchain_tavily は HTTP エラーを ValueError("Error 401: <応答の本文>") に包む。応答の本文は
    入力（検索語）のエコーを含みうるので、先頭の status だけを取り出す。
    """
    name = type(error).__name__
    if isinstance(error, ValueError):
        matched = _ERROR_STATUS.match(str(error))
        if matched:
            return f"{name} status={matched.group(1)}"
    return name


def _web_search_impl(query: str, max_results: int = 5, time_range: str | None = None) -> str:
    """
    Tavily API でインターネット検索を実行する。

    MCP ツールおよび直接呼び出しの両方から使用可能。time_range を渡すと結果を直近に
    絞る (鮮度重視の検索用)。許容値以外は無視する。

    検索に失敗したとき（時間切れ、例外、{"error": ...} の結果）は、検索結果のふりをさせず、
    SEARCH_FAILED_TEXT を返す。理由は型と status だけをログに残す（モジュールの説明を参照）。

    Raises:
        ImportError: langchain-tavily がない
        ValueError:  TAVILY_API_KEY がない、または L2_WEB_SEARCH_TIMEOUT_SEC が数でない
    """
    try:
        from langchain_tavily import TavilySearch
    except ImportError as exc:
        raise ImportError(
            "langchain-tavily が必要です。"
            " uv sync --extra tools でインストールしてください。"
        ) from exc

    api_key = os.environ.get("TAVILY_API_KEY")
    if not api_key:
        raise ValueError(
            "TAVILY_API_KEY が設定されていません。"
            " https://tavily.com/ で API キーを取得し、.env に追加してください。"
        )

    timeout_sec = search_timeout_sec()

    # time_range は使える値のときだけ渡す。kwargs を条件付きで組むことで、
    # 未指定時は従来どおり TavilySearch(max_results, topic, search_depth) のまま保つ。
    tavily_kwargs: dict = {
        "max_results": max_results,
        "topic": "general",
        "search_depth": "basic",
    }
    effective_range = known_time_range(time_range)
    if effective_range:
        tavily_kwargs["time_range"] = effective_range

    logger.info(
        "Web 検索実行: %r (max_results=%d, time_range=%s)",
        query, max_results, effective_range or "なし",
    )

    tool = TavilySearch(**tavily_kwargs)
    try:
        results = _with_deadline(lambda: tool.invoke(query), timeout_sec)
    except Exception as exc:  # noqa: BLE001 - 検索は補助。どんな失敗でも会話は止めない
        logger.warning("Web 検索失敗: %s。検索なしで続けます。", _describe_search_error(exc))
        return SEARCH_FAILED_TEXT

    # langchain_tavily は HTTP エラーや接続の失敗を例外にせず {"error": <例外>} で返す。
    # これを検索結果として str() すると、エラーの本文を LLM が読み、配信で声にしてしまう。
    if isinstance(results, dict) and "error" in results:
        logger.warning("Web 検索失敗: %s。検索なしで続けます。", _describe_search_error(results["error"]))
        return SEARCH_FAILED_TEXT

    logger.info("Web 検索完了: %r → %d chars", query, len(str(results)))
    return str(results)


# 直接呼び出し用のエイリアス
web_search = _web_search_impl


def get_server():
    """MCP サーバーインスタンスを返す（遅延初期化）。"""
    return _get_mcp()


if __name__ == "__main__":
    server = get_server()
    server.run()
