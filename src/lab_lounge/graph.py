"""
graph.py — LangGraph state graph（Agent 対応）

責務:
  - utterance text を受け取り、LLMResult を返す
  - ツール無効時: 単一ノード構成（従来互換）
  - ツール有効時: ReAct Agent（LLM がツール使用を自律判断）
  - pipeline.py から run_graph() のみを呼ぶ

【ツールモード】
  L2_ENABLE_TOOLS=true で Agent モードを有効化。
  MCP サーバー（mcp_servers/web_search.py 等）のツールを LLM が自律的に呼び出す。

【前提パッケージ】
  基本:       uv sync --extra llm    → langgraph, langchain, langchain-openai, openai
  ツール:     uv sync --extra tools  → langchain-tavily
  Google:     uv sync --extra llm-google
  Anthropic:  uv sync --extra llm-anthropic
"""

import ast
import concurrent.futures
import contextvars
import functools
import logging
import operator
import os
import threading
import time
from dataclasses import dataclass, field, replace
from typing import Annotated, Any, TypedDict

from . import degradation, voice_notices, voice_paths
from .character_status import CharacterStatus, CharacterStatusManager
from .llm import (
    LLMResult,
    call_llm,
    extract_text,
    finish_from_metadata,
    get_llm_max_output_tokens,
    get_llm_timeout_config,
    get_model_settings,
    get_prompt_cache_ttl,
    openai_connection,
    shared_anthropic_http_client,
)

logger = logging.getLogger(__name__)


# ─── State 定義 ───────────────────────────────────────────────────

class LLMGraphState(TypedDict):
    """グラフの状態。ノード間で引き継ぐデータを定義する。"""

    text: str
    model: str
    provider: str
    context: str | None          # RAG で取得した参照テキスト（None = non-RAG）
    system_prompt: str | None    # キャラクター別システムプロンプト（None = 従来動作）
    result: LLMResult | None


# ─── ノード実装（従来互換） ──────────────────────────────────────

def _llm_node(state: LLMGraphState) -> LLMGraphState:
    """LLM を呼び出してテキストを生成するノード。

    旧経路 (= 単一ノードフォールバック)。LLMGraphState は character_slug を持たないため、
    ログ強化 L-3 の caller_slug は None 渡し (= 旧挙動維持、ログ "?" 表示)。
    """
    result = call_llm(
        state["text"],
        model=state["model"],
        provider=state["provider"],
        context=state.get("context"),
        system_prompt=state.get("system_prompt"),
    )
    return {**state, "result": result}


# ─── グラフ構築（従来互換: 単一ノード） ──────────────────────────

def _build_simple_graph():
    """
    単一ノード LangGraph（従来互換）。

    langgraph が未インストールの場合は ImportError を送出する。
    """
    try:
        from langgraph.graph import END, StateGraph
    except ImportError as exc:
        raise ImportError(
            "langgraph が必要です。"
            " uv sync --extra llm でインストールしてください。"
        ) from exc

    builder = StateGraph(LLMGraphState)
    builder.add_node("llm", _llm_node)
    builder.set_entry_point("llm")
    builder.add_edge("llm", END)
    return builder.compile()


# ─── Agent 構築（ツール有効時）────────────────────────────────────

def _is_tools_enabled() -> bool:
    """ツールモード（Agent）が有効かどうかを返す。"""
    return os.environ.get("L2_ENABLE_TOOLS", "false").lower() in ("true", "1", "yes")


def _get_llm_for_agent(provider: str, model: str):
    """プロバイダーに応じた LangChain Chat モデルを返す。

    WHY (timeout / max_retries): timeout 無しのクライアントは LLM 応答が stall した際に
    例外を投げず無限ハングし、Agent 全体 (agent.invoke) が固まって配信が停止する
    (実走 run_loop_20260531_164001 で mimi の step 3 が観測)。per-request timeout +
    自動 retry を付与することで、stall は APITimeoutError として送出され、run_agent の
    except がフォールバック (単一ノード) へ流して配信が自力復帰する。値は env で調整可能。
    ただし OpenAI の Agent だけは再試行しない (下の分岐の WHY を参照)。

    モデルごとの設定 (考える量、考えない設定、OpenAI の道の選び方) は llm.get_model_settings の表に従う。協働先の
    Agent (ask_character) もこの関数でモデルを作るので、同じ設定になる。
    """
    timeout, max_retries = get_llm_timeout_config("agent")
    # 出力トークン上限 (= 暴走生成の安全弁、None なら上限なし)。reasoning 系モデルが
    # degenerate loop に入って 1 ステップで巨大出力 (実走で ~128k トークン観測) を出すのを
    # 構造的に防ぐ。provider で param 名が異なる (openai/anthropic=max_tokens、
    # google=max_output_tokens) ため分岐ごとに付与する。
    max_out = get_llm_max_output_tokens()
    if provider == "google":
        from langchain_google_genai import ChatGoogleGenerativeAI
        # google genai は max_retries=0 を「デフォルト(5 回)」と解釈するため、
        # 0 を避けて最低 1 を渡す (明示的に有限回へ抑える)。
        # temperature と考える量は、llm._call_google と同じく、モデルごとの設定で決める。
        kwargs: dict[str, Any] = {
            "model": model, "timeout": timeout, "max_retries": max(1, max_retries),
            **get_model_settings(model).google_options(),
        }
        if max_out is not None:
            kwargs["max_output_tokens"] = max_out
        return ChatGoogleGenerativeAI(**kwargs)
    elif provider == "anthropic":
        from langchain_anthropic import ChatAnthropic
        kwargs = {"model": model, "timeout": timeout, "max_retries": max_retries}
        if max_out is not None:
            kwargs["max_tokens"] = max_out
        # 表にないモデルでは何も足さない。
        kwargs.update(get_model_settings(model).request_options())
        # http_client: 混雑のときに提供元が求める長い待ち時間に、従わないため (llm._drop_long_retry_after)。
        return ChatAnthropic(http_client=shared_anthropic_http_client(), **kwargs)
    else:
        from langchain_openai import ChatOpenAI
        # WHY 再試行 0 (OpenAI の Agent の経路だけ): gpt-5.5 は道具の結果を受けた次の step で考え続け、出力の上限
        # (4,096 tokens、約 31 tokens/秒で 130 秒ほど) まで止まらないことがある (2026-11-20 の切り分けで、道具の後の
        # step 15 回のうち 4 回が 40 秒超)。同じ入力で再試行しても同じように考え続けるので、時間切れ (40 秒) の後の
        # 再試行は待ちを延ばすだけ (最悪 約 85 秒 → 約 45 秒)。時間切れは 40 秒のまま (後継の候補の道具の後の step が
        # 34 秒まであったので、縮めると普段の答えを切る)。ほかの提供元と、フォールバック (llm.call_llm) の再試行は今のまま。
        # いまミミが使う gpt-6.2-sol も、再試行 0 のまま計測して、32 問に時間切れは無かった (1 往復は長くても 4 秒)。
        # GPT-6 の世代は、Responses API で、考える量を付けて呼ぶ (openai_agent_options。表にないモデルでは空)。
        kwargs = {
            "model": model, "timeout": timeout, "max_retries": 0,
            **get_model_settings(model).openai_agent_options(),
        }
        if max_out is not None:
            kwargs["max_tokens"] = max_out
        # NOTE: 表にないモデル (gpt-5.5 など) には、reasoning_effort を付与しない。
        # gpt-5.5 は「function tools + reasoning_effort」の組合せを /v1/chat/completions で
        # 拒否する (400 BadRequest、要 /v1/responses。実走 run_loop_20260531_193332 で観測)。
        # Agent は必ず bind_tools するため、ここで reasoning_effort を付けると毎回 400 →
        # フォールバック (ツールなし) に落ち、ask_character が一切呼ばれなくなる regression に
        # なる。gpt-5.5 の reasoning_effort は、ツールを使わない経路 (llm._call_openai =
        # フォールバック / 導入セリフ) でのみ適用する。
        # openai_connection: つなぐ先 (OpenAI か Azure) と、Anthropic と同じ理由の http_client。今は再試行しないので
        # 待つことは無いが、回数を戻したときに抜けないように渡す。
        return ChatOpenAI(**openai_connection(model), **kwargs)


def _is_rag_enabled() -> bool:
    """RAG (retrieve_memory ツール) が有効かどうかを返す。"""
    return os.environ.get("L2_ENABLE_RAG", "false").lower() in ("true", "1", "yes")


def _ask_character_description(character_slug: str | None) -> str:
    """協働の道具 (ask_character_tool) の説明文を、話し手に合わせて作る。

    説明の中の「相手の識別子」の一覧は、LLM が「誰に聞けるか」を知る唯一の場所。載っていない
    キャラは、名前を出して頼んでも聞いてもらえない。

    WHY 登録から作る: 一覧を書き込むと、キャラを登録したときに直し忘れる (アルカが載らないままに
    なっていた)。また、登録するキャラは環境や branch で違うので、書き込むと、居ない相手を
    案内してしまうことがある。

    Args:
        character_slug: この道具を使う話し手の slug。自分には聞けないので一覧から外す。
                        None (話し手が決まっていない) のときは、声で話すキャラを全員載せる。

    Returns:
        LLM に渡す道具の説明文。相手は、声で話すキャラ (speaks=True) から話し手を除き、登録の順に並べる。
    """
    from .characters import get_all_characters

    targets = "/".join(
        char.slug for char in get_all_characters() if char.speaks and char.slug != character_slug
    )
    return (
        "他のAITuberキャラクターに質問する。自分の専門外の質問や、別の視点が欲しい場合に使用する。"
        f"character_slug は相手の識別子 ({targets})。自分自身には質問しないこと。1 応答で最大 2 回まで。"
    )


def _load_mcp_tools(
    character_slug: str | None = None,
    disable_tools: "list[str] | None" = None,
):
    """MCP サーバーからツールを LangChain ツールとして読み込む。

    Args:
        character_slug: 呼出元キャラ slug。ログ強化 L-2 (Phase 0.5-A 後) で追加。
                        ターン毎に Agent 構築されるため、ログを「どのキャラの Agent
                        のためのツール登録か」識別できるようにする。
        disable_tools:  特定ツールを除外するためのリスト (例: ["ask_character"])。
                        None で全ツール有効 (= キャラ間協働応答が動作)。
    """
    disable_set = set(disable_tools or [])
    # ログ強化 L-2: 3 行に分かれていたツール登録ログを 1 行に集約 (冗長削減)。
    # 失敗時のみ warning で個別に出す。
    char_tag = f"[character={character_slug or '?'}]"
    try:
        from langchain_core.tools import tool as lc_tool

        tools = []
        registered: list[str] = []  # ログ用、登録成功したツール名 (1 行集約)

        # web_search ツール
        if "web_search" not in disable_set:
            try:
                from pydantic import BeforeValidator, Field

                from .mcp_servers.web_search import TimeRange, known_time_range, web_search

                # WHY time_range を LLM に見せる: Skills (skills/common/research.md) が「時事性が高い話題は
                # time_range で直近に絞る」と案内している。道具に引数が無いと、LLM は従いようがない。
                @lc_tool
                def web_search_tool(
                    query: str,
                    time_range: Annotated[
                        TimeRange | None,
                        BeforeValidator(known_time_range),  # 知らない値でも断らず、期間なしで検索する
                        Field(description=(
                            "結果を直近の期間に絞る (day=1日 / week=1週間 / month=1か月 / year=1年)。"
                            "ニュース、モデルや製品の新しい版、価格など、新しさが大事なときに使う。それ以外では省く。"
                            "見つからなければ、期間を広げるか、省いて検索し直す。"
                        )),
                    ] = None,
                ) -> str:
                    """インターネットで情報を検索する。最新のニュース、天気、事実確認など、リアルタイムの情報が必要な場合に使用する。"""
                    return web_search(query, time_range=time_range)

                tools.append(web_search_tool)
                registered.append("web_search")
            except Exception as exc:
                logger.warning("web_search ツール読み込み失敗 %s: %s", char_tag, exc)

        # retrieve_memory ツール (L2_ENABLE_RAG=true のとき)
        if _is_rag_enabled() and "retrieve_memory" not in disable_set:
            try:
                from .mcp_servers.retrieve_memory import retrieve_memory

                @lc_tool
                def retrieve_memory_tool(query: str) -> str:
                    """過去の会話や知識ベースから関連情報を検索する。「前に話した〜」「さっきの〜」「以前〜」など過去への言及がある場合に使用する。迷ったら使う。"""
                    return retrieve_memory(query)

                tools.append(retrieve_memory_tool)
                registered.append("retrieve_memory(RAG)")
            except Exception as exc:
                logger.warning("retrieve_memory ツール読み込み失敗 %s: %s", char_tag, exc)

        # ask_character ツール (基本は常に登録、disable_tools で fallback パス時に無効化)
        if "ask_character" not in disable_set:
            try:
                from .mcp_servers.ask_character import ask_character

                # WHY description= (docstring ではなく): 説明の中の相手の一覧が、話し手と
                # キャラの登録で変わるため。外側の character_slug は話し手、内側の引数
                # character_slug は LLM が選ぶ相手で、別のもの。
                @lc_tool(description=_ask_character_description(character_slug))
                def ask_character_tool(character_slug: str, question: str) -> str:
                    return ask_character(character_slug, question)

                tools.append(ask_character_tool)
                registered.append("ask_character")
            except Exception as exc:
                logger.warning("ask_character ツール読み込み失敗 %s: %s", char_tag, exc)

        if not tools:
            logger.warning("有効なツールが 0 件 %s。ツールなしで続行。", char_tag)
        else:
            disabled_log = (
                f" (disabled={sorted(disable_set)})" if disable_set else ""
            )
            logger.info(
                "ツール登録完了 %s: %s%s", char_tag, ", ".join(registered), disabled_log,
            )

        return tools

    except ImportError as exc:
        logger.warning("ツール読み込み失敗 %s (import): %s", char_tag, exc)
        return []
    except Exception as exc:
        logger.warning("ツール読み込み失敗 %s: %s。ツールなしで続行。", char_tag, exc)
        return []


@functools.lru_cache(maxsize=None)
def _get_character_response_schema(character_slug: str):
    """キャラ別の応答 Pydantic スキーマを動的生成して返す (Phase 0.5-A フェーズ 8)。

    create_agent の ``response_format`` に渡すことで、LLM が以下の strict JSON 形式
    で応答することを強制する::

        {"response": "...", "emotion": {<キャラ別キー>: 0-100, ...},
         "speed": 50-200, "pose": "...", "changes": [{"start": "...", "speed": 50-200, "pose": "..."}]}

    Markdown コードブロック (```json ... ```) や絵文字、装飾文字 (`**`、`：` 等)
    の混入を構造的に防ぐ。VOICEPEAK CLI の引数破壊バグ (実走 2026-05-08 で観測)
    の根本対策。

    voicepeak_emotion_keys が空のキャラは emotion フィールド無しのスキーマを返す。そのうち、設定文に
    立ち絵の一覧が無いキャラ (octamaid) は、pose フィールドも無い (立ち絵は neutral のまま)。
    changes (答えの途中で話し方を替える所) は、emotion の無いキャラのうち、設定文に "changes" の字があるキャラだけ。

    speed と emotion の範囲は、JSON Schema の minimum / maximum としてモデルに伝えるだけで、受け取りでは断らない。
    WHY: 範囲の外の数が 1 つあるだけで断ると、本文が正しくても答えを丸ごと作り直し、1 往復ぶん待つ。
    外れた値は、受け取った後に tts._parse_voicepeak_json が安全な値にする (型を使わない応答も同じ所を通る)。

    @lru_cache でキャッシュしているのは、生成された Pydantic クラスを LangChain
    側が schema として参照する際に「同一スキーマ ≒ 同一クラス」の同一性を維持
    するため (毎回新規クラスを生成すると参照同一性が崩れる可能性)。

    Args:
        character_slug: キャラクター slug (mimi / chisame / sakura / octamaid / ruka 等)

    Returns:
        Pydantic BaseModel サブクラス (動的生成)
    """
    from pydantic import Field, create_model
    from .characters import get_character, load_system_prompt
    from .tts import EMOTION_RANGE, SPEED_RANGE

    # WHY ge / le でなく json_schema_extra: 送る JSON Schema は同じまま、pydantic の検証だけを外す。
    speed_range = {"minimum": SPEED_RANGE[0], "maximum": SPEED_RANGE[1]}
    emotion_range = {"minimum": EMOTION_RANGE[0], "maximum": EMOTION_RANGE[1]}

    # 未登録 slug は KeyError を投げる仕様なので try/except で吸収して generic に
    try:
        char = get_character(character_slug)
    except KeyError:
        char = None
    if char is None:
        # 未登録 slug は generic スキーマ (emotion 無し、最小フィールドのみ)
        return create_model(
            "GenericResponse",
            response=(str, Field(..., description="応答テキスト")),
            speed=(int, Field(default=100, json_schema_extra=speed_range, description="発話速度")),
            pose=(str, Field(default="neutral", description="OBS 立ち絵 pose")),
        )

    emotion_keys = char.voicepeak_emotion_keys

    if not emotion_keys:
        # emotion 不要キャラ (irodori の声のキャラと、octamaid / ruka)
        fields: dict[str, Any] = {
            "response": (str, Field(..., description="ユーザーへの応答テキスト")),
            "speed": (int, Field(default=100, json_schema_extra=speed_range, description="発話速度")),
        }
        # 立ち絵の名前は、設定文に一覧 ("pose" : "<neutral|…>") があるキャラにだけ書かせる。octamaid には無い。
        # WHY: 一覧を知らせずに書かせると、モデルが名前を作る (gpt-6-luna は、15 回のうち 14 回)。立ち絵は
        #      neutral に戻るだけだが、HUD の状態の画面には、作った名前がそのまま出る。
        prompt = load_system_prompt(char)
        if '"pose"' in prompt:
            fields["pose"] = (str, Field(default="neutral", description="OBS 立ち絵 pose"))
        # 途中で話し方を替える所も、設定文で書き方を知らせたキャラにだけ書かせる (tts._voice_parts が読む)。
        if '"changes"' in prompt:
            # WHY どの欄にも既定の値: 欄が 1 つ欠けただけで、答えを丸ごと作り直さない。
            #     speed の None と pose の空は、受け取った側が「前の値のまま」と読む。
            change = create_model(
                f"{character_slug.capitalize()}Change",
                start=(str, Field(default="", description="話し方が替わる文の始めの言葉を、response からそのまま写す。")),
                speed=(int | None, Field(default=None, json_schema_extra=speed_range, description="そこからの発話速度。")),
                pose=(str, Field(default="", description="そこからの OBS 立ち絵 pose。")),
            )
            fields["changes"] = (
                list[change],
                Field(default_factory=list, description="答えの途中で話し方を替える所。替えなければ空の配列。"),
            )
        return create_model(f"{character_slug.capitalize()}Response", **fields)

    # キャラ別の emotion フィールドを動的構築
    emotion_fields = {
        k: (int, Field(default=0, json_schema_extra=emotion_range, description=f"{k} 強度 (0-100)"))
        for k in emotion_keys
    }
    emotion_schema = create_model(
        f"{character_slug.capitalize()}Emotion",
        **emotion_fields,
    )

    return create_model(
        f"{character_slug.capitalize()}Response",
        response=(str, Field(..., description="ユーザーへの応答テキスト")),
        emotion=(emotion_schema, Field(..., description="感情パラメータ")),
        speed=(int, Field(default=100, json_schema_extra=speed_range, description="発話速度")),
        pose=(str, Field(default="neutral", description="OBS 立ち絵 pose")),
    )


def _mark_prompt_for_cache(prompt: str | None):
    """Anthropic の話し手の system prompt の終わりに、「ここまでを覚える」印 (cache_control) を付ける。

    話し手の要求は、道具の説明と system prompt (人格、配信文脈、日付、Skills) の 1 万〜1 万 6 千 tokens が
    毎回同じになる。Anthropic は、印までを覚えておき、次に同じ前置きが来たら安い単価で読む。モデルが読む中身は同じなので、
    答え方は変わらない。1 文字でも違うと覚え直しになるので、ターンごとに変わるものを system prompt に入れない。

    WHY 話し手の本応答だけ (_build_agent_graph の外では付けない):
      - 協働先: 呼ばれる間隔が空き、書くときの割り増しを取り戻せない
      - つなぎ、ルーター、挙手の判定: 前置きが短く、覚えられる最小の長さに届かない
      - OpenAI: 印がなくても、自動で覚える
    WHY langchain-anthropic の AnthropicPromptCachingMiddleware を使わない: 会話の終わりにも印を付ける。そこは
      ターンごとに変わるので、割り増しだけが増える。

    Returns:
        印を付けた SystemMessage。覚えさせない設定 (L2_PROMPT_CACHE_TTL=off) と、空の prompt では、渡されたまま
    """
    ttl = get_prompt_cache_ttl()
    if not prompt or ttl is None:
        return prompt
    from langchain_core.messages import SystemMessage

    return SystemMessage(content=[
        {"type": "text", "text": prompt, "cache_control": {"type": "ephemeral", "ttl": ttl}},
    ])


def _build_agent_graph(
    provider: str,
    model: str,
    system_prompt: str | None = None,
    character_slug: str | None = None,
    disable_tools: "list[str] | None" = None,
):
    """
    ツール付き ReAct Agent グラフを構築する。

    MCP サーバーからツールを読み込み、LLM がツール使用を自律判断する。
    ツール読み込み失敗時は単一ノード構成にフォールバック。

    Sprint Axis D Block 4: Skills 定義ファイルから行動判断基準を読み込み、
    system_prompt と結合して Agent に注入する。

    組み立てには ``langchain.agents.create_agent`` (LangChain v1) を使う。応答の型を付けるので、
    Markdown のコードブロックや絵文字の混ざらない JSON が返る。

    応答の型の渡し方は、create_agent に選ばせず、ここで決める (選ばせると、langchain の版が持つモデルの表しだいで、
    送る中身が黙って変わる)。

    - ProviderStrategy (API の構造化出力): Gemini 3 以降と、道具の強制 (tool_choice の any / required) を受け付けないか、
      強制すると答えを終えられないモデル (llm.get_model_settings の表)。表のモデルでは、使えない応答を、道具を動かす前に
      例外にする。型に合わないまま終わった応答 (Anthropic の stop_reason=schema_enforcement_failed) はフォールバックへ
      流し、断られた応答は同じモデルへ送り直さない
    - ToolStrategy (型を道具として渡し、必ずどれかを呼ばせる): ほかのモデル。Gemini 3 より前もこちら
      (道具と API の構造化出力を、1 つの要求で一緒に使えない)

    1 つの応答に「ほかのキャラに聞く」が並んでも、声が重ならないように 1 つずつ動かす。道具を動かすのは 1 回の返事で
    3 回まで (どちらも agent_middleware)。

    Args:
        provider:        LLM プロバイダ (openai/anthropic/google)
        model:           モデル名
        system_prompt:   キャラクター別 system prompt
        character_slug:  キャラ slug (= ログ識別 + Skills 読込 + response_format)
        disable_tools:   除外するツール名のリスト (= 案 W'-3 バグ 3 修正、案 A)
    """
    try:
        from langchain.agents import create_agent
    except ImportError as exc:
        raise ImportError(
            "langchain (v1+) が必要です。"
            " uv sync --extra llm でインストールしてください。"
        ) from exc
    from .agent_middleware import limit_tool_calls, one_voice_at_a_time

    # ログ強化 L-2: character_slug を渡して、ツール登録ログにキャラ情報を含める
    # バグ 3 修正: disable_tools を伝播して fallback パスでは ask_character を除外
    tools = _load_mcp_tools(
        character_slug=character_slug,
        disable_tools=disable_tools,
    )
    if not tools:
        logger.info(
            "ツールなし [character=%s]。単一ノード構成にフォールバック。",
            character_slug or "?",
        )
        return None

    # Skills 定義ファイルから行動判断基準を読み込み、system_prompt と結合
    from .skill_loader import build_skills_prompt
    skills_text = build_skills_prompt(character_slug or "") if character_slug else ""

    parts = [p for p in [system_prompt, skills_text] if p]
    combined_prompt = "\n\n".join(parts) if parts else None

    # Phase 0.5-A フェーズ 8: キャラ別 Pydantic スキーマで構造化出力を強制。
    # スキーマは voicepeak_emotion_keys から動的生成 (mimi/chisame/sakura で
    # emotion キーが異なる)。response_format=Pydantic で LLM が必ず JSON
    # オブジェクトを返すようになり、Markdown コードブロックや絵文字の混入
    # による VOICEPEAK CLI 引数破壊を構造的に防ぐ。
    response_schema = (
        _get_character_response_schema(character_slug) if character_slug else None
    )

    # WHY bind_tools した LLM を渡さない: create_agent は道具を自分で bind し直すので、先に付けた引数は要求に残らない。
    # 順番が大事: 回数の上限は内側。見送った「聞く」は、回数に届かない。
    middleware: list = [one_voice_at_a_time, limit_tool_calls(frozenset(t.name for t in tools))]
    kwargs: dict = {
        "model": _get_llm_for_agent(provider, model),
        "tools": tools,
        "system_prompt": _mark_prompt_for_cache(combined_prompt) if provider == "anthropic" else combined_prompt,
        "middleware": middleware,
    }
    if response_schema is not None:
        from langchain.agents.structured_output import ProviderStrategy, StructuredOutputError, ToolStrategy

        native = get_model_settings(model).native_structured_output
        old_gemini = model.removeprefix("models/").startswith(("gemini-1.", "gemini-2."))
        strategy = ProviderStrategy if native or (provider == "google" and not old_gemini) else ToolStrategy
        kwargs["response_format"] = strategy(response_schema)
        if native:
            from langchain.agents.middleware import wrap_model_call

            @wrap_model_call
            def discard_unusable_reply(request, handler):
                """断られた応答と、型に合わないまま終わった応答を、道具を動かす前に例外にする。

                WHY 型に合わない応答: 道具の呼び出しが残っていることがある。create_agent は呼び出しがあれば
                     そのまま道具を動かすが、公式の説明は「応答を捨てる。中の呼び出しも動かさない」。
                     例外は _run_agent が受け、単一ノードのフォールバックが送り直しになる。
                WHY 断られた応答: 本文が型の JSON でないので、型の読み取り (handler の中) が先に例外になる。そのままでは
                     拒否だと分からず、フォールバックが同じモデルへもう一度送ってしまう。
                WHY ここで見る: コールバック (BubbleToolCallbackHandler) の例外は LangChain が握るので、止められない。
                """
                try:
                    response = handler(request)
                except StructuredOutputError as exc:
                    _raise_if_refused(exc.ai_message)
                    raise
                for message in response.result:
                    _raise_if_refused(message)
                    if _message_finish(message) == "schema_enforcement_failed":
                        raise _AgentNoReply(
                            "応答が型に合わないまま終わりました (finish_reason=schema_enforcement_failed)"
                        )
                return response

            middleware.append(discard_unusable_reply)

    agent = create_agent(**kwargs)
    # ログ強化 L-2: キャラ識別子を先頭に出して、ターン毎にどのキャラの Agent か判別容易に
    logger.info(
        "Agent 構築完了 (新 API) [character=%s]: tools=%d model=%s skills=%s structured_output=%s",
        character_slug or "?", len(tools), model, bool(skills_text),
        response_schema.__name__ if response_schema else "(無効)",
    )
    return agent


# ─── ターンの集計 (TURN SUMMARY の元) ──────────────────────────────

@dataclass
class TurnStats:
    """1 ターン分の LLM 利用の集計。pipeline.run_pipeline が始めに置き、終わりに 1 行へ整える。

    足すのは BubbleToolCallbackHandler (step / 補助 / 道具) と run_graph / _run_agent
    (経路 / source / フォールバックの分)。協働先 (ask_character の別スレッド) の分は含めない:
    そのスレッドには contextvars を写さないので、ここへ届かない。協働先は、その step 行で見る。

    WHY lock: handler のコールバックは、Agent のスレッドと道具のスレッドの両方から呼ばれうる。
    数字が数件ずれるとベースラインの読み違えになるので、足し算は lock で守る。
    """

    speaker: str | None = None
    path: str | None = None          # "agent" / "simple" / "fallback"
    source: str | None = None        # Agent の最終応答の出所 ("structured_response" / "messages")
    tools: dict[str, int] = field(default_factory=dict)
    steps: int = 0                   # 本応答の LLM step 数 (補助は含めない)
    aux_calls: int = 0               # 補助 (道具の中の LLM。導入セリフなど) の呼び出し数
    input_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    cache_read_tokens: int = 0
    aux_input_tokens: int = 0
    aux_output_tokens: int = 0
    llm_ms: int = 0                  # 本応答の step の LLM 時間の合計 (単一ノードの経路ではその 1 回の時間)
    # Agent が失敗して単一ノードへ流れたときの call_llm の分。本応答 (steps / tokens / llm_ms) とは
    # 別に持つ: 失敗した Agent の分と混ぜると、本応答のモデルの回数と課金を読み違えるため。
    fallback_input_tokens: int = 0
    fallback_output_tokens: int = 0
    fallback_ms: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False, compare=False)

    def add_tool(self, name: str) -> None:
        with self._lock:
            self.tools[name] = self.tools.get(name, 0) + 1

    def add_step_start(self) -> None:
        with self._lock:
            self.steps += 1

    def add_aux_start(self) -> None:
        with self._lock:
            self.aux_calls += 1

    def add_step_end(self, info: dict[str, Any], latency_ms: int) -> None:
        """本応答の step 1 回ぶん (usage は _extract_llm_usage の dict) を足す。"""
        with self._lock:
            self.input_tokens += info["input"] or 0
            self.output_tokens += info["output"] or 0
            self.reasoning_tokens += info["reasoning"] or 0
            self.cache_read_tokens += info["cache_read"] or 0
            self.llm_ms += max(latency_ms, 0)

    def add_aux_end(self, info: dict[str, Any]) -> None:
        with self._lock:
            self.aux_input_tokens += info["input"] or 0
            self.aux_output_tokens += info["output"] or 0

    def add_call_llm_result(self, result: "LLMResult") -> None:
        """単一ノードの経路の call_llm の結果を、本応答の分として足す (handler を通らないので別に足す)。"""
        with self._lock:
            self.input_tokens += result.input_tokens or 0
            self.output_tokens += result.output_tokens or 0
            self.llm_ms += max(result.latency_ms or 0, 0)

    def add_fallback_result(self, result: "LLMResult") -> None:
        """Agent の失敗後のフォールバックの call_llm の結果を、本応答とは別の項目へ足す。"""
        with self._lock:
            self.fallback_input_tokens += result.input_tokens or 0
            self.fallback_output_tokens += result.output_tokens or 0
            self.fallback_ms += max(result.latency_ms or 0, 0)


# 今ターンの集計。run_pipeline が set し、_run_agent と handler が足す。
# WHY contextvar: run_pipeline から Agent まで引数を通すと、シグネチャが 4 段に増える。
# _invoke_agent_with_timeout は copy_context で走るので、Agent のスレッドからも同じ object が見える。
_TURN_STATS: contextvars.ContextVar["TurnStats | None"] = contextvars.ContextVar(
    "lab_lounge_turn_stats", default=None,
)


def begin_turn_stats() -> tuple[TurnStats, "contextvars.Token"]:
    """今のターンの集計を置く。戻り値の token を end_turn_stats に渡して外す。"""
    stats = TurnStats()
    return stats, _TURN_STATS.set(stats)


def end_turn_stats(token: "contextvars.Token") -> None:
    """begin_turn_stats で置いた集計を外す (例外のときも呼ぶ)。"""
    _TURN_STATS.reset(token)


def current_turn_stats() -> "TurnStats | None":
    """今のターンの集計 (置かれていなければ None。テストや run_pipeline 外の呼び出し)。"""
    return _TURN_STATS.get()


# ─── LLM 応答の usage / finish / モデル名の読み取り ───────────────────

def _first_generation_message(response: Any) -> Any:
    """LLMResult の先頭の generation から、chat message を取り出す (無ければ None)。"""
    try:
        return response.generations[0][0].message
    except (AttributeError, IndexError, TypeError):
        return None


def _extract_llm_usage(response: Any) -> dict[str, Any]:
    """LLMResult から、step ログ用の tokens / finish_reason / モデル名を読み取る。

    読む順:
      1. ``generations[0][0].message.usage_metadata`` (LangChain が 3 社 + Responses API で
         揃えた形。chat model ではほぼここにしか入らない)
      2. 無ければ ``llm_output`` (旧形式の ``token_usage`` / ``usage``)

    WHY usage_metadata を先に読むか: 以前は ``llm_output`` だけを読んでいたが、chat model
    (特に Anthropic / Gemini) は ``llm_output`` をほぼ空で返すので、tokens がログに出なかった。
    preflight の ``_AgentAudit.count`` も usage_metadata を読んでおり、同じ読み方に揃える。

    Returns:
        次のキーを持つ dict。値が取れなかった項目は None:
        ``input`` / ``output`` / ``reasoning`` / ``cache_read`` / ``cache_creation`` /
        ``finish`` / ``model``。何も読めなくても例外にはしない (ログのために配信を止めない)。
    """
    info: dict[str, Any] = dict.fromkeys(
        ("input", "output", "reasoning", "cache_read", "cache_creation", "finish", "model"),
    )
    try:
        message = _first_generation_message(response)
        usage = getattr(message, "usage_metadata", None) or {}
        if usage:
            info["input"] = usage.get("input_tokens") or 0
            info["output"] = usage.get("output_tokens") or 0
            in_details = usage.get("input_token_details") or {}
            out_details = usage.get("output_token_details") or {}
            info["cache_read"] = in_details.get("cache_read") or 0
            # Anthropic へ書いた量は、覚える長さごとの項目に入り、そのとき cache_creation は 0 になる。
            by_ttl = sum(in_details.get(f"ephemeral_{ttl}_input_tokens") or 0 for ttl in ("5m", "1h"))
            info["cache_creation"] = by_ttl or in_details.get("cache_creation") or 0
            info["reasoning"] = out_details.get("reasoning") or 0
        else:
            llm_output = getattr(response, "llm_output", None) or {}
            legacy = llm_output.get("token_usage") or llm_output.get("usage") or {}
            if legacy:
                info["input"] = legacy.get("input_tokens") or legacy.get("prompt_tokens") or 0
                info["output"] = legacy.get("output_tokens") or legacy.get("completion_tokens") or 0

        meta = getattr(message, "response_metadata", None) or {}
        # status は、終わった理由を入れない形 (古い langchain-openai の Responses API) のための控え。
        info["finish"] = finish_from_metadata(meta) or meta.get("status")
        # モデル名: OpenAI / Anthropic は model_name、Gemini は model_version (model_name の版もある)。
        info["model"] = meta.get("model_name") or meta.get("model_version") or meta.get("model")
        if info["model"] is None:
            llm_output = getattr(response, "llm_output", None) or {}
            info["model"] = llm_output.get("model_name")
    except Exception:  # noqa: BLE001
        pass
    return info


def _format_llm_usage(info: dict[str, Any]) -> str:
    """_extract_llm_usage の結果を、step ログの末尾に足す ` key=value ...` へ整える。

    先頭の ``tokens=in:X/out:Y`` は従来の形のまま残し (grep や既存の読み手のため)、
    reasoning / cache / finish / model を後ろへ足す。取れなかった finish / model は ``-``。
    tokens が 1 つも読めなかった (usage が無い) ときは tokens 関連を出さない。
    """
    parts = []
    if info["input"] is not None:
        parts.append(f"tokens=in:{info['input']}/out:{info['output']}")
        parts.append(f"reasoning={info['reasoning'] or 0}")
        parts.append(f"cache_read={info['cache_read'] or 0}")
        parts.append(f"cache_creation={info['cache_creation'] or 0}")
    parts.append(f"finish={info['finish'] or '-'}")
    parts.append(f"model={info['model'] or '-'}")
    return " " + " ".join(parts)


# ─── Agent ツール呼び出し時の bubble.update ────────────────────────

class BubbleToolCallbackHandler:
    """Agent がツールを呼んだときに bubble.update を発行する LangChain コールバック。

    Sprint Axis D Block 3: HUD に「記憶検索中」「Web検索中」を動的表示。

    LangChain の CallbackManager が期待する属性 (ignore_chain, raise_error 等) を
    提供するため、必要最小限のプロトコルを実装する。
    BaseCallbackHandler を継承しないのは langchain_core の import を
    グラフ構築時まで遅延させるため。

    step は常に "searching" (V2 STEP_ORDER で統一)。
    text で bubble_messages.json のキャラ別メッセージを使い分ける:
    - retrieve_memory_tool → bubble_messages[character]["searching"]
    - web_search_tool → bubble_messages[character]["web_search"]
    """

    # LangChain CallbackManager が参照する属性 (BaseCallbackHandler 互換)
    ignore_llm = False
    ignore_retry = True
    ignore_chain = True
    ignore_agent = False
    ignore_retriever = True
    ignore_chat_model = False
    raise_error = False
    run_inline = False

    # ツール名 → bubble_messages.json のキー
    TOOL_MESSAGE_KEY: dict[str, str] = {
        "retrieve_memory_tool": "searching",
        "web_search_tool": "web_search",
        "ask_character_tool": "ask_character",
    }

    def __init__(
        self,
        character_slug: str,
        common: dict,
        status_manager: "CharacterStatusManager | None" = None,
        model: str = "",
        provider: str = "",
    ):
        self._character_slug = character_slug
        self._common = common
        # 原因究明ログ強化: LLM step エラー時に provider/model も併記するため保持。
        self._model = model
        self._provider = provider
        # Phase 0.5-B-α: ツール呼び出し時に Thinking → ToolCalling、終了時に
        # ToolCalling → Thinking を反映する。None 時は status 反映スキップ
        # (= 既存テスト互換、status_manager 未注入時の挙動維持)。
        self._status_manager = status_manager
        # Phase 0.5-F-6-f: Agent 内部 LLM step の境界観察用 (= hang 調査ログ強化)。
        # `on_chat_model_start` / `on_llm_end` で step 開始/完了を INFO 出力し、
        # tool 呼出後の継続 LLM step がどこで応答停止したかを再発時に追えるようにする。
        # 本応答の LLM step は 1 つずつ進む (同時に動くことがあるのは道具だけ) ので、単純な counter + t0 で十分。
        self._llm_step_count = 0
        self._llm_step_t0: float | None = None
        # 道具の run_id と、その子として走った「補助」LLM 呼び出し (run_id → 開始時刻)。
        # 導入セリフ (ask_character の中の call_llm) は LangChain が親のコールバックを
        # contextvars で子へ渡すため、caller の handler にも届く。道具の子として見分け、
        # 本応答の step 番号と集計から外す (補助として別の行にする)。
        self._tool_run_ids: set[Any] = set()
        self._aux_t0: dict[Any, float] = {}
        # ターンの集計 (TURN SUMMARY の元)。生成時 (= run_pipeline と同じ context) に掴んでおく。
        # WHY: コールバックがどのスレッドから呼ばれても、同じ集計へ足せる。None なら足さない。
        self._turn_stats = current_turn_stats()

    def detach_stats(self) -> None:
        """この handler が、以後 TurnStats へ足さないようにする。

        WHY: 時間切れで _run_agent が戻っても、Agent のスレッドは裏で走り続ける (止められない)。
        そのスレッドが後から step や tokens を足すと、すでに出した TURN SUMMARY や、次のターンの
        数字とずれる。_run_agent が戻る (成功でも失敗でも) 前に呼んで、足し算を止める。
        step のログ行はそのまま出る (原因調査に使うため)。
        """
        self._turn_stats = None

    # LangChain が呼び出すがこの handler では不要なコールバック (warning 抑制用)
    def on_chain_start(self, *args, **kwargs) -> None: pass  # noqa: E704
    def on_chain_end(self, *args, **kwargs) -> None: pass  # noqa: E704
    def on_llm_start(self, *args, **kwargs) -> None: pass  # noqa: E704

    def _is_aux_call(self, parent_run_id: Any) -> bool:
        """この LLM 呼び出しが、道具の実行の子 (= 補助) かどうか。

        WHY run_id の親子で見分けるか: モデル名で見分けると、導入セリフが本応答と同じ
        モデルのときに誤判定する。親が「道具の run」かどうかは、モデル設定に依らない。
        """
        return parent_run_id is not None and parent_run_id in self._tool_run_ids

    def on_chat_model_start(self, serialized, messages, **kwargs) -> None:
        """Agent 内部 LLM step 開始時の境界ログ (Phase 0.5-F-6-f)。

        Agent.invoke 内部で Chat model (ChatOpenAI/ChatAnthropic/ChatGoogleGenerativeAI)
        を呼ぶたびに発火する。tool 呼出後の継続 step (= tool 結果を統合して次の action を
        判断する LLM 呼出) もここを通る。hang 時の「どの step で停止したか」を
        ログから読み取るための強化。

        道具の中で走る LLM (導入セリフ等) は「補助」として別の行に出し、step 番号を進めない。
        """
        # messages は list[list[BaseMessage]] (= prompt 単位の list)。総 message 数を集計
        try:
            msg_count = sum(len(m) for m in messages) if messages else 0
        except Exception:  # noqa: BLE001
            msg_count = -1
        run_id = kwargs.get("run_id")
        if self._is_aux_call(kwargs.get("parent_run_id")):
            self._aux_t0[run_id] = time.monotonic()
            stats = self._turn_stats
            if stats is not None:
                stats.add_aux_start()
            logger.info(
                "Agent 補助 LLM 開始 [character=%s] msgs=%d",
                self._character_slug, msg_count,
            )
            return
        self._llm_step_count += 1
        stats = self._turn_stats
        if stats is not None:
            stats.add_step_start()
        logger.info(
            "Agent LLM step %d 開始 [character=%s] msgs=%d",
            self._llm_step_count, self._character_slug, msg_count,
        )
        self._llm_step_t0 = time.monotonic()

    def on_llm_end(self, response, **kwargs) -> None:
        """Agent 内部 LLM step 完了時の境界ログ (Phase 0.5-F-6-f)。

        `on_chat_model_start` 後に対応する完了ログ。latency_ms + token usage + finish +
        モデル名を出す (読み方は _extract_llm_usage)。
        hang 時はここまで到達せず、ログ末尾が `Agent LLM step N 開始` で止まる。
        補助 (道具の子の LLM) は run_id で見分け、「Agent 補助 LLM 完了」として出す。
        """
        run_id = kwargs.get("run_id")
        aux_t0 = self._aux_t0.pop(run_id, None) if run_id is not None else None
        is_aux = aux_t0 is not None
        t0 = aux_t0 if is_aux else self._llm_step_t0
        latency_ms = int((time.monotonic() - t0) * 1000) if t0 is not None else -1
        info = _extract_llm_usage(response)
        usage_info = _format_llm_usage(info)
        stats = self._turn_stats
        if stats is not None:
            if is_aux:
                stats.add_aux_end(info)
            else:
                stats.add_step_end(info, latency_ms)
        if is_aux:
            logger.info(
                "Agent 補助 LLM 完了 [character=%s] latency_ms=%d%s",
                self._character_slug, latency_ms, usage_info,
            )
            return
        logger.info(
            "Agent LLM step %d 完了 [character=%s] latency_ms=%d%s",
            self._llm_step_count, self._character_slug, latency_ms, usage_info,
        )

    def on_llm_error(self, error, **kwargs) -> None:
        """Agent 内部 LLM step エラー時のログ (Phase 0.5-F-6-f / timeout 強化)。

        TimeoutError / APITimeoutError / APIConnectionError 等を再発時に検知できる
        ようにする。timeout / retry 枯渇の原因究明用に、停止 step・step 開始からの
        経過秒・provider/model を併記する (= 「どの呼出が何秒で何の例外で落ちたか」)。
        """
        run_id = kwargs.get("run_id")
        aux_t0 = self._aux_t0.pop(run_id, None) if run_id is not None else None
        if aux_t0 is not None:
            logger.warning(
                "Agent 補助 LLM エラー [character=%s provider=%s model=%s] "
                "(開始から %.1fs): %s: %s",
                self._character_slug, self._provider or "?", self._model or "?",
                time.monotonic() - aux_t0, type(error).__name__, error,
            )
            return
        elapsed = (
            f"{time.monotonic() - self._llm_step_t0:.1f}s"
            if self._llm_step_t0 is not None else "unknown"
        )
        logger.warning(
            "Agent LLM step %d エラー [character=%s provider=%s model=%s] "
            "(step 開始から %s): %s: %s",
            self._llm_step_count, self._character_slug,
            self._provider or "?", self._model or "?", elapsed,
            type(error).__name__, error,
        )

    def on_chat_model_error(self, error, **kwargs) -> None:
        """Chat model エラー時のログ (= on_llm_error と同等、Phase 0.5-F-6-f)。"""
        self.on_llm_error(error, **kwargs)

    def on_tool_end(self, *args, **kwargs) -> None:
        """ツール呼び出し終了時の no-op (LangChain CallbackHandler 互換用)。

        【経緯】
        Phase 0.5-B-α commit 5 では「TOOL_CALLING → THINKING」を反映していたが、
        LangChain Agent が web_search 完了後に LLM 応答生成で hang する症状を観察
        (logs/runs/run_loop_20260508_{222342, 224907, 225127}.log)。
        実走 TAKE 1 (web_search 15936 chars) と TAKE 2 (web_search 2217 chars) の
        両方でフィラー無限ループが発生し、Phase 0.5-A 末尾 (= 同コードでこの実装が
        なかった) では同じ web_search サイズで正常応答していたことから、本実装の
        微妙なタイミング差が Agent の internal state machine に影響していると推定。

        【判断】
        commit 5 partial revert として on_tool_end を no-op に戻す
        (= Phase 0.5-A の挙動と同等)。他の状態反映経路 (= on_tool_start で TOOL_CALLING、
        _generation_node 入口で THINKING) は維持。

        【HUD dashboard への影響】
        「TOOL_CALLING のまま → 第 1 chunk 投入で TALKING に直接遷移」となり、
        「Tool 後の Thinking」の中間状態は視覚化されない。ただし TOOL_CALLING 自体が
        「考え中 / 検索中」相当の表示で十分機能するため実用上は問題なし。
        """
        pass

    def on_tool_start(self, serialized: dict, input_str: str, **kwargs) -> None:
        """ツール呼び出し開始時にbubble.updateを発行する。

        Phase 0.5-B-α: status_manager に ToolCalling 状態を反映する
        (= HUD で「ツール呼出中」表示の根拠データ)。
        """
        from .pipeline import _load_bubble_messages
        from .events import build_bubble_update
        from .bus import publish

        # 道具の run_id は、未知の道具で早く return する前に覚える。道具の中で走る LLM
        # (導入セリフ等) を、既知かどうかに依らず「補助」として見分けるため。
        tool_run_id = kwargs.get("run_id")
        if tool_run_id is not None:
            self._tool_run_ids.add(tool_run_id)

        tool_name = serialized.get("name", "")
        stats = self._turn_stats
        if stats is not None and tool_name:
            stats.add_tool(tool_name)
        msg_key = self.TOOL_MESSAGE_KEY.get(tool_name)
        if not msg_key:
            return  # 未知のツールは無視 (fail-open)

        # Phase 0.5-B-α: Thinking → ToolCalling 反映 (TOOL_MESSAGE_KEY に登録された
        # 既知ツールのみ。未知ツールは無視 = bubble.update も skip)。
        if self._status_manager is not None:
            self._status_manager.set_status(
                self._character_slug, CharacterStatus.TOOL_CALLING,
            )

        char_msgs = _load_bubble_messages().get(self._character_slug, {})
        text = char_msgs.get(msg_key, "検索中…")

        try:
            event = build_bubble_update(
                character=self._character_slug,
                step="searching",
                text=text,
                category="speech_status",  # Phase 0.5-E: ツール呼出中のステータス表示 (= bubble 3 系統分離)
                **self._common,
            )
            publish(event)
            logger.info("bubble.update(searching): tool=%s character=%s", tool_name, self._character_slug)
        except Exception as exc:
            logger.warning("bubble.update(searching) 失敗: %s", exc)


# ─── 公開 API ────────────────────────────────────────────────────

def run_graph(
    text: str,
    *,
    model: str,
    provider: str = "openai",
    context: str | None = None,
    system_prompt: str | None = None,
    run_metadata: dict | None = None,
    character_slug: str | None = None,
    common: dict | None = None,
    disable_tools: "list[str] | None" = None,
    status_manager: "CharacterStatusManager | None" = None,
) -> LLMResult:
    """
    utterance text を受け取り、LLMResult を返す。

    L2_ENABLE_TOOLS=true の場合は ReAct Agent を使用。
    それ以外は従来の単一ノード構成。

    Args:
        text:            発話テキスト
        model:           使用するモデル名
        provider:        LLM プロバイダ（"openai" / "google" / "anthropic"）
        context:         RAG で取得した参照テキスト（Agent モードでは未使用、レガシー互換用）
        system_prompt:   キャラクター別システムプロンプト（省略時は従来動作）
        run_metadata:    LangGraph config["metadata"] に渡す dict (optional)
        character_slug:  キャラクター slug (Agent モード時の bubble.update 用)
        common:          stream_id/session_id/trace_id dict (Agent モード時の bubble.update 用)
        disable_tools:   特定ツールを除外するリスト (= 案 W'-3 バグ 3 修正、案 A)。
                         例: ["ask_character"] で ask_character ツールを Agent に
                         登録しない。fallback パス専用 (= deadlock 回避)。

    Returns:
        LLMResult。Agent の道で諦めたとき (拒否、フォールバックも失敗) は、本文が空で degraded に
        劣化の種類が入った LLMResult (例外にはしない。_generation_node が定型句に置き換える)

    Raises:
        ImportError:  langgraph が未インストール
        RuntimeError: Graph が result を返さなかった場合 (ツール無効時の単一ノードの道)
    """
    # ログ強化 L-2: キャラ識別子を先頭に出して、どのターンの Graph 実行かパッと分かるように
    logger.info(
        "Graph 実行開始 [character=%s]: model=%s provider=%s tools=%s",
        character_slug or "?", model, provider, _is_tools_enabled(),
    )

    if _is_tools_enabled():
        started_at = time.monotonic()
        try:
            agent = _build_agent_graph(
                provider, model, system_prompt,
                character_slug=character_slug,
                disable_tools=disable_tools,
            )
        except Exception as exc:
            # 組み立て (モデルのクライアントや create_agent) の失敗も、Agent の失敗と同じくフォールバックへ流す。
            # WHY: SDK の更新でコンストラクタの引数の検証が厳しくなると、ここで例外になる。以前は run_graph の外へ
            #      抜け、run_loop の「Pipeline 失敗」でターンが無音のまま消えた。
            return _after_agent_failure(
                exc, text, model,
                provider=provider,
                system_prompt=system_prompt,
                character_slug=character_slug,
                main_turn=True,
                started_at=started_at,
            )
        if agent is not None:
            return _run_agent(
                agent, text, model,
                provider=provider,
                run_metadata=run_metadata,
                character_slug=character_slug,
                common=common,
                system_prompt=system_prompt,
                status_manager=status_manager,
                main_turn=True,
            )

    # 従来互換: 単一ノード構成
    graph = _build_simple_graph()
    initial_state: LLMGraphState = {
        "text": text,
        "model": model,
        "provider": provider,
        "context": context,
        "system_prompt": system_prompt,
        "result": None,
    }
    config = {"metadata": run_metadata} if run_metadata else None
    final_state = graph.invoke(initial_state, config)
    result = final_state["result"]
    if result is None:
        raise RuntimeError("Graph が LLMResult を返しませんでした")
    # ログ強化 L-2: 単一ノードフォールバック経路でもキャラ識別子を出す
    logger.info("Graph 実行完了 [character=%s]", character_slug or "?")
    stats = current_turn_stats()
    if stats is not None:
        stats.speaker = stats.speaker or character_slug
        stats.path = "simple"
        stats.add_call_llm_result(result)
    return result


def _get_agent_invoke_timeout() -> float:
    """agent.invoke 全体の壁時計上限(秒)を env から取得する。既定 90。

    WHY: per-request timeout (各 LLM 呼出) は HTTP stall を捕捉するが、Agent 内部の
    デッドロックや非 HTTP 系ハングは捕捉できない。本ガードは agent.invoke 全体に
    壁時計上限を課し、どんな原因でも必ず制御を返してフォールバック復帰させる最終防壁。

    既定 90s の根拠: 1 回の LLM 呼び出しは per-request の上限 (L2_LLM_TIMEOUT_SEC、既定 40s) で切れ、
    再試行は OpenAI の Agent が 0 回、ほかの提供元が L2_LLM_MAX_RETRIES (既定 1) 回なので、1 step の最悪は
    約 40s (OpenAI) / 約 80s (ほか)。90s はそれを上回りつつ、ハング時の dead air を抑える値。
    普段の step は数秒〜十数秒 (2026-11 の計測で、道具の結果を受けた次の step も多くは 16 秒以内)。
    なお Agent の経路は、環境変数の考える量 (L2_LLM_REASONING_EFFORT) を読まない (_get_llm_for_agent を参照)。
    llm.get_model_settings の表に行があるモデルは表の量、無いモデルはモデルの既定の量で考える。考えすぎた step は
    per-request の上限で切れ、フォールバックへ流れる。
    env (L2_AGENT_INVOKE_TIMEOUT_SEC) で調整可能。
    """
    return float(os.environ.get("L2_AGENT_INVOKE_TIMEOUT_SEC", "90"))


def _get_agent_recursion_limit() -> int:
    """Agent 1 回の step 数の上限を env から取得する。既定 25。

    WHY: create_agent の既定の上限は 9,999 で、応答が構造化出力の検証に落ち続けると、壁時計の打ち切り
    (L2_AGENT_INVOKE_TIMEOUT_SEC) の後も裏のスレッドが API を呼び続ける (preflight の偽サーバで 764 step、
    その間ずっと課金が続いた)。実測 (2026-11-14、logs/runs の 357 回) では、モデル呼び出しとツール呼び出しの
    合計は最大 7 で、LangGraph の数え方では最大 8 前後なので、25 は約 3 倍の余裕になる。
    超えると LangGraph が GraphRecursionError を送出し、_run_agent の except が単一ノードのフォールバックへ流す。
    env (L2_AGENT_RECURSION_LIMIT) で調整可能。
    """
    return int(os.environ.get("L2_AGENT_RECURSION_LIMIT", "25"))


def _invoke_agent_with_timeout(
    agent,
    input_data: dict,
    config: "dict | None",
    *,
    timeout_sec: float,
    character_slug: str | None,
    provider: str,
    model: str,
    handler: "BubbleToolCallbackHandler | None",
    session_id: str | None,
):
    """agent.invoke を別スレッドで実行し、壁時計 timeout で打ち切る (外側ガード)。

    timeout 到達時は組込 ``TimeoutError`` を送出する。呼出元 (_run_agent) の
    ``except Exception`` がこれを捕捉し、フォールバック (call_llm 単一ノード) に流して
    配信を自力復帰させる。

    制約 / 設計判断:
      - Python はスレッドを強制 kill できないため、timeout 後も orphan thread は
        裏で走り続け、Agent が自分で終わるまで LLM とツールを呼び続ける。止まるのは、
        step 数が recursion_limit (_run_agent が config に入れる L2_AGENT_RECURSION_LIMIT、
        既定 25) に達したときで、各 LLM 呼び出しには per-request timeout があるので、
        orphan の寿命と課金は「残りの step 数 × per-request timeout」で頭打ちになる。
        recursion_limit を渡さない呼び出し元では、create_agent の既定の 9,999 step まで
        止まらない。dispatcher は 1 ターン single-flight なので orphan が積み上がることはない。
      - orphan の返り値は future 放棄で破棄される。発話 (TTS/再生) は _run_agent の
        戻り値駆動で下流が行うため、orphan が最終応答を二重発話することはない。
      - agent.invoke 全体の再実行はしない (ask_character の導入セリフ + target 発話を
        二重再生してしまうため)。timeout 時は単一ノードへフォールバックのみ。
    """
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    # contextvars を worker thread へ明示的に引き継ぐ (copy_context)。
    # WHY: ThreadPoolExecutor の worker は呼出元の contextvars を複製しない。これをしないと
    # agent がツール内で呼ぶ ask_character が参照する contextvar (caller_slug / on_tts_chunk /
    # common / status_manager 等、ask_character.py:35-72) が worker thread で既定値に戻り、
    # 導入セリフ生成・協働先 TTS が丸ごとスキップされる (実走 run_loop_20260531_185642 で
    # caller=空 / on_tts_chunk=None による発話欠落を観測した regression)。
    # copy_context() は呼出元 (pipeline) スレッドで set 済みの全 contextvar を捕捉する。
    ctx = contextvars.copy_context()
    future = executor.submit(ctx.run, agent.invoke, input_data, config or None)
    try:
        return future.result(timeout=timeout_sec)
    except concurrent.futures.TimeoutError:
        # 原因究明ログ: どの LLM step で、step 開始から何秒経過して止まったか。
        step = handler._llm_step_count if handler is not None else -1
        step_elapsed = (
            f"{time.monotonic() - handler._llm_step_t0:.1f}s"
            if handler is not None and handler._llm_step_t0 is not None
            else "unknown"
        )
        logger.error(
            "Agent.invoke が %.0fs を超過 → 中断 [character=%s provider=%s model=%s]: "
            "最終到達 LLM step=%d (step 開始から %s 経過)。"
            "単一ノードにフォールバックします。",
            timeout_sec, character_slug or "?", provider, model, step, step_elapsed,
        )
        # orphan が ask_character 実行中だった場合、target の未投入 BG TTS を停止する
        # (= 中断したターンの協働応答が後から再生されるのを防ぐ)。
        if session_id:
            try:
                from .mcp_servers.ask_character import cancel_bg_tts
                cancelled = cancel_bg_tts(session_id)
                if cancelled:
                    logger.info(
                        "Agent.invoke timeout: ask_character BG TTS を %d 件キャンセル "
                        "[session=%s]", cancelled, session_id,
                    )
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "Agent.invoke timeout: cancel_bg_tts 失敗 [session=%s]: %s",
                    session_id, exc,
                )
        raise TimeoutError(
            f"agent.invoke が {timeout_sec:.0f}s を超過 "
            f"(character={character_slug}, last_step={step})"
        )
    finally:
        # orphan thread の終了は待たない (wait=False)。block すると timeout の意味が無い。
        executor.shutdown(wait=False)


# ─── Agent の応答の確かめ (空・打ち切り・拒否) と、失敗の後の始末 ───────────

# 出力の上限で切れたことを示す終わった理由 (OpenAI / Anthropic / Gemini)。preflight の点検と同じ集合。
_TRUNCATED_FINISH = frozenset({"length", "max_tokens", "MAX_TOKENS"})
# 拒否・安全上の停止を示す終わった理由。OpenAI の message.refusal は llm._finish_reason が "refusal" に読み替える。
# Gemini の RECITATION (引用の停止) なども、同じ入力で再試行しても同じく止まるので拒否に含める。
_REFUSAL_FINISH = frozenset({
    "refusal", "content_filter",
    "SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION", "IMAGE_SAFETY",
})


class _AgentRefused(RuntimeError):
    """Agent の応答が拒否だった。同じモデルで再試行しない (フォールバックへ流さない)。"""

    def __init__(self, message: str, finish: str | None) -> None:
        super().__init__(message)
        self.finish = finish


class _AgentNoReply(RuntimeError):
    """Agent の応答に読み上げられる本文が無かった (空、出力の上限で切れた、JSON の断片など)。フォールバックへ流す。"""


def _last_ai_message(messages: Any) -> Any:
    """messages の最後の AI メッセージを返す (ToolMessage などは飛ばす)。無ければ None。"""
    for msg in reversed(list(messages or [])):
        role = getattr(msg, "type", None) or getattr(msg, "role", "")
        if role in ("ai", "assistant"):
            return msg
    return None


def _message_finish(msg: Any) -> str | None:
    """AI メッセージの終わった理由 (読み方は llm.finish_from_metadata)。読めなければ None。"""
    return finish_from_metadata(getattr(msg, "response_metadata", None))


def _message_refused(msg: Any) -> bool:
    """AI メッセージが拒否かどうか。

    拒否の形: Anthropic は stop_reason=refusal、Gemini は finish_reason=SAFETY など、
    OpenAI は finish_reason が stop のまま additional_kwargs["refusal"] に拒否の文が入る
    (Responses API では、LangChain がそろえた綴りが refusal になる)。
    """
    if msg is None:
        return False
    if _message_finish(msg) in _REFUSAL_FINISH:
        return True
    extra = getattr(msg, "additional_kwargs", None)
    return isinstance(extra, dict) and isinstance(extra.get("refusal"), str) and bool(extra.get("refusal"))


def _raise_if_refused(msg: Any) -> None:
    """AI メッセージが拒否なら、_AgentRefused を投げる。"""
    if _message_refused(msg):
        finish = _message_finish(msg)
        raise _AgentRefused(f"モデルが応答を拒みました (finish_reason={finish or '-'})", finish)


def _spoken_text(text: str) -> str:
    """LLM の応答の文字列から、TTS が読み上げる本文を取り出す (_tts_node と同じ解釈)。

    構造化の応答 (JSON) は response を、そうでなければ文字列そのものを返す。解釈で例外が出たら
    (parser の想定外の失敗) 空文字を返す: _tts_node も同じ文字列で例外になり、読み上げられないため。
    emotion や speed の読めない値は parser が捨てるので、例外にならない。
    """
    from .tts import _parse_voicepeak_json

    try:
        return _parse_voicepeak_json(text)[0]
    except Exception:  # noqa: BLE001 - 本文があるかどうかだけを知りたい。読めないものは無いものとする
        return ""


def _is_list_repr(text: str) -> bool:
    """文字列が Python の list の repr かどうか ([{'type': 'thinking', ...}] など)。"""
    try:
        return isinstance(ast.literal_eval(text), list)
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return False


def _unspeakable_reason(spoken: str) -> str | None:
    """読み上げてはいけない本文なら理由を、読み上げてよければ None を返す。

    読み上げてはいけないもの (preflight の点検の判定と同じ考え方。どれも配信で読み上げてしまった形):
      - 空 ({"response": null} は parser が空文字にする)、または文字列の "None" (以前の parser が str(None) で作った形の備え)
      - { や ``` で始まる (切れた JSON や response の無い JSON が、解釈されずに素通りしたもの)
      - list の repr (thinking のブロックの list が文字列にされたもの)
      - 「エラー:」で始まる (道具のエラー文が本文に混ざったもの)

    Args:
        spoken: _spoken_text で取り出した本文

    Returns:
        理由 (ログに出す。JSON の断片なら、崩れの種類と位置も添える。本文は含めない)。読み上げてよければ None
    """
    stripped = spoken.strip()
    if not stripped or stripped == "None":
        return "本文が空です"
    if stripped.startswith(("{", "```")):
        from .tts import _read_answer_json

        why = _read_answer_json(stripped)[1]
        return f"JSON の断片です ({why})" if why else "JSON の断片です"
    if stripped.startswith("[") and _is_list_repr(stripped):
        return "list の repr です"
    if stripped.startswith("エラー:"):
        return "エラー文です"
    return None


def _degraded_result(model: str, kind: str, finish_reason: str, started_at: float) -> LLMResult:
    """本文を出せずに諦めたときの LLMResult (本文は空、degraded に劣化の種類)。"""
    return LLMResult(
        text="",
        model=model,
        input_tokens=0,
        output_tokens=0,
        latency_ms=int((time.monotonic() - started_at) * 1000),
        finish_reason=finish_reason,
        degraded=kind,
    )


def _after_agent_failure(
    exc: Exception,
    text: str,
    model: str,
    *,
    provider: str,
    system_prompt: str | None,
    character_slug: str | None,
    main_turn: bool,
    started_at: float,
) -> LLMResult:
    """Agent の道が失敗した後の始末。拒否なら再試行せず、それ以外は単一ノードのフォールバックで答える。

    ログは「Agent 実行失敗 [character=<slug>]: <理由>。」で始める (preflight と probe がこの文言で失敗を数える)。

    main_turn (本応答のターン、run_graph から) のとき:
      - 劣化を記録する。拒否は refusal、それ以外は agent_fallback (status は例外の HTTP status)
      - 諦めたとき (拒否、フォールバックも例外、フォールバックも拒否) は、例外にせず本文が空の LLMResult
        (degraded に種類) を返す。_generation_node が定型句に置き換える。以前はフォールバックの例外が
        run_loop の「Pipeline 失敗」まで抜け、ターンが無音のまま消えた
    main_turn でないとき (協働先の Agent。ask_character から): 劣化は記録しない (ask_character が
    collab_error を数える)。諦めたときは今までどおり例外を送出する (ask_character の失敗の道へ。
    協働先は定型句を話さない)。

    Args:
        exc:        Agent の道の例外 (_AgentRefused は拒否)
        started_at: Agent の道を始めた時刻 (time.monotonic)。諦めたときの latency_ms に使う
    """
    slug_tag = character_slug or "?"
    stats = current_turn_stats()
    if isinstance(exc, _AgentRefused):
        logger.error(
            "Agent 実行失敗 [character=%s]: %s。拒否なので同じモデルで再試行しません。",
            slug_tag, exc,
        )
        if stats is not None:
            stats.speaker = stats.speaker or character_slug
            stats.path = "agent"
        if not main_turn:
            raise exc
        degradation.record_failure("refusal", model=model)
        return _degraded_result(model, "refusal", exc.finish or "refusal", started_at)

    logger.error(
        "Agent 実行失敗 [character=%s]: %s。単一ノードにフォールバック。",
        slug_tag, exc,
    )
    if main_turn:
        degradation.record_failure("agent_fallback", model=model, status=degradation.http_status_of(exc))
    # フォールバック: 従来の単一ノード構成 (system_prompt を引き継ぐ)
    # ログ強化 L-3: caller_slug でログにキャラ識別を残す
    # provider は元のキャラの provider を使う (旧実装は "openai" 固定で、anthropic/
    # google キャラが timeout 時に OpenAI へ化けて口調/挙動が変わるバグだった)。
    if stats is not None:
        stats.speaker = stats.speaker or character_slug
        stats.path = "fallback"
    try:
        fallback = call_llm(
            text,
            model=model,
            provider=provider,
            system_prompt=system_prompt,
            caller_slug=character_slug,
        )
    except Exception as fallback_exc:
        if not main_turn:
            raise
        logger.error(
            "フォールバックも失敗しました [character=%s]: %s: %s。定型句で続けます。",
            slug_tag, type(fallback_exc).__name__, fallback_exc,
        )
        return _degraded_result(model, "agent_fallback", "error", started_at)
    if stats is not None:
        stats.add_fallback_result(fallback)
    if main_turn and fallback.finish_reason in _REFUSAL_FINISH and not fallback.text.strip():
        # Gemini の SAFETY は ProviderStrategy の読み取りで例外になり、ここで初めて拒否と分かる。
        logger.error(
            "フォールバックも拒否されました [character=%s] (finish_reason=%s)。定型句で続けます。",
            slug_tag, fallback.finish_reason,
        )
        degradation.record_failure("refusal", model=model)
        return replace(fallback, degraded="refusal")
    return fallback


def _run_agent(
    agent,
    text: str,
    model: str,
    *,
    provider: str = "openai",
    run_metadata: dict | None = None,
    character_slug: str | None = None,
    common: dict | None = None,
    system_prompt: str | None = None,
    status_manager: "CharacterStatusManager | None" = None,
    main_turn: bool = False,
) -> LLMResult:
    """ReAct Agent を実行し、LLMResult に変換する。

    Sprint Axis D Block 3:
    - TD-2 context wrapper 削除 (Agent が自分で retrieve_memory ツールを呼ぶため)
    - BubbleToolCallbackHandler でツール呼び出し時に bubble.update を発行

    応答の確かめ: 次の応答は「Agent 実行完了」の行より前に例外にし、「Agent 実行失敗」の道へ乗せる
    (_after_agent_failure を参照)。
      - 拒否 (stop_reason=refusal、SAFETY、OpenAI の refusal): 同じモデルで再試行しない
      - 読み上げられる本文が無い (空、JSON の断片など) / 出力の上限で切れた: 単一ノードのフォールバックで答える
    以前は空の応答 (推論で上限を使い切った OpenAI の length など) を成功として返し、ターンが無音になった。

    Args:
        main_turn: 本応答のターンなら True (run_graph が渡す)。劣化を記録し、諦めたときは例外でなく
                   本文が空の LLMResult (degraded 付き) を返す。協働先の Agent (ask_character) は False のまま
    """
    t0 = time.monotonic()

    # Agent への入力メッセージ (ツール判断は Agent + system_prompt のガイダンスに委ねる)
    input_data = {"messages": [{"role": "user", "content": text}]}

    # config 構築
    config: dict = {}
    if run_metadata:
        config["metadata"] = run_metadata
    # bubble.update コールバック (Agent がツールを呼んだとき HUD に動的表示)
    # Phase 0.5-B-α: status_manager を Handler に渡し、tool 起動/終了で
    # Thinking ↔ ToolCalling を反映できるようにする。
    handler: "BubbleToolCallbackHandler | None" = None
    if character_slug and common:
        handler = BubbleToolCallbackHandler(
            character_slug, common, status_manager=status_manager,
            model=model, provider=provider,
        )
        config["callbacks"] = [handler]

    # Phase 0.5-F-6-f: Agent.invoke 開始ログ (= hang 調査用)。
    # 入力 text を全文 (%r) で残す。これにより再発時に
    # 「LLM に何を渡した結果 hang したか」の証跡が確保される。改行は \n に
    # エスケープされて 1 行ログ化されるため、長文でも grep / tail で読みやすい。
    logger.info(
        "Agent.invoke 開始 [character=%s] text_len=%d text=%r",
        character_slug or "?", len(text), text,
    )

    try:
        # step 数の上限 (_get_agent_recursion_limit を参照)。超えると GraphRecursionError で下の except が
        # フォールバックへ流し、裏のスレッドもそこで止まる。try の中で読むのは、壊れた値でもターンを
        # フォールバックで続けるため (preflight --static が起動前に FAIL で知らせる)。
        config["recursion_limit"] = _get_agent_recursion_limit()
        # 外側の壁時計ガードで agent.invoke 全体を包む (= 非 HTTP 系ハングの最終防壁)。
        # timeout 時は TimeoutError を送出し、下の except がフォールバックへ流す。
        session_id = common.get("session_id") if common else None
        result = _invoke_agent_with_timeout(
            agent, input_data, config,
            timeout_sec=_get_agent_invoke_timeout(),
            character_slug=character_slug,
            provider=provider,
            model=model,
            handler=handler,
            session_id=session_id,
        )
        latency_ms = int((time.monotonic() - t0) * 1000)

        response_text = ""
        usage = {}
        source = "messages"

        # Phase 0.5-A フェーズ 8: 新 API (langchain.agents.create_agent) で
        # response_format=Pydantic を有効化した場合、最終応答が
        # state["structured_response"] に Pydantic インスタンスとして格納される。
        # これを優先的に取得し、JSON 文字列化して LLMResult.text に格納する。
        # 後段の _tts_node / _parse_voicepeak_json は llm_text を JSON として読むため、
        # 既存パイプラインは無変更で互換性を維持できる。
        structured = result.get("structured_response")
        if structured is not None:
            try:
                # Pydantic v2: model_dump_json で ASCII 非エスケープ JSON
                if hasattr(structured, "model_dump_json"):
                    response_text = structured.model_dump_json()
                elif hasattr(structured, "model_dump"):
                    import json as _json
                    response_text = _json.dumps(
                        structured.model_dump(), ensure_ascii=False,
                    )
                elif isinstance(structured, dict):
                    import json as _json
                    response_text = _json.dumps(structured, ensure_ascii=False)
                else:
                    # dump できない (Pydantic でも dict でもない) → messages フォールバック
                    raise TypeError(
                        "structured_response が dump 不可能 (型 ="
                        f" {type(structured).__name__})"
                    )
                source = "structured_response"
            except Exception as exc:  # noqa: BLE001
                # Phase 0.5-F-6-f: JSON 変換失敗の調査用に生 content を残す。
                # 「LLM が想定外フォーマットを返した → parse 失敗」の仮説検証用。
                # repr で長文も 1 行ログ化、300 文字で trim (= ログ膨張防止)。
                struct_type = type(structured).__name__
                struct_repr = repr(structured)
                if len(struct_repr) > 300:
                    struct_repr = struct_repr[:300] + f"...(truncated, total={len(repr(structured))} chars)"
                logger.warning(
                    "structured_response の JSON 変換失敗 → messages フォールバック: %s "
                    "(type=%s content=%s)",
                    exc, struct_type, struct_repr,
                )
                structured = None  # フォールバックに進む

        # フォールバック: messages の最後の AI メッセージから応答テキストを抽出
        # (response_format 未指定 / 構造化出力 fail-open / 旧 API 互換のため)
        # 最後の AI メッセージを探す（ToolMessage をスキップ）
        last_ai = _last_ai_message(result.get("messages", []))
        if structured is None and last_ai is not None:
            # content は文字列のことも、ブロックの list (Gemini、thinking つきの Anthropic) のこともある。
            # text のブロックだけを読む (llm.extract_text)。
            response_text = extract_text(getattr(last_ai, "content", ""))
            usage = getattr(last_ai, "usage_metadata", None) or {}

        # usage tokens は messages 内の最後の AIMessage から取得 (structured_response
        # 取得時でも同じ messages 配列に含まれている)
        if not usage:
            for msg in reversed(result.get("messages", [])):
                if getattr(msg, "type", None) in ("ai", "assistant") or \
                        getattr(msg, "role", "") in ("ai", "assistant"):
                    usage = getattr(msg, "usage_metadata", None) or {}
                    break

        # 空・打ち切り・拒否は、「Agent 実行完了」の行より前に例外にし、下の except の「Agent 実行失敗」の道へ乗せる。
        # WHY この順: preflight と probe は「Agent 実行完了」の行を成功として数える。読み上げられない応答を
        # 成功の行に残すと、点検が緑のまま配信で無音になる。
        finish = _message_finish(last_ai)
        if structured is None:
            _raise_if_refused(last_ai)
        problem = _unspeakable_reason(_spoken_text(response_text))
        if problem is not None:
            raise _AgentNoReply(f"読み上げられる本文がありません: {problem} (finish_reason={finish or '-'})")
        if structured is None and finish in _TRUNCATED_FINISH:
            raise _AgentNoReply(f"応答が出力の上限で切れました (finish_reason={finish})")

        # Phase 0.5-F-6-f: text 60 文字省略を廃止、全文を %r で出力。
        # 「LLM が返した JSON が想定外フォーマット → parse 失敗 → hang」仮説の
        # 検証用に、応答全文の証跡を残す。改行は %r で \n エスケープされて
        # 1 行ログ化されるため、長文でも grep / tail で読みやすい。
        # response_text の長さに関わらず全文を出す (= 数 KB 規模が想定上限)。
        logger.info(
            "Agent 実行完了 [character=%s]: latency_ms=%d source=%s text_len=%d text=%r",
            character_slug or "?", latency_ms, source, len(response_text),
            response_text,
        )
        if handler is not None:
            handler.detach_stats()
        stats = current_turn_stats()
        if stats is not None:
            stats.speaker = stats.speaker or character_slug
            stats.path = "agent"
            stats.source = source
        if main_turn:
            degradation.record_ok("agent_fallback")
            degradation.record_ok("refusal")
        return LLMResult(
            text=response_text,
            model=model,
            input_tokens=usage.get("input_tokens", 0),
            output_tokens=usage.get("output_tokens", 0),
            latency_ms=latency_ms,
            # 完全な応答 (読み上げられる本文があり、切れていない) なので stop に揃える。構造化の応答では
            # 最後のメッセージの理由が tool_calls / tool_use になるが、llm.final の読み手にとっては完全な応答。
            finish_reason="stop",
        )
    except Exception as exc:
        # 時間切れで残った Agent のスレッドが、後から TurnStats へ足さないようにする (フォールバックの前に止める)。
        if handler is not None:
            handler.detach_stats()
        return _after_agent_failure(
            exc, text, model,
            provider=provider,
            system_prompt=system_prompt,
            character_slug=character_slug,
            main_turn=main_turn,
            started_at=t0,
        )


# ═══════════════════════════════════════════════════════════════════
# Pipeline Graph (マルチノード) — routing → retrieval → generation → tts
# ═══════════════════════════════════════════════════════════════════


class PipelineGraphState(TypedDict):
    """パイプライングラフの状態。4 ノード間でデータを引き継ぐ。"""

    # 入力
    text: str
    common: dict                   # stream_id, session_id, trace_id
    speaker_hint: str | None
    utterance_meta: dict | None

    # 設定 (orchestrator が初期値を設定, routing ノードがキャラ別に上書き)
    use_real_llm: bool
    llm_provider: str
    llm_model: str
    enable_rag: bool
    rag_top_k: int
    kb_path: str
    use_real_tts: bool
    tts_provider: str
    tts_voice: str
    tts_speaker: str
    tts_output_dir: str
    system_prompt: str | None
    # 配信単位の文脈 (Markdown 本文)。run_loop / run_once 起動時に
    # stream_context.load_stream_context() で読み込まれた値が入る。
    # routing ノードで character の system_prompt にマージされ、
    # generation 以降は state["system_prompt"] 側で配信文脈を含んだ
    # 拡張プロンプトを参照する (この stream_context フィールド自体は
    # 配信中に再利用しない記録目的)。None なら配信文脈なしで動作。
    stream_context: str | None
    on_tts_chunk_ready: Any
    on_pose_ready: Any
    # Phase 0.5-A フェーズ 7: 挙手 BG LLM モードで True にすると、
    # _generation_node 内の bubble.update("answering") 発行を抑制する。
    # 通常応答は run_pipeline 経由で生成するときに graph.py 内で answering bubble
    # を発行するが、挙手の BG 先行生成では「承認時に run_loop が TTS 開始時刻と
    # 同期して bubble.update("answering") を発行する」設計のため、graph 側では
    # 抑制する必要がある (= 二重発行防止)。デフォルト False で既存挙動を維持。
    suppress_bubble_answering: bool
    # Phase 0.5-A 案 W'-3 + バグ 3 修正 (案 A): 特定の Agent ツールを除外する。
    # 例: ["ask_character"] で fallback パス時に ask_character ツールを Agent から
    # 除外し、並行する TTS 再生との deadlock を回避する (logs/runs/run_loop_20260508_181051.log
    # で観察されたハングの対処)。デフォルト None で全ツール有効 = 既存挙動。
    disable_tools: "list[str] | None"
    # Phase 0.5-B-α: 全キャラ状態を一元管理する CharacterStatusManager。
    # _generation_node が「LLM 推論中 = Thinking」、BubbleToolCallbackHandler が
    # 「ツール実行中 = ToolCalling」を反映するため、pipeline → graph で透過渡し。
    # None 時は status 反映スキップ (= 後方互換、テストで未注入時の挙動維持)。
    status_manager: "CharacterStatusManager | None"

    # ノード出力
    character_slug: str
    rag_context: str | None
    rag_used: bool
    retrieved_doc_ids: list[str]
    retrieval_latency_ms: int
    answer_mode: str
    llm_text: str
    llm_meta: dict
    tts_meta: dict
    # 失敗のとき (Agent も諦めた、話す本文が空) に _generation_node が選んだ定型句。普段は None。
    # {"kind": 劣化の種類, "text": 文面, "emotion": dict | None, "audio": キャッシュの WAV のパス | None}
    # _tts_node はこれがあると、本文を合成せずに定型句を鳴らす。
    degraded: "dict | None"
    events: Annotated[list[dict], operator.add]  # 各ノードで蓄積


# ─── ノード実装 ──────────────────────────────────────────────────


# 配信文脈をシステムプロンプトに重ねるときの見出し。
# 既存の "## 参照情報" (RAG context、llm.py で結合) と対称に配置することで、
# キャラ素体 → 本日の配信 → 参照情報 という3層の同心円構造を作る。
# 順序の意味: 普遍 (キャラ人格) → 当日の前提 → 今ターンの動的情報。
_STREAM_CONTEXT_HEADING = "## 本日の配信"
_CURRENT_DATETIME_HEADING = "## 現在日時"


def _format_jp_date(now) -> str:
    """datetime を「YYYY年M月D日」表記にする (鮮度判断の基準として LLM に渡す)。"""
    return f"{now.year}年{now.month}月{now.day}日"


def _compose_system_prompt(
    character_prompt: str | None,
    stream_context: str | None,
    now=None,
) -> str | None:
    """
    キャラクター素体プロンプトに配信文脈 + 現在日時を重ねた拡張 system_prompt を返す。

    Args:
        character_prompt: load_system_prompt() の戻り値 (キャラ素体)。
        stream_context:   stream_context.load_stream_context() の戻り値。
                          None / 空文字列なら結合せずキャラ素体をそのまま返す。
        now:              現在日時 (datetime)。指定すると "## 現在日時" ブロックを末尾に
                          重ね、LLM に「今」を伝える (情報の鮮度判断の基準)。**None なら
                          従来どおり日時を足さない** (後方互換: 既存呼出/テストを壊さない)。

    Returns:
        結合済みプロンプト。全て None / 空なら None。

    結合フォーマット (now 指定時):
        <キャラ素体>

        ---

        ## 本日の配信

        <stream_context>

        ---

        ## 現在日時

        現在は YYYY年M月D日 です。…

    【WHY: 順序】
        キャラ素体 (上位・不変) → 配信文脈 (中位・配信単位) → 現在日時 (配信単位) という
        同心円構造を作る。LLM の attention 順序効果を踏まえると、安定した情報を上に置くと
        一貫した応答になりやすい。後段 llm.py で "## 参照情報" (RAG, ターン単位) が末尾に
        追加されるため、最終的に「不変 → 配信単位 → ターン単位」の層になる。

    【WHY: 現在日時を入れる】
        irodori 等のキャラは検索 (web_search) をするが、現在日付を知らないと学習カットオフの
        記憶を最新と思い込み、鮮度の低い情報を答えてしまう (実走で観測)。"今" を明示して
        research Skill の鮮度ガードレールが機能する前提を与える。
    """
    # 素体 + 配信文脈 (従来ロジック)
    if not stream_context:
        composed = character_prompt
    elif not character_prompt:
        # キャラ素体が無い (FileNotFoundError 等) ケースも配信文脈は見出し付きで効かせる。
        composed = f"{_STREAM_CONTEXT_HEADING}\n\n{stream_context}"
    else:
        composed = (
            f"{character_prompt}\n\n---\n\n{_STREAM_CONTEXT_HEADING}\n\n{stream_context}"
        )

    # 現在日時ブロック (now 指定時のみ。鮮度判断の基準を LLM に与える)
    if now is None:
        return composed
    date_block = (
        f"{_CURRENT_DATETIME_HEADING}\n\n"
        f"現在は{_format_jp_date(now)}です。"
        f"情報の鮮度 (特に検索時) はこの日付を基準に判断してください。"
    )
    if not composed:
        return date_block
    return f"{composed}\n\n---\n\n{date_block}"


def _routing_node(state: PipelineGraphState) -> dict:
    """ルーティングノード: キャラクター決定 + utterance.final 発行。"""
    from .bus import publish_best_effort
    from .pipeline import _publish_bubble
    from .router import route
    from .characters import get_character, load_system_prompt
    from .events import build_utterance_final
    from .debug import write_stt_output

    text = state["text"]
    common = state["common"]

    # キャラクター決定
    decision = route(text, name_hint=state["speaker_hint"])
    character = get_character(decision.speaker)
    try:
        character_prompt = load_system_prompt(character)
    except FileNotFoundError:
        logger.warning(
            "システムプロンプトが見つかりません: %s。プロンプトなしで続行。",
            character.system_prompt_file,
        )
        character_prompt = None

    # 配信文脈 (run_loop 起動時にロードされ state に乗っている) + 現在日時を重ねる。
    # 配信文脈なし or キャラ素体読み込み失敗時も _compose_system_prompt が
    # 適切に処理する (後方互換)。now で「今」を渡し、検索時の鮮度判断の基準を与える。
    from datetime import datetime as _datetime
    system_prompt = _compose_system_prompt(
        character_prompt, state.get("stream_context"), now=_datetime.now()
    )

    updates: dict = {
        "character_slug": character.slug,
        "system_prompt": system_prompt,
        "tts_provider": character.tts_provider,
        "tts_voice": character.tts_voice,
        "tts_speaker": character.slug,
    }
    # キャラクター固有の LLM 設定があれば上書き
    if getattr(character, "llm_model", ""):
        updates["llm_provider"] = character.llm_provider
        updates["llm_model"] = character.llm_model

    # utterance.final 発行
    utt_kwargs: dict[str, Any] = state["utterance_meta"] or {}
    utt = build_utterance_final(text=text, seq=0, **utt_kwargs, **common)
    # Redis が落ちていても声を止めない (L2_BUS_FAIL_OPEN。bus.publish_best_effort を参照)。
    publish_best_effort(utt)
    write_stt_output(text, state["utterance_meta"])

    # bubble: thinking (Sprint Axis D Block 3: "searching" は Agent ツール呼び出し時に動的発行)
    _publish_bubble("thinking", character.slug, common, links=[utt["event_id"]])

    updates["events"] = [utt]
    return updates


def _build_retriever_from_env(
    kb_path: str,
    stream_id: str | None = None,
    exclude_event_ids: list[str] | None = None,
):
    """
    env 変数に応じて Retriever を構築する。

    - L2_USE_C2_RETRIEVER=false (default) → LocalRetriever 単独 (既存動作)
    - L2_USE_C2_RETRIEVER=true →
        CompositeRetriever([
            LocalRetriever,                          # seed corpus
            C2Retriever(primary),                    # LIKE 検索 (L2_C2_URL)
            RecentC2Retriever(primary, scope),       # 時系列リコール (L2_USE_C2_RECENT=true)
            C2Retriever(readonly),                   # LIKE 検索 (L2_C2_URL_READONLY, optional)
        ])

    【プロファイル分離設計】
    dev プロファイルから prod のデータを read-only で参照するための仕組み。
    - prod モード: L2_C2_URL のみ設定 → 書き込む先 = 読む先 = prod C2 (1 本)
    - dev モード:  L2_C2_URL=dev-c2 + L2_C2_URL_READONLY=prod-c2
                   → 書き込みは dev のみ、読みは dev+prod 両方

    【RecentC2Retriever のスコープ】 (L2_C2_RECENT_SCOPE)
    - global (default): stream_id を渡さず全ストリーム横断で直近 N 件を取得。
      新しい run_loop セッションでも過去セッションの会話を参照できる
      (セッションまたぎメモリ)。
    - session: 現ターンの stream_id に限定。同じ run_loop 内の発話のみ参照
      (セッション内メモリ)。

    【RecentC2Retriever は primary のみ】
    RecentC2Retriever は readonly C2 には呼ばない
    (readonly は prod を想定しており、dev セッションのデータが存在しないため)。

    【exclude_event_ids】
    現ターンの utterance.final.event_id を渡すことで、
    自己参照 (ナルシシスティック RAG) を防止する。
    C2Retriever / RecentC2Retriever 両方に同じ list を渡す。

    関連 env:
        L2_USE_C2_RETRIEVER        — C2Retriever を Composite に組み込むか (default: false)
        L2_C2_URL                  — 主 C2 のベース URL (default: http://127.0.0.1:8100)
        L2_C2_URL_READONLY         — 副 C2 のベース URL (dev プロファイル用、空なら無効)
        L2_C2_RETRIEVER_TOP_K      — C2Retriever 単独の取得件数 (default: 3)
        L2_C2_RETRIEVER_BUDGET_MS  — C2 HTTP タイムアウト ms (default: 800)
        L2_USE_C2_RECENT           — RecentC2Retriever を追加するか (default: true)
        L2_C2_RECENT_TOP_K         — RecentC2Retriever の取得件数 (default: 10)
        L2_C2_RECENT_SCOPE         — 検索範囲 (default: global)
                                      global  = 全ストリーム横断 (セッションまたぎメモリ)
                                      session = 現ストリームのみ (セッション内メモリ)

    詳細: docs/design/lab-lounge-retriever.md
    """
    from .retriever import LocalRetriever

    use_c2 = os.environ.get("L2_USE_C2_RETRIEVER", "false").lower() == "true"
    if not use_c2:
        return LocalRetriever(kb_path)

    from .retriever import C2Retriever, CompositeRetriever, RecentC2Retriever
    # WHY: C2 は IPv4 の loopback だけで待ち受ける。localhost だと ::1 を先に試して約 2 秒失い、
    #      RAG の予算（既定 800 ms）を超えて検索なしに落ちる。
    c2_url = os.environ.get("L2_C2_URL", "http://127.0.0.1:8100")
    c2_url_readonly = os.environ.get("L2_C2_URL_READONLY", "").strip()
    c2_top_k = int(os.environ.get("L2_C2_RETRIEVER_TOP_K", "3"))
    c2_budget_s = float(os.environ.get("L2_C2_RETRIEVER_BUDGET_MS", "800")) / 1000
    use_recent = os.environ.get("L2_USE_C2_RECENT", "true").lower() == "true"
    recent_top_k = int(os.environ.get("L2_C2_RECENT_TOP_K", "10"))  # TD-8: 5→10 (会話メモリは高リコール必要)
    recent_scope = os.environ.get("L2_C2_RECENT_SCOPE", "global").strip().lower()
    if recent_scope not in ("global", "session"):
        logger.warning(
            "L2_C2_RECENT_SCOPE に未知の値 '%s' を指定、global にフォールバック",
            recent_scope,
        )
        recent_scope = "global"

    retrievers: list = [
        LocalRetriever(kb_path),
        C2Retriever(
            c2_url,
            top_k=c2_top_k,
            timeout_s=c2_budget_s,
            exclude_event_ids=exclude_event_ids,
        ),
    ]

    # RecentC2Retriever のスコープ決定
    if use_recent:
        if recent_scope == "session":
            # セッション内メモリ: stream_id 指定。なければ追加しない
            if stream_id:
                retrievers.append(
                    RecentC2Retriever(
                        c2_url,
                        stream_id=stream_id,
                        top_k=recent_top_k,
                        timeout_s=c2_budget_s,
                        exclude_event_ids=exclude_event_ids,
                    )
                )
                recent_marker = "+Recent(session)"
            else:
                recent_marker = ""
        else:
            # global: stream_id を渡さず全ストリーム横断
            retrievers.append(
                RecentC2Retriever(
                    c2_url,
                    stream_id=None,
                    top_k=recent_top_k,
                    timeout_s=c2_budget_s,
                    exclude_event_ids=exclude_event_ids,
                )
            )
            recent_marker = "+Recent(global)"
    else:
        recent_marker = ""

    if c2_url_readonly:
        retrievers.append(
            C2Retriever(
                c2_url_readonly,
                top_k=c2_top_k,
                timeout_s=c2_budget_s,
                exclude_event_ids=exclude_event_ids,
            )
        )
        # readonly に対する Recent は呼ばない (別 C2 インスタンスのスコープのため)

    readonly_marker = f" + C2(readonly={c2_url_readonly})" if c2_url_readonly else ""
    logger.info(
        "CompositeRetriever 構築: Local + C2(primary=%s%s)%s (top_k=%d/recent=%d budget_s=%.3f)",
        c2_url, recent_marker, readonly_marker, c2_top_k, recent_top_k, c2_budget_s,
    )

    return CompositeRetriever(retrievers)


def _retrieval_node(state: PipelineGraphState) -> dict:
    """検索ノード: RAG 検索 (無効時はスキップ)。

    いまのグラフには入っていない (記憶の検索は、話し手が道具 retrieve_memory を呼んだときだけ動く)。
    """
    import time
    from .pipeline import _publish_bubble
    from .debug import write_retrieval

    common = state["common"]
    utt_event_id = state["events"][0]["event_id"]

    if not state["enable_rag"]:
        _publish_bubble("thinking", state["character_slug"], common, links=[utt_event_id])
        return {
            "rag_context": None,
            "rag_used": False,
            "retrieved_doc_ids": [],
            "retrieval_latency_ms": 0,
            "answer_mode": "fallback",
        }

    # RAG 有効
    rag_context: str | None = None
    rag_used = False
    retrieved_doc_ids: list[str] = []
    retrieval_latency_ms = 0
    answer_mode = "fallback"

    try:
        # 現ターンの utterance.final.event_id を exclude に渡してナルシシスティック RAG を防ぐ
        retriever = _build_retriever_from_env(
            state["kb_path"],
            stream_id=common.get("stream_id"),
            exclude_event_ids=[utt_event_id] if utt_event_id else None,
        )
        t0 = time.monotonic()
        docs = retriever.retrieve(state["text"], top_k=state["rag_top_k"])
        retrieval_latency_ms = int((time.monotonic() - t0) * 1000)
        if docs:
            rag_context = "\n\n---\n\n".join(d.text for d in docs)
            retrieved_doc_ids = [d.doc_id for d in docs]
            retrieval_scores = [d.score for d in docs]
            rag_used = True
            answer_mode = "grounded"
            logger.info(
                "RAG 検索完了: latency_ms=%d docs=%d ids=%s",
                retrieval_latency_ms, len(docs), retrieved_doc_ids,
            )
        else:
            retrieval_scores = []
        write_retrieval(retrieved_doc_ids, retrieval_scores, retrieval_latency_ms, rag_enabled=True)
    except Exception as exc:  # noqa: BLE001
        logger.warning("RAG 検索失敗 (fallback): %s", exc)
        write_retrieval([], [], retrieval_latency_ms, rag_enabled=True)

    _publish_bubble("thinking", state["character_slug"], common, links=[utt_event_id])

    return {
        "rag_context": rag_context,
        "rag_used": rag_used,
        "retrieved_doc_ids": retrieved_doc_ids,
        "retrieval_latency_ms": retrieval_latency_ms,
        "answer_mode": answer_mode,
    }


def _generation_node(state: PipelineGraphState) -> dict:
    """生成ノード: LLM 呼び出し + llm.final 発行。

    Sprint Axis D Block 3:
    - retrieve_memory ツール用の contextvars をセットしてから Agent 実行
    - Agent がツールを自律判断 (retrieve_memory / web_search / なし)
    - rag_used / answer_mode は Agent 実行後に事後判定

    失敗のとき (run_graph が諦めた結果を返した、または話す本文が空・JSON の断片など) は、本文の代わりに
    キャラの定型句 (filler.select_degraded_line) を話す。llm.final には定型句の文面を載せ、
    answer_mode="degraded" で区別する。本文が空だった種類は empty_response として帯に数える。
    以前は空の本文をそのまま合成し、ターンが無音になった。
    """
    from .bus import publish_best_effort
    from .pipeline import _publish_bubble
    from .events import build_llm_final
    from .observability import build_run_metadata
    from .debug import write_llm_prompt, write_llm_response

    text = state["text"]
    common = state["common"]
    utt_event_id = state["events"][0]["event_id"]
    degraded: dict | None = None

    if state["use_real_llm"]:
        # Phase 0.5-B-α: LLM 推論開始 → Thinking 反映 (HUD 用)。
        # WHY: graph 内で反映することで run_pipeline (通常応答) と
        # run_pipeline_llm_only (BG LLM) 両経路を 1 箇所でカバー。run_loop 側に
        # 分散させると経路ごとに反映漏れが発生しやすい。state.get で None
        # フォールバック (status_manager 未注入時は no-op、後方互換)。
        #
        # Phase 0.5-B-α 修正 (commit 8): BG LLM パス (suppress_bubble_answering=True)
        # では Thinking 反映をスキップ。挙手 BG 経路では Raisehand 状態を承認まで
        # 維持して、HUD dashboard で「挙手中」を視覚化するため。実走
        # logs/runs/run_loop_20260508_231134.log で sakura/mimi が
        # ready→raisehand→thinking と 0.3 秒以内に Thinking に上書きされ、ダッシュ
        # ボードを見たときには既に Thinking 表示になっていた症状への対処。
        # 承認後は run_loop 側で Talking に直接上書き (Raisehand → Ready → Talking)。
        # 通常応答ターン (suppress_bubble_answering=False) では従来通り Thinking 反映。
        _gen_status_manager = state.get("status_manager")
        if (
            _gen_status_manager is not None
            and state.get("character_slug")
            and not state.get("suppress_bubble_answering")
        ):
            _gen_status_manager.set_status(
                state["character_slug"], CharacterStatus.THINKING,
            )

        # Sprint Axis D Block 3: retrieve_memory ツール用のセッションコンテキストをセット
        if _is_rag_enabled():
            from .mcp_servers.retrieve_memory import set_retrieval_context
            set_retrieval_context(
                stream_id=common.get("stream_id"),
                exclude_event_ids=[utt_event_id],
            )

        # Phase 3: ask_character ツール用のコンテキストをセット
        # on_pose_ready は target 応答の pose を target キャラの chunk 1 再生
        # 直前に切り替えるためのコールバック。caller の最終応答 pose 切替と
        # 同じ仕組み (= playback worker の _pending_pose 経由) を target にも
        # 適用する。
        # Phase 0.5-B-β-1 commit 4: status_manager も注入することで、ask_character
        # 内部で target キャラの THINKING/TALKING/READY を HUD dashboard
        # (V2 /status) に反映できるようにする。Phase 0.5-B-α では caller のステータス
        # 反映 (= graph._generation_node / _tts_node) のみ実装されており、target は
        # 未配線で HUD カードが READY のままだった穴を埋める。
        from .mcp_servers.ask_character import set_ask_character_context
        set_ask_character_context(
            on_tts_chunk=state["on_tts_chunk_ready"],
            tts_output_dir=state["tts_output_dir"],
            common=common,
            caller_slug=state["character_slug"],
            on_pose_ready=state.get("on_pose_ready"),
            status_manager=_gen_status_manager,
            stream_context=state.get("stream_context"),
        )

        _run_meta = build_run_metadata(
            stream_id=common["stream_id"],
            session_id=common["session_id"],
            trace_id=common["trace_id"],
        )
        # user message に「ルカからの発言」prefix を付ける。これがないと caller LLM が
        # user message の発話者を「アビスメイト」(視聴者) と推測してしまうケースがある
        # (特に system_prompt でアビスメイト言及が多い sakura で顕著)。明示的に
        # 「ルカからの発言」と渡すことで、各キャラの system_prompt にある
        # 「ルカを『ルカさん』と呼ぶ」等の指示が確実に効くようになる。
        # 例外: text が既に「ルカ」で始まる、もしくは明示的に「アビスメイトから」等と
        # ある場合はそのまま (= ユーザー側で発話者を明示している)。
        if text and not text.startswith("[") and "アビスメイト" not in text[:30]:
            tagged_text = f"[ルカからの発言]\n{text}"
        else:
            tagged_text = text
        write_llm_prompt(tagged_text, None)
        _llm_result = run_graph(
            tagged_text,
            model=state["llm_model"],
            provider=state["llm_provider"],
            system_prompt=state["system_prompt"],
            run_metadata=_run_meta,
            character_slug=state["character_slug"],
            common=common,
            # バグ 3 修正 (案 A): fallback パスでは disable_tools=["ask_character"] が
            # 指定される。state.get で None フォールバック (= 既存挙動互換)。
            disable_tools=state.get("disable_tools"),
            # Phase 0.5-B-α: status_manager を Agent / BubbleToolCallbackHandler に
            # 透過渡し。tool 起動時の Thinking ↔ ToolCalling 反映に使う。
            status_manager=_gen_status_manager,
        )
        write_llm_response(_llm_result.text)
        llm_text = _llm_result.text
        llm_meta: dict[str, Any] = dict(
            model=_llm_result.model,
            input_tokens=_llm_result.input_tokens,
            output_tokens=_llm_result.output_tokens,
            latency_ms=_llm_result.latency_ms,
            finish_reason=_llm_result.finish_reason,
        )
        degraded = _degraded_line_for(state["character_slug"], _llm_result)
        if degraded is not None:
            llm_text = degraded["text"]
    else:
        llm_text = f"ダミー応答: {text}"
        llm_meta = {}

    # 定型句のときだけ answer_mode="degraded" (既存の項目の新しい値)。普段のターンの llm.final は今までどおり。
    answer_mode = {"answer_mode": "degraded"} if degraded is not None else {}
    # ログ強化 L-2: payload に character を含めて bus ログ + V2 受信側で識別容易に
    llm = build_llm_final(
        text=llm_text, seq=1, links=[utt_event_id],
        character=state["character_slug"],
        **llm_meta, **answer_mode, **common,
    )
    # Redis が落ちていても、この後の TTS へ進む (L2_BUS_FAIL_OPEN)。
    publish_best_effort(llm)

    # Phase 0.5-A フェーズ 7: BG LLM モード (挙手の先行生成) では、承認時に run_loop
    # が TTS 開始時刻と同期して bubble.update("answering") を発行する。graph 側で
    # 発行すると二重発行になるので、suppress_bubble_answering=True で抑制する。
    if not state.get("suppress_bubble_answering", False):
        _publish_bubble("answering", state["character_slug"], common, links=[llm["event_id"]])

    update: dict[str, Any] = {
        "llm_text": llm_text,
        "llm_meta": llm_meta,
        "degraded": degraded,
        "events": [llm],
    }
    if degraded is not None:
        update["answer_mode"] = "degraded"
    return update


def _degraded_line_for(character_slug: str, result: LLMResult) -> dict | None:
    """本文の代わりに定型句を話すべきなら、その定型句 (PipelineGraphState["degraded"] の形) を返す。

    定型句にする場合:
      - result.degraded がある (run_graph が拒否やフォールバックの失敗で諦めた。帯は記録済み)
      - 話す本文が読み上げられない (空、None、JSON の断片、list の repr、エラー文)。empty_response として帯に数える
    それ以外は None (本文をそのまま話す。empty_response の帯は回復する)。

    [degraded] の節が無いキャラは文面が空になり、_tts_node は音なしで続ける (ログと帯だけ)。
    """
    kind = result.degraded
    if kind is None:
        problem = _unspeakable_reason(_spoken_text(result.text))
        if problem is None:
            degradation.record_ok("empty_response")
            return None
        kind = "empty_response"
        logger.warning(
            "話す本文がありません [character=%s]: %s (finish_reason=%s)。定型句で続けます。",
            character_slug or "?", problem, result.finish_reason,
        )
        degradation.record_failure("empty_response", model=result.model)
    return _pick_degraded_line(character_slug, kind)


def _pick_degraded_line(character_slug: str, kind: str) -> dict:
    """キャラの定型句を 1 つ選び、PipelineGraphState["degraded"] の形にして返す。

    Returns:
        {"kind", "text", "emotion", "audio"}。[degraded] の節が無いキャラは text が空 (音なしで続ける)
    """
    from .filler import select_degraded_line

    line = select_degraded_line(character_slug) if character_slug else None
    if line is None:
        logger.warning(
            "定型句がありません [character=%s] (data/filler_phrases/<slug>.txt に [degraded] の節を足してください)。"
            "音なしで続けます。",
            character_slug or "?",
        )
        return {"kind": kind, "text": "", "emotion": None, "audio": None}
    logger.info("定型句で続けます [character=%s]: kind=%s text=%r", character_slug, kind, line.text)
    return {
        "kind": kind,
        "text": line.text,
        "emotion": line.emotion,
        "audio": str(line.audio) if line.audio is not None else None,
    }


def _tts_node(state: PipelineGraphState) -> dict:
    """TTS ノード: OBS 立ち絵切り替え + 音声合成 + tts.done 発行。

    失敗のとき:
      - _generation_node が定型句を選んでいれば (state["degraded"])、本文を合成せずに定型句を鳴らす
        (前もって作った WAV。無ければ文面を合成する)
      - ただし、話し手の声が地上に届いていない間は、前もって作った定型句も鳴らさない (_speak_degraded_line)
      - 見張る声 (irodori と VOICEVOX) の合成が失敗し、再生の列 (on_tts_chunk_ready) があれば、話し手の定型句は
        鳴らさない (届かないはずの人の声が鳴ってしまう)。届かなかった文をカードに残し、決まった役が声で知らせる
        (_tell_lost_voice)。途中で切れたときは、カードの印だけ
      - それ以外の合成の失敗 (見張らない声、読めない応答、再生の列が無い呼び方) は、定型句の WAV を合成せずに
        鳴らす (同じ TTS をもう一度待たない)。WAV が無ければ音なしで続ける (ログと帯だけ)
      - 帯は、見張る声なら合成の入口が voice_paths に渡して出し、見張らない声 (VOICEPEAK など) だけ、ここで
        tts_error に数える
    不調が直ったことは、ここでは言わない。そのターンの声が全部鳴り終わってから run_loop が鳴らす。
    以前は _tts_node に try が無く、合成の例外がターンを「Pipeline 失敗」で落とした。

    tts.done は 1 ターンに 1 つで、実際に話した人のもの:
      - 普段は話し手。text は今までどおり LLM の応答の文字列 (構造化の応答は JSON のまま)
      - 定型句を鳴らしたときは、定型句の文面
      - ほかの人が知らせたときは、character も text も知らせた人のもの
      - 途中で切れたときは、再生の列に入った所までの文。だれも話さなかったときは空 (聞こえなかった文面を載せない)
    """
    from .bus import publish_best_effort
    from .events import build_tts_done
    from .tts import _parse_voicepeak_json
    from .obs import set_pose

    common = state["common"]
    llm_text = state["llm_text"]
    llm_event_id = state["events"][1]["event_id"]
    character_slug = state["character_slug"]
    done_character = character_slug  # tts.done に載せる、実際に話した人
    degraded = state.get("degraded")
    spoken_text = llm_text
    tts_meta: dict[str, Any]

    # LLM JSON 応答から response 本文 + pose を抽出
    # on_pose_ready コールバックがあれば遅延適用 (本命応答の再生開始タイミングで切替)
    # なければ従来通り即時切替 (run_once.py 等の互換性)
    # WHY try: parser の想定外の失敗に備える (emotion や speed の読めない値は parser が捨てるので、例外にならない)。
    #      同じ文字列は合成でも落ちるので、ここでは本文なしとして続け、下の合成の失敗の道 (定型句) へ流す。
    parse_error: Exception | None = None
    try:
        response_text, _, _, pose_value = _parse_voicepeak_json(llm_text)
    except Exception as exc:  # noqa: BLE001
        parse_error = exc
        response_text, pose_value = "", None
    if state.get("on_pose_ready"):
        state["on_pose_ready"](character_slug, pose_value or "neutral")
    else:
        set_pose(character_slug, pose_value or "neutral")

    # Phase 0.5-B-α (commit 9): TTS 合成開始 → Talking 反映 (HUD 用、ルカ要件)。
    # WHY: graph 内で full LLM response (= response_text) + 立ち絵 (= pose_value) を
    # 取得済み。run_loop の chunk 1 投入時点では chunk_text (= 最初の chunk のみ、
    # 数文程度) しか取れず、HUD dashboard で発話全文を表示するルカ要件を満たせない。
    # graph._tts_node 内で集約して反映することで、metadata={"pose", "text"} に
    # full response を含められる。run_loop._on_tts_chunk の Talking 反映は本 commit
    # で削除し、graph 側に集約 (= 重複 publish 回避)。
    # WHY suppress_bubble_answering=True (= 挙手 BG パス) では skip: BG パスでは
    # run_pipeline_llm_only 経由で _tts_node を通らないため理論上ここには来ないが、
    # 念のため安全側で skip (= 挙手承認応答経路は run_loop の
    # _spawn_handraise_response_playback で別途 Talking 反映する設計を維持)。
    status_manager = state.get("status_manager")
    if (
        status_manager is not None
        and character_slug
        and not state.get("suppress_bubble_answering")
    ):
        talking_metadata: dict[str, Any] = {}
        if pose_value:
            talking_metadata["pose"] = pose_value
        if response_text:
            talking_metadata["text"] = response_text
        status_manager.set_status(
            character_slug, CharacterStatus.TALKING,
            metadata=talking_metadata or None,
        )

    if state["use_real_tts"]:
        # caller の最終応答 TTS を投入する前に、ask_character がバックグラウンド
        # 合成中の協働応答 TTS の完了を待つ。これがないと VOICEPEAK FIFO ワーカー
        # に caller TTS と target TTS が同時に投入されて交互合成・再生になる
        # (= 「ちさめ chunk1 → mimi → ちさめ chunk2」のような順序乱れ)。
        # caller LLM 推論は target TTS 合成と並行で進んでいるため、ここで待つ
        # 時間は実用上ゼロ〜数秒に収まることが多い。
        from .mcp_servers.ask_character import wait_bg_tts_complete
        wait_bg_tts_complete(common.get("session_id", ""))

        if degraded is not None:
            done_character, tts_meta, spoken_text = _speak_degraded_line(state, degraded, allow_synthesis=True)
        else:
            # WHY 分ける: tts_error は 1 本なので、片方の声が作れると、もう片方の不調の帯まで消えていた。
            watched_voice = voice_paths.path_of(state["tts_provider"]) is not None
            on_chunk = state["on_tts_chunk_ready"]
            queued: list[str] = []  # 再生の列に入ったチャンクの文 (途中で切れたとき、聞こえた所までを知るため)
            try:
                if parse_error is not None:
                    raise parse_error
                from .tts import synthesize as _synthesize
                _tts_result = _synthesize(
                    llm_text,
                    provider=state["tts_provider"],
                    voice=state["tts_voice"],
                    speaker=state["tts_speaker"],
                    output_dir=state["tts_output_dir"],
                    on_chunk_ready=_noting_queued(on_chunk, queued),
                    kind="main",
                )
            except Exception as exc:  # noqa: BLE001 - 合成の失敗でターンを落とさず、知らせか定型句で続ける
                # 再生の列が無い呼び方 (run_once、点検、再生なし) では、知らせを作らない。
                # WHY: 鳴らす先が無いうえ、点検のたびに、知らせのための有料の LLM を余分に呼ぶことになる。
                failure = voice_paths.failure_of(exc) if on_chunk is not None else None
                logger.error(
                    "TTS 合成失敗 [character=%s provider=%s]: %s: %s。%s",
                    character_slug or "?", state["tts_provider"], type(exc).__name__, exc,
                    "定型句で続けます。" if failure is None
                    else "定型句は鳴らさず、届かなかった文をカードに残します。",
                )
                if failure is not None:
                    done_character, tts_meta, spoken_text = _after_lost_voice(
                        state, failure, response_text, "".join(queued),
                    )
                else:
                    if not watched_voice:
                        degradation.record_failure(
                            "tts_error", model=state["tts_provider"], status=degradation.http_status_of(exc),
                        )
                    done_character, tts_meta, spoken_text = _speak_degraded_line(
                        state, _pick_degraded_line(character_slug, "tts_error"), allow_synthesis=False,
                    )
            else:
                if not watched_voice:
                    degradation.record_ok("tts_error")
                tts_meta = _tts_meta_of(_tts_result)
    else:
        tts_meta = dict(speaker=state["tts_speaker"])

    # ログ強化 L-2: payload に character を含めて bus ログ + V2 受信側で識別容易に。
    # speaker (= voicepeak narrator) は既存フィールド、character (= aibyss slug) は新規。
    tts = build_tts_done(
        text=spoken_text, seq=2, links=[llm_event_id],
        character=done_character,
        **tts_meta, **common,
    )
    # 合成は済んでいる。Redis が落ちていても、ターンを例外で終わらせない (L2_BUS_FAIL_OPEN)。
    publish_best_effort(tts)

    # bubble: done は run_loop.py の _playback_worker が最終チャンク再生 + 5 秒後に発行する
    # (Sprint Axis D Block 1: OBS セリフテロップ表示)

    return {
        "tts_meta": tts_meta,
        "events": [tts],
    }


def _tts_meta_of(result: Any) -> dict[str, Any]:
    """合成の結果 (TTSResult) を、tts.done の音の項目にする。"""
    return dict(
        audio_url=result.audio_url,
        chunk_audio_urls=result.chunk_audio_urls or None,
        duration_ms=result.duration_ms,
        voice=result.voice,
        format=result.format,
        sample_rate=result.sample_rate,
        speaker=result.speaker,
    )


def _silent_tts_meta(speaker: str) -> dict[str, Any]:
    """最後まで作れた音が無いときの、tts.done の音の項目 (音は空、長さは 0)。"""
    return dict(audio_url="", duration_ms=0, speaker=speaker)


def _noting_queued(on_chunk: Any, queued: list[str]) -> Any:
    """再生の列へ渡す関数を、渡し終えたチャンクの文を queued に残す形に包む。列が無ければ (None) 包まない。"""
    if on_chunk is None:
        return None

    def forward(url: str, chunk_text: str, is_last: bool, speaker: str) -> None:
        on_chunk(url, chunk_text, is_last, speaker)
        queued.append(chunk_text)

    return forward


# ─── 話し手の声が届かないとき ─────────────────────────────────────


def _repeats_studio_notice() -> bool:
    """スタジオのマイクの不調を知らせた後も、話し手の声が届かないたびに知らせるか (既定は知らせる)。"""
    return os.environ.get("L2_VOICE_STUDIO_REPEAT_NOTICE", "true").lower() in ("true", "1", "yes")


def _voice_outlet(state: PipelineGraphState) -> voice_notices.VoiceOutlet:
    """知らせの声の出し先。話し手の本文と同じ列、同じ立ち絵の予約、同じカードを使う。"""
    return voice_notices.VoiceOutlet(
        output_dir=state["tts_output_dir"],
        on_tts_chunk=state["on_tts_chunk_ready"],
        on_pose_ready=state.get("on_pose_ready"),
        status_manager=state.get("status_manager"),
    )


def _after_lost_voice(
    state: PipelineGraphState, failure: voice_paths.VoiceFailure, response_text: str, heard: str,
) -> tuple[str, dict[str, Any], str]:
    """話し手の声が届かなかったターンの続き。カードに文を残し、決まった役に知らせてもらう。

    Args:
        failure:       失敗した合成の判定
        response_text: 話の全文 (カードに残す。TALKING のときと同じもの)
        heard:         再生の列に入った所までの文 (最初から作れなかったら空)

    Returns:
        tts.done に載せる (話した人の slug, 音の項目, 話した文)
    """
    slug = state["character_slug"]
    cut_off = failure.chunks > 0
    status_manager = state.get("status_manager")
    # WHY 知らせより先: 知らせの文を LLM で作る間 (数秒) も、ルカがカードを見て読み上げられるように。
    # suppress_bubble_answering を見るのは、TALKING にするときと条件をそろえるため。
    if status_manager is not None and slug and not state.get("suppress_bubble_answering"):
        card = {"voice": voice_notices.CARD_CUT_OFF if cut_off else voice_notices.CARD_NOT_HEARD}
        if response_text:
            card["text"] = response_text
        status_manager.set_status(slug, CharacterStatus.READY, metadata=card)

    if cut_off:
        # 声は届き始めている。知らせを重ねず、表示だけにする。
        return slug, _silent_tts_meta(state["tts_speaker"]), heard
    return _done_of_notice(state, _tell_lost_voice(failure, slug, state["llm_text"], _voice_outlet(state)))


def _done_of_notice(
    state: PipelineGraphState, notice: voice_notices.NoticeResult | None,
) -> tuple[str, dict[str, Any], str]:
    """話し手の代わりに知らせたターンの、tts.done に載せる (話した人の slug, 音の項目, 話した文)。"""
    if notice is None or not notice.spoken:
        return state["character_slug"], _silent_tts_meta(state["tts_speaker"]), ""
    # 知らせが途中で切れたら、合成の結果は無い (notice.text は列に入った所まで)。
    meta = _tts_meta_of(notice.tts) if notice.tts is not None else _silent_tts_meta(notice.speaker)
    return notice.speaker, meta, notice.text


def _tell_lost_voice(
    failure: voice_paths.VoiceFailure, speaker: str, remark: str, outlet: voice_notices.VoiceOutlet,
) -> voice_notices.NoticeResult | None:
    """話し手の声が最初から届かなかったことを、決まった役が知らせる。1 回目を話せたら「知らせた」を付ける。

    - オクタメイドの送り出しの不調: アルカが、答えも伝える
    - 一人の声だけ拾えない:         オクタメイドが、発言の要点も伝える
    - スタジオのマイクの不調:       1 回目はオクタメイドが、決まった一言で知らせてから、発言の要点を伝える。
                                    一言を、答えを待つ間にもう言っていれば (voice_notices.waiting_notice)、要点だけ。
                                    そのあと「戻りました」とも言っていれば、また壊れたことから。
                                    2 回目からも、一言と要点 (L2_VOICE_STUDIO_REPEAT_NOTICE が偽なら、どちらも言わない)。
                                    ルカへのお願いは、不調が続いている間は繰り返さない
    WHY 一言を先に決める: 答えを待つ間の知らせは別のスレッドにいる。片づけてから、このターンで言ったかを読む。

    知らせる人の声も出せなければ、だれも話さない (帯とカードだけ)。「知らせた」も付けないので、次も 1 回目の文になる。

    Args:
        failure: 失敗した合成の判定。told は、失敗したその時の値
        speaker: 声が届かなかった話し手の slug
        remark:  その人の話 (LLM の応答のままでよい)
        outlet:  声の出し先

    Returns:
        知らせの結果。だれにも頼まなかったら None
    """
    said = voice_notices.settle_waiting_notice()
    studio = voice_paths.STUDIO
    if (
        failure.path == studio and voice_paths.is_told_in(studio, failure.turn)
        and not voice_paths.said_recovered(studio)
    ):
        # このターンで、この人の声が届いていないと言ったまま。その後に道が直って、この人の声だけが作れなかったときも、
        # 起きたことは言い直さず、要点へ進む。
        result = voice_notices.tell_studio_remark(speaker, remark, outlet)
    elif failure.scope == "path" and failure.path == studio:
        still = failure.told and not voice_paths.said_recovered(studio)  # 一言を言うと変わるので、先に読む
        result = _say_studio_trouble(speaker, outlet, told=failure.told)
        if result is not None and result.spoken:
            result = result.followed_by(voice_notices.tell_studio_remark(speaker, remark, outlet, still=still))
    else:
        if failure.path == studio:
            scene, tell = "tell_voice_missed", voice_notices.tell_voice_missed
        else:
            scene, tell = "tell_answer", voice_notices.tell_answer
        result = tell(speaker, remark, outlet, again=failure.told)
        if result.spoken and not failure.told:
            voice_paths.mark_told(failure.unit, scene=scene)
    if said is None:
        return result
    return said.followed_by(result) if result is not None else said


def _say_studio_trouble(
    speaker: str, outlet: voice_notices.VoiceOutlet, *, told: bool,
) -> voice_notices.NoticeResult | None:
    """スタジオのマイクの不調を、オクタメイドが決まった一言で言い、言ったことを帳簿に付ける。

    Args:
        speaker: 声が届いていない話し手の slug
        outlet:  声の出し先
        told:    前のターンまでに知らせていたか

    Returns:
        知らせの結果。設定で 2 回目からは言わないなら None
    """
    if not told:
        result = voice_notices.say_studio_down(speaker, outlet)
        if result.spoken:
            voice_paths.mark_told(voice_paths.STUDIO, scene="say_studio_down")
        return result
    if not _repeats_studio_notice():
        return None
    result = voice_notices.say_studio_still_down(
        speaker, outlet, again=voice_paths.said_recovered(voice_paths.STUDIO),
    )
    if result.spoken:
        voice_paths.mark_still_down_said(voice_paths.STUDIO)
    return result


def _notice_instead_of_line(state: PipelineGraphState) -> voice_notices.NoticeResult | None:
    """話し手の声が届いていないので定型句を鳴らせないとき、スタジオのマイクの不調なら、代わりに一言だけ知らせる。

    このターンでもう知らせていれば、何も足さない。一人だけの不調と、送り出しの不調では、だれも話さない。

    Returns:
        このターンで知らせた結果。だれも話さなかったら None
    """
    slug = state["character_slug"]
    status_manager = state.get("status_manager")
    if status_manager is not None and not state.get("suppress_bubble_answering"):
        status_manager.set_status(slug, CharacterStatus.READY)  # TALKING にしたが、本人は話さない
    said = voice_notices.settle_waiting_notice()
    studio = voice_paths.STUDIO
    if (
        voice_paths.path_of(state["tts_provider"]) != studio
        or voice_paths.is_told_in(studio, voice_paths.current_turn())
        or not voice_paths.keep_band_for_turn(studio)  # 言い終わるまで、画面の「不調」も残す
    ):
        return said
    return _say_studio_trouble(slug, _voice_outlet(state), told=voice_paths.is_told(studio))


def _speak_degraded_line(
    state: PipelineGraphState, degraded: dict, *, allow_synthesis: bool,
) -> tuple[str, dict[str, Any], str]:
    """定型句の音声を用意して再生キューへ渡し、tts.done に載せる (話した人の slug, 音の項目, 読み上げた文面) を返す。

    音声は filler.prepare_degraded_audio が用意する (前もって作った WAV の写し。無ければ allow_synthesis の
    ときだけ合成)。用意できなければ音なしで、文面は空を返す (tts.done に、聞こえなかった文面を載せない)。
    前もって作った WAV は、話し手の声が地上に届いていない間は鳴らさず、代わりに _notice_instead_of_line に任せる
    (画面が「不調」なのに、本人の声が聞こえる矛盾を防ぐ)。WAV が無く、その場の合成もできなかったときも同じ。

    Args:
        degraded:        PipelineGraphState["degraded"] の形の dict
        allow_synthesis: WAV が無いときに合成してよいか (本文の合成が失敗した直後は False)
    """
    from pathlib import Path

    from .filler import DegradedLine, as_ready_made, prepare_degraded_audio, should_skip_ready_made

    slug = state["character_slug"]
    on_chunk = state.get("on_tts_chunk_ready")
    silent = _silent_tts_meta(state["tts_speaker"])
    text = degraded.get("text") or ""
    if not text:
        return slug, silent, ""
    line = DegradedLine(
        text=text,
        emotion=degraded.get("emotion"),
        audio=Path(degraded["audio"]) if degraded.get("audio") else None,
    )
    if on_chunk is not None and line.audio is not None and should_skip_ready_made(slug, "degraded"):
        return _done_of_notice(state, _notice_instead_of_line(state))
    audio = prepare_degraded_audio(slug, line, state["tts_output_dir"], allow_synthesis=allow_synthesis)
    if audio is None:
        logger.warning(
            "定型句の音声を用意できませんでした [character=%s kind=%s]。音なしで続けます。",
            slug or "?", degraded.get("kind"),
        )
        if on_chunk is not None and voice_paths.band_of_voice(state["tts_provider"], slug) is not None:
            return _done_of_notice(state, _notice_instead_of_line(state))
        return slug, silent, ""
    if on_chunk is not None:
        # 本応答の合成と同じ口 (run_loop の _on_tts_chunk) へ 1 チャンクとして渡す。フィラーを止めてから再生される。
        with as_ready_made("degraded" if line.audio is not None else None):
            on_chunk(audio.url, text, True, slug)
    return slug, dict(
        audio_url=audio.url,
        duration_ms=audio.duration_ms,
        voice=state["tts_voice"],
        format=audio.format,
        sample_rate=audio.sample_rate,
        speaker=state["tts_speaker"],
    ), text


# ─── パイプライングラフ構築 ──────────────────────────────────────


def _build_pipeline_graph():
    """3 ノードパイプライングラフを構築する。

    Sprint Axis D Block 3: _retrieval_node を削除。
    RAG 検索は _generation_node 内の Agent がツールとして自律呼び出しする。

    langgraph が未インストールの場合は ImportError を送出する。
    """
    from langgraph.graph import END, StateGraph

    builder = StateGraph(PipelineGraphState)
    builder.add_node("routing", _routing_node)
    builder.add_node("generation", _generation_node)
    builder.add_node("tts", _tts_node)
    builder.set_entry_point("routing")
    builder.add_edge("routing", "generation")
    builder.add_edge("generation", "tts")
    builder.add_edge("tts", END)
    return builder.compile()


def run_pipeline_graph(initial_state: PipelineGraphState) -> PipelineGraphState:
    """パイプライングラフを実行し、最終状態を返す。

    Raises:
        ImportError: langgraph が未インストール
    """
    graph = _build_pipeline_graph()
    return graph.invoke(initial_state)


