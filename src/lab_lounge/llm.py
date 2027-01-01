"""
llm.py — LLM アダプタ

責務:
  - LangChain の各社の Chat モデルを 1 回呼ぶ処理を、このファイルに閉じ込める
    （provider は "openai" / "google" / "anthropic"。provider を切り替えやすい構造にする）
  - call_llm() は LLMResult を返す
  - graph.py（ツール無効時の単一ノードと、Agent が失敗した後のフォールバック）と、
    ask_character（導入セリフ）から呼ばれる。直接呼ぶことも想定する
  - 応答の読み方（extract_text、reason_text、finish_from_metadata）をまとめて持つ
  - モデルごとの送信の設定の表（get_model_settings）を持つ。Agent、つなぎ、ルーターも同じ表を読む
  - Anthropic と OpenAI へ送る HTTP クライアントを作る（open_anthropic、open_openai と、LangChain に渡す
    shared_anthropic_http_client、shared_openai_http_client）。混雑のときに提供元が求める長い待ち時間に、従わないため
  - GPT を Azure から呼ぶ設定（llm_routes.py）なら、つなぐ先と鍵をそちらに替える

【応答の読み方】
  - 本文: extract_text で、content の text のブロックだけをつなぐ（thinking などは読まない。None は空文字）
  - 終わった理由（finish_reason）: response_metadata の finish_reason、無ければ stop_reason（Anthropic）、
    どちらも無ければ "stop"。値は各社の綴りのまま（OpenAI: stop / length、Anthropic: end_turn / max_tokens /
    refusal、Gemini: STOP / MAX_TOKENS / SAFETY）。OpenAI の拒否（message.refusal）だけは "refusal" に読み替える。
    OpenAI の Responses API は状態の名前しか入れないので、LangChain がそろえた綴りで読む（finish_from_metadata）

【拡張方法】
  provider を追加する場合は _PROVIDERS ディクショナリに関数を登録する。
  例: _PROVIDERS["ollama"] = _call_ollama

【前提パッケージ (real mode)】
  provider ごとの extras が必要: uv sync --extra llm（openai）/ --extra llm-google / --extra llm-anthropic。
  API キーは OPENAI_API_KEY / GOOGLE_API_KEY / ANTHROPIC_API_KEY（Azure から呼ぶ GPT は AZURE_FOUNDRY_API_KEY）。
"""

import email.utils
import enum
import functools
import logging
import os
import time
from dataclasses import dataclass
from typing import Any

from . import llm_routes

logger = logging.getLogger(__name__)


# ─── LLM クライアントの timeout / retry 設定 ───────────────────────

def get_llm_timeout_config(scope: str = "agent") -> tuple[float, int]:
    """LLM クライアントの per-request timeout(秒) と max_retries を env から取得する。

    WHY: timeout 無しの LLM クライアントは応答 stall 時に例外を投げず無限ハングし、
    配信フリーズの原因になる (実走 run_loop_20260531_164001 で観測)。全 LLM 呼出経路
    (agent / fallback / router / filler) で生成時に per-request timeout + 自動 retry を
    一元的な既定値で適用するためのヘルパー。値は env で配信中に調整できる。

    Args:
        scope: "agent"  = 本応答 Agent / フォールバック (大きい応答。既定 timeout 40s)
               "router" = ルーター / 意図判定 / filler (max_tokens 小。既定 timeout 20s。
                          dispatcher 判定経路なので短めにして早期復帰させる)

    Returns:
        (timeout_sec, max_retries) のタプル。

    注意 (google genai): google の SDK は max_retries=0 を「デフォルト(5 回)」と解釈する
    ため、google クライアントへ渡す際は 0 を避ける (呼出側で +1 等の補正を行う)。
    """
    if scope == "router":
        timeout = float(os.environ.get("L2_ROUTER_LLM_TIMEOUT_SEC", "20"))
    else:
        timeout = float(os.environ.get("L2_LLM_TIMEOUT_SEC", "40"))
    max_retries = int(os.environ.get("L2_LLM_MAX_RETRIES", "1"))
    return timeout, max_retries


def get_llm_reasoning_effort() -> str | None:
    """OpenAI reasoning 系モデル (gpt-5 系) の reasoning_effort を env から取得する。

    WHY: gpt-5 系は既定で推論を厚く行い、Agent モード (tools + 構造化出力) の継続ステップで
    推論が過大化する。これが出力暴走 (実走 20260531 16:40、~128k トークン) や応答ストール
    (実走 19:08、60s × 3) を引き起こした。キャラ対話は persona/Skills が応答を駆動するため
    深い推論は不要なので、reasoning_effort を下げて推論時間そのものを抑える
    (max_tokens は出力量しか抑えないため、推論時間ストールには効かない。本設定が補完する)。

    対象は OpenAI provider のみ (anthropic/google は別機構)。モデルごとの設定の表 (get_model_settings) に行がある
    モデル (GPT-6 の世代) では、表の値を使う。この値が効くのは、表にない gpt-5 系だけ (L2_LLM_MODEL の既定の
    gpt-5.4-mini など)。

    Returns:
        L2_LLM_REASONING_EFFORT の値 (既定 "low")。空文字 = 設定しない (None、モデル既定に従う)。
        有効値: "minimal" / "low" / "medium" / "high" / "none" (モデル依存)。万一モデルが
        本パラメータを拒否する場合は env に空文字を設定して無効化できる。
    """
    value = os.environ.get("L2_LLM_REASONING_EFFORT", "low").strip()
    return value or None


def get_llm_max_output_tokens() -> int | None:
    """LLM の 1 リクエストあたり出力トークン上限を env から取得する。

    WHY: 出力上限が無いと、reasoning 系モデル (gpt-5.5 等) が degenerate loop に入った際に
    1 リクエストで 10 万トークン超を生成し、(1) 数分間フリーズに見え、(2) 巨額課金を招く
    (実走 run_loop_20260531_164001 で mimi step3 が ~128k トークン出力を観測)。出力に
    天井を設けることで、どんな原因のループでも 1 ステップの被害を有界化する (安全弁)。

    Returns:
        L2_LLM_MAX_OUTPUT_TOKENS の整数値 (既定 4096)。"0" / 空文字 / 負値は None
        (= 上限なし、opt-out) を返す。

    注意: 正常な可視出力は ~250-400 トークン程度 (= 既定 4096 は十分な余裕)。上限に達すると
    応答が途中で切れ、finish_reason が length (OpenAI) / max_tokens (Anthropic) / MAX_TOKENS (Gemini)
    になる (推論だけで使い切ると本文は空)。Agent の経路は、空の応答や切れた応答を単一ノードの
    フォールバックへ流す (graph._run_agent)。極端に長い応答を出したい用途では env で引き上げる。
    """
    raw = os.environ.get("L2_LLM_MAX_OUTPUT_TOKENS", "4096").strip()
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        return None
    return value if value > 0 else None


# 前置きを提供元に覚えさせる長さ (L2_PROMPT_CACHE_TTL) に書ける値。先頭が既定。
PROMPT_CACHE_TTLS = ("1h", "5m", "off")


@functools.lru_cache(maxsize=None)
def _warn_unknown_cache_ttl(value: str) -> None:
    """L2_PROMPT_CACHE_TTL の知らない値を知らせる。ターンのたびに読むので、同じ値では 1 回だけ出す。"""
    logger.warning(
        "L2_PROMPT_CACHE_TTL=%s は知らない値です。既定の %s で動きます (書ける値: %s)",
        value, PROMPT_CACHE_TTLS[0], " / ".join(PROMPT_CACHE_TTLS),
    )


def get_prompt_cache_ttl() -> str | None:
    """話し手の前置き (道具の説明と system prompt) を、Anthropic に覚えさせる長さを env から取得する。

    覚えている間は、同じ前置きを入力の 1/10 以下の単価で読める。書くときは割り増しで、5m は入力の 1.25 倍、
    1h は 2 倍になる。読むたびに、覚えている時間は延びる。

    WHY 既定が 1h: 同じ話し手の番が回ってくる間隔は、5 分を超えることが多い。実走の時刻に当てはめると、5m では
    半分ほどが書き直しになった。1 人が 1 回だけ話して終わる短い試しでは、割り増しのぶん少し高くなる。

    Returns:
        "1h" / "5m"。覚えさせないとき (off) は None。空と知らない値は既定と同じ (知らない値は、警告を 1 回出す)
    """
    value = os.environ.get("L2_PROMPT_CACHE_TTL", "").strip().lower() or PROMPT_CACHE_TTLS[0]
    if value not in PROMPT_CACHE_TTLS:
        _warn_unknown_cache_ttl(value)
        value = PROMPT_CACHE_TTLS[0]
    return None if value == "off" else value


# ─── Anthropic と OpenAI の HTTP クライアント（長い待ち時間に従わない）──────

# 混雑や上限（429 / 529 など）のとき、提供元が Retry-After で求める待ち時間のうち、従う上限（秒）。
# WHY 要る: SDK は、再試行の前に、言われた秒数だけ眠る。anthropic の 2.x には上限が無く、openai は 2.52 から 120 秒まで
#      従う（どちらも、その前は 60 秒まで）。利用の上限に当たって長く待つよう言われると、判定もつなぎも応答も、そのまま
#      黙りうる（要求の時間切れ L2_LLM_TIMEOUT_SEC などは、この眠りには効かない）。
# WHY 60: どちらの SDK も、前はそうだった。短い待ちには従う方が、次の 1 回が通りやすい。
_RETRY_AFTER_LIMIT_SEC = 60.0


def _requested_wait_sec(headers: Any) -> float | None:
    """応答の見出しから、提供元が求めた待ち時間（秒）を読む。無いとき、読めないときは None。

    SDK と同じ順に見る: retry-after-ms（ミリ秒）→ retry-after（秒）→ retry-after（HTTP の日時）。
    """
    try:
        return float(headers["retry-after-ms"]) / 1000
    except (KeyError, ValueError):
        pass
    value = headers.get("retry-after", "")
    try:
        return float(value)
    except ValueError:
        pass
    parsed = email.utils.parsedate_tz(value)
    return None if parsed is None else email.utils.mktime_tz(parsed) - time.time()


def _drop_long_retry_after(provider: str, response: Any) -> None:
    """長すぎる待ち時間の見出しを、SDK が読む前に応答から消す（HTTP クライアントの、応答のフック）。

    消すと、SDK は自分の短い間隔（0.5 秒から、最長 8 秒）で試し直す。60 秒以内の指示は残すので、そのまま従う。

    Args:
        provider: ログに出す提供元の名前
        response: HTTP クライアントが受け取った応答。長すぎる指示があれば、見出しを書き換える

    WHY SDK の待ち時間の計算を差し替えない: 計算は非公開の関数で、版で名前や形が変わる。応答のフックは、
         SDK が受け取る HTTP クライアントの公開の機能で、LangChain を通す経路にも同じものを渡せる。
    """
    wait = _requested_wait_sec(response.headers)
    # not <= で比べる: 「inf」や「nan」と書かれていても、長すぎる側に入る。
    if wait is not None and not wait <= _RETRY_AFTER_LIMIT_SEC:
        for name in ("retry-after-ms", "retry-after"):
            response.headers.pop(name, None)
        logger.warning(
            "%s が %.0f 秒待つよう求めました (HTTP %s)。長すぎるので従いません (従う上限 %.0f 秒)",
            provider, wait, response.status_code, _RETRY_AFTER_LIMIT_SEC,
        )


def _drop_openai_ids(request: Any) -> None:
    """OpenAI の組織とプロジェクトの番号を、要求から消す（Azure へ送る HTTP クライアントの、要求のフック）。

    WHY: SDK は OPENAI_ORG_ID と OPENAI_PROJECT_ID があれば読んで、どの宛先への要求にも付ける。Azure は使わないので、
         別の会社へは渡さない。
    """
    for name in ("OpenAI-Organization", "OpenAI-Project"):
        request.headers.pop(name, None)


def _new_http_client(sdk: Any, provider: str) -> Any:
    """SDK の既定の HTTP クライアントに、_drop_long_retry_after を足したものを作る（Azure には _drop_openai_ids も）。

    Args:
        sdk:      anthropic か openai のモジュール。どちらも、同じ名前（DefaultHttpxClient）で既定のクライアントを
                  公開している（中で使う通信の部品は、SDK の版で httpx だったり httpx2 だったりする）
        provider: つなぐ先の名前（"Anthropic"、"OpenAI"、"Azure"）。ログにも出す

    NOTE: プロキシは HTTPS_PROXY で指定する。LangChain だけが読む OPENAI_PROXY と ANTHROPIC_PROXY は、HTTP クライアントを
          渡すと一緒に使えない（ChatOpenAI と ChatAnthropic が ValueError で知らせる）。
    """
    return sdk.DefaultHttpxClient(event_hooks={
        "request": [_drop_openai_ids] if provider == "Azure" else [],
        "response": [functools.partial(_drop_long_retry_after, provider)],
    })


def open_anthropic(*, timeout: float, max_retries: int) -> Any:
    """SDK を直接呼ぶ所（ルーター、つなぎ）のための Anthropic のクライアントを作る。

    呼び出しごとに作り、``with`` で囲んで閉じる。
    WHY 使い回さない: 挙手の判定は何本も同時に走る。SDK の 2.x では、1 つのクライアントを分け合うと、接続を始める所
         （TLS の握手）が 1 本ずつの順番待ちになる。

    Args:
        timeout:     1 回の要求の時間切れ（秒）
        max_retries: 再試行の回数

    Raises:
        ImportError: anthropic のパッケージが入っていない
    """
    import anthropic

    return anthropic.Anthropic(
        timeout=timeout, max_retries=max_retries, http_client=_new_http_client(anthropic, "Anthropic"),
    )


def open_openai(*, model: str | None = None, **options: Any) -> Any:
    """SDK を直接呼ぶ所（ルーター、つなぎ、書き起こし、記憶の検索の埋め込み）のための OpenAI のクライアントを作る。

    呼び出しごとに作り、``with`` で囲んで閉じる（使い回さない理由は open_anthropic と同じ）。

    Args:
        model:     呼ぶ GPT。Azure から呼ぶ設定（llm_routes）なら、Azure へつなぐ。書き起こしと埋め込みでは渡さない
                   （いつも OpenAI へ直接つなぐ）
        **options: openai.OpenAI に渡す設定（timeout、max_retries）。渡さない項目は SDK の既定（600 秒、2 回）になる

    Raises:
        ImportError:       openai のパッケージが入っていない
        RouteSettingError: Azure から呼ぶ設定なのに、鍵か宛先が無いか、宛先の形がおかしい
    """
    import openai

    if model and llm_routes.uses_azure(model):
        return openai.OpenAI(http_client=_new_http_client(openai, "Azure"), **_azure_target(model), **options)
    return openai.OpenAI(http_client=_new_http_client(openai, "OpenAI"), **options)


@functools.lru_cache(maxsize=1)
def shared_anthropic_http_client() -> Any:
    """ChatAnthropic に渡す、プロセスに 1 つの HTTP クライアント。閉じずに使い続ける。

    WHY 使い回す: ChatAnthropic はターンごとに作り直すが、渡さないときも LangChain が 1 つを使い回している。同じにして
         おくと、道具を挟んで何度も呼ぶ応答で、接続をやり直さずに済む。
    """
    import anthropic

    return _new_http_client(anthropic, "Anthropic")


@functools.lru_cache(maxsize=None)
def shared_openai_http_client(place: str = "OpenAI") -> Any:
    """ChatOpenAI に渡す HTTP クライアント。つなぐ先ごとにプロセスに 1 つで、閉じずに使い続ける（理由は Anthropic と同じ）。

    Args:
        place: つなぐ先の名前（"OpenAI" か "Azure"）。混雑の知らせのログに、どちらが混んでいるのかを正しく出すために分ける

    WHY LangChain の既定を使わない: 応答のフックを足す口が無い。既定のクライアントにだけある、途切れた接続に気づく設定
         （TCP keepalive。60 秒の沈黙から動く）は無くなるが、L2 の要求はその前に時間切れになる（既定は 40 秒の沈黙）。

    NOTE: ChatOpenAI には、一緒に http_socket_options=() も渡す。渡さないと、L2 が使わない非同期のクライアントにだけ
          その設定が付き、代理サーバ（HTTPS_PROXY）を使う人に「代理サーバの設定は効かない」という的外れの警告が出る。
    """
    import openai

    return _new_http_client(openai, place)


# ─── GPT を Azure から呼ぶ（選び方は llm_routes.py）──────────────────

@functools.lru_cache(maxsize=None)
def _note_azure(model: str) -> None:
    """Azure から呼ぶことを、モデルごとに 1 回だけログに出す（どこから請求が来るかを、後から読めるように）。"""
    logger.info("%s は Azure から呼びます", model)


def _azure_target(model: str) -> dict[str, Any]:
    """OpenAI のクライアントを Azure へ向ける引数（宛先と鍵）を返す。openai.OpenAI にも ChatOpenAI にも渡せる。

    WHY AzureOpenAI を使わない: Azure の新しい口（/openai/v1/）は、普通の OpenAI のクライアントで呼べる。API の版を
         日付で書かずに済み、直接つなぐときと同じ部品を通る。

    Raises:
        RouteSettingError: 鍵か宛先が無いか、宛先の形がおかしい
    """
    target = {"base_url": llm_routes.azure_base_url(), "api_key": llm_routes.azure_key()}
    _note_azure(model)
    return target


def openai_connection(model: str) -> dict[str, Any]:
    """ChatOpenAI に渡す、つなぐ先の引数を返す。Azure から呼ぶ設定なら、宛先と鍵を足す。

    http_socket_options を一緒に渡す理由は、shared_openai_http_client の NOTE にある。

    Raises:
        RouteSettingError: Azure から呼ぶ設定なのに、鍵か宛先が無いか、宛先の形がおかしい
    """
    if llm_routes.uses_azure(model):
        return {
            "http_client": shared_openai_http_client("Azure"), "http_socket_options": (), **_azure_target(model),
        }
    return {"http_client": shared_openai_http_client(), "http_socket_options": ()}


# ─── モデルごとの送信の設定 ───────────────────────────────────────

@dataclass(frozen=True)
class ModelSettings:
    """モデル 1 つへ送る設定。表（_MODEL_SETTINGS）の 1 行。

    何も書かない ModelSettings() は「表にないモデル」を表し、送る中身を何も変えない。
    要求に足す引数は、提供元ごとの関数で作る: request_options（Anthropic）、openai_agent_options（OpenAI の
    道具つきの Agent）、google_options（LangChain の Gemini）。

    Attributes:
        effort:                   考える量。Anthropic は output_config.effort、OpenAI は reasoning の effort、
                                  Gemini は thinking_level。None なら送らない
        thinking_type:            （Anthropic）考えない設定（thinking の type）。None なら thinking を送らない
        native_structured_output: （Anthropic と OpenAI）Agent の応答の型を、API の構造化出力（langchain の
                                  ProviderStrategy）で渡すか。False なら、型を道具として渡し、道具を必ず使わせる
        extra_output_tokens:      考える分として、出力の上限に足す量。読むのは、上限を小さく決めている
                                  つなぎの言葉（filler._call_filler_llm）だけ
        responses_api:            （OpenAI）道具つきの Agent を、Responses API で呼ぶか
        fixed_sampling:           （Gemini）temperature を変えられないモデルか。True なら送らない
    """

    effort: str | None = None
    thinking_type: str | None = None
    native_structured_output: bool = False
    extra_output_tokens: int = 0
    responses_api: bool = False
    fixed_sampling: bool = False

    def openai_agent_options(self) -> dict[str, Any]:
        """道具つきの ChatOpenAI に足す引数を返す。Responses API を使わないモデルは空。

        WHY 部品に選ばせない: langchain-openai は、名前が gpt-6 で始まり道具があると、自分で Responses API に替える。
             名前の表は部品の版で変わりうるので、L2 で決めて書く。考える量と store は、部品も書かない。
        WHY store=False: 書かないと、会話が OpenAI の側に残る。False なら考えの跡は暗号のまま応答に入り、
             LangChain が道具の後の要求へ積み直すので、考えの続きは失われない。
        """
        if not self.responses_api:
            return {}
        return {"use_responses_api": True, "store": False, "reasoning": {"effort": self.effort}}

    def google_options(self) -> dict[str, Any]:
        """ChatGoogleGenerativeAI に足す引数を返す。表にないモデルは temperature=1.0 だけ。

        WHY temperature を必ず書く: 書かないときに送る値を、langchain-google-genai が、版と、知っているモデルの表で
             決める（4.2.1 は Gemini 3 に 1.0 を埋め、4.3 からは埋めない。4.6 は、名前から世代の数を読めない
             gemini-helium に 0.7 を埋める）。
             部品の版で送る中身が変わらないように、ここで決める。
        WHY None: 3.5 Flash-Lite と Gemini 4 の世代は、この値を無視する。None と書くと、部品の既定の値も送られない。
        """
        options: dict[str, Any] = {"temperature": None if self.fixed_sampling else 1.0}
        if self.effort is not None:
            options["thinking_level"] = self.effort
        return options

    def request_options(self) -> dict[str, Any]:
        """Anthropic への要求に足す引数を返す。ChatAnthropic にも、SDK の messages.create にも、そのまま渡せる。

        WHY LangChain の reasoning_effort を使わない: 使うと、書いていない
        thinking={"type": "adaptive", "display": "summarized"} まで LangChain が足す。

        Returns:
            output_config と thinking のうち、送るものだけの辞書（呼ぶたびに新しく作る）。表にないモデルは空
        """
        options: dict[str, Any] = {}
        if self.effort is not None:
            options["output_config"] = {"effort": self.effort}
        if self.thinking_type is not None:
            options["thinking"] = {"type": self.thinking_type}
        return options


# モデルごとの設定の表。鍵は API に渡すモデル名で、完全に一致したときだけ使う（どれも、日付つきの名前はない）。
#
# ── Anthropic ──（どの行も、2026-12-24 に実 API で受け付けられた形）
# WHY モデルごとに書く: 考えない設定の形と、道具を必ず使わせる指定（tool_choice の any）を受け付けるかが、
#     同じ世代でも違い、合わない形は 400 で拒まれる。拒まれると、つなぎの言葉も Agent も落ちる。
#       - Sonnet 5.5: between_tools だけを受け付ける（disabled は 400）。道具の強制は 400
#       - Haiku 5.5:  disabled だけを受け付ける（between_tools は 400）。道具の強制は通る
#       - Sonnet 5.6: 考えるのを切れない（どちらも 400）。道具の強制は 400
#     temperature は 3 つとも、既定以外の値を 400 で拒む。L2 は、Anthropic のどのモデルにも temperature を
#     送らないので、この表には欄を持たない。
# WHY effort は low: キャラの会話は設定文と Skills が答えを導くので、深く考えさせるより早く返すほうがよい。
# WHY Haiku 5.5 は考えない: 導入セリフが 0.9〜1.1 秒で返る（考えるままだと 2.7〜2.9 秒）。
# WHY Haiku 5.5 だけ型の渡し方が違う: 道具の強制を受け付けるので、変える必要がない。API の構造化出力に替えると、
#     頼んだ記憶の検索をせずに短く答えて終わった（1 回の観察）。
# WHY 3 つのうち Sonnet 5.6 だけ出力の上限に足す: 考えるのを切れず、考えた分も上限に入る。つなぎの言葉の上限は 150 で、
#     長く考えた回は、途中で切れた文がそのまま声になる（つなぎは、本文があれば切れていても使う）。
#     1,024 は公式の目安。上限を広げるだけなので、短く済んだ回の時間と費用は変わらない。
#
# ── OpenAI（GPT-6 の世代）と Gemini ──（どの行も、2026-12-27 に実 API で受け付けられた形）
# WHY 書く: 書かないと、GPT-6 の Terra と Luna は medium、Gemini 4 の世代は high で考え、答えが遅くなる。
#     考えた分も出力の上限に入るので、上限の小さいつなぎの言葉は、本文が出る前に切れうる。
# WHY low の行は出力の上限に足す: 少なくても考えるので、上の Sonnet 5.6 と同じことが起きうる。
# WHY Luna は考えない（none）: つなぎや短い答えに使うので、早さをとる。Sol と Astra は none を受け付けない。
# WHY GPT-6 の Agent は Responses API: 公式の案内が、道具の呼び出しをここに寄せている（Sol は、ほかの道では断る）。
#     Luna は Chat Completions でも通るが、送り方と、終わり方の読み方が 2 通りにならないように、そろえる。
# WHY GPT-6 の答えの型は構造化出力: 型を道具として渡し、道具を必ず使わせると（GPT-5.5 までの形）、答えを終えられない
#     ことがある。Sol は、答えを本文で書いてから道具で書き直し、もう 1 問は 40 秒で時間切れ。Astra は、短い考えを
#     101 個並べて打ち切られた（incomplete_details の reason が max_messages）。構造化出力に替えると、Sol は同じ 2 問に
#     7.1 秒と 3.6 秒で答えた（2026-12-27）。
# WHY Gemini 3.5 Flash-Lite にも書く: 既定と同じ値だが、提供元が既定を上げると、つなぎの上限（150）を考える分で使い切る。
_MODEL_SETTINGS: dict[str, ModelSettings] = {
    "claude-sonnet-5-5": ModelSettings(
        effort="low", thinking_type="between_tools", native_structured_output=True,
    ),
    "claude-haiku-5-5": ModelSettings(effort="low", thinking_type="disabled"),
    "claude-sonnet-5-6": ModelSettings(
        effort="low", native_structured_output=True, extra_output_tokens=1024,
    ),
    "gpt-6.3-astra": ModelSettings(
        effort="low", responses_api=True, native_structured_output=True, extra_output_tokens=1024,
    ),
    "gpt-6.2-sol": ModelSettings(
        effort="low", responses_api=True, native_structured_output=True, extra_output_tokens=1024,
    ),
    "gpt-6.1-terra": ModelSettings(
        effort="low", responses_api=True, native_structured_output=True, extra_output_tokens=1024,
    ),
    "gpt-6-luna": ModelSettings(effort="none", responses_api=True, native_structured_output=True),
    "gemini-4-neon": ModelSettings(effort="low", fixed_sampling=True, extra_output_tokens=1024),
    "gemini-helium": ModelSettings(effort="low", fixed_sampling=True, extra_output_tokens=1024),
    "gemini-3.5-flash-lite": ModelSettings(effort="minimal", fixed_sampling=True),
}

_NO_MODEL_SETTINGS = ModelSettings()


def get_model_settings(model: str) -> ModelSettings:
    """モデル名から、送信の設定を引く。LLM へ送る所が、同じ表を読むための口。

    読む所: call_llm の各社の関数、graph._get_llm_for_agent（協働先の Agent も使う）、graph._build_agent_graph、
    filler._call_filler_llm、router._call_router_llm。

    Args:
        model: API に渡すモデル名（例: "claude-haiku-5-5"）

    Returns:
        表の行。表にないモデルは、何も足さない設定（ModelSettings()）
    """
    return _MODEL_SETTINGS.get(model, _NO_MODEL_SETTINGS)


# ─── 戻り値型 ─────────────────────────────────────────────────────

@dataclass
class LLMResult:
    """LLM 呼び出し結果。pipeline.py / graph.py から参照する。

    Attributes:
        text:          本文（extract_text で読んだもの。読めなければ空文字）
        model:         呼んだモデル名
        input_tokens:  入力のトークン数（読めなければ 0）
        output_tokens: 出力のトークン数（読めなければ 0）
        latency_ms:    呼び出しの所要時間
        finish_reason: 応答が終わった理由。各社の綴りのまま（モジュールの説明を参照）。
                       上限で切れたら length / max_tokens / MAX_TOKENS、拒否は refusal / SAFETY など
        degraded:      本文を出せずに諦めたときの劣化の種類（"agent_fallback" / "refusal"）。普段は None。
                       graph._run_agent が本応答のターンで設定し、graph._generation_node が定型句に置き換える
    """

    text: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: int
    finish_reason: str
    degraded: str | None = None


# ─── 応答の読み方 ─────────────────────────────────────────────────

# 本文として読むブロックの type。LangChain と Anthropic は "text"、OpenAI の Responses API は "output_text"。
_TEXT_BLOCK_TYPES = frozenset({"text", "output_text"})


def extract_text(content: Any) -> str:
    """LLM の応答の content から、本文（text のブロック）だけをつないで返す。

    読める形:
      - 文字列: そのまま
      - None: 空文字
      - list / tuple: 各要素を次の規則で読み、本文だけを順につなぐ
          - 文字列: そのまま（LangChain は本文の断片を文字列で並べることがある）
          - dict（LangChain のブロック）: type が text / output_text なら "text" を読む。
            type の無い dict は "text" が文字列なら読む
          - SDK のブロック（.type と .text を持つオブジェクト。anthropic の TextBlock など）:
            type が text / output_text なら .text を読む
          - type を持たず .text を持つオブジェクト（google-genai の Part）: thought が真でなければ .text を読む
        thinking / reasoning / tool_use など、本文でないブロックは読まない
      - dict やブロックが 1 つだけ: 要素 1 つの list として読む
      - それ以外: 空文字（repr を本文にしない）

    WHY: 以前は str(content) で、thinking があるとブロックの list の repr（[{'type': 'thinking', ...}]）を
    本文にし、TTS が考えの中身ごと読み上げていた。type で読めば、SDK の新旧でブロックの形
    （dict か SDK のオブジェクトか）が違っても同じ結果になる。

    Args:
        content: AIMessage.content、SDK の応答の content など

    Returns:
        本文。text のブロックが無ければ空文字（前後の空白はそのまま）
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    blocks = content if isinstance(content, (list, tuple)) else [content]
    return "".join(_block_text(block) for block in blocks)


def _block_text(block: Any) -> str:
    """extract_text の 1 要素ぶん。本文でなければ空文字を返す。"""
    if isinstance(block, str):
        return block
    if isinstance(block, dict):
        kind = block.get("type")
        text = block.get("text")
        if kind is None or kind in _TEXT_BLOCK_TYPES:
            return text if isinstance(text, str) else ""
        return ""
    kind = getattr(block, "type", None)
    text = getattr(block, "text", None)
    if kind is not None:
        return text if kind in _TEXT_BLOCK_TYPES and isinstance(text, str) else ""
    if getattr(block, "thought", False):
        # google-genai の Part は type を持たず、考えの要約は thought=True で来る。
        return ""
    return text if isinstance(text, str) else ""


def reason_text(value: Any) -> str | None:
    """finish_reason / stop_reason の値を、ログと LLMResult に載せる文字列にする。

    WHY enum の値を取る: google-genai の FinishReason は (str, Enum) で、str() が "FinishReason.MAX_TOKENS" になる
    （Python 3.11 から）。API の綴り（MAX_TOKENS）でログに出し、grep で理由ごとに数えられるようにする。

    Returns:
        文字列。None や空は None
    """
    if value is None:
        return None
    if isinstance(value, enum.Enum):
        value = value.value
    text = str(value)
    return text or None


# OpenAI の Responses API が、終わった理由の代わりに返す、応答の状態の名前。
_RESPONSES_STATUSES = frozenset({"completed", "incomplete", "failed", "cancelled", "in_progress", "queued"})


def finish_from_metadata(metadata: Any) -> str | None:
    """LangChain の応答の response_metadata から、終わった理由を読む。

    OpenAI と Gemini は finish_reason、Anthropic（langchain-anthropic）は stop_reason にだけ入れる。値は各社の綴りのまま。

    OpenAI の Responses API（GPT-6 の世代の Agent）では、finish_reason に状態の名前（completed / incomplete）が入る。
    そのときだけ、LangChain がそろえた綴り（normalized_finish_reason。stop / tool_call / length / refusal /
    content_filter など）を返す。途中で終わった（incomplete）のに、そろえた綴りが無いか other なら、length とする。
    WHY: 状態の名前では、出力の上限で切れた応答も、断られた応答も見分けられない。切れた答えがそのまま声になり、
         断られた要求を同じモデルへ送り直してしまう。
    WHY incomplete は length: 部品が名前を付けていない理由で途中で終わっても、答えは切れている。声にしない。
    WHY ほかの応答では、そろえた綴りを使わない: 理由を見分ける一覧（graph._TRUNCATED_FINISH など）と過去のログが、
         各社の綴りで書いてある。

    Returns:
        終わった理由。読めなければ None
    """
    if not isinstance(metadata, dict):
        return None
    reason = reason_text(metadata.get("finish_reason")) or reason_text(metadata.get("stop_reason"))
    if reason in _RESPONSES_STATUSES:
        unified = reason_text(metadata.get("normalized_finish_reason"))
        if reason == "incomplete" and unified in (None, "other"):
            return "length"
        return unified or reason
    return reason


def _finish_reason(response: Any) -> str:
    """LangChain の AIMessage から、応答が終わった理由を読む（読み方は finish_from_metadata）。

    OpenAI の拒否は finish_reason が stop のまま、拒否の文が message.refusal（LangChain では
    additional_kwargs["refusal"]）に入る。これだけは "refusal" に読み替える（Anthropic の stop_reason と同じ綴り）。
    呼び出し元が「本文の無い普通の応答」と拒否を見分け、拒否を同じモデルで再試行しないため。

    Returns:
        各社の綴りのままの理由（OpenAI の拒否は "refusal"）。どちらも無ければ "stop"
    """
    extra = getattr(response, "additional_kwargs", None)
    if isinstance(extra, dict) and isinstance(extra.get("refusal"), str) and extra["refusal"]:
        return "refusal"
    return finish_from_metadata(getattr(response, "response_metadata", None)) or "stop"


def read_sdk_reply(provider: str, resp: Any) -> tuple[str, str]:
    """各社の SDK（anthropic / openai / google-genai）を直接呼んだ応答から、本文と終わった理由を読む。

    router と filler は LangChain を通さず SDK を直接呼ぶ。読み方をここ 1 か所にまとめ、SDK の更新で
    片方だけ壊れるのを防ぐ。本文が空かどうかの判断（失敗にするか）は呼び出し側が行う。

    読み方:
      - anthropic: content の text のブロックだけ（先頭の thinking は飛ばす）。理由は stop_reason
      - openai:    choices[0].message.content。理由は finish_reason。拒否は message.refusal に入るので、
                   あれば ``refusal=true`` を足す（拒否の文面はログに出さない）
      - google:    resp.text（thought の部分は SDK が除く。本文が無ければ None）。理由は最初の候補の
                   finish_reason。プロンプトごと止められたら prompt_feedback.block_reason を足す

    WHY 以前の読み方を変えたか: content[0].text は、先頭が thinking だと本文を取れず、拒否（content が空）では
    IndexError になった。Gemini の resp.text は本文が無いと None で、.strip() が AttributeError になった。
    どれも例外のログだけが残り、上限切れか拒否か SDK の故障かを後から分けられなかった。

    Args:
        provider: "anthropic" / "openai" / "google"
        resp:     SDK の応答（Message / ChatCompletion / GenerateContentResponse）

    Returns:
        (本文, 理由)。本文は前後の空白を除かない。理由は WARNING にそのまま載せる ``key=value`` の並び
        （例: ``stop_reason=max_tokens``、``finish_reason=stop refusal=true``、``finish_reason=SAFETY``）。
        値が無い項目は ``-``
    """
    if provider == "anthropic":
        text = extract_text(getattr(resp, "content", None))
        return text, f"stop_reason={reason_text(getattr(resp, 'stop_reason', None)) or '-'}"
    if provider == "google":
        text = getattr(resp, "text", None)
        candidates = getattr(resp, "candidates", None) or []
        finish = reason_text(getattr(candidates[0], "finish_reason", None)) if candidates else None
        reason = f"finish_reason={finish or '-'}"
        block = reason_text(getattr(getattr(resp, "prompt_feedback", None), "block_reason", None))
        if block:
            reason += f" block_reason={block}"
        return (text if isinstance(text, str) else ""), reason
    choices = getattr(resp, "choices", None) or []
    choice = choices[0] if choices else None
    message = getattr(choice, "message", None)
    reason = f"finish_reason={reason_text(getattr(choice, 'finish_reason', None)) or '-'}"
    refusal = getattr(message, "refusal", None)
    if isinstance(refusal, str) and refusal:
        reason += " refusal=true"
    return extract_text(getattr(message, "content", None)), reason


# ─── OpenAI adapter ───────────────────────────────────────────────

def _call_openai(
    text: str,
    *,
    model: str,
    context: str | None = None,
    system_prompt: str | None = None,
    **kwargs,
) -> LLMResult:
    """
    ChatOpenAI (langchain-openai) を使って LLM を呼び出す。

    langchain-openai が未インストールの場合は ImportError を送出する。
    OPENAI_API_KEY 環境変数が必要（Azure から呼ぶモデルでは AZURE_FOUNDRY_API_KEY と AZURE_FOUNDRY_OPENAI_ENDPOINT）。

    Args:
        text:          ユーザー発話テキスト
        model:         使用するモデル名
        context:       RAG で取得した参照テキスト（省略時は non-RAG 動作）
        system_prompt: キャラクター別システムプロンプト（省略時は従来動作）
        **kwargs:      ChatOpenAI に渡す追加オプション
    """
    try:
        from langchain_core.messages import HumanMessage, SystemMessage
        from langchain_openai import ChatOpenAI
    except ImportError as exc:
        raise ImportError(
            "langchain-openai が必要です。"
            " uv add --optional llm langchain-openai でインストールしてください。"
        ) from exc

    t0 = time.monotonic()
    # per-request timeout + 自動 retry を既定適用 (caller が明示指定した場合はそれを優先)。
    # WHY: timeout 無しだと応答 stall 時に無限ハングし配信が固まる (graph.py の
    # フォールバック先でもあるため、ここが固まると復帰経路ごと止まる)。
    _timeout, _max_retries = get_llm_timeout_config("agent")
    kwargs.setdefault("timeout", _timeout)
    kwargs.setdefault("max_retries", _max_retries)
    # 出力トークン上限 (= 暴走生成の安全弁)。None なら付与しない (上限なし)。
    _max_out = get_llm_max_output_tokens()
    if _max_out is not None:
        kwargs.setdefault("max_tokens", _max_out)
    # reasoning_effort (= 推論時間の抑制)。フォールバックも遅延/ストールを避ける。モデルごとの設定の表に
    # あればその値、無ければ環境変数の値 (受け付ける値がモデルで違うので、表を優先する)。
    _effort = get_model_settings(model).effort or get_llm_reasoning_effort()
    if _effort is not None:
        kwargs.setdefault("reasoning_effort", _effort)
    llm = ChatOpenAI(model=model, **openai_connection(model), **kwargs)

    # SystemMessage の組み立て: system_prompt + RAG context を結合
    parts: list[str] = []
    if system_prompt:
        parts.append(system_prompt)
    if context:
        parts.append(f"## 参照情報\n\n{context}")

    if parts:
        messages = [SystemMessage(content="\n\n---\n\n".join(parts)), HumanMessage(content=text)]
    else:
        messages = [HumanMessage(content=text)]

    response = llm.invoke(messages)
    latency_ms = int((time.monotonic() - t0) * 1000)

    usage = getattr(response, "usage_metadata", None) or {}
    input_tokens = usage.get("input_tokens", 0)
    output_tokens = usage.get("output_tokens", 0)
    finish_reason = _finish_reason(response)

    return LLMResult(
        # str(content) にしない: thinking などのブロックがあると list の repr を読み上げる (extract_text を参照)
        text=extract_text(response.content),
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_ms=latency_ms,
        finish_reason=finish_reason,
    )


# ─── Google Gemini adapter ────────────────────────────────────────

def _call_google(
    text: str,
    *,
    model: str,
    context: str | None = None,
    system_prompt: str | None = None,
    **kwargs,
) -> LLMResult:
    """
    ChatGoogleGenerativeAI (langchain-google-genai) を使って LLM を呼び出す。

    GOOGLE_API_KEY（GEMINI_API_KEY でもよい）環境変数が必要。
    """
    try:
        from langchain_core.messages import HumanMessage, SystemMessage
        from langchain_google_genai import ChatGoogleGenerativeAI
    except ImportError as exc:
        raise ImportError(
            "langchain-google-genai が必要です。"
            " uv sync --extra llm-google でインストールしてください。"
        ) from exc

    t0 = time.monotonic()
    # per-request timeout + 自動 retry を既定適用 (caller の明示指定を優先)。
    # google genai は max_retries=0 を「デフォルト(5 回)」と解釈するため 0 を避ける。
    _timeout, _max_retries = get_llm_timeout_config("agent")
    kwargs.setdefault("timeout", _timeout)
    kwargs.setdefault("max_retries", max(1, _max_retries))
    # temperature と考える量。呼び出し元の指定が無ければ、モデルごとの設定に従う (ModelSettings.google_options)。
    for name, value in get_model_settings(model).google_options().items():
        kwargs.setdefault(name, value)
    # 出力トークン上限。google は param 名が max_output_tokens (openai/anthropic と異なる)。
    _max_out = get_llm_max_output_tokens()
    if _max_out is not None:
        kwargs.setdefault("max_output_tokens", _max_out)
    llm = ChatGoogleGenerativeAI(model=model, **kwargs)

    parts: list[str] = []
    if system_prompt:
        parts.append(system_prompt)
    if context:
        parts.append(f"## 参照情報\n\n{context}")

    if parts:
        messages = [SystemMessage(content="\n\n---\n\n".join(parts)), HumanMessage(content=text)]
    else:
        messages = [HumanMessage(content=text)]

    response = llm.invoke(messages)
    latency_ms = int((time.monotonic() - t0) * 1000)

    usage = getattr(response, "usage_metadata", None) or {}
    input_tokens = usage.get("input_tokens", 0)
    output_tokens = usage.get("output_tokens", 0)
    finish_reason = _finish_reason(response)

    return LLMResult(
        # Gemini は content をブロックの list（[{'type': 'text', 'text': '...', 'extras': {...}}]）で返すことがある。
        # 読み方は 3 社とも extract_text にまとめる。
        text=extract_text(response.content),
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_ms=latency_ms,
        finish_reason=finish_reason,
    )


# ─── Anthropic Claude adapter ────────────────────────────────────

def _call_anthropic(
    text: str,
    *,
    model: str,
    context: str | None = None,
    system_prompt: str | None = None,
    **kwargs,
) -> LLMResult:
    """
    ChatAnthropic (langchain-anthropic) を使って LLM を呼び出す。

    ANTHROPIC_API_KEY 環境変数が必要。

    設定の表（get_model_settings）にあるモデルには、考える量と考えない設定を足す。呼び出し元が同じ項目
    （output_config / thinking）を渡したら、そちらを優先する。
    """
    try:
        from langchain_core.messages import HumanMessage, SystemMessage
        from langchain_anthropic import ChatAnthropic
    except ImportError as exc:
        raise ImportError(
            "langchain-anthropic が必要です。"
            " uv sync --extra llm-anthropic でインストールしてください。"
        ) from exc

    t0 = time.monotonic()
    # per-request timeout + 自動 retry を既定適用 (caller が明示指定した場合はそれを優先)。
    _timeout, _max_retries = get_llm_timeout_config("agent")
    kwargs.setdefault("timeout", _timeout)
    kwargs.setdefault("max_retries", _max_retries)
    # 出力トークン上限 (= 暴走生成の安全弁)。None なら付与しない。
    _max_out = get_llm_max_output_tokens()
    if _max_out is not None:
        kwargs.setdefault("max_tokens", _max_out)
    # モデルごとの設定。表にないモデルでは何も足さない。
    for name, value in get_model_settings(model).request_options().items():
        kwargs.setdefault(name, value)
    llm = ChatAnthropic(model=model, http_client=shared_anthropic_http_client(), **kwargs)

    parts: list[str] = []
    if system_prompt:
        parts.append(system_prompt)
    if context:
        parts.append(f"## 参照情報\n\n{context}")

    if parts:
        messages = [SystemMessage(content="\n\n---\n\n".join(parts)), HumanMessage(content=text)]
    else:
        messages = [HumanMessage(content=text)]

    response = llm.invoke(messages)
    latency_ms = int((time.monotonic() - t0) * 1000)

    usage = getattr(response, "usage_metadata", None) or {}
    input_tokens = usage.get("input_tokens", 0)
    output_tokens = usage.get("output_tokens", 0)
    finish_reason = _finish_reason(response)

    return LLMResult(
        # str(content) にしない: thinking などのブロックがあると list の repr を読み上げる (extract_text を参照)
        text=extract_text(response.content),
        model=model,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        latency_ms=latency_ms,
        finish_reason=finish_reason,
    )


# ─── プロバイダ登録テーブル ─────────────────────────────────────────

_PROVIDERS: dict = {
    "openai": _call_openai,
    "google": _call_google,
    "anthropic": _call_anthropic,
}


# ─── 公開 API ────────────────────────────────────────────────────

def call_llm(
    text: str,
    *,
    model: str,
    provider: str = "openai",
    context: str | None = None,
    system_prompt: str | None = None,
    caller_slug: str | None = None,
    **kwargs,
) -> LLMResult:
    """
    LLM を呼び出して LLMResult を返す。

    Args:
        text:          入力テキスト（utterance.final の payload.text）
        model:         使用するモデル名
        provider:      LLM プロバイダ（"openai" / "google" / "anthropic"）
        context:       RAG で取得した参照テキスト（省略時は non-RAG 動作）
        system_prompt: キャラクター別システムプロンプト（省略時は従来動作）
        caller_slug:   応答を生成するキャラ slug。ログ強化 L-3 (Phase 0.5-A 後) で
                       追加。本セッション/ターン内で複数キャラの LLM 呼出が並列に
                       走るときに「どのキャラの呼出か」をログで識別できるよう
                       にする (e.g., 通常応答中の ask_character や挙手 BG LLM)。
                       None なら "?" 表示 (= 旧経路 / フォールバック)。
        **kwargs:      プロバイダ固有のオプション（temperature 等）

    Returns:
        LLMResult。本文が空（上限で切れた、拒否された）でも例外にはしない。
        呼び出し元が text と finish_reason を見て扱う

    Raises:
        ValueError:  未対応 provider
        ImportError: provider のパッケージが未インストール
        各社の SDK の例外（APIStatusError など）: そのまま呼び出し元へ抜ける
    """
    fn = _PROVIDERS.get(provider)
    if fn is None:
        supported = ", ".join(f'"{p}"' for p in _PROVIDERS)
        raise ValueError(
            f"未対応の provider: {provider!r}。対応プロバイダ: {supported}"
        )

    char_tag = f"[character={caller_slug or '?'}]"
    logger.info(
        "LLM 呼び出し開始 %s: provider=%s model=%s rag=%s",
        char_tag, provider, model, context is not None,
    )
    if context is not None:
        kwargs["context"] = context
    if system_prompt is not None:
        kwargs["system_prompt"] = system_prompt
    result: LLMResult = fn(text, model=model, **kwargs)
    # ログ強化 L-3: text 全文出力をやめ、長さ + 冒頭 60 文字 preview に変更。
    # 全文は llm.final payload に残るため、ログ調査時の手掛かりは preview で十分。
    text_preview = result.text[:60].replace("\n", " ")
    text_suffix = "..." if len(result.text) > 60 else ""
    logger.info(
        "LLM 呼び出し完了 %s: latency_ms=%d input_tokens=%d output_tokens=%d "
        "finish_reason=%s text_len=%d text=%r%s",
        char_tag, result.latency_ms, result.input_tokens, result.output_tokens,
        result.finish_reason, len(result.text), text_preview, text_suffix,
    )
    return result
