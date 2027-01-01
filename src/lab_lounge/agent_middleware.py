"""
agent_middleware.py — 話し手の Agent に足す、道具の動かし方の決まり

責務:
  - 声を出す道具（ほかのキャラに聞く ask_character_tool）を、1 つずつ動かす
  - 1 回の返事で道具を動かす回数を、MAX_TOOL_CALLS までにする（聞かれた側の Agent にも付ける）

langchain の create_agent は、1 つの応答に道具の呼び出しが並ぶと、それぞれを別のスレッドで同時に動かす。
検索や記憶ならそのほうが速い。けれど「聞く」が 2 つ同時に動くと、導入のセリフが 2 つ重なり、2 人の答えも
交ざって鳴る。ここでは create_agent の公式の口（middleware）で道具の手前に入り、最初の 1 つだけを動かす。

WHY モデルへの要求で禁じない（OpenAI の parallel_tool_calls、Anthropic の disable_parallel_tool_use）:
  - Gemini には同じ印が無い。道具の側で守れば、どの提供元のモデルにも同じように効く
  - 印は、声を出さない検索の同時の呼び出しまで止める。送る中身も変わるので、道具の使い方を測り直すことになる

langchain を頭で読むので、graph.py は関数の中で import する（langchain を入れない構成でも、ほかの経路を動かすため）。
"""

from __future__ import annotations

import logging
from typing import Any

from langchain.agents.middleware import wrap_tool_call
from langchain_core.messages import HumanMessage, ToolMessage

logger = logging.getLogger(__name__)

# 動いている間に声が鳴る道具の名前。graph._load_mcp_tools が付ける名前と同じにする（テストで見張っている）。
SOUNDING_TOOLS: frozenset[str] = frozenset({"ask_character_tool"})

# 動かさなかった呼び出しの結果として、モデルへ返す文。視聴者には見えない。
WAIT_YOUR_TURN = (
    "まだ聞いていません。一度に聞けるのは 1 人だけです。"
    "先に呼んだ相手の答えを読んでから、まだ聞く必要があれば、もう一度この道具を呼んでください。"
)


def _calls_in_same_reply(messages: list[Any], call_id: str | None) -> list[Any]:
    """この呼び出しと同じ応答に並んだ、道具の呼び出しを、書かれた順に返す。

    WHY 最後の発言を見て済ませない: 応答の型を道具として渡すモデル（ToolStrategy）では、「聞く」と答えが同じ応答に
         並ぶことがある。そのとき最後の発言は、LLM の応答ではなく、答えの道具の結果になる。

    Args:
        messages: Agent がここまでに積んだ発言
        call_id:  いま動かそうとしている呼び出しの id

    Returns:
        並んだ呼び出し。見つからなければ空
    """
    for message in reversed(messages):
        calls = getattr(message, "tool_calls", None) or []
        if any(call["id"] == call_id for call in calls):
            return calls
    return []


@wrap_tool_call
def one_voice_at_a_time(request, handler):
    """1 つの応答に声を出す道具が並んだら、最初の 1 つだけを動かす。

    残りは動かさずに WAIT_YOUR_TURN を結果として返す。モデルは最初の相手の答えを読み、まだ聞きたければ次の応答で
    もう一度呼ぶ。往復は 1 つ増えるが、2 人めへの問いを、1 人めの答えを踏まえて作り直せる。声を出さない道具には
    何もしない（今までどおり同時に動く）。

    答えの型の道具（ToolStrategy）まで同じ応答に並んだときは、そこでターンが終わる。モデルは WAIT_YOUR_TURN を
    読まないので、残りの相手には聞かないまま、その答えが読まれる。どれくらい起きるかは、下のログで数えられる。

    WHY 動かさない分にも結果を返す: 3 社とも、道具の呼び出しと結果が組になっていない要求を拒む。
    WHY 順番待ちにしない: 2 人めへの問いが、1 人めの答えを聞く前に書いたままになる。
    WHY 道具の中で数えない: どちらが先に動くかがスレッドしだいになり、書かれた順にならない。

    動かさない呼び出しは、1 ターンに聞ける回数（ask_character の _MAX_ASKS_PER_TURN）にも数えない。
    """
    call = request.tool_call
    if call["name"] not in SOUNDING_TOOLS:
        return handler(request)
    together = _calls_in_same_reply(request.state["messages"], call["id"])
    first = next((c for c in together if c["name"] in SOUNDING_TOOLS), call)
    if first["id"] != call["id"]:
        return ToolMessage(content=WAIT_YOUR_TURN, tool_call_id=call["id"], name=call["name"])
    if len(together) > 1:
        # どれくらい起きるかを後でログから数えるために、道具の名前だけを残す（問いや答えの文は書かない）。
        logger.info("声を出す道具が、ほかの呼び出しと同じ応答に並びました: %s", ", ".join(c["name"] for c in together))
    return handler(request)


# ─── 道具を呼べる回数 ─────────────────────────────────────────────

# 1 回の返事 (Agent の 1 回の実行) で動かす道具の数の上限。skills/common/tool_routing.md の「最大 3 回まで」と
# 同じ数にする (テストで見張っている)。
MAX_TOOL_CALLS = 3

# 上限を超えた呼び出しの結果として、モデルへ返す文。視聴者には見えない。
TOOL_LIMIT_REPLY = (
    f"道具を使えるのは、1 回の返事で {MAX_TOOL_CALLS} 回までです。もう呼ばずに、ここまでに分かったことと、"
    "いま知っていることで答えてください。分からないことは、分からないと言ってください。"
)


class ToolLimitExceeded(RuntimeError):
    """TOOL_LIMIT_REPLY を読んだモデルが、まだ道具を呼んだ。graph._run_agent が受けて、道具なしで答え直す。"""


def limit_tool_calls(tool_names: frozenset[str]):
    """道具を動かす回数を MAX_TOOL_CALLS までにする middleware を作る。

    検索や記憶が使えないと、モデルが言葉を変えて何度も呼び直し、その間キャラが黙る。行動の決まり
    (tool_routing.md) の文だけでは止まらないことがあったので、仕組みでも止める。

    上限を超えた呼び出しは動かさずに TOOL_LIMIT_REPLY を返す。その文を読んだ後の応答でまだ呼んだら、例外にする。
    1 つの応答に上限より多く並んだときは、書かれた順の先の分を動かし、残りに文を返す (まだ読んでいないので、
    例外にしない)。

    WHY 道具を渡さない形 (tools=[] や tool_choice) で止めない: 道具の履歴があるのに道具の宣言が無い要求の扱いは、
         提供元ごとに違う。例外にすれば、今ある単一ノードのフォールバックが答える。
    WHY 道具の中で数えず、積まれた発言から数える: 同じ応答の呼び出しは別のスレッドで同時に動くので、
         どれが先かがスレッドしだいになる。

    Args:
        tool_names: Agent に渡した道具の名前。応答の型の道具 (ToolStrategy) は数えないために使う

    Returns:
        create_agent の middleware。声を出す道具の決まり (one_voice_at_a_time) より内側に置く

    Raises:
        ToolLimitExceeded: (middleware の中で) 断りの文を読んだ後の呼び出し
    """

    @wrap_tool_call
    def tool_call_limit(request, handler):
        call = request.tool_call
        before, refused = _tool_calls_so_far(request.state["messages"], call["id"], tool_names)
        if before < MAX_TOOL_CALLS:
            return handler(request)
        # 問いや答えの文は書かず、道具の名前と回数だけを残す。
        logger.info("道具の回数の上限を超えたので動かしません: %s（%d 回め）", call["name"], before + 1)
        if refused:
            raise ToolLimitExceeded(f"道具を {MAX_TOOL_CALLS} 回までと知らせた後も、{call['name']} を呼びました")
        return ToolMessage(content=TOOL_LIMIT_REPLY, tool_call_id=call["id"], name=call["name"])

    return tool_call_limit


def _tool_calls_so_far(messages: list[Any], call_id: str | None, tool_names: frozenset[str]) -> tuple[int, bool]:
    """この実行の中で、この呼び出しより前に並んだ道具の呼び出しを数える。

    数えないもの: 最後の利用者の発言より前 (過去の会話) の分、tool_names に無い呼び出し (応答の型の道具)、
    声を出す道具のうち one_voice_at_a_time が見送る分 (同じ応答の 2 つめから)。

    Args:
        messages:   Agent がここまでに積んだ発言
        call_id:    いま動かそうとしている呼び出しの id
        tool_names: Agent に渡した道具の名前

    Returns:
        (前に並んだ呼び出しの数, モデルが TOOL_LIMIT_REPLY を読んだ後の呼び出しか)
    """
    start = max((i for i, m in enumerate(messages) if isinstance(m, HumanMessage)), default=-1) + 1
    count, refused = 0, False
    for message in messages[start:]:
        if isinstance(message, ToolMessage):
            refused = refused or message.content == TOOL_LIMIT_REPLY
            continue
        sounded = False
        for call in getattr(message, "tool_calls", None) or []:
            if call["id"] == call_id:
                return count, refused
            if call["name"] not in tool_names or (call["name"] in SOUNDING_TOOLS and sounded):
                continue
            sounded = sounded or call["name"] in SOUNDING_TOOLS
            count += 1
    return count, refused
