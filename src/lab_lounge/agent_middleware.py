"""
agent_middleware.py — 話し手の Agent に足す、道具の動かし方の決まり

責務:
  - 声を出す道具（ほかのキャラに聞く ask_character_tool）を、1 つずつ動かす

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
from langchain_core.messages import ToolMessage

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
