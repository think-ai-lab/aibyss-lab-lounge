"""
送信内容のダイジェスト（golden）

SDK が偽の LLM サーバへ送った要求を、文字列の中身を伏せた形（ダイジェスト）にして、
tests/contract/goldens/ の golden と比べる。SDK や LangChain を上げて、送る引数の名前、構造、
数値、ヘッダが変わると、ここが赤くなる。ふだんは書き換えない。

更新のしかた:
    uv run --frozen --all-extras pytest tests/contract --update-goldens
    git diff tests/contract/goldens/     # 差分を 1 行ずつ読んでから commit する

ダイジェストに残すもの:
    - 本文の鍵の構造、数値、真偽値、null
    - 許可した鍵（_KEPT_STRING_KEYS）の文字列。モデル名、役割、道具の名前、tool_choice、必須の引数の名前など
    - パスと、送られたヘッダの名前、許可したヘッダの値（fake_llm.RECORDED_HEADER_VALUES）
    ほかの文字列は "<str>" にする。

WHY 文字列の中身を残さない: system prompt に今日の日付やキャラの設定が入るので、中身や長さを残すと
    golden が日ごとに変わる。ここで見たいのは SDK が送る形と引数の変化で、文面ではない。
WHY 20 本: raw の SDK（router）と call_llm が 3 社ずつ、本応答の Agent と協働先の Agent が 6 本ずつ。
    同じ社でも道ごとに SDK の層が違う（raw / LangChain の adapter / Agent の束ね方）ので、道ごとに残す。
    協働先を別に残すのは、本応答の Agent と道具の束ね方が違うため（応答の型がなく、ask_character を持たない）。
    Agent の 6 本は、声で話す 5 人と、L2_LLM_MODEL の既定のモデル（chat）。5 人の OpenAI は Responses API、既定の
    モデルだけが Chat Completions で送る。
    協働先が 2 往復なのは、道具の呼び出しと結果を次の要求へ載せて返す形まで見るため。
    残りの 2 本は、考えた跡つきで道具を呼ぶ本応答の Agent: OpenAI の Responses API と、Gemini 4 の世代。
    本応答の Agent の golden は 1 往復で終わるので、考えた跡を次の要求へ載せて返す形は、ここで残す。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from lab_lounge import graph
from lab_lounge.characters import _PROMPTS_DIR, get_character
from lab_lounge.llm import ModelSettings, call_llm, get_model_settings
from lab_lounge.mcp_servers.ask_character import _run_collaboration_agent
from lab_lounge.router import _call_router_llm

_GOLDEN_DIR = Path(__file__).resolve().parent / "goldens"

# 中身を残す文字列の鍵。値が SDK の挙動の印になるもの（モデル名、役割、道具の名前、強制の仕方など）。
_KEPT_STRING_KEYS = frozenset({
    "model",
    "type",
    "role",
    "name",
    "tool_choice",
    "reasoning_effort",
    "responseMimeType",
    "mode",
    "title",
    "format",
    # 必須の引数の名前と列挙の値は、型の中身そのもの。SDK が落とすと構造化が崩れる。
    "required",
    "enum",
    # 前置きを提供元に覚えさせる長さ。単価が変わる。
    "ttl",
})

# golden に入ってはいけない、鍵の形の文字列（OpenAI / Anthropic の sk-、Google の AIza）。
_KEY_SHAPES = ("sk-", "AIza")

_RAW_MODELS = {"anthropic": "claude-haiku-4-5", "openai": "gpt-5.4-mini", "google": "gemini-3.1-flash-lite"}
# Agent（本応答と協働先）を流す人。声で話す全員と、モデルを決めていないキャラ（オクタメイドに、既定のモデルで話させる）。
_CHAT = "chat"
_AGENTS = ["mimi", "chisame", "sakura", "octamaid", "aruka", _CHAT]
# 考えた跡つきで道具を呼ぶ、本応答の Agent の形（2 往復）。golden の名前 → (提供元, モデル, 流すキャラ)。
# モデルごとの違い（考える量など）は test_contract_openai_google_settings.py が見る。
_THINKING_SHAPES = {
    "agent_gpt_6": ("openai", "gpt-6.2-sol", "mimi"),
    "agent_gemini_4": ("google", "gemini-helium", "chisame"),
}


def _agent_of(who: str) -> tuple[str, str, str]:
    """流すキャラと、本応答の (provider, model) を返す。"""
    if who == _CHAT:
        return "octamaid", "openai", "gpt-5.4-mini"
    char = get_character(who)
    return who, char.llm_provider, char.llm_model


def digest(value: Any, key: str | None = None) -> Any:
    """要求の本文を、文字列の中身を伏せた形にする。

    Args:
        value: 本文（またはその一部）
        key:   value が入っていた鍵の名前（文字列を残すかどうかの判断に使う）
    """
    if isinstance(value, dict):
        return {k: digest(v, k) for k, v in sorted(value.items())}
    if isinstance(value, list):
        return [digest(v, key) for v in value]
    if isinstance(value, str):
        return value if key in _KEPT_STRING_KEYS else "<str>"
    return value


def _request_digest(req) -> dict[str, Any]:
    """記録した要求 1 件を、golden に書く形にする。"""
    return {
        "path": req.path,
        "header_names": req.header_names,
        "headers": dict(sorted(req.headers.items())),
        "body": digest(req.body),
    }


def _check_golden(name: str, requests: list, update: bool) -> None:
    """要求の列のダイジェストを golden と比べる。update なら書き直す。"""
    text = json.dumps([_request_digest(r) for r in requests], ensure_ascii=False, indent=2, sort_keys=False) + "\n"
    for shape in _KEY_SHAPES:
        assert shape not in text, f"golden に鍵の形の文字列 {shape!r} が入っている"
    path = _GOLDEN_DIR / f"{name}.json"
    if update:
        _GOLDEN_DIR.mkdir(exist_ok=True)
        path.write_text(text, encoding="utf-8", newline="\n")
        return
    assert path.is_file(), f"golden がありません: {path.name}。--update-goldens で作り、差分を読んでから commit してください"
    expected = path.read_text(encoding="utf-8")
    assert text == expected, (
        f"{path.name} と送信内容が違います。SDK の更新なら --update-goldens で書き直し、git diff を読んでください"
    )


@pytest.mark.parametrize("provider", list(_RAW_MODELS))
def test_router_request_digest(fake_llm, update_goldens, provider):
    """raw の SDK（router）が送る要求の形。"""
    _call_router_llm(_RAW_MODELS[provider], "宛先を判定してください。", "ミミちゃん、こんにちは")

    _check_golden(f"router_{provider}", fake_llm.requests_for(provider), update_goldens)


@pytest.mark.parametrize("provider", list(_RAW_MODELS))
def test_call_llm_request_digest(fake_llm, update_goldens, provider):
    """call_llm（LangChain の adapter）が送る要求の形。"""
    call_llm("やあ", model=_RAW_MODELS[provider], provider=provider, system_prompt="あなたはテストのキャラです。")

    _check_golden(f"call_llm_{provider}", fake_llm.requests_for(provider), update_goldens)


@pytest.mark.parametrize("who", _AGENTS)
def test_agent_request_digest(agent_env, update_goldens, who):
    """Agent（create_agent）が送る要求の形。構造化の応答で 1 往復に終わる。"""
    slug, provider, model = _agent_of(who)
    # 応答の型の立ち絵の欄は、設定文に一覧があるかで決まる。代わりのサンプルには一覧があり、本物のオクタメイドには無い
    if slug == "octamaid" and not (_PROMPTS_DIR / get_character(slug).system_prompt_file).is_file():
        pytest.skip("実キャラ prompt が無い環境 (キャラ資産を削除した fork 等)")

    graph.run_graph(
        "やあ", model=model, provider=provider, system_prompt="あなたはテストのキャラです。",
        character_slug=slug, common=agent_env.common,
    )

    _check_golden(f"agent_{who}", agent_env.llm.requests_for(provider), update_goldens)


@pytest.mark.parametrize("name", list(_THINKING_SHAPES))
def test_thinking_shape_request_digest(agent_env, update_goldens, monkeypatch, name):
    """考えるモデルの Agent が送る要求。考えた跡つきで検索の道具を呼び、2 往復めで、その跡を返しながら答える。"""
    provider, model, slug = _THINKING_SHAPES[name]
    monkeypatch.setattr("lab_lounge.mcp_servers.web_search.web_search", lambda *_a, **_k: "検索の結果")
    agent_env.llm.script(model, [("thinking_tool_call", {"name": "web_search_tool", "args": {"query": "新しいモデル"}})])
    agent_env.llm.scene(provider, "ok", text="見つけました")

    result = graph.run_graph(
        "やあ", model=model, provider=provider, system_prompt="あなたはテストのキャラです。",
        character_slug=slug, common=agent_env.common,
    )

    assert json.loads(result.text)["response"] == "見つけました"
    requests = agent_env.llm.requests_for(provider)
    assert len(requests) == 2, "道具を呼ぶ往復と、答える往復の 2 回ではありません"
    _check_golden(name, requests, update_goldens)


@pytest.mark.parametrize("who", _AGENTS)
def test_collaboration_request_digest(agent_env, update_goldens, monkeypatch, who):
    """協働先の Agent が送る要求の形。1 往復めで検索の道具を呼び、2 往復めで答える。

    WHY 答えの文、検索の回数、要求の数も確かめる: Agent が失敗するとフォールバックの単一ノードが答えるので、
    確かめないと、その要求を golden にしてしまう。
    """
    searches: list[str] = []

    def fake_search(query, *, time_range):
        searches.append(query)
        return "検索の結果"

    monkeypatch.setattr("lab_lounge.mcp_servers.web_search.web_search", fake_search)
    slug, provider, model = _agent_of(who)
    # WHY 考えるモデル（設定の表にあるもの）は考えた跡つき: 本物は、道具を呼ぶ応答に考えた跡の署名を付けて返し、次の要求で
    # 返してもらうのを待つ。跡の無い応答で流すと、返せているかが golden に出ない（Gemini は、LangChain が名前に 3 以上の
    # 番号があるモデルにだけ代わりの印を足すので、gemini-helium では欄ごと消える）。
    scene = "tool_call" if get_model_settings(model) == ModelSettings() else "thinking_tool_call"
    agent_env.llm.script(
        model,
        [(scene, {"name": "web_search_tool", "args": {"query": "新しいモデル", "time_range": "week"}})],
    )
    agent_env.llm.scene(provider, "ok", text="見つけました")

    answer = _run_collaboration_agent(
        question="どう思う？", model=model, provider=provider,
        combined_prompt="あなたはテストのキャラです。", character_slug=slug, common=agent_env.common,
    )

    assert answer == "見つけました"
    assert searches == ["新しいモデル"]
    requests = agent_env.llm.requests_for(provider)
    assert len(requests) == 2, "道具を呼ぶ往復と、答える往復の 2 回ではありません"
    _check_golden(f"collab_{who}", requests, update_goldens)
