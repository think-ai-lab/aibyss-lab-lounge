"""
契約テスト: 起動の点検が、キーとモデルを提供元に聞く口（preflight の _ask_provider と _refusal）

本物の SDK を通して、各社へ何を聞きに行き、断りをどう読むかを確かめる。応答の形は、2026-12-31 に実 API へ
料金のかからない問い合わせを送って確かめたもの。
"""

from __future__ import annotations

import time
from typing import Any

import pytest

from fake_llm import FakeLLMServer, Reply
from lab_lounge import preflight

_GOOGLE_BAD_KEY = {
    "code": 400, "message": "API key not valid.", "status": "INVALID_ARGUMENT",
    "details": [{"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": "API_KEY_INVALID"}],
}
_GOOGLE_BAD_REQUEST = {"code": 400, "message": "bad request", "status": "INVALID_ARGUMENT"}
# 次の 2 つは、実 API では出していない。公式の説明から作った形。
_GOOGLE_BLOCKED_KEY = {"code": 403, "message": "Your API key was reported as leaked.", "status": "PERMISSION_DENIED"}
_OPENAI_LIMITED_KEY = {"message": "You have insufficient permissions for this operation.", "type": "invalid_request_error", "code": None}

# つなぐ先 → (モデル, 聞きに行く道, ある, キーが通らない, モデルが無い)
_PROVIDERS: dict[str, tuple[str, str, dict[str, Any], Reply, Reply]] = {
    "openai": (
        "gpt-5.4-mini", "/v1/models/gpt-5.4-mini", {"id": "gpt-5.4-mini", "object": "model", "created": 0, "owned_by": "openai"},
        Reply(401, {"error": {"message": "x", "type": "invalid_request_error", "code": "invalid_api_key"}}),
        Reply(404, {"error": {"message": "x", "type": "invalid_request_error", "code": "model_not_found"}}),
    ),
    "azure": (
        "gpt-6.2-sol", "/openai/v1/models/gpt-6.2-sol", {"id": "gpt-6.2-sol-2026-11-05", "object": "model", "created": 0, "owned_by": "x"},
        Reply(401, {"error": {"code": "401", "message": "x"}}),
        Reply(404, {"error": {"code": "notFound", "message": "x"}}),
    ),
    "anthropic": (
        "claude-haiku-4-5", "/v1/models/claude-haiku-4-5",
        {"type": "model", "id": "claude-haiku-4-5-20251001", "display_name": "x", "created_at": "2025-10-01T00:00:00Z"},
        Reply(401, {"type": "error", "error": {"type": "authentication_error", "message": "x"}}),
        Reply(404, {"type": "error", "error": {"type": "not_found_error", "message": "x"}}),
    ),
    "google": (
        "gemini-helium", "/v1beta/models/gemini-helium", {"name": "models/gemini-helium", "displayName": "x"},
        Reply(400, {"error": _GOOGLE_BAD_KEY}),
        Reply(404, {"error": {"code": 404, "message": "x", "status": "NOT_FOUND"}}),
    ),
}


@pytest.fixture
def answer(fake_llm: FakeLLMServer, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """偽のサーバを、いつも answer["reply"] で答えるようにする（モデルの情報を聞く道を、まだ持っていないため）。

    answer["wait"] に秒を入れると、その分だけ待ってから答える。
    """
    box: dict[str, Any] = {}

    def reply(_request: Any) -> Reply:
        time.sleep(box.get("wait", 0))
        return box["reply"]

    monkeypatch.setattr(fake_llm, "_next_reply", reply)
    monkeypatch.setenv("L2_AZURE_MODELS", "gpt-6.2-sol")
    return box


def _reading(target: str) -> str:
    """1 回聞いて、「ok」か、断りの読みを返す。"""
    try:
        preflight._ask_provider(target, _PROVIDERS[target][0])
    except Exception as exc:  # noqa: BLE001 - 読み方を確かめるテストなので、何でも受ける
        return preflight._refusal(exc)
    return "ok"


@pytest.mark.parametrize("target", _PROVIDERS)
def test_each_provider_is_asked_about_one_model(target, fake_llm, answer):
    """モデルの情報を 1 回だけ聞く。文は送らない。Azure のモデルだけが、Azure の道と鍵で聞きに行く。"""
    _, route, found, _, _ = _PROVIDERS[target]
    answer["reply"] = Reply(200, found)
    assert _reading(target) == "ok"
    (request,) = fake_llm.requests
    assert (request.route, request.body) == (route, {})
    assert (request.azure, request.azure_key) == (target == "azure",) * 2


@pytest.mark.parametrize("target", _PROVIDERS)
def test_refusals_are_told_apart(target, fake_llm, answer):
    """通らないキー、無いモデル、どちらでもない不調を読み分ける。断られても、くり返し聞かない。"""
    _, _, _, bad_key, no_model = _PROVIDERS[target]
    for reply, reading in ((bad_key, "key"), (no_model, "model"), (Reply(503, {"error": {"message": "x"}}), "")):
        answer["reply"] = reply
        fake_llm.requests.clear()
        assert _reading(target) == reading
        assert len(fake_llm.requests) == 1


@pytest.mark.parametrize(
    ("target", "status", "error", "reading"),
    [
        ("google", 400, _GOOGLE_BAD_REQUEST, ""),  # ほかの理由の 400 を、キーのせいにしない
        ("google", 403, _GOOGLE_BLOCKED_KEY, "key"),
        ("openai", 401, _OPENAI_LIMITED_KEY, ""),  # モデルの一覧を読む権限だけが無いキーでも、答えは作れる
    ],
)
def test_reasons_other_than_the_usual_ones(target, status, error, reading, answer):
    answer["reply"] = Reply(status, {"error": error})
    assert _reading(target) == reading


@pytest.mark.parametrize("target", _PROVIDERS)
def test_a_silent_provider_does_not_hold_the_start(target, answer, monkeypatch):
    """答えが来ないときは、決めた秒数であきらめる。起動を長く待たせない。"""
    answer["reply"] = Reply(200, _PROVIDERS[target][2])
    assert _reading(target) == "ok"  # 部品を読みこむ時間を、下の秒数に入れない
    monkeypatch.setattr(preflight, "_ACCESS_TIMEOUT_SEC", 0.3)
    answer["wait"] = 10
    started = time.monotonic()
    assert _reading(target) == ""
    assert time.monotonic() - started < 5
