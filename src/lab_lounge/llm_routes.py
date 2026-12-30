"""
llm_routes.py — GPT を、OpenAI へ直接つなぐか、Azure から呼ぶかを決める

責務:
  - 環境変数 L2_AZURE_MODELS に書いたモデルだけを、Azure から呼ぶ。書いていないモデルは、OpenAI へ直接つなぐ（既定）
  - Azure の宛先（AZURE_FOUNDRY_OPENAI_ENDPOINT）と鍵（AZURE_FOUNDRY_API_KEY）を読む。クライアントを作るのは llm.py
  - SDK を読み込まず、通信もしない。点検（preflight）と支出の記録（spend）も、ここの規則を読む

【WHY モデルごとに選ぶ】
  - Azure では、使うモデルを 1 つずつ「デプロイ」してから呼ぶ。全部まとめて切り替える作りだと、そろうまで使えない
  - 1 つずつ試せて、合わなければその 1 つだけを戻せる
  - キャラの設定（llm_provider と llm_model）は変えずに済む
  嬉しくない点: キャラのモデルを替えたら、一覧も書き替える。忘れると、そのモデルは直接の接続に戻る（声は出るが、
  請求先が変わる）。点検が、Azure から呼ぶモデルと、直接のままの GPT を並べて見せる。

【替えるものと、替えないもの】
  - 替えるのは、宛先と鍵だけ。モデルの名前、考える量、答えの型、道具、時間切れ、再試行は、直接つなぐときと同じ
  - 音声の書き起こしと、記憶の検索の埋め込みは、いつも OpenAI へ直接つなぐ
  - Azure が止まっても、OpenAI へ自動では切り替えない
"""

from __future__ import annotations

import os
import re
from urllib.parse import urlsplit

AZURE_MODELS_ENV = "L2_AZURE_MODELS"
AZURE_KEY_ENV = "AZURE_FOUNDRY_API_KEY"
AZURE_ENDPOINT_ENV = "AZURE_FOUNDRY_OPENAI_ENDPOINT"

# 鍵を送ってよい、Azure の LLM の宛先の終わり。
_AZURE_HOST_ENDS = (".openai.azure.com", ".services.ai.azure.com", ".cognitiveservices.azure.com")
# 見本の「<リソースの名前>」を書き換えずに使ったことに、送る前に気づくための形。
_HOST_SHAPE = re.compile(r"[a-z0-9-]+(\.[a-z0-9-]+)+")
_LOOPBACK_HOSTS = ("127.0.0.1", "localhost", "::1")


class RouteSettingError(ValueError):
    """Azure から呼ぶための設定（鍵、宛先）が無いか、形がおかしい。文言には値を入れない。"""


def azure_models() -> tuple[str, ...]:
    """Azure から呼ぶ、と環境変数に書かれたモデルの名前を返す（カンマ区切り。小文字にそろえ、空の項目は飛ばす）。"""
    names = (name.strip().lower() for name in os.environ.get(AZURE_MODELS_ENV, "").split(","))
    return tuple(dict.fromkeys(name for name in names if name))


def uses_azure(model: str) -> bool:
    """その GPT を Azure から呼ぶか。一覧の名前と、全部一致したときだけ真。

    WHY 前だけの一致にしない: "gpt-5.4" と書いたつもりで、gpt-5.4-mini と gpt-5.4-nano まで切り替わる。
    """
    return model.lower() in azure_models()


def azure_key() -> str:
    """Azure の鍵を環境変数から読む。

    Raises:
        RouteSettingError: 鍵が無いか、空白だけ
    """
    key = os.environ.get(AZURE_KEY_ENV, "").strip()
    if not key:
        raise RouteSettingError(f"{AZURE_KEY_ENV} がありません（{AZURE_MODELS_ENV} のモデルは、Azure から呼びます）")
    return key


def azure_base_url() -> str:
    """Azure の宛先（AZURE_FOUNDRY_OPENAI_ENDPOINT）から、OpenAI の SDK に渡す base_url を作る。

    読むのは scheme と host だけ。画面からコピーした長い URL（/openai/deployments/… や /api/projects/… まで付いたもの）でも、
    host だけでもよい。モデルを呼ぶだけなので、プロジェクトの名前は要らない。

    送るモデルの名前は、Azure で付けたデプロイの名前になる。L2 は、モデル名をそのまま送る。
    WHY 名前の対応表を持たない: デプロイは自分で名前を付けて作るので、モデル名と同じにすれば表が要らない。表があると、
         別のモデルを指したまま気づかないことがある。

    Raises:
        RouteSettingError: 宛先が無い、https でない、Azure の宛先でない（鍵を知らない相手へ送らない）。
            手元の試し（loopback）だけは、http も受け付ける
    """
    raw = os.environ.get(AZURE_ENDPOINT_ENV, "").strip()
    if not raw:
        raise RouteSettingError(f"{AZURE_ENDPOINT_ENV} がありません（{AZURE_MODELS_ENV} のモデルは、Azure から呼びます）")
    try:
        parts = urlsplit(raw if "://" in raw else f"https://{raw}")
        host, port = (parts.hostname or "").lower(), parts.port
    except ValueError:  # port が数字でない、[ ] が閉じていない、など
        raise RouteSettingError(f"{AZURE_ENDPOINT_ENV} が URL の形ではありません") from None
    is_azure = parts.scheme == "https" and is_azure_host(host) and _HOST_SHAPE.fullmatch(host)
    if not is_azure and host not in _LOOPBACK_HOSTS:
        raise RouteSettingError(
            f"{AZURE_ENDPOINT_ENV} が、Azure の宛先（https://<リソースの名前>.openai.azure.com/ など）ではありません"
        )
    shown_host = f"[{host}]" if ":" in host else host
    return f"{parts.scheme}://{shown_host}{f':{port}' if port else ''}/openai/v1/"


def is_azure_host(host: str) -> bool:
    """宛先の host が、Azure の LLM のものか。"""
    return host.lower().endswith(_AZURE_HOST_ENDS)
