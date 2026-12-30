"""
fault_injection.py — 故障注入（配信前の確かめ用）

責務:
  - run_loop の --inject-invalid-key で、LLM 提供元の API キーを「無効な値」に差し替える。
    課金切れや無効なキーのとき（401 など）に、本番のコードの経路が、API のエラー文を読み上げず、
    無音にもならず、キャラの定型句で会話を続けるかを、実際に流して確かめるため
  - 配信（本番）では絶対に使えないようにする

【安全の作り（取り違えが一番怖い）】
  - dev のプロファイルと dev のストリームの、両方が揃っているときだけ受け付ける。
      dev のストリーム:    REDIS_STREAM_KEY が aibyss:events-dev と一致する
                           （未設定は bus が本番の既定へ向けるので受け付けない。空も受け付けない）
      dev のプロファイル:  L2_C2_URL が dev の C2（ポート 8101）を指す
                           （未設定は本番の既定の 8100 なので受け付けない。run_dev.ps1 が .env.dev から作る値）
    どちらかが崩れていれば、何も差し替えずに拒否する（FaultInjectionRefused）。
  - 差し替えるのは、このプロセスの中の環境変数（os.environ）だけ。.env などのファイルは読まず、書かない。
    プロセスが終われば元どおり（ほかのプロセスにも、次の起動にも残らない）。
  - 差し替える値は、鍵の形ではない固定の文字列（INVALID_KEY_VALUE）。本物の鍵の値は読まず、ログにも出さない。
  - 差し替えたときは WARNING を出す（配信の記録に、故障注入中だったことが残る）。
  - 点検（preflight）には載せない。点検は配信前の合格に使うので、故障を入れた実行を合格にしない。

【使い方】
  dev の環境（run_dev.ps1 が読み込む .env と .env.dev の設定）で、run_loop に渡す::

    uv run --frozen --all-extras --no-sync python -m lab_lounge.run_loop --wake-backend keyboard --inject-invalid-key openai

【注意】
  - 無効にした提供元の鍵は、そのプロセスのすべての呼び出しで無効になる。openai なら、本応答に加えて、
    filler、導入セリフ、埋め込み（記憶の検索）も失敗する。STT が openai なら文字起こしも失敗する。
  - google は GOOGLE_API_KEY と GEMINI_API_KEY の両方を差し替える（SDK がどちらを先に読むかに依らず無効にするため）。
  - openai は Azure の鍵も一緒に差し替える（GPT を Azure から呼ぶ設定でも、失敗を起こすため）。
"""

from __future__ import annotations

import logging
import os
from collections.abc import MutableMapping
from urllib.parse import urlsplit

from .llm_routes import AZURE_KEY_ENV

logger = logging.getLogger(__name__)

# 受け付ける提供元と、そのモデルを呼ぶときに使う API キーの環境変数。
PROVIDER_KEY_ENV: dict[str, tuple[str, ...]] = {
    "openai": ("OPENAI_API_KEY", AZURE_KEY_ENV),
    "anthropic": ("ANTHROPIC_API_KEY",),
    "google": ("GOOGLE_API_KEY", "GEMINI_API_KEY"),
}

# 差し替える値。どの提供元の鍵の形（sk-、sk-ant-、AIza など）でもなく、本物の鍵と偶然に一致しない固定の文字列。
# 各 SDK は鍵の形を検証せずに送り、API 側が 401 などの認証の失敗を返す。
INVALID_KEY_VALUE = "fault-injection-invalid-key"

# dev のストリームの名前と、dev の C2 のポート（.env.dev.example と run_dev.ps1 の約束）。
DEV_STREAM = "aibyss:events-dev"
DEV_C2_PORT = 8101


class FaultInjectionRefused(RuntimeError):
    """故障注入を受け付けない環境だった。何も差し替えていない。"""


def require_dev_environment(env: MutableMapping[str, str] | None = None) -> None:
    """dev のプロファイルと dev のストリームの両方が揃っていなければ、FaultInjectionRefused にする。

    Args:
        env: 見る環境。None なら os.environ

    Raises:
        FaultInjectionRefused: dev のストリームでない、または dev の C2 を指していない。
            文面は理由だけで、設定の値（URL など）は含めない
    """
    env = os.environ if env is None else env
    # 厳密に比べる。未設定は bus が本番の既定（aibyss:events）へ向けるので、dev とは読まない。
    if env.get("REDIS_STREAM_KEY") != DEV_STREAM:
        raise FaultInjectionRefused(
            f"REDIS_STREAM_KEY が dev のストリーム ({DEV_STREAM}) ではありません"
            "（未設定、空、本番、別の名前のどれか）。故障注入は dev のときだけ受け付けます。"
        )
    c2_url = (env.get("L2_C2_URL") or "").strip()
    try:
        port = urlsplit(c2_url).port if c2_url else None
    except ValueError:  # port が数字でない、範囲外など。崩れた設定は dev と読まない
        port = None
    if port != DEV_C2_PORT:
        raise FaultInjectionRefused(
            f"L2_C2_URL が dev の C2（ポート {DEV_C2_PORT}）を指していません"
            "（未設定は本番の既定の 8100 です）。故障注入は dev のときだけ受け付けます。"
        )


def inject_invalid_key(provider: str, *, env: MutableMapping[str, str] | None = None) -> list[str]:
    """提供元の API キーを、無効な値（INVALID_KEY_VALUE）に差し替える。

    Args:
        provider: PROVIDER_KEY_ENV のどれか（openai / anthropic / google）
        env:      差し替える環境。None なら os.environ（このプロセスだけ。ファイルは触らない）

    Returns:
        差し替えた環境変数の名前

    Raises:
        ValueError:            知らない提供元（何も差し替えない）
        FaultInjectionRefused: dev の環境でない（何も差し替えない）
    """
    if provider not in PROVIDER_KEY_ENV:
        raise ValueError(f"知らない提供元です: {provider!r}（{', '.join(PROVIDER_KEY_ENV)} のどれか）")
    env = os.environ if env is None else env
    require_dev_environment(env)

    names = PROVIDER_KEY_ENV[provider]
    # 鍵が元々なくても差し替える（鍵なしの別の失敗ではなく、「無効な鍵」の失敗を再現するため）。
    for name in names:
        env[name] = INVALID_KEY_VALUE
    logger.warning(
        "故障注入: %s の API キー (%s) を無効な値に差し替えました。このプロセスだけで、.env などのファイルは変えません。"
        "配信ではありません（dev の確かめ）。",
        provider, ", ".join(names),
    )
    return list(names)
