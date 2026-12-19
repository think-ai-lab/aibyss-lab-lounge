"""
persona_hash.py — 人格（設定文と Skills）の版を、ハッシュで表す

責務:
  - persona_hashes:          キャラ 1 人ぶんの、設定文（system prompt）と Skills のハッシュ
  - describe_persona_hashes: 声で話すキャラ全員ぶんを、実行ログに 1 行で出せる文字列にする

【WHY 実行ログに版を残すか】
  食べ比べや聴き比べの記録に、「どの版の設定文で話したか」を残すため。設定文や Skills を直すとハッシュが
  変わるので、実行ログの 1 行を見れば、前の回と同じ版かどうかが分かる。出すのは先頭 16 桁のハッシュだけで、
  本文は出さない。

【WHY probe から移したか】
  persona_hashes は、もとは計測の道具（probe）にあった。run_loop からも使うことになったが、本番のモジュールは
  計測の道具を import しない決まり（tests/test_spend.py）なので、本番側のこのモジュールへ移し、probe は
  ここから import している。probe.persona_hashes という名前は、そのまま使える。

【注意】
  設定文は、ターンごとにファイルから読み直される（キャッシュしていない）。ここで出すのは、呼んだ時点のファイルの
  ハッシュなので、起動の時に呼べば「起動したときの版」になる。起動後にファイルを書き換えると、次のターンから
  新しい版で話すが、この行は変わらない（配信中に設定文を書き換えない運用が前提）。
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable


def _sha(value: str) -> str:
    """文字列の SHA-256 の先頭 16 桁。"""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()[:16]


def persona_hashes(slug: str) -> dict[str, str | None]:
    """人格ファイルと Skills のハッシュ（再現のため。中身は残さない）。

    Args:
        slug: キャラの識別子（例: ``"mimi"``）

    Returns:
        ``{"persona_sha": 設定文のハッシュ（ファイルが無ければ None）, "skills_sha": Skills のハッシュ}``。
        どちらも SHA-256 の先頭 16 桁。

    Raises:
        KeyError: 未知の slug（``characters.get_character`` の失敗）
    """
    # WHY 関数の中で import: characters と skill_loader は、この関数を呼ぶ時にだけ要る。
    #     呼ぶ時に読むことで、テストが差し替えた関数（load_system_prompt など）もそのまま使われる。
    from .characters import get_character, load_system_prompt
    from .skill_loader import build_skills_prompt

    try:
        persona = _sha(load_system_prompt(get_character(slug)))
    except FileNotFoundError:
        persona = None
    return {"persona_sha": persona, "skills_sha": _sha(build_skills_prompt(slug))}


def describe_persona_hashes(slugs: Iterable[str] | None = None) -> str:
    """声で話すキャラ全員の人格のハッシュを、実行ログに出せる 1 行の文字列にする。

    形は ``mimi persona=<16 桁> skills=<16 桁> / chisame persona=… skills=…``（キャラの登録の順）。
    設定文のファイルが無いキャラは ``persona=none``。

    WHY 失敗しても止まらない: これは記録のための補助で、配信の起動を止めてはいけない。1 人の計算が失敗したら、
    その人だけ ``<slug> unavailable(<例外の型の名前>)`` とし、ほかの人のぶんは出す。例外の文言は書かない
    （設定文の中身が入りうるため）。

    Args:
        slugs: 出すキャラの識別子。None なら、キャラの登録のうち声で話すもの（``speaks=True``）すべて。

    Returns:
        1 行の文字列（改行を含まない）
    """
    if slugs is None:
        from .characters import get_all_characters

        slugs = [config.slug for config in get_all_characters() if config.speaks]

    parts: list[str] = []
    for slug in slugs:
        try:
            found = persona_hashes(slug)
        except Exception as exc:  # noqa: BLE001 - 記録のための補助。1 人の失敗で、ほかの人の記録も起動も止めない
            parts.append(f"{slug} unavailable({type(exc).__name__})")
            continue
        parts.append(f"{slug} persona={found['persona_sha'] or 'none'} skills={found['skills_sha']}")
    return " / ".join(parts)
