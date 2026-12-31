"""
kb_loader.py — Knowledge Base ドキュメント読み込み・チャンク化

責務:
  - aibyss-workspace/docs/kb/ 以下の Markdown ファイルを読み込む
  - ドキュメントを適切なサイズのチャンクに分割する
  - build_index.py から呼ばれる。pipeline.py からは直接呼ばない

【チャンク化戦略】
  1. Markdown の見出し（# / ## / ###）ごとに分ける
  2. 見出しの中を、空行区切りの段落に分ける
  3. MIN_CHARS 未満の段落は、同じ見出しの中の隣とまとめる
  4. MAX_CHARS を超える段落は、その長さで切る
  5. どのチャンクにも、文書の題名からその場所までの見出しを付ける

WHY 見出しを付けるか: 検索はチャンクを 1 つずつ取り出す。見出しが別のチャンクに入ると、残った表がだれの説明か
分からない。以前は、短い段落（見出しも含む）を前のチャンクへ足していたので、ちさめの表の終わりに「さくら」の
見出しが付いていた。
"""

import os
import re
from collections.abc import Iterator
from dataclasses import dataclass

MAX_CHARS = 800   # 1 チャンクの最大文字数（概算）
MIN_CHARS = 50    # これ未満の段落は、単独のチャンクにしない

_HEADING = re.compile(r"(#{1,3}) +\S")
_RULE = re.compile(r"[-*_]{3,}")  # 区切り線


@dataclass
class DocChunk:
    """分割済みドキュメントチャンク。"""
    doc_id: str    # "{ファイル名(拡張子なし)}_{連番}"
    text: str      # チャンクのテキスト
    source: str    # 元ファイル名（例: "think_ai_lab.md"）


def load_kb(kb_dir: str) -> list[DocChunk]:
    """
    kb_dir 内の全 .md ファイルを読み込みチャンク化して返す。

    Args:
        kb_dir: Knowledge Base ディレクトリのパス

    Returns:
        DocChunk のリスト（ファイル名アルファベット順）
    """
    chunks: list[DocChunk] = []
    md_files = sorted(f for f in os.listdir(kb_dir) if f.endswith(".md"))
    for filename in md_files:
        filepath = os.path.join(kb_dir, filename)
        with open(filepath, encoding="utf-8") as f:
            content = f.read()
        chunks.extend(_chunk_document(content, filename))
    return chunks


def _chunk_document(content: str, filename: str) -> list[DocChunk]:
    """
    Markdown テキストをチャンク化する。

    見出しだけで本文の無い節は、チャンクにしない（下の見出しのチャンクに、上の見出しとして付く）。
    """
    base = os.path.splitext(filename)[0]
    texts: list[str] = []
    for headings, section in _sections(content):
        paras = [p.strip() for p in re.split(r"\n{2,}", section)]
        merged: list[str] = []
        for para in paras:
            if not para or _RULE.fullmatch(para):
                continue
            if merged and min(len(para), len(merged[-1])) < MIN_CHARS:
                merged[-1] += "\n" + para
            else:
                merged.append(para)
        for para in merged:
            pieces = [para[i : i + MAX_CHARS].strip() for i in range(0, len(para), MAX_CHARS)]
            texts += ["\n".join([*headings, piece]) for piece in pieces if piece]
    return [DocChunk(doc_id=f"{base}_{idx}", text=text, source=filename) for idx, text in enumerate(texts)]


def _sections(content: str) -> Iterator[tuple[list[str], str]]:
    """(題名からその場所までの見出しの行, 本文) を、文書の順に返す。

    ``` で囲んだ中の行は、# で始まっていても見出しと数えない（シェルのコメントなど）。
    """
    path: list[tuple[int, str]] = []  # (見出しの段, 見出しの行)
    body: list[str] = []
    in_code = False
    for line in content.splitlines():
        if line.lstrip().startswith("```"):
            in_code = not in_code
        heading = None if in_code else _HEADING.match(line)
        if heading is None:
            body.append(line)
            continue
        yield [text for _, text in path], "\n".join(body)
        level = len(heading[1])
        path = [(lv, text) for lv, text in path if lv < level] + [(level, line.strip())]
        body = []
    yield [text for _, text in path], "\n".join(body)
