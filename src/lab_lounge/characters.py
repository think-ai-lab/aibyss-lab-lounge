"""
characters.py — AITuber キャラクターレジストリ

責務:
  - AITuber キャラクター定義を一元管理する
  - キャラクター slug による検索、デフォルトキャラクターの解決
  - システムプロンプトファイルの読み込み

【キャラクター一覧】
  mimi     — ミミ・オクタヴィア (AI 解説担当)
  chisame  — 波心ちさめ (情報・知識担当)
  sakura   — 八重笠さくら (感情・道徳担当)
  octamaid — オクタメイド (補助員ボット)
  ruka     — 坂東ルカ (配信者本人のキャラ。声はまだ無く、声で話す経路も無い = speaks=False)
  aruka    — アルカ (AI ホスト。進行・整理役)

【設計判断】
  環境変数は L2_DEFAULT_SPEAKER (デフォルトキャラクター slug) のみ。
  キャラクター固有の設定はこのファイルで定義し、環境変数爆発を防ぐ。
"""

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

# システムプロンプトの配置ディレクトリ
_PROMPTS_DIR = Path(__file__).resolve().parent / "system_prompts"


@dataclass(frozen=True)
class CharacterConfig:
    """AITuber キャラクター設定。"""

    slug: str
    display_name: str
    wake_word: str | None
    tts_provider: str
    tts_voice: str
    system_prompt_file: str
    llm_provider: str = "openai"
    llm_model: str = ""          # 空文字 = 環境変数 L2_LLM_MODEL のデフォルトを使用
    filler_model: str = ""       # 空文字 = 環境変数 L2_LLM_FILLER_MODEL のデフォルトを使用
    porcupine_model: str | None = None
    aliases: list[str] = field(default_factory=list)
    # 呼びかけ用の親しみのある通り名 (例: 「ちさめ」「さくら」)。空文字なら
    # display_name を使う。ask_character の導入セリフ生成時に target に直接
    # 語りかける際、フルネーム ("波心ちさめ") よりも自然になるため使用する。
    nickname: str = ""
    # VOICEPEAK ナレーター固有の emotion キー名。
    # フィラー LLM プロンプトに含めて JSON 出力を誘導する。
    # 空タプル = emotion 非対応 (voicevox 等) → フィラーはプレーンテキスト生成。
    voicepeak_emotion_keys: tuple[str, ...] = ()
    # 実キャラ system prompt が無い場合 (= fork でキャラ資産を削除した環境など) に
    # 代替で読む samples/ 内のサンプル prompt 名。
    # 実ファイルがあれば常にそちらが優先される (このフォールバックは構造を保ったまま
    # 起動可能にするためのもの。詳細は CHARACTERS.md)。
    sample_fallback: str = "sample_logic.md"
    # このキャラが声で話す経路を持つか。False のキャラは、協働の相手 (ask_character)、
    # preflight の既定の点検、定型句の WAV づくり (scripts/generate_filler_cache.py の既定) から外す。
    # WHY: 声の設定 (tts_provider / tts_voice) は必須の項目なので、「声がまだ無い」ことを値では表せない。
    #      話す経路をこの 1 か所で閉じ、無い声で合成を試みて失敗する道を作らない。
    speaks: bool = True


# ─── キャラクター定義 ────────────────────────────────────────────────

CHARACTER_REGISTRY: dict[str, CharacterConfig] = {
    "mimi": CharacterConfig(
        slug="mimi",
        display_name="ミミ・オクタヴィア",
        nickname="ミミ",
        wake_word="ミミ様",
        # TTS: irodori VoiceDesign（確定版）。サイドカー起動が前提
        #   （aibyss.ps1 start -Irodori）。VOICEPEAK に戻すには
        #   tts_provider="voicepeak" / tts_voice="Asumi Ririse"。
        #   tts_voice は reference_voices/voices.json の voices.<key>（例 "mimi"）。
        tts_provider="irodori_vd",
        tts_voice="mimi",
        system_prompt_file="system_mimi.txt",
        sample_fallback="sample_empath.md",  # 実キャラ資産が無い環境での代替サンプル (感情寄り)
        llm_provider="openai",
        llm_model="gpt-5.5",
        filler_model="gpt-5.4-mini",
        porcupine_model="mimi-sama_ja_windows_v4_0_0.ppn",
        aliases=["ミミ", "お嬢様"],
        # irodori pose-only 化に伴い emotion 軸オフ（pose + speed で表現）。VOICEPEAK に
        # 戻す場合は ("happy","fun","angry","sad","sulky") を復元 + プロンプトの emotion 復元。
        voicepeak_emotion_keys=(),
    ),
    "chisame": CharacterConfig(
        slug="chisame",
        display_name="波心ちさめ",
        nickname="ちさめ",
        wake_word="ちさめさん",
        # TTS: irodori VoiceDesign（確定版）。VOICEPEAK に戻すには
        #   tts_provider="voicepeak" / tts_voice="Miyamai Moca"。
        tts_provider="irodori_vd",
        tts_voice="chisame",
        system_prompt_file="system_chisame.txt",
        llm_provider="google",
        llm_model="gemini-3.1-pro-preview",
        filler_model="gemini-3.1-flash-lite",
        porcupine_model="chisame-san_ja_windows_v3_0_0.ppn",
        aliases=["ちさめ"],
        # irodori pose-only 化に伴い emotion 軸オフ。VOICEPEAK に戻す場合は
        # ("bosoboso","doyaru","honwaka","angry","teary") を復元 + プロンプトの emotion 復元。
        voicepeak_emotion_keys=(),
    ),
    "sakura": CharacterConfig(
        slug="sakura",
        display_name="八重笠さくら",
        nickname="さくら",
        wake_word="さくらさん",
        # TTS: irodori VoiceDesign（確定版）。VOICEPEAK に戻すには
        #   tts_provider="voicepeak" / tts_voice="Haruno Sora"。
        tts_provider="irodori_vd",
        tts_voice="sakura",
        system_prompt_file="system_sakura.txt",
        sample_fallback="sample_empath.md",  # 実キャラ資産が無い環境での代替サンプル (感情寄り)
        llm_provider="anthropic",
        llm_model="claude-sonnet-4-6",
        filler_model="claude-haiku-4-5",
        porcupine_model="sakura-san_ja_windows_v3_0_0.ppn",
        aliases=["さくら", "桜さん", "桜"],
        # irodori pose-only 化に伴い emotion 軸オフ。VOICEPEAK に戻す場合は
        # ("happy","sad","angry","whisper","cool") を復元 + プロンプトの emotion 復元。
        voicepeak_emotion_keys=(),
    ),
    "octamaid": CharacterConfig(
        slug="octamaid",
        display_name="オクタメイド",
        nickname="オクタメイド",
        wake_word="オクタメイド",
        tts_provider="voicevox",
        tts_voice="89", # Voidoll
        system_prompt_file="system_octamaid.txt",
        porcupine_model="octamaid_ja_windows_v4_0_0.ppn",
        aliases=["オクタメイド(仮)"],
    ),
    "ruka": CharacterConfig(
        slug="ruka",
        display_name="坂東ルカ",
        nickname="ルカ",
        wake_word=None,
        # TTS: ほかのキャラと同じ irodori VoiceDesign にそろえる。ただし声はまだ無い
        #   (reference_voices/voices.json に ruka の項目が無い)。ruka は配信者本人のキャラで、
        #   呼びかけと挙手の振り分けからは router で外している。協働の相手からも speaks=False で外す。
        #   機械的に話す必要が出たら、ルカ本人の声をサンプルに irodori で声を作り、voices.json に
        #   ruka を足してから speaks を True にする。以前の暫定の声 (VOICEPEAK の Frimomen) は
        #   破棄した (収録録画では、ルカの代わりにアルカが出演するため)。
        tts_provider="irodori_vd",
        tts_voice="ruka",
        system_prompt_file="system_ruka.txt",
        sample_fallback="sample_empath.md",  # 実キャラ資産が無い環境での代替サンプル (感情寄り)
        porcupine_model=None,
        aliases=["ルカ"],
        speaks=False,
    ),
    "aruka": CharacterConfig(
        slug="aruka",
        display_name="アルカ",
        nickname="アルカ",
        # 暫定 wake word。.ppn 未整備のため Porcupine 検知は porcupine_model=None で当面オフ
        # （ルーティングは name/aliases のテキスト一致で可能）。
        wake_word="アルカさん",
        # TTS: irodori VoiceDesign（確定版、AI ホスト）。VOICEVOX に戻すなら
        #   tts_provider="voicevox" / tts_voice=<冥鳴ひまりの style id>。
        tts_provider="irodori_vd",
        tts_voice="aruka",
        system_prompt_file="system_aruka.txt",
        porcupine_model=None,
        aliases=["アルカ", "Aルカ", "アルカさん"],
        # アルカは emotion パラメータを持たない（LLM 出力は {speed, pose, response}）。
        # 感情は pose + speed + 文体で表現。空タプル = フィラーは emotion JSON を生成しない。
        voicepeak_emotion_keys=(),
    ),
}


# ─── 公開 API ────────────────────────────────────────────────────────


def get_character(slug: str) -> CharacterConfig:
    """
    slug でキャラクターを取得する。

    Raises:
        KeyError: 未知の slug
    """
    config = CHARACTER_REGISTRY.get(slug)
    if config is None:
        available = ", ".join(f'"{s}"' for s in CHARACTER_REGISTRY)
        raise KeyError(f"未知のキャラクター slug: {slug!r}。利用可能: {available}")
    return config


def get_default_character() -> CharacterConfig:
    """
    デフォルトキャラクターを返す。

    環境変数 L2_DEFAULT_SPEAKER で slug を指定可能 (default: "octamaid")。
    """
    slug = os.environ.get("L2_DEFAULT_SPEAKER", "octamaid")
    try:
        return get_character(slug)
    except KeyError:
        logger.warning(
            "L2_DEFAULT_SPEAKER=%r は未知の slug です。octamaid にフォールバックします。",
            slug,
        )
        return CHARACTER_REGISTRY["octamaid"]


def get_all_characters() -> list[CharacterConfig]:
    """全キャラクターをリストで返す。"""
    return list(CHARACTER_REGISTRY.values())


def load_system_prompt(config: CharacterConfig) -> str:
    """
    キャラクターのシステムプロンプトをファイルから読み込む。

    実キャラのプロンプトがあればそれを読む (従来通り・完全に同一挙動)。
    無い場合 (= fork でキャラ資産を削除した環境など) は samples/<sample_fallback> に
    フォールバックし、構造を保ったまま起動できるようにする。
    samples/ が「追加キャラ」としてレジストリに混入することはない (フォールバック専用)。

    Args:
        config: 対象キャラクターの設定

    Returns:
        プロンプトテキスト (実キャラ、無ければサンプル)

    Raises:
        FileNotFoundError: 実キャラ・サンプルのどちらも見つからない
    """
    path = _PROMPTS_DIR / config.system_prompt_file
    if path.is_file():
        return path.read_text(encoding="utf-8")
    # 実キャラ prompt 不在 → サンプルにフォールバック (キャラ資産を除いた環境でも起動できるように)。
    sample_path = _PROMPTS_DIR / "samples" / config.sample_fallback
    if sample_path.is_file():
        logger.warning(
            "実キャラ system prompt が見つかりません (%s)。サンプル %s で代替起動します"
            " (キャラ資産を削除した環境向けの動作です。詳細は CHARACTERS.md)。",
            config.system_prompt_file, config.sample_fallback,
        )
        return sample_path.read_text(encoding="utf-8")
    raise FileNotFoundError(
        f"システムプロンプトが見つかりません: {path} (サンプル {sample_path} も不在)"
    )
