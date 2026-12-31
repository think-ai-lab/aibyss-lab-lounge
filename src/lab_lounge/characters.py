"""
characters.py — AITuber キャラクターレジストリ

責務:
  - AITuber キャラクター定義を一元管理する
  - キャラクター slug による検索、デフォルトキャラクターの解決
  - システムプロンプトファイルの読み込み
  - 話し手ごとの、ほかのキャラ (と配信者のルカ) の呼び方の表 (call_names) と、それを引く get_call_name()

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
    # 名前と同じ文字が入っていても、呼びかけと数えない言葉 (例: ミミ様の「ミミズ」、さくらさんの「桜」)。
    # router が名前を探すときは、長い言葉から先に当てる。だから「さくらさん、どう？」は呼びかけで、
    # 「さくらが咲いた」は数えない。別名と同じ言葉も書ける。カタカナの言葉は、最後まで書く (「ミミズク」は「ミミズ」と
    # 別に書く)。
    # WHY 別名から消すのでなく、分けて書く: 別名は、聞き取り (Whisper) に渡す綴りのヒントにも使う。「さくら」と「桜」を
    #   ヒントから消して、作った声で比べると、花の「桜」が「さくら」と書かれる回が増えた。
    not_calls: tuple[str, ...] = ()
    # 呼びかけ用の通り名 (例: 「ちさめ」「さくら」。敬称はつけない)。空文字なら display_name を使う。
    # 話し手ごとの決まった呼び方 (「さくらさん」など) は call_names が持つ。この値は、その表にない組で
    # 相手を呼ぶときの落ち先 (get_call_name を参照)。協働の指示などは、この値を直接使わない。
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
    # このキャラ (話し手) が、ほかのキャラと配信者のルカを呼ぶときの、決まった呼び方の表。
    # 相手の slug → 呼び方 (例: さくらさんの表では aruka → "アルカさん"、chisame → "ちさめ")。配信者のルカは "ruka"。
    # 引くときは get_call_name() を使う。表にない組は、相手の nickname (空なら display_name) に落ちる。
    # 出どころ: 2026-12 に決めた呼び方の表。設定文 (system_*.txt) の呼び方の行と同じ内容に保つ。
    #   呼び方を変えるときは、設定文の呼び方の行と一緒に直す (敬称つきの呼び方の食い違いは、
    #   tests/test_characters.py が見つける)。
    # WHY 設定文とは別に、コードにも持つ: 協働の指示 (導入セリフ、協働先へ渡す文、話し手へ返す文) はコードが組み立て、
    #   相手の名前も入れる。以前は相手を通り名 (nickname) で呼ぶよう LLM に指示していて、その指示が設定文の決まりより
    #   強く効き、アルカの導入セリフが、さくらを「さくらさん」でなく「さくら」と呼んだ。名前を入れる所は、すべてこの表から取る。
    # アルカを登録しない branch (公開の main など) では、各キャラの "aruka" の行も一緒に外す
    #   (登録にない相手の行は、残っていても使われないだけで、害はない)。
    call_names: dict[str, str] = field(default_factory=dict)


# ─── キャラクター定義 ────────────────────────────────────────────────

CHARACTER_REGISTRY: dict[str, CharacterConfig] = {
    "mimi": CharacterConfig(
        slug="mimi",
        display_name="ミミ・オクタヴィア",
        nickname="ミミ",
        wake_word="ミミ様",
        # TTS: irodori。サイドカー起動が前提（aibyss.ps1 start -Irodori）。VOICEPEAK に戻すには
        #   tts_provider="voicepeak" / tts_voice="Asumi Ririse"。
        #   tts_voice は、声の設定（reference_voices/ の voices-v5.json と voices.json）の
        #   voices.<key>（例 "mimi"）。"irodori_vd" という名前は、どちらの版の声でも使う。
        tts_provider="irodori_vd",
        tts_voice="mimi",
        system_prompt_file="system_mimi.txt",
        sample_fallback="sample_empath.md",  # 実キャラ資産が無い環境での代替サンプル (感情寄り)
        llm_provider="openai",
        # WHY もっと安い gpt-6.1-terra にしない: 声で聴き比べたとき、話し方で一度も選ばれなかった (5 問)。
        llm_model="gpt-6.2-sol",
        filler_model="gpt-5.4-mini",
        porcupine_model="mimi-sama_ja_windows_v4_0_0.ppn",
        aliases=["ミミ", "お嬢様"],
        not_calls=(
            "ミミズ", "ミミズク", "ミミヅク", "ミミイカ", "ミミック", "ミミックオクトパス", "ミミッキュ", "ミミガー",
        ),
        # irodori pose-only 化に伴い emotion 軸オフ（pose + speed で表現）。VOICEPEAK に
        # 戻す場合は ("happy","fun","angry","sad","sulky") を復元 + プロンプトの emotion 復元。
        voicepeak_emotion_keys=(),
        call_names={
            "ruka": "ルカ",
            "chisame": "ちさめ",
            "sakura": "さくら",
            "aruka": "アルカ",  # アルカを登録しない branch では、この行を外す
            "octamaid": "オクタメイド",
        },
    ),
    "chisame": CharacterConfig(
        slug="chisame",
        display_name="波心ちさめ",
        nickname="ちさめ",
        wake_word="ちさめさん",
        # TTS: irodori。VOICEPEAK に戻すには
        #   tts_provider="voicepeak" / tts_voice="Miyamai Moca"。
        tts_provider="irodori_vd",
        tts_voice="chisame",
        system_prompt_file="system_chisame.txt",
        llm_provider="google",
        # 設定文の「答え方のお手本」と組で選んだモデル。お手本は、答えの長さと話の広げ方を、前のモデル
        # （gemini-3.1-pro-preview）に寄せるために入れてある。戻すときは、設定文も一緒に戻す
        # （前のモデルは、お手本なしで選んだ）。
        llm_model="gemini-helium",
        filler_model="gemini-3.5-flash-lite",
        porcupine_model="chisame-san_ja_windows_v3_0_0.ppn",
        aliases=["ちさめ"],
        # irodori pose-only 化に伴い emotion 軸オフ。VOICEPEAK に戻す場合は
        # ("bosoboso","doyaru","honwaka","angry","teary") を復元 + プロンプトの emotion 復元。
        voicepeak_emotion_keys=(),
        call_names={
            "ruka": "ルカ",
            "mimi": "ミミ",
            "sakura": "さくら",
            "aruka": "アルカ",  # アルカを登録しない branch では、この行を外す
            "octamaid": "オクタメイド",
        },
    ),
    "sakura": CharacterConfig(
        slug="sakura",
        display_name="八重笠さくら",
        nickname="さくら",
        wake_word="さくらさん",
        # TTS: irodori。VOICEPEAK に戻すには
        #   tts_provider="voicepeak" / tts_voice="Haruno Sora"。
        tts_provider="irodori_vd",
        tts_voice="sakura",
        system_prompt_file="system_sakura.txt",
        sample_fallback="sample_empath.md",  # 実キャラ資産が無い環境での代替サンプル (感情寄り)
        llm_provider="anthropic",
        # WHY もっと安い claude-sonnet-5-5 にしない: ほかの人に聞くとよい問いで、聞かずに答えることがあった
        #   (同じ条件の 30 問で 2 問。5.6 は 0 問)。
        llm_model="claude-sonnet-5-6",
        filler_model="claude-haiku-4-5",
        porcupine_model="sakura-san_ja_windows_v3_0_0.ppn",
        aliases=["さくら", "桜さん", "桜"],
        # 花の話で、呼びかけの候補にしないため。呼ぶときは「さくらさん」。呼び捨ての「さくら、どう？」は届かない
        # （花の「桜、すごいですね」も「さくら、すごいですね」と書かれることがあり、書かれた文字では見分けられない）
        not_calls=("さくら", "桜"),
        # irodori pose-only 化に伴い emotion 軸オフ。VOICEPEAK に戻す場合は
        # ("happy","sad","angry","whisper","cool") を復元 + プロンプトの emotion 復元。
        voicepeak_emotion_keys=(),
        call_names={
            "ruka": "ルカさん",
            "mimi": "ミミさん",
            "chisame": "ちさめ",
            "aruka": "アルカさん",  # アルカを登録しない branch では、この行を外す
            "octamaid": "オクタメイドさん",
        },
    ),
    "octamaid": CharacterConfig(
        slug="octamaid",
        display_name="オクタメイド",
        nickname="オクタメイド",
        wake_word="オクタメイド",
        tts_provider="voicevox",
        tts_voice="89", # Voidoll
        system_prompt_file="system_octamaid.txt",
        # WHY 名前で書く: 空だと L2_LLM_MODEL に従うので、.env に残った古い名前のままになる。
        #   前の gpt-5.4-mini と同じ問いで測り、待ちは同じくらい（まん中 2.7 → 2.1 秒）で、費用が約 1/20 だった。
        llm_provider="openai",
        llm_model="gpt-6-luna",
        filler_model="gpt-6-luna",  # 協働の導入セリフも、これで作る
        porcupine_model="octamaid_ja_windows_v4_0_0.ppn",
        aliases=["オクタメイド(仮)"],
        call_names={
            "ruka": "ルカ",
            "mimi": "ミミ様",
            "chisame": "ちさめさん",
            "sakura": "さくらさん",
            "aruka": "アルカ",  # アルカを登録しない branch では、この行を外す
        },
    ),
    "ruka": CharacterConfig(
        slug="ruka",
        display_name="坂東ルカ",
        nickname="ルカ",
        wake_word=None,
        # TTS: ほかのキャラと同じ irodori にそろえる。ただし声はまだ無い
        #   (reference_voices/ の声の設定に ruka の項目が無い)。ruka は配信者本人のキャラで、
        #   呼びかけと挙手の振り分けからは router で外している。協働の相手からも speaks=False で外す。
        #   機械的に話す必要が出たら、ルカ本人の声をサンプルに irodori で声を作り、声の設定に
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
        # TTS: irodori（AI ホストの声）。VOICEVOX に戻すなら
        #   tts_provider="voicevox" / tts_voice=<冥鳴ひまりの style id>。
        tts_provider="irodori_vd",
        tts_voice="aruka",
        system_prompt_file="system_aruka.txt",
        # WHY 提供元をオクタメイド (OpenAI) と分ける: オクタメイドの声が届かないときに知らせるのは
        #   アルカ、スタジオの声が届かないときはオクタメイド。同じ提供元だと、そこが止まったときに、知らせる役が
        #   2 人とも黙る (同じになると、起動前の点検が WARN で知らせる)。モデルは、応答を読み比べて選んだ。
        llm_provider="anthropic",
        llm_model="claude-sonnet-5-6",
        # 必ず書く: 協働の導入セリフは、空だと既定の "gpt-5.4-mini" を、このキャラの提供元 (anthropic) へ送ってしまう。
        filler_model="claude-sonnet-5-6",
        porcupine_model=None,
        aliases=["アルカ", "Aルカ", "アルカさん"],
        # WHY 言葉を並べる: 「カタカナが続いたら名前ではない」と決めれば一覧は要らないが、「アルカ、メンバーを紹介して」が
        #   読点なしで「アルカメンバーを」と書かれることがあり、呼んでも届かなくなる
        not_calls=(
            "アルカリ", "アルカリイオン", "アルカディア", "アルカイック", "アルカナ", "アルカロイド",
            "リアルカメラ", "デュアルカメラ",
        ),
        # アルカは emotion パラメータを持たない（LLM 出力は {speed, pose, response}）。
        # 感情は pose + speed + 文体で表現。空タプル = フィラーは emotion JSON を生成しない。
        voicepeak_emotion_keys=(),
        call_names={
            "ruka": "ルカ",
            "mimi": "ミミ様",
            "chisame": "ちさめさん",
            "sakura": "さくらさん",
            "octamaid": "オクタメイド",
        },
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


def get_call_name(speaker_slug: str | None, target_slug: str) -> str:
    """話し手 (speaker) が相手 (target) を呼ぶときの、決まった呼び方を返す。

    LLM への指示に相手の名前を入れる所 (協働の導入セリフ、協働先へ渡す文、話し手へ返す文) は、
    表示名や通り名を直接使わず、この関数で引く。表は CharacterConfig.call_names (2026-12 に決めた表)。
    呼び方を変えるときは、設定文 (system_*.txt) の呼び方の行と一緒に直す。

    例:
        get_call_name("sakura", "aruka")  # → "アルカさん"
        get_call_name("mimi", "sakura")   # → "さくら"
        get_call_name("sakura", "ruka")   # → "ルカさん" (配信者のルカの slug は "ruka")

    Args:
        speaker_slug: 呼ぶ側 (話し手) の slug。None や登録にない slug は、表を持たない話し手として扱う
        target_slug:  呼ばれる側の slug。配信者のルカは "ruka"

    Returns:
        話し手の表にある呼び方。表にない組 (表を持たない話し手を含む) は、相手の nickname、空なら display_name

    Raises:
        KeyError: 表にない組で、target_slug も登録にないとき
    """
    speaker = CHARACTER_REGISTRY.get(speaker_slug) if speaker_slug else None
    if speaker is not None:
        name = speaker.call_names.get(target_slug)
        if name:
            return name
    target = get_character(target_slug)  # 未知の slug はここで KeyError
    return target.nickname or target.display_name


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
