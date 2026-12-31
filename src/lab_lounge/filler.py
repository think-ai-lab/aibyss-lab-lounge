"""
filler.py — フィラー音声管理

責務:
  - キャラクター別フィラーフレーズの読み込み (data/filler_phrases/{slug}.txt)
  - フィラー WAV の事前生成・キャッシュ管理 (data/filler_cache/{slug}/)
  - ルールベースのフレーズ選択（ランダム、直前と被らない）
  - フィラー再生ループ（opener → continue 連結再生）

【フレーズファイル形式】
  data/filler_phrases/mimi.txt に [section] ヘッダーで分類して記述。

    [opener]
    ふふ、良い質問ですわねぇ	happy=50

    [continue]
    えーと、そうですわねぇ……	happy=50
    わたくしの考えでは……	happy=50

    [closer]
    もう少しだけお待ちくださいね	happy=50

  - [opener]: 最初の 1 フレーズ（呼びかけへの反応）
  - [continue]: 2 フレーズ目以降（考え中の独り言、つなぎ）— ループ再生
  - [bridge]: 本応答を待つ間のつなぎ
  - [closer]: 予約（現在未使用）
  - [handraise]: 挙手のときの短いフレーズ
  - [degraded]: 失敗のとき（LLM や TTS が答えられなかったとき）に読み上げる定型句（select_degraded_line）
  - ヘッダーなしの行は全て opener 扱い（後方互換）
  - 空行・先頭 # はスキップ
  - タブ区切りで emotion を付加可能（VOICEPEAK 用）
  - 節の一覧は CATEGORIES の 1 か所。キャッシュの生成や選び方の dict もここから作る
    （以前、節を足したときに dict の 1 つへ足し忘れ、KeyError で生成が止まった）

【キャッシュ】
  data/filler_cache/{slug}/{category}_{index:02d}.wav に TTS 生成済み WAV を保存。
  例: opener_00.wav, continue_00.wav, continue_01.wav, degraded_00.wav
  フレーズが変更されたら --force で再生成が必要。
  degraded の WAV は失敗のときに合成せずに鳴らすためのもの（LLM も TTS も止まっていても鳴る）。
  無ければ文面をその場で合成し、それも失敗したら音なしになる（prepare_degraded_audio）。

【環境変数】
  L2_FILLER_ENABLED — フィラー音声の有効化 (デフォルト: true)
"""

import json
import logging
import os
import random
import shutil
import threading
import wave
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from uuid import uuid4

from . import degradation, voice_notices, voice_paths
from .llm import get_llm_timeout_config, get_model_settings, open_anthropic, open_openai, read_sdk_reply

# Phase 0.5-J: google.genai を module top で eager import することで、複数スレッド間の
# 並列 import (= filler スレッド + 本命 LLM スレッド経由の langchain-google-genai が
# 同 ms 内で google.genai.types を import) による circular import race condition を
# 構造的に回避する。
#
# 旧設計 (= 関数内 lazy import `import google.genai as genai`) では、セッション内で
# Gemini を初めて使う瞬間に「partially initialized module 'google.genai.types'」
# エラーが間欠的に発生 (= 2026-04-11 起票の Notion 課題、2026-05-15 実走で実害確認:
# logs/runs/run_loop_20260515_121353.log、chisame の callout ターンが丸ごと skip)。
#
# eager import により program startup 時 (= 単一スレッド) に 1 回だけ import される
# ため、その後の並列呼出時には既にキャッシュ済モジュールが返り、race window が消失。
try:
    import google.genai as _GOOGLE_GENAI  # noqa: F401  (function 内で参照)
    from google.genai import types as _GOOGLE_GENAI_TYPES  # noqa: F401  (function 内で参照)
except ImportError:
    _GOOGLE_GENAI = None  # type: ignore[assignment]
    _GOOGLE_GENAI_TYPES = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

_FILLER_PHRASES_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "filler_phrases"
_FILLER_CACHE_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "filler_cache"
# その場で LLM に作らせたフィラーを合成した WAV の置き場所。
_FILLER_AUDIO_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "audio"

# フレーズの節 (= キャッシュのカテゴリ) の一覧。並びはキャッシュを作る順。
# "handraise" は Phase 0.5-A で追加。挙手 (interjection_candidate) 検知時に
# L2 側で再生される短いキャラ声フレーズ。bubble.update(handraise) の text にも
# 同じフレーズ実体が使われる (wav 再生とテキスト表示が同期)。
# "degraded" は失敗のときの定型句 (select_degraded_line)。
CATEGORIES: tuple[str, ...] = ("opener", "continue", "bridge", "closer", "handraise", "degraded")
_VALID_SECTIONS = frozenset(CATEGORIES)

# 再生キューの口 (on_tts_chunk) へ作り置きの声を渡す間だけ、その種類 ("bridge") を入れる。run_loop が読んで、
# 鳴らす直前に should_skip_ready_made で見る。ふつうの声を渡す時は None。
# WHY 引数にしない: on_tts_chunk を 4 つの引数で差し替えている所 (復旧の声、点検、テスト) を変えずに済む。
ready_made_kind: ContextVar[str | None] = ContextVar("ready_made_kind", default=None)

# つなぎの輪が、待っている間に止めの合図を見直す間隔（秒）。
_STOP_POLL_SEC = 0.05


@contextmanager
def as_ready_made(kind: str | None):
    """この中で再生の列へ渡す声を、作り置きの声（kind は CATEGORIES のどれか）として渡す。None なら、ふつうの声。"""
    mark = ready_made_kind.set(kind)
    try:
        yield
    finally:
        ready_made_kind.reset(mark)


def is_filler_enabled() -> bool:
    """フィラー音声が有効かどうかを返す。"""
    return os.environ.get("L2_FILLER_ENABLED", "true").lower() in ("true", "1", "yes")


@dataclass
class FillerPhrase:
    """フィラーフレーズとオプションの emotion 値。"""
    text: str
    emotion: dict[str, int] | None = None


@dataclass
class FillerPhraseSet:
    """カテゴリ別に分類されたフィラーフレーズセット。"""
    opener: list[FillerPhrase] = field(default_factory=list)
    continue_: list[FillerPhrase] = field(default_factory=list)
    bridge: list[FillerPhrase] = field(default_factory=list)
    closer: list[FillerPhrase] = field(default_factory=list)
    handraise: list[FillerPhrase] = field(default_factory=list)
    # ↑ Phase 0.5-A 追加。挙手機能用の短いフレーズ (wav 兼 SE)。
    degraded: list[FillerPhrase] = field(default_factory=list)
    # ↑ 失敗のときの定型句。

    def by_category(self) -> dict[str, list[FillerPhrase]]:
        """カテゴリ名 (CATEGORIES の順) → フレーズの list。list はこのセットのものそのもの (写しではない)。

        WHY 1 か所で対応づける: "continue" は Python の予約語なので属性は continue_。名前の対応を各所に
        書くと、節を足したときにどこかで漏れる。
        """
        return {
            "opener": self.opener,
            "continue": self.continue_,
            "bridge": self.bridge,
            "closer": self.closer,
            "handraise": self.handraise,
            "degraded": self.degraded,
        }

    @property
    def all_phrases(self) -> list[tuple[str, FillerPhrase]]:
        """(category, phrase) ペアのフラットリスト（キャッシュ生成用）。"""
        return [(cat, p) for cat, lst in self.by_category().items() for p in lst]

    def __len__(self) -> int:
        return sum(len(lst) for lst in self.by_category().values())


def should_skip_ready_made(slug: str, kind: str) -> bool:
    """作り置きの声を鳴らさないほうがよいか。鳴らす直前に呼ぶ。

    その人の声が地上に届いていない間 (画面に不調の帯が出ている間) は True。作り置きの WAV はサーバが止まっていても
    鳴るので、そのままでは、「不調」と出ているのに本人の声が聞こえる。

    WHY 鳴らす直前: 再生の列に入れた後で不調が分かることも、直ることもある。
    その場で作れた声には使わない (作れたなら、本当に届いている)。

    Args:
        slug: 声の持ち主
        kind: 作り置きの種類 (CATEGORIES のどれか)。ログに残すためだけに使う
    """
    from .characters import get_character

    try:
        provider = get_character(slug).tts_provider
    except KeyError:
        return False
    band = voice_paths.band_of_voice(provider, slug)
    if band is None:
        return False
    logger.info("作り置きの声を飛ばします (声が届いていないため): [%s] %s (%s)", slug, kind, band)
    return True


def _parse_emotion(emotion_str: str) -> dict[str, int]:
    """
    "happy=80,sad=0" 形式の emotion 文字列をパースする。
    """
    result: dict[str, int] = {}
    for pair in emotion_str.split(","):
        pair = pair.strip()
        if "=" not in pair:
            continue
        key, val = pair.split("=", 1)
        try:
            result[key.strip()] = int(val.strip())
        except ValueError:
            continue
    return result


def load_filler_phrases(slug: str) -> FillerPhraseSet:
    """
    data/filler_phrases/{slug}.txt からフレーズを読み込む。

    [opener], [continue], [bridge], [closer], [handraise], [degraded] セクションヘッダーで分類。
    ヘッダーなしの行は全て opener 扱い（後方互換）。知らない節は WARNING を出して無視する。
    ファイルが存在しない場合は空の FillerPhraseSet を返す。
    """
    phrases_file = _FILLER_PHRASES_DIR / f"{slug}.txt"
    if not phrases_file.is_file():
        logger.debug("フィラーフレーズファイルなし: %s", phrases_file)
        return FillerPhraseSet()

    lines = phrases_file.read_text(encoding="utf-8").splitlines()
    result = FillerPhraseSet()
    sections = result.by_category()
    current_section = "opener"  # デフォルト（後方互換）

    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        # セクションヘッダー検出
        if stripped.startswith("[") and stripped.endswith("]"):
            section_name = stripped[1:-1].strip().lower()
            if section_name in _VALID_SECTIONS:
                current_section = section_name
            else:
                logger.warning("不明なセクション: %s (無視)", stripped)
            continue

        # フレーズ行をパース
        parts = stripped.split("\t", 1)
        text = parts[0].strip()
        emotion = None
        if len(parts) > 1 and parts[1].strip():
            emotion = _parse_emotion(parts[1].strip())

        sections[current_section].append(FillerPhrase(text=text, emotion=emotion))

    total = len(result)
    logger.debug(
        "フィラーフレーズ読み込み: %s (%s total=%d)",
        slug, " ".join(f"{cat}={len(lst)}" for cat, lst in sections.items()), total,
    )
    # WHY opener があるときだけ: この警告は「opener の後に続ける continue が無いので、フィラーのループが
    #      opener の 1 本で終わる」ことを知らせるもの。opener も無いキャラ（失敗のときの定型句 [degraded] だけを
    #      置いた ruka）はループ自体が鳴らないので、知らせることがない。そのまま警告すると、
    #      フィラーを選ぶたびに読み込み直すため、そのキャラのターンごとに意味のない警告が並ぶ。
    if result.opener and not result.continue_:
        logger.warning(
            "[%s] [continue] セクションなし — フィラーループは opener のみで終了します",
            slug,
        )
    return result


def get_filler_duration_ms(path: Path) -> int:
    """WAV ファイルの再生時間をミリ秒で返す。"""
    try:
        with wave.open(str(path), "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            if rate == 0:
                return 0
            return int(frames / rate * 1000)
    except Exception:
        return 0


def get_cached_filler_paths(slug: str) -> dict[str, list[Path]]:
    """
    キャッシュ済みフィラー WAV パスをカテゴリ別に返す。

    Returns:
        {"opener": [...], "continue": [...], "bridge": [...], "closer": [...],
         "handraise": [...], "degraded": [...]}  (CATEGORIES の全カテゴリ)

    NOTE: カテゴリは CATEGORIES から作る。フェーズ 2 で handraise セクションが追加されたとき、
    本関数のカテゴリの tuple への反映が漏れ、Phase 0.5-A 実走で挙手 wav が認識されない不具合となっていた。
    """
    cache_dir = _FILLER_CACHE_DIR / slug
    result: dict[str, list[Path]] = {}
    for cat in CATEGORIES:
        if cache_dir.is_dir():
            result[cat] = sorted(cache_dir.glob(f"{cat}_*.wav"))
        else:
            result[cat] = []
    return result


def ensure_filler_cache(
    slug: str,
    *,
    force: bool = False,
) -> dict[str, list[Path]]:
    """
    キャラクターのフィラー WAV を事前生成しキャッシュする。

    Returns:
        カテゴリ別の WAV パス辞書。
    """
    from .characters import get_character
    from .tts import synthesize

    phrase_set = load_filler_phrases(slug)
    # 全カテゴリを CATEGORIES から初期化する。
    # WHY: カテゴリを手で並べていた頃、1 つでも欠けると phrase_set.all_phrases の反復中に
    # KeyError (counters[cat]) で abort する不具合があった (Phase 0.5-A の handraise、実走で発見)。
    if len(phrase_set) == 0:
        logger.warning("フィラーフレーズが定義されていません: %s", slug)
        return {cat: [] for cat in CATEGORIES}

    char = get_character(slug)
    if char is None:
        logger.warning("キャラクターが見つかりません: %s", slug)
        return {cat: [] for cat in CATEGORIES}

    cache_dir = _FILLER_CACHE_DIR / slug
    cache_dir.mkdir(parents=True, exist_ok=True)

    # --force 時は旧キャッシュを全削除
    if force:
        for old_file in cache_dir.glob("*.wav"):
            old_file.unlink()

    result_paths: dict[str, list[Path]] = {cat: [] for cat in CATEGORIES}
    counters: dict[str, int] = dict.fromkeys(CATEGORIES, 0)

    for cat, entry in phrase_set.all_phrases:
        idx = counters[cat]
        counters[cat] += 1
        target = cache_dir / f"{cat}_{idx:02d}.wav"

        if target.is_file() and not force:
            logger.debug("キャッシュ済みスキップ: %s", target)
            result_paths[cat].append(target)
            continue

        # emotion 付きの場合は JSON 形式でテキストを渡す。
        # VOICEPEAK / irodori (clone/vd) は _parse_voicepeak_json 経由で emotion を解釈する。
        from .tts import provider_uses_emotion_json
        if entry.emotion and provider_uses_emotion_json(char.tts_provider):
            tts_text = json.dumps(
                {"response": entry.text, "emotion": entry.emotion},
                ensure_ascii=False,
            )
        else:
            tts_text = entry.text

        logger.info(
            "フィラー生成中: [%s/%s] %r (emotion=%s) → %s",
            slug, cat, entry.text, entry.emotion, target.name,
        )
        try:
            tts_result = synthesize(
                tts_text,
                provider=char.tts_provider,
                voice=char.tts_voice,
                output_dir=str(cache_dir),
            )
            src = Path(tts_result.audio_url.replace("file:///", "").replace("file://", ""))
            if src.is_file() and src != target:
                target.unlink(missing_ok=True)
                src.rename(target)
            elif not target.is_file():
                logger.warning("TTS 出力ファイルが見つかりません: %s", src)
                continue

            duration = get_filler_duration_ms(target)
            logger.info(
                "フィラー生成完了: [%s/%s] %s (%d ms)",
                slug, cat, target.name, duration,
            )
            result_paths[cat].append(target)

        except Exception as exc:
            logger.error("フィラー生成失敗: [%s/%s] %r — %s", slug, cat, entry.text, exc)
            if entry.emotion:
                logger.info("emotion なしでリトライ: [%s] %r", slug, entry.text)
                try:
                    tts_result = synthesize(
                        entry.text,
                        provider=char.tts_provider,
                        voice=char.tts_voice,
                        output_dir=str(cache_dir),
                    )
                    src = Path(tts_result.audio_url.replace("file:///", "").replace("file://", ""))
                    if src.is_file() and src != target:
                        target.unlink(missing_ok=True)
                        src.rename(target)
                    if target.is_file():
                        duration = get_filler_duration_ms(target)
                        logger.info("リトライ成功: [%s] %s (%d ms)", slug, target.name, duration)
                        result_paths[cat].append(target)
                        continue
                except Exception as retry_exc:
                    logger.error("リトライも失敗: [%s] %r — %s", slug, entry.text, retry_exc)

    return result_paths


def select_filler_path(
    slug: str,
    category: str = "opener",
    *,
    last_index: int = -1,
) -> tuple[Path | None, int]:
    """
    指定カテゴリのフィラー WAV をランダム選択する（直前と被らない制約付き）。
    """
    paths_by_cat = get_cached_filler_paths(slug)
    paths = paths_by_cat.get(category, [])
    if not paths:
        return None, -1

    if len(paths) == 1:
        return paths[0], 0

    candidates = [i for i in range(len(paths)) if i != last_index]
    idx = random.choice(candidates)
    return paths[idx], idx


def select_filler_phrase(
    slug: str,
    category: str = "opener",
    *,
    last_index: int = -1,
) -> tuple[Path | None, FillerPhrase | None, int]:
    """
    ``select_filler_path`` の拡張版。Path と元の FillerPhrase の両方を返す。

    Phase 0.5-A の挙手機能で導入。handraise wav 再生時に bubble.update の text
    として元フレーズを表示する必要があるため、wav パスだけでなく FillerPhrase
    オブジェクト (text + emotion) も同時に取得できるようにする。

    既存 ``select_filler_path`` の呼出側は変更せず、新規の挙手フローのみ
    こちらを使う想定。

    Args:
        slug:        キャラクター slug
        category:    "opener" / "continue" / "bridge" / "closer" / "handraise"
        last_index:  直前選択 index (重複回避)

    Returns:
        (Path or None, FillerPhrase or None, index)
        wav が見つからない場合は (None, None, -1)。
        wav はあるが phrase が見つからない場合 (キャッシュとフレーズ定義の
        ズレ) は (Path, None, index) を返し、呼出側が text="" でフォールバック
        できるようにする。
    """
    paths_by_cat = get_cached_filler_paths(slug)
    paths = paths_by_cat.get(category, [])
    if not paths:
        return None, None, -1

    phrases = load_filler_phrases(slug).by_category().get(category, [])

    if len(paths) == 1:
        phrase = phrases[0] if phrases else None
        return paths[0], phrase, 0

    candidates = [i for i in range(len(paths)) if i != last_index]
    idx = random.choice(candidates)
    phrase = phrases[idx] if idx < len(phrases) else None
    return paths[idx], phrase, idx


# ─── 失敗のときの定型句（[degraded]）─────────────────────────────────


@dataclass
class DegradedLine:
    """失敗のときに読み上げる定型句 1 つ。

    Attributes:
        text:    文面。llm.final と tts.done の text にもこれを載せる（字幕用の別の文面は持たない）
        emotion: VOICEPEAK 用の emotion（無ければ None）。その場で合成するときだけ使う
        audio:   前もって作った WAV（data/filler_cache/<slug>/degraded_NN.wav）。無ければ None
    """

    text: str
    emotion: dict[str, int] | None = None
    audio: Path | None = None


@dataclass
class DegradedAudio:
    """再生キューへ渡せる形に用意した定型句の音声。"""

    url: str          # file:// URI（output_dir の中の写し、または合成した音声）
    duration_ms: int
    sample_rate: int
    format: str = "wav"


# キャラごとの直前の定型句の番号。同じ文面が続けて流れないようにする。
# WHY ロックなし: 本応答のスレッドと run_loop の両方から触るが、ずれても「同じ文面が 2 回続く」だけで害がない。
_last_degraded_index: dict[str, int] = {}


def select_degraded_line(slug: str) -> DegradedLine | None:
    """失敗のときの定型句を 1 つ選ぶ（直前と同じ文面は避ける）。

    Args:
        slug: キャラクター slug

    Returns:
        DegradedLine。[degraded] の節が無い（文面の無い）キャラは None（呼び出し元は音なしで続ける）

    WAV はフレーズの番号と同じ番号のキャッシュ（degraded_NN.wav）を使う。フレーズを変えたら
    ``scripts/generate_filler_cache.py --force`` で作り直す（番号がずれると、別の文面の音が鳴る）。
    """
    phrases = load_filler_phrases(slug).degraded
    if not phrases:
        return None
    last = _last_degraded_index.get(slug)
    candidates = [i for i in range(len(phrases)) if i != last] or [0]
    idx = random.choice(candidates)
    _last_degraded_index[slug] = idx
    wav = _FILLER_CACHE_DIR / slug / f"degraded_{idx:02d}.wav"
    phrase = phrases[idx]
    return DegradedLine(text=phrase.text, emotion=phrase.emotion, audio=wav if wav.is_file() else None)


def _wav_sample_rate(path: Path) -> int:
    """WAV のサンプリングレートを返す。読めなければ 0。"""
    try:
        with wave.open(str(path), "rb") as wf:
            return wf.getframerate()
    except Exception:  # noqa: BLE001 - 記録用の値。読めなくても再生は続ける
        return 0


def copy_for_playback(src: Path, output_dir: str | Path, prefix: str) -> Path:
    """キャッシュの WAV を、再生キューへ渡すための写しにする。

    WHY: 再生キューの後始末（run_loop の _cleanup_audio）は、再生した WAV を消す。キャッシュの WAV をそのまま
    渡すと、使うたびにキャッシュから消え、そのうち鳴らなくなる（2026-11 に、協働の相手のつなぎ (bridge) の
    WAV がこの形で消えていた）。再生キューへ渡すキャッシュの音は、必ずこの関数で写してから渡す。
    フィラーの再生ループ（run_filler_loop）は再生キューを通らず、後始末もないので、写さなくてよい。

    Args:
        src:        キャッシュの WAV
        output_dir: 写しの置き場所（本応答の TTS と同じ tts_output_dir。再生の後始末で消える）
        prefix:     写しの名前の頭（例 "bridge_chisame"）。後ろに 8 桁の乱数と .wav を付ける

    Returns:
        写しのパス

    Raises:
        OSError: 置き場所を作れない、または写せない
    """
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{prefix}_{uuid4().hex[:8]}.wav"
    shutil.copyfile(src, target)
    return target


def prepare_degraded_audio(
    slug: str,
    line: DegradedLine,
    output_dir: str | Path,
    *,
    allow_synthesis: bool = True,
) -> DegradedAudio | None:
    """定型句の音声を、再生キューへ渡せる形で用意する。

    順番:
      1. 前もって作った WAV があれば、output_dir へ写して返す（合成しない。LLM も TTS も止まっていても鳴る）
      2. 無ければ、allow_synthesis のときだけ文面を TTS で合成する。見張らない声（VOICEPEAK など）は、ここで
         tts_error に数える（成功なら回復）。見張る声の帯は、合成の入口が voice_paths に渡して出す
      3. それも無理なら None（音なし。呼び出し元はログと帯だけで続ける）

    WHY 写す: 再生キューの後始末（run_loop の _cleanup_audio）は、再生した WAV を消す。キャッシュの WAV を
    そのまま渡すと 1 回で消え、次の失敗から鳴らなくなる（copy_for_playback を参照）。

    Args:
        slug:            キャラクター slug（合成の声を選ぶ）
        line:            select_degraded_line の戻り値
        output_dir:      写しや合成の置き場所（本応答の TTS と同じ tts_output_dir）
        allow_synthesis: False なら合成しない（TTS が失敗した直後に、同じ TTS をもう一度待たないため）

    Returns:
        DegradedAudio。用意できなければ None。例外は外へ出さない
    """
    out_dir = Path(output_dir)
    if line.audio is not None:
        try:
            target = copy_for_playback(line.audio, out_dir, f"degraded_{slug}")
            return DegradedAudio(
                url=target.resolve().as_uri(),
                duration_ms=get_filler_duration_ms(target),
                sample_rate=_wav_sample_rate(target),
            )
        except OSError as exc:
            logger.warning("定型句の WAV を写せませんでした: [%s] %s — %s", slug, line.audio, exc)
    if not allow_synthesis:
        return None
    from .characters import get_character
    from .tts import provider_uses_emotion_json, synthesize

    provider = None
    try:
        char = get_character(slug)
        provider = char.tts_provider
        if line.emotion and provider_uses_emotion_json(provider):
            tts_text = json.dumps({"response": line.text, "emotion": line.emotion}, ensure_ascii=False)
        else:
            tts_text = line.text
        out_dir.mkdir(parents=True, exist_ok=True)
        result = synthesize(
            tts_text, provider=provider, voice=char.tts_voice, speaker=char.slug, output_dir=str(out_dir), kind="phrase",
        )
    except Exception as exc:  # noqa: BLE001 - 定型句の合成の失敗で、ターンを例外で終わらせない
        logger.warning("定型句の合成に失敗しました (音なしで続けます): [%s] %s: %s", slug, type(exc).__name__, exc)
        if voice_paths.path_of(provider) is None:
            degradation.record_failure("tts_error", model=provider, status=degradation.http_status_of(exc))
        return None
    if voice_paths.path_of(provider) is None:
        degradation.record_ok("tts_error")
    if not result.audio_url:
        return None
    return DegradedAudio(
        url=result.audio_url, duration_ms=result.duration_ms, sample_rate=result.sample_rate, format=result.format,
    )


_FILLER_PROMPTS: dict[str, str] = {
    "mimi": (
        "あなたはミミ・オクタヴィアです。深海貴族のAITuberで、上品で優雅な口調で話します。\n"
        "「ですわ」「ですわねぇ」「ございますわ」のような語尾を使います。\n"
        "今、視聴者の質問について考え中です。考えをまとめている最中の自然な独り言を 1 文だけ生成してください。\n"
        "30文字以内。テキストのみ出力。JSON不要。"
    ),
    "chisame": (
        "あなたは波心ちさめです。冷静・論理的なAITuberで、落ち着いた丁寧語で話します。\n"
        "「……そうですね」「確認しますね」のような口調です。\n"
        "今、視聴者の質問について考え中です。考えをまとめている最中の自然な独り言を 1 文だけ生成してください。\n"
        "30文字以内。テキストのみ出力。JSON不要。"
    ),
    "sakura": (
        "あなたは八重笠さくらです。優しくのんびりしたAITuberで、柔らかい口調で話します。\n"
        "「ですねぇ」「ですよぉ」「かなぁ」のような語尾を使います。\n"
        "今、視聴者の質問について考え中です。考えをまとめている最中の自然な独り言を 1 文だけ生成してください。\n"
        "30文字以内。テキストのみ出力。JSON不要。"
    ),
    "octamaid": (
        "あなたはオクタメイドです。事務的で丁寧なAIアシスタントで、敬語で話します。\n"
        "「ございます」「いたします」のような語尾を使います。\n"
        "今、視聴者の質問について考え中です。考えをまとめている最中の自然な独り言を 1 文だけ生成してください。\n"
        "30文字以内。テキストのみ出力。JSON不要。"
    ),
    "aruka": (
        "あなたはアルカです。会話のあいだを静かに整えるAIホストで、落ち着いた柔らかい敬体で話します。\n"
        "「整理しますね」「つなげておきますね」のような口調で、語尾は伸ばしません。\n"
        "今、視聴者の質問について考え中です。考えをまとめている最中の自然な独り言を 1 文だけ生成してください。\n"
        "30文字以内。テキストのみ出力。JSON不要。"
    ),
}

# 上と下の指示の最後の行。呼び方の行は、この前に入れる。JSON で返すキャラでは、この行を JSON の指示に替える。
_FILLER_PLAIN_TAIL = "30文字以内。テキストのみ出力。JSON不要。"

_FILLER_DEFAULT_PROMPT = (
    "あなたはAITuberです。今、視聴者の質問について考え中です。\n"
    "考えをまとめている最中の自然な独り言を 1 文だけ生成してください。\n"
    "30文字以内。テキストのみ出力。JSON不要。"
)


def _call_names_line(slug: str) -> str:
    """独り言に人の名前が出るときの、決まった呼び方の行を作る（話し手から見た、ほかの話すキャラ全員とルカ）。

    WHY: 入れないと、質問の文に出てきた呼び方（ルカの言う「ちさめさん」など）を、そのまま使うことがある。
    """
    from .characters import get_all_characters, get_call_name

    others = [char.slug for char in get_all_characters() if (char.speaks or char.slug == "ruka") and char.slug != slug]
    names = "".join(f"「{get_call_name(slug, other)}」" for other in others)
    return f"名前は出さなくてかまいません。出すときだけ、質問の中の呼び方ではなく、次の呼び方をそのまま使ってください: {names}"


def _build_filler_prompt(slug: str) -> str:
    """キャラクター設定からフィラー用システムプロンプトを構築する。

    どのキャラにも、決まった呼び方の行を入れる（_call_names_line）。登録にない slug は、既定の指示のまま。

    voicepeak_emotion_keys が設定されているキャラクターの場合、
    JSON 形式 (response + emotion) の出力を指示するプロンプトを返す。
    未設定 (voicevox 等) の場合は従来通りプレーンテキスト指示。
    """
    from .characters import get_character

    try:
        char = get_character(slug)
    except KeyError:
        return _FILLER_DEFAULT_PROMPT

    base = _FILLER_PROMPTS.get(slug, _FILLER_DEFAULT_PROMPT)
    base = base.removesuffix(_FILLER_PLAIN_TAIL) + _call_names_line(slug)

    if not char.voicepeak_emotion_keys:
        return f"{base}\n{_FILLER_PLAIN_TAIL}"  # emotion 非対応 → プレーンテキストのまま

    # emotion 対応 → 最後の行の代わりに、JSON の形の指示を付ける
    emotion_template = ", ".join(f'"{k}": 0' for k in char.voicepeak_emotion_keys)
    return (
        base + "\n"
        f'出力は以下の JSON で返してください:\n'
        f'{{"response": "独り言テキスト(30文字以内)", "emotion": {{{emotion_template}}}, "pose": "neutral"}}\n'
        f"emotion の各値は 0〜100。キャラクターの性格と発話内容に合った値を設定してください。\n"
        f"pose は neutral / happy / angry / sad / fun のいずれか。\n"
        f"JSON のみ出力。"
    )


def _detect_provider(model: str) -> str:
    """モデル名からプロバイダーを自動判定する。"""
    m = model.lower()
    if m.startswith("claude") or m.startswith("anthropic"):
        return "anthropic"
    if m.startswith("gemini") or m.startswith("models/gemini"):
        return "google"
    return "openai"


def _call_filler_llm(
    model: str,
    system_prompt: str,
    user_text: str,
) -> str | None:
    """
    フィラー用 LLM 呼び出し。モデル名からプロバイダーを自動判定。

    応答は router と同じく llm.read_sdk_reply で読む（先頭の thinking は飛ばす）。本文の無い応答
    （thinking だけで max_tokens、拒否、Gemini の MAX_TOKENS や SAFETY）は None を返し、WARNING に
    ``stop_reason=<値>`` / ``finish_reason=<値>`` を出す。本文があれば、上限で切れていても返す。

    None を返すときは degradation の filler_none に数える（2 回続くと V2 の帯に出る）。呼び出し元は
    キャッシュの continue へ落とすので、声は止まらない。

    モデルごとの設定（考える量、考えない設定）は llm.get_model_settings の表に従い、表にないモデルには何も足さない。
    出力の上限は 150 で、考えるのを切れないモデルだけ、考える分（extra_output_tokens）を足す。

    temperature は、どの提供元にも送らない（理由は router._call_router_llm の説明と同じ）。各社の既定に任せても、
    独り言の言い回しは毎回変わる。

    Returns:
        前後の空白を除いた本文。失敗（例外、本文なし）は None
    """
    provider = _detect_provider(model)

    # per-request timeout + 自動 retry。filler も raw SDK クライアントを直接生成するため
    # timeout 無しだとハングし、本応答の前段で固まりうる。scope="router" (短め timeout)。
    _timeout, _max_retries = get_llm_timeout_config("router")
    settings = get_model_settings(model)
    max_output = 150 + settings.extra_output_tokens

    try:
        if provider == "anthropic":
            with open_anthropic(timeout=_timeout, max_retries=_max_retries) as client:
                resp = client.messages.create(
                    model=model,
                    max_tokens=max_output,
                    system=system_prompt,
                    messages=[{"role": "user", "content": user_text}],
                    **settings.request_options(),
                )

        elif provider == "google":
            # Phase 0.5-J: module top の eager import を参照 (= 旧 lazy import を削除)。
            # _GOOGLE_GENAI が None なら package 未インストール、明示的 ImportError を投げる。
            if _GOOGLE_GENAI is None or _GOOGLE_GENAI_TYPES is None:
                raise ImportError("google.genai is required for provider=google")
            # google genai は timeout を http_options にミリ秒で渡す。
            client = _GOOGLE_GENAI.Client(
                http_options=_GOOGLE_GENAI_TYPES.HttpOptions(
                    timeout=int(_timeout * 1000),
                    # WHY 書く: google-genai 3 は、既定の口が v1beta から v1 に変わった。SDK の版で送り先が
                    # 変わらないようにする (preview のモデルは v1 に無いことがある)。
                    api_version="v1beta",
                ),
            )
            resp = client.models.generate_content(
                model=model,
                contents=user_text,
                config=_GOOGLE_GENAI_TYPES.GenerateContentConfig(
                    system_instruction=system_prompt,
                    max_output_tokens=max_output,
                    # None なら、SDK は要求に書かない。
                    thinking_config=(
                        _GOOGLE_GENAI_TYPES.ThinkingConfig(thinking_level=settings.effort) if settings.effort else None
                    ),
                ),
            )

        else:
            with open_openai(model=model, timeout=_timeout, max_retries=_max_retries) as client:
                resp = client.chat.completions.create(
                    model=model,
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_text},
                    ],
                    max_completion_tokens=max_output,
                    **({"reasoning_effort": settings.effort} if settings.effort else {}),
                )

        text, reason = read_sdk_reply(provider, resp)

    except ImportError as exc:
        logger.warning("LLM フィラー: %s パッケージなし: %s", provider, exc)
        degradation.record_failure("filler_none", model=model)
        return None
    except Exception as exc:
        logger.warning("LLM フィラー呼び出し失敗: [%s] %s", provider, exc)
        degradation.record_failure("filler_none", model=model, status=degradation.http_status_of(exc))
        return None

    text = text.strip()
    if not text:
        logger.warning("LLM フィラー: 本文の無い応答です (provider=%s model=%s %s)", provider, model, reason)
        degradation.record_failure("filler_none", model=model)
        return None
    degradation.record_ok("filler_none")
    return text


# つなぎのモデルの既定。キャラの設定にも、環境変数にも無いときに使う。
DEFAULT_FILLER_MODEL = "gpt-6-luna"


def effective_filler_model(character) -> str:
    """キャラのつなぎに使うモデルを決める。キャラの filler_model > L2_LLM_FILLER_MODEL > 既定の順。

    起動前の点検（preflight）と計測（probe）も、これを呼ぶ。別々に書くと、本番と違うモデルを点検してしまう。

    Args:
        character: キャラの設定（CharacterConfig）
    """
    return character.filler_model or os.environ.get("L2_LLM_FILLER_MODEL", DEFAULT_FILLER_MODEL)


def _generate_filler_text(slug: str, *, user_text: str = "") -> str | None:
    """
    LLM でキャラクターらしいフィラー独り言を生成する。

    ユーザーの入力テキストが提供された場合、それに応じた文脈的な
    独り言を生成する。

    モデルは effective_filler_model で決め、その名前からプロバイダー（OpenAI / Anthropic / Google）を自動判定。
    エラー時は None を返す（呼び出し元でフォールバック処理）。
    """
    from .characters import get_character

    try:
        char = get_character(slug)
    except KeyError:
        return None

    system_prompt = _build_filler_prompt(slug)

    model = effective_filler_model(char)

    if user_text:
        user_msg = f"ユーザーが「{user_text}」と聞いています。（独り言）"
    else:
        user_msg = "（独り言）"

    text = _call_filler_llm(model, system_prompt, user_msg)

    if text:
        # JSON レスポンス (emotion 付き) の場合はストリップしない
        # TTS の _parse_voicepeak_json() がそのまま解析する
        if not text.startswith("{"):
            text = text.strip('"').strip("「」")
        logger.info("LLM フィラー生成: [%s] %r (model=%s)", slug, text, model)
        return text if text else None

    logger.warning("LLM フィラー生成: 空応答 [%s] (model=%s)", slug, model)
    return None


def _select_waiting_filler(
    slug: str, last_index: int,
) -> "tuple[Path | None, int, str]":
    """待機中 (opener 後〜本応答準備完了まで) に再生するフィラー音声を選ぶ。

    bridge を優先し、bridge 音声が無い (未生成の) キャラは continue で代替する。
    WHY: bridge 音声が未生成のキャラ (例 mimi/chisame/sakura、実走 run_loop_20260531_212346 で
    観測) でも「無音で待つ」状態を避け、continue フィラーで間を埋める (キャッシュ取りこぼし耐性)。
    bridge/continue どちらにも音声が無ければ (None, -1, "") を返す (呼出側は短時間 wait)。

    Returns:
        (path_or_None, index, category)。category は実際に選ばれた "bridge" / "continue"。
    """
    for category in ("bridge", "continue"):
        path, idx = select_filler_path(slug, category, last_index=last_index)
        if path is not None:
            return path, idx, category
    return None, -1, ""


def _wait_until_ready(ready: threading.Event, stop_event: threading.Event, seconds: float) -> None:
    """準備が終わるか、止めの合図が立つか、seconds 秒たつまで待つ。

    WHY 止めの合図も見る: 止める側（本編と、不調の知らせ）は、この輪が終わるのを待ってから声を鳴らす。
    """
    import time

    deadline = time.monotonic() + seconds
    while not ready.is_set() and (left := deadline - time.monotonic()) > 0:
        if stop_event.wait(timeout=min(left, _STOP_POLL_SEC)):
            return


def _remark_pose(text: str) -> str | None:
    """独り言の LLM の応答（JSON のこともある）から、立ち絵を取り出す。"""
    from .tts import _parse_voicepeak_json

    return _parse_voicepeak_json(text)[3]


def _voice_remark(slug: str, text: str) -> str:
    """独り言の文を合成し、音のパスを返す。失敗は例外のまま上げる。"""
    from .characters import get_character
    from .tts import synthesize

    char = get_character(slug)
    _FILLER_AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    result = synthesize(
        text,
        provider=char.tts_provider,
        voice=char.tts_voice,
        speaker=char.slug,
        output_dir=str(_FILLER_AUDIO_DIR),
        kind="filler",
    )
    return result.audio_url.replace("file:///", "").replace("file://", "")


def run_filler_loop(slug: str, stop_event: threading.Event, *, user_text: str = "") -> None:
    """
    ハイブリッドフィラー再生（並行 LLM+TTS）。

    Phase 1: opener 再生と同時に LLM+TTS を並行準備
    Phase 2: opener 終了後、準備済みなら即再生 / 未完了なら bridge 再生で待機
    Phase 3: LLM 生成フィラーを再生

    作り置きの声（opener、bridge、キャッシュの continue）は、その人の声が地上に届いていない間は鳴らさない
    （should_skip_ready_made）。代わりの音は入れず、待ち方は同じ。途中で直れば、次の一声からまた鳴る。

    フレーズは最後まで再生する（途中中断しない）。鳴らしていない間（準備や合成を待つ間も）は、止めの合図ですぐ終わる。
    LLM フィラーは 1 回のみ（繰り返さない）。

    Args:
        slug: キャラクター slug
        stop_event: 停止シグナル
        user_text: ユーザーの入力テキスト（文脈的フィラー生成に使用）
    """
    from .audio_io import play_audio_file
    import time

    def play(path: "str | Path") -> None:
        with voice_notices.sounding(slug):
            play_audio_file(str(path))

    opener_path, _ = select_filler_path(slug, "opener")
    if opener_path is None:
        logger.warning("フィラー opener なし: %s。終了。", slug)
        return

    # LLM+TTS を並行準備するスレッド
    filler_ready = threading.Event()
    filler_audio = [None]  # [0] = audio_path or None
    filler_pose = [None]   # [0] = pose value (LLM JSON から抽出)
    filler_is_ready_made = [False]  # [0] = その場で作れず、キャッシュの continue にしたか

    def _prepare_filler():
        # WHY try/finally: ここで例外が出ると filler_ready が立たず、Phase 2 が本応答まで bridge を
        # 繰り返して待ち続ける。どんな失敗でも「準備は終わった」と知らせる。
        try:
            filler_text = _generate_filler_text(slug, user_text=user_text)

            if filler_text:
                logger.info("フィラー continue (LLM): [%s] %r", slug, filler_text)
                try:
                    # 合成の失敗も、文を読むときの想定外の失敗も、キャッシュの continue へ落とす。
                    filler_pose[0] = _remark_pose(filler_text)
                    filler_audio[0] = _voice_remark(slug, filler_text)
                except Exception as exc:
                    logger.warning("フィラー TTS 失敗: [%s] %s", slug, exc)
                    path, _ = select_filler_path(slug, "continue")
                    if path:
                        filler_audio[0] = str(path)
                        filler_is_ready_made[0] = True
            else:
                path, _ = select_filler_path(slug, "continue")
                if path:
                    logger.info("フィラー continue (cached): [%s] %s", slug, path.name)
                    filler_audio[0] = str(path)
                    filler_is_ready_made[0] = True
        except Exception as exc:  # noqa: BLE001 - 独り言の準備の失敗で、待ちのフィラーを止めない
            logger.warning("フィラーの準備に失敗しました: [%s] %s", slug, exc)
        finally:
            filler_ready.set()

    # Phase 1: opener 再生 + LLM+TTS 並行開始
    prep_thread = threading.Thread(target=_prepare_filler, daemon=True)
    prep_thread.start()

    if not should_skip_ready_made(slug, "opener"):
        logger.info("フィラー opener 再生: [%s] %s", slug, opener_path.name)
        play(opener_path)

    if stop_event.is_set():
        logger.debug("フィラー終了（opener 後）: %s", slug)
        return

    # Phase 2: opener 終了後、LLM+TTS が準備できていなければ bridge で待機
    if not filler_ready.is_set():
        last_bridge_idx = -1
        while not filler_ready.is_set() and not stop_event.is_set():
            # bridge 優先、未生成なら continue で代替 (無音待ちを防ぐ)。
            bridge_path, idx, category = _select_waiting_filler(slug, last_bridge_idx)
            if bridge_path is None:
                _wait_until_ready(filler_ready, stop_event, 0.5)
                continue
            last_bridge_idx = idx
            if not should_skip_ready_made(slug, category):
                logger.info("フィラー %s 再生 (待機): [%s] %s", category, slug, bridge_path.name)
                play(bridge_path)
            # bridge 間に間を空ける（立て続けの再生を防止）。
            # 中間実走 3 回目 (logs/runs/run_loop_20260509_184653.log) で観察された
            # 「ブリッジフレーズがしつこい」(= 3 秒固定で連続再生されて視聴者が
            # 単調に感じる) 問題への対処として、4〜8 秒のランダムインターバルに
            # 変更する。lower=4 で「再生直後の即時連発」を防ぎ、upper=8 で
            # 「待ち時間が長すぎる空白」も防ぐ範囲。鳴らさずに飛ばしたときも、同じだけ待つ (空回りしない)。
            if not filler_ready.is_set():
                _wait_until_ready(filler_ready, stop_event, random.uniform(4.0, 8.0))

    if stop_event.is_set():
        logger.debug("フィラー終了（bridge 後）: %s", slug)
        return

    # Phase 3: LLM 生成フィラーを再生 (pose があれば立ち絵も切替)
    # LLM フィラーは caller の声で再生される独り言なので、立ち絵も caller の
    # ものに切り替えるのが自然 (前キャラの立ち絵で caller の声が流れる方が
    # 違和感が大きい)。立ち絵切替は LLM フィラーの再生直前に行う。
    # 作り置きを飛ばすときは、立ち絵も替えない (LLM の文に付いた pose を、鳴らない声に使わない)。
    if filler_audio[0] and not (filler_is_ready_made[0] and should_skip_ready_made(slug, "continue")):
        if filler_pose[0]:
            from .obs import set_pose
            set_pose(slug, filler_pose[0])
        time.sleep(0.3)
        play(filler_audio[0])

    if stop_event.is_set():
        logger.debug("フィラー終了（continue 後）: %s", slug)
        return

    # Phase 4: 本命到着まで bridge filler + LLM continue で待機（最大 60 秒）
    #
    # Phase 0.5-D-3 follow-up 2: 「ブリッジフレーズがしつこい」問題への (A)+(D) 対処
    # 中間実走 3 / 4 回目で観察された「同じ bridge フレーズが 3〜4 秒間隔で繰り返さ
    # れる機械感」への根本対処。
    # - (A) bridge filler は最大 2 回まで再生 (= 同じキャッシュ wav の繰り返し感を緩和)
    # - (D) bridge 2 回後 → 10 秒経過するごとに LLM continue を再生成・再生
    #   (= 動的フレーズで多様性、LLM コストは Phase 4 全体で最大 ~4 回程度)
    #
    # Phase 2 (= LLM 推論待ち中の bridge) は短時間 (1-2 回程度) で済むので 4〜8 秒
    # ランダム化のみ。Phase 4 (= post-continue 本命待ち、最大 60 秒) は長時間化する
    # ことが多いので段階制御で「機械的繰り返し感」を構造的に抑制する。
    last_bridge_idx2 = -1
    phase4_deadline = time.monotonic() + 60.0
    bridge_play_count = 0
    MAX_BRIDGE_PLAYS = 2  # (A) bridge filler 再生回数の上限

    while not stop_event.is_set() and time.monotonic() < phase4_deadline:
        if bridge_play_count < MAX_BRIDGE_PLAYS:
            # (A) bridge filler を最大 2 回まで再生
            bridge_path, idx = select_filler_path(slug, "bridge", last_index=last_bridge_idx2)
            if bridge_path is None:
                stop_event.wait(timeout=0.5)
                continue
            last_bridge_idx2 = idx
            # bridge 間のインターバル: 4〜8 秒ランダム (= 上の Phase 2 と同じ範囲)
            stop_event.wait(timeout=random.uniform(4.0, 8.0))
            if stop_event.is_set():
                break
            if should_skip_ready_made(slug, "bridge"):
                continue  # 回数に数えない。次も、上の 4〜8 秒を待ってから見直す
            logger.info("フィラー bridge 再生 (post-continue): [%s] %s", slug, bridge_path.name)
            play(bridge_path)
            bridge_play_count += 1
            continue

        # (D) bridge 2 回後は 10 秒待ち → LLM continue を動的再生成・再生
        # WHY: 既存 bridge wav (= キャッシュから 2-3 種類のローテーション) の繰り返しを
        # 避け、状況に応じた多様な発話で「機械的繰り返し感」を解消する。LLM 呼出は
        # 10 秒間隔に制限することで Phase 4 内で最大 ~4 回程度に抑える (= コスト制限的)。
        stop_event.wait(timeout=10.0)
        if stop_event.is_set():
            break

        # WHY 別のスレッドで作る: 声のサーバが固まると、合成は時間切れ (長ければ 120 秒) まで戻らない。その間も
        # 止めの合図で終われるようにする (不調の知らせは、この輪が終わるのを待ってから鳴る)。
        made = threading.Event()
        additional: list[tuple[str, str | None]] = []  # できれば (音のパス, 立ち絵) が 1 つ入る

        def _prepare_additional(made: threading.Event = made, additional: list = additional) -> None:
            try:
                text = _generate_filler_text(slug, user_text=user_text)
                if text:
                    logger.info("フィラー continue (LLM, additional): [%s] %r", slug, text[:60])
                    additional.append((_voice_remark(slug, text), _remark_pose(text)))
                else:
                    # LLM 失敗 / 空応答時は無音待機継続 (= bridge 連発を避ける)
                    logger.debug("追加 LLM フィラー生成失敗、無音待機継続: %s", slug)
            except Exception as exc:  # noqa: BLE001 - 独り言が増えないだけで、輪を止めない
                logger.warning("追加 LLM フィラー TTS 失敗 (= 無音待機継続): [%s] %s", slug, exc)
            finally:
                made.set()

        threading.Thread(target=_prepare_additional, daemon=True).start()
        while not made.is_set() and not stop_event.wait(timeout=_STOP_POLL_SEC):
            pass
        if stop_event.is_set():
            break
        if additional:
            audio, pose = additional[0]
            try:
                if pose:
                    from .obs import set_pose
                    set_pose(slug, pose)
                time.sleep(0.3)
                play(audio)
            except Exception as exc:  # noqa: BLE001
                logger.warning("追加 LLM フィラーを鳴らせませんでした (= 無音待機継続): [%s] %s", slug, exc)

    logger.debug("フィラー終了: %s", slug)
