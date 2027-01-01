"""
test_characters.py — CharacterConfig レジストリのテスト
"""

import dataclasses
import itertools
import json
import re

import pytest

from lab_lounge.characters import (
    CHARACTER_REGISTRY,
    _PROMPTS_DIR,
    get_all_characters,
    get_call_name,
    get_character,
    get_default_character,
    load_system_prompt,
)


# 同梱のサンプルの設定文。実キャラの設定文が無い環境では、どのキャラもこのどちらかで動く
_SAMPLES = ("sample_logic.md", "sample_empath.md")


def _real_prompt_exists(filename: str) -> bool:
    """実キャラ system prompt が在るか (キャラ資産を削除した fork などでは不在。
    本文 assert はその場合スキップする)。"""
    return (_PROMPTS_DIR / filename).is_file()


class TestGetCharacter:
    def test_known_slugs(self):
        for slug in ("mimi", "chisame", "sakura", "octamaid", "ruka"):
            config = get_character(slug)
            assert config.slug == slug

    def test_unknown_slug_raises(self):
        with pytest.raises(KeyError, match="未知のキャラクター"):
            get_character("nonexistent")

    def test_character_has_display_name(self):
        config = get_character("mimi")
        assert config.display_name == "ミミ・オクタヴィア"

    def test_character_has_wake_word(self):
        config = get_character("mimi")
        assert config.wake_word == "ミミ様"

    def test_ruka_has_no_wake_word(self):
        config = get_character("ruka")
        assert config.wake_word is None

    def test_ruka_does_not_speak_and_uses_irodori(self):
        """ruka は配信者本人のキャラ。声はまだ無いので話す経路を閉じ、声の設定はほかのキャラと同じ irodori にそろえる。"""
        config = get_character("ruka")
        assert config.speaks is False
        assert (config.tts_provider, config.tts_voice) == ("irodori_vd", "ruka")

    def test_every_other_character_speaks(self):
        """speaks=False は ruka だけ (ほかのキャラは、協働の相手や preflight の対象から外れてはいけない)。"""
        assert [c.slug for c in get_all_characters() if not c.speaks] == ["ruka"]

    def test_character_has_tts_config(self):
        config = get_character("octamaid")
        assert config.tts_provider == "voicevox"
        assert config.tts_voice == "89"


class TestGetDefaultCharacter:
    def test_default_is_octamaid(self):
        config = get_default_character()
        assert config.slug == "octamaid"

    def test_custom_default(self, monkeypatch):
        monkeypatch.setenv("L2_DEFAULT_SPEAKER", "mimi")
        config = get_default_character()
        assert config.slug == "mimi"

    def test_invalid_default_fallback(self, monkeypatch):
        monkeypatch.setenv("L2_DEFAULT_SPEAKER", "invalid_slug")
        config = get_default_character()
        assert config.slug == "octamaid"  # フォールバック


class TestGetAllCharacters:
    def test_returns_all(self):
        chars = get_all_characters()
        assert len(chars) == len(CHARACTER_REGISTRY)

    def test_slugs_match_registry(self):
        slugs = {c.slug for c in get_all_characters()}
        assert slugs == set(CHARACTER_REGISTRY.keys())


class TestLoadSystemPrompt:
    @pytest.mark.skipif(
        not _real_prompt_exists("system_octamaid.txt"),
        reason="実キャラ prompt が無い環境 (キャラ資産を削除した fork 等)",
    )
    def test_load_existing_prompt(self):
        config = get_character("octamaid")
        prompt = load_system_prompt(config)
        assert "オクタメイド" in prompt
        assert len(prompt) > 100

    @pytest.mark.skipif(
        not _real_prompt_exists("system_mimi.txt"),
        reason="実キャラ prompt が無い環境 (キャラ資産を削除した fork 等)",
    )
    def test_load_mimi_prompt(self):
        config = get_character("mimi")
        prompt = load_system_prompt(config)
        assert "ミミ・オクタヴィア" in prompt

    def test_missing_prompt_raises(self):
        # 実キャラもサンプルも無い場合のみ FileNotFoundError (サンプルも不在に設定)
        from lab_lounge.characters import CharacterConfig
        fake = CharacterConfig(
            slug="fake",
            display_name="Fake",
            wake_word=None,
            tts_provider="voicevox",
            tts_voice="0",
            system_prompt_file="nonexistent.txt",
            sample_fallback="nonexistent_sample.md",
        )
        with pytest.raises(FileNotFoundError):
            load_system_prompt(fake)

    def test_falls_back_to_sample_when_real_absent(self):
        """実キャラ prompt 不在 → samples/<sample_fallback> が返る (キャラ資産を除いた環境での起動可能性)。"""
        from lab_lounge.characters import CharacterConfig
        cfg = CharacterConfig(
            slug="x",
            display_name="X",
            wake_word=None,
            tts_provider="voicevox",
            tts_voice="0",
            system_prompt_file="definitely_absent_real_prompt.txt",
            sample_fallback="sample_logic.md",
        )
        prompt = load_system_prompt(cfg)
        assert "サンプルキャラクター" in prompt
        assert len(prompt) > 100

    def test_bundled_samples_exist_with_json_contract(self):
        """同梱サンプル2体が存在し、応答 JSON 契約 (response/speed/pose/changes) を持つ
        (キャラ資産を除いた環境での起動を保証する不変条件)。

        WHY 協働の道具の名前は書かない: 設定文は、協働の相手として答えるときにも、そのまま渡る。相手はその道具を
            持たないので、名前が書いてあると、無い道具を使おうとする。使い方は、話し手にだけ渡る共通スキルに書く。
        """
        for name in _SAMPLES:
            p = _PROMPTS_DIR / "samples" / name
            assert p.is_file(), f"サンプル {name} が無い"
            text = p.read_text(encoding="utf-8")
            assert '"response"' in text and '"speed"' in text and '"pose"' in text and '"changes"' in text
            assert "仲間に" in text and "委ね" in text  # 専門外を仲間に任せる書き方の実演
            assert "ask_character" not in text


# ─── 答えの途中で話し方を替える書き方 ──────────────────────────────


class TestVoiceChangeRules:
    """設定文の「途中で話し方を替える（changes）」が、受け取る側 (tts._voice_parts) の決まりと合っているかを見る。

    WHY: 書き方は 4 人とサンプルに同じ文で書いてある。1 つだけ直し忘れると、その人の声だけが替わらなくなるが、
         答えの型は正しいままなので、ほかのテストでは気づけない。
    """

    TITLE = "- **途中で話し方を替える（changes）**: "
    EXAMPLE = "  - 使いどころの例: "

    def _written(self) -> dict[str, tuple[str, list[str], set[str]]]:
        """書き方のあるキャラとサンプルの、(決まりの文, 使いどころの例, 使ってよい立ち絵) を集める。"""
        prompts = {slug: load_system_prompt(config) for slug, config in CHARACTER_REGISTRY.items()}
        prompts |= {name: (_PROMPTS_DIR / "samples" / name).read_text(encoding="utf-8") for name in _SAMPLES}
        found = {}
        for slug, prompt in prompts.items():
            if '"changes"' not in prompt:
                continue
            lines = prompt.split(self.TITLE, 1)[1].splitlines()
            examples = [line for line in itertools.takewhile(lambda line: line.startswith("  "), lines[1:])]
            found[slug] = lines[0], examples, set(re.search(r'"pose"\s*:\s*"<([\w|]+)>"', prompt)[1].split("|"))
        return found

    def test_the_rule_is_the_same_for_everyone(self):
        """決まりの文は全員同じで、替えられる数は、受け取る側の上限と同じ。"""
        from lab_lounge.tts import _MAX_CHANGES
        rules = {rule for rule, _, _ in self._written().values()}
        assert len(rules) == 1
        assert all(f"1 つの答えで {_MAX_CHANGES} つまで" in rule for rule in rules)

    def test_examples_use_what_the_character_can_do(self):
        """使いどころの例にある立ち絵と速さは、そのキャラの一覧と、速さの決まりの中にある。"""
        from lab_lounge.tts import SPEED_RANGE
        for slug, (_, examples, poses) in self._written().items():
            assert examples and all(line.startswith(self.EXAMPLE) for line in examples), slug
            for line in examples:
                named = {word for word in re.findall(r"[a-z_]+", line) if word not in ("speed", "pose")}
                assert named and named <= poses, (slug, named - poses)
                assert all(SPEED_RANGE[0] <= int(n) <= SPEED_RANGE[1] for n in re.findall(r"\d+", line)), slug


# ─── 答え方のお手本 ─────────────────────────────────────────────────────────

_EXAMPLES_TITLE = "## 答え方のお手本"


def _split_examples(prompt: str) -> tuple[str, list[tuple[str, str]]]:
    """設定文から「答え方のお手本」の節を取り出し、(前置き, [(問い, 答え), ...]) にする。

    Args:
        prompt: 設定文の全体

    Returns:
        前置きの文と、お手本の並び。答えは、空行のあとの 1 行（本番の答えと同じ JSON）
    """
    section = prompt.split(f"\n{_EXAMPLES_TITLE}\n", 1)[1].split("\n---\n", 1)[0]
    lead, *parts = re.split(r"^### 例 \d+\n", section, flags=re.MULTILINE)
    return lead.strip(), [tuple(part.strip().rsplit("\n\n", 1)) for part in parts]


@pytest.mark.skipif(
    not _real_prompt_exists("system_chisame.txt"),
    reason="実キャラ prompt が無い環境 (キャラ資産を削除した fork 等)",
)
class TestAnswerExamples:
    """設定文に入れた「答え方のお手本」が、本番の問いと答えの形のままかを見る。

    WHY: モデルは、お手本の形ごとまねる。鍵や表情の名前が 1 つ違うだけで、本番の答えも同じように崩れうる。
         文は人が直すので、形だけを機械で見る (文の良し悪しは見ない)。
    """

    def _load(self) -> tuple[str, str, list[tuple[str, str]]]:
        prompt = load_system_prompt(get_character("chisame"))
        return prompt, *_split_examples(prompt)

    def test_count_matches_the_lead(self):
        """前置きの「次の N つ」と、お手本の数が同じ。"""
        _, lead, examples = self._load()
        assert int(re.search(r"次の (\d+) つ", lead)[1]) == len(examples) > 0

    def test_question_has_the_production_form(self):
        """問いは、本番と同じ「[ルカからの発言]」の前置きつきで書いてある。"""
        from lab_lounge.probe import tag_speaker
        _, _, examples = self._load()
        for number, (asked, _) in enumerate(examples, 1):
            _, _, said = asked.partition("\n")
            assert said and asked == tag_speaker(said), f"例 {number} の問いの前置きが、本番と違う"

    def test_answer_has_the_production_form(self):
        """答えは、本番の答えの型の JSON 1 行で、速さと表情も決まりの中にある。"""
        from lab_lounge.graph import _get_character_response_schema
        from lab_lounge.tts import SPEED_RANGE
        prompt, _, examples = self._load()
        fields = set(_get_character_response_schema("chisame").model_fields)
        poses = set(re.findall(r"^  - (\w+) : ", prompt, re.MULTILINE))  # 設定文にある、使ってよい表情の一覧
        assert "neutral" in poses
        for number, (_, answer) in enumerate(examples, 1):
            data = json.loads(answer)
            assert set(data) == fields, f"例 {number} の鍵が、本番の答えの型と違う"
            assert SPEED_RANGE[0] <= data["speed"] <= SPEED_RANGE[1], f"例 {number} の速さが、決まりの外"
            assert data["pose"] in poses, f"例 {number} の表情が、設定文の一覧に無い"

    def test_changes_point_into_the_answer(self):
        """途中で話し方を替える印 (changes) は、本文の途中を 1 か所だけ指し、速さと表情も決まりの中にある。

        WHY: 指す言葉が本文に無いと、声は替わらない。お手本がそうなっていると、モデルも外れた印をまねる。
        """
        from lab_lounge.tts import SPEED_RANGE
        prompt, _, examples = self._load()
        poses = set(re.findall(r"^  - (\w+) : ", prompt, re.MULTILINE))
        changed = 0
        for number, (_, answer) in enumerate(examples, 1):
            data = json.loads(answer)
            for change in data["changes"]:
                assert data["response"].count(change["start"]) == 1, f"例 {number} の印が、本文の 1 か所を指していない"
                assert data["response"].index(change["start"]) > 0, f"例 {number} の印が、本文の始めを指している"
                assert SPEED_RANGE[0] <= change["speed"] <= SPEED_RANGE[1] and change["pose"] in poses, f"例 {number} の印の値が、決まりの外"
                changed += 1
        assert 0 < changed < len(examples), "替えるお手本と、替えないお手本の、両方を見せる"

    def test_answer_is_spoken_text(self):
        """答えの本文は、声に出す文だけでできている (設定文が禁じている箇条書きや記号を、お手本が破らない)。"""
        _, _, examples = self._load()
        for number, (_, answer) in enumerate(examples, 1):
            said = json.loads(answer)["response"]
            broken = re.search(r"\n|\*\*|^\s*(?:[-・#]|\d+\.)", said) is not None
            assert said.strip() and not broken, f"例 {number} の本文が空か、箇条書きや記号が入っている"

    def test_closing_statement_stays_last(self):
        """人格を言い切る締めの段は、お手本のあとに残っている。

        WHY: 聴き比べで選んだのは、お手本のあとに締めの段が来る並び。並びが変わると、答え方も変わりうる。
        """
        prompt, _, _ = self._load()
        closing = prompt.rsplit("\n---\n", 1)[1].strip()
        assert closing.startswith("あなたは「波心 ちさめ」です。"), "お手本のあとの、締めの段が無い"


# ─── 呼び方の表 (call_names / get_call_name) ────────────────────────────────

# 2026-12 に決めた、話し手ごとの呼び方の表 (話し手 → 相手の slug → 呼び方)。配信者のルカの slug は "ruka"。
# 設定文 (system_*.txt) の呼び方の行と同じ内容に保つ。変えるときは、設定文と一緒に直す。
_DECIDED_CALL_NAMES = {
    "mimi": {"ruka": "ルカ", "chisame": "ちさめ", "sakura": "さくら", "aruka": "アルカ", "octamaid": "オクタメイド"},
    "chisame": {"ruka": "ルカ", "mimi": "ミミ", "sakura": "さくら", "aruka": "アルカ", "octamaid": "オクタメイド"},
    "sakura": {
        "ruka": "ルカさん", "mimi": "ミミさん", "chisame": "ちさめ", "aruka": "アルカさん", "octamaid": "オクタメイドさん",
    },
    "aruka": {"ruka": "ルカ", "mimi": "ミミ様", "chisame": "ちさめさん", "sakura": "さくらさん", "octamaid": "オクタメイド"},
    "octamaid": {"ruka": "ルカ", "mimi": "ミミ様", "chisame": "ちさめさん", "sakura": "さくらさん", "aruka": "アルカ"},
}


def _missing_call_name_pairs(registry: dict) -> list[tuple[str, str]]:
    """話すキャラ全員の表から、足りない (話し手, 相手) の組を返す。

    相手は、自分以外の話すキャラと、配信者のルカ ("ruka")。registry から組み立てるので、アルカを登録しない
    branch (公開の main など) でも、そのまま使える。
    """
    speakers = [c for c in registry.values() if c.speaks]
    missing = []
    for speaker in speakers:
        wanted = {c.slug for c in speakers if c.slug != speaker.slug} | {"ruka"}
        missing.extend((speaker.slug, slug) for slug in sorted(wanted) if not speaker.call_names.get(slug))
    return missing


def _count_call_name(prompt: str, name: str) -> int:
    """設定文に、呼び方 name が書かれている回数を返す。別の名前の一部になっているものは数えない。

    WHY: 「ルカさん」は「アルカさん」の中にも入っている。前の字が「ア」のものは、アルカさんの一部なので数えない
         (数えると、「ルカさん」が設定文になくても、「アルカさん」だけで突き合わせが通ってしまう)。
    """
    return len(re.findall(rf"(?<!ア){re.escape(name)}", prompt))


def _without_aruka(registry: dict, *, drop_rows: bool) -> dict:
    """アルカを登録しない branch を模した registry を返す。drop_rows なら、各キャラの表のアルカの行も外す。"""
    out = {}
    for slug, char in registry.items():
        if slug == "aruka":
            continue
        names = {k: v for k, v in char.call_names.items() if not (drop_rows and k == "aruka")}
        out[slug] = dataclasses.replace(char, call_names=names)
    return out


class TestCallNames:
    def test_table_is_complete_for_the_registered_characters(self):
        """話すキャラ全員が、ほかの話すキャラ全員とルカの呼び方を持つ (足りないと、協働の指示に名前を入れられない)。"""
        assert _missing_call_name_pairs(CHARACTER_REGISTRY) == []

    @pytest.mark.parametrize("drop_rows", [False, True], ids=["行は残す", "行も外す"])
    def test_table_is_complete_without_aruka(self, drop_rows):
        """アルカを登録しない branch (公開の main) を模しても、足りない組は出ない。"""
        registry = _without_aruka(CHARACTER_REGISTRY, drop_rows=drop_rows)
        assert "aruka" not in registry
        assert _missing_call_name_pairs(registry) == []

    def test_missing_pair_is_detected(self):
        """上の網が空振りしていないことの確かめ: 表から 1 行抜くと、その組が見つかる。"""
        mimi = CHARACTER_REGISTRY["mimi"]
        broken = dict(CHARACTER_REGISTRY)
        broken["mimi"] = dataclasses.replace(
            mimi, call_names={k: v for k, v in mimi.call_names.items() if k != "ruka"},
        )
        assert ("mimi", "ruka") in _missing_call_name_pairs(broken)

    @pytest.mark.parametrize("speaker,target,expected", [
        pytest.param(speaker, target, name, id=f"{speaker}→{target}")
        for speaker, row in _DECIDED_CALL_NAMES.items()
        for target, name in row.items()
        if speaker in CHARACTER_REGISTRY and (target == "ruka" or target in CHARACTER_REGISTRY)
    ])
    def test_values_match_the_decided_table(self, speaker, target, expected):
        assert get_call_name(speaker, target) == expected

    def test_registry_tables_hold_nothing_but_the_decided_table(self):
        """登録にあるキャラの表は、決めた表と同じ (登録にない相手の行は、あってもなくてもよい)。ルカは話さないので表がない。"""
        known = set(CHARACTER_REGISTRY) | {"ruka"}
        for slug, char in CHARACTER_REGISTRY.items():
            actual = {k: v for k, v in char.call_names.items() if k in known}
            expected = {k: v for k, v in _DECIDED_CALL_NAMES.get(slug, {}).items() if k in known}
            assert actual == expected, slug

    @pytest.mark.parametrize("speaker", [s for s, c in CHARACTER_REGISTRY.items() if c.speaks])
    def test_honorific_call_names_appear_in_the_speakers_prompt(self, speaker):
        """敬称のある呼び方 (さん / 様) は、その話し手の設定文にも書いてある。

        WHY: 設定文は呼び方を決める本体で、表は、コードが組む指示 (導入セリフなど) に同じ呼び方を入れるための
             写し。片方だけ直すと、指示が設定文の決まりと食い違う (アルカがさくらを「さくら」と呼んだ原因)。
             敬称のない呼び方 (「さくら」など) は、ほかの語の一部に当たって見分けられないので、敬称のあるものだけ見る。
             「ルカさん」は「アルカさん」の中にも入っているので、前の字が「ア」のものは数えない (_count_call_name)。
        """
        config = CHARACTER_REGISTRY[speaker]
        if not _real_prompt_exists(config.system_prompt_file):
            pytest.skip("実キャラ prompt が無い環境 (キャラ資産を削除した fork 等)")
        prompt = (_PROMPTS_DIR / config.system_prompt_file).read_text(encoding="utf-8")
        for target, name in config.call_names.items():
            if "さん" in name or "様" in name:
                assert _count_call_name(prompt, name) >= 1, (
                    f"{speaker} の表の「{name}」({target}) が、{config.system_prompt_file} に書かれていない"
                    "（別の名前の一部は数えない）"
                )

    def test_a_name_inside_another_name_is_not_counted(self):
        """「アルカさん」の中の「ルカさん」は数えない。設定文に「ルカさん」がなければ、突き合わせは落ちる。"""
        assert _count_call_name("アルカさんに頼む。「アルカさん」と呼ぶ。", "ルカさん") == 0
        assert _count_call_name("ルカさんとアルカさん、それにルカさん。", "ルカさん") == 2
        assert _count_call_name("「アルカさん」と呼ぶ。", "アルカさん") == 1

    def test_unlisted_pair_falls_back_to_the_nickname(self, monkeypatch):
        mimi = CHARACTER_REGISTRY["mimi"]
        monkeypatch.setitem(CHARACTER_REGISTRY, "mimi", dataclasses.replace(mimi, call_names={}))
        assert get_call_name("mimi", "sakura") == get_character("sakura").nickname

    def test_nickname_less_target_falls_back_to_the_display_name(self, monkeypatch):
        mimi = CHARACTER_REGISTRY["mimi"]
        sakura = CHARACTER_REGISTRY["sakura"]
        monkeypatch.setitem(CHARACTER_REGISTRY, "mimi", dataclasses.replace(mimi, call_names={}))
        monkeypatch.setitem(CHARACTER_REGISTRY, "sakura", dataclasses.replace(sakura, nickname=""))
        assert get_call_name("mimi", "sakura") == sakura.display_name

    @pytest.mark.parametrize("speaker", [None, "", "nosuch"], ids=["None", "空", "未登録"])
    def test_speaker_without_a_table_gets_the_nickname(self, speaker):
        """話し手が分からない (None、空、未登録) ときは、表がない話し手と同じに、相手の通り名で呼ぶ。"""
        assert get_call_name(speaker, "sakura") == "さくら"
        assert get_call_name(speaker, "ruka") == "ルカ"

    def test_unknown_target_raises(self):
        with pytest.raises(KeyError, match="未知のキャラクター"):
            get_call_name("mimi", "nosuch")

    def test_config_without_a_table_is_valid(self):
        """表を持たない CharacterConfig (fork の自作キャラなど) も作れ、空の表になる。"""
        from lab_lounge.characters import CharacterConfig

        cfg = CharacterConfig(
            slug="x", display_name="X", wake_word=None, tts_provider="voicevox", tts_voice="0",
            system_prompt_file="x.txt",
        )
        assert cfg.call_names == {}


@pytest.mark.parametrize("speaker", [s for s, c in CHARACTER_REGISTRY.items() if c.speaks])
class TestSpeakerSettingsAreComplete:
    """話すキャラには、登録のほかに置く設定もそろっている。

    WHY: キャラを足したとき、characters.py の外にある設定は、忘れてもエラーにならず、声が別人になるか黙る。
         登録から回すので、次に足すキャラも、書き忘れるとここで赤くなる。
    """

    def test_filler_prompt_is_in_the_characters_voice(self, speaker):
        """無いと、名前も口調もない既定の指示で、つなぎの言葉を作ってしまう。"""
        from lab_lounge.filler import _FILLER_PROMPTS

        assert _FILLER_PROMPTS.get(speaker, "").strip()

    def test_has_a_line_for_handing_the_topic_over(self, speaker):
        """無いと、導入セリフを LLM で作れなかったときに、黙って相手の答えへ進む。"""
        from lab_lounge.pipeline import _load_bubble_messages

        assert _load_bubble_messages().get(speaker, {}).get("ask_character", "").strip()

    def test_filler_model_is_written_unless_openai(self, speaker):
        """無いと、導入セリフが OpenAI の既定のモデル名を、自分の提供元へ送って必ず失敗する。"""
        config = CHARACTER_REGISTRY[speaker]
        assert config.filler_model or config.llm_provider == "openai"
