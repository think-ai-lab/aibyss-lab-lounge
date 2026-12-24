"""persona_hash のテスト — 人格（設定文と Skills）のハッシュを、実行ログに 1 行で出す部品。

出すのはハッシュだけで、本文は出ないこと、1 人の失敗で全体が止まらないこと、キャラの登録（声で話すかどうか）
から作られることを固定する。登録の中身には依存しない（公開の main にはアルカがいない）。
"""

import re

from lab_lounge import characters, persona_hash, probe, skill_loader

_HASH = r"[0-9a-f]{16}"


def _speaking_slugs() -> list[str]:
    return [config.slug for config in characters.get_all_characters() if config.speaks]


def _silent_slugs() -> list[str]:
    return [config.slug for config in characters.get_all_characters() if not config.speaks]


class TestPersonaHashes:
    def test_every_speaking_character_has_both_hashes(self):
        for slug in _speaking_slugs():
            found = persona_hash.persona_hashes(slug)
            assert re.fullmatch(_HASH, found["persona_sha"] or ""), slug
            assert re.fullmatch(_HASH, found["skills_sha"]), slug

    def test_probe_uses_the_same_function(self):
        """計測の道具と本番が、別々に計算しない（同じ関数を使う）。"""
        assert probe.persona_hashes is persona_hash.persona_hashes

    def test_a_missing_persona_file_gives_none(self, monkeypatch):
        def missing(_config):
            raise FileNotFoundError

        monkeypatch.setattr(characters, "load_system_prompt", missing)
        assert persona_hash.persona_hashes(_speaking_slugs()[0])["persona_sha"] is None

    def test_same_text_gives_the_same_hash_and_a_changed_text_changes_it(self, monkeypatch):
        text = {"now": "あ"}
        monkeypatch.setattr(characters, "load_system_prompt", lambda _config: text["now"])
        slug = _speaking_slugs()[0]
        first = persona_hash.persona_hashes(slug)["persona_sha"]
        assert persona_hash.persona_hashes(slug)["persona_sha"] == first
        text["now"] = "い"
        assert persona_hash.persona_hashes(slug)["persona_sha"] != first

    def test_changed_skills_change_only_the_skills_hash(self, monkeypatch):
        skills = {"now": "A"}
        monkeypatch.setattr(skill_loader, "build_skills_prompt", lambda _slug: skills["now"])
        slug = _speaking_slugs()[0]
        first = persona_hash.persona_hashes(slug)
        skills["now"] = "B"
        second = persona_hash.persona_hashes(slug)
        assert second["persona_sha"] == first["persona_sha"]
        assert second["skills_sha"] != first["skills_sha"]


class TestDescribePersonaHashes:
    def test_one_line_with_every_speaking_character_and_no_one_else(self):
        line = persona_hash.describe_persona_hashes()
        assert "\n" not in line
        for slug in _speaking_slugs():
            assert re.search(rf"(^| / ){slug} persona={_HASH} skills={_HASH}", line), slug
        for slug in _silent_slugs():
            # WHY 区切りつきで探す: ruka は aruka の一部なので、素の部分一致だと aruka に当たってしまう。
            assert not re.search(rf"(^| / ){slug} ", line), slug

    def test_follows_the_registry_order(self):
        line = persona_hash.describe_persona_hashes()
        found = re.findall(rf"(?:^| / )(\w+) persona={_HASH}", line)
        assert found == _speaking_slugs()

    def test_who_speaks_comes_from_the_registry(self, monkeypatch):
        """声で話さない（speaks=False）キャラは出さない。登録に足せば、出る側に入る。"""
        base = characters.get_character(_speaking_slugs()[0])
        quiet = characters.CharacterConfig(**{**base.__dict__, "slug": "quiet", "speaks": False})
        loud = characters.CharacterConfig(**{**base.__dict__, "slug": "loud", "speaks": True})
        monkeypatch.setattr(characters, "CHARACTER_REGISTRY", {"quiet": quiet, "loud": loud})
        monkeypatch.setattr(characters, "load_system_prompt", lambda _config: "x")
        monkeypatch.setattr(skill_loader, "build_skills_prompt", lambda _slug: "y")
        line = persona_hash.describe_persona_hashes()
        assert line.startswith("loud persona=")
        assert "quiet" not in line

    def test_explicit_slugs(self):
        slug = _speaking_slugs()[0]
        line = persona_hash.describe_persona_hashes([slug])
        assert line.startswith(f"{slug} persona=") and " / " not in line

    def test_a_missing_persona_file_is_shown_as_none(self, monkeypatch):
        def missing(_config):
            raise FileNotFoundError

        monkeypatch.setattr(characters, "load_system_prompt", missing)
        slug = _speaking_slugs()[0]
        assert persona_hash.describe_persona_hashes([slug]).startswith(f"{slug} persona=none skills=")

    def test_the_line_never_carries_the_text(self, monkeypatch):
        monkeypatch.setattr(characters, "load_system_prompt", lambda _config: "SENTINEL-persona-9d2e")
        monkeypatch.setattr(skill_loader, "build_skills_prompt", lambda _slug: "SENTINEL-skills-5f1a")
        assert "SENTINEL" not in persona_hash.describe_persona_hashes()

    def test_one_failure_does_not_hide_the_others(self, monkeypatch):
        slugs = _speaking_slugs()
        broken, others = slugs[0], slugs[1:]
        real = persona_hash.persona_hashes

        def flaky(slug):
            if slug == broken:
                raise RuntimeError("SENTINEL-do-not-print")
            return real(slug)

        monkeypatch.setattr(persona_hash, "persona_hashes", flaky)
        line = persona_hash.describe_persona_hashes()
        assert f"{broken} unavailable(RuntimeError)" in line
        assert "SENTINEL-do-not-print" not in line  # 例外の文言は書かない
        for slug in others:
            assert re.search(rf"(^| / ){slug} persona={_HASH}", line), slug
