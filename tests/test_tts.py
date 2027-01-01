"""
test_tts.py — tts.synthesize テスト

外部 TTS API は呼ばない（_PROVIDERS dict をモックして検証する）。
edge-tts / mutagen がインストールされていなくても動作する。
"""

import logging

import pytest
from unittest.mock import ANY, MagicMock

import lab_lounge.tts as tts_mod
from lab_lounge.tts import TTSResult, synthesize


FAKE_TTS_RESULT = TTSResult(
    audio_url="file:///tmp/test-audio.mp3",
    duration_ms=2500,
    voice="ja-JP-NanamiNeural",
    format="mp3",
    sample_rate=24000,
    speaker="Nanami",
)


def _mock_provider(fake: TTSResult) -> MagicMock:
    """_PROVIDERS に差し込む MagicMock を返す。"""
    return MagicMock(return_value=fake)


class TestSynthesize:
    def test_unsupported_provider_raises_value_error(self):
        """未対応 provider は ValueError"""
        with pytest.raises(ValueError, match="未対応"):
            synthesize("テスト", provider="unsupported_xyz", voice="ja-JP-NanamiNeural")

    def test_edge_tts_dispatches_to_provider(self):
        """provider='edge_tts' のとき _PROVIDERS["edge_tts"] が呼ばれる"""
        mock_fn = _mock_provider(FAKE_TTS_RESULT)
        with pytest.MonkeyPatch.context() as mp:
            mp.setitem(tts_mod._PROVIDERS, "edge_tts", mock_fn)
            result = synthesize("テスト", provider="edge_tts", voice="ja-JP-NanamiNeural")
        mock_fn.assert_called_once_with(
            "テスト", voice="ja-JP-NanamiNeural", output_dir="./data/audio", on_chunk_ready=ANY
        )
        assert result == FAKE_TTS_RESULT

    def test_voicevox_dispatches_to_provider(self):
        """provider='voicevox' のとき _PROVIDERS["voicevox"] が呼ばれる"""
        mock_fn = _mock_provider(FAKE_TTS_RESULT)
        with pytest.MonkeyPatch.context() as mp:
            mp.setitem(tts_mod._PROVIDERS, "voicevox", mock_fn)
            result = synthesize("テスト", provider="voicevox", voice="3")
        mock_fn.assert_called_once_with("テスト", voice="3", output_dir="./data/audio", on_chunk_ready=ANY)
        assert result == FAKE_TTS_RESULT

    def test_returns_tts_result_instance(self):
        mock_fn = _mock_provider(FAKE_TTS_RESULT)
        with pytest.MonkeyPatch.context() as mp:
            mp.setitem(tts_mod._PROVIDERS, "edge_tts", mock_fn)
            result = synthesize("テスト", provider="edge_tts", voice="ja-JP-NanamiNeural")
        assert isinstance(result, TTSResult)

    def test_result_audio_url_field(self):
        mock_fn = _mock_provider(FAKE_TTS_RESULT)
        with pytest.MonkeyPatch.context() as mp:
            mp.setitem(tts_mod._PROVIDERS, "edge_tts", mock_fn)
            result = synthesize("テスト", provider="edge_tts", voice="ja-JP-NanamiNeural")
        assert result.audio_url == "file:///tmp/test-audio.mp3"

    def test_result_duration_ms_field(self):
        mock_fn = _mock_provider(FAKE_TTS_RESULT)
        with pytest.MonkeyPatch.context() as mp:
            mp.setitem(tts_mod._PROVIDERS, "edge_tts", mock_fn)
            result = synthesize("テスト", provider="edge_tts", voice="ja-JP-NanamiNeural")
        assert result.duration_ms == 2500

    def test_result_voice_field(self):
        mock_fn = _mock_provider(FAKE_TTS_RESULT)
        with pytest.MonkeyPatch.context() as mp:
            mp.setitem(tts_mod._PROVIDERS, "edge_tts", mock_fn)
            result = synthesize("テスト", provider="edge_tts", voice="ja-JP-NanamiNeural")
        assert result.voice == "ja-JP-NanamiNeural"

    def test_result_format_field(self):
        mock_fn = _mock_provider(FAKE_TTS_RESULT)
        with pytest.MonkeyPatch.context() as mp:
            mp.setitem(tts_mod._PROVIDERS, "edge_tts", mock_fn)
            result = synthesize("テスト", provider="edge_tts", voice="ja-JP-NanamiNeural")
        assert result.format == "mp3"

    def test_result_sample_rate_field(self):
        mock_fn = _mock_provider(FAKE_TTS_RESULT)
        with pytest.MonkeyPatch.context() as mp:
            mp.setitem(tts_mod._PROVIDERS, "edge_tts", mock_fn)
            result = synthesize("テスト", provider="edge_tts", voice="ja-JP-NanamiNeural")
        assert result.sample_rate == 24000

    def test_result_speaker_field(self):
        mock_fn = _mock_provider(FAKE_TTS_RESULT)
        with pytest.MonkeyPatch.context() as mp:
            mp.setitem(tts_mod._PROVIDERS, "edge_tts", mock_fn)
            result = synthesize("テスト", provider="edge_tts", voice="ja-JP-NanamiNeural")
        assert result.speaker == "Nanami"

    def test_output_dir_forwarded(self):
        """output_dir 引数が provider に転送される"""
        mock_fn = _mock_provider(FAKE_TTS_RESULT)
        with pytest.MonkeyPatch.context() as mp:
            mp.setitem(tts_mod._PROVIDERS, "edge_tts", mock_fn)
            synthesize("テスト", provider="edge_tts", voice="ja-JP-NanamiNeural", output_dir="/custom/audio")
        mock_fn.assert_called_once_with(
            "テスト", voice="ja-JP-NanamiNeural", output_dir="/custom/audio", on_chunk_ready=ANY
        )

    def test_kwargs_forwarded_to_provider(self):
        """**kwargs が provider に転送される（speaker 等）"""
        mock_fn = _mock_provider(FAKE_TTS_RESULT)
        with pytest.MonkeyPatch.context() as mp:
            mp.setitem(tts_mod._PROVIDERS, "edge_tts", mock_fn)
            synthesize(
                "テスト", provider="edge_tts", voice="ja-JP-NanamiNeural", speaker="Nanami"
            )
        mock_fn.assert_called_once_with(
            "テスト",
            voice="ja-JP-NanamiNeural",
            output_dir="./data/audio",
            speaker="Nanami",
            on_chunk_ready=ANY,  # チャンクの数を数える包み（声の道の判定に使う）。いつも渡す
        )

    def test_edge_tts_import_error_without_package(self):
        """edge-tts が未インストールの場合、ImportError を送出する"""
        import builtins
        real_import = builtins.__import__

        def mock_import(name, *args, **kwargs):
            if name == "edge_tts":
                raise ImportError(f"mocked missing: {name}")
            return real_import(name, *args, **kwargs)

        import unittest.mock as mock
        with mock.patch.object(builtins, "__import__", side_effect=mock_import):
            with pytest.raises(ImportError, match="edge-tts"):
                tts_mod._call_edge_tts("テスト", voice="ja-JP-NanamiNeural", output_dir="/tmp")

    def test_voicevox_invalid_voice_raises_value_error(self):
        """voicevox provider に非整数文字列の voice を渡すと ValueError"""
        with pytest.raises(ValueError, match="整数文字列"):
            tts_mod._call_voicevox(
                "テスト", voice="not-a-number", output_dir="/tmp"
            )


class TestCallVoicevoxChunking:
    """Sprint Axis D (2026-04-14): _call_voicevox が VOICEPEAK と同じく
    140 字分割 + on_chunk_ready コールバックを行うことを検証。

    VOICEVOX API 自体は urllib で呼び出すため、`_generate_voicevox_single_file`
    をモックして API 呼び出しを回避する。
    """

    @pytest.fixture(autouse=True)
    def _mock_single_file(self, monkeypatch, tmp_path):
        """各チャンクのファイル生成をモックして API を叩かない。"""
        def fake_generate(text, *, speaker_id, voicevox_url, filepath):
            # 最小限の WAV ヘッダを書き込む (再生されることはないのでデータなしで可)
            # 呼び出し元は (duration_ms, sample_rate) を受け取れればよい
            filepath.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")
            return (1000, 24000)  # 1 秒, 24kHz

        monkeypatch.setattr(tts_mod, "_generate_voicevox_single_file", fake_generate)
        return fake_generate

    def test_short_text_single_chunk(self, tmp_path):
        """140 字以内の短文 → 1 チャンクのみ生成。"""
        result = tts_mod._call_voicevox(
            "短いテキストです。",
            voice="89",
            output_dir=str(tmp_path),
            speaker="octamaid",
        )
        assert len(result.chunk_audio_urls) == 1
        assert result.audio_url == result.chunk_audio_urls[0]

    def test_long_text_split_into_multiple_chunks(self, tmp_path):
        """140 字超のテキスト → 複数チャンクに分割される (VOICEPEAK と同じロジック)。"""
        long_text = "これは長いテキストです。" * 20  # ~220 字
        result = tts_mod._call_voicevox(
            long_text,
            voice="89",
            output_dir=str(tmp_path),
            speaker="octamaid",
        )
        assert len(result.chunk_audio_urls) > 1

    def test_on_chunk_ready_called_per_chunk(self, tmp_path):
        """on_chunk_ready が各チャンク生成後に呼ばれる (url, text, is_last, speaker)。"""
        calls: list[tuple[str, str, bool, str]] = []
        long_text = "これは長いテキストです。" * 20

        result = tts_mod._call_voicevox(
            long_text,
            voice="89",
            output_dir=str(tmp_path),
            speaker="octamaid",
            on_chunk_ready=lambda url, text, is_last, speaker: calls.append(
                (url, text, is_last, speaker)
            ),
        )

        assert len(calls) == len(result.chunk_audio_urls)
        urls = [c[0] for c in calls]
        assert all(url.startswith("file:///") for url in urls)

    def test_on_chunk_ready_is_last_flag(self, tmp_path):
        """on_chunk_ready の is_last は最終チャンクのみ True (VOICEPEAK と同じ挙動)。"""
        is_last_flags: list[bool] = []
        long_text = "これは長いテキストです。" * 20

        tts_mod._call_voicevox(
            long_text,
            voice="89",
            output_dir=str(tmp_path),
            speaker="octamaid",
            on_chunk_ready=lambda url, text, is_last, speaker: is_last_flags.append(is_last),
        )

        assert len(is_last_flags) > 1
        assert is_last_flags[-1] is True
        assert all(f is False for f in is_last_flags[:-1])

    def test_on_chunk_ready_passes_speaker(self, tmp_path):
        """on_chunk_ready の第 4 引数に speaker (character slug) が渡る。"""
        speakers: list[str] = []
        long_text = "これは長いテキストです。" * 20

        tts_mod._call_voicevox(
            long_text,
            voice="89",
            output_dir=str(tmp_path),
            speaker="octamaid",
            on_chunk_ready=lambda url, text, is_last, speaker: speakers.append(speaker),
        )

        assert len(speakers) > 0
        assert all(s == "octamaid" for s in speakers)

    def test_on_chunk_ready_passes_chunk_text(self, tmp_path):
        """on_chunk_ready の第 2 引数に VOICEVOX に投入したチャンクテキストが渡る。"""
        texts: list[str] = []
        long_text = "これは長いテキストです。" * 20

        tts_mod._call_voicevox(
            long_text,
            voice="89",
            output_dir=str(tmp_path),
            speaker="octamaid",
            on_chunk_ready=lambda url, text, is_last, speaker: texts.append(text),
        )

        assert len(texts) > 1
        # 各チャンクは 140 字以内
        assert all(len(t) <= 140 for t in texts)

    def test_on_chunk_ready_not_called_when_none(self, tmp_path):
        """コールバック未指定時はエラーなく動作する。"""
        long_text = "これは長いテキストです。" * 20
        result = tts_mod._call_voicevox(
            long_text,
            voice="89",
            output_dir=str(tmp_path),
            on_chunk_ready=None,
        )
        assert len(result.chunk_audio_urls) > 1

    def test_combined_duration_is_sum(self, tmp_path):
        """結合 duration_ms が各チャンクの合計になる。"""
        long_text = "これは長いテキストです。" * 20
        result = tts_mod._call_voicevox(
            long_text,
            voice="89",
            output_dir=str(tmp_path),
        )
        # fake_generate は各チャンク 1000ms を返すので合計 = 1000 × チャンク数
        expected = 1000 * len(result.chunk_audio_urls)
        assert result.duration_ms == expected

    def test_units_are_spelled_only_in_the_spoken_text(self, tmp_path, monkeypatch):
        """「10,935 m」を「エム」と読ませない。画面へ渡す文は、元のまま。"""
        spoken, shown = [], []

        def fake_generate(text, *, speaker_id, voicevox_url, filepath):
            spoken.append(text)
            filepath.write_bytes(b"RIFF")
            return 500, 24000

        monkeypatch.setattr(tts_mod, "_generate_voicevox_single_file", fake_generate)
        tts_mod._call_voicevox(
            "深さは 10,935 m です。", voice="89", output_dir=str(tmp_path), speaker="octamaid",
            on_chunk_ready=lambda url, text, last, speaker: shown.append(text),
        )
        assert spoken == ["深さは 10,935メートル です。"]
        assert shown == ["深さは 10,935 m です。"]

    def test_speaker_defaults_to_voicevox_prefix(self, tmp_path):
        """speaker 未指定時は TTSResult.speaker が voicevox-<id> 形式。"""
        result = tts_mod._call_voicevox(
            "短いテキスト",
            voice="89",
            output_dir=str(tmp_path),
        )
        assert result.speaker == "voicevox-89"


class TestParseVoicepeakJson:
    """_parse_voicepeak_json の pose 抽出テスト (4-tuple return)。"""

    def test_json_with_pose(self):
        """pose フィールド付き JSON → pose が抽出される。"""
        text = '{"emotion": {"happy": 50}, "speed": 100, "pose": "happy", "response": "テスト"}'
        say, emotion, speed, pose = tts_mod._parse_voicepeak_json(text)
        assert say == "テスト"
        assert emotion == {"happy": 50}
        assert speed == 100
        assert pose == "happy"

    def test_json_without_pose(self):
        """pose フィールドなし → pose が None。"""
        text = '{"emotion": {"happy": 50}, "speed": 100, "response": "テスト"}'
        _, _, _, pose = tts_mod._parse_voicepeak_json(text)
        assert pose is None

    def test_pose_normalized_to_lowercase(self):
        """pose 値は小文字化される。"""
        text = '{"pose": "HAPPY", "response": "テスト"}'
        _, _, _, pose = tts_mod._parse_voicepeak_json(text)
        assert pose == "happy"

    def test_pose_whitespace_stripped(self):
        """pose 値の前後空白は除去される。"""
        text = '{"pose": "  sad  ", "response": "テスト"}'
        _, _, _, pose = tts_mod._parse_voicepeak_json(text)
        assert pose == "sad"

    def test_pose_empty_string_becomes_none(self):
        """pose が空文字 → None。"""
        text = '{"pose": "", "response": "テスト"}'
        _, _, _, pose = tts_mod._parse_voicepeak_json(text)
        assert pose is None

    def test_non_json_returns_all_none(self):
        """非 JSON テキスト → 4-tuple (text, None, None, None)。"""
        text = "ただのテキストです"
        say, emotion, speed, pose = tts_mod._parse_voicepeak_json(text)
        assert say == text
        assert emotion is None
        assert speed is None
        assert pose is None

    def test_json_with_markdown_block(self):
        """マークダウンコードブロック付き JSON でも pose 抽出できる。"""
        text = '```json\n{"pose": "fun", "response": "テスト"}\n```'
        _, _, _, pose = tts_mod._parse_voicepeak_json(text)
        assert pose == "fun"

    def test_returns_4_tuple(self):
        """戻り値は 4-tuple である。"""
        result = tts_mod._parse_voicepeak_json('{"response": "x"}')
        assert len(result) == 4

    # Phase 0.5-M: octamaid 形式 (SAY:/LOG:) からの SAY 抽出テスト
    def test_octamaid_say_log_format_extracts_say_only(self):
        """response が "SAY: ...\\nLOG: ..." 形式なら SAY 部分のみ抽出される (= Phase 0.5-M)。"""
        text = '{"response": "SAY: まあまあ安定です。\\nLOG: 状態=待機 / 確度=安定", "pose": "neutral"}'
        say, _, _, _ = tts_mod._parse_voicepeak_json(text)
        assert say == "まあまあ安定です。"
        assert "LOG:" not in say
        assert "状態=待機" not in say

    def test_octamaid_multiple_say_lines_joined_with_space(self):
        """複数の SAY: 行は半角スペースで連結される。"""
        text = '{"response": "SAY: 了解です。\\nSAY: 次は検証です。\\nLOG: 状態=進行"}'
        say, _, _, _ = tts_mod._parse_voicepeak_json(text)
        assert say == "了解です。 次は検証です。"

    def test_non_octamaid_response_returns_as_is(self):
        """SAY: prefix を持たない response (= mimi/chisame/sakura 形式) はそのまま返る。"""
        text = '{"response": "わたくしからもよろしいかしら", "pose": "happy"}'
        say, _, _, _ = tts_mod._parse_voicepeak_json(text)
        assert say == "わたくしからもよろしいかしら"

    @pytest.mark.parametrize("text, expected", [
        ("SAY: 棚から始めます。\nLOG: 状態=進行 / 確度=高", "棚から始めます。"),
        ("MODE: solo\nSAY: 了解です。\nSAY: 次は検証です。\nLOG: 状態=進行\n確度=高", "了解です。 次は検証です。"),
        # SAY: の行が無い文は、ほかのキャラの話も含めて、改行ごとそのまま
        ("わたくしからも、\nよろしいかしら", "わたくしからも、\nよろしいかしら"),
        ("LOG: 状態=待機", "LOG: 状態=待機"),
        ("これは SAY: と書いてあるだけです。", "これは SAY: と書いてあるだけです。"),
    ])
    def test_plain_answer_keeps_only_the_say_lines(self, text, expected):
        """JSON でない応答（協働の相手のオクタメイドや、型なしのフォールバック）も、声にするのは SAY の行だけ。"""
        assert tts_mod._parse_voicepeak_json(text) == (expected, None, None, None)

    @pytest.mark.parametrize("text", [
        '{"response": "LOG: 状態=進行\nSAY: 棚から始めます。", "pose": "neutral',  # 途中で切れ、改行がそのまま入った JSON
        '```json\n{"response": "\nSAY: 棚から始めます。\nLOG: 状態=進',
        "エラー: 失敗しました\nSAY: 棚から始めます。",
        # 頭に空白や改行があっても同じ
        ' \n{"response": "LOG: 状態=進行\nSAY: 棚から始めます。", "pose": "neutral',
        "\n エラー: 失敗しました\nSAY: 棚から始めます。",
        '{"emotion": {"happy": 50}, "speed": 100}',  # response が無い
    ])
    def test_what_cannot_be_voiced_is_still_recognized(self, text):
        """声にできない応答は、元のまま返る。断片だけを取り出すと、ふつうの文に見えて読み上げてしまう。"""
        from lab_lounge.graph import _spoken_text, _unspeakable_reason
        from lab_lounge.mcp_servers.ask_character import _collab_response_problem

        assert tts_mod._parse_voicepeak_json(text)[0] == text
        assert _unspeakable_reason(_spoken_text(text)) is not None
        assert _collab_response_problem(text) is not None

    def test_voicevox_is_given_only_the_say_lines(self, tmp_path, monkeypatch):
        """VOICEVOX へ送る文と、再生の列に渡す文。"""
        sent, chunks = [], []

        def generate(text, **kwargs):
            sent.append(text)
            return 700, 24000

        monkeypatch.setattr(tts_mod, "_generate_voicevox_single_file", generate)
        tts_mod._call_voicevox(
            "SAY: 棚から始めます。\nLOG: 状態=進行", voice="89", output_dir=str(tmp_path), speaker="octamaid",
            on_chunk_ready=lambda url, text, is_last, slug: chunks.append(text),
        )
        assert sent == chunks == ["棚から始めます。"]

    def test_extract_say_lines_no_say_returns_text_unchanged(self):
        """_extract_say_lines 単体テスト: SAY: なしのテキストはそのまま。"""
        text = "通常の発話テキスト\n複数行も維持"
        assert tts_mod._extract_say_lines(text) == text

    def test_extract_say_lines_with_mode_and_log_lines_filtered(self):
        """_extract_say_lines: SAY 以外の行 (MODE / LOG / 自由文) は除去される。"""
        text = "MODE: solo\nSAY: 主機能を試験中です。\nLOG: 状態=点検 / 確度=高"
        assert tts_mod._extract_say_lines(text) == "主機能を試験中です。"


class TestSlightlyBrokenAnswers:
    """言いたいことの変わらない崩れは読む。読めないときは、崩れの種類と位置を、答えの文を入れずに伝える。

    WHY: 協働の相手には応答の型を渡さないので、JSON の形が少し崩れることがある。読めないと、同じ問いをもう一度
         LLM に聞くことになり、相手の声がその分遅れる。
    """

    @pytest.mark.parametrize("text, expected", [
        pytest.param('{"speed": 110, "pose": "happy", "response": "一つめです。\n二つめです。"}', "一つめです。\n二つめです。", id="生の改行"),
        pytest.param('{"speed": 110, "pose": "happy", "response": "一つめ\tです。"}', "一つめ\tです。", id="生のタブ"),
        pytest.param('{"speed": 110, "pose": "happy", "response": "水は￥150です。"}', "水は￥150です。", id="円の記号"),
        # 先に半角へ戻すと、「\/」が「/」の別の書き方として読め、「￥」が消えてしまう
        pytest.param('{"speed": 110, "pose": "happy", "response": "100￥/個です。"}', "100￥/個です。", id="円の記号と斜線"),
        pytest.param('{"speed": 110, "pose": "happy", "response": "＂バ＂と読みます。"}', "＂バ＂と読みます。", id="全角の引用符"),
        pytest.param('```json\n{"speed": 110, "pose": "happy", "response": "はい。"}\n```\n以上です。', "はい。", id="後ろの文"),
        pytest.param('{"speed": 110, "pose": "happy", "response": "はい。"}\n{"response": "別の案です。"}', "はい。", id="JSON が 2 つ"),
        # VOICEPEAK 用に、JSON を丸ごと全角へ直したもの
        pytest.param('｛＂speed＂: 110, ＂pose＂: ＂happy＂, ＂response＂: ＂はい。＂｝', "はい。", id="丸ごと全角"),
        # 声にする文の記号は、どの読み方でも半角へそろえる
        pytest.param('{"speed": 110, "pose": "happy", "response": "本当？（笑）！"}', "本当?(笑)!", id="記号は半角"),
    ])
    def test_still_read(self, text, expected):
        assert tts_mod._parse_voicepeak_json(text) == (expected, None, 110, "happy")

    @pytest.mark.parametrize("text, why", [
        ('{"response": "彼は"バ"と言った。"}', "JSON の断片です (Expecting ',' delimiter。26 文字のうち、17 文字まで読めた)"),
        ('{"response": "深海の', "JSON の断片です (Unterminated string starting at。17 文字のうち、13 文字まで読めた)"),
        ('{"response": "深海の話"', "JSON の断片です (Expecting ',' delimiter。19 文字のうち、19 文字まで読めた)"),
        ('{"emotion": {"happy": 50}, "speed": 100}', "JSON の断片です (response がない。項目は 2 個)"),
        ('{"speed": ' + "9" * 5000 + ', "response": "はい。"}', "JSON の断片です (読めない数がある)"),
        ("```\n囲みだけ", "JSON の断片です"),
        ('```と書くと {"response": "はい"} になります', "JSON の断片です"),  # 囲みの行ではないので、中の例を答えにしない
    ])
    def test_reason_tells_the_kind_and_the_place(self, text, why):
        from lab_lounge.graph import _spoken_text, _unspeakable_reason

        assert _unspeakable_reason(_spoken_text(text)) == why

    @pytest.mark.parametrize("text, spoken", [
        ("今日は{笑}ですね", "今日は{笑}ですね"),
        ('返し方は {"response": "はい"} のような形です。', '返し方は {"response": "はい"} のような形です。'),
        ('SAY: こんにちは。\nLOG: {"response": "ok"}', "こんにちは。"),
        ('エラー: 上流が {"response": "Internal Server Error"} を返しました', 'エラー: 上流が {"response": "Internal Server Error"} を返しました'),
    ])
    def test_json_in_the_middle_of_talk_is_not_the_answer(self, text, spoken):
        """JSON で始まらない応答は、ふつうの文。途中の {"response": ...} だけを取り出して読まない。"""
        assert tts_mod._parse_voicepeak_json(text) == (spoken, None, None, None)


class TestParseVoicepeakJsonGuards:
    """_parse_voicepeak_json が、壊れた値でも本文を返し、合成を例外で落とさないこと。

    WHY: 呼び出し元は 10 か所ある（VOICEPEAK / VOICEVOX / irodori の合成、HUD の本文、協働、filler、点検）。
         ここで直せば全部に効く。例外で落ちると、そのターンの声が消える。
    """

    def test_null_response_is_empty_text_not_the_word_none(self):
        """{"response": null} を str() すると「None」になり、そのまま読み上げられていた。"""
        say, _, _, _ = tts_mod._parse_voicepeak_json('{"response": null}')
        assert say == ""

    def test_null_response_keeps_the_other_fields(self):
        """本文だけが空になり、speed や pose は今までどおり取り出せる（空かどうかの判断は呼び出し側）。"""
        text = '{"emotion": {"happy": 50}, "speed": 110, "pose": "happy", "response": null}'
        say, emotion, speed, pose = tts_mod._parse_voicepeak_json(text)
        assert (say, emotion, speed, pose) == ("", {"happy": 50}, 110, "happy")

    def test_the_string_none_is_left_alone(self):
        """文字列の "None" は LLM が書いた本文なので、ここでは触らない（読み上げるかは graph 側の判定）。"""
        say, _, _, _ = tts_mod._parse_voicepeak_json('{"response": "None"}')
        assert say == "None"

    @pytest.mark.parametrize("raw", [
        '"fast"',        # 数字でない文字列
        '"1.5x"',
        '"100.5"',       # int() は小数の文字列を読めない
        "[100]",         # list
        '{"v": 1}',      # dict
        "NaN",           # json.loads は NaN / Infinity を受け付ける。int(float("nan")) は ValueError
        "Infinity",      # int(float("inf")) は OverflowError
        "-Infinity",
        "1e999",         # 桁あふれは inf になる
    ])
    def test_unreadable_speed_becomes_none_and_the_text_survives(self, raw):
        text = '{"speed": %s, "response": "こんにちは", "pose": "happy"}' % raw
        say, _, speed, pose = tts_mod._parse_voicepeak_json(text)
        assert (say, speed, pose) == ("こんにちは", None, "happy")

    @pytest.mark.parametrize("raw,expected", [("120", 120), ('"120"', 120), ("120.9", 120), ("null", None)])
    def test_readable_speed_is_unchanged(self, raw, expected):
        """直す前から読めていた形は、同じ値のまま。"""
        text = '{"speed": %s, "response": "x"}' % raw
        assert tts_mod._parse_voicepeak_json(text)[2] == expected

    def test_unreadable_emotion_entries_are_dropped_one_by_one(self):
        """読めない項目だけを捨てる。1 つの壊れた値で、ほかの感情の指定まで失わない。"""
        text = (
            '{"emotion": {"happy": 50, "sad": "very", "fun": null, "calm": [1], "angry": 1e999,'
            ' "bored": "30", "shy": 12.7}, "response": "x"}'
        )
        _, emotion, _, _ = tts_mod._parse_voicepeak_json(text)
        assert emotion == {"happy": 50, "bored": 30, "shy": 12}

    def test_emotion_with_no_readable_entry_is_an_empty_dict(self):
        """dict のままにして、「emotion の指定なし」を VOICEPEAK 側の `if emotion:` が読み分ける。"""
        _, emotion, _, _ = tts_mod._parse_voicepeak_json('{"emotion": {"happy": "high"}, "response": "x"}')
        assert emotion == {}

    @pytest.mark.parametrize("raw,expected", [
        ("49", None), ("50", 50), ("200", 200), ("201", None),
        ("1", None),
        ("1.2", None),   # int() で 1 になる。倍率のつもりの値
        ("true", None),  # int(True) は 1
    ])
    def test_speed_outside_the_range_becomes_none(self, raw, expected):
        """範囲の外の speed は、読めない値と同じく None にする（端の値は通す）。

        WHY: そのまま声の道具へ渡すと、speed: 1 は irodori で長さが 100 倍の指定になる。
        """
        text = '{"speed": %s, "response": "こんにちは"}' % raw
        say, _, speed, _ = tts_mod._parse_voicepeak_json(text)
        assert (say, speed) == ("こんにちは", expected)

    @pytest.mark.parametrize("raw,expected", [("-5", 0), ("0", 0), ("100", 100), ("250", 100)])
    def test_emotion_outside_the_range_is_clamped(self, raw, expected):
        """範囲の外の感情は、項目を捨てずに端の値へ丸める。"""
        text = '{"emotion": {"happy": %s}, "response": "x"}' % raw
        assert tts_mod._parse_voicepeak_json(text)[1] == {"happy": expected}

    def test_out_of_range_values_are_logged_once_without_the_text(self, caplog):
        """外れた値は 1 行にまとめて残す。書くのは項目の名前と数だけで、本文はログに出さない。"""
        caplog.set_level(logging.INFO, logger="lab_lounge.tts")
        text = '{"emotion": {"happy": 250, "sad": -5, "fun": 30}, "speed": 210, "response": "ひみつの本文"}'
        tts_mod._parse_voicepeak_json(text)
        (record,) = caplog.records
        assert record.levelno == logging.INFO
        assert record.getMessage() == "LLM の応答の数が範囲の外です: emotion.happy=250, emotion.sad=-5, speed=210"

    def test_values_inside_the_range_are_not_logged(self, caplog):
        """ふつうの応答ではログを増やさない。"""
        caplog.set_level(logging.INFO, logger="lab_lounge.tts")
        tts_mod._parse_voicepeak_json('{"emotion": {"happy": 100}, "speed": 50, "response": "x"}')
        assert caplog.records == []

    def test_bad_values_do_not_stop_a_whole_voicevox_turn(self, tmp_path, monkeypatch):
        """VOICEVOX の経路（octamaid）で、speed と emotion が壊れた応答でも合成まで届く。"""
        spoken: list[str] = []

        def fake_generate(text, *, speaker_id, voicevox_url, filepath):
            spoken.append(text)
            filepath.write_bytes(b"RIFF\x00\x00\x00\x00WAVE")
            return (1000, 24000)

        monkeypatch.setattr(tts_mod, "_generate_voicevox_single_file", fake_generate)
        text = '{"speed": "fast", "emotion": {"happy": "high"}, "response": "了解です。"}'
        result = tts_mod._call_voicevox(text, voice="89", output_dir=str(tmp_path), speaker="octamaid")
        assert spoken == ["了解です。"]
        assert result.duration_ms == 1000


def _wav_bytes(n_frames: int = 2400) -> bytes:
    """合成の応答の代わりにする、無音の WAV（24kHz、モノラル、16bit）。"""
    import io
    import wave

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(b"\x00\x00" * n_frames)
    return buf.getvalue()


class _FakeHttpResponse:
    """urlopen が返す、with 文で使える応答の代わり。"""

    def __init__(self, data: bytes):
        self._data = data

    def read(self) -> bytes:
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class TestVoicevoxTimeouts:
    """VOICEVOX Engine への HTTP 呼び出しに時間切れがあること。

    WHY: urlopen は既定では時間切れがない。Engine が固まると、合成を呼んだスレッドが永久に待ち、
         そのターンは声も定型句も出ないまま消える。audio_query は軽い処理なので短く（10 秒）、
         synthesis は文の長さに比例して重いので長め（30 秒）にする。
    """

    @pytest.fixture
    def calls(self, monkeypatch):
        """urlopen へ渡された (URL, timeout) を順に集める。"""
        seen: list[tuple[str, float | None]] = []

        def fake_urlopen(req, timeout=None):
            seen.append((req.full_url, timeout))
            if "/audio_query" in req.full_url:
                return _FakeHttpResponse(b'{"speedScale": 1.0}')
            return _FakeHttpResponse(_wav_bytes())

        monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
        return seen

    def _generate(self, tmp_path, url="http://127.0.0.1:15021"):
        return tts_mod._generate_voicevox_single_file(
            "こんにちは", speaker_id=89, voicevox_url=url, filepath=tmp_path / "out.wav",
        )

    def test_defaults_are_10s_for_audio_query_and_30s_for_synthesis(self, tmp_path, calls):
        self._generate(tmp_path)
        assert [(url.split("?")[0].rsplit("/", 1)[-1], timeout) for url, timeout in calls] == [
            ("audio_query", 10.0),
            ("synthesis", 30.0),
        ]

    def test_env_changes_each_timeout(self, tmp_path, calls, monkeypatch):
        monkeypatch.setenv("L2_TTS_VOICEVOX_QUERY_TIMEOUT_SEC", "3")
        monkeypatch.setenv("L2_TTS_VOICEVOX_SYNTH_TIMEOUT_SEC", "7.5")
        self._generate(tmp_path)
        assert [timeout for _, timeout in calls] == [3.0, 7.5]

    def test_a_silent_engine_stops_the_call_instead_of_waiting_forever(self, tmp_path, monkeypatch):
        """実際のソケットで確かめる。接続は受け付けるが、何も返さない Engine。"""
        import socket
        import time
        import urllib.error

        monkeypatch.setenv("L2_TTS_VOICEVOX_QUERY_TIMEOUT_SEC", "0.3")
        # 保険: 時間切れのない実装でもテストが固まらないよう、ソケット既定の待ちを 3 秒にしておく。
        # 下の「1.5 秒未満」で、env の 0.3 秒が効いたこと（この保険の 3 秒ではないこと）を見分ける。
        socket.setdefaulttimeout(3)
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as silent:
                # accept しなくても、接続は待ち行列に入る。応答だけが返らない。
                silent.bind(("127.0.0.1", 0))
                silent.listen(1)
                started = time.monotonic()
                with pytest.raises((TimeoutError, urllib.error.URLError)):
                    self._generate(tmp_path, url=f"http://127.0.0.1:{silent.getsockname()[1]}")
                assert time.monotonic() - started < 1.5
        finally:
            socket.setdefaulttimeout(None)
