"""
replay_set.py（実走ログからの組み直し、判定ログの混ぜ方、選び方、確認のファイル、合成の読み込み）のテスト

実走ログは、本物の logger と書式（log_setup._LOG_FORMAT）で書く。判定の行は本物の router の関数に
決めた答えを返させて出させる（ログの文言を複製しない）。BG の行と Agent の行は、replay_set が頼る
書式の定数で書き、その定数が本番のソースにそのまま在ることを番人のテストで確かめる。

本文には目印の文字列だけを使い、画面に出ないことを確かめる。API は呼ばない。
"""

from __future__ import annotations

import contextlib
import json
import logging
import sys
from datetime import date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest

from lab_lounge import log_setup, preflight, replay_set, router, wake_word
from lab_lounge.characters import get_character
from lab_lounge.transcript_buffer import TranscriptBuffer, TranscriptSegment

_SENTINEL = "SENTINEL-replay-set-5d1e"
_SRC = Path(__file__).resolve().parents[1] / "src" / "lab_lounge"


def _name(slug: str) -> str:
    """発話に入れるキャラの呼び名（登録から取る。名前を複製しない）。"""
    config = get_character(slug)
    return config.nickname or config.display_name


class RunLog:
    """本物の logger と書式で、1 本の実走ログを書く。"""

    def __init__(self, path: Path, *, max_chars: int = 2000) -> None:
        self.path = path
        self.buffer = TranscriptBuffer(window_sec=1e9, max_chars=max_chars)
        self.handler = logging.FileHandler(path, encoding="utf-8")
        self.handler.setFormatter(logging.Formatter(log_setup._LOG_FORMAT))
        self.root = logging.getLogger("lab_lounge")
        self.previous_level = self.root.level
        self.root.addHandler(self.handler)
        self.root.setLevel(logging.INFO)
        self.clock = 0.0
        logging.getLogger("lab_lounge.graph").info("Agent LLM step 1 完了 [character=mimi] latency_ms=1")

    def close(self) -> None:
        self.root.removeHandler(self.handler)
        self.root.setLevel(self.previous_level)
        self.handler.close()

    def bg(self, text: str, *, chars: int | None = None) -> None:
        self.clock += 1
        self.buffer.add(TranscriptSegment(text=text, timestamp=self.clock, duration_ms=0))
        logging.getLogger("lab_lounge.wake_word").info(
            replay_set.BG_BUFFER_FORMAT, text, len(self.buffer), self.buffer.total_chars if chars is None else chars)

    def judge(self, kind: str, answer: str, *, text: str | None = None, character: str | None = None,
              candidates: list[str] | None = None, monkeypatch=None) -> None:
        """本物の判定の関数を呼び、本物のログの行を出させる。"""
        full = self.buffer.full_text() if text is None else text
        with replay_set.scripted_router(lambda _m, _s, _t: answer):
            if kind == "approval":
                router.check_approval(full, candidates or ["chisame"])
            elif kind == "interjection":
                router.check_intent(full, None)
            elif kind == "intent":
                router.check_intent(self.buffer.extract_context() if text is None else text, character)
            elif kind == "route":
                monkeypatch.setenv("L2_USE_LLM_ROUTER", "true")
                router.route(full)

    def callout(self, slug: str, *, context: str | None = None, wake_len: int | None = None) -> None:
        context = self.buffer.extract_context() if context is None else context
        logging.getLogger("lab_lounge.wake_word").info(
            replay_set.BG_WAKE_FORMAT, slug, len(context) if wake_len is None else wake_len)
        tagged = replay_set.CALLOUT_PREFIX + context
        logging.getLogger("lab_lounge.graph").info(replay_set.AGENT_INVOKE_FORMAT, slug, len(tagged), tagged)

    def raw(self, line: str) -> None:
        self.handler.stream.write(line + "\n")
        self.handler.flush()


@pytest.fixture
def logs(tmp_path):
    (tmp_path / "logs" / "runs").mkdir(parents=True)
    return tmp_path / "logs"


@pytest.fixture
def runlog(logs):
    opened: list[RunLog] = []

    def make(name: str = "run_loop_20260601_200000.log", **kwargs) -> RunLog:
        log = RunLog(logs / "runs" / name, **kwargs)
        opened.append(log)
        return log

    yield make
    for log in opened:
        log.close()


def _rows(logs: Path, **kwargs) -> tuple[list[dict], replay_set.BuildReport]:
    report = replay_set.BuildReport()
    rows = []
    for path in replay_set.select_files(logs / "runs", kwargs.pop("since", date(2026, 5, 8)), report):
        rows.extend(replay_set.rows_from_runlog(path, report, context_max_chars=2000))
    for row in rows:
        row["hist_key"] = replay_set.interpret(row, row["hist_raw"]) if row["hist_raw"] is not None else None
    return rows, report


# ─── 番人 ────────────────────────────────────────────────────────


class TestFormatsStillExistInTheSource:
    """組み直しが頼るログの文言が、本番のソースから消えたら赤くする。"""

    def test_log_line_format(self):
        assert log_setup._LOG_FORMAT == "%(asctime)s %(levelname)-8s %(name)s: %(message)s"

    @pytest.mark.parametrize(("module", "text"), [
        ("wake_word.py", f'"{replay_set.BG_BUFFER_FORMAT}"'),
        ("wake_word.py", f'"{replay_set.BG_WAKE_FORMAT}"'),
        ("graph.py", f'"{replay_set.AGENT_INVOKE_FORMAT}"'),
        ("graph.py", 'tagged_text = f"[ルカからの発言]\\n{text}"'),
        ("router.py", f'"{replay_set.ROUTE_DELEGATE_PREFIX}%s → LLM ルーターへ委譲 (text=%s)"'),
        ("router.py", '"interjection_candidate 応答: %r (model=%s candidates=%s text=%s)"'),
        ("router.py", '"check_approval 応答: %r (model=%s candidates=%s text=%s)"'),
        ("router.py", '"意図ゲート応答: %r (model=%s char=%s text=%s)"'),
        ("router.py", '"LLM ルーター応答: %r (model=%s text=%s)"'),
    ])
    def test_source_has_the_format(self, module, text):
        assert text in (_SRC / module).read_text(encoding="utf-8")

    def test_wake_logs_the_buffer_before_judging(self, monkeypatch):
        """BG の行を出した直後に、その発話まで足したバッファの全文で判定する順番（組み直しの前提）。

        録音の輪を 2 発話ぶん回し、BG の行と、2 つの判定へ渡った文の並びを見る。
        """
        first, second = f"{_SENTINEL} 一つめ", f"{_name('mimi')}、{_SENTINEL} 二つめ"
        heard = [first, second]
        steps: list[tuple[str, str]] = []
        listener = wake_word.BackgroundContinuousListener()

        def record(stream, **modules):
            if heard:
                return TranscriptSegment(text=heard.pop(0), timestamp=1.0, duration_ms=0)
            listener._stop_event.set()

        def log(message, *args, **options):
            if message == replay_set.BG_BUFFER_FORMAT:
                steps.append(("BG の行", args[0]))

        def judge_call(text, slug):
            steps.append(("呼びかけ", text))
            return router.IntentResult(intent="mention", target_slug=slug, confidence=1.0)

        monkeypatch.setenv("L2_USE_INTENT_GATE", "true")
        microphone = SimpleNamespace(InputStream=lambda **settings: contextlib.nullcontext())
        monkeypatch.setitem(sys.modules, "sounddevice", microphone)
        monkeypatch.setattr(wake_word.logger, "info", log)
        monkeypatch.setattr(router, "check_intent", judge_call)
        monkeypatch.setattr(listener, "_record_one_segment_bg", record)
        listener._on_segment_added = lambda segment, full_text, is_call: steps.append(("挙手と承認", full_text))
        listener._run_loop()

        both = f"{first}\n{second}"
        assert steps == [
            ("BG の行", first), ("挙手と承認", first),
            ("BG の行", second), ("挙手と承認", both), ("呼びかけ", both),
        ]

    def test_judgment_prefixes_are_known_kinds(self):
        assert set(replay_set.JUDGMENT_PREFIXES.values()) == set(replay_set.KINDS)


# ─── 組み直し ────────────────────────────────────────────────────


class TestRebuild:
    def test_each_kind_is_rebuilt_in_full(self, runlog, logs, monkeypatch):
        log = runlog()
        first, second = f"{_SENTINEL} 一つめ" + "あ" * 40, f"{_name('chisame')}、{_SENTINEL} 二つめ"
        log.bg(first)
        log.bg(second)
        log.judge("approval", "granted:chisame", candidates=["chisame"])
        log.judge("interjection", "sakura")
        log.judge("intent", "mention", character="chisame")
        log.callout("chisame")
        rows, report = _rows(logs)

        full = f"{first}\n{second}"
        by_kind = {(r["kind"], r["hist_raw"]): r for r in rows}
        approval = by_kind[("approval", "granted:chisame")]
        assert (approval["input"], approval["candidates"], approval["hist_key"]) == (full, ["chisame"], "granted:chisame")
        assert by_kind[("interjection", "sakura")]["hist_key"] == "sakura"
        mention = by_kind[("intent", "mention")]
        assert (mention["input"], mention["character"], replay_set.bucket(mention)) == (full, "chisame", "mention")
        callout = by_kind[("intent", None)]
        assert (callout["input"], callout["character"], replay_set.bucket(callout)) == (full, "chisame", "callout")
        assert not report.dropped

    def test_route_takes_candidates_from_the_delegation_line(self, runlog, logs, monkeypatch):
        log = runlog()
        log.bg(f"{_name('mimi')}と{_name('chisame')}、{_SENTINEL}")
        log.judge("route", "chisame", monkeypatch=monkeypatch)
        rows, _ = _rows(logs)
        (row,) = [r for r in rows if r["kind"] == "route"]
        assert set(row["candidates"]) == {"mimi", "chisame"}
        assert row["hist_key"] == "chisame"

    def test_eviction_from_the_head_is_followed(self, runlog, logs):
        log = runlog(max_chars=50)
        for i in range(5):
            log.bg(f"{_SENTINEL}-{i}-" + "い" * 10)
        log.judge("approval", "none")
        (row,) = [r for r in _rows(logs)[0] if r["kind"] == "approval"]
        assert row["input"] == log.buffer.full_text()
        assert row["input"].count("\n") < 4

    def test_clear_starts_over(self, runlog, logs):
        log = runlog()
        log.bg(f"{_SENTINEL} 消える")
        log.buffer.clear()
        log.bg(f"{_SENTINEL} 残る")
        log.judge("approval", "denied:chisame")
        (row,) = [r for r in _rows(logs)[0] if r["kind"] == "approval"]
        assert row["input"] == f"{_SENTINEL} 残る"

    def test_chars_mismatch_is_dropped(self, runlog, logs):
        log = runlog()
        log.bg(f"{_SENTINEL} 一", chars=999)
        log.judge("approval", "none")
        rows, report = _rows(logs)
        assert rows == []
        assert report.dropped["文字数が合わない"] == 1

    def test_preview_mismatch_is_dropped(self, runlog, logs):
        log = runlog()
        log.bg(f"{_SENTINEL} 一")
        log.judge("approval", "none", text="別の発話")
        rows, report = _rows(logs)
        assert rows == []
        assert report.dropped["プレビューが合わない"] == 1

    def test_judgment_without_a_buffer_is_dropped(self, runlog, logs):
        log = runlog()
        log.judge("approval", "none", text=_SENTINEL)
        assert _rows(logs)[1].dropped["直前の BG の行が無い"] == 1

    def test_agent_not_following_a_wake_is_not_a_callout(self, runlog, logs):
        log = runlog()
        log.bg(f"{_SENTINEL} 一")
        log.callout("chisame", wake_len=3)
        rows, report = _rows(logs)
        assert rows == []
        assert report.dropped["Agent の行が wake の発話でない"] == 1

    def test_unreadable_bg_line_poisons_only_tails_that_include_it(self, runlog, logs):
        log = runlog()
        log.bg(f"{_SENTINEL} 一")
        log.raw(f"2026-06-01 20:00:00,000 INFO     lab_lounge.wake_word: BG buffer 蓄積: '{_SENTINEL} (segments=2 chars=9)")
        log.judge("approval", "none", text=f"{_SENTINEL} 一")
        rows, report = _rows(logs)
        assert rows == []
        assert report.dropped["BG の行を読めない"] == 1

    def test_unquoted_candidate_lists_are_dropped_not_fatal(self, runlog, logs):
        log = runlog()
        log.bg(_SENTINEL)
        log.raw("2026-06-01 20:00:00,000 INFO     lab_lounge.router: check_approval 応答: 'none' "
                "(model=m candidates=[mimi, chisame] text=" + router._text_preview(_SENTINEL) + ")")
        log.raw("2026-06-01 20:00:00,000 INFO     lab_lounge.router: 複数キャラクター検出: [mimi, chisame] → LLM ルーターへ委譲 (text='x')")
        log.raw("2026-06-01 20:00:00,000 INFO     lab_lounge.router: LLM ルーター応答: 'mimi' "
                "(model=m text=" + router._text_preview(_SENTINEL) + ")")
        rows, report = _rows(logs)
        assert rows == []
        assert report.dropped["判定の行の形が違う"] == 1
        assert report.dropped["振り分けの候補が分からない"] == 1

    def test_stale_wake_does_not_pair_with_a_later_agent(self, runlog, logs):
        log = runlog()
        log.bg(_SENTINEL)
        tagged = replay_set.CALLOUT_PREFIX + _SENTINEL
        log.raw(f"2026-06-01 20:00:00,000 INFO     lab_lounge.wake_word: BG wake 検知: chisame (context={len(_SENTINEL)} chars)")
        log.raw("2026-06-01 20:00:45,000 INFO     lab_lounge.graph: "
                + replay_set.AGENT_INVOKE_FORMAT % ("chisame", len(tagged), tagged))
        rows, report = _rows(logs)
        assert rows == []
        assert report.dropped["wake から時間が経った Agent の行"] == 1

    def test_answers_with_brackets_and_markers_are_parsed(self):
        rest = "'none (model=x) )' (model=claude-haiku-4-5 candidates=['chisame'] text='a)b'...)"
        parsed = replay_set._parse_judgment("approval", rest)
        assert (parsed.answer, parsed.model, parsed.candidates, parsed.preview) == (
            "none (model=x) )", "claude-haiku-4-5", ["chisame"], "'a)b'...")

    def test_continuation_lines_are_skipped(self, runlog, logs):
        log = runlog()
        log.raw("2026-06-01 20:00:00,000 INFO     lab_lounge.stt: STT 認識結果: 一行め")
        log.raw("BG buffer 蓄積: 'x' (segments=1 chars=1)")
        log.bg(f"{_SENTINEL}")
        log.judge("approval", "none")
        assert len(_rows(logs)[0]) == 1


class TestFiles:
    @pytest.mark.parametrize(("name", "used"), [
        ("run_loop_20260507_235959.log", False),
        ("run_loop_20260508_000000.log", True),
        ("run_loop_20261031_120000.log", False),
        ("run_loop_20261101_025405.log", False),
        ("run_loop_20261101_025406.log", True),
        ("run_loop_x.log", False),
    ])
    def test_name_rules(self, runlog, logs, name, used):
        runlog(name)
        report = replay_set.BuildReport()
        assert bool(replay_set.select_files(logs / "runs", date(2026, 5, 8), report)) is used
        assert report.files_seen == 1

    def test_nested_month_folder_is_read(self, logs):
        (logs / "runs" / "202605").mkdir()
        path = logs / "runs" / "202605" / "run_loop_20260509_000000.log"
        path.write_text("Agent LLM step 1 完了\n", encoding="utf-8")
        assert replay_set.select_files(logs / "runs", date(2026, 5, 8), replay_set.BuildReport()) == [path]

    _STEP = "2026-06-01 20:00:00,000 INFO     lab_lounge.graph: Agent LLM step 1 完了 [character=mimi] latency_ms=1\n"

    @pytest.mark.parametrize(("line", "mark"), [
        ("2026-06-01 20:00:01,000 ERROR    lab_lounge.pipeline: 失敗: boom\n", "boom"),
        ("2026-06-01 20:00:01,000 WARNING  lab_lounge.router: 未知のキャラ unknown_char\n", "unknown_char"),
    ])
    def test_test_marks_outside_utterances_drop_the_file(self, logs, line, mark):
        (logs / "runs" / "run_loop_20260601_000000.log").write_text(self._STEP + line, encoding="utf-8")
        report = replay_set.BuildReport()
        assert replay_set.select_files(logs / "runs", date(2026, 5, 8), report) == []
        assert report.files_by_rule[f"中身の規則（pytest の目印 {mark}）"] == 1

    @pytest.mark.parametrize("line", [
        "2026-06-01 20:00:01,000 INFO     lab_lounge.wake_word: BG buffer 蓄積: 'boom って言った' (segments=1 chars=8)\n",
        "2026-06-01 20:00:01,000 INFO     lab_lounge.stt: STT 認識結果: invalid_char の話\n",
        "2026-06-01 20:00:01,000 INFO     lab_lounge.router: check_approval 応答: 'none' (model=m candidates=['mimi'] text='boom')\n",
        "2026-06-01 20:00:01,000 INFO     lab_lounge.dispatcher: 状態: 'boom' を受けた\n",
        "boom で始まる続きの行\n",
    ])
    def test_test_marks_inside_utterances_keep_the_file(self, logs, line):
        path = logs / "runs" / "run_loop_20260601_000000.log"
        path.write_text(self._STEP + line, encoding="utf-8")
        assert replay_set.select_files(logs / "runs", date(2026, 5, 8), replay_set.BuildReport()) == [path]

    def test_runs_without_agent_are_dropped_with_a_note_or_kept_on_request(self, logs):
        path = logs / "runs" / "run_loop_20260601_000000.log"
        path.write_text("2026-06-01 20:00:01,000 INFO     lab_lounge.run_loop: 開始\n", encoding="utf-8")
        report = replay_set.BuildReport()
        assert replay_set.select_files(logs / "runs", date(2026, 5, 8), report) == []
        assert report.files_by_rule["Agent の応答が 1 度も無い回"] == 1
        assert "入っていません" in report.notes[0]
        kept = replay_set.BuildReport()
        assert replay_set.select_files(logs / "runs", date(2026, 5, 8), kept, require_agent=False) == [path]
        assert "含みます" in kept.notes[0]


# ─── 判定ログと選び方 ────────────────────────────────────────────


def _decision(kind: str, text: str, raw: str | None = "none", **extra) -> str:
    row = {"ts": "2026-11-20T21:00:00.000+09:00", "kind": kind, "model": "claude-haiku-4-5", "character": None,
           "candidates": ["chisame"], "input": text, "raw": raw, "result": None, "elapsed_ms": 1, "error": None,
           "system_prompt_sha": "0" * 16, **extra}
    return json.dumps(row, ensure_ascii=False)


class TestDecisionLog:
    def test_rows_are_mixed_and_failures_dropped(self, logs):
        (logs / "decisions").mkdir()
        (logs / "decisions" / "decisions_20261120.jsonl").write_text("\n".join([
            _decision("approval", f"{_SENTINEL} 一", "granted:chisame"),
            _decision("approval", f"{_SENTINEL} 二", None),
            _decision("approval", f"{_SENTINEL} 三", "none", error="APITimeoutError"),
            _decision("intent", f"{_SENTINEL} 四", "callout", character="mimi"),
            "{壊れた行",
        ]) + "\n", encoding="utf-8")
        report = replay_set.BuildReport()
        rows = replay_set.rows_from_decision_log(logs / "decisions", date(2026, 5, 8), report)
        assert [(r["kind"], r["hist_raw"], r["source"]) for r in rows] == [
            ("approval", "granted:chisame", "decision_log"), ("intent", "callout", "decision_log")]
        assert rows[1]["character"] == "mimi"
        assert report.dropped["判定ログの呼び出しが失敗した行"] == 2
        assert report.dropped["判定ログの行を読めない"] == 1

    def test_rows_close_in_time_share_an_epoch(self, logs):
        (logs / "decisions").mkdir()
        stamps = ["2026-11-20T21:00:00.000+09:00", "2026-11-20T21:00:20.000+09:00", "2026-11-20T21:05:00.000+09:00"]
        (logs / "decisions" / "decisions_20261120.jsonl").write_text("".join(
            _decision("approval", f"{_SENTINEL} {i}", ts=stamp) + "\n" for i, stamp in enumerate(stamps)),
            encoding="utf-8")
        rows = replay_set.rows_from_decision_log(logs / "decisions", date(2026, 5, 8), replay_set.BuildReport())
        assert [r["epoch"] for r in rows] == ["decisions_20261120#1"] * 2 + ["decisions_20261120#2"]

    def test_same_input_as_the_runlog_has_the_same_id(self):
        a = replay_set.row_id("approval", None, ["chisame"], "x")
        assert a == replay_set.row_id("approval", None, ["chisame"], "x")
        assert a != replay_set.row_id("approval", None, ["mimi"], "x")


class TestSelect:
    def _row(self, i: int, *, epoch: str, hist: str = "none", kind: str = "approval") -> dict:
        text = f"{_SENTINEL}-{i}"
        return {"id": replay_set.row_id(kind, None, ["chisame"], text), "kind": kind, "input": text,
                "character": None, "candidates": ["chisame"], "hist_raw": hist, "hist_key": hist,
                "epoch": epoch, "date": "2026-06-01"}

    def test_epoch_cap_is_separate_for_decided_and_undecided_rows(self):
        rows = [self._row(i, epoch="a#1") for i in range(5)] + [
            self._row(10 + i, epoch="a#1", hist="denied:chisame") for i in range(3)]
        report = replay_set.BuildReport()
        chosen = replay_set.select_rows(rows, report, seed=1)
        assert sorted(r["hist_key"] for r in chosen) == ["denied:chisame"] * 2 + ["none"] * 2
        assert report.dropped["同じ塊の上限を超えた"] == 4

    @pytest.mark.parametrize(("name", "kind", "decided_hist", "target", "expected_undecided"), [
        ("interjection", "interjection", "sakura", 10, 5),
        ("approval", "approval", "granted:chisame", 10, 3),
        ("route", "route", "chisame", 10, 3),
    ])
    def test_undecided_rows_get_their_share(self, monkeypatch, name, kind, decided_hist, target, expected_undecided):
        monkeypatch.setitem(replay_set.TARGETS, name, target)
        rows = [self._row(i, epoch=f"d#{i}", hist=decided_hist, kind=kind) for i in range(20)]
        rows += [self._row(100 + i, epoch=f"u#{i}", hist="none", kind=kind) for i in range(20)]
        report = replay_set.BuildReport()
        chosen = replay_set.select_rows(rows, report, seed=3)
        assert len(chosen) == target
        assert (report.undecided[name], report.informative[name]) == (expected_undecided, target - expected_undecided)

    def test_callout_keeps_a_share_for_rows_from_wake(self, monkeypatch):
        """意図ゲートの答えが callout の行（決めた行）と、wake と組の Agent の行（当時の答えなし）を 7 対 3 で取る。"""
        monkeypatch.setitem(replay_set.TARGETS, "callout", 10)
        gate = [dict(self._row(i, epoch=f"g#{i}", hist="callout", kind="intent"), character="mimi") for i in range(20)]
        wake = [dict(self._row(100 + i, epoch=f"w#{i}", hist=None, kind="intent"), character="mimi") for i in range(20)]
        report = replay_set.BuildReport()
        chosen = replay_set.select_rows(gate + wake, report, seed=5)
        assert len(chosen) == 10
        assert (report.informative["callout"], report.undecided["callout"]) == (7, 3)
        assert sum(r["hist_key"] is None for r in chosen) == 3

    def test_shortfalls_are_filled_from_the_other_side(self, monkeypatch):
        monkeypatch.setitem(replay_set.TARGETS, "interjection", 10)
        few_undecided = [self._row(i, epoch=f"d#{i}", hist="sakura", kind="interjection") for i in range(20)]
        few_undecided.append(self._row(99, epoch="u#1", hist="unknown", kind="interjection"))
        report = replay_set.BuildReport()
        assert len(replay_set.select_rows(few_undecided, report, seed=1)) == 10
        assert report.undecided["interjection"] == 1

        few_decided = [self._row(i, epoch=f"u#{i}", hist="unknown", kind="interjection") for i in range(20)]
        report = replay_set.BuildReport()
        assert len(replay_set.select_rows(few_decided, report, seed=1)) == 10
        assert report.undecided["interjection"] == 10

    def test_full_buffer_stays_in_one_epoch_until_empty_or_a_gap(self):
        state = replay_set._FileState(stem="s", day="2026-06-01")
        report = replay_set.BuildReport()
        start = datetime(2026, 6, 1, 20, 0, 0)

        def bg(n, seconds):
            text = "x"
            msg = replay_set.BG_BUFFER_FORMAT % (text, n, n)
            replay_set._on_bg(state, msg, report, at=start + timedelta(seconds=seconds))
            return state.epoch

        assert [bg(1, 0), bg(2, 5), bg(3, 10), bg(3, 15), bg(3, 20)] == [1, 1, 1, 1, 1]  # 満杯でも同じ塊
        assert bg(1, 25) == 2  # 空から始まった
        assert bg(2, 60) == 3  # 30 秒より空いた

    def test_targets_and_determinism(self, monkeypatch):
        monkeypatch.setitem(replay_set.TARGETS, "approval", 3)
        rows = [self._row(i, epoch=f"e#{i}") for i in range(10)]
        first = replay_set.select_rows([dict(r) for r in rows], replay_set.BuildReport(), seed=7)
        second = replay_set.select_rows([dict(r) for r in rows], replay_set.BuildReport(), seed=7)
        assert len(first) == 3
        assert [r["id"] for r in first] == [r["id"] for r in second]

    def test_duplicates_are_merged(self):
        row = self._row(1, epoch="a#1")
        report = replay_set.BuildReport()
        assert len(replay_set.select_rows([row, dict(row, epoch="b#1")], report, seed=1)) == 1
        assert report.dropped["同じ入力の重複"] == 1


# ─── 確認のファイルと除外 ────────────────────────────────────────


def _silence(monkeypatch):
    """main が触る環境変数を monkeypatch に覚えさせ、テストの後に戻す。"""
    for name in ("L2_DEBUG_ARTIFACTS", "L2_DECISION_LOG", *preflight._TRACING_VARS):
        monkeypatch.setenv(name, "false")


class TestCommandLine:
    def _build(self, runlog, logs, out, monkeypatch, capsys):
        log = runlog()
        log.bg(f"{_SENTINEL} 一行め\nと改行\tとタブ")
        log.judge("approval", "granted:chisame")
        log.bg(f"{_name('mimi')}、{_SENTINEL} 二行め")
        log.judge("interjection", "mimi")
        _silence(monkeypatch)
        code = replay_set.main(["build", "--logs", str(logs), "--out", str(out)])
        return code, capsys.readouterr()

    def test_build_writes_files_and_prints_counts_only(self, runlog, logs, tmp_path, monkeypatch, capsys):
        out = tmp_path / "out"
        code, captured = self._build(runlog, logs, out, monkeypatch, capsys)
        assert code == 0
        assert _SENTINEL not in captured.out + captured.err
        assert "approval: 1 / 目標 100" in captured.out
        rows = replay_set.load_set(out)
        assert {r["kind"] for r in rows} == {"approval", "interjection"}
        review = (out / "private" / "review.md").read_text(encoding="utf-8")
        line = next(x for x in review.splitlines() if " approval " in x)
        assert line.startswith("- [ ] ") and "⏎" in line and "\t" not in line
        assert json.loads((out / "set.meta.json").read_text(encoding="utf-8"))["kept"]["approval"] == 1

    def test_dry_run_writes_nothing(self, runlog, logs, tmp_path, monkeypatch, capsys):
        log = runlog()
        log.bg(_SENTINEL)
        log.judge("approval", "none")
        _silence(monkeypatch)
        assert replay_set.main(["build", "--logs", str(logs), "--out", str(tmp_path / "out"), "--dry-run"]) == 0
        assert not (tmp_path / "out").exists()
        assert _SENTINEL not in capsys.readouterr().out

    def test_build_refuses_to_overwrite_marks(self, runlog, logs, tmp_path, monkeypatch, capsys):
        out = tmp_path / "out"
        self._build(runlog, logs, out, monkeypatch, capsys)
        with pytest.raises(FileExistsError):
            replay_set.main(["build", "--logs", str(logs), "--out", str(out)])

    def test_build_refuses_while_the_decision_log_is_on(self, logs, tmp_path, monkeypatch):
        monkeypatch.setenv("L2_DECISION_LOG", "true")
        with pytest.raises(RuntimeError):
            replay_set.build(logs, tmp_path / "out")

    def test_exclude_round_trip(self, runlog, logs, tmp_path, monkeypatch, capsys):
        out = tmp_path / "out"
        self._build(runlog, logs, out, monkeypatch, capsys)
        ids, warning = replay_set.load_exclusions(out)
        assert ids == set() and warning is not None

        review = out / "private" / "review.md"
        lines = review.read_text(encoding="utf-8").splitlines()
        target = next(i for i, x in enumerate(lines) if " approval " in x)
        excluded_id = lines[target].split()[3]
        lines[target] = lines[target].replace("- [ ]", "- [x]", 1)
        review.write_text("\n".join(lines) + "\n", encoding="utf-8")
        assert replay_set.main(["exclude", "--out", str(out)]) == 0
        captured = capsys.readouterr()
        assert "除外: 1 行" in captured.out and _SENTINEL not in captured.out
        assert (out / "exclude.txt").read_text(encoding="utf-8") == f"{excluded_id}\n"
        assert replay_set.load_exclusions(out) == ({excluded_id}, None)

    def test_exclude_reports_malformed_lines_by_number(self, runlog, logs, tmp_path, monkeypatch, capsys):
        out = tmp_path / "out"
        self._build(runlog, logs, out, monkeypatch, capsys)
        review = out / "private" / "review.md"
        lines = review.read_text(encoding="utf-8").splitlines()
        lines.append(f"- [?] 0123456789ab approval chisame | {_SENTINEL}")
        lines.append(f"- [x] {_SENTINEL} approval chisame | x")
        lines.append("- [x] ffffffffffff approval chisame | セットに無い")
        review.write_text("\n".join(lines) + "\n", encoding="utf-8")
        assert replay_set.main(["exclude", "--out", str(out)]) == 1
        captured = capsys.readouterr()
        assert f"{len(lines) - 2}, {len(lines) - 1} 行目" in captured.out
        assert _SENTINEL not in captured.out + captured.err
        assert not (out / "exclude.txt").exists()  # 崩れた行の印を落としたまま書かない

        review.write_text("\n".join(lines[:-3] + [lines[-1]]) + "\n", encoding="utf-8")
        assert replay_set.main(["exclude", "--out", str(out)]) == 0
        assert "セットに無い id の印: 1 行" in capsys.readouterr().out

    def test_review_lines_survive_unicode_line_separators(self, runlog, logs, tmp_path, monkeypatch, capsys):
        log = runlog()
        log.bg(f"{_SENTINEL} 分かれる\u0085行")
        log.judge("approval", "none")
        _silence(monkeypatch)
        out = tmp_path / "out"
        assert replay_set.main(["build", "--logs", str(logs), "--out", str(out)]) == 0
        (row,) = replay_set.load_set(out)
        assert " " in row["input"]
        line = next(x for x in (out / "private" / "review.md").read_text(encoding="utf-8").split("\n") if x.startswith("- [ ]"))
        assert " " not in line and "⏎分かれる⏎行" in line

    def test_context_limit_comes_from_the_production_setting(self, runlog, logs, tmp_path, monkeypatch, capsys):
        log = runlog()
        log.bg(_SENTINEL)
        log.judge("approval", "none")
        _silence(monkeypatch)
        monkeypatch.setenv("L2_CONTEXT_MAX_CHARS", "1500")
        called = []
        monkeypatch.setattr(preflight, "prepare_env", lambda profile, root: called.append(profile) or [])
        out = tmp_path / "out"
        assert replay_set.main(["build", "--logs", str(logs), "--out", str(out), "--profile", "prod"]) == 0
        assert called == ["prod"]
        meta = json.loads((out / "set.meta.json").read_text(encoding="utf-8"))
        assert (meta["context_max_chars"], meta["context_max_chars_source"]) == (1500, "L2_CONTEXT_MAX_CHARS")
        assert "意図ゲートの入力の上限: 1500" in capsys.readouterr().out


# ─── 合成の行 ────────────────────────────────────────────────────


class TestSynthetic:
    def _write(self, tmp_path, *rows) -> Path:
        path = tmp_path / "replay_synthetic.jsonl"
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        return path

    def _base(self, **extra) -> dict:
        return {"id": "s001", "kind": "approval", "input": _SENTINEL, "character": None, "candidates": ["chisame"],
                "expected": "denied:chisame", "alt_ok": [], "note": "合成", **extra}

    def test_rows_are_loaded_in_the_set_shape(self, tmp_path):
        path = self._write(tmp_path, self._base(), self._base(
            id="s045", kind="interjection", candidates=[], expected="sakura", alt_ok=["mimi"]),
            self._base(id="s017", kind="intent", character="chisame", candidates=[], expected="mention"))
        rows = replay_set.load_synthetic(path)
        assert [(r["id"], r["source"], r["expected"]) for r in rows] == [
            ("s001", "synthetic", "denied:chisame"), ("s045", "synthetic", "sakura"), ("s017", "synthetic", "mention")]
        assert rows[1]["alt_ok"] == ["mimi"]
        assert replay_set.bucket(rows[2]) == "mention"

    def test_missing_file_is_empty(self, tmp_path):
        assert replay_set.load_synthetic(tmp_path / "none.jsonl") == []

    @pytest.mark.parametrize("bad", [
        {"expected": "granted"}, {"kind": "nope"}, {"id": "x1"}, {"input": ""}, {"candidates": []},
        {"kind": "intent", "character": None, "expected": "mention"}, {"alt_ok": [_SENTINEL]},
    ])
    def test_bad_rows_are_reported_by_line_number_only(self, tmp_path, bad):
        path = self._write(tmp_path, self._base(id="s002"), self._base(**bad))
        with pytest.raises(ValueError) as caught:
            replay_set.load_synthetic(path)
        assert "2 行目" in str(caught.value)
        assert _SENTINEL not in str(caught.value)

    def test_duplicate_ids_are_rejected(self, tmp_path):
        with pytest.raises(ValueError):
            replay_set.load_synthetic(self._write(tmp_path, self._base(), self._base()))

    def test_local_rows_load(self):
        """手元に置いた合成の行（measure_sets/、git の管理外）が、読み込みの形に合っている。"""
        if not replay_set.default_synthetic_path().is_file():
            pytest.skip("合成の行が手元に無い（git の管理外なので、clone しただけでは無い）")
        assert len(replay_set.load_synthetic()) > 0


class TestJudge:
    @pytest.mark.parametrize(("row", "raw", "key"), [
        ({"kind": "approval", "input": "x", "candidates": ["chisame"]}, "granted:chisame", "granted:chisame"),
        ({"kind": "approval", "input": "x", "candidates": ["chisame"]}, "denied:chisame", "denied:chisame"),
        ({"kind": "approval", "input": "x", "candidates": ["chisame"]}, "none", "none"),
        ({"kind": "approval", "input": "x", "candidates": ["chisame"]}, None, "none"),
        ({"kind": "intent", "input": "x", "character": "mimi"}, "mention", "mention"),
        ({"kind": "intent", "input": "x", "character": "mimi"}, "zzz", "unknown"),
        ({"kind": "interjection", "input": "x"}, "sakura", "sakura"),
        ({"kind": "interjection", "input": "x"}, "none", "unknown"),
        ({"kind": "route", "input": "x", "candidates": ["mimi", "chisame"]}, "chisame", "chisame"),
        ({"kind": "route", "input": "x", "candidates": ["mimi", "chisame"]}, "none", "none"),
        ({"kind": "route", "input": "x", "candidates": ["mimi", "chisame"]}, "sakura", "unknown"),
    ])
    def test_raw_answers_are_read_by_the_real_functions(self, row, raw, key):
        assert replay_set.interpret(row, raw) == key

    def test_scripted_router_is_restored(self):
        original = router._call_router_llm
        with pytest.raises(ZeroDivisionError), replay_set.scripted_router(lambda *_: "none"):
            raise ZeroDivisionError
        assert router._call_router_llm is original
