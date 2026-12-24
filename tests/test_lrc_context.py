"""Tests for opt-in time-windowed LRC context injection and guardrails."""
from __future__ import annotations

import numpy as np
import pytest

from inference.API import asr_api
from inference.pipeline import lyric_alignment
from inference.pipeline.lrc_context import (
    build_chunk_context,
    build_chunk_prompts_for_chunks,
    has_lrc_timestamps,
    parse_lrc_lines,
    strip_lrc_timestamps,
)


SAMPLE_LRC = """\
[ti:Test Song]
[ar:Singer]
[00:10.00]第一句歌词
[00:15.50]第二句歌词
[00:25.250][01:25.25]重复副歌
[00:40.00]结尾句
"""


def test_has_lrc_timestamps_distinguishes_plain_text():
    assert has_lrc_timestamps(SAMPLE_LRC) is True
    assert has_lrc_timestamps("第一句歌词\n第二句歌词") is False
    assert has_lrc_timestamps("") is False


def test_parse_lrc_lines_handles_multi_timestamps_and_skips_metadata():
    parsed = parse_lrc_lines(SAMPLE_LRC)
    assert parsed == [
        (10.0, "第一句歌词"),
        (15.5, "第二句歌词"),
        (25.25, "重复副歌"),
        (40.0, "结尾句"),
        (85.25, "重复副歌"),
    ]


def test_strip_lrc_timestamps_removes_tags_and_metadata():
    plain = strip_lrc_timestamps(SAMPLE_LRC)
    assert plain == "第一句歌词\n第二句歌词\n重复副歌\n结尾句"


def test_build_chunk_context_uses_padding_and_isolates_window():
    lines = parse_lrc_lines(SAMPLE_LRC)
    # Default pad_before=1.0 includes the line at 10.0, while pad_after=0.0
    # excludes the upcoming un-sung line at 15.5 to prevent forward recitation.
    assert build_chunk_context(lines, 11.0, 14.5) == "第一句歌词"
    assert build_chunk_context(lines, 11.0, 14.5, pad_before=1.5, pad_after=1.5) == "第一句歌词\n第二句歌词"
    assert build_chunk_context(lines, 39.0, 42.0) == "结尾句"
    assert build_chunk_context(lines, 55.0, 60.0) == ""


def test_build_chunk_context_respects_max_chars():
    lines = [(1.0, "abcdef"), (2.0, "ghijkl"), (3.0, "mnopqr")]
    assert build_chunk_context(lines, 0.0, 5.0, max_chars=10) == "abcdef"

    # Oversized first line is truncated instead of bypassing max_chars.
    long_line = [(1.0, "x" * 250), (2.0, "next")]
    assert build_chunk_context(long_line, 0.0, 5.0, max_chars=200) == "x" * 200


def test_build_chunk_prompts_skips_silent_and_near_silent_chunks():
    lines = parse_lrc_lines(SAMPLE_LRC)
    chunks = [
        {"offset": 10.0, "waveform": np.zeros(16000 * 6, dtype=np.float32)},
        {"offset": 10.0, "waveform": np.full(16000 * 6, 1e-4, dtype=np.float32)},
        {"offset": 10.0, "waveform": np.full(16000 * 6, 0.05, dtype=np.float32)},
        {"offset": 10.0, "duration": 6.0},
    ]
    prompts = build_chunk_prompts_for_chunks(chunks, lines, sr=16000, base_prompt="BASE")
    assert prompts[0] == "BASE"
    assert prompts[1] == "BASE"
    assert prompts[2] == "BASE\n第一句歌词\n第二句歌词"
    assert prompts[3] == "BASE\n第一句歌词\n第二句歌词"

    # Explicit opt-out disables the silence gate.
    unfiltered = build_chunk_prompts_for_chunks(
        [chunks[0]], lines, sr=16000, base_prompt="BASE", min_rms=0.0
    )
    assert unfiltered[0] == "BASE\n第一句歌词\n第二句歌词"


def test_batch_transcribe_asr_groups_per_chunk_prompts(tmp_path, monkeypatch):
    captured = []

    class _FakeModel:
        def transcribe(self, audio, language, context):
            captured.append((list(audio), language, context))
            return [f"ok:{p}" for p in audio]

    chunks = [
        {"waveform": np.full(1600, 0.05, dtype=np.float32)},
        {"waveform": np.full(1600, 0.05, dtype=np.float32)},
        {"waveform": np.full(1600, 0.05, dtype=np.float32)},
    ]
    res, idxs = asr_api.batch_transcribe_asr(
        chunks,
        sr=16000,
        asr_model=_FakeModel(),
        temp_dir_path=tmp_path,
        asr_batch_size=4,
        language="zh",
        asr_prompts=["P1", "P1", "P2"],
    )
    assert idxs == [0, 1, 2]
    assert len(res) == 3
    assert len(captured) == 2
    assert len(captured[0][0]) == 2 and captured[0][2] == "P1"
    assert len(captured[1][0]) == 1 and captured[1][2] == "P2"

    with pytest.raises(ValueError, match="asr_prompts length"):
        asr_api.batch_transcribe_asr(
            chunks,
            sr=16000,
            asr_model=_FakeModel(),
            temp_dir_path=tmp_path,
            asr_batch_size=4,
            language="zh",
            asr_prompts=["only-one"],
        )


def test_non_contiguous_prompts_preserve_chunk_order(tmp_path, monkeypatch):
    # In-process path: ["P1", "P2", "P1"] must stay split into 3 ordered batches.
    captured_inproc = []

    class _FakeModel:
        def transcribe(self, audio, language, context):
            captured_inproc.append((list(audio), context))
            return [f"{context}:{p.split('chunk_')[-1]}" for p in audio]

    chunks = [
        {"waveform": np.full(1600, 0.05, dtype=np.float32)} for _ in range(3)
    ]
    res, idxs = asr_api.batch_transcribe_asr(
        chunks,
        sr=16000,
        asr_model=_FakeModel(),
        temp_dir_path=tmp_path,
        asr_batch_size=4,
        language="zh",
        asr_prompts=["P1", "P2", "P1"],
    )
    assert idxs == [0, 1, 2]
    assert [c[1] for c in captured_inproc] == ["P1", "P2", "P1"]
    # zh sanitizer strips ASCII letters/punctuation, keeping digits in order.
    assert res == ["1 0", "2 1", "1 2"]

    # Subprocess session path: same ordering guarantee across worker requests.
    session = asr_api.AsrSubprocessSession(startup_timeout_sec=5, batch_timeout_sec=5)
    sent = []

    class _FakeQueue:
        def put(self, msg):
            sent.append(msg)

    def _fake_wait(*args, **kwargs):
        msg = sent[-1]
        return {
            "type": "result",
            "task_id": msg["task_id"],
            "result": [f"{msg['asr_prompt']}:{p}" for p in msg["paths"]],
        }

    session._task_queue = _FakeQueue()
    session._result_queue = object()
    session._worker = object()
    monkeypatch.setattr(session, "_ensure_worker", lambda *a, **k: None)
    monkeypatch.setattr(asr_api, "_wait_for_worker_message", _fake_wait)

    out = session.transcribe(
        ["c0.wav", "c1.wav", "c2.wav"],
        model_path="m",
        device="cpu",
        asr_lang="Chinese",
        asr_prompt="BASE",
        asr_batch_size=4,
        asr_prompts=["P1", "P2", "P1"],
    )
    assert [m["asr_prompt"] for m in sent] == ["P1", "P2", "P1"]
    assert out == ["P1:c0.wav", "P2:c1.wav", "P1:c2.wav"]


def test_run_qwen_asr_and_fa_defaults_off_and_opts_in(tmp_path, monkeypatch):
    seen = []

    def _fake_batch_transcribe(*args, **kwargs):
        seen.append(kwargs.get("asr_prompts"))
        return [], []

    def _fake_process(*args, **kwargs):
        return {}, []

    monkeypatch.setattr(lyric_alignment, "batch_transcribe_asr", _fake_batch_transcribe)
    monkeypatch.setattr(lyric_alignment, "process_asr_to_phonemes", _fake_process)

    chunks = [
        {"offset": 10.0, "waveform": np.zeros(16000 * 4, dtype=np.float32)},
        {"offset": 10.0, "waveform": np.full(16000 * 4, 0.05, dtype=np.float32)},
    ]

    # Default OFF: no prompts passed.
    lyric_alignment.run_qwen_asr_and_fa(
        chunks, 16000, tmp_path, matcher=None, asr_model_path="m", device="cpu"
    )
    assert seen[-1] is None

    # Plain non-LRC text also keeps prompts OFF.
    lyric_alignment.run_qwen_asr_and_fa(
        chunks, 16000, tmp_path, matcher=None, asr_model_path="m", device="cpu",
        lrc_context_text="没有时间戳的普通歌词",
    )
    assert seen[-1] is None

    # Explicit timed LRC opts in, with silence gate applied to chunk 0.
    lyric_alignment.run_qwen_asr_and_fa(
        chunks, 16000, tmp_path, matcher=None, asr_model_path="m", device="cpu",
        lrc_context_text=SAMPLE_LRC,
    )
    prompts = seen[-1]
    assert prompts is not None and len(prompts) == 2
    assert prompts[0] == asr_api.DEFAULT_QWEN_ASR_PROMPT
    assert prompts[1].endswith("\n第一句歌词")
