"""Lightweight LRC parsing and time-windowed context builder for Qwen3-ASR.

Feeding an entire song's lyrics into Qwen3-ASR's ``context`` prompt causes the
1.7B decoder to continue reciting later un-sung lines. When timed LRC lyrics
are opted into, this module selects only the lyric line(s) overlapping each
audio chunk's ``[start_sec - pad_before, end_sec + pad_after]`` window and
skips silent/near-silent chunks to prevent recitation hallucinations.
"""
from __future__ import annotations

import re
from typing import Iterable, Sequence

# Matches standard LRC timestamps like [01:23.45], [01:23.456], [01:23].
_LRC_TIME_RE = re.compile(r"\[(\d{1,2}):(\d{2})(?:[.:](\d{1,3}))?\]")
# Matches metadata tags like [ti:...], [ar:...], [al:...], [by:...], [offset:...].
_LRC_META_RE = re.compile(r"^\s*\[[a-zA-Z]+:[^\]]*\]\s*$")


def has_lrc_timestamps(text: str | None) -> bool:
    """Return True when ``text`` contains at least one LRC timestamp tag."""
    return bool(text and _LRC_TIME_RE.search(text))


def _parse_timestamp_seconds(minutes: str, seconds: str, frac: str | None) -> float:
    base = int(minutes) * 60.0 + int(seconds)
    if not frac:
        return base
    return base + int(frac) / (10.0 ** len(frac))


def parse_lrc_lines(text: str | None) -> list[tuple[float, str]]:
    """Parse LRC lyrics into sorted ``(time_seconds, lyric_text)`` pairs.

    Supports multiple timestamps on the same line (e.g. ``[00:10.00][01:20.00]word``)
    and skips metadata lines and empty lines.
    """
    if not text:
        return []
    entries: list[tuple[float, str]] = []
    for raw_line in str(text).splitlines():
        if _LRC_META_RE.match(raw_line):
            continue
        matches = list(_LRC_TIME_RE.finditer(raw_line))
        if not matches:
            continue
        lyric = _LRC_TIME_RE.sub("", raw_line).strip()
        if not lyric:
            continue
        for match in matches:
            ts = _parse_timestamp_seconds(match.group(1), match.group(2), match.group(3))
            entries.append((ts, lyric))
    entries.sort(key=lambda item: item[0])
    return entries


def strip_lrc_timestamps(text: str | None) -> str:
    """Remove LRC timestamp tags and metadata lines for plain lyric matching."""
    if not text:
        return ""
    lines: list[str] = []
    for raw_line in str(text).splitlines():
        if _LRC_META_RE.match(raw_line):
            continue
        cleaned = _LRC_TIME_RE.sub("", raw_line).strip()
        if cleaned:
            lines.append(cleaned)
    return "\n".join(lines)


def build_chunk_context(
    lrc_lines: Sequence[tuple[float, str]],
    start_sec: float,
    end_sec: float,
    *,
    pad_before: float = 1.0,
    pad_after: float = 0.0,
    max_chars: int = 200,
) -> str:
    """Return LRC lines overlapping ``[start_sec - pad_before, end_sec + pad_after]``.

    ``pad_after`` defaults to ``0.0`` because LRC timestamps mark line starts;
    including an upcoming un-sung line triggers forward continuation
    hallucinations in Qwen3-ASR.
    """
    if not lrc_lines:
        return ""
    lo = float(start_sec) - float(pad_before)
    hi = float(end_sec) + float(pad_after)

    selected: list[str] = []
    total_chars = 0
    for ts, lyric in lrc_lines:
        if lo <= float(ts) <= hi:
            if max_chars > 0:
                if total_chars > 0 and total_chars + len(lyric) > max_chars:
                    break
                if total_chars == 0 and len(lyric) > max_chars:
                    selected.append(lyric[:max_chars])
                    break
            selected.append(lyric)
            total_chars += len(lyric) + 1
    return "\n".join(selected)


def _waveform_rms(waveform) -> float | None:
    """Compute float RMS amplitude in [0, 1+] for a chunk waveform, or None."""
    if waveform is None:
        return None
    try:
        import numpy as np

        arr = np.asarray(waveform)
        if arr.size == 0:
            return 0.0
        if np.issubdtype(arr.dtype, np.integer):
            max_val = float(np.iinfo(arr.dtype).max)
            arr_f = arr.astype(np.float64) / max_val
        else:
            arr_f = arr.astype(np.float64)
        return float(np.sqrt(np.mean(arr_f * arr_f)))
    except Exception:
        return None


def build_chunk_prompts_for_chunks(
    chunks: Iterable[dict],
    lrc_lines: Sequence[tuple[float, str]],
    sr: int,
    *,
    base_prompt: str = "",
    pad_before: float = 1.0,
    pad_after: float = 0.0,
    min_rms: float = 1e-3,
    max_chars: int = 200,
) -> list[str]:
    """Build one prompt string per chunk from timed LRC lines.

    Chunks whose waveform RMS is strictly below ``min_rms`` (~-60 dBFS by
    default) skip LRC injection and fall back to ``base_prompt`` because
    Qwen3-ASR recites injected context verbatim on silent/near-silent audio.
    Pass ``min_rms=0.0`` to disable this gate.
    """
    prompts: list[str] = []
    for chunk in chunks:
        offset = float(chunk.get("offset", 0.0) or 0.0)
        waveform = chunk.get("waveform")
        if waveform is not None and sr and sr > 0:
            duration = len(waveform) / float(sr)
        else:
            duration = float(chunk.get("duration", 0.0) or 0.0)
        if min_rms > 0.0:
            rms = _waveform_rms(waveform)
            if rms is not None and rms < float(min_rms):
                prompts.append(base_prompt)
                continue
        window_lyrics = build_chunk_context(
            lrc_lines,
            offset,
            offset + max(duration, 0.0),
            pad_before=pad_before,
            pad_after=pad_after,
            max_chars=max_chars,
        )
        if window_lyrics and base_prompt:
            prompts.append(f"{base_prompt.strip()}\n{window_lyrics}")
        elif window_lyrics:
            prompts.append(window_lyrics)
        else:
            prompts.append(base_prompt)
    return prompts
