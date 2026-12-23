"""TextGrid export for TiFA predictions.

Mirrors HubertFA's Exporter.save_textgrids (same textgrid package, same
words/phones tier layout and {output_key}_{idx:03d} file naming) so the
chunks/textgrid debug outputs stay identical across aligners.
"""
from __future__ import annotations

import logging
import pathlib
import re

import textgrid as tg_lib

logger = logging.getLogger(__name__)


def _chunk_index(stem) -> int:
    """Numeric chunk index from a ``chunk_N`` stem (or an int passed directly)."""
    if isinstance(stem, int):
        return stem
    m = re.search(r"(\d+)\s*$", str(stem))
    return int(m.group(1)) if m else 0


def _chunk_sample_count(chunk: dict) -> int:
    """Samples in a chunk, including layouts whose audio was stripped."""
    stored = chunk.get("num_samples")
    if stored is not None:
        return int(stored)
    waveform = chunk.get("waveform")
    if waveform is None:
        raise ValueError("chunk carries neither audio nor a stored sample count")
    return len(waveform)


def save_textgrids(
    predictions,
    output_dir: pathlib.Path,
    output_key: str,
    chunks: list | None = None,
    cancel_checker=None,
) -> None:
    """Write one TextGrid per prediction as {output_key}_{idx:03d}.TextGrid.

    ``predictions`` is the ``{stem: (wav_path, wav_length, WordList)}`` mapping
    produced by run_tifa_fa. The output index is the chunk's own numeric suffix
    (``chunk_10`` -> 010), NOT the position in the mapping: pred_dict is built
    in rglob order and iteration position would misname every chunk past
    chunk_9, so a TextGrid would land next to the wrong {output_key}_NNN.wav.
    A plain list is still accepted (index = position) for legacy callers.
    """
    items = predictions.items() if hasattr(predictions, "items") else enumerate(predictions)
    count = 0
    for stem, (wav_path, wav_length, words) in items:
        if cancel_checker and cancel_checker():
            raise InterruptedError("Task was cancelled")
        tg = tg_lib.TextGrid(minTime=0, maxTime=wav_length)
        word_tier = tg_lib.IntervalTier(name="words", minTime=0.0, maxTime=wav_length)
        phone_tier = tg_lib.IntervalTier(name="phones", minTime=0.0, maxTime=wav_length)

        for word in words:
            word_tier.add(minTime=word.start, maxTime=word.end, mark=word.text)
            for phoneme in word.phonemes:
                phone_tier.add(minTime=max(0, phoneme.start), maxTime=phoneme.end, mark=phoneme.text)

        tg.append(word_tier)
        tg.append(phone_tier)

        new_stem = f"{output_key}_{_chunk_index(stem):03d}"
        target = output_dir / f"{new_stem}.TextGrid"
        target.parent.mkdir(parents=True, exist_ok=True)
        tg.write(str(target))
        count += 1
    logger.info(f"[TiFA] Saved {count} TextGrid file(s) to {output_dir}")


def save_full_song_textgrid(
    predictions,
    chunks: list,
    total_duration: float,
    output_path: pathlib.Path,
    cancel_checker=None,
    sample_rate: int = 44100,
) -> None:
    """Restore chunk-relative TiFA intervals to one original-song TextGrid.

    Slicer offsets are measured on the loaded full waveform. Gaps removed by
    slicing remain empty intervals on both tiers. A merged chunk keeps any
    internal silence in its waveform, so its local TiFA times need only the
    chunk's original offset.
    """
    by_chunk = {}
    for stem, (_wav_path, _duration, words) in predictions.items():
        by_chunk[_chunk_index(stem)] = words

    word_intervals = []
    phone_intervals = []
    for chunk_index, chunk in enumerate(chunks):
        if cancel_checker and cancel_checker():
            raise InterruptedError("Task was cancelled")
        words = by_chunk.get(chunk_index)
        if words is None:
            continue
        offset = float(chunk["offset"])
        duration = _chunk_sample_count(chunk) / sample_rate
        chunk_end = min(float(total_duration), offset + duration)
        for word in words:
            start = max(offset, offset + float(word.start))
            end = min(chunk_end, offset + float(word.end))
            if end > start:
                word_intervals.append((start, end, str(word.text)))
            for phoneme in word.phonemes:
                phone_start = max(offset, offset + float(phoneme.start))
                phone_end = min(chunk_end, offset + float(phoneme.end))
                if phone_end > phone_start:
                    phone_intervals.append((phone_start, phone_end, str(phoneme.text)))

    def populate(tier, intervals):
        ordered = sorted(intervals, key=lambda item: (item[0], item[1], item[2]))
        cursor = 0.0
        for start, end, label in ordered:
            start = max(cursor, min(float(total_duration), start))
            end = min(float(total_duration), end)
            if start > cursor:
                tier.add(cursor, start, "")
            if end > start:
                tier.add(start, end, label)
                cursor = end
        if cursor < total_duration:
            tier.add(cursor, total_duration, "")

    grid = tg_lib.TextGrid(minTime=0.0, maxTime=float(total_duration))
    word_tier = tg_lib.IntervalTier(name="words", minTime=0.0, maxTime=float(total_duration))
    phone_tier = tg_lib.IntervalTier(name="phones", minTime=0.0, maxTime=float(total_duration))
    populate(word_tier, word_intervals)
    populate(phone_tier, phone_intervals)
    grid.append(word_tier)
    grid.append(phone_tier)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    grid.write(str(output_path))
    logger.info(
        f"[TiFA] Saved full-song TextGrid with {len(word_intervals)} word and "
        f"{len(phone_intervals)} phone intervals to {output_path}"
    )
