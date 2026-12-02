"""Persist sliced audio between stage-wise batch passes."""
from __future__ import annotations

import pathlib

import numpy as np


def store_chunk_audio(chunks, sample_rate: int, storage_dir: pathlib.Path, cancel_checker=None) -> None:
    """Store chunk waveforms contiguously in one float WAV per source song."""
    import soundfile as sf

    storage_dir.mkdir(parents=True, exist_ok=True)
    payload = (
        np.concatenate(
            [np.ascontiguousarray(chunk["waveform"]).reshape(-1) for chunk in chunks]
        )
        if chunks
        else np.zeros(0, dtype=np.float32)
    )
    if cancel_checker and cancel_checker():
        raise InterruptedError("Task was cancelled")
    sf.write(storage_dir / "chunk_000.wav", payload, sample_rate, subtype="FLOAT", format="WAV")


def sample_count(chunk) -> int:
    """Return a chunk's recorded sample count without restoring its audio."""
    stored = chunk.get("num_samples")
    if stored is not None:
        return int(stored)
    waveform = chunk.get("waveform")
    if waveform is None:
        raise ValueError("chunk carries neither audio nor a stored sample count")
    return int(len(waveform))


def strip_chunk_audio(chunks) -> None:
    """Keep chunk offsets and lengths while releasing decoded waveforms."""
    for chunk in chunks or []:
        waveform = chunk.get("waveform")
        if waveform is not None:
            chunk["num_samples"] = int(len(waveform))
            chunk["waveform"] = None


def read_chunk_audio(chunks, sample_rate: int, storage_dir):
    """Restore chunk waveforms as slices of one shared in-memory buffer."""
    import soundfile as sf

    storage_dir = pathlib.Path(storage_dir)
    if not chunks:
        return []
    buffer, actual_rate = sf.read(
        str(storage_dir / "chunk_000.wav"), dtype="float32", always_2d=False
    )
    if actual_rate != sample_rate:
        raise ValueError(
            f"Stored chunks use {actual_rate} Hz, expected {sample_rate} Hz"
        )
    rebuilt = []
    position = 0
    for chunk in chunks:
        count = sample_count(chunk)
        view = buffer[position : position + count]
        if len(view) != count:
            raise ValueError("Stored chunk audio is shorter than its layout")
        restored = dict(chunk)
        restored["waveform"] = view
        position += count
        rebuilt.append(restored)
    return rebuilt


def release_chunk_audio(chunks) -> None:
    """Drop waveform references after a batch stage finishes."""
    for chunk in chunks or []:
        chunk["waveform"] = None
