from __future__ import annotations

import json
import logging
import math
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from inference.API.rmvpe_api import RmvpeResult
from inference.API.ustx_api import _PitchPoint, _append_smoothed_points, _to_ticks

logger = logging.getLogger(__name__)

_SVP_BLICK_PER_QUARTER = 705_600_000
_SVP_TICK_RATE = 1_470_000
_SVP_PITCH_RANGE = 1200
_SVP_BASE_TRANSITION_MAX_GAP = 0.01
_SVP_TRANSITION_HALF_WIDTH_FLOOR = 1 / 256
_SVP_TRANSITION_EDGE_RESIDUAL_CENTS = 1.0
_LANGUAGE_PRESETS = {
    "zh": ("mandarin", "xsampa"),
    "ja": ("japanese", "romaji"),
    "en": ("english", "arpabet"),
    "yue": ("cantonese", "xsampa"),
}


def _uuid() -> str:
    return str(uuid.uuid4())


def _position(seconds: float, tempo: float) -> int:
    return _to_ticks(seconds, tempo) * _SVP_TICK_RATE


def _to_blick(seconds: float, tempo: float) -> int:
    return int(round(float(seconds) * _SVP_BLICK_PER_QUARTER * float(tempo) / 60.0))


def _rdp_simplify_points(
    ordered: list[tuple[int, float]],
    tolerance: float,
    pinned_blicks: set[int] | None = None,
) -> list[tuple[int, float]]:
    """Iterative Ramer-Douglas-Peucker simplification keeping pinned anchors."""
    if tolerance <= 0.0 or len(ordered) <= 2:
        return ordered

    keep = [False] * len(ordered)
    keep[0] = True
    keep[-1] = True
    if pinned_blicks:
        for idx, (blick, _) in enumerate(ordered):
            if blick in pinned_blicks:
                keep[idx] = True

    kept_indices = [idx for idx, flag in enumerate(keep) if flag]
    stack = [(kept_indices[k], kept_indices[k + 1]) for k in range(len(kept_indices) - 1)]

    while stack:
        lo, hi = stack.pop()
        if hi - lo <= 1:
            continue
        x0, y0 = float(ordered[lo][0]), float(ordered[lo][1])
        x1, y1 = float(ordered[hi][0]), float(ordered[hi][1])
        dx = x1 - x0

        max_err = -1.0
        max_idx = lo
        for i in range(lo + 1, hi):
            xi, yi = float(ordered[i][0]), float(ordered[i][1])
            interp = y0 if dx <= 0.0 else y0 + (y1 - y0) * ((xi - x0) / dx)
            err = abs(yi - interp)
            if err > max_err:
                max_err = err
                max_idx = i

        if max_err > tolerance:
            keep[max_idx] = True
            stack.append((lo, max_idx))
            stack.append((max_idx, hi))

    return [pt for pt, k in zip(ordered, keep) if k]


def _build_loudness_curve(
    notes: list[Any],
    waveform: np.ndarray,
    sr: int,
    tempo: float,
    *,
    step_seconds: float = 0.01,
    scale: float = 0.6,
    min_db: float = -12.0,
    max_db: float = 4.0,
    simplify_tolerance_db: float = 0.5,
) -> list[float]:
    """Build a Synthesizer V ``loudness`` curve (dB) from the dry vocal RMS envelope.

    Normalizes 0 dB to the 75th percentile of active in-note frames, applies a
    mild compression ``scale`` so Synthesizer V's built-in dynamics are not
    over-amplified, anchors long rests at 0 dB to protect consonant attacks,
    and simplifies redundant frames with RDP.
    """
    y = np.asarray(waveform, dtype=np.float32)
    if y.ndim > 1:
        y = np.mean(y, axis=0) if y.shape[0] <= y.shape[1] else np.mean(y, axis=1)
    if y.size == 0 or not sr or sr <= 0 or not notes:
        return []

    step = max(float(step_seconds), 1e-4)
    hop = max(1, int(round(sr * step)))
    win = max(hop, int(round(sr * 0.025)))
    sq = y.astype(np.float64) ** 2
    kernel = np.ones(win, dtype=np.float64) / float(win)
    power = np.convolve(sq, kernel, mode="same")[::hop]
    rms = np.sqrt(np.maximum(power, 1e-12))
    db = 20.0 * np.log10(rms)

    if db.size >= 5:
        sk = np.array([1.0, 2.0, 3.0, 2.0, 1.0], dtype=np.float64) / 9.0
        db = np.convolve(db, sk, mode="same")

    times = np.arange(db.size, dtype=np.float64) * (hop / float(sr))
    onsets = np.asarray([float(n.onset) for n in notes], dtype=np.float64)
    idx = np.searchsorted(onsets, times, side="right") - 1

    in_note = np.zeros(db.size, dtype=bool)
    for i, nidx in enumerate(idx):
        if 0 <= nidx < len(notes):
            note = notes[nidx]
            if float(note.onset) <= times[i] < float(note.offset):
                in_note[i] = True

    active_db = db[in_note & (db > -45.0)]
    if active_db.size == 0:
        return []
    ref_db = float(np.percentile(active_db, 75))
    rel_db = np.clip((db - ref_db) * float(scale), float(min_db), float(max_db))

    points: dict[int, float] = {}
    pinned_blicks: set[int] = set()
    for i in range(db.size):
        if in_note[i]:
            points[_to_blick(float(times[i]), tempo)] = float(rel_db[i])

    def add_zero(seconds: float) -> None:
        blick = _to_blick(seconds, tempo)
        if blick not in points:
            points[blick] = 0.0
        pinned_blicks.add(blick)

    first_onset = float(notes[0].onset)
    if first_onset >= 0.10:
        add_zero(0.0)
        add_zero(max(0.0, first_onset - 0.04))
    for i in range(len(notes) - 1):
        gap_start = float(notes[i].offset)
        gap_end = float(notes[i + 1].onset)
        gap = gap_end - gap_start
        if gap < 0.08:
            continue
        margin = min(0.04, gap * 0.25)
        add_zero(gap_start + margin)
        add_zero(gap_end - margin)
    add_zero(float(notes[-1].offset) + 0.06)

    ordered = sorted(points.items())
    if simplify_tolerance_db > 0.0 and len(ordered) > 2:
        ordered = _rdp_simplify_points(
            ordered,
            float(simplify_tolerance_db),
            pinned_blicks=pinned_blicks,
        )
    return [item for blick, val in ordered for item in (int(blick), round(float(val), 3))]


def _svp_pitch_transitions(notes: list[Any], tempo: float) -> list[dict[str, float]]:
    tick_rate = tempo * 8.0
    transitions = []
    for left, right in zip(notes, notes[1:]):
        left_end = _to_ticks(left.offset, tempo) / tick_rate
        right_start = _to_ticks(right.onset, tempo) / tick_rate
        gap = right_start - left_end
        if round(left.pitch) == round(right.pitch) or gap > _SVP_BASE_TRANSITION_MAX_GAP:
            continue

        left_pitch = int(np.clip(round(left.pitch), 0, 127))
        right_pitch = int(np.clip(round(right.pitch), 0, 127))
        pitch_change_cents = (right_pitch - left_pitch) * 100
        center = (left_end + right_start) / 2
        half_width = _SVP_TRANSITION_HALF_WIDTH_FLOOR
        slope = 3.0 / (half_width * 2)
        margin = math.log(
            max(abs(pitch_change_cents) / _SVP_TRANSITION_EDGE_RESIDUAL_CENTS - 1.0, 1.0)
        ) / slope
        transitions.append(
            {
                "start": center - margin,
                "end": center + margin,
                "center": center,
                "slope": slope,
                "left_pitch_cents": left_pitch * 100,
                "pitch_change_cents": pitch_change_cents,
            }
        )
    return transitions


def _svp_baseline_pitch_cents(
    time_seconds: float,
    note_pitch: int,
    transitions: list[dict[str, float]],
) -> float:
    active = [
        transition
        for transition in transitions
        if transition["start"] <= time_seconds < transition["end"]
    ]
    if not active:
        return note_pitch * 100.0

    def transition_value(transition: dict[str, float], time: float) -> float:
        argument = transition["slope"] * (time - transition["center"])
        if argument >= 10.0:
            return transition["left_pitch_cents"] + transition["pitch_change_cents"]
        if argument <= -10.0:
            return transition["left_pitch_cents"]
        return transition["left_pitch_cents"] + transition["pitch_change_cents"] / (
            1.0 + math.exp(-argument)
        )

    def transition_slope(transition: dict[str, float], time: float) -> float:
        argument = transition["slope"] * (time - transition["center"])
        if argument >= 10.0 or argument <= -10.0:
            return 0.0
        exponential = math.exp(-argument)
        return (
            transition["pitch_change_cents"]
            * transition["slope"]
            * exponential
            / (1.0 + exponential) ** 2
        )

    first = active[0]
    last = active[-1]
    if first is last:
        return transition_value(first, time_seconds)

    width = first["end"] - last["start"]
    bottom = transition_value(first, last["start"])
    top = transition_value(last, first["end"])
    left_slope = transition_slope(first, last["start"])
    right_slope = transition_slope(last, first["end"])
    offset = time_seconds - last["start"]
    a = (2 * (bottom - top) + (left_slope + right_slope) * width) / width**3
    b = (3 * (top - bottom) - 2 * left_slope * width - right_slope * width) / width**2
    return a * offset**3 + b * offset**2 + left_slope * offset + bottom


def _pitch_curve(notes: list[Any], result: RmvpeResult | None, tempo: float) -> list[int]:
    if (
        result is None
        or result.midi_pitch.size == 0
        or not notes
        or not math.isfinite(result.time_step_seconds)
        or result.time_step_seconds <= 0
    ):
        return []

    points_by_position: dict[int, int] = {}
    sorted_notes = sorted(notes, key=lambda note: note.onset)
    transitions = _svp_pitch_transitions(sorted_notes, tempo)
    seconds_per_tick = 1 / (tempo * 8.0)
    segments: list[list[_PitchPoint]] = []
    pending: list[_PitchPoint] = []
    max_fill_gap_seconds = 12 * 5 / (tempo * 8.0)
    note_index = 0
    previous_time: float | None = None
    previous_note_index: int | None = None
    for frame_index, pitch_value in enumerate(result.midi_pitch):
        time_seconds = frame_index * result.time_step_seconds
        while note_index + 1 < len(sorted_notes) and sorted_notes[note_index].offset <= time_seconds:
            note_index += 1
        if note_index >= len(sorted_notes):
            break
        note = sorted_notes[note_index]
        if not (note.onset <= time_seconds < note.offset):
            continue
        if result.voiced_mask is not None and (
            frame_index >= result.voiced_mask.size or not bool(result.voiced_mask[frame_index])
        ):
            continue

        midi_pitch = float(pitch_value)
        if not np.isfinite(midi_pitch):
            continue

        duration = note.offset - note.onset
        offset = time_seconds - note.onset
        edge_trim = min(0.025, duration * 0.15)
        if duration > edge_trim * 2 and (offset < edge_trim or duration - offset <= edge_trim):
            continue

        tick = _to_ticks(time_seconds, tempo)
        if pending and previous_time is not None and previous_note_index is not None:
            note_gap = max(0.0, note.onset - sorted_notes[previous_note_index].offset)
            if time_seconds - previous_time > max_fill_gap_seconds or (
                note_index != previous_note_index and note_gap > max_fill_gap_seconds
            ):
                segments.append(pending)
                pending = []
        base_pitch = int(np.clip(round(note.pitch), 0, 127))
        baseline_cents = _svp_baseline_pitch_cents(
            tick * seconds_per_tick,
            base_pitch,
            transitions,
        )
        cents = int(
            round(
                np.clip(
                    midi_pitch * 100 - baseline_cents,
                    -_SVP_PITCH_RANGE,
                    _SVP_PITCH_RANGE,
                )
            )
        )
        if pending and pending[-1].x == tick:
            pending[-1] = _PitchPoint(x=tick, y=cents)
        else:
            pending.append(_PitchPoint(x=tick, y=cents))
        previous_time = time_seconds
        previous_note_index = note_index

    if pending:
        segments.append(pending)

    for segment in segments:
        smoothed_x: list[int] = []
        smoothed_y: list[int] = []
        _append_smoothed_points(smoothed_x, smoothed_y, segment)
        if not smoothed_x:
            continue
        points_by_position[max(0, smoothed_x[0] - 5) * _SVP_TICK_RATE] = 0
        for tick, cents in zip(smoothed_x, smoothed_y):
            points_by_position[tick * _SVP_TICK_RATE] = cents
        points_by_position[(smoothed_x[-1] + 5) * _SVP_TICK_RATE] = 0

    return [
        item
        for position, value in sorted(points_by_position.items())
        for item in (position, value)
    ]


def _empty_curve() -> dict[str, Any]:
    return {"mode": "linear", "points": []}


def save_svp(
    notes: list[Any],
    filepath: Path,
    tempo: float = 120.0,
    language: str = "zh",
    rmvpe_result: RmvpeResult | None = None,
    waveform: np.ndarray | None = None,
    sr: int | None = None,
    transfer_loudness: bool = True,
) -> None:
    """Write a Synthesizer V Studio 1.9-compatible project file."""
    filepath = Path(filepath)
    if not math.isfinite(tempo) or tempo <= 0:
        raise ValueError("tempo must be a positive finite number")

    valid_notes = []
    skipped = 0
    for note in notes:
        onset = getattr(note, "onset", math.nan)
        offset = getattr(note, "offset", math.nan)
        pitch = getattr(note, "pitch", math.nan)
        if not all(np.isfinite(value) for value in (onset, offset, pitch)) or offset <= onset:
            skipped += 1
            continue
        valid_notes.append(note)
    valid_notes.sort(key=lambda note: note.onset)
    if skipped:
        logger.warning("[SVP] Skipped %s invalid note(s) during export.", skipped)

    preset = _LANGUAGE_PRESETS.get((language or "zh").strip().lower(), _LANGUAGE_PRESETS["zh"])
    group_id = _uuid()
    pitch_points = _pitch_curve(valid_notes, rmvpe_result, tempo)
    pitch_delta = {"mode": "linear", "points": pitch_points}
    loudness_points: list[float] = []
    if transfer_loudness and pitch_points and waveform is not None and sr is not None and sr > 0:
        loudness_points = _build_loudness_curve(valid_notes, waveform, int(sr), float(tempo))
    svp_notes = []
    for note in valid_notes:
        onset = _position(note.onset, tempo)
        end = _position(note.offset, tempo)
        svp_notes.append(
            {
                "onset": onset,
                "duration": max(1, end - onset),
                "lyrics": (getattr(note, "lyric", "") or "a").strip() or "a",
                "phonemes": "",
                "pitch": int(np.clip(round(note.pitch), 0, 127)),
                "attributes": {},
                "musicalType": "singing",
                "uuid": _uuid(),
            }
        )

    empty_curve_fields = {
        key: _empty_curve()
        for key in (
            "breathiness",
            "gender",
            "loudness",
            "tension",
            "vibratoEnv",
            "voicing",
            "toneShift",
            "mouthOpening",
        )
    }
    parameters = {**empty_curve_fields, "pitchDelta": pitch_delta}
    if loudness_points:
        parameters["loudness"] = {"mode": "linear", "points": loudness_points}
    project = {
        "library": [],
        "renderConfig": {
            "aspirationFormat": "noAspiration",
            "bitDepth": 16,
            "destination": "./",
            "filename": filepath.stem,
            "numChannels": 1,
            "sampleRate": 44100,
            "exportMixDown": True,
            "exportPitch": False,
            "bypassPan": False,
            "bypassGain": False,
            "bypassEffects": False,
        },
        "instantModeEnabled": False,
        "time": {
            "meter": [{"index": 0, "denominator": 4, "numerator": 4}],
            "tempo": [{"bpm": float(tempo), "position": 0}],
        },
        "tracks": [
            {
                "dispColor": "ff7db235",
                "dispOrder": 0,
                "groups": [],
                "mainGroup": {
                    "name": "main",
                    "notes": svp_notes,
                    "parameters": parameters,
                    "uuid": group_id,
                    "vocalModes": {},
                    "pitchControls": [],
                },
                "mainRef": {
                    "mute": False,
                    "blickAbsoluteBegin": 0,
                    "blickAbsoluteEnd": -1,
                    "blickOffset": 0,
                    "pitchOffset": 0,
                    "database": {
                        "name": "",
                        "language": preset[0],
                        "phoneset": preset[1],
                        "backendType": "",
                    },
                    "dictionary": "",
                    "uuid": _uuid(),
                    "voice": {
                        "tF0Left": 0.0,
                        "tF0Right": 0.0,
                        "dF0Left": 0.0,
                        "dF0Right": 0.0,
                        "tF0VbrStart": 0.25,
                        "tF0VbrLeft": 0.2,
                        "tF0VbrRight": 0.2,
                        "dF0Vbr": 0.0 if pitch_points else 1.0,
                        "fF0Vbr": 5.5,
                        "vocalModeInherited": True,
                        "vocalModePreset": "",
                    },
                    "groupID": group_id,
                    "isInstrumental": False,
                    "systemPitchDelta": _empty_curve(),
                },
                "mixer": {
                    "pan": 0.0,
                    "mute": False,
                    "solo": False,
                    "display": True,
                    "gainDecibel": 0.0,
                },
                "name": "Track 1",
                "renderEnabled": True,
            }
        ],
        "version": 100,
        "uuid": _uuid(),
    }

    filepath.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(project, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    filepath.write_bytes(data + b"\0")
    logger.info("Saved SVP file: %s", filepath)
