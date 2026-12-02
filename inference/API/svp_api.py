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
    pitch_delta = {"mode": "linear", "points": _pitch_curve(valid_notes, rmvpe_result, tempo)}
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
                        "dF0Vbr": 1.0,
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
