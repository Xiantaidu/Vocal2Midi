import json

import numpy as np

from inference.API.rmvpe_api import RmvpeResult
from inference.API.svp_api import save_svp
from inference.io.note_io import NoteInfo


def _load_svp(path):
    return json.loads(path.read_bytes().removesuffix(b"\0").decode("utf-8"))


def test_svp_export_writes_project_notes_and_skips_invalid(tmp_path):
    path = tmp_path / "notes.svp"
    save_svp(
        [
            NoteInfo(0.0, 0.5, 60.4, "la"),
            NoteInfo(0.6, 0.4, 60, "bad"),
            NoteInfo(1.0, 2.0, float("nan"), "bad"),
        ],
        path,
        tempo=120,
        language="ja",
    )

    assert path.read_bytes().endswith(b"\0")
    project = _load_svp(path)
    track = project["tracks"][0]
    notes = track["mainGroup"]["notes"]
    assert project["version"] == 100
    assert project["time"]["tempo"] == [{"bpm": 120.0, "position": 0}]
    assert len(notes) == 1
    assert notes[0]["onset"] == 0
    assert notes[0]["duration"] == 705_600_000
    assert notes[0]["pitch"] == 60
    assert notes[0]["lyrics"] == "la"
    assert track["mainRef"]["database"]["language"] == "japanese"
    assert track["mainGroup"]["parameters"]["pitchDelta"]["points"] == []


def test_svp_export_writes_rmvpe_pitch_delta_and_ignores_unvoiced_frames(tmp_path):
    path = tmp_path / "pitch.svp"
    voiced_mask = np.ones(100, dtype=bool)
    voiced_mask[40:60] = False
    result = RmvpeResult(
        time_step_seconds=0.01,
        midi_pitch=np.full(100, 61.25, dtype=np.float32),
        voiced_mask=voiced_mask,
    )
    save_svp([NoteInfo(0, 1, 60, "a")], path, tempo=120, rmvpe_result=result)

    project = _load_svp(path)
    curve = project["tracks"][0]["mainGroup"]["parameters"]["pitchDelta"]
    curve_points = list(zip(curve["points"][::2], curve["points"][1::2]))
    assert curve_points
    assert any(abs(value - 125) < 1e-6 for _position, value in curve_points)
    unvoiced_start = round(0.4 * 120 * 8) * 1_470_000
    unvoiced_end = round(0.6 * 120 * 8) * 1_470_000
    assert not any(
        unvoiced_start <= position < unvoiced_end and value != 0
        for position, value in curve_points
    )
    assert curve_points[-1][1] == 0


def test_svp_pitch_delta_uses_cents_and_default_transition_baseline():
    from inference.API.svp_api import _svp_baseline_pitch_cents, _svp_pitch_transitions

    notes = [NoteInfo(0.0, 0.5, 60, "a"), NoteInfo(0.5, 1.0, 62, "a")]
    transitions = _svp_pitch_transitions(notes, tempo=120)

    assert _svp_baseline_pitch_cents(0.5, 62, transitions) == 6100


def test_svp_pitch_delta_does_not_duplicate_default_note_transition():
    from inference.API.svp_api import (
        _pitch_curve,
        _svp_baseline_pitch_cents,
        _svp_pitch_transitions,
    )

    notes = [NoteInfo(0.0, 0.5, 60, "a"), NoteInfo(0.5, 1.0, 62, "a")]
    transitions = _svp_pitch_transitions(notes, tempo=120)
    midi_pitch = np.array(
        [
            _svp_baseline_pitch_cents(
                frame_index * 0.01,
                notes[0 if frame_index < 50 else 1].pitch,
                transitions,
            )
            / 100.0
            for frame_index in range(100)
        ],
        dtype=np.float32,
    )
    result = RmvpeResult(
        time_step_seconds=0.01,
        midi_pitch=midi_pitch,
        voiced_mask=np.ones(100, dtype=bool),
    )

    pitch_delta = _pitch_curve(notes, result, tempo=120)

    assert pitch_delta
    assert max(abs(value) for value in pitch_delta[1::2]) <= 20
