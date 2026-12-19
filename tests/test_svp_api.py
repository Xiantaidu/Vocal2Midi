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


def test_svp_disables_default_vibrato_only_when_pitch_curve_is_written(tmp_path):
    notes = [NoteInfo(0.0, 1.0, 60, "a")]
    auto_path = tmp_path / "auto.svp"
    save_svp(notes, auto_path, tempo=120)
    assert _load_svp(auto_path)["tracks"][0]["mainRef"]["voice"]["dF0Vbr"] == 1.0

    manual_path = tmp_path / "manual.svp"
    result = RmvpeResult(
        time_step_seconds=0.01,
        midi_pitch=np.full(100, 60.2, dtype=np.float32),
        voiced_mask=np.ones(100, dtype=bool),
    )
    save_svp(notes, manual_path, tempo=120, rmvpe_result=result)
    assert _load_svp(manual_path)["tracks"][0]["mainRef"]["voice"]["dF0Vbr"] == 0.0


def test_svp_loudness_curve_tracks_dynamics_and_can_be_disabled(tmp_path):
    sr = 16000
    t = np.arange(sr * 2, dtype=np.float32) / sr
    env = np.where(t < 1.0, 0.05, 0.5).astype(np.float32)
    waveform = env * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
    notes = [
        NoteInfo(0.0, 0.8, 60, "a"),
        NoteInfo(1.0, 1.8, 60, "b"),
    ]
    rmvpe = RmvpeResult(
        time_step_seconds=0.01,
        midi_pitch=np.full(200, 60.0, dtype=np.float32),
        voiced_mask=np.ones(200, dtype=bool),
    )

    loud_path = tmp_path / "loud.svp"
    save_svp(notes, loud_path, tempo=60, rmvpe_result=rmvpe, waveform=waveform, sr=sr)
    loud = _load_svp(loud_path)["tracks"][0]["mainGroup"]["parameters"]["loudness"]
    pts = list(zip(loud["points"][::2], loud["points"][1::2]))
    assert pts
    xs = np.array([b for b, _ in pts], dtype=np.float64)
    ys = np.array([v for _, v in pts], dtype=np.float64)
    first = float(np.interp(round(0.4 * 705_600_000), xs, ys))
    second = float(np.interp(round(1.4 * 705_600_000), xs, ys))
    assert second > first + 8.0
    assert all(-12.0 <= v <= 4.0 for _, v in pts)

    disabled_path = tmp_path / "disabled.svp"
    save_svp(
        notes,
        disabled_path,
        tempo=60,
        rmvpe_result=rmvpe,
        waveform=waveform,
        sr=sr,
        transfer_loudness=False,
    )
    assert _load_svp(disabled_path)["tracks"][0]["mainGroup"]["parameters"]["loudness"]["points"] == []
