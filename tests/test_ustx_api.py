import math

import numpy as np
import yaml

from inference.API.rmvpe_api import RmvpeResult
from inference.API.ustx_api import save_ustx
from inference.io.note_io import NoteInfo


def test_ustx_export_skips_invalid_notes_and_clamps_tone(tmp_path):
    path = tmp_path / "notes.ustx"
    notes = [
        NoteInfo(0.0, 0.5, 200.0, "a"),
        NoteInfo(0.6, 0.4, 60.0, "bad"),
        NoteInfo(0.7, 1.0, math.nan, "nan"),
    ]

    save_ustx(notes, path, tempo=120.0)

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    exported = data["voice_parts"][0]["notes"]
    assert len(exported) == 1
    assert exported[0]["tone"] == 127
    assert exported[0]["lyric"] == "a"
    assert exported[0]["phoneme_expressions"] == []
    assert exported[0]["phoneme_overrides"] == []
    assert data["resolution"] == 480
    assert data["ustx_version"] == "0.7"
    assert data["expressions"]["dyn"]["is_flag"] is False
    assert data["expressions"]["dyn"]["type"] == "Curve"
    assert data["expressions"]["pitd"]["type"] == "Curve"
    assert data["expressions"]["gen"]["flag"] == "g"
    assert data["expressions"]["bre"]["flag"] == "B"
    assert data["exp_selectors"] == ["dyn", "pitd", "clr", "eng", "vel", "vol", "atk", "dec", "gen", "bre"]
    assert data["tracks"][0]["phonemizer"] == "OpenUtau.Core.DefaultPhonemizer"
    assert data["tracks"][0]["track_expressions"] == []
    assert data["voice_parts"][0]["comment"] == ""
    assert data["wave_parts"] == []


def test_ustx_export_writes_ustx_lyric_symbols(tmp_path):
    path = tmp_path / "symbols.ustx"
    notes = [
        NoteInfo(0.0, 0.5, 60.0, "possible"),
        NoteInfo(0.5, 0.8, 60.0, "+"),
        NoteInfo(0.8, 1.1, 62.0, "-"),
        NoteInfo(1.1, 1.4, 62.0, ""),
    ]

    save_ustx(notes, path, tempo=120.0)

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    lyrics = [note["lyric"] for note in data["voice_parts"][0]["notes"]]
    assert lyrics == ["possible", "+", "+~", "a"]


def test_ustx_pitch_curve_matches_openutau_rmvpe_interpolation(tmp_path):
    path = tmp_path / "pitch.ustx"
    voiced_mask = np.ones(100, dtype=bool)
    voiced_mask[40:60] = False
    result = RmvpeResult(
        time_step_seconds=0.01,
        midi_pitch=np.full(100, 61.0, dtype=np.float32),
        voiced_mask=voiced_mask,
    )
    save_ustx([NoteInfo(0.0, 1.0, 60.4, "a")], path, tempo=120, rmvpe_result=result)

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    curve = data["voice_parts"][0]["curves"][0]
    curve_points = list(zip(curve["xs"], curve["ys"]))
    assert any(value == 100 for _tick, value in curve_points)
    assert any(384 <= tick < 576 and value == 100 for tick, value in curve_points)
