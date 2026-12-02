from pathlib import Path
import types
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from inference.io.note_io import NoteInfo
from inference.API.rmvpe_api import RmvpeResult
from inference.pipeline import auto_lyric_hybrid as pipeline
from inference.pipeline import lyric_alignment


def _patch_load_audio(monkeypatch):
    monkeypatch.setattr(
        pipeline,
        "load_audio",
        lambda *args, **kwargs: (np.zeros(4410, dtype=np.float32), 44100),
    )


def _base_kwargs(tmp_path: Path) -> dict:
    return {
        "audio_path": "input.wav",
        "output_filename": "Song.WAV",
        "game_model_dir": "game",
        "device": "cpu",
        "alignment_engine": "hfa",
        "hfa_model_dir": "hfa",
        "asr_model_path": "asr",
        "ts": [0.0],
        "language": "ja",
        "lyric_output_mode": "auto",
        "original_lyrics": "",
        "output_dir": tmp_path / "out",
        "output_formats": [],
        "slice_min_sec": 8.0,
        "slice_max_sec": 22.0,
        "slicing_method": "default",
        "tempo": 120.0,
        "quantization_step": 0,
        "pitch_format": "name",
        "round_pitch": True,
        "game_first": True,
        "quantization_mode": "simple",
        "seg_threshold": 0.2,
        "seg_radius": 0.02,
        "est_threshold": 0.2,
        "batch_size": 2,
        "asr_batch_size": 2,
    }


def _patch_common(monkeypatch):
    chunks = [{"waveform": np.zeros(1600, dtype=np.float32), "offset": 0.0}]
    _patch_load_audio(monkeypatch)
    monkeypatch.setattr(pipeline, "slice_audio", lambda *args, **kwargs: chunks)
    monkeypatch.setattr(pipeline, "free_memory", lambda: None)
    monkeypatch.setattr(pipeline, "load_game_model", lambda *args, **kwargs: MagicMock())
    return chunks


def test_ja_romaji_mode_uses_mora_asr(monkeypatch, tmp_path):
    chunks = _patch_common(monkeypatch)
    monkeypatch.setattr(pipeline, "create_lyric_matcher", lambda *args, **kwargs: None)
    monkeypatch.setattr(lyric_alignment, "_select_romaji_asr_path", lambda path: "phoneme")
    run_phoneme = MagicMock(return_value=({"chunk_0": ["a"]}, ["log"]))
    run_qwen = MagicMock(return_value=({"chunk_0": ["a"]}, ["log"]))
    monkeypatch.setattr(lyric_alignment, "run_romaji_asr", run_phoneme)
    monkeypatch.setattr(lyric_alignment, "run_qwen_asr_and_fa", run_qwen)
    monkeypatch.setattr(lyric_alignment, "load_hfa_model", lambda *args, **kwargs: MagicMock())
    monkeypatch.setattr(lyric_alignment, "run_hubert_fa", lambda *args, **kwargs: {"chunk_0": (None, None, [MagicMock()])})
    monkeypatch.setattr(lyric_alignment, "export_hfa_artifacts", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        pipeline,
        "extract_chunk_notes",
        lambda *args, **kwargs: [[NoteInfo(0.0, 0.5, 60.0, "a")]],
    )

    kwargs = _base_kwargs(tmp_path)

    pipeline.auto_lyric_hybrid_pipeline(**kwargs)

    run_phoneme.assert_called_once()
    run_qwen.assert_not_called()
    assert run_phoneme.call_args.kwargs["lyric_output_mode"] == "romaji"
    assert run_phoneme.call_args.args[0] is chunks


def test_ja_kana_mode_uses_mora_asr_and_dictionary_hfa(monkeypatch, tmp_path):
    chunks = _patch_common(monkeypatch)
    monkeypatch.setattr(pipeline, "create_lyric_matcher", lambda *args, **kwargs: None)
    monkeypatch.setattr(lyric_alignment, "_select_romaji_asr_path", lambda path: "phoneme")

    run_phoneme = MagicMock(return_value=({"chunk_0": ["a"]}, ["log"]))
    load_hfa = MagicMock(return_value=MagicMock())
    run_hfa = MagicMock(return_value={"chunk_0": (None, None, [MagicMock()])})

    monkeypatch.setattr(lyric_alignment, "run_romaji_asr", run_phoneme)
    monkeypatch.setattr(lyric_alignment, "load_hfa_model", load_hfa)
    monkeypatch.setattr(lyric_alignment, "run_hubert_fa", run_hfa)
    monkeypatch.setattr(lyric_alignment, "export_hfa_artifacts", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        pipeline,
        "extract_chunk_notes",
        lambda *args, **kwargs: [[NoteInfo(0.0, 0.5, 60.0, "a")]],
    )

    kwargs = _base_kwargs(tmp_path)
    kwargs["lyric_output_mode"] = "kana"

    pipeline.auto_lyric_hybrid_pipeline(**kwargs)

    run_phoneme.assert_called_once()
    load_hfa.assert_called_once()
    run_hfa.assert_called_once()
    assert run_hfa.call_args.kwargs.get("use_phoneme_g2p", False) is False


def test_no_lyrics_mode_skips_asr_and_hfa(monkeypatch, tmp_path):
    chunks = _patch_common(monkeypatch)
    run_qwen = MagicMock()
    run_phoneme = MagicMock()
    load_hfa = MagicMock()
    monkeypatch.setattr(lyric_alignment, "run_qwen_asr_and_fa", run_qwen)
    monkeypatch.setattr(lyric_alignment, "run_romaji_asr", run_phoneme)
    monkeypatch.setattr(lyric_alignment, "load_hfa_model", load_hfa)
    extract_only = MagicMock(return_value=[[NoteInfo(0.0, 0.5, 60.0, "")]])
    monkeypatch.setattr(pipeline, "extract_chunk_notes", extract_only)

    kwargs = _base_kwargs(tmp_path)
    kwargs["output_lyrics"] = False
    kwargs["output_formats"] = ["TXT"]
    with patch.object(pipeline, "_save_text") as save_text:
        pipeline.auto_lyric_hybrid_pipeline(**kwargs)

    run_qwen.assert_not_called()
    run_phoneme.assert_not_called()
    load_hfa.assert_not_called()
    extract_only.assert_called_once()
    assert extract_only.call_args.args[0] is chunks
    save_text.assert_called_once()
    assert (tmp_path / "out").is_dir()


def test_full_song_textgrid_mode_skips_game_and_passes_source_timeline(monkeypatch, tmp_path):
    chunks = _patch_common(monkeypatch)
    chunks[0]["offset"] = 1.25
    predictions = {"chunk_0": (tmp_path / "chunk.wav", 1.0, [MagicMock()])}
    monkeypatch.setattr(
        pipeline, "create_lyric_matcher", lambda *args, **kwargs: MagicMock()
    )
    monkeypatch.setattr(
        pipeline,
        "_run_lyric_alignment",
        lambda *args, **kwargs: types.SimpleNamespace(
            chunk_logs=[], pred_dict=predictions, aligned=True
        ),
    )
    run_game = MagicMock()
    save_full_grid = MagicMock()
    monkeypatch.setattr(pipeline, "_run_game_stage", run_game)
    monkeypatch.setattr(pipeline, "save_full_song_textgrid", save_full_grid)

    kwargs = _base_kwargs(tmp_path)
    kwargs["game_first"] = False
    kwargs["output_formats"] = ["full_textgrid"]
    pipeline.auto_lyric_hybrid_pipeline(**kwargs)

    run_game.assert_not_called()
    save_full_grid.assert_called_once()
    assert save_full_grid.call_args.args[0] is predictions
    assert save_full_grid.call_args.args[1] is chunks
    assert save_full_grid.call_args.args[2] == 0.1


def test_game_first_option_runs_game_before_alignment(monkeypatch, tmp_path):
    _patch_common(monkeypatch)
    calls = []
    chunk_notes = [[NoteInfo(0.0, 0.5, 60.0, "")]]
    outcome = types.SimpleNamespace(
        chunk_logs=[], pred_dict={}, chars_dict={}, aligned=False
    )
    monkeypatch.setattr(pipeline, "release_aligner_models", lambda: calls.append("release_aligner"))
    monkeypatch.setattr(pipeline, "release_game_models", lambda: calls.append("release_game"))
    monkeypatch.setattr(
        pipeline,
        "_run_game_stage",
        lambda *args, **kwargs: (calls.append("game") or chunk_notes),
    )
    monkeypatch.setattr(pipeline, "create_lyric_matcher", lambda *args, **kwargs: object())
    monkeypatch.setattr(pipeline, "_run_lyric_alignment", lambda *args, **kwargs: (calls.append("align") or outcome))
    monkeypatch.setattr(pipeline, "_export_outputs", lambda notes, *args, **kwargs: calls.append(("export", notes)))

    kwargs = _base_kwargs(tmp_path)
    kwargs["game_first"] = True
    pipeline.auto_lyric_hybrid_pipeline(**kwargs)

    assert calls[:4] == ["release_aligner", "game", "release_game", "align"]
    assert calls[-1] == ("export", chunk_notes[0])


def test_game_first_disabled_uses_lyric_constrained_game(monkeypatch, tmp_path):
    _patch_common(monkeypatch)
    calls = []
    outcome = types.SimpleNamespace(
        chunk_logs=[], pred_dict={"chunk_0": (None, None, [object()])},
        chars_dict={"chunk_0": []}, aligned=True,
    )
    legacy_notes = [NoteInfo(0.0, 0.5, 60.0, "la")]
    monkeypatch.setattr(pipeline, "create_lyric_matcher", lambda *args, **kwargs: object())
    monkeypatch.setattr(pipeline, "_run_lyric_alignment", lambda *args, **kwargs: outcome)
    monkeypatch.setattr(pipeline, "_run_legacy_game_stage", lambda *args, **kwargs: (calls.append("legacy_game") or legacy_notes))
    monkeypatch.setattr(pipeline, "_export_outputs", lambda notes, *args, **kwargs: calls.append(("export", notes)))

    kwargs = _base_kwargs(tmp_path)
    kwargs["game_first"] = False
    pipeline.auto_lyric_hybrid_pipeline(**kwargs)

    assert "legacy_game" in calls
    assert calls[-1] == ("export", legacy_notes)


def test_legacy_game_stage_uses_alignment_durations(monkeypatch):
    from inference.io.note_io import NoteInfo

    chunk = {"offset": 0.0, "waveform": np.zeros(22050, dtype=np.float32)}
    outcome = types.SimpleNamespace(
        pred_dict={"chunk_0": (None, None, [object()])},
        chars_dict={"chunk_0": ["la"]},
        aligned=True,
    )
    game_model = object()
    monkeypatch.setattr(pipeline, "load_game_model", lambda *args, **kwargs: game_model)
    monkeypatch.setattr(
        pipeline,
        "extract_vowel_boundaries",
        lambda *args, **kwargs: ([0.5], [1], ["la"]),
    )
    inference_calls = []

    def infer(**kwargs):
        inference_calls.append(kwargs)
        return [(np.array([0.5]), np.array([True]), np.array([60.0]))]

    monkeypatch.setattr(pipeline, "_run_game_inference_batch", infer)
    monkeypatch.setattr(
        pipeline,
        "align_notes_to_words",
        lambda *args, **kwargs: (["C4"], [0.5], [0]),
    )
    monkeypatch.setattr(pipeline, "free_memory", lambda: None)

    notes = pipeline._run_legacy_game_stage(
        [chunk],
        44100,
        types.SimpleNamespace(device="cpu", fa_language="zh"),
        outcome,
        ts=[0.0],
        game_model_dir="game",
        batch_size=1,
        seg_threshold=0.2,
        seg_radius=0.02,
        est_threshold=0.2,
        cancel_checker=None,
    )

    assert inference_calls[0]["known_durations_np"][0].tolist() == [0.5]
    assert notes == [NoteInfo(0.0, 0.5, 60.0, "la")]


def test_pitch_curve_runs_for_singing_project_exports(monkeypatch, tmp_path):
    _patch_common(monkeypatch)
    monkeypatch.setattr(
        pipeline,
        "extract_chunk_notes",
        lambda *args, **kwargs: [[NoteInfo(0.0, 0.5, 60.0, "a")]],
    )
    result = RmvpeResult(
        time_step_seconds=0.01,
        midi_pitch=np.full(50, 60.25, dtype=np.float32),
        voiced_mask=np.ones(50, dtype=bool),
    )
    transcriber = MagicMock()
    transcriber.infer.return_value = result
    constructor = MagicMock(return_value=transcriber)
    save_ustx = MagicMock()
    save_vsqx = MagicMock()
    save_svp = MagicMock()
    monkeypatch.setattr(pipeline, "RmvpeTranscriber", constructor)
    monkeypatch.setattr(pipeline, "save_ustx", save_ustx)
    monkeypatch.setattr(pipeline, "save_vsqx", save_vsqx)
    monkeypatch.setattr(pipeline, "save_svp", save_svp)

    for formats in (["ustx"], ["vsqx"], ["svp"], ["ustx", "vsqx", "svp"]):
        kwargs = _base_kwargs(tmp_path)
        kwargs.update(
            output_lyrics=False,
            output_formats=formats,
            output_pitch_curve=True,
            rmvpe_model_path="rmvpe.onnx",
        )
        pipeline.auto_lyric_hybrid_pipeline(**kwargs)

    # the transcriber is cached per (model, device) and reused across runs:
    # per-song DirectML session teardown access-violates onnxruntime on the
    # next song, so only the first run may construct it
    assert constructor.call_count == 1
    assert transcriber.infer.call_count == 4
    assert save_ustx.call_count == 2
    assert save_vsqx.call_count == 2
    assert save_svp.call_count == 2
    assert all(call.kwargs["rmvpe_result"] is result for call in save_ustx.call_args_list)
    assert all(call.kwargs["rmvpe_result"] is result for call in save_vsqx.call_args_list)
    assert all(call.kwargs["rmvpe_result"] is result for call in save_svp.call_args_list)
    pipeline._RMVPE_TRANSCRIBER_CACHE.clear()


def test_invalid_batch_sizes_fail_fast(tmp_path):
    kwargs = _base_kwargs(tmp_path)
    kwargs["batch_size"] = 0

    with pytest.raises(ValueError, match="batch_size"):
        pipeline.auto_lyric_hybrid_pipeline(**kwargs)


def test_invalid_slice_bounds_fail_fast(tmp_path):
    kwargs = _base_kwargs(tmp_path)
    kwargs["slice_min_sec"] = 12.0
    kwargs["slice_max_sec"] = 6.0

    with pytest.raises(ValueError, match="slice_min_sec"):
        pipeline.auto_lyric_hybrid_pipeline(**kwargs)


def test_empty_chunks_fail_before_models(monkeypatch, tmp_path):
    _patch_load_audio(monkeypatch)
    monkeypatch.setattr(pipeline, "slice_audio", lambda *args, **kwargs: [])
    load_game = MagicMock()
    monkeypatch.setattr(pipeline, "load_game_model", load_game)

    kwargs = _base_kwargs(tmp_path)

    with pytest.raises(RuntimeError, match="slicing stage"):
        pipeline.auto_lyric_hybrid_pipeline(**kwargs)

    load_game.assert_not_called()


def _capture_exported_notes(monkeypatch):
    """Record the notes handed to the TXT exporter."""
    exported = []
    monkeypatch.setattr(pipeline, "_save_text", lambda notes, *a, **k: exported.extend(notes))
    return exported


def _word(start, end, text, phones):
    from inference.HubertFA.tools.align_word import Phoneme, Word

    word = Word(start, end, text)
    word.phonemes = [Phoneme(s, e, t) for s, e, t in phones]
    return word


def test_empty_hfa_predictions_fall_back_to_pitch_only(monkeypatch, tmp_path):
    _patch_common(monkeypatch)
    monkeypatch.setattr(pipeline, "create_lyric_matcher", lambda *args, **kwargs: None)
    monkeypatch.setattr(lyric_alignment, "run_qwen_asr_and_fa", lambda *args, **kwargs: ({"chunk_0": ["a"]}, ["log"]))
    monkeypatch.setattr(lyric_alignment, "load_hfa_model", lambda *args, **kwargs: MagicMock())
    monkeypatch.setattr(lyric_alignment, "run_hubert_fa", lambda *args, **kwargs: {})
    extract_notes = MagicMock(return_value=[[NoteInfo(0.0, 0.5, 60.0, "")]])
    monkeypatch.setattr(pipeline, "extract_chunk_notes", extract_notes)
    exported = _capture_exported_notes(monkeypatch)

    kwargs = _base_kwargs(tmp_path)
    kwargs["language"] = "zh"
    kwargs["lyric_output_mode"] = "hanzi"
    kwargs["output_formats"] = ["txt"]

    pipeline.auto_lyric_hybrid_pipeline(**kwargs)

    extract_notes.assert_called_once()
    assert [(n.onset, n.lyric) for n in exported] == [(0.0, "")]


def test_empty_asr_results_fall_back_to_pitch_only(monkeypatch, tmp_path):
    _patch_common(monkeypatch)
    monkeypatch.setattr(pipeline, "create_lyric_matcher", lambda *args, **kwargs: None)
    monkeypatch.setattr(lyric_alignment, "run_qwen_asr_and_fa", lambda *args, **kwargs: ({}, ["empty log"]))
    load_hfa = MagicMock()
    extract_only = MagicMock(return_value=[[NoteInfo(0.0, 0.5, 60.0, "")]])
    monkeypatch.setattr(lyric_alignment, "load_hfa_model", load_hfa)
    monkeypatch.setattr(pipeline, "extract_chunk_notes", extract_only)

    kwargs = _base_kwargs(tmp_path)
    kwargs["language"] = "zh"
    kwargs["lyric_output_mode"] = "hanzi"

    pipeline.auto_lyric_hybrid_pipeline(**kwargs)

    load_hfa.assert_not_called()
    extract_only.assert_called_once()


def test_game_runs_once_before_alignment_and_without_its_durations(monkeypatch, tmp_path):
    chunks = _patch_common(monkeypatch)
    order = []
    monkeypatch.setattr(pipeline, "create_lyric_matcher", lambda *args, **kwargs: None)

    def fake_asr(*args, **kwargs):
        order.append("asr")
        return ({"chunk_0": ["a"]}, ["log"])

    def fake_notes(*args, **kwargs):
        order.append("game")
        return [[NoteInfo(0.0, 0.5, 60.0, "")]]

    monkeypatch.setattr(lyric_alignment, "run_qwen_asr_and_fa", fake_asr)
    monkeypatch.setattr(lyric_alignment, "load_hfa_model", lambda *args, **kwargs: MagicMock())
    monkeypatch.setattr(lyric_alignment, "run_hubert_fa", lambda *args, **kwargs: {})
    extract_notes = MagicMock(side_effect=fake_notes)
    monkeypatch.setattr(pipeline, "extract_chunk_notes", extract_notes)

    kwargs = _base_kwargs(tmp_path)
    kwargs["language"] = "zh"
    kwargs["lyric_output_mode"] = "hanzi"

    pipeline.auto_lyric_hybrid_pipeline(**kwargs)

    assert order == ["game", "asr"]
    assert extract_notes.call_args.args[0] is chunks
    # Nothing from the aligner reaches GAME.
    assert "pred_dict" not in extract_notes.call_args.kwargs


def test_missing_hfa_chunk_keeps_its_game_notes_without_lyrics(monkeypatch, tmp_path):
    chunks = [
        {"waveform": np.zeros(1600, dtype=np.float32), "offset": 0.0},
        {"waveform": np.zeros(1600, dtype=np.float32), "offset": 1.0},
    ]
    _patch_load_audio(monkeypatch)
    monkeypatch.setattr(pipeline, "slice_audio", lambda *args, **kwargs: chunks)
    monkeypatch.setattr(pipeline, "free_memory", lambda: None)
    monkeypatch.setattr(pipeline, "load_game_model", lambda *args, **kwargs: MagicMock())
    monkeypatch.setattr(pipeline, "create_lyric_matcher", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        lyric_alignment,
        "run_qwen_asr_and_fa",
        lambda *args, **kwargs: ({"chunk_0": ["啊"], "chunk_1": ["一"]}, ["log0", "log1"]),
    )
    words = [_word(0.0, 0.5, "a", [(0.0, 0.5, "a")])]
    monkeypatch.setattr(lyric_alignment, "load_hfa_model", lambda *args, **kwargs: MagicMock())
    monkeypatch.setattr(lyric_alignment, "run_hubert_fa", lambda *args, **kwargs: {"chunk_0": (None, 0.5, words)})
    monkeypatch.setattr(lyric_alignment, "export_hfa_artifacts", lambda *args, **kwargs: None)
    extract_notes = MagicMock(return_value=[
        [NoteInfo(0.0, 0.5, 60.0, "")],
        [NoteInfo(1.0, 1.5, 62.0, "")],
    ])
    monkeypatch.setattr(pipeline, "extract_chunk_notes", extract_notes)
    exported = _capture_exported_notes(monkeypatch)

    kwargs = _base_kwargs(tmp_path)
    kwargs["language"] = "zh"
    kwargs["lyric_output_mode"] = "hanzi"
    kwargs["output_formats"] = ["txt"]

    pipeline.auto_lyric_hybrid_pipeline(**kwargs)

    extract_notes.assert_called_once()
    assert extract_notes.call_args.args[0] is chunks
    assert [(n.onset, n.pitch, n.lyric) for n in exported] == [(0.0, 60.0, "啊"), (1.0, 62.0, "")]


def test_unusable_alignment_words_keep_notes_without_lyrics(monkeypatch, tmp_path):
    chunks = [{"waveform": np.zeros(1600, dtype=np.float32), "offset": 0.0}]
    _patch_load_audio(monkeypatch)
    monkeypatch.setattr(pipeline, "slice_audio", lambda *args, **kwargs: chunks)
    monkeypatch.setattr(pipeline, "free_memory", lambda: None)
    monkeypatch.setattr(pipeline, "load_game_model", lambda *args, **kwargs: MagicMock())
    monkeypatch.setattr(pipeline, "create_lyric_matcher", lambda *args, **kwargs: None)
    monkeypatch.setattr(lyric_alignment, "run_qwen_asr_and_fa", lambda *args, **kwargs: ({"chunk_0": ["a"]}, ["log"]))
    monkeypatch.setattr(lyric_alignment, "load_hfa_model", lambda *args, **kwargs: MagicMock())
    # A word object with no usable times.
    monkeypatch.setattr(lyric_alignment, "run_hubert_fa", lambda *args, **kwargs: {"chunk_0": (None, None, [MagicMock()])})
    monkeypatch.setattr(lyric_alignment, "export_hfa_artifacts", lambda *args, **kwargs: None)
    monkeypatch.setattr(pipeline, "extract_chunk_notes", MagicMock(return_value=[[NoteInfo(0.0, 0.5, 62.0, "")]]))
    exported = _capture_exported_notes(monkeypatch)

    kwargs = _base_kwargs(tmp_path)
    kwargs["language"] = "zh"
    kwargs["lyric_output_mode"] = "hanzi"
    kwargs["output_formats"] = ["txt"]

    pipeline.auto_lyric_hybrid_pipeline(**kwargs)

    assert [(n.onset, n.pitch, n.lyric) for n in exported] == [(0.0, 62.0, "")]


def test_slice_bounds_are_forwarded_to_slicer(monkeypatch, tmp_path):
    chunks = [{"waveform": np.zeros(1600, dtype=np.float32), "offset": 0.0}]
    slice_audio = MagicMock(return_value=chunks)
    _patch_load_audio(monkeypatch)
    monkeypatch.setattr(pipeline, "slice_audio", slice_audio)
    monkeypatch.setattr(pipeline, "free_memory", lambda: None)
    monkeypatch.setattr(pipeline, "load_game_model", lambda *args, **kwargs: MagicMock())
    monkeypatch.setattr(
        pipeline,
        "extract_chunk_notes",
        lambda *args, **kwargs: [[NoteInfo(0.0, 0.5, 60.0, "")]],
    )

    kwargs = _base_kwargs(tmp_path)
    kwargs["output_lyrics"] = False
    kwargs["slice_min_sec"] = 5.0
    kwargs["slice_max_sec"] = 17.5

    pipeline.auto_lyric_hybrid_pipeline(**kwargs)

    assert slice_audio.call_args.kwargs["min_len_sec"] == 5.0
    assert slice_audio.call_args.kwargs["max_len_sec"] == 17.5


def test_asr_match_log_exported_when_requested(monkeypatch, tmp_path):
    _patch_common(monkeypatch)
    monkeypatch.setattr(pipeline, "create_lyric_matcher", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        lyric_alignment,
        "run_qwen_asr_and_fa",
        lambda *args, **kwargs: ({"chunk_0": ["a"]}, ["matched chunk_0", "matched chunk_1"]),
    )
    monkeypatch.setattr(lyric_alignment, "load_hfa_model", lambda *args, **kwargs: MagicMock())
    monkeypatch.setattr(lyric_alignment, "run_hubert_fa", lambda *args, **kwargs: {"chunk_0": (None, None, [MagicMock()])})
    monkeypatch.setattr(lyric_alignment, "export_hfa_artifacts", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        pipeline,
        "extract_chunk_notes",
        lambda *args, **kwargs: [[NoteInfo(0.0, 0.5, 60.0, "a")]],
    )

    kwargs = _base_kwargs(tmp_path)
    kwargs["language"] = "zh"
    kwargs["lyric_output_mode"] = "hanzi"
    kwargs["output_formats"] = ["asr_match_log"]

    pipeline.auto_lyric_hybrid_pipeline(**kwargs)

    log_file = tmp_path / "out" / "Song_asr_match_log.txt"
    assert log_file.exists()
    assert log_file.read_text(encoding="utf-8") == "matched chunk_0\nmatched chunk_1"


def test_chunks_format_exports_chunk_wavs_without_lyrics(monkeypatch, tmp_path):
    _patch_common(monkeypatch)
    extract_only = MagicMock(return_value=[[NoteInfo(0.0, 0.5, 60.0, "")]])
    monkeypatch.setattr(pipeline, "extract_chunk_notes", extract_only)

    kwargs = _base_kwargs(tmp_path)
    kwargs["output_lyrics"] = False
    kwargs["output_formats"] = ["chunks"]

    pipeline.auto_lyric_hybrid_pipeline(**kwargs)

    # the memory-waveform path writes chunk wavs directly from the sliced audio
    assert (tmp_path / "out" / "Song_000.wav").exists()


def test_tifa_engine_routes_to_tifa_fa(monkeypatch, tmp_path):
    chunks = _patch_common(monkeypatch)
    monkeypatch.setattr(pipeline, "create_lyric_matcher", lambda *args, **kwargs: None)
    monkeypatch.setattr(lyric_alignment, "run_qwen_asr_and_fa", lambda *a, **k: ({"chunk_0": ["a"]}, ["log"]))
    run_tifa = MagicMock(return_value=({"chunk_0": (None, 1.0, [MagicMock()])}, {}))
    monkeypatch.setattr(lyric_alignment, "run_tifa_fa", run_tifa)
    load_tifa = MagicMock(return_value=MagicMock())
    monkeypatch.setattr(lyric_alignment, "load_tifa_model", load_tifa)
    export_tg = MagicMock()
    monkeypatch.setattr(lyric_alignment, "export_textgrids", export_tg)
    monkeypatch.setattr(
        pipeline,
        "extract_chunk_notes",
        lambda *args, **kwargs: [[NoteInfo(0.0, 0.5, 60.0, "a")]],
    )

    kwargs = _base_kwargs(tmp_path)
    kwargs["language"] = "zh"
    kwargs["lyric_output_mode"] = "hanzi"
    kwargs["alignment_engine"] = "tifa"
    kwargs["tifa_model_path"] = "models/tifa-1.0-onnx"

    pipeline.auto_lyric_hybrid_pipeline(**kwargs)

    load_tifa.assert_called_once()
    run_tifa.assert_called_once()
    assert run_tifa.call_args.kwargs["language"] == "zh"
    # debug artifacts are format-gated like the HFA path: no chunks/textgrid
    # in output_formats means no TextGrid export
    export_tg.assert_not_called()


def test_pinyin_asr_mode_passes_base_language_to_tifa(monkeypatch, tmp_path):
    """Pinyin ASR runs under language 'zh-pinyin'; the G2P chain only knows
    the base languages, so TiFA must receive 'zh' (otherwise every zh
    converter is filtered out and each chunk falls to pitch-only)."""
    _patch_common(monkeypatch)
    monkeypatch.setattr(pipeline, "create_lyric_matcher", lambda *args, **kwargs: None)
    monkeypatch.setattr(lyric_alignment, "_select_pinyin_asr_path", lambda path: "pinyin")
    monkeypatch.setattr(
        lyric_alignment, "run_pinyin_asr", lambda *a, **k: ({"chunk_0": ["a"]}, ["log"]))
    run_tifa = MagicMock(return_value=({"chunk_0": (None, 1.0, [MagicMock()])}, {}))
    monkeypatch.setattr(lyric_alignment, "run_tifa_fa", run_tifa)
    monkeypatch.setattr(lyric_alignment, "load_tifa_model", MagicMock(return_value=MagicMock()))
    monkeypatch.setattr(
        pipeline,
        "extract_chunk_notes",
        lambda *args, **kwargs: [[NoteInfo(0.0, 0.5, 60.0, "a")]],
    )

    kwargs = _base_kwargs(tmp_path)
    kwargs["language"] = "zh-pinyin"
    kwargs["lyric_output_mode"] = "pinyin"
    kwargs["alignment_engine"] = "tifa"
    kwargs["tifa_model_path"] = "models/tifa-1.0-onnx"

    pipeline.auto_lyric_hybrid_pipeline(**kwargs)

    run_tifa.assert_called_once()
    assert run_tifa.call_args.kwargs["language"] == "zh"


def test_tifa_chunks_switch_exports_wav_and_textgrid(monkeypatch, tmp_path):
    _patch_common(monkeypatch)
    monkeypatch.setattr(pipeline, "create_lyric_matcher", lambda *args, **kwargs: None)

    def _fake_qwen_asr(chunks, sr, temp_dir_path, *args, **kwargs):
        (temp_dir_path / "chunk_0.wav").write_bytes(b"RIFF")
        return ({"chunk_0": ["a"]}, ["log"])

    monkeypatch.setattr(lyric_alignment, "run_qwen_asr_and_fa", _fake_qwen_asr)
    monkeypatch.setattr(lyric_alignment, "run_tifa_fa", MagicMock(return_value=({"chunk_0": (None, 1.0, [MagicMock()])}, {})))
    monkeypatch.setattr(lyric_alignment, "load_tifa_model", MagicMock(return_value=MagicMock()))
    export_tg = MagicMock()
    monkeypatch.setattr(lyric_alignment, "export_textgrids", export_tg)
    monkeypatch.setattr(
        pipeline,
        "extract_chunk_notes",
        lambda *args, **kwargs: [[NoteInfo(0.0, 0.5, 60.0, "a")]],
    )

    kwargs = _base_kwargs(tmp_path)
    kwargs["language"] = "zh"
    kwargs["lyric_output_mode"] = "hanzi"
    kwargs["alignment_engine"] = "tifa"
    kwargs["tifa_model_path"] = "models/tifa-1.0-onnx"
    kwargs["output_formats"] = ["chunks"]

    pipeline.auto_lyric_hybrid_pipeline(**kwargs)

    export_tg.assert_called_once()
    assert (tmp_path / "out" / "Song_000.wav").is_file()


def test_default_alignment_engine_uses_tifa(monkeypatch, tmp_path):
    _patch_common(monkeypatch)
    monkeypatch.setattr(pipeline, "create_lyric_matcher", lambda *args, **kwargs: None)
    monkeypatch.setattr(lyric_alignment, "run_qwen_asr_and_fa", lambda *a, **k: ({"chunk_0": ["a"]}, ["log"]))
    run_tifa = MagicMock(return_value=({"chunk_0": (None, 1.0, [MagicMock()])}, {}))
    monkeypatch.setattr(lyric_alignment, "run_tifa_fa", run_tifa)
    load_tifa = MagicMock(return_value=MagicMock())
    monkeypatch.setattr(lyric_alignment, "load_tifa_model", load_tifa)
    load_hfa = MagicMock()
    monkeypatch.setattr(lyric_alignment, "load_hfa_model", load_hfa)
    monkeypatch.setattr(
        pipeline,
        "extract_chunk_notes",
        lambda *args, **kwargs: [[NoteInfo(0.0, 0.5, 60.0, "a")]],
    )

    kwargs = _base_kwargs(tmp_path)
    kwargs.pop("alignment_engine", None)
    kwargs["language"] = "zh"
    kwargs["lyric_output_mode"] = "hanzi"
    kwargs["tifa_model_path"] = "models/tifa-1.0-onnx"

    pipeline.auto_lyric_hybrid_pipeline(**kwargs)

    load_hfa.assert_not_called()
    load_tifa.assert_called_once()
    run_tifa.assert_called_once()


def test_explicit_alignment_engine_hfa_uses_hfa(monkeypatch, tmp_path):
    _patch_common(monkeypatch)
    monkeypatch.setattr(pipeline, "create_lyric_matcher", lambda *args, **kwargs: None)
    monkeypatch.setattr(lyric_alignment, "run_qwen_asr_and_fa", lambda *a, **k: ({"chunk_0": ["a"]}, ["log"]))
    run_tifa = MagicMock()
    monkeypatch.setattr(lyric_alignment, "run_tifa_fa", run_tifa)
    load_hfa = MagicMock(return_value=MagicMock())
    monkeypatch.setattr(lyric_alignment, "load_hfa_model", load_hfa)
    monkeypatch.setattr(lyric_alignment, "run_hubert_fa", lambda *a, **k: {"chunk_0": (None, None, [MagicMock()])})
    monkeypatch.setattr(lyric_alignment, "export_hfa_artifacts", lambda *a, **k: None)
    monkeypatch.setattr(
        pipeline,
        "extract_chunk_notes",
        lambda *args, **kwargs: [[NoteInfo(0.0, 0.5, 60.0, "a")]],
    )

    kwargs = _base_kwargs(tmp_path)
    kwargs["language"] = "zh"
    kwargs["lyric_output_mode"] = "hanzi"
    kwargs["alignment_engine"] = "hfa"

    pipeline.auto_lyric_hybrid_pipeline(**kwargs)

    run_tifa.assert_not_called()
    load_hfa.assert_called_once()


def test_cantonese_automatically_routes_to_tifa(monkeypatch, tmp_path):
    _patch_common(monkeypatch)
    monkeypatch.setattr(pipeline, "create_lyric_matcher", lambda *args, **kwargs: None)
    run_qwen = MagicMock(return_value=({"chunk_0": ["海"]}, ["log"]))
    monkeypatch.setattr(lyric_alignment, "run_qwen_asr_and_fa", run_qwen)
    run_tifa = MagicMock(return_value=({"chunk_0": (None, 1.0, [MagicMock()])}, {}))
    monkeypatch.setattr(lyric_alignment, "run_tifa_fa", run_tifa)
    load_tifa = MagicMock(return_value=MagicMock())
    monkeypatch.setattr(lyric_alignment, "load_tifa_model", load_tifa)
    load_hfa = MagicMock()
    monkeypatch.setattr(lyric_alignment, "load_hfa_model", load_hfa)
    monkeypatch.setattr(
        pipeline,
        "extract_chunk_notes",
        lambda *args, **kwargs: [[NoteInfo(0.0, 0.5, 60.0, "海")]],
    )

    kwargs = _base_kwargs(tmp_path)
    kwargs["language"] = "yue"
    kwargs["lyric_output_mode"] = "hanzi"
    kwargs["alignment_engine"] = "hfa"
    kwargs["tifa_model_path"] = "models/tifa-1.0-onnx"

    pipeline.auto_lyric_hybrid_pipeline(**kwargs)

    load_hfa.assert_not_called()
    load_tifa.assert_called_once()
    run_tifa.assert_called_once()
    assert run_tifa.call_args.kwargs["language"] == "yue"
    assert run_qwen.call_args.kwargs["language"] == "yue"


def test_slicing_layout_drops_audio_and_read_chunk_audio_restores_it(tmp_path):
    """Regression: the batch pinned every song's decoded PCM in memory.

    The slicing stage now returns the slicer layout only (offset + sample
    count); a stage reads back the one song it works on.
    """
    sr = 44100
    chunks = [
        {"offset": 0.0, "waveform": np.zeros(1000, dtype=np.float32)},
        {"offset": 1.5, "waveform": np.zeros(500, dtype=np.float32)},
    ]
    storage = tmp_path / "job"
    pipeline._store_chunk_audio(chunks, sr, storage)

    pipeline.strip_chunk_audio(chunks)

    assert [chunk["num_samples"] for chunk in chunks] == [1000, 500]
    assert all(chunk["waveform"] is None for chunk in chunks)

    rebuilt = pipeline.read_chunk_audio(chunks, sr, storage)

    assert [len(chunk["waveform"]) for chunk in rebuilt] == [1000, 500]
    assert [chunk["offset"] for chunk in rebuilt] == [0.0, 1.5]
    assert chunks[0]["waveform"] is None  # the layout itself stays audio-free


def test_export_reads_chunk_audio_back_for_the_chunks_switch(tmp_path):
    """Without an alignment the chunk WAVs come from the spilled audio."""
    from application.config import PipelineConfig

    sr = 44100
    storage = tmp_path / "job"
    pipeline._store_chunk_audio(
        [
            {"offset": 0.0, "waveform": np.zeros(1000, dtype=np.float32)},
            {"offset": 1.5, "waveform": np.zeros(500, dtype=np.float32)},
        ],
        sr,
        storage,
    )
    layout = [
        {"offset": 0.0, "num_samples": 1000, "waveform": None},
        {"offset": 1.5, "num_samples": 500, "waveform": None},
    ]
    cfg = PipelineConfig(
        audio_path="a.wav", output_filename="a.wav", output_dir=tmp_path / "out",
        game_model_dir="g", hfa_model_dir="h", asr_model_path="a",
        device="cpu", language="zh", ts=[0.0],
        output_formats=["chunks"], output_lyrics=True,
        game_first=True,
        tempo=120.0, quantization_step=0,
    )
    notes = [[NoteInfo(0.0, 0.5, 60.0, "")], [NoteInfo(1.5, 2.0, 64.0, "")]]

    exported = pipeline.pipeline_stage_export(cfg, layout, notes, None, storage_dir=storage)

    assert [n.onset for n in exported] == [0.0, 1.5]
    assert sorted(path.name for path in (tmp_path / "out").glob("*.wav")) == ["a_000.wav", "a_001.wav"]


def test_single_song_hands_models_over_instead_of_keeping_both(monkeypatch, tmp_path):
    """Regression: GAME and the aligner stayed resident at the same time.

    The single-song entrypoint must free the previous song's aligner before
    GAME loads and GAME before the aligner loads again, so the two model
    families never share VRAM.
    """
    _patch_common(monkeypatch)
    released = []
    monkeypatch.setattr(pipeline, "release_aligner_models", lambda: released.append("aligner"))
    monkeypatch.setattr(pipeline, "release_game_models", lambda: released.append("game"))
    monkeypatch.setattr(pipeline, "create_lyric_matcher", lambda *args, **kwargs: None)
    monkeypatch.setattr(
        pipeline,
        "extract_chunk_notes",
        lambda *args, **kwargs: (released.append("game_used"), [[NoteInfo(0.0, 0.5, 60.0, "")]])[1],
    )
    monkeypatch.setattr(lyric_alignment, "load_hfa_model", lambda *args, **kwargs: MagicMock())
    monkeypatch.setattr(
        lyric_alignment,
        "run_hubert_fa",
        lambda *args, **kwargs: (released.append("aligner_used"), {})[1],
    )
    monkeypatch.setattr(lyric_alignment, "run_qwen_asr_and_fa", lambda *args, **kwargs: ({"chunk_0": ["a"]}, ["log"]))

    kwargs = _base_kwargs(tmp_path)
    kwargs["language"] = "zh"
    kwargs["lyric_output_mode"] = "hanzi"

    pipeline.auto_lyric_hybrid_pipeline(**kwargs)

    assert released == [
        "aligner",       # previous song's aligner leaves before GAME loads
        "game_used",
        "game",          # GAME leaves before the aligner loads
        "aligner_used",
    ]


def test_no_lyrics_mode_keeps_game_loaded(monkeypatch, tmp_path):
    """Without a lyric branch there is nothing to make room for."""
    _patch_common(monkeypatch)
    released = []
    monkeypatch.setattr(pipeline, "release_aligner_models", lambda: released.append("aligner"))
    monkeypatch.setattr(pipeline, "release_game_models", lambda: released.append("game"))
    monkeypatch.setattr(pipeline, "extract_chunk_notes", lambda *args, **kwargs: [[NoteInfo(0.0, 0.5, 60.0, "")]])

    kwargs = _base_kwargs(tmp_path)
    kwargs["output_lyrics"] = False

    pipeline.auto_lyric_hybrid_pipeline(**kwargs)

    assert released == ["aligner"]
