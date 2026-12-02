"""Translate GUI values into the application pipeline configuration."""
from __future__ import annotations

import os
import pathlib

from application.config import PipelineConfig
from gui.i18n import tr
from gui.option_tables import DEFAULT_LYRIC_OUTPUT
from gui.settings_utils import default_output_dir
from inference.device_utils import VISIBLE_RUNTIME_DEVICE_CHOICES, normalize_runtime_device


def snapshot_base_values(view) -> dict:
    """Read the main form once as backend values for a single or batch job."""
    batch = hasattr(view, "audio_list") and view.audio_list.count() > 1
    return {
        "slicing_method": view.slicing_combo.currentData(),
        "language": view.lang_combo.currentData() or "zh",
        "lyric_output": view.lyric_output_combo.currentData() or "hanzi",
        "device": view.device_combo.currentText(),
        "match_lyrics": False if batch else view.cb_match_lyrics.isChecked(),
        "original_lyrics": "" if batch else view.lyrics_edit.toPlainText().strip(),
        "export_format": view.get_export_format(),
        "output_lyrics": view.cb_output_lyrics.isChecked(),
        "pitch_curve": view.cb_pitch_curve.isChecked(),
        "game_first": view.cb_game_first.isChecked(),
        "tempo": view.tempo_spin.value(),
        "quantization_step": view.quantize_combo.currentData(),
        "quantization_mode": view.quantize_mode_combo.currentData(),
        "quant_simplicity": view._initial_quant_simplicity(),
        "batch_size": view.global_settings.batch_size(),
        "asr_batch_size": view.global_settings.asr_batch_size(),
        "output_dir": view.save_dir_edit.text(),
        "chinese_asr_engine": view._chinese_asr_engine(),
        "japanese_asr_engine": view._japanese_asr_engine(),
        "alignment_engine": view.model_config.alignment_engine(),
        "japanese_g2p_engine": view._japanese_g2p_engine(),
        "devices": VISIBLE_RUNTIME_DEVICE_CHOICES,
        "slice_min_sec": view.global_settings.slice_min_sec(),
        "slice_max_sec": view.global_settings.slice_max_sec(),
        "output_formats_extra": view.global_settings.extra_output_formats(),
        "pitch_format": view.global_settings.pitch_format(),
        "round_pitch": view.global_settings.round_pitch(),
        "seg_threshold": view.global_settings.seg_threshold(),
        "seg_radius": view.global_settings.seg_radius(),
        "est_threshold": view.global_settings.est_threshold(),
    }


def build_pipeline_config(
    view,
    filename: str,
    base_values: dict,
    ts_list: list,
    overrides: dict | None = None,
) -> PipelineConfig:
    """Apply per-file overrides and resolve configured model paths."""
    values = dict(base_values)
    if overrides:
        values.update(overrides)

    export_format = values["export_format"]
    output_formats = [export_format, *values["output_formats_extra"]]
    output_dir = str(values["output_dir"] or default_output_dir(view.global_settings.project_root))
    if not os.path.exists(output_dir):
        try:
            os.makedirs(output_dir)
            view.log_msg(tr("info_dir_created", dir=output_dir))
        except Exception as exc:
            view._show_error(tr("err_dir_create"), str(exc))
            raise ValueError(f"cannot create save dir: {output_dir}") from exc
    elif not os.path.isdir(output_dir):
        view._show_error(tr("err_cannot_start"), tr("err_dir_not_dir"))
        raise ValueError(f"save path is not a directory: {output_dir}")

    model_path = view.model_config.model_path
    return PipelineConfig(
        audio_path=str(filename),
        output_filename=filename,
        output_dir=pathlib.Path(output_dir),
        game_model_dir=model_path("game_model"),
        hfa_model_dir=model_path("hfa_model"),
        asr_model_path=model_path("asr_model"),
        device=normalize_runtime_device(values["device"]),
        language=values["language"],
        ts=ts_list,
        lyric_output_mode=values.get(
            "lyric_output", DEFAULT_LYRIC_OUTPUT.get(values["language"], "hanzi")
        ),
        original_lyrics=values["original_lyrics"] if values["match_lyrics"] else "",
        output_formats=output_formats,
        output_lyrics=values["output_lyrics"],
        game_first=values["game_first"],
        output_pitch_curve=values["pitch_curve"] if export_format in {"ustx", "vsqx", "svp"} else False,
        slicing_method=values["slicing_method"],
        slice_min_sec=values["slice_min_sec"],
        slice_max_sec=values["slice_max_sec"],
        tempo=float(values["tempo"]),
        quantization_step=values["quantization_step"],
        quantization_mode=values["quantization_mode"],
        quant_simplicity=float(values["quant_simplicity"]),
        pitch_format=values["pitch_format"],
        round_pitch=values["round_pitch"],
        seg_threshold=values["seg_threshold"],
        seg_radius=values["seg_radius"],
        est_threshold=values["est_threshold"],
        batch_size=int(values["batch_size"]),
        asr_batch_size=int(values["asr_batch_size"]),
        rmvpe_model_path=model_path("rmvpe_model"),
        phoneme_asr_model_path=model_path("phoneme_asr_model"),
        pinyin_asr_model_path=model_path("pinyin_asr_model"),
        chinese_asr_engine=values.get("chinese_asr_engine", "qwen"),
        japanese_asr_engine=values.get("japanese_asr_engine", "romaji"),
        alignment_engine=values.get("alignment_engine", "hfa"),
        japanese_g2p_engine=values.get("japanese_g2p_engine", "kashi-g2p-onnx"),
        kashi_g2p_model_path=model_path("kashi_g2p_model"),
        tifa_model_path=model_path("tifa_model"),
    )
