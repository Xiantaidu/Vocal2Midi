from __future__ import annotations

import os
import pathlib

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QHBoxLayout, QSlider, QVBoxLayout, QWidget

from gui.audio_file_list import AudioFileList
from gui.bpm_spinbox import BpmSpinBox
from gui.fluent_compat import (
    BodyLabel,
    CardWidget,
    ComboBox,
    FluentIcon,
    IconWidget,
    IndeterminateProgressRing,
    LineEdit,
    PrimaryPushButton,
    PushButton,
    SubtitleLabel,
    SwitchButton,
    TextEdit,
)
from gui.i18n import tr
from gui.log_terminal import LogTerminal
from gui.option_tables import (
    EXPORT_FORMAT_CHOICES,
    QUANT_MODE_CHOICES,
    QUANT_SIMPLICITY_LEVELS,
    QUANT_STEP_CHOICES,
    SLICE_METHOD_CHOICES,
    TARGET_LANGUAGE_CHOICES,
    fill_combo,
)
from gui.settings_utils import default_output_dir
from inference.device_utils import VISIBLE_RUNTIME_DEVICE_CHOICES

def build_auto_lyric_view(view):
    """Build the main auto-lyric widget tree and wire its form controls."""
    view.view = QWidget(view)
    view.vBoxLayout = QVBoxLayout(view.view)

    view.vBoxLayout.setContentsMargins(36, 20, 36, 36)
    view.vBoxLayout.setSpacing(20)
    view.view.setObjectName('view')
    view.setObjectName('autoLyricInterface')

    title = SubtitleLabel(view)
    view._bind_tr(lambda: title.setText(tr("app_title")))
    view.vBoxLayout.addWidget(title)

    _build_audio_section(view)
    _build_lyrics_section(view)
    _build_pipeline_controls(view)
    _build_output_settings(view)
    _build_actions(view)


def _build_audio_section(view):
    audio_card = CardWidget(view)
    audio_layout = QVBoxLayout(audio_card)
    header_layout = QHBoxLayout()

    music_icon = IconWidget(FluentIcon.MUSIC, view)
    music_icon.setFixedSize(16, 16)
    header_layout.addWidget(music_icon)

    title_label = BodyLabel(view)
    title_label.setStyleSheet("font-weight: bold; font-size: 14px;")
    view._bind_tr(lambda: title_label.setText(tr("upload_audio")))
    header_layout.addWidget(title_label)
    header_layout.addStretch(1)

    btn_add = PushButton(tr("pick_files"), view, FluentIcon.FOLDER)
    view._bind_tr(lambda: btn_add.setText(tr("pick_files")))
    btn_add.clicked.connect(view.add_audio_files)
    btn_clear = PushButton(tr("clear_files"), view, FluentIcon.DELETE)
    view._bind_tr(lambda: btn_clear.setText(tr("clear_files")))
    btn_clear.clicked.connect(view.clear_audio_files)
    header_layout.addWidget(btn_add)
    header_layout.addWidget(btn_clear)
    audio_layout.addLayout(header_layout)

    view.audio_list = AudioFileList(view)
    view.audio_list.setMaximumHeight(40)
    audio_layout.addWidget(view.audio_list, 1)  # stretch so batch mode can grow the list
    view._audio_card_stretch = audio_layout
    view.vBoxLayout.addWidget(audio_card)
    view.setAcceptDrops(True)
    view._is_running = False
    view.audio_list.filesAdded.connect(lambda n: view.log_msg(tr("files_added", n=n)))
    view.audio_list.filesChanged.connect(view._update_batch_mode)
    view.audio_list.settingsRequested.connect(view._open_file_settings)
    if view.global_settings is not None:
        if hasattr(view.global_settings, "enable_batch_mode"):
            view.audio_list.set_batch_mode(view.global_settings.enable_batch_mode())
        if hasattr(view.global_settings, "batchModeChanged"):
            view.global_settings.batchModeChanged.connect(view._on_batch_mode_setting_changed)
    view._audio_card = audio_card
    view._combo_card = None  # set after cards are built
    view._output_card = None

def _build_lyrics_section(view):
    view.lyric_card = CardWidget(view)
    lyric_layout = QVBoxLayout(view.lyric_card)
    view.lyric_title = BodyLabel(view)
    view.lyric_title.setStyleSheet("font-weight: bold; font-size: 14px;")
    view._bind_tr(lambda: view.lyric_title.setText(tr("ref_lyrics")))
    lyric_layout.addWidget(view.lyric_title)

    view.lyrics_edit = TextEdit(view)
    view.lyrics_edit.setPlaceholderText(tr("ref_lyrics_hint"))
    view._bind_tr(lambda: view.lyrics_edit.setPlaceholderText(tr("ref_lyrics_hint")))
    view.lyrics_edit.setMaximumHeight(80)
    view.lyrics_edit.setAcceptDrops(False)  # let drops fall through to the file list
    lyric_layout.addWidget(view.lyrics_edit)
    view.vBoxLayout.addWidget(view.lyric_card)

def _build_pipeline_controls(view):
    combo_card = CardWidget(view)
    combo_layout = QVBoxLayout(combo_card)

    combo_row1 = QHBoxLayout()
    view.slicing_combo = ComboBox(view)
    fill_combo(view.slicing_combo, SLICE_METHOD_CHOICES)
    view._bind_tr(lambda: fill_combo(view.slicing_combo, SLICE_METHOD_CHOICES, keep_value=True))
    view._add_flow_pair(combo_row1, "slicing_method", view.slicing_combo)
    combo_row1.addSpacing(28)
    view.lang_combo = ComboBox(view)
    view._refresh_lang_combo(keep_value=False)
    view._bind_tr(lambda: view._refresh_lang_combo(keep_value=True))
    view.lang_combo.currentIndexChanged.connect(view._on_language_changed)
    view._add_flow_pair(combo_row1, "target_lang", view.lang_combo)
    combo_row1.addSpacing(28)
    view.lyric_output_label = BodyLabel(view)
    view.lyric_output_combo = ComboBox(view)
    view.lyric_output_combo.currentIndexChanged.connect(view.save_lyric_output_preference)
    view._add_flow_pair(combo_row1, "lyric_output_format", view.lyric_output_combo, label=view.lyric_output_label)
    combo_row1.addSpacing(28)
    view.device_combo = ComboBox(view)
    view.device_combo.addItems(list(VISIBLE_RUNTIME_DEVICE_CHOICES))
    view.device_combo.currentTextChanged.connect(view.apply_device_batch_defaults)
    view._add_flow_pair(combo_row1, "device", view.device_combo)
    combo_row1.addStretch(1)
    combo_layout.addLayout(combo_row1)

    combo_row2 = QHBoxLayout()
    view.cb_match_lyrics = SwitchButton("On", view)
    view.cb_match_lyrics.setOffText("Off")
    view.cb_match_lyrics.setChecked(view.global_settings.settings.value("enable_lyrics_match", False, type=bool))
    view.cb_match_lyrics.checkedChanged.connect(view.on_match_lyrics_changed)
    view._add_flow_pair(combo_row2, "match_lyrics", view.cb_match_lyrics)
    combo_row2.addSpacing(28)
    view.cb_output_lyrics = SwitchButton("On", view)
    view.cb_output_lyrics.setOffText("Off")
    view.cb_output_lyrics.setChecked(view.global_settings.settings.value("output_lyrics", True, type=bool))
    view.cb_output_lyrics.checkedChanged.connect(view.on_output_lyrics_changed)
    view._add_flow_pair(combo_row2, "output_lyrics", view.cb_output_lyrics)
    combo_row2.addSpacing(28)
    view.export_format_combo = ComboBox(view)
    fill_combo(view.export_format_combo, EXPORT_FORMAT_CHOICES)
    view.export_format_combo.setCurrentIndex(max(0, view.export_format_combo.findData(view._initial_export_format_value())))
    view.export_format_combo.currentIndexChanged.connect(view.on_export_format_changed)
    view._add_flow_pair(combo_row2, "export_format", view.export_format_combo)
    combo_row2.addSpacing(28)
    view.pitch_curve_label = BodyLabel(view)
    view.cb_pitch_curve = SwitchButton("On", view)
    view.cb_pitch_curve.setOffText("Off")
    view.cb_pitch_curve.setChecked(view.global_settings.settings.value("output_pitch_curve", True, type=bool))
    view.cb_pitch_curve.checkedChanged.connect(lambda v: view.global_settings.settings.setValue("output_pitch_curve", v))
    view._add_flow_pair(combo_row2, "pitch_curve", view.cb_pitch_curve, label=view.pitch_curve_label)

    combo_row2.addStretch(1)
    combo_layout.addLayout(combo_row2)

    game_first_row = QHBoxLayout()
    view.game_first_label = BodyLabel(view)
    view.cb_game_first = SwitchButton("On", view)
    view.cb_game_first.setOffText("Off")
    view.cb_game_first.setChecked(
        view.global_settings.settings.value("game_first", False, type=bool)
    )
    view.cb_game_first.checkedChanged.connect(view.on_game_first_changed)
    view.game_first_label.setToolTip(tr("game_first_hint"))
    view._bind_tr(lambda: view.cb_game_first.setToolTip(tr("game_first_hint")))
    view._add_flow_pair(game_first_row, "game_first", view.cb_game_first, label=view.game_first_label)
    game_first_row.addStretch(1)
    combo_layout.addLayout(game_first_row)

    view.vBoxLayout.addWidget(combo_card)
    view._combo_card = combo_card

def _build_output_settings(view):
    output_card = CardWidget(view)
    output_layout = QVBoxLayout(output_card)
    output_title = BodyLabel(view)
    output_title.setStyleSheet("font-weight: bold; font-size: 14px;")
    view._bind_tr(lambda: output_title.setText(tr("output_settings")))
    output_layout.addWidget(output_title)

    opts_layout = QHBoxLayout()
    view.tempo_spin = BpmSpinBox(view)
    view.tempo_spin.setRange(10, 300)
    view.tempo_spin.setValue(120)
    view._bind_tr(lambda: view.tempo_spin.setToolTip(tr("tempo_bpm_tooltip")))
    view.tempo_spin.bpmDetectStarted.connect(view._on_bpm_detect_started)
    view.tempo_spin.bpmDetected.connect(view._on_bpm_detected)
    view.tempo_spin.bpmDetectFailed.connect(view._on_bpm_detect_failed)
    view._add_flow_pair(opts_layout, "tempo_bpm", view.tempo_spin)
    opts_layout.addSpacing(28)
    view.quantize_combo = ComboBox(view)
    fill_combo(view.quantize_combo, QUANT_STEP_CHOICES)
    view._bind_tr(lambda: fill_combo(view.quantize_combo, QUANT_STEP_CHOICES, keep_value=True))
    initial_step = view._initial_quantization_step()
    view.quantize_combo.setCurrentIndex(max(0, view.quantize_combo.findData(initial_step)))
    view.quantize_combo.currentIndexChanged.connect(view.on_quantization_step_changed)
    view._add_flow_pair(opts_layout, "quant_step", view.quantize_combo)
    opts_layout.addSpacing(28)
    view.quantize_mode_combo = ComboBox(view)
    fill_combo(view.quantize_mode_combo, QUANT_MODE_CHOICES)
    view._bind_tr(lambda: fill_combo(view.quantize_mode_combo, QUANT_MODE_CHOICES, keep_value=True))
    initial_mode = view._initial_quantization_mode()
    view.quantize_mode_combo.setCurrentIndex(max(0, view.quantize_mode_combo.findData(initial_mode)))
    view.quantize_mode_combo.currentIndexChanged.connect(view.on_quantization_mode_changed)
    view._add_flow_pair(opts_layout, "quant_mode", view.quantize_mode_combo)
    opts_layout.addSpacing(28)
    view.simplicity_slider = QSlider(Qt.Horizontal, view)
    view.simplicity_slider.setRange(0, len(QUANT_SIMPLICITY_LEVELS) - 1)
    view.simplicity_slider.setPageStep(1)
    view.simplicity_slider.setTickPosition(QSlider.TicksBelow)
    view.simplicity_slider.setTickInterval(1)
    initial_simplicity = view._initial_quant_simplicity()
    view.simplicity_slider.setValue(QUANT_SIMPLICITY_LEVELS.index(initial_simplicity))
    view.simplicity_value_label = BodyLabel(view)
    view.simplicity_value_label.setText(f"{initial_simplicity:.1f}")
    view.simplicity_slider.valueChanged.connect(view.on_quant_simplicity_changed)
    view._bind_tr(lambda: view.simplicity_slider.setToolTip(tr("quant_simplicity_hint")))
    view._add_flow_pair(opts_layout, "quant_simplicity", view.simplicity_slider)
    opts_layout.addWidget(view.simplicity_value_label)
    view._update_simplicity_enabled()
    opts_layout.addStretch(1)
    output_layout.addLayout(opts_layout)

    save_layout = QHBoxLayout()
    save_dir_label = BodyLabel(view)
    view._bind_tr(lambda: save_dir_label.setText(tr("save_dir")))
    save_layout.addWidget(save_dir_label)
    view.save_dir_edit = LineEdit(view)
    view.save_dir_edit.setText(
        view.global_settings.settings.value("save_dir", str(default_output_dir(view.global_settings.project_root)))
    )
    view.save_dir_edit.textChanged.connect(lambda t: view.global_settings.settings.setValue("save_dir", t))
    save_layout.addWidget(view.save_dir_edit, 1)
    btn_browse_save = PushButton(tr("browse"), view, FluentIcon.FOLDER)
    view._bind_tr(lambda: btn_browse_save.setText(tr("browse")))
    btn_browse_save.clicked.connect(lambda: view.browse_dir(view.save_dir_edit))
    save_layout.addWidget(btn_browse_save)
    output_layout.addLayout(save_layout)
    view.vBoxLayout.addWidget(output_card)
    view._output_card = output_card

def _build_actions(view):
    # selection changes drive batch mode; the retranslate refresh runs
    # after __init__ finishes (batch refresh is invoked there too)
    view.audio_list.itemSelectionChanged.connect(view._update_batch_mode)

    action_layout = QHBoxLayout()
    view.btn_run = PrimaryPushButton(tr("run"), view, FluentIcon.PLAY)
    view._bind_tr(lambda: view.btn_run.setText(tr("run")))
    view.btn_run.clicked.connect(view.run_pipeline)
    view.btn_stop = PushButton(tr("stop"), view, FluentIcon.PAUSE)
    view._bind_tr(lambda: view.btn_stop.setText(tr("stop")))
    view.btn_stop.setEnabled(False)
    view.btn_stop.clicked.connect(view.stop_pipeline)
    view.progress_ring = IndeterminateProgressRing(view)
    view.progress_ring.setFixedSize(28, 28)
    view.progress_ring.setVisible(False)
    view.run_status_label = BodyLabel("", view)
    action_layout.addWidget(view.btn_run, 1)
    action_layout.addWidget(view.btn_stop, 1)
    action_layout.addWidget(view.progress_ring)
    action_layout.addWidget(view.run_status_label)
    view.vBoxLayout.addLayout(action_layout)

    view.log_edit = LogTerminal(view)
    view.vBoxLayout.addWidget(view.log_edit)

    view.vBoxLayout.addStretch(1)
    view.setWidget(view.view)
    view.setWidgetResizable(True)
    view.enableTransparentBackground()
