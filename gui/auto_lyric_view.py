import os
import pathlib

from PySide6.QtWidgets import QWidget, QVBoxLayout, QHBoxLayout, QFileDialog, QSlider
from PySide6.QtCore import Qt

from gui.fluent_compat import (
    ScrollArea,
    PushButton,
    PrimaryPushButton,
    CardWidget,
    IconWidget,
    BodyLabel,
    LineEdit,
    ComboBox,
    DoubleSpinBox,
    TextEdit,
    FluentIcon,
    SubtitleLabel,
    SwitchButton,
    InfoBar,
    InfoBarPosition,
    IndeterminateProgressRing,
)

from application.config import PipelineConfig, validate_slice_bounds
from gui.audio_file_list import AudioFileList
from gui.bpm_spinbox import BpmSpinBox
from gui.fluent_utils import t0_nstep_to_ts
from gui.fluent_worker import WorkerThread, HYBRID_AVAILABLE
from gui.i18n import tr
from gui.log_terminal import LogTerminal
from gui.option_tables import (
    DEFAULT_LYRIC_OUTPUT,
    EXPORT_FORMAT_CHOICES,
    LYRIC_OUTPUT_BY_LANGUAGE,
    QUANT_MODE_CHOICES,
    QUANT_SIMPLICITY_LEVELS,
    QUANT_STEP_CHOICES,
    SLICE_METHOD_CHOICES,
    TARGET_LANGUAGE_CHOICES,
    fill_combo,
)
from gui.settings_utils import default_output_dir
from inference.device_utils import VISIBLE_RUNTIME_DEVICE_CHOICES, normalize_runtime_device


class AutoLyricInterface(ScrollArea):
    def __init__(self, global_settings, model_config, parent=None):
        super().__init__(parent=parent)
        self.global_settings = global_settings
        self.model_config = model_config
        self._tr_bindings: list = []
        self.view = QWidget(self)
        self.vBoxLayout = QVBoxLayout(self.view)

        self.vBoxLayout.setContentsMargins(36, 20, 36, 36)
        self.vBoxLayout.setSpacing(20)
        self.view.setObjectName('view')
        self.setObjectName('autoLyricInterface')

        title = SubtitleLabel(self)
        self._bind_tr(lambda: title.setText(tr("app_title")))
        self.vBoxLayout.addWidget(title)

        audio_card = CardWidget(self)
        audio_layout = QVBoxLayout(audio_card)
        header_layout = QHBoxLayout()

        music_icon = IconWidget(FluentIcon.MUSIC, self)
        music_icon.setFixedSize(16, 16)
        header_layout.addWidget(music_icon)

        title_label = BodyLabel(self)
        title_label.setStyleSheet("font-weight: bold; font-size: 14px;")
        self._bind_tr(lambda: title_label.setText(tr("upload_audio")))
        header_layout.addWidget(title_label)
        header_layout.addStretch(1)

        btn_add = PushButton(tr("pick_files"), self, FluentIcon.FOLDER)
        self._bind_tr(lambda: btn_add.setText(tr("pick_files")))
        btn_add.clicked.connect(self.add_audio_files)
        btn_clear = PushButton(tr("clear_files"), self, FluentIcon.DELETE)
        self._bind_tr(lambda: btn_clear.setText(tr("clear_files")))
        btn_clear.clicked.connect(self.clear_audio_files)
        header_layout.addWidget(btn_add)
        header_layout.addWidget(btn_clear)
        audio_layout.addLayout(header_layout)

        self.audio_list = AudioFileList(self)
        self.audio_list.setMaximumHeight(40)
        audio_layout.addWidget(self.audio_list, 1)  # stretch so batch mode can grow the list
        self._audio_card_stretch = audio_layout
        self.vBoxLayout.addWidget(audio_card)
        self.setAcceptDrops(True)
        self._is_running = False
        self.audio_list.filesAdded.connect(lambda n: self.log_msg(tr("files_added", n=n)))
        self.audio_list.filesChanged.connect(self._update_batch_mode)
        self.audio_list.settingsRequested.connect(self._open_file_settings)
        if self.global_settings is not None:
            if hasattr(self.global_settings, "enable_batch_mode"):
                self.audio_list.set_batch_mode(self.global_settings.enable_batch_mode())
            if hasattr(self.global_settings, "batchModeChanged"):
                self.global_settings.batchModeChanged.connect(self._on_batch_mode_setting_changed)
        self._audio_card = audio_card
        self._combo_card = None  # set after cards are built
        self._output_card = None

        self.lyric_card = CardWidget(self)
        lyric_layout = QVBoxLayout(self.lyric_card)
        self.lyric_title = BodyLabel(self)
        self.lyric_title.setStyleSheet("font-weight: bold; font-size: 14px;")
        self._bind_tr(lambda: self.lyric_title.setText(tr("ref_lyrics")))
        lyric_layout.addWidget(self.lyric_title)

        self.lyrics_edit = TextEdit(self)
        self.lyrics_edit.setPlaceholderText(tr("ref_lyrics_hint"))
        self._bind_tr(lambda: self.lyrics_edit.setPlaceholderText(tr("ref_lyrics_hint")))
        self.lyrics_edit.setMaximumHeight(80)
        self.lyrics_edit.setAcceptDrops(False)  # let drops fall through to the file list
        lyric_layout.addWidget(self.lyrics_edit)
        self.vBoxLayout.addWidget(self.lyric_card)

        combo_card = CardWidget(self)
        combo_layout = QVBoxLayout(combo_card)

        combo_row1 = QHBoxLayout()
        self.slicing_combo = ComboBox(self)
        fill_combo(self.slicing_combo, SLICE_METHOD_CHOICES)
        self._bind_tr(lambda: fill_combo(self.slicing_combo, SLICE_METHOD_CHOICES, keep_value=True))
        self._add_flow_pair(combo_row1, "slicing_method", self.slicing_combo)
        combo_row1.addSpacing(28)
        self.lang_combo = ComboBox(self)
        self._refresh_lang_combo(keep_value=False)
        self._bind_tr(lambda: self._refresh_lang_combo(keep_value=True))
        self.lang_combo.currentIndexChanged.connect(self._on_language_changed)
        self._add_flow_pair(combo_row1, "target_lang", self.lang_combo)
        combo_row1.addSpacing(28)
        self.lyric_output_label = BodyLabel(self)
        self.lyric_output_combo = ComboBox(self)
        self.lyric_output_combo.currentIndexChanged.connect(self.save_lyric_output_preference)
        self._add_flow_pair(combo_row1, "lyric_output_format", self.lyric_output_combo, label=self.lyric_output_label)
        combo_row1.addSpacing(28)
        self.device_combo = ComboBox(self)
        self.device_combo.addItems(list(VISIBLE_RUNTIME_DEVICE_CHOICES))
        self.device_combo.currentTextChanged.connect(self.apply_device_batch_defaults)
        self._add_flow_pair(combo_row1, "device", self.device_combo)
        combo_row1.addStretch(1)
        combo_layout.addLayout(combo_row1)

        combo_row2 = QHBoxLayout()
        self.cb_match_lyrics = SwitchButton("On", self)
        self.cb_match_lyrics.setOffText("Off")
        self.cb_match_lyrics.setChecked(self.global_settings.settings.value("enable_lyrics_match", False, type=bool))
        self.cb_match_lyrics.checkedChanged.connect(self.on_match_lyrics_changed)
        self._add_flow_pair(combo_row2, "match_lyrics", self.cb_match_lyrics)
        combo_row2.addSpacing(28)
        self.cb_output_lyrics = SwitchButton("On", self)
        self.cb_output_lyrics.setOffText("Off")
        self.cb_output_lyrics.setChecked(self.global_settings.settings.value("output_lyrics", True, type=bool))
        self.cb_output_lyrics.checkedChanged.connect(self.on_output_lyrics_changed)
        self._add_flow_pair(combo_row2, "output_lyrics", self.cb_output_lyrics)
        combo_row2.addSpacing(28)
        self.export_format_combo = ComboBox(self)
        fill_combo(self.export_format_combo, EXPORT_FORMAT_CHOICES)
        self.export_format_combo.setCurrentIndex(max(0, self.export_format_combo.findData(self._initial_export_format_value())))
        self.export_format_combo.currentIndexChanged.connect(self.on_export_format_changed)
        self._add_flow_pair(combo_row2, "export_format", self.export_format_combo)
        combo_row2.addSpacing(28)
        self.pitch_curve_label = BodyLabel(self)
        self.cb_pitch_curve = SwitchButton("On", self)
        self.cb_pitch_curve.setOffText("Off")
        self.cb_pitch_curve.setChecked(self.global_settings.settings.value("output_pitch_curve", True, type=bool))
        self.cb_pitch_curve.checkedChanged.connect(lambda v: self.global_settings.settings.setValue("output_pitch_curve", v))
        self._add_flow_pair(combo_row2, "pitch_curve", self.cb_pitch_curve, label=self.pitch_curve_label)

        combo_row2.addStretch(1)
        combo_layout.addLayout(combo_row2)

        game_first_row = QHBoxLayout()
        self.game_first_label = BodyLabel(self)
        self.cb_game_first = SwitchButton("On", self)
        self.cb_game_first.setOffText("Off")
        self.cb_game_first.setChecked(
            self.global_settings.settings.value("game_first", False, type=bool)
        )
        self.cb_game_first.checkedChanged.connect(self.on_game_first_changed)
        self.game_first_label.setToolTip(tr("game_first_hint"))
        self._bind_tr(lambda: self.cb_game_first.setToolTip(tr("game_first_hint")))
        self._add_flow_pair(game_first_row, "game_first", self.cb_game_first, label=self.game_first_label)
        game_first_row.addStretch(1)
        combo_layout.addLayout(game_first_row)

        self.vBoxLayout.addWidget(combo_card)
        self._combo_card = combo_card

        output_card = CardWidget(self)
        output_layout = QVBoxLayout(output_card)
        output_title = BodyLabel(self)
        output_title.setStyleSheet("font-weight: bold; font-size: 14px;")
        self._bind_tr(lambda: output_title.setText(tr("output_settings")))
        output_layout.addWidget(output_title)

        opts_layout = QHBoxLayout()
        self.tempo_spin = BpmSpinBox(self)
        self.tempo_spin.setRange(10, 300)
        self.tempo_spin.setValue(120)
        self._bind_tr(lambda: self.tempo_spin.setToolTip(tr("tempo_bpm_tooltip")))
        self.tempo_spin.bpmDetectStarted.connect(self._on_bpm_detect_started)
        self.tempo_spin.bpmDetected.connect(self._on_bpm_detected)
        self.tempo_spin.bpmDetectFailed.connect(self._on_bpm_detect_failed)
        self._add_flow_pair(opts_layout, "tempo_bpm", self.tempo_spin)
        opts_layout.addSpacing(28)
        self.quantize_combo = ComboBox(self)
        fill_combo(self.quantize_combo, QUANT_STEP_CHOICES)
        self._bind_tr(lambda: fill_combo(self.quantize_combo, QUANT_STEP_CHOICES, keep_value=True))
        initial_step = self._initial_quantization_step()
        self.quantize_combo.setCurrentIndex(max(0, self.quantize_combo.findData(initial_step)))
        self.quantize_combo.currentIndexChanged.connect(self.on_quantization_step_changed)
        self._add_flow_pair(opts_layout, "quant_step", self.quantize_combo)
        opts_layout.addSpacing(28)
        self.quantize_mode_combo = ComboBox(self)
        fill_combo(self.quantize_mode_combo, QUANT_MODE_CHOICES)
        self._bind_tr(lambda: fill_combo(self.quantize_mode_combo, QUANT_MODE_CHOICES, keep_value=True))
        initial_mode = self._initial_quantization_mode()
        self.quantize_mode_combo.setCurrentIndex(max(0, self.quantize_mode_combo.findData(initial_mode)))
        self.quantize_mode_combo.currentIndexChanged.connect(self.on_quantization_mode_changed)
        self._add_flow_pair(opts_layout, "quant_mode", self.quantize_mode_combo)
        opts_layout.addSpacing(28)
        self.simplicity_slider = QSlider(Qt.Horizontal, self)
        self.simplicity_slider.setRange(0, len(QUANT_SIMPLICITY_LEVELS) - 1)
        self.simplicity_slider.setPageStep(1)
        self.simplicity_slider.setTickPosition(QSlider.TicksBelow)
        self.simplicity_slider.setTickInterval(1)
        initial_simplicity = self._initial_quant_simplicity()
        self.simplicity_slider.setValue(QUANT_SIMPLICITY_LEVELS.index(initial_simplicity))
        self.simplicity_value_label = BodyLabel(self)
        self.simplicity_value_label.setText(f"{initial_simplicity:.1f}")
        self.simplicity_slider.valueChanged.connect(self.on_quant_simplicity_changed)
        self._bind_tr(lambda: self.simplicity_slider.setToolTip(tr("quant_simplicity_hint")))
        self._add_flow_pair(opts_layout, "quant_simplicity", self.simplicity_slider)
        opts_layout.addWidget(self.simplicity_value_label)
        self._update_simplicity_enabled()
        opts_layout.addStretch(1)
        output_layout.addLayout(opts_layout)

        save_layout = QHBoxLayout()
        save_dir_label = BodyLabel(self)
        self._bind_tr(lambda: save_dir_label.setText(tr("save_dir")))
        save_layout.addWidget(save_dir_label)
        self.save_dir_edit = LineEdit(self)
        self.save_dir_edit.setText(
            self.global_settings.settings.value("save_dir", str(default_output_dir(self.global_settings.project_root)))
        )
        self.save_dir_edit.textChanged.connect(lambda t: self.global_settings.settings.setValue("save_dir", t))
        save_layout.addWidget(self.save_dir_edit, 1)
        btn_browse_save = PushButton(tr("browse"), self, FluentIcon.FOLDER)
        self._bind_tr(lambda: btn_browse_save.setText(tr("browse")))
        btn_browse_save.clicked.connect(lambda: self.browse_dir(self.save_dir_edit))
        save_layout.addWidget(btn_browse_save)
        output_layout.addLayout(save_layout)
        self.vBoxLayout.addWidget(output_card)
        self._output_card = output_card

        # selection changes drive batch mode; the retranslate refresh runs
        # after __init__ finishes (batch refresh is invoked there too)
        self.audio_list.itemSelectionChanged.connect(self._update_batch_mode)

        action_layout = QHBoxLayout()
        self.btn_run = PrimaryPushButton(tr("run"), self, FluentIcon.PLAY)
        self._bind_tr(lambda: self.btn_run.setText(tr("run")))
        self.btn_run.clicked.connect(self.run_pipeline)
        self.btn_stop = PushButton(tr("stop"), self, FluentIcon.PAUSE)
        self._bind_tr(lambda: self.btn_stop.setText(tr("stop")))
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(self.stop_pipeline)
        self.progress_ring = IndeterminateProgressRing(self)
        self.progress_ring.setFixedSize(28, 28)
        self.progress_ring.setVisible(False)
        self.run_status_label = BodyLabel("", self)
        action_layout.addWidget(self.btn_run, 1)
        action_layout.addWidget(self.btn_stop, 1)
        action_layout.addWidget(self.progress_ring)
        action_layout.addWidget(self.run_status_label)
        self.vBoxLayout.addLayout(action_layout)

        self.log_edit = LogTerminal(self)
        self.vBoxLayout.addWidget(self.log_edit)

        self.vBoxLayout.addStretch(1)
        self.setWidget(self.view)
        self.setWidgetResizable(True)
        self.enableTransparentBackground()

        self.worker = None
        self._last_device = None
        self.update_lyrics_visibility()
        self.update_lyric_output_options()
        self.model_config.chinese_asr_engine_changed.connect(
            lambda _value: self.update_lyric_output_options()
        )
        # Switching the alignment engine enables/disables Cantonese ('yue') which HFA does not support.
        self.model_config.alignment_engine_changed.connect(
            lambda _value: self.update_language_availability()
        )
        self._last_device = self.device_combo.currentText()  # baseline; don't wipe saved batches on startup
        self.on_export_format_changed()
        self._update_batch_mode()

    def _bind_tr(self, fn):
        self._tr_bindings.append(fn)
        fn()

    def retranslate_ui(self):
        for fn in self._tr_bindings:
            fn()

    @staticmethod
    def _fill_combo(combo, choices: list[tuple], keep_value: bool = False):
        fill_combo(combo, choices, keep_value=keep_value)

    def _add_flow_pair(self, row, label_key, widget, label=None):
        label = label or BodyLabel(self)
        self._bind_tr(lambda l=label, k=label_key: l.setText(tr(k)))
        row.addWidget(label)
        row.addWidget(widget)

    def dragEnterEvent(self, event):
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragMoveEvent(self, event):
        event.acceptProposedAction()

    def dropEvent(self, event):
        paths = [
            url.toLocalFile() for url in event.mimeData().urls()
            if url.isLocalFile() and pathlib.Path(url.toLocalFile()).suffix.lower() in AudioFileList.AUDIO_EXTENSIONS
        ]
        if paths:
            event.acceptProposedAction()
            self.audio_list.add_paths(paths)
        else:
            event.ignore()

    def log_msg(self, msg):
        self.log_edit.log(msg)

    def _show_error(self, title: str, content: str):
        self.log_msg(f"{tr('error_prefix')}: {content}")
        InfoBar.error(
            title=title, content=content, orient=Qt.Horizontal, isClosable=True,
            position=InfoBarPosition.TOP, duration=5000, parent=self,
        )

    def _on_bpm_detect_started(self, path: str):
        self.log_msg(tr("bpm_detecting", f=pathlib.Path(path).name))

    def _on_bpm_detected(self, bpm: float, path: str):
        msg = tr("bpm_detected", f=pathlib.Path(path).name, bpm=f"{bpm:.2f}")
        self.log_msg(msg)
        InfoBar.success(
            title=tr("bpm_detect_title"),
            content=msg,
            orient=Qt.Horizontal,
            isClosable=True,
            position=InfoBarPosition.TOP,
            duration=3500,
            parent=self,
        )

    def _on_bpm_detect_failed(self, error: str, path: str):
        msg = tr("bpm_failed", f=pathlib.Path(path).name, err=error)
        self._show_error(tr("bpm_detect_title"), msg)

    def _set_running_ui(self, running: bool):
        self.btn_run.setEnabled(not running)
        self.btn_stop.setEnabled(running)
        self.progress_ring.setVisible(running)
        if not running:
            self.run_status_label.setText("")

    def on_progress(self, current: int, total: int, filename: str):
        self.run_status_label.setText(tr("processing", i=current, n=total, f=filename))

    def on_stage_progress(self, stage: str, done: int, total: int, filename: str):
        """Stages sweep the queue, so the header tracks stage progress."""
        self.run_status_label.setText(
            tr("stage_status", s=tr(f"stage_{stage}"), i=done, n=total)
        )

    def apply_device_batch_defaults(self, device: str):
        # Apply conservative batch defaults only when the device actually
        # changes; never wipe a value the user persisted in global settings.
        if device == self._last_device:
            return
        self._last_device = device
        self.global_settings.apply_batch_defaults(batch=1, asr_batch=2)

    def update_lyrics_visibility(self):
        batch = hasattr(self, "audio_list") and self.audio_list.count() > 1
        enabled = self.cb_match_lyrics.isChecked() and not batch
        self.lyric_card.setVisible(enabled)
        self.lyric_title.setVisible(enabled)
        self.lyrics_edit.setVisible(enabled)

    def _lyric_output_setting_key(self, language: str):
        return f"lyric_output_mode_{language}"

    def _selected_language(self) -> str:
        return self.lang_combo.currentData() or "zh"

    def _chinese_asr_engine(self) -> str:
        return self.model_config.chinese_asr_engine()

    def _japanese_asr_engine(self) -> str:
        return self.model_config.japanese_asr_engine()

    def _japanese_g2p_engine(self) -> str:
        return self.model_config.japanese_g2p_engine()

    def _alignment_engine(self) -> str:
        return self.model_config.alignment_engine()

    def _refresh_lang_combo(self, keep_value: bool = False):
        fill_combo(self.lang_combo, TARGET_LANGUAGE_CHOICES, keep_value=keep_value)
        self.update_language_availability()

    def update_language_availability(self):
        """Update language combo options based on alignment engine compatibility.

        HubertFA (HFA) does not support Cantonese ('yue'). When HFA is active,
        'yue' is disabled in the dropdown. If 'yue' was currently selected,
        it automatically falls back to 'zh'.
        """
        is_hfa = self._alignment_engine() == "hfa"
        yue_idx = self.lang_combo.findData("yue")
        if yue_idx >= 0:
            self.lang_combo.setItemEnabled(yue_idx, not is_hfa)
            label = tr("lang_name_yue_disabled") if is_hfa else tr("lang_name_yue")
            self.lang_combo.setItemText(yue_idx, label)
        if is_hfa and self._selected_language() == "yue":
            zh_idx = self.lang_combo.findData("zh")
            self.lang_combo.setCurrentIndex(max(0, zh_idx))
            self.update_lyric_output_options()

    def _on_language_changed(self, *_args):
        if self._selected_language() == "yue" and self._alignment_engine() == "hfa":
            zh_idx = self.lang_combo.findData("zh")
            if zh_idx >= 0 and self.lang_combo.currentIndex() != zh_idx:
                self.lang_combo.setCurrentIndex(zh_idx)
                return
        self.update_lyric_output_options()

    def _pinyin_output_locked(self) -> bool:
        """PinyinASR can only emit pinyin, so hanzi output is unavailable."""
        return self._selected_language() == "zh" and self._chinese_asr_engine() == "pinyin"

    def save_lyric_output_preference(self, *_args):
        language = self._selected_language()
        value = self.lyric_output_combo.currentData()
        if value:
            self.global_settings.settings.setValue(self._lyric_output_setting_key(language), value)

    def update_lyric_output_enabled_state(self):
        enabled = self.cb_output_lyrics.isChecked()
        locked = self._pinyin_output_locked()
        self.lyric_output_label.setEnabled(enabled)
        self.lyric_output_combo.setEnabled(enabled and not locked)
        if locked:
            hint = tr("lyric_output_locked_hint")
            self.lyric_output_combo.setToolTip(hint)
            self.lyric_output_label.setToolTip(hint)
        else:
            self.lyric_output_combo.setToolTip("")
            self.lyric_output_label.setToolTip("")

    def on_output_lyrics_changed(self, enabled: bool):
        self.global_settings.settings.setValue("output_lyrics", enabled)
        self.update_lyric_output_enabled_state()

    def on_match_lyrics_changed(self, enabled: bool):
        self.global_settings.settings.setValue("enable_lyrics_match", enabled)
        self.update_lyrics_visibility()

    def on_game_first_changed(self, enabled: bool):
        self.global_settings.settings.setValue("game_first", enabled)

    def get_export_format(self) -> str:
        return self.export_format_combo.currentData() or "mid"

    def _initial_export_format_value(self) -> str:
        """Load the selected format, migrating the former export switches."""
        saved_format = str(self.global_settings.settings.value("export_format", "")).strip().lower()
        return saved_format if saved_format in {"mid", "ustx", "vsqx", "svp"} else "mid"

    def on_export_format_changed(self, *_args):
        self.global_settings.settings.setValue("export_format", self.get_export_format())
        self._update_pitch_curve_enabled()

    def _update_pitch_curve_enabled(self):
        enabled = self.get_export_format() in {"ustx", "vsqx", "svp"}
        self.pitch_curve_label.setEnabled(enabled)
        self.cb_pitch_curve.setEnabled(enabled)

    def _initial_quantization_mode(self) -> str:
        if self.global_settings is None:
            return "smart"
        saved = str(self.global_settings.settings.value("quantization_mode", "smart")).strip().lower()
        return saved if saved in {"smart", "simple"} else "smart"

    def on_quantization_mode_changed(self, *_args):
        if self.global_settings is not None:
            mode = self.quantize_mode_combo.currentData() or "smart"
            self.global_settings.settings.setValue("quantization_mode", mode)
        self._update_simplicity_enabled()

    def _initial_quant_simplicity(self) -> float:
        """Saved beat-pull strength, snapped to a known slider level."""
        if self.global_settings is None:
            return 0.0
        try:
            saved = float(self.global_settings.settings.value("quant_simplicity", 0.0))
        except (TypeError, ValueError):
            saved = 0.0
        return saved if saved in QUANT_SIMPLICITY_LEVELS else 0.0

    def on_quant_simplicity_changed(self, index: int):
        level = QUANT_SIMPLICITY_LEVELS[max(0, min(int(index), len(QUANT_SIMPLICITY_LEVELS) - 1))]
        self.simplicity_value_label.setText(f"{level:.1f}")
        if self.global_settings is not None:
            self.global_settings.settings.setValue("quant_simplicity", float(level))

    def _update_simplicity_enabled(self, *_args):
        # The beat-pull strength only shapes the smart quantizer, which only
        # runs when a quantization step is selected at all.
        smart = (self.quantize_mode_combo.currentData() or "smart") == "smart"
        enabled = smart and int(self.quantize_combo.currentData() or 0) > 0
        self.simplicity_slider.setEnabled(enabled)
        self.simplicity_value_label.setEnabled(enabled)

    def _initial_quantization_step(self) -> int:
        if self.global_settings is None:
            return 0
        try:
            saved = int(self.global_settings.settings.value("quantization_step", 0))
        except (ValueError, TypeError):
            saved = 0
        valid_steps = {choice[0] for choice in QUANT_STEP_CHOICES}
        return saved if saved in valid_steps else 0

    def on_quantization_step_changed(self, *_args):
        if self.global_settings is not None:
            step = self.quantize_combo.currentData()
            if step is None:
                step = 0
            self.global_settings.settings.setValue("quantization_step", int(step))
        self._update_simplicity_enabled()

    def update_lyric_output_options(self, *_args):
        language = self._selected_language()
        locked = self._pinyin_output_locked()
        choices = [
            (value, key)
            for value, key in LYRIC_OUTPUT_BY_LANGUAGE.get(language, LYRIC_OUTPUT_BY_LANGUAGE["zh"])
            if not locked or value == "pinyin"
        ]
        saved_value = str(self.global_settings.settings.value(
            self._lyric_output_setting_key(language),
            DEFAULT_LYRIC_OUTPUT.get(language, "hanzi"),
        ))

        self._fill_combo(self.lyric_output_combo, choices)
        values = [value for value, _ in choices]
        if saved_value not in values:
            saved_value = "pinyin" if locked else DEFAULT_LYRIC_OUTPUT.get(language, "hanzi")
        index = self.lyric_output_combo.findData(saved_value)
        self.lyric_output_combo.setCurrentIndex(max(0, index))

        self.save_lyric_output_preference()
        self.update_lyric_output_enabled_state()

    def get_lyric_output_mode(self):
        return self.lyric_output_combo.currentData() or DEFAULT_LYRIC_OUTPUT.get(self._selected_language(), "hanzi")

    def browse_dir(self, line_edit):
        dir_path = QFileDialog.getExistingDirectory(self, tr("choose_folder_dialog"), line_edit.text())
        if dir_path:
            line_edit.setText(dir_path)

    def _on_batch_mode_setting_changed(self, enabled: bool):
        if self._is_running:
            self.audio_list.batch_mode = enabled
            return
        self.audio_list.set_batch_mode(enabled)

    def add_audio_files(self):
        batch_enabled = True
        if self.global_settings is not None and hasattr(self.global_settings, "enable_batch_mode"):
            batch_enabled = self.global_settings.enable_batch_mode()

        filter_str = "Audio Files (*.wav *.m4a *.flac *.mp3 *.ogg *.opus *.wma *.webm *.aif *.aiff)"
        if batch_enabled:
            files, _ = QFileDialog.getOpenFileNames(
                self, tr("pick_files_dialog"), "", filter_str
            )
        else:
            file, _ = QFileDialog.getOpenFileName(
                self, tr("pick_files_dialog"), "", filter_str
            )
            files = [file] if file else []
        if files:
            self.audio_list.add_paths(files)

    def clear_audio_files(self):
        self.audio_list.clear_all()

    def _update_batch_mode(self):
        """Single file keeps the panels; more than one file in the list enters
        batch mode: panels hide and the list grows to fill the freed space."""
        file_count = self.audio_list.count()
        batch = file_count > 1
        self._combo_card.setVisible(not batch)
        self._output_card.setVisible(not batch)
        self.update_lyrics_visibility()
        self.audio_list.setMaximumHeight(16777215 if batch else 40)  # unclamped in batch mode
        self.audio_list.setMinimumHeight(160 if batch else 40)
        if batch:
            self.run_status_label.setText(tr("batch_mode", n=file_count))
        elif not self._is_running:
            self.run_status_label.setText("")

    def _current_base_values(self) -> dict:
        """Snapshot every parameter the main UI currently controls.

        All entries are backend values; the per-file dialog round-trips them
        without any display-text conversion.
        """
        batch = hasattr(self, "audio_list") and self.audio_list.count() > 1
        return {
            "slicing_method": self.slicing_combo.currentData(),
            "language": self.lang_combo.currentData() or "zh",
            "lyric_output": self.lyric_output_combo.currentData() or "hanzi",
            "device": self.device_combo.currentText(),
            "match_lyrics": False if batch else self.cb_match_lyrics.isChecked(),
            "original_lyrics": "" if batch else self.lyrics_edit.toPlainText().strip(),
            "export_format": self.get_export_format(),
            "output_lyrics": self.cb_output_lyrics.isChecked(),
            "pitch_curve": self.cb_pitch_curve.isChecked(),
            "game_first": self.cb_game_first.isChecked(),
            "tempo": self.tempo_spin.value(),
            "quantization_step": self.quantize_combo.currentData(),
            "quantization_mode": self.quantize_mode_combo.currentData(),
            "quant_simplicity": self._initial_quant_simplicity(),
            "batch_size": self.global_settings.batch_size(),
            "asr_batch_size": self.global_settings.asr_batch_size(),
            "output_dir": self.save_dir_edit.text(),
            "chinese_asr_engine": self._chinese_asr_engine(),
            "japanese_asr_engine": self._japanese_asr_engine(),
            "alignment_engine": self.model_config.alignment_engine(),
            "japanese_g2p_engine": self._japanese_g2p_engine(),
            "devices": VISIBLE_RUNTIME_DEVICE_CHOICES,
            "slice_min_sec": self.global_settings.slice_min_sec(),
            "slice_max_sec": self.global_settings.slice_max_sec(),
            "output_formats_extra": self.global_settings.extra_output_formats(),
            "pitch_format": self.global_settings.pitch_format(),
            "round_pitch": self.global_settings.round_pitch(),
            "seg_threshold": self.global_settings.seg_threshold(),
            "seg_radius": self.global_settings.seg_radius(),
            "est_threshold": self.global_settings.est_threshold(),
        }

    def _open_file_settings(self, filename: str):
        from gui.file_settings_dialog import FileSettingsDialog

        base = dict(self._current_base_values())
        saved = self.audio_list.file_settings.get(filename)
        if saved:
            base.update({k: v for k, v in saved.items() if k in base})
        dialog = FileSettingsDialog(filename, base, self)
        if dialog.exec():
            self.audio_list.file_settings[filename] = dialog.values()
            self.log_msg(f"{filename}: {tr('file_settings')} {tr('apply')}")

    def _build_file_config(self, filename: str, base: dict, ts_list: list, overrides: dict | None) -> PipelineConfig:
        """Build a PipelineConfig for one file, applying its saved overrides."""
        values = dict(base)
        if overrides:
            values.update(overrides)
        export_format = values["export_format"]
        output_formats = [export_format, *values["output_formats_extra"]]
        save_dir = values["output_dir"]
        if not os.path.exists(save_dir):
            try:
                os.makedirs(save_dir)
                self.log_msg(tr("info_dir_created", dir=save_dir))
            except Exception as e:
                self._show_error(tr("err_dir_create"), str(e))
                raise ValueError(f"cannot create save dir: {save_dir}") from e
        elif not os.path.isdir(save_dir):
            self._show_error(tr("err_cannot_start"), tr("err_dir_not_dir"))
            raise ValueError(f"save path is not a directory: {save_dir}")

        return PipelineConfig(
            audio_path="",  # set per-file in worker
            output_filename="",  # set per-file in worker
            output_dir=pathlib.Path(save_dir),
            game_model_dir=self.model_config.model_path("game_model"),
            hfa_model_dir=self.model_config.model_path("hfa_model"),
            asr_model_path=self.model_config.model_path("asr_model"),
            device=normalize_runtime_device(values["device"]),
            language=values["language"],
            ts=ts_list,
            lyric_output_mode=values["lyric_output"],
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
            rmvpe_model_path=self.model_config.model_path("rmvpe_model"),
            phoneme_asr_model_path=self.model_config.model_path("phoneme_asr_model"),
            pinyin_asr_model_path=self.model_config.model_path("pinyin_asr_model"),
            chinese_asr_engine=values.get("chinese_asr_engine", "qwen"),
            japanese_asr_engine=values.get("japanese_asr_engine", "romaji"),
            alignment_engine=values.get("alignment_engine", "hfa"),
            japanese_g2p_engine=values.get("japanese_g2p_engine", "kashi-g2p-onnx"),
            kashi_g2p_model_path=self.model_config.model_path("kashi_g2p_model"),
            tifa_model_path=self.model_config.model_path("tifa_model"),
        )

    def run_pipeline(self):
        if not HYBRID_AVAILABLE:
            self.log_msg(tr("err_hybrid"))
            return

        # Batch mode runs the current selection; otherwise every file in the list.
        audio_files = self.audio_list.selected_paths() or self.audio_list.all_paths()
        if not audio_files:
            self._show_error(tr("err_cannot_start"), tr("err_no_audio"))
            return

        base = self._current_base_values()
        ts_list = t0_nstep_to_ts(
            self.global_settings.t0(),
            self.global_settings.nsteps(),
        )
        try:
            validate_slice_bounds(base["slice_min_sec"], base["slice_max_sec"])
        except ValueError as exc:
            self.log_msg(f"Error: invalid slice duration settings: {exc}")
            return

        tasks: list[tuple[PipelineConfig, str]] = []
        try:
            for filename in audio_files:
                config = self._build_file_config(
                    filename, base, ts_list, self.audio_list.file_settings.get(filename)
                )
                tasks.append((config, filename))
        except ValueError:
            return  # error already reported

        self.log_edit.clear()
        self._set_running_ui(True)
        self.run_status_label.setText(tr("preparing", n=len(tasks)))
        self.worker = WorkerThread(tasks)
        self.worker.log_signal.connect(self.log_msg)
        self.worker.progress_signal.connect(self.on_progress)
        self.worker.stage_progress_signal.connect(self.on_stage_progress)
        self.worker.finished_signal.connect(self.on_finished)
        self.worker.error_signal.connect(self.on_error)
        self.worker.start()

    def stop_pipeline(self):
        if self.worker:
            self.worker.stop()
            self.run_status_label.setText(tr("stopping"))
            InfoBar.warning(
                title=tr("stop_requested_title"), content=tr("stop_requested_body"), orient=Qt.Horizontal,
                isClosable=True, position=InfoBarPosition.TOP, duration=3000, parent=self,
            )
            if self.worker.isRunning():
                self.log_msg(tr("stop_hint"))

    def is_running(self) -> bool:
        return self.worker is not None and self.worker.isRunning()

    def request_stop(self) -> None:
        if self.worker is not None:
            self.worker.stop()

    def wait_for_worker(self, timeout_ms: int) -> bool:
        """True when the worker thread finished within the timeout."""
        return self.worker is not None and self.worker.wait(timeout_ms)

    def on_worker_settled(self, callback) -> None:
        """Invoke callback once the current worker thread has finished."""
        if self.worker is not None:
            self.worker.finished.connect(callback)

    def on_finished(self, msg):
        self.log_msg(msg)
        self._set_running_ui(False)
        InfoBar.success(
            title=tr("done_title"), content=msg, orient=Qt.Horizontal, isClosable=True,
            position=InfoBarPosition.TOP, duration=6000, parent=self,
        )
        try:
            save_dir_path = self.save_dir_edit.text()
            if os.path.exists(save_dir_path):
                from PySide6.QtGui import QDesktopServices
                from PySide6.QtCore import QUrl
                QDesktopServices.openUrl(QUrl.fromLocalFile(save_dir_path))
        except Exception as e:
            self.log_msg(f"Cannot open output folder: {e}")

    def on_error(self, msg):
        self.log_msg(msg)
        self._set_running_ui(False)
        InfoBar.error(
            title=tr("fail_title"), content=tr("fail_body"), orient=Qt.Horizontal,
            isClosable=True, position=InfoBarPosition.TOP, duration=6000, parent=self,
        )
