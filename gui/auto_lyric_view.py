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
from gui.auto_lyric_view_ui import build_auto_lyric_view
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
from gui.pipeline_config_builder import build_pipeline_config, snapshot_base_values
from inference.device_utils import VISIBLE_RUNTIME_DEVICE_CHOICES


class AutoLyricInterface(ScrollArea):
    def __init__(self, global_settings, model_config, parent=None):
        super().__init__(parent=parent)
        self.global_settings = global_settings
        self.model_config = model_config
        self._tr_bindings: list = []
        build_auto_lyric_view(self)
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
        return snapshot_base_values(self)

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
        return build_pipeline_config(self, filename, base, ts_list, overrides)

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
