"""Timbre Shape Analyzer desktop application.

This app studies how timbre appears in waveform, spectrum, and spectrogram
views. Timbre is not determined by waveform shape alone; harmonic structure,
spectral envelope, phase, noise, attack/decay behavior, and time evolution all
matter.
"""

from __future__ import annotations

import math
import os
import sys
import traceback
from typing import Any, Dict, Optional

import numpy as np

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QFont, QPalette
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSplitter,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

import audio_analysis as analysis

try:
    import soundfile as sf

    SOUNDFILE_ERROR = None
except Exception as exc:  # pragma: no cover - depends on local install
    sf = None
    SOUNDFILE_ERROR = exc

try:
    import sounddevice as sd

    SOUNDDEVICE_ERROR = None
except Exception as exc:  # pragma: no cover - depends on local install/device
    sd = None
    SOUNDDEVICE_ERROR = exc


PLOT_BG = "#0b0f14"
AX_BG = "#111821"
FG = "#dce6f1"
MUTED = "#8794a5"
GRID = "#293444"
WAVE = "#4cc9f0"
LOCAL = "#f2b84b"
SPECTRUM = "#76e39a"
REFERENCE = "#e56b6f"
FUNDAMENTAL = "#ffdf5d"
HARMONIC = "#ffffff"


def install_dark_palette(app: QApplication) -> None:
    """Use a native Qt dark palette rather than web technologies."""
    app.setStyle("Fusion")
    palette = QPalette()
    palette.setColor(QPalette.Window, QColor(17, 21, 28))
    palette.setColor(QPalette.WindowText, QColor(225, 232, 240))
    palette.setColor(QPalette.Base, QColor(10, 13, 18))
    palette.setColor(QPalette.AlternateBase, QColor(23, 29, 38))
    palette.setColor(QPalette.ToolTipBase, QColor(225, 232, 240))
    palette.setColor(QPalette.ToolTipText, QColor(10, 13, 18))
    palette.setColor(QPalette.Text, QColor(225, 232, 240))
    palette.setColor(QPalette.Button, QColor(31, 39, 51))
    palette.setColor(QPalette.ButtonText, QColor(225, 232, 240))
    palette.setColor(QPalette.BrightText, QColor(255, 255, 255))
    palette.setColor(QPalette.Highlight, QColor(76, 201, 240))
    palette.setColor(QPalette.HighlightedText, QColor(8, 12, 18))
    app.setPalette(palette)


def format_value(value: Any, unit: str = "", decimals: int = 3) -> str:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if math.isinf(numeric):
        return f"infinity{unit}"
    if not math.isfinite(numeric):
        return "n/a"
    if decimals == 0:
        text = f"{numeric:,.0f}"
    elif abs(numeric) >= 1000:
        text = f"{numeric:,.2f}"
    elif abs(numeric) >= 10:
        text = f"{numeric:.2f}"
    else:
        text = f"{numeric:.{decimals}f}"
    return f"{text}{unit}"


class TimbreShapeAnalyzer(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Timbre Shape Analyzer")
        self.resize(1500, 900)

        self.signal: Optional[np.ndarray] = None
        self.sample_rate = 44100
        self.selected_time = 0.0
        self.source_name = "No audio loaded"
        self.current_analysis: Optional[Dict[str, Any]] = None
        self.compare_snapshot: Optional[Dict[str, Any]] = None

        self.record_stream = None
        self.record_buffer = []
        self.recording_active = False
        self.recording_status = ""

        self._build_ui()
        self._connect_signals()
        self.draw_empty_plots()
        self.update_readout(None)

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QVBoxLayout(central)
        main_layout.setContentsMargins(10, 10, 10, 10)
        main_layout.setSpacing(8)

        controls = QWidget()
        controls_layout = QGridLayout(controls)
        controls_layout.setContentsMargins(0, 0, 0, 0)
        controls_layout.setHorizontalSpacing(8)
        controls_layout.setVerticalSpacing(6)

        self.open_button = QPushButton("Open Audio File")
        self.record_button = QPushButton("Record Microphone")
        self.stop_button = QPushButton("Stop Recording")
        self.stop_button.setEnabled(False)
        self.analyze_button = QPushButton("Analyze")
        self.compare_checkbox = QCheckBox("Compare Mode")

        self.fft_size_combo = QComboBox()
        self.fft_size_combo.addItems(
            ["1024", "2048", "4096", "8192", "16384", "32768"]
        )
        self.fft_size_combo.setCurrentText("4096")

        self.frequency_range_combo = QComboBox()
        self.frequency_range_combo.addItems(
            [
                "0-1000 Hz",
                "0-5000 Hz",
                "0-10000 Hz",
                "0-20000 Hz",
                "Full range up to Nyquist frequency",
            ]
        )
        self.frequency_range_combo.setCurrentText("0-5000 Hz")

        self.window_type_combo = QComboBox()
        self.window_type_combo.addItems(["Hann", "Hamming", "Blackman", "Rectangular"])

        self.local_mode_combo = QComboBox()
        self.local_mode_combo.addItems(
            [
                "Fixed FFT window",
                "Auto cycles based on estimated fundamental frequency",
            ]
        )

        self.cycles_spin = QSpinBox()
        self.cycles_spin.setRange(1, 32)
        self.cycles_spin.setValue(4)
        self.cycles_spin.setSuffix(" cycles")

        self.tone_type_combo = QComboBox()
        self.tone_type_combo.addItems(
            [
                "Sine wave",
                "Square wave",
                "Sawtooth wave",
                "Triangle wave",
                "White noise",
                "Distorted sine wave",
                "FM tone",
                "Additive harmonic tone",
            ]
        )

        self.tone_frequency_spin = QDoubleSpinBox()
        self.tone_frequency_spin.setRange(1.0, 20000.0)
        self.tone_frequency_spin.setDecimals(2)
        self.tone_frequency_spin.setValue(440.0)
        self.tone_frequency_spin.setSuffix(" Hz")

        self.tone_duration_spin = QDoubleSpinBox()
        self.tone_duration_spin.setRange(0.05, 30.0)
        self.tone_duration_spin.setDecimals(2)
        self.tone_duration_spin.setValue(2.0)
        self.tone_duration_spin.setSuffix(" s")

        self.generate_button = QPushButton("Generate")

        self.record_duration_spin = QDoubleSpinBox()
        self.record_duration_spin.setRange(0.25, 60.0)
        self.record_duration_spin.setDecimals(2)
        self.record_duration_spin.setValue(3.0)
        self.record_duration_spin.setSuffix(" s")

        row = 0
        controls_layout.addWidget(self.open_button, row, 0)
        controls_layout.addWidget(self.record_button, row, 1)
        controls_layout.addWidget(self.stop_button, row, 2)
        controls_layout.addWidget(QLabel("Record duration"), row, 3)
        controls_layout.addWidget(self.record_duration_spin, row, 4)
        controls_layout.addWidget(self.analyze_button, row, 5)
        controls_layout.addWidget(self.compare_checkbox, row, 6)

        row = 1
        controls_layout.addWidget(QLabel("FFT size"), row, 0)
        controls_layout.addWidget(self.fft_size_combo, row, 1)
        controls_layout.addWidget(QLabel("Frequency range"), row, 2)
        controls_layout.addWidget(self.frequency_range_combo, row, 3)
        controls_layout.addWidget(QLabel("Window"), row, 4)
        controls_layout.addWidget(self.window_type_combo, row, 5)
        controls_layout.addWidget(QLabel("Local view"), row, 6)
        controls_layout.addWidget(self.local_mode_combo, row, 7)
        controls_layout.addWidget(QLabel("Cycles"), row, 8)
        controls_layout.addWidget(self.cycles_spin, row, 9)

        row = 2
        controls_layout.addWidget(QLabel("Generate Test Tone"), row, 0)
        controls_layout.addWidget(self.tone_type_combo, row, 1)
        controls_layout.addWidget(QLabel("Frequency"), row, 2)
        controls_layout.addWidget(self.tone_frequency_spin, row, 3)
        controls_layout.addWidget(QLabel("Duration"), row, 4)
        controls_layout.addWidget(self.tone_duration_spin, row, 5)
        controls_layout.addWidget(self.generate_button, row, 6)

        main_layout.addWidget(controls)

        self.figure = Figure(figsize=(11, 7), dpi=100, facecolor=PLOT_BG)
        self.canvas = FigureCanvas(self.figure)
        self.canvas.setMinimumSize(900, 600)

        plot_container = QWidget()
        plot_layout = QVBoxLayout(plot_container)
        plot_layout.setContentsMargins(0, 0, 0, 0)
        plot_layout.addWidget(self.canvas)

        readout_container = QWidget()
        readout_layout = QVBoxLayout(readout_container)
        readout_layout.setContentsMargins(8, 0, 0, 0)
        readout_title = QLabel("Numerical Analysis")
        readout_title.setFont(QFont("Segoe UI", 11, QFont.Bold))
        self.readout = QPlainTextEdit()
        self.readout.setReadOnly(True)
        self.readout.setLineWrapMode(QPlainTextEdit.NoWrap)
        self.readout.setFont(QFont("Consolas", 9))
        self.readout.setMinimumWidth(390)
        readout_layout.addWidget(readout_title)
        readout_layout.addWidget(self.readout)

        splitter = QSplitter(Qt.Horizontal)
        splitter.addWidget(plot_container)
        splitter.addWidget(readout_container)
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([1050, 420])
        main_layout.addWidget(splitter, stretch=1)

        self.status_label = QLabel("Load, record, or generate audio to begin.")
        self.status_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        main_layout.addWidget(self.status_label)

    def _connect_signals(self) -> None:
        self.open_button.clicked.connect(self.open_audio_file)
        self.record_button.clicked.connect(self.start_recording)
        self.stop_button.clicked.connect(self.stop_recording)
        self.analyze_button.clicked.connect(self.analyze_current_time)
        self.generate_button.clicked.connect(self.generate_test_tone)
        self.compare_checkbox.toggled.connect(self.toggle_compare_mode)
        self.canvas.mpl_connect("button_press_event", self.on_plot_click)

        for widget in (
            self.fft_size_combo,
            self.frequency_range_combo,
            self.window_type_combo,
            self.local_mode_combo,
        ):
            widget.currentTextChanged.connect(self.reanalyze_if_ready)
        self.cycles_spin.valueChanged.connect(self.reanalyze_if_ready)

    def show_error(self, title: str, message: str, details: str = "") -> None:
        if details:
            message = f"{message}\n\nDetails:\n{details}"
        QMessageBox.critical(self, title, message)

    def fft_size(self) -> int:
        return int(self.fft_size_combo.currentText())

    def frequency_limit(self) -> float:
        nyquist = self.sample_rate / 2.0
        text = self.frequency_range_combo.currentText()
        mapping = {
            "0-1000 Hz": 1000.0,
            "0-5000 Hz": 5000.0,
            "0-10000 Hz": 10000.0,
            "0-20000 Hz": 20000.0,
        }
        return min(mapping.get(text, nyquist), nyquist)

    def duration(self) -> float:
        if self.signal is None or self.sample_rate <= 0:
            return 0.0
        return len(self.signal) / self.sample_rate

    def set_signal(self, data: np.ndarray, sample_rate: int, source_name: str) -> None:
        if self.compare_checkbox.isChecked() and self.current_analysis:
            if self.compare_snapshot is None:
                self.compare_snapshot = self.snapshot_analysis(self.current_analysis)
        elif not self.compare_checkbox.isChecked():
            self.compare_snapshot = None

        self.signal = analysis.normalize_signal(data)
        self.sample_rate = int(sample_rate)
        self.source_name = source_name
        self.selected_time = min(max(0.0, self.duration() * 0.25), 0.05)
        if self.duration() > 0:
            self.selected_time = min(self.selected_time, self.duration())
        self.analyze_selected_time(self.selected_time)

    def open_audio_file(self) -> None:
        if sf is None:
            self.show_error(
                "Audio Loading Unavailable",
                "The soundfile package could not be imported.",
                str(SOUNDFILE_ERROR),
            )
            return

        path, _ = QFileDialog.getOpenFileName(
            self,
            "Open Audio File",
            "",
            "Audio Files (*.wav *.flac *.ogg);;All Files (*)",
        )
        if not path:
            return

        try:
            data, sample_rate = sf.read(path, always_2d=False)
            note = ""
            if np.asarray(data).ndim > 1:
                data = np.asarray(data)[:, 0]
                note = " Stereo file loaded; using channel 1."
            self.set_signal(data, sample_rate, os.path.basename(path))
            self.status_label.setText(f"Loaded {path}.{note}")
        except Exception as exc:
            self.show_error(
                "Could Not Load Audio",
                "The selected file could not be loaded.",
                f"{exc}\n\n{traceback.format_exc()}",
            )

    def start_recording(self) -> None:
        if sd is None:
            self.show_error(
                "Recording Unavailable",
                "The sounddevice package or an input device is unavailable.",
                str(SOUNDDEVICE_ERROR),
            )
            return
        if self.recording_active:
            return

        self.record_buffer = []
        self.recording_status = ""
        try:
            self.record_stream = sd.InputStream(
                samplerate=44100,
                channels=1,
                dtype="float32",
                callback=self.recording_callback,
            )
            self.record_stream.start()
            self.recording_active = True
            self.record_button.setEnabled(False)
            self.stop_button.setEnabled(True)
            duration_ms = int(self.record_duration_spin.value() * 1000)
            QTimer.singleShot(duration_ms, self.stop_recording)
            self.status_label.setText("Recording microphone at 44100 Hz...")
        except Exception as exc:
            self.record_stream = None
            self.recording_active = False
            self.record_button.setEnabled(True)
            self.stop_button.setEnabled(False)
            self.show_error(
                "Could Not Start Recording",
                "Microphone recording could not be started.",
                f"{exc}\n\n{traceback.format_exc()}",
            )

    def recording_callback(self, indata, frames, time_info, status) -> None:
        if status:
            self.recording_status = str(status)
        if indata is not None and len(indata):
            self.record_buffer.append(np.asarray(indata[:, 0], dtype=np.float64).copy())

    def stop_recording(self) -> None:
        if not self.recording_active:
            return
        stream = self.record_stream
        self.record_stream = None
        self.recording_active = False
        self.record_button.setEnabled(True)
        self.stop_button.setEnabled(False)

        try:
            if stream is not None:
                stream.stop()
                stream.close()
        except Exception:
            pass

        if not self.record_buffer:
            self.show_error("Recording Empty", "No microphone samples were captured.")
            return

        data = np.concatenate(self.record_buffer)
        self.set_signal(data, 44100, "Microphone recording")
        suffix = f" Status: {self.recording_status}" if self.recording_status else ""
        self.status_label.setText(
            f"Recorded {format_value(len(data) / 44100, ' s', 2)} at 44100 Hz.{suffix}"
        )

    def generate_test_tone(self) -> None:
        tone_type = self.tone_type_combo.currentText()
        frequency = self.tone_frequency_spin.value()
        duration = self.tone_duration_spin.value()
        try:
            tone = analysis.generate_test_tone(tone_type, frequency, duration, 44100)
            self.set_signal(tone, 44100, tone_type)
            self.status_label.setText(
                f"Generated {tone_type} at {format_value(frequency, ' Hz', 2)}."
            )
        except Exception as exc:
            self.show_error(
                "Could Not Generate Tone",
                "The selected test tone could not be generated.",
                f"{exc}\n\n{traceback.format_exc()}",
            )

    def toggle_compare_mode(self, checked: bool) -> None:
        if checked:
            if self.current_analysis:
                self.compare_snapshot = self.snapshot_analysis(self.current_analysis)
                self.status_label.setText(
                    "Compare reference captured from current analysis."
                )
            else:
                self.status_label.setText(
                    "Compare mode is on. Analyze audio to create a reference."
                )
        else:
            self.compare_snapshot = None
            self.status_label.setText("Compare mode is off.")
        if self.current_analysis:
            self.draw_all(self.current_analysis)

    def snapshot_analysis(self, data: Dict[str, Any]) -> Dict[str, Any]:
        snapshot: Dict[str, Any] = {}
        for key, value in data.items():
            if isinstance(value, np.ndarray):
                snapshot[key] = value.copy()
            else:
                snapshot[key] = value
        return snapshot

    def reanalyze_if_ready(self, *args) -> None:
        if self.signal is not None:
            self.analyze_selected_time(self.selected_time)

    def analyze_current_time(self) -> None:
        if self.signal is None:
            self.show_error(
                "No Audio Loaded",
                "Open a file, record audio, or generate a test tone first.",
            )
            return
        self.analyze_selected_time(self.selected_time)

    def on_plot_click(self, event) -> None:
        if self.signal is None or event.inaxes is not self.ax_full:
            return
        if event.xdata is None:
            return
        self.analyze_selected_time(float(event.xdata))

    def analyze_selected_time(self, selected_time: float) -> None:
        if self.signal is None:
            self.draw_empty_plots()
            self.update_readout(None)
            return

        duration = self.duration()
        self.selected_time = min(max(0.0, selected_time), max(0.0, duration))
        fft_size = self.fft_size()

        fixed_window, _, _ = analysis.extract_fixed_window(
            self.signal, self.sample_rate, self.selected_time, fft_size
        )
        estimated_f0 = analysis.estimate_fundamental_autocorrelation(
            fixed_window, self.sample_rate
        )

        local_mode = self.local_mode_combo.currentText()
        used_auto_cycles = local_mode.startswith("Auto") and np.isfinite(estimated_f0)
        if used_auto_cycles:
            local_window, _, _ = analysis.extract_cycles_window(
                self.signal,
                self.sample_rate,
                self.selected_time,
                estimated_f0,
                self.cycles_spin.value(),
            )
        else:
            local_window = fixed_window

        # There is no strict frequency spectrum at a single instant. The
        # spectrum below is computed from this short local window.
        windowed = analysis.apply_analysis_window(
            local_window, self.window_type_combo.currentText()
        )
        freqs, magnitude = analysis.compute_spectrum(windowed, self.sample_rate)
        peak_frequency, peak_magnitude = analysis.find_peak_frequency(freqs, magnitude)
        harmonics = analysis.find_harmonic_peaks(freqs, magnitude, estimated_f0, 10)
        centroid = analysis.compute_spectral_centroid(freqs, magnitude)
        bandwidth = analysis.compute_spectral_bandwidth(freqs, magnitude, centroid)
        rolloff = analysis.compute_spectral_rolloff(freqs, magnitude)
        flatness = analysis.compute_spectral_flatness(magnitude)
        odd_even_ratio = analysis.compute_odd_even_harmonic_ratio(harmonics)
        hnr = analysis.compute_harmonic_to_noise_ratio(magnitude, harmonics)

        window_duration = len(local_window) / self.sample_rate
        frequency_resolution = (
            self.sample_rate / len(local_window) if len(local_window) else math.nan
        )
        if np.isfinite(estimated_f0) and estimated_f0 > 0:
            cycles_shown = window_duration * estimated_f0
            period_ms = 1000.0 / estimated_f0
        else:
            cycles_shown = math.nan
            period_ms = math.nan

        local_time_ms = (
            (np.arange(len(local_window)) - len(local_window) / 2.0)
            / self.sample_rate
            * 1000.0
        )

        self.current_analysis = {
            "source_name": self.source_name,
            "selected_time": self.selected_time,
            "sample_rate": self.sample_rate,
            "duration": duration,
            "fft_size": fft_size,
            "window_duration": window_duration,
            "frequency_resolution": frequency_resolution,
            "estimated_f0": estimated_f0,
            "period_ms": period_ms,
            "cycles_shown": cycles_shown,
            "peak_frequency": peak_frequency,
            "peak_magnitude": peak_magnitude,
            "rms": analysis.compute_rms(local_window),
            "peak_amplitude": analysis.compute_peak_amplitude(local_window),
            "crest_factor": analysis.compute_crest_factor(local_window),
            "zero_crossing_rate": analysis.compute_zero_crossing_rate(local_window),
            "spectral_centroid": centroid,
            "spectral_bandwidth": bandwidth,
            "spectral_rolloff": rolloff,
            "spectral_flatness": flatness,
            "odd_even_ratio": odd_even_ratio,
            "hnr": hnr,
            "harmonics": harmonics,
            "local_window": local_window,
            "local_time_ms": local_time_ms,
            "freqs": freqs,
            "magnitude": magnitude,
            "used_auto_cycles": used_auto_cycles,
        }

        self.draw_all(self.current_analysis)
        self.update_readout(self.current_analysis)
        self.status_label.setText(
            f"Analyzed {self.source_name} at {format_value(self.selected_time, ' s', 3)}."
        )

    def configure_axis(self, axis, title: str, xlabel: str, ylabel: str) -> None:
        axis.set_facecolor(AX_BG)
        axis.set_title(title, color=FG, fontsize=11, pad=8)
        axis.set_xlabel(xlabel, color=MUTED)
        axis.set_ylabel(ylabel, color=MUTED)
        axis.tick_params(colors=MUTED, labelsize=8)
        axis.grid(True, color=GRID, alpha=0.45, linewidth=0.7)
        for spine in axis.spines.values():
            spine.set_color(GRID)

    def draw_empty_plots(self) -> None:
        self.figure.clear()
        self.ax_full = self.figure.add_subplot(2, 2, 1)
        self.ax_local = self.figure.add_subplot(2, 2, 2)
        self.ax_spectrum = self.figure.add_subplot(2, 2, 3)
        self.ax_spectrogram = self.figure.add_subplot(2, 2, 4)
        self.configure_axis(self.ax_full, "Full waveform", "Time (s)", "Amplitude")
        self.configure_axis(
            self.ax_local, "Local waveform", "Time around cursor (ms)", "Amplitude"
        )
        self.configure_axis(self.ax_spectrum, "Frequency spectrum", "Hz", "Magnitude")
        self.configure_axis(
            self.ax_spectrogram, "Spectrogram", "Time (s)", "Frequency (Hz)"
        )
        for axis in (self.ax_full, self.ax_local, self.ax_spectrum, self.ax_spectrogram):
            axis.text(
                0.5,
                0.5,
                "No audio",
                color=MUTED,
                ha="center",
                va="center",
                transform=axis.transAxes,
            )
        self.figure.tight_layout(pad=2.0)
        self.canvas.draw_idle()

    def draw_all(self, data: Dict[str, Any]) -> None:
        self.figure.clear()
        self.ax_full = self.figure.add_subplot(2, 2, 1)
        self.ax_local = self.figure.add_subplot(2, 2, 2)
        self.ax_spectrum = self.figure.add_subplot(2, 2, 3)
        self.ax_spectrogram = self.figure.add_subplot(2, 2, 4)

        self.plot_full_waveform(data)
        self.plot_local_waveform(data)
        self.plot_spectrum(data)
        self.plot_spectrogram(data)

        self.figure.tight_layout(pad=2.0)
        self.canvas.draw_idle()

    def plot_full_waveform(self, data: Dict[str, Any]) -> None:
        self.configure_axis(self.ax_full, "Full waveform", "Time (s)", "Amplitude")
        if self.signal is None:
            return
        max_points = 70000
        stride = max(1, int(math.ceil(len(self.signal) / max_points)))
        samples = self.signal[::stride]
        times = np.arange(0, len(self.signal), stride) / self.sample_rate
        self.ax_full.plot(times, samples, color=WAVE, linewidth=0.75)
        self.ax_full.axvline(data["selected_time"], color=REFERENCE, linewidth=1.2)
        self.ax_full.set_xlim(0, max(self.duration(), 0.001))
        self.ax_full.set_ylim(-1.05, 1.05)

    def plot_local_waveform(self, data: Dict[str, Any]) -> None:
        self.configure_axis(
            self.ax_local, "Local waveform", "Time around cursor (ms)", "Amplitude"
        )
        reference = self.compare_snapshot
        if reference is not None:
            self.ax_local.plot(
                reference["local_time_ms"],
                reference["local_window"],
                color=REFERENCE,
                linewidth=0.9,
                alpha=0.7,
                label=f"Reference: {reference['source_name']}",
            )

        self.ax_local.plot(
            data["local_time_ms"],
            data["local_window"],
            color=LOCAL,
            linewidth=1.0,
            label=f"Current: {data['source_name']}",
        )
        self.ax_local.axvline(0, color=REFERENCE, linewidth=1.0, alpha=0.8)
        if len(data["local_time_ms"]) > 0:
            self.ax_local.set_xlim(data["local_time_ms"][0], data["local_time_ms"][-1])
        peak = max(0.05, float(np.max(np.abs(data["local_window"]))) if len(data["local_window"]) else 1.0)
        self.ax_local.set_ylim(-peak * 1.15, peak * 1.15)
        self.ax_local.legend(loc="upper right", fontsize=8, facecolor=AX_BG, labelcolor=FG)

    def plot_spectrum(self, data: Dict[str, Any]) -> None:
        self.configure_axis(self.ax_spectrum, "Frequency spectrum", "Hz", "Magnitude")
        limit = self.frequency_limit()

        reference = self.compare_snapshot
        if reference is not None:
            ref_mask = reference["freqs"] <= limit
            self.ax_spectrum.plot(
                reference["freqs"][ref_mask],
                reference["magnitude"][ref_mask],
                color=REFERENCE,
                linewidth=0.9,
                alpha=0.72,
                label=f"Reference: {reference['source_name']}",
            )

        mask = data["freqs"] <= limit
        self.ax_spectrum.plot(
            data["freqs"][mask],
            data["magnitude"][mask],
            color=SPECTRUM,
            linewidth=1.0,
            label=f"Current: {data['source_name']}",
        )

        estimated_f0 = data["estimated_f0"]
        if np.isfinite(estimated_f0) and 0 < estimated_f0 <= limit:
            self.ax_spectrum.axvline(
                estimated_f0,
                color=FUNDAMENTAL,
                linewidth=1.1,
                linestyle="--",
                alpha=0.9,
            )
            ymax = max(float(np.max(data["magnitude"][mask])) if np.any(mask) else 0.0, 0.01)
            self.ax_spectrum.text(
                estimated_f0,
                ymax * 0.95,
                "F0",
                color=FUNDAMENTAL,
                fontsize=8,
                ha="center",
                va="top",
            )

        max_mag = float(np.max(data["magnitude"][mask])) if np.any(mask) else 0.0
        for harmonic in data["harmonics"]:
            freq = harmonic["frequency"]
            mag = harmonic["magnitude"]
            number = int(harmonic["number"])
            if not np.isfinite(freq) or freq > limit or max_mag <= 0:
                continue
            self.ax_spectrum.scatter([freq], [mag], color=HARMONIC, s=14, zorder=4)
            if mag >= max_mag * 0.02:
                self.ax_spectrum.text(
                    freq,
                    mag + max_mag * 0.035,
                    f"H{number}",
                    color=HARMONIC,
                    fontsize=7,
                    ha="center",
                )

        self.ax_spectrum.set_xlim(0, max(10.0, limit))
        self.ax_spectrum.set_ylim(0, max(max_mag * 1.18, 0.02))
        self.ax_spectrum.legend(loc="upper right", fontsize=8, facecolor=AX_BG, labelcolor=FG)

    def plot_spectrogram(self, data: Dict[str, Any]) -> None:
        self.configure_axis(
            self.ax_spectrogram,
            "Spectrogram (magnitude in dB)",
            "Time (s)",
            "Frequency (Hz)",
        )
        if self.signal is None:
            return
        fft_size = self.fft_size()
        hop_size = max(1, fft_size // 4)
        freqs, times, magnitude_db = analysis.compute_stft(
            self.signal, self.sample_rate, fft_size, hop_size
        )
        limit = self.frequency_limit()
        freq_mask = freqs <= limit
        if magnitude_db.size == 0 or not np.any(freq_mask):
            self.ax_spectrogram.text(
                0.5,
                0.5,
                "Spectrogram unavailable",
                color=MUTED,
                ha="center",
                va="center",
                transform=self.ax_spectrogram.transAxes,
            )
            return

        visible = magnitude_db[freq_mask, :]
        max_db = float(np.max(visible))
        min_db = max_db - 85.0
        extent = [0, max(self.duration(), 0.001), 0, limit]
        self.ax_spectrogram.imshow(
            visible,
            origin="lower",
            aspect="auto",
            extent=extent,
            cmap="magma",
            vmin=min_db,
            vmax=max_db,
        )
        self.ax_spectrogram.axvline(
            data["selected_time"], color=REFERENCE, linewidth=1.0, alpha=0.9
        )
        self.ax_spectrogram.set_xlim(0, max(self.duration(), 0.001))
        self.ax_spectrogram.set_ylim(0, limit)

    def update_readout(self, data: Optional[Dict[str, Any]]) -> None:
        if data is None:
            self.readout.setPlainText(
                "No audio loaded.\n\n"
                "Open a file, record microphone audio, or generate a test tone."
            )
            return

        lines = [
            f"Source: {data['source_name']}",
            f"Selected time:        {format_value(data['selected_time'], ' s', 4)}",
            f"Sample rate:          {format_value(data['sample_rate'], ' Hz', 0)}",
            f"Duration:             {format_value(data['duration'], ' s', 3)}",
            f"FFT size:             {int(data['fft_size'])}",
            f"Window duration:      {format_value(data['window_duration'] * 1000, ' ms', 3)}",
            f"Frequency resolution: {format_value(data['frequency_resolution'], ' Hz', 3)}",
            f"Estimated F0:         {format_value(data['estimated_f0'], ' Hz', 3)}",
            f"Estimated period:     {format_value(data['period_ms'], ' ms', 3)}",
            f"Cycles shown:         {format_value(data['cycles_shown'], '', 3)}",
            "",
            f"Peak frequency:       {format_value(data['peak_frequency'], ' Hz', 3)}",
            f"Peak magnitude:       {format_value(data['peak_magnitude'], '', 5)}",
            f"RMS amplitude:        {format_value(data['rms'], '', 5)}",
            f"Peak amplitude:       {format_value(data['peak_amplitude'], '', 5)}",
            f"Crest factor:         {format_value(data['crest_factor'], '', 3)}",
            f"Zero crossing rate:   {format_value(data['zero_crossing_rate'], '', 5)}",
            "",
            f"Spectral centroid:    {format_value(data['spectral_centroid'], ' Hz', 3)}",
            f"Spectral bandwidth:   {format_value(data['spectral_bandwidth'], ' Hz', 3)}",
            f"Spectral rolloff:     {format_value(data['spectral_rolloff'], ' Hz', 3)}",
            f"Spectral flatness:    {format_value(data['spectral_flatness'], '', 5)}",
            f"Odd/even ratio:       {format_value(data['odd_even_ratio'], '', 4)}",
            f"Harmonic/noise ratio: {format_value(data['hnr'], ' dB', 3)}",
            "",
            "Harmonics H1-H10:",
        ]
        for harmonic in data["harmonics"]:
            number = int(harmonic["number"])
            lines.append(
                f"  H{number:<2} freq {format_value(harmonic['frequency'], ' Hz', 2):>12}"
                f"  mag {format_value(harmonic['magnitude'], '', 5):>10}"
            )
        if not data["harmonics"]:
            lines.append("  n/a")

        lines.extend(
            [
                "",
                "Notes:",
                "Spectrum is measured from the local window, not an instant.",
                "Larger FFT windows improve frequency resolution.",
                "Smaller FFT windows improve time localization.",
            ]
        )
        self.readout.setPlainText("\n".join(lines))

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt override name
        if self.recording_active:
            self.stop_recording()
        event.accept()


def main() -> int:
    app = QApplication(sys.argv)
    install_dark_palette(app)
    window = TimbreShapeAnalyzer()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
