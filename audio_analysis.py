"""Reusable audio analysis helpers for Timbre Shape Analyzer.

Scientific note:
An exact instant does not have a strict frequency spectrum. Frequency-domain
measurements in this app are calculated from a short time window around the
selected time. Larger windows improve frequency resolution but blur time
localization; smaller windows do the opposite.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
from scipy import signal as scipy_signal


EPSILON = 1e-12


def normalize_signal(signal: np.ndarray) -> np.ndarray:
    """Return a finite float signal normalized to a safe display range."""
    data = np.asarray(signal, dtype=np.float64).copy()
    if data.ndim > 1:
        data = data[:, 0]
    data = np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)
    peak = np.max(np.abs(data)) if data.size else 0.0
    if peak > 0:
        data = data / peak
    return data.astype(np.float64)


def _centered_window_indices(
    signal_length: int, sample_rate: int, selected_time: float, window_size: int
) -> Tuple[int, int, int, int]:
    center = int(round(selected_time * sample_rate))
    window_size = max(1, int(window_size))
    start = center - window_size // 2
    end = start + window_size
    source_start = max(0, start)
    source_end = min(signal_length, end)
    pad_left = source_start - start
    pad_right = end - source_end
    return source_start, source_end, pad_left, pad_right


def extract_fixed_window(
    signal: np.ndarray, sample_rate: int, selected_time: float, fft_size: int
) -> Tuple[np.ndarray, int, int]:
    """Extract fft_size samples centered around selected_time.

    The returned tuple is (window, source_start_index, source_end_index). The
    window is zero-padded near the start or end of the source signal so FFT
    size and frequency resolution remain stable.
    """
    data = np.asarray(signal, dtype=np.float64)
    source_start, source_end, pad_left, pad_right = _centered_window_indices(
        len(data), sample_rate, selected_time, fft_size
    )
    window = data[source_start:source_end]
    if pad_left or pad_right:
        window = np.pad(window, (pad_left, pad_right), mode="constant")
    return window.astype(np.float64), source_start, source_end


def estimate_fundamental_autocorrelation(
    signal_window: np.ndarray,
    sample_rate: int,
    min_freq: float = 20,
    max_freq: float = 2000,
) -> float:
    """Estimate fundamental frequency with autocorrelation.

    This works best for pitched, monophonic content and can be uncertain for
    noisy, percussive, highly polyphonic, or very short windows.
    """
    data = np.asarray(signal_window, dtype=np.float64)
    if data.size < 4 or sample_rate <= 0:
        return math.nan

    data = data - np.mean(data)
    rms = compute_rms(data)
    if rms < EPSILON:
        return math.nan

    data = data * np.hanning(len(data))
    autocorr = scipy_signal.correlate(data, data, mode="full", method="fft")[
        len(data) - 1 :
    ]
    if autocorr.size < 3 or autocorr[0] <= EPSILON:
        return math.nan

    min_lag = max(1, int(sample_rate / max_freq))
    max_lag = min(len(autocorr) - 1, int(sample_rate / min_freq))
    if max_lag <= min_lag:
        return math.nan

    search = autocorr[min_lag:max_lag]
    if search.size == 0:
        return math.nan

    lag = min_lag + int(np.argmax(search))
    peak_value = autocorr[lag]
    if peak_value <= 0:
        return math.nan

    # Parabolic interpolation gives a small improvement when the true period is
    # between sample positions.
    if 1 <= lag < len(autocorr) - 1:
        left = autocorr[lag - 1]
        center = autocorr[lag]
        right = autocorr[lag + 1]
        denominator = left - 2 * center + right
        if abs(denominator) > EPSILON:
            lag = lag + 0.5 * (left - right) / denominator

    if lag <= 0:
        return math.nan
    return float(sample_rate / lag)


def extract_cycles_window(
    signal: np.ndarray,
    sample_rate: int,
    selected_time: float,
    fundamental_frequency: float,
    num_cycles: float,
) -> Tuple[np.ndarray, int, int]:
    """Extract a window spanning num_cycles of the estimated fundamental."""
    if not np.isfinite(fundamental_frequency) or fundamental_frequency <= 0:
        return extract_fixed_window(signal, sample_rate, selected_time, 2048)
    samples_per_cycle = sample_rate / fundamental_frequency
    window_size = max(8, int(round(samples_per_cycle * max(1.0, num_cycles))))
    return extract_fixed_window(signal, sample_rate, selected_time, window_size)


def apply_analysis_window(signal_window: np.ndarray, window_type: str) -> np.ndarray:
    """Apply a named analysis window before FFT measurement."""
    data = np.asarray(signal_window, dtype=np.float64)
    if data.size == 0:
        return data

    normalized_name = (window_type or "hann").strip().lower()
    if normalized_name == "hann":
        window = np.hanning(len(data))
    elif normalized_name == "hamming":
        window = np.hamming(len(data))
    elif normalized_name == "blackman":
        window = np.blackman(len(data))
    elif normalized_name == "rectangular":
        window = np.ones(len(data))
    else:
        window = np.hanning(len(data))
    return data * window


def compute_spectrum(
    signal_window: np.ndarray, sample_rate: int
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute a one-sided FFT magnitude spectrum with numpy.fft.rfft."""
    data = np.asarray(signal_window, dtype=np.float64)
    if data.size == 0 or sample_rate <= 0:
        return np.array([], dtype=np.float64), np.array([], dtype=np.float64)

    freqs = np.fft.rfftfreq(len(data), d=1.0 / sample_rate)
    raw = np.fft.rfft(data)
    magnitude = np.abs(raw) / max(1, len(data))
    if magnitude.size > 2:
        magnitude[1:-1] *= 2.0
    return freqs, magnitude


def find_peak_frequency(
    freqs: np.ndarray, magnitude: np.ndarray, min_freq: float = 20
) -> Tuple[float, float]:
    """Return the strongest frequency and magnitude above min_freq."""
    freqs = np.asarray(freqs)
    magnitude = np.asarray(magnitude)
    mask = freqs >= min_freq
    if not np.any(mask):
        return math.nan, math.nan
    masked_freqs = freqs[mask]
    masked_mag = magnitude[mask]
    if masked_mag.size == 0:
        return math.nan, math.nan
    index = int(np.argmax(masked_mag))
    return float(masked_freqs[index]), float(masked_mag[index])


def find_harmonic_peaks(
    freqs: np.ndarray,
    magnitude: np.ndarray,
    fundamental_frequency: float,
    max_harmonics: int = 10,
) -> List[Dict[str, float]]:
    """Find local peaks close to integer multiples of the fundamental."""
    if (
        not np.isfinite(fundamental_frequency)
        or fundamental_frequency <= 0
        or len(freqs) == 0
        or len(magnitude) == 0
    ):
        return []

    harmonics: List[Dict[str, float]] = []
    bin_width = float(freqs[1] - freqs[0]) if len(freqs) > 1 else fundamental_frequency
    nyquist = float(freqs[-1])

    for harmonic_number in range(1, max_harmonics + 1):
        target = harmonic_number * fundamental_frequency
        if target > nyquist:
            harmonics.append(
                {
                    "number": float(harmonic_number),
                    "target_frequency": float(target),
                    "frequency": math.nan,
                    "magnitude": 0.0,
                }
            )
            continue
        tolerance = max(bin_width * 2.5, target * 0.035, 5.0)
        mask = (freqs >= target - tolerance) & (freqs <= target + tolerance)
        if not np.any(mask):
            harmonics.append(
                {
                    "number": float(harmonic_number),
                    "target_frequency": float(target),
                    "frequency": math.nan,
                    "magnitude": 0.0,
                }
            )
            continue
        local_freqs = freqs[mask]
        local_mag = magnitude[mask]
        local_index = int(np.argmax(local_mag))
        harmonics.append(
            {
                "number": float(harmonic_number),
                "target_frequency": float(target),
                "frequency": float(local_freqs[local_index]),
                "magnitude": float(local_mag[local_index]),
            }
        )
    return harmonics


def compute_rms(signal_window: np.ndarray) -> float:
    data = np.asarray(signal_window, dtype=np.float64)
    if data.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(data))))


def compute_peak_amplitude(signal_window: np.ndarray) -> float:
    data = np.asarray(signal_window, dtype=np.float64)
    if data.size == 0:
        return 0.0
    return float(np.max(np.abs(data)))


def compute_crest_factor(signal_window: np.ndarray) -> float:
    rms = compute_rms(signal_window)
    if rms <= EPSILON:
        return math.nan
    return float(compute_peak_amplitude(signal_window) / rms)


def compute_zero_crossing_rate(signal_window: np.ndarray) -> float:
    data = np.asarray(signal_window, dtype=np.float64)
    if data.size < 2:
        return 0.0
    signs = np.signbit(data)
    return float(np.count_nonzero(signs[1:] != signs[:-1]) / (len(data) - 1))


def compute_spectral_centroid(freqs: np.ndarray, magnitude: np.ndarray) -> float:
    freqs = np.asarray(freqs, dtype=np.float64)
    magnitude = np.asarray(magnitude, dtype=np.float64)
    total = np.sum(magnitude)
    if total <= EPSILON:
        return math.nan
    return float(np.sum(freqs * magnitude) / total)


def compute_spectral_bandwidth(
    freqs: np.ndarray, magnitude: np.ndarray, centroid: float
) -> float:
    if not np.isfinite(centroid):
        return math.nan
    freqs = np.asarray(freqs, dtype=np.float64)
    magnitude = np.asarray(magnitude, dtype=np.float64)
    total = np.sum(magnitude)
    if total <= EPSILON:
        return math.nan
    variance = np.sum(((freqs - centroid) ** 2) * magnitude) / total
    return float(np.sqrt(max(0.0, variance)))


def compute_spectral_rolloff(
    freqs: np.ndarray, magnitude: np.ndarray, rolloff_percent: float = 0.85
) -> float:
    freqs = np.asarray(freqs, dtype=np.float64)
    magnitude = np.asarray(magnitude, dtype=np.float64)
    if freqs.size == 0 or magnitude.size == 0:
        return math.nan
    cumulative = np.cumsum(magnitude)
    threshold = rolloff_percent * cumulative[-1]
    if threshold <= EPSILON:
        return math.nan
    index = int(np.searchsorted(cumulative, threshold))
    index = min(index, len(freqs) - 1)
    return float(freqs[index])


def compute_spectral_flatness(magnitude: np.ndarray) -> float:
    """Return geometric mean / arithmetic mean.

    Values near 0 are tonal or peaky; values nearer 1 are more noise-like.
    """
    magnitude = np.asarray(magnitude, dtype=np.float64)
    if magnitude.size == 0:
        return math.nan
    positive = np.maximum(magnitude, EPSILON)
    geometric_mean = float(np.exp(np.mean(np.log(positive))))
    arithmetic_mean = float(np.mean(positive))
    if arithmetic_mean <= EPSILON:
        return math.nan
    return geometric_mean / arithmetic_mean


def compute_odd_even_harmonic_ratio(harmonics: List[Dict[str, float]]) -> float:
    """Return odd harmonic energy divided by even harmonic energy."""
    odd_energy = 0.0
    even_energy = 0.0
    for harmonic in harmonics:
        number = int(harmonic.get("number", 0))
        magnitude = float(harmonic.get("magnitude", 0.0))
        energy = magnitude * magnitude
        if number <= 0:
            continue
        if number % 2:
            odd_energy += energy
        else:
            even_energy += energy
    if even_energy <= EPSILON:
        return math.inf if odd_energy > EPSILON else math.nan
    return float(odd_energy / even_energy)


def compute_harmonic_to_noise_ratio(
    magnitude: np.ndarray, harmonics: List[Dict[str, float]]
) -> float:
    """Estimate harmonic-to-noise ratio from harmonic-bin energy.

    This is a rough spectral estimate, not a perceptual HNR measurement.
    """
    total_energy = float(np.sum(np.square(magnitude)))
    harmonic_energy = float(
        np.sum([float(h.get("magnitude", 0.0)) ** 2 for h in harmonics])
    )
    noise_energy = max(EPSILON, total_energy - harmonic_energy)
    if harmonic_energy <= EPSILON:
        return math.nan
    return float(10.0 * np.log10(harmonic_energy / noise_energy))


def compute_stft(
    signal: np.ndarray, sample_rate: int, fft_size: int, hop_size: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute STFT magnitude in dB for spectrogram display."""
    data = np.asarray(signal, dtype=np.float64)
    if data.size == 0 or sample_rate <= 0:
        return (
            np.array([], dtype=np.float64),
            np.array([], dtype=np.float64),
            np.empty((0, 0), dtype=np.float64),
        )
    nperseg = max(1, min(int(fft_size), len(data)))
    noverlap = max(0, min(nperseg - 1, nperseg - int(hop_size)))
    freqs, times, stft = scipy_signal.stft(
        data,
        fs=sample_rate,
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        nfft=int(fft_size),
        boundary=None,
        padded=False,
    )
    magnitude_db = 20.0 * np.log10(np.maximum(np.abs(stft), EPSILON))
    return freqs, times, magnitude_db


def _apply_short_fade(signal: np.ndarray, sample_rate: int) -> np.ndarray:
    fade_samples = min(int(sample_rate * 0.01), len(signal) // 2)
    if fade_samples <= 1:
        return signal
    fade = np.linspace(0.0, 1.0, fade_samples)
    signal[:fade_samples] *= fade
    signal[-fade_samples:] *= fade[::-1]
    return signal


def generate_test_tone(
    tone_type: str,
    frequency: float,
    duration: float,
    sample_rate: int,
) -> np.ndarray:
    """Generate built-in reference tones for timbre comparison."""
    frequency = float(max(1.0, frequency))
    duration = float(max(0.05, duration))
    sample_rate = int(max(1000, sample_rate))
    t = np.arange(int(sample_rate * duration), dtype=np.float64) / sample_rate
    normalized_type = (tone_type or "sine wave").strip().lower()

    if normalized_type == "sine wave":
        tone = np.sin(2 * np.pi * frequency * t)
    elif normalized_type == "square wave":
        tone = scipy_signal.square(2 * np.pi * frequency * t)
    elif normalized_type == "sawtooth wave":
        tone = scipy_signal.sawtooth(2 * np.pi * frequency * t)
    elif normalized_type == "triangle wave":
        tone = scipy_signal.sawtooth(2 * np.pi * frequency * t, width=0.5)
    elif normalized_type == "white noise":
        rng = np.random.default_rng()
        tone = rng.normal(0.0, 0.35, size=t.shape)
    elif normalized_type == "distorted sine wave":
        sine = np.sin(2 * np.pi * frequency * t)
        tone = np.tanh(3.5 * sine)
    elif normalized_type == "fm tone":
        modulation_frequency = 5.0
        modulation_index = 5.0
        phase = 2 * np.pi * frequency * t
        phase += modulation_index * np.sin(2 * np.pi * modulation_frequency * t)
        tone = np.sin(phase)
    elif normalized_type == "additive harmonic tone":
        tone = np.zeros_like(t)
        for harmonic in range(1, 11):
            tone += (1.0 / harmonic) * np.sin(2 * np.pi * frequency * harmonic * t)
    else:
        tone = np.sin(2 * np.pi * frequency * t)

    tone = normalize_signal(tone)
    tone = _apply_short_fade(tone, sample_rate)
    return normalize_signal(tone)
