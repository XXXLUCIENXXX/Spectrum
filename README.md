# Timbre Shape Analyzer

Timbre Shape Analyzer is a Python desktop application for studying how
different timbres appear in waveform, local waveform, frequency spectrum, and
spectrogram views. It is designed for comparing simple reference waves, test
tones, recorded sounds, and instrument audio.

The app can help answer questions such as:

- What does a sine, square, sawtooth, or triangle wave look like?
- How do instruments playing the same pitch differ in spectrum?
- How do attack, decay, sustain, and release appear in the waveform?
- How do harmonics and noise components appear in the frequency spectrum?
- How does timbre evolve over time in a spectrogram?

## Install

Use a regular Python environment. Conda is not required.

```bash
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

## How To Use

1. Open an audio file with **Open Audio File**. WAV and FLAC are supported, and
   OGG may work if supported by your local `soundfile` installation. Stereo
   files use channel 1 by default.
2. Or generate a built-in test tone with **Generate Test Tone**. Choose sine,
   square, sawtooth, triangle, white noise, distorted sine, FM tone, or additive
   harmonic tone.
3. Or record microphone audio with **Record Microphone**. If microphone access
   is unavailable, the app shows an error and continues to work for files and
   test tones.
4. Click the full waveform plot to choose a time position.
5. Inspect the local waveform around that time. This is the main view for
   studying waveform shape.
6. Inspect the frequency spectrum for harmonics, peak frequency, spectral
   centroid, bandwidth, rolloff, and flatness.
7. Inspect the spectrogram to see how timbre changes over time.
8. Enable **Compare Mode** to keep the current local waveform and spectrum as a
   reference overlay while analyzing another sound.

## Controls

- **FFT size** controls the fixed local window size and the spectrogram FFT
  size.
- **Frequency range** limits the spectrum and spectrogram frequency axis.
- **Window** chooses Hann, Hamming, Blackman, or Rectangular analysis windows.
- **Local view** chooses either a fixed FFT-size window or an automatic
  N-cycle view based on estimated fundamental frequency.
- **Cycles** controls how many periods are shown in automatic cycle mode.

## Key Terms

- **Waveform**: Amplitude over time.
- **Timbre**: The character or color of a sound beyond pitch and loudness.
- **Fundamental frequency**: The main perceived pitch frequency of a pitched
  sound.
- **Harmonic**: A frequency component near an integer multiple of the
  fundamental.
- **Spectrum**: A frequency-domain view of the energy in a short audio window.
- **Spectrogram**: A time-frequency view showing how spectrum changes over
  time.
- **FFT size**: Number of samples used for a Fourier transform.
- **Frequency resolution**: The spacing between FFT frequency bins, roughly
  sample_rate / window_size.
- **ADSR envelope**: Attack, decay, sustain, and release; the amplitude shape
  of a note over time.
- **Spectral centroid**: A brightness measure; higher values usually mean more
  high-frequency energy.
- **Spectral bandwidth**: How widely spectral energy is spread around the
  centroid.
- **Spectral flatness**: A noise-likeness measure; values near 0 are more tonal
  and values nearer 1 are more noise-like.
- **Zero crossing rate**: How often the signal changes sign.
- **Odd/even harmonics**: Odd harmonics are H1, H3, H5, etc.; even harmonics
  are H2, H4, H6, etc. Their energy ratio helps compare square-like and
  saw-like timbres.

## Examples

- A sine wave has one dominant frequency.
- A square wave has strong odd harmonics.
- A sawtooth wave has both odd and even harmonics.
- A triangle wave has odd harmonics that decay quickly.
- Distortion creates additional harmonics and visible clipping or flattening in
  the waveform.
- Noise has high spectral flatness.
- A brighter sound usually has a higher spectral centroid.

## Scientific Notes

- An exact instant does not have a strict frequency spectrum.
- The spectrum is calculated from a short time window around the selected time.
- Larger FFT size gives better frequency resolution but worse time
  localization.
- Smaller FFT size gives better time localization but coarser frequency
  resolution.
- Timbre is not determined by waveform shape alone.
- Timbre depends on harmonic structure, spectral envelope, noise content,
  phase, attack/decay envelope, and time evolution.
- Two sounds can have similar magnitude spectra but different phases and
  different waveform shapes.
- The local waveform depends on where in the note you analyze: attack, sustain,
  or decay.

## Files

- `main.py`: PySide6 desktop application and plotting UI.
- `audio_analysis.py`: Reusable audio processing and analysis functions.
- `requirements.txt`: Python package requirements.
- `README.md`: Installation, usage, and concept guide.
