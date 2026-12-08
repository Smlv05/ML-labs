"""Audio loading and log-Mel features (NumPy/SciPy only, same code at train and inference time)."""
import warnings
from math import gcd
from pathlib import Path

import numpy as np
import yaml
from scipy.io import wavfile
from scipy.signal import resample_poly

FCFG = yaml.safe_load((Path(__file__).resolve().parent / "config.yaml")
                      .read_text(encoding="utf-8"))["features"]
SR = FCFG["sample_rate"]
CLIP = FCFG["clip_samples"]
N_FFT, WIN, HOP, N_MELS = FCFG["n_fft"], FCFG["win_length"], FCFG["hop_length"], FCFG["n_mels"]
N_FRAMES = 1 + (CLIP - WIN) // HOP          # 98


def read_wav(path):
    """-> (original sample rate, float32 mono waveform at 16 kHz in [-1, 1], number of channels)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", wavfile.WavFileWarning)
        sr, data = wavfile.read(path)
    channels = 1 if data.ndim == 1 else data.shape[1]
    if data.dtype == np.int16:
        data = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        data = data.astype(np.float32) / 2147483648.0
    else:
        data = data.astype(np.float32)
    if channels > 1:
        data = data.mean(axis=1)
    if sr != SR:                                   # resample to 16 kHz
        g = gcd(sr, SR)
        data = resample_poly(data, SR // g, sr // g).astype(np.float32)
    return sr, data, channels


def fix_length(wave, n=CLIP):
    if len(wave) >= n:
        return wave[:n]
    return np.pad(wave, (0, n - len(wave)))


def _hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + f / 700.0)


def _mel_to_hz(m):
    return 700.0 * (10 ** (m / 2595.0) - 1.0)


def mel_filterbank():
    mels = np.linspace(_hz_to_mel(FCFG["f_min"]), _hz_to_mel(FCFG["f_max"]), N_MELS + 2)
    hz = _mel_to_hz(mels)
    bins = np.fft.rfftfreq(N_FFT, 1.0 / SR)                     # 257 frequency bins
    fb = np.zeros((N_MELS, len(bins)), dtype=np.float32)
    for i in range(N_MELS):
        lo, centre, hi = hz[i], hz[i + 1], hz[i + 2]
        up = (bins - lo) / (centre - lo)
        down = (hi - bins) / (hi - centre)
        fb[i] = np.maximum(0.0, np.minimum(up, down))
    return fb


_FB = mel_filterbank()
_WINDOW = np.hanning(WIN).astype(np.float32)
_FRAME_IDX = np.arange(WIN)[None, :] + HOP * np.arange(N_FRAMES)[:, None]


def log_mel(wave):
    """1-s waveform at 16 kHz -> (40, 98) float32 log-Mel spectrogram."""
    frames = fix_length(wave)[_FRAME_IDX] * _WINDOW              # (98, 480)
    power = np.abs(np.fft.rfft(frames, n=N_FFT, axis=1)) ** 2    # (98, 257)
    mel = power @ _FB.T                                          # (98, 40)
    return np.log(mel + 1e-6).T.astype(np.float32)               # (40, 98)