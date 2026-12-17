"""Fixed-size log-mel inputs and MFCC sequences with per-utterance normalisation."""

import numpy as np
from numpy.typing import NDArray

from cognivex_api.modules.audio.synth import SR
from cognivex_ml.audio import log_mel, mfcc

FloatArray = NDArray[np.float64]
FRAMES = 80  # 0.8 s at a 10 ms hop


def logmel_fixed(sig: FloatArray) -> FloatArray:
    m = log_mel(dither(sig), SR, n_mels=40, n_fft=400, hop=160)
    # Per-band normalisation over time (CMVN on log-mel): removes channel gain AND each band's
    # stationary noise floor. A single global mean/std left the noise floor in (measured: CNN
    # accuracy 0.50 at 0 dB SNR vs DTW-on-CMVN-MFCC 1.00).
    m = (m - m.mean(0)) / (m.std(0) + 1e-6)
    if len(m) >= FRAMES:
        start = (len(m) - FRAMES) // 2
        return m[start : start + FRAMES]
    pad = FRAMES - len(m)
    result: FloatArray = np.pad(m, ((pad // 2, pad - pad // 2), (0, 0)), constant_values=m.min())
    return result


def dither(sig: FloatArray, level: float = 1e-3) -> FloatArray:
    """Add tiny deterministic noise before log features (as Kaldi does). Digital silence gives
    log(~0) = huge negative energies that dominate CMVN; synthetic TTS audio (exact zeros) was
    misrecognised ("next" -> "yes") until this was added."""
    rng = np.random.default_rng(len(sig))
    result: FloatArray = sig + level * rng.standard_normal(len(sig))
    return result


def mfcc_cmvn(sig: FloatArray) -> FloatArray:
    """MFCCs 1..12 with cepstral mean and variance normalisation (CMVN) per utterance."""
    c = mfcc(dither(sig), SR, n_mfcc=13, n_fft=400, hop=160)[:, 1:]
    result: FloatArray = (c - c.mean(0)) / (c.std(0) + 1e-6)
    return result
