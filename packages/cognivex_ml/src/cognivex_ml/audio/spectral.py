"""Fourier analysis and speech features from scratch.

* DFT: X[k] = sum_n x[n] e^{-2 pi i k n / N}. O(N^2) as a matrix-vector product.
* FFT (Cooley-Tukey radix-2): split into even/odd samples, recurse, combine with twiddle factors
  e^{-2 pi i k / N}: O(N log N). This speed-up is why real-time spectral audio processing exists.
* STFT: slice the signal into overlapping frames, multiply by a window (Hann) to reduce spectral
  leakage from the frame edges, and FFT each frame. Time-frequency trade-off: longer frames give
  sharper frequency, blurrier time.
* Mel scale: m = 2595 log10(1 + f / 700) mimics human pitch perception (finer at low frequencies).
  Triangular filters spaced evenly in mel pool the power spectrum into ~40 bands.
* MFCC: log mel energies -> DCT-II. The DCT decorrelates the bands; low coefficients describe the
  spectral envelope (vocal tract / timbre), discarding pitch harmonics.
"""

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
ComplexArray = NDArray[np.complex128]


def dft(x: FloatArray) -> ComplexArray:
    n = len(x)
    k = np.arange(n)
    basis: ComplexArray = np.exp(-2j * np.pi * np.outer(k, k) / n)
    result: ComplexArray = basis @ x.astype(np.complex128)
    return result


def fft(x: NDArray[np.complexfloating] | FloatArray) -> ComplexArray:
    n = len(x)
    if n & (n - 1):
        raise ValueError("radix-2 FFT needs a power-of-two length (zero-pad first)")
    if n == 1:
        return np.asarray(x, dtype=np.complex128)
    even, odd = fft(x[0::2]), fft(x[1::2])
    twiddle = np.exp(-2j * np.pi * np.arange(n // 2) / n) * odd
    return np.concatenate([even + twiddle, even - twiddle])


def frame_signal(x: FloatArray, frame: int, hop: int) -> FloatArray:
    if len(x) < frame:
        x = np.pad(x, (0, frame - len(x)))
    n = 1 + (len(x) - frame) // hop
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]
    result: FloatArray = x[idx]
    return result


def stft_power(x: FloatArray, n_fft: int = 512, hop: int = 160) -> FloatArray:
    """|STFT|^2, shape (frames, n_fft // 2 + 1), Hann-windowed."""
    frames = frame_signal(x, n_fft, hop) * np.hanning(n_fft)
    result: FloatArray = np.abs(np.fft.rfft(frames, axis=1)) ** 2
    return result


def hz_to_mel(f: FloatArray | float) -> FloatArray:
    return np.asarray(2595.0 * np.log10(1.0 + np.asarray(f) / 700.0), dtype=np.float64)


def mel_to_hz(m: FloatArray | float) -> FloatArray:
    return np.asarray(700.0 * (10 ** (np.asarray(m) / 2595.0) - 1.0), dtype=np.float64)


def mel_filterbank(
    n_mels: int, n_fft: int, sr: int, fmin: float = 0.0, fmax: float | None = None
) -> FloatArray:
    fmax = fmax or sr / 2
    mels = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    bins = np.fft.rfftfreq(n_fft, 1 / sr)
    hz = mel_to_hz(mels)
    fb = np.zeros((n_mels, len(bins)))
    for m in range(n_mels):
        lo, c, hi = hz[m], hz[m + 1], hz[m + 2]
        up = (bins - lo) / (c - lo)
        down = (hi - bins) / (hi - c)
        fb[m] = np.maximum(0.0, np.minimum(up, down))
    return fb


def log_mel(
    x: FloatArray, sr: int, n_mels: int = 40, n_fft: int = 512, hop: int = 160
) -> FloatArray:
    power = stft_power(x, n_fft, hop)
    result: FloatArray = np.log(power @ mel_filterbank(n_mels, n_fft, sr).T + 1e-10)
    return result


def dct2(x: FloatArray, n_out: int) -> FloatArray:
    """Orthonormal DCT-II along the last axis (equal to scipy.fft.dct(type=2, norm='ortho'))."""
    n = x.shape[-1]
    k = np.arange(n_out)[:, None]
    basis = np.cos(np.pi * k * (2 * np.arange(n)[None, :] + 1) / (2 * n))
    scale = np.full(n_out, np.sqrt(2.0 / n))
    scale[0] = np.sqrt(1.0 / n)
    result: FloatArray = (x @ basis.T) * scale
    return result


def mfcc(x: FloatArray, sr: int, n_mfcc: int = 13, **kw: int) -> FloatArray:
    return dct2(log_mel(x, sr, **kw), n_mfcc)
