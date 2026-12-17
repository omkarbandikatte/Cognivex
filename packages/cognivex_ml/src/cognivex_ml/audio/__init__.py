"""Audio and speech processing from scratch (NumPy)."""

from cognivex_ml.audio.spectral import (
    dct2,
    dft,
    fft,
    frame_signal,
    hz_to_mel,
    log_mel,
    mel_filterbank,
    mel_to_hz,
    mfcc,
    stft_power,
)
from cognivex_ml.audio.speech import (
    ctc_greedy_decode,
    ctc_loss,
    dtw,
    energy_vad,
    frame_energy_db,
    pitch_autocorr,
    segments,
)

__all__ = [
    "ctc_greedy_decode",
    "ctc_loss",
    "dct2",
    "dft",
    "dtw",
    "energy_vad",
    "fft",
    "frame_energy_db",
    "frame_signal",
    "hz_to_mel",
    "log_mel",
    "mel_filterbank",
    "mel_to_hz",
    "mfcc",
    "pitch_autocorr",
    "segments",
    "stft_power",
]
