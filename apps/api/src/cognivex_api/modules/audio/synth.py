"""Formant speech synthesiser: synthetic voice-picking commands with known ground truth.

Source-filter model of speech: a source (glottal pulses at pitch f0 for voiced sounds, noise for
unvoiced ones like "s") is shaped by vocal-tract resonances called formants (F1, F2, F3). Vowels
differ mainly in F1/F2; speakers differ in f0 (pitch) and vocal-tract length (all formants scale
together). This is how 1980s formant TTS (DECtalk) worked, and it doubles as our TTS engine.

Real speech data would come from recordings (LibriSpeech, Common Voice). Synthesis gives exact
labels for words, timings and speakers, so VAD, recognition and diarization can be measured
exactly. The price is that it's far easier than real speech, which the notes state.
"""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

SR = 16_000
FloatArray = NDArray[np.float64]

# phone = (F1, F2, F3 Hz, duration ms, voiced). Unvoiced phones are shaped noise around F2/F3.
PHONES: dict[str, tuple[float, float, float, int, bool]] = {
    "y": (280, 2250, 2900, 60, True),
    "e": (530, 1840, 2480, 150, True),
    "s": (0, 4500, 6500, 120, False),
    "n": (250, 1200, 2500, 70, True),
    "o": (450, 850, 2400, 180, True),
    "t": (0, 3500, 5000, 40, False),
    "a": (730, 1090, 2440, 160, True),
    "p": (0, 1500, 3000, 30, False),
    "x": (0, 2500, 4500, 80, False),
    "r": (420, 1300, 1600, 70, True),
    "i": (270, 2290, 3010, 120, True),
}
WORDS: dict[str, list[str]] = {
    "yes": ["y", "e", "s"],
    "no": ["n", "o"],
    "stop": ["s", "t", "o", "p"],
    "next": ["n", "e", "x", "t"],
    "repeat": ["r", "i", "p", "i", "t"],
}
VOCAB = list(WORDS)


@dataclass(frozen=True)
class Speaker:
    f0: float  # pitch, Hz
    tract: float  # formant scale (shorter vocal tract -> higher formants)
    rate: float  # speaking-rate multiplier on durations


def random_speaker(rng: np.random.Generator) -> Speaker:
    return Speaker(
        f0=float(rng.uniform(90, 240)),
        tract=float(rng.uniform(0.88, 1.15)),
        rate=float(rng.uniform(0.8, 1.25)),
    )


def _formant_gain(freqs: FloatArray, formants: list[float], bw: float = 90.0) -> FloatArray:
    g = np.zeros(np.shape(freqs), dtype=np.float64)
    for i, f in enumerate(formants):
        g += (0.6**i) / (1.0 + ((freqs - f) / bw) ** 2)  # Lorentzian resonance, weaker per formant
    return g


def _phone(p: str, spk: Speaker, rng: np.random.Generator) -> FloatArray:
    f1, f2, f3, dur, voiced = PHONES[p]
    n = int(SR * dur * spk.rate / 1000)
    t = np.arange(n) / SR
    formants = [f * spk.tract for f in (f1, f2, f3) if f > 0]
    if voiced:
        f0 = spk.f0 * (1 + 0.04 * np.sin(2 * np.pi * 3 * t))  # gentle pitch contour
        phase = 2 * np.pi * np.cumsum(f0) / SR
        harmonics = np.arange(1, int(4000 / spk.f0))
        gains = _formant_gain((harmonics * spk.f0).astype(np.float64), formants)
        sig = (gains[:, None] * np.sin(harmonics[:, None] * phase[None, :])).sum(0)
    else:
        spec = np.fft.rfft(rng.normal(size=n))
        sig = (
            np.fft.irfft(spec * _formant_gain(np.fft.rfftfreq(n, 1 / SR), formants, bw=800.0), n)
            * 3
        )
    env = np.minimum(1.0, np.minimum(t, t[::-1]) / 0.01) if n else t  # 10 ms fade in/out
    return sig * env


def synthesize_word(word: str, spk: Speaker, rng: np.random.Generator) -> FloatArray:
    sig = np.concatenate([_phone(p, spk, rng) for p in WORDS[word]])
    result: FloatArray = sig / (np.abs(sig).max() + 1e-9) * 0.6
    return result


def add_noise(sig: FloatArray, snr_db: float, rng: np.random.Generator) -> FloatArray:
    noise = rng.normal(size=len(sig))
    p_sig = np.mean(sig**2) + 1e-12
    noise *= np.sqrt(p_sig / (10 ** (snr_db / 10)) / np.mean(noise**2))
    result: FloatArray = sig + noise
    return result


@dataclass(frozen=True)
class Turn:
    start: float
    end: float
    word: str
    speaker: int


def recording(
    script: list[tuple[str, int]],
    speakers: list[Speaker],
    rng: np.random.Generator,
    snr_db: float = 20.0,
) -> tuple[FloatArray, list[Turn]]:
    """Concatenate words with random pauses; return audio and ground-truth turns."""
    parts, turns, pos = [np.zeros(int(0.3 * SR))], [], int(0.3 * SR)
    for word, spk in script:
        w = synthesize_word(word, speakers[spk], rng)
        turns.append(Turn(pos / SR, (pos + len(w)) / SR, word, spk))
        gap = np.zeros(int(rng.uniform(0.35, 0.8) * SR))
        parts += [w, gap]
        pos += len(w) + len(gap)
    clean = np.concatenate(parts)
    # Noise level is set relative to speech power, not to the mostly-silent whole recording.
    speech_power = np.mean(np.concatenate([synthesize_word("no", speakers[0], rng)]) ** 2)
    noise = rng.normal(size=len(clean)) * np.sqrt(speech_power / 10 ** (snr_db / 10))
    return clean + noise, turns
