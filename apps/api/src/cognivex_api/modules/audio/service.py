"""Speech pipeline: VAD -> per-segment keyword recognition (CNN or DTW) -> speaker diarization.

Also: WAV decode/encode (stdlib `wave`), formant TTS and a streaming recogniser.
"""

import io
import time
import wave
from dataclasses import dataclass
from itertools import permutations
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from torch import nn

from cognivex_api.modules.audio.features import FRAMES, logmel_fixed, mfcc_cmvn
from cognivex_api.modules.audio.synth import (
    SR,
    VOCAB,
    Speaker,
    add_noise,
    random_speaker,
    synthesize_word,
)
from cognivex_ml.audio import dtw, energy_vad, pitch_autocorr, segments

FloatArray = NDArray[np.float64]
MAX_WAV_BYTES = 10 * 1024 * 1024
MAX_SECONDS = 60


class AudioError(ValueError):
    pass


# ----------------------------------------------------------------- WAV I/O


def decode_wav(data: bytes) -> FloatArray:
    if len(data) > MAX_WAV_BYTES:
        raise AudioError("audio larger than 10 MB")
    try:
        with wave.open(io.BytesIO(data)) as w:
            ch, width, rate, n = (
                w.getnchannels(),
                w.getsampwidth(),
                w.getframerate(),
                w.getnframes(),
            )
            if width != 2:
                raise AudioError("only 16-bit PCM WAV is supported")
            if n / rate > MAX_SECONDS:
                raise AudioError(f"audio longer than {MAX_SECONDS} s")
            raw = w.readframes(n)
    except (wave.Error, EOFError) as exc:
        raise AudioError(f"not a valid WAV file: {exc}") from exc
    x = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    if ch > 1:
        x = x.reshape(-1, ch).mean(1)  # downmix to mono
    if rate != SR:  # linear-interpolation resampling (no anti-alias filter: fine for upsampling)
        x = np.interp(np.arange(0, len(x) * SR / rate) * rate / SR, np.arange(len(x)), x)
    return x


def encode_wav(x: FloatArray) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes((np.clip(x, -1, 1) * 32767).astype("<i2").tobytes())
    return buf.getvalue()


# ----------------------------------------------------------------- keyword models


class KeywordCNN(nn.Module):
    """GroupNorm, not BatchNorm: with ~150 training steps BatchNorm's running statistics hadn't
    converged, so eval-mode accuracy trailed train-mode accuracy (0.90 vs 0.98 at 0 dB) and runs
    were erratic. GroupNorm normalises within each example, so train and inference agree."""

    def __init__(self, n_classes: int = len(VOCAB)) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.GroupNorm(4, 16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.GroupNorm(4, 32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 32, 3, padding=1),
            nn.GroupNorm(4, 32),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(32, n_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.net(x)
        return out


def _dataset(
    n_speakers: int, per_word: int, snr: tuple[float, float], rng: np.random.Generator
) -> tuple[list[FloatArray], list[int]]:
    sigs, labels = [], []
    for _ in range(n_speakers):
        spk = random_speaker(rng)
        for wi, w in enumerate(VOCAB):
            for _ in range(per_word):
                sigs.append(add_noise(synthesize_word(w, spk, rng), float(rng.uniform(*snr)), rng))
                labels.append(wi)
    return sigs, labels


def _to_tensor(sigs: list[FloatArray]) -> torch.Tensor:
    return torch.tensor(np.stack([logmel_fixed(s) for s in sigs]), dtype=torch.float32).unsqueeze(1)


def train_cnn(sigs: list[FloatArray], labels: list[int], epochs: int, seed: int) -> KeywordCNN:
    torch.manual_seed(seed)
    model = KeywordCNN()
    X, y = _to_tensor(sigs), torch.tensor(labels)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    g = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), 64):
            idx = perm[i : i + 64]
            loss = nn.functional.cross_entropy(model(X[idx]), y[idx])
            opt.zero_grad()
            loss.backward()  # type: ignore[no-untyped-call]  # torch leaves Tensor.backward unannotated
            opt.step()
    return model


@torch.no_grad()
def cnn_predict(model: KeywordCNN, sigs: list[FloatArray]) -> NDArray[np.float64]:
    model.eval()
    result: NDArray[np.float64] = (
        torch.softmax(model(_to_tensor(sigs)), 1).numpy().astype(np.float64)
    )
    return result


@dataclass
class DTWRecogniser:
    templates: list[tuple[int, FloatArray]]

    def predict(self, sig: FloatArray) -> tuple[int, float]:
        f = mfcc_cmvn(sig)
        dists = [(dtw(f, t), w) for w, t in self.templates]
        d, w = min(dists)
        return w, d


def train(
    seed: int = 0, n_speakers: int = 40, per_word: int = 4, epochs: int = 15, eval_reps: int = 3
) -> tuple[dict[str, Any], dict[str, Any]]:
    rng = np.random.default_rng(seed)
    sigs, labels = _dataset(n_speakers, per_word, (-10.0, 20.0), rng)
    model = train_cnn(sigs, labels, epochs, seed)
    enrol = [random_speaker(rng) for _ in range(4)]
    dtw_model = DTWRecogniser(
        [
            (wi, mfcc_cmvn(add_noise(synthesize_word(w, s, rng), 25, rng)))
            for wi, w in enumerate(VOCAB)
            for s in enrol
        ]
    )
    meta: dict[str, Any] = {"train_utterances": len(sigs), "frames": FRAMES, "by_snr": {}}
    test_rng = np.random.default_rng(seed + 99)
    test_speakers = [random_speaker(test_rng) for _ in range(10)]  # unseen speakers
    for snr in (10, 0, -5, -10, -15):
        ts, tl = [], []
        for spk in test_speakers:
            for wi, w in enumerate(VOCAB):
                for _ in range(eval_reps):
                    ts.append(add_noise(synthesize_word(w, spk, test_rng), snr, test_rng))
                    tl.append(wi)
        cnn_acc = float((cnn_predict(model, ts).argmax(1) == np.array(tl)).mean())
        dtw_acc = float(
            np.mean([dtw_model.predict(s)[0] == y for s, y in zip(ts, tl, strict=True)])
        )
        meta["by_snr"][str(snr)] = {
            "cnn": round(cnn_acc, 3),
            "dtw": round(dtw_acc, 3),
            "n": len(ts),
        }
    probe = [ts[0]] * 1
    t0 = time.perf_counter()
    for _ in range(20):
        cnn_predict(model, probe)
    meta["cnn_ms_per_utterance"] = round((time.perf_counter() - t0) / 20 * 1000, 3)
    t0 = time.perf_counter()
    for _ in range(5):
        dtw_model.predict(probe[0])
    meta["dtw_ms_per_utterance"] = round((time.perf_counter() - t0) / 5 * 1000, 3)
    return {"cnn_state": model.state_dict(), "dtw": dtw_model}, meta


# ----------------------------------------------------------------- pipeline

HOP_S = 0.01
# Tuned on 15 synthetic two-speaker recordings at 15 dB (exact segmentation 15/15, mean start
# error 11 ms) and re-checked on fresh seeds in the tests. Hangover 150 ms bridges the quiet
# stop consonants inside words ("t", "p"); 80 ms split words in two (only 2-13 of 15 exact).
VAD_MARGIN_DB, VAD_HANGOVER, VAD_MIN_FRAMES = 6.0, 15, 8


def speaker_embedding(sig: FloatArray) -> FloatArray:
    """Median log-pitch over voiced frames (1-D).

    A first version used MFCC mean/std + pitch; after standardisation the 24 MFCC dimensions
    mostly encoded *which word* was said, not *who* said it, and diarization was at chance
    (0.52). Pitch is speaker-specific and word-independent here. Production systems use learned
    speaker embeddings (x-vectors, ECAPA-TDNN) trained to ignore content.
    """
    frames = [sig[i : i + 1024] for i in range(0, max(len(sig) - 1024, 1), 256)]
    f0 = np.array([p for p in (pitch_autocorr(f, SR) for f in frames) if p > 0])
    if not len(f0):
        return np.zeros(1)
    # Pitch spread was tried as a 2nd dimension: it is mostly estimation noise, and after
    # standardisation it weighed as much as pitch itself, halving diarization accuracy.
    return np.array([float(np.log(np.median(f0)))])


def diarize(
    embeddings: list[FloatArray],
    max_speakers: int = 4,
    min_gain: float = 0.1,
    min_separation: float = 0.08,
) -> list[int]:
    """Cluster segment embeddings (log-pitch) with k-means; choose k by silhouette score.

    * No standardisation: with a few segments from ONE voice, standardising inflates tiny pitch
      jitter to unit variance and invents a second speaker. Clusters must instead be separated
      by `min_separation` in log-pitch (0.08 ~ 8%, ~10 Hz at 120 Hz) to count as different people.
    * Parsimony: each extra speaker beyond 2 must improve the silhouette by `min_gain`; with ~8
      points the silhouette alone over-split (3-4 speakers for 2).
    """
    if len(embeddings) < 3:
        return [0] * len(embeddings)
    X = np.stack(embeddings)
    best_s, best_labels = 0.5, [0] * len(X)  # k=1 unless clusters are clearly separated
    for k in range(2, min(max_speakers, len(X) - 1) + 1):
        km = KMeans(k, n_init=10, random_state=0).fit(X)
        labels = km.labels_
        if len(set(labels)) < 2:  # identical embeddings: k-means can't split them
            break
        centres = km.cluster_centers_
        gaps = [np.linalg.norm(a - b) for i, a in enumerate(centres) for b in centres[i + 1 :]]
        if min(gaps) < min_separation:
            continue
        s = float(silhouette_score(X, labels))
        if s > best_s + (min_gain if k > 2 else 0.0):
            best_s, best_labels = s, list(map(int, labels))
    order: dict[int, int] = {}  # relabel by first appearance: "speaker 0 spoke first"
    return [order.setdefault(lab, len(order)) for lab in best_labels]


def transcribe(artefact: dict[str, Any], x: FloatArray, recogniser: str = "dtw") -> dict[str, Any]:
    vad = energy_vad(x, SR, margin_db=VAD_MARGIN_DB, hangover=VAD_HANGOVER)
    segs = segments(vad, HOP_S, min_frames=VAD_MIN_FRAMES)
    words, embs = [], []
    cnn: KeywordCNN | None = None
    if recogniser == "cnn":
        cnn = KeywordCNN()
        cnn.load_state_dict(artefact["cnn_state"])
    for start, end in segs:
        # Drop the VAD hangover tail (silence/noise) before recognition: it distorted DTW
        # alignment (word accuracy 0.81 with it on fresh recordings).
        core_end = max(start + 0.05, end - VAD_HANGOVER * HOP_S)
        clip = x[int(start * SR) : int(core_end * SR)]
        if cnn is not None:
            p = cnn_predict(cnn, [clip])[0]
            wi, conf = int(p.argmax()), float(p.max())
        else:
            wi, dist = artefact["dtw"].predict(clip)
            conf = float(np.exp(-dist))  # monotone in distance; not a calibrated probability
        words.append({"start": start, "end": end, "word": VOCAB[wi], "confidence": round(conf, 3)})
        embs.append(speaker_embedding(clip))
    for w, spk in zip(words, diarize(embs), strict=True):
        w["speaker"] = spk
    return {
        "segments": words,
        "text": " ".join(str(w["word"]) for w in words),
        "speakers": len({w["speaker"] for w in words}),
        "recogniser": recogniser,
    }


def synthesize(text: str, speaker: Speaker | None = None, seed: int = 0) -> FloatArray:
    """Formant TTS for the command vocabulary. Unknown words raise (no silent skipping)."""
    words = text.lower().split()
    unknown = [w for w in words if w not in VOCAB]
    if unknown or not words:
        raise AudioError(f"can only say {VOCAB}; unknown: {unknown}")
    rng = np.random.default_rng(seed)
    spk = speaker or Speaker(f0=120.0, tract=1.0, rate=1.0)
    gap = np.zeros(int(0.4 * SR))
    parts = [gap]
    for w in words:
        parts += [synthesize_word(w, spk, rng), gap]
    return np.concatenate(parts)


class StreamingRecogniser:
    """Feed audio in chunks (e.g. 100 ms from a microphone/WebSocket); emits a word as soon as
    its segment closes. Latency = segment end + VAD hangover, not the end of the recording.
    The noise floor is learned from the first `calibration_s` seconds."""

    def __init__(
        self,
        artefact: dict[str, Any],
        calibration_s: float = 0.25,
        margin_db: float = VAD_MARGIN_DB,
        hangover: int = VAD_HANGOVER,
        min_frames: int = VAD_MIN_FRAMES,
    ) -> None:
        self.dtw: DTWRecogniser = artefact["dtw"]
        self.frame, self.hop = int(0.025 * SR), int(HOP_S * SR)
        self.buf = np.zeros(0)
        self.calib_frames = int(calibration_s / HOP_S)
        self.energies: list[float] = []
        self.margin, self.hangover, self.min_frames = margin_db, hangover, min_frames
        self.floor: float | None = None
        self.seg_start: int | None = None
        self.last_active = -(10**9)
        self.frame_idx = 0
        self.audio: list[FloatArray] = []

    def feed(self, chunk: FloatArray) -> list[dict[str, Any]]:
        self.audio.append(chunk)
        self.buf = np.concatenate([self.buf, chunk])
        out = []
        while len(self.buf) >= self.frame:
            f = self.buf[: self.frame]
            self.buf = self.buf[self.hop :]
            e = 10 * np.log10(float(np.mean(f**2)) + 1e-12)
            i = self.frame_idx
            self.frame_idx += 1
            if self.floor is None:
                self.energies.append(e)
                if len(self.energies) >= self.calib_frames:
                    self.floor = float(np.percentile(self.energies, 50))
                continue
            if e > self.floor + self.margin:
                self.last_active = i
                if self.seg_start is None:
                    self.seg_start = i
            elif self.seg_start is not None and i - self.last_active > self.hangover:
                if i - self.seg_start >= self.min_frames:
                    out.append(self._emit(self.seg_start, i))
                self.seg_start = None
        return out

    def _emit(self, start: int, end: int) -> dict[str, Any]:
        audio = np.concatenate(self.audio)
        core_end = max(start + 5, end - self.hangover)  # drop the hangover tail, as in batch mode
        clip = audio[start * self.hop : core_end * self.hop + self.frame]
        wi, dist = self.dtw.predict(clip)
        return {
            "start": round(start * HOP_S, 3),
            "end": round(end * HOP_S, 3),
            "word": VOCAB[wi],
            "confidence": round(float(np.exp(-dist)), 3),
        }


def diarization_accuracy(true: list[int], pred: list[int]) -> float:
    """Best accuracy over label permutations (cluster ids are arbitrary)."""
    k = max(max(true), max(pred)) + 1
    best = 0.0
    for perm in permutations(range(k)):
        best = max(best, float(np.mean([perm[p] == t for t, p in zip(true, pred, strict=True)])))
    return best
