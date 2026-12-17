"""Speech-processing algorithms: VAD, pitch, DTW and CTC.

* Energy VAD: frames whose log energy is a margin above the noise floor (a low percentile) are
  speech; then hangover smoothing fills short gaps so words aren't chopped. Fails in loud
  non-stationary noise; learned VADs (Silero, WebRTC's GMM) do better.
* Pitch (f0) by autocorrelation: a periodic signal correlates with itself shifted by one period;
  pick the strongest lag in the plausible voice range (60-400 Hz).
* DTW: align two sequences that vary in speed (people say words fast or slow). Dynamic
  programming over a cost matrix, O(N M). It was the classic isolated-word recogniser.
* CTC (Connectionist Temporal Classification): lets a network emit one label (or a blank) per
  frame without frame-level alignments. The loss sums the probability of every alignment that
  collapses to the transcript, using a forward (alpha) recursion over the blank-extended label
  sequence. Greedy decoding: take the argmax per frame, merge repeats, remove blanks.
"""

import numpy as np
from numpy.typing import NDArray

from cognivex_ml.audio.spectral import frame_signal

FloatArray = NDArray[np.float64]


def frame_energy_db(x: FloatArray, frame: int, hop: int) -> FloatArray:
    f = frame_signal(x, frame, hop)
    result: FloatArray = 10 * np.log10((f**2).mean(1) + 1e-12)
    return result


def energy_vad(
    x: FloatArray,
    sr: int,
    frame_ms: int = 25,
    hop_ms: int = 10,
    margin_db: float = 10.0,
    hangover: int = 8,
) -> NDArray[np.bool_]:
    frame, hop = sr * frame_ms // 1000, sr * hop_ms // 1000
    e = frame_energy_db(x, frame, hop)
    floor = np.percentile(e, 10)
    active = e > floor + margin_db
    out = active.copy()
    last = -(10**9)
    for i, a in enumerate(active):  # hangover: keep "speech" for a few frames after activity
        if a:
            last = i
        elif i - last <= hangover:
            out[i] = True
    return out


def segments(
    mask: NDArray[np.bool_], hop_s: float, min_frames: int = 5
) -> list[tuple[float, float]]:
    out, start = [], None
    for i, m in enumerate([*mask, False]):
        if m and start is None:
            start = i
        elif not m and start is not None:
            if i - start >= min_frames:
                out.append((round(start * hop_s, 3), round(i * hop_s, 3)))
            start = None
    return out


def pitch_autocorr(frame: FloatArray, sr: int, fmin: float = 60.0, fmax: float = 400.0) -> float:
    x = frame - frame.mean()
    ac = np.correlate(x, x, mode="full")[len(x) - 1 :]
    lo, hi = int(sr / fmax), min(int(sr / fmin), len(ac) - 1)
    if hi <= lo or ac[0] <= 0:
        return 0.0
    lag = lo + int(np.argmax(ac[lo:hi]))
    return sr / lag if ac[lag] > 0.3 * ac[0] else 0.0  # weak peak = unvoiced


def dtw(a: FloatArray, b: FloatArray) -> float:
    """DTW distance between feature sequences (frames x dims), normalised by path length bound."""
    cost = np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)
    n, m = cost.shape
    acc = np.full((n + 1, m + 1), np.inf)
    acc[0, 0] = 0.0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            acc[i, j] = cost[i - 1, j - 1] + min(acc[i - 1, j], acc[i, j - 1], acc[i - 1, j - 1])
    return float(acc[n, m] / (n + m))


def ctc_loss(log_probs: FloatArray, target: list[int], blank: int = 0) -> float:
    """Negative log-likelihood of `target` under per-frame log-probabilities (T x C)."""
    ext = [blank]
    for t in target:
        ext += [t, blank]
    T, S = log_probs.shape[0], len(ext)
    alpha = np.full((T, S), -np.inf)
    alpha[0, 0] = log_probs[0, blank]
    if S > 1:
        alpha[0, 1] = log_probs[0, ext[1]]
    for t in range(1, T):
        for s in range(S):
            terms = [alpha[t - 1, s]]
            if s >= 1:
                terms.append(alpha[t - 1, s - 1])
            if s >= 2 and ext[s] != blank and ext[s] != ext[s - 2]:
                terms.append(alpha[t - 1, s - 2])  # skip the blank between different labels
            alpha[t, s] = np.logaddexp.reduce(terms) + log_probs[t, ext[s]]
    end = np.logaddexp(alpha[T - 1, S - 1], alpha[T - 1, S - 2]) if S > 1 else alpha[T - 1, S - 1]
    return float(-end)


def ctc_greedy_decode(log_probs: FloatArray, blank: int = 0) -> list[int]:
    best = log_probs.argmax(1)
    out: list[int] = []
    prev = -1
    for b in best:
        if b != prev and b != blank:
            out.append(int(b))
        prev = int(b)
    return out
