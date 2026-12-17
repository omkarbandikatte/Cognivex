import numpy as np
import pytest
from scipy.fft import dct

from cognivex_ml.audio import (
    ctc_greedy_decode,
    ctc_loss,
    dct2,
    dft,
    dtw,
    energy_vad,
    fft,
    hz_to_mel,
    log_mel,
    mel_filterbank,
    mel_to_hz,
    mfcc,
    pitch_autocorr,
    segments,
    stft_power,
)

rng = np.random.default_rng(0)
SR = 16_000


def test_dft_and_fft_match_numpy() -> None:
    x = rng.normal(size=64)
    np.testing.assert_allclose(dft(x), np.fft.fft(x), atol=1e-9)
    np.testing.assert_allclose(fft(x), np.fft.fft(x), atol=1e-9)
    with pytest.raises(ValueError):
        fft(rng.normal(size=48))


def test_stft_peak_at_tone_frequency() -> None:
    t = np.arange(SR) / SR
    p = stft_power(np.sin(2 * np.pi * 1000 * t), n_fft=512, hop=160)
    peak_bin = int(p.mean(0).argmax())
    assert abs(peak_bin * SR / 512 - 1000) <= SR / 512  # within one bin


def test_mel_scale_and_filterbank() -> None:
    assert float(hz_to_mel(1000.0)) == pytest.approx(1000.0, rel=1e-3)  # by construction
    np.testing.assert_allclose(mel_to_hz(hz_to_mel(np.array([200.0, 4000.0]))), [200.0, 4000.0])
    fb = mel_filterbank(40, 512, SR)
    assert fb.shape == (40, 257) and fb.min() >= 0 and fb.max() <= 1.0
    widths = (fb > 0).sum(1)
    assert widths[-1] > widths[0]  # higher-frequency filters are wider


def test_dct_and_mfcc_shapes() -> None:
    x = rng.normal(size=(5, 40))
    np.testing.assert_allclose(dct2(x, 13), dct(x, type=2, norm="ortho")[:, :13], atol=1e-10)
    sig = rng.normal(size=SR // 2)
    assert log_mel(sig, SR).shape[1] == 40 and mfcc(sig, SR).shape[1] == 13


def test_vad_finds_speech_region() -> None:
    t = np.arange(SR * 2) / SR
    x = 0.01 * rng.normal(size=len(t))
    x[8000:20000] += 0.5 * np.sin(2 * np.pi * 220 * t[8000:20000])
    segs = segments(energy_vad(x, SR), hop_s=0.01)
    assert len(segs) == 1
    start, end = segs[0]
    assert 0.45 <= start <= 0.55 and 1.24 <= end <= 1.4  # hangover extends the end slightly


def test_pitch_autocorrelation() -> None:
    t = np.arange(1024) / SR
    voiced = np.sin(2 * np.pi * 150 * t) + 0.5 * np.sin(2 * np.pi * 300 * t)
    assert pitch_autocorr(voiced, SR) == pytest.approx(150, rel=0.03)
    assert pitch_autocorr(rng.normal(size=1024), SR) == 0.0  # white noise has no periodic peak
    assert pitch_autocorr(np.zeros(1024), SR) == 0.0


def test_dtw_is_speed_invariant() -> None:
    base = np.sin(np.linspace(0, 3 * np.pi, 40))[:, None]
    slow = np.sin(np.linspace(0, 3 * np.pi, 70))[:, None]
    other = np.cos(np.linspace(0, 3 * np.pi, 40))[:, None]
    assert dtw(base, base) == 0.0
    assert dtw(base, slow) < dtw(base, other) / 5


def test_ctc_matches_pytorch_and_greedy_decode() -> None:
    torch = pytest.importorskip("torch")
    T, C = 12, 5
    logits = rng.normal(size=(T, C))
    lp = logits - np.log(np.exp(logits).sum(1, keepdims=True))
    target = [1, 2, 2, 3]  # repeated label needs a blank between
    ref = torch.nn.functional.ctc_loss(
        torch.tensor(lp)[:, None, :],
        torch.tensor([target]),
        torch.tensor([T]),
        torch.tensor([len(target)]),
        blank=0,
        reduction="sum",
    )
    assert ctc_loss(lp, target) == pytest.approx(float(ref), rel=1e-9)
    frames = [0, 1, 1, 0, 2, 0, 2, 2, 3, 0]
    one_hot = np.log(np.eye(C)[frames] * 0.96 + 0.01)
    assert ctc_greedy_decode(one_hot) == [1, 2, 2, 3]
