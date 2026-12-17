import numpy as np
import pytest
from scipy import ndimage, signal

from cognivex_ml.vision import (
    alpha_bar,
    average_precision,
    background_subtract,
    bounding_boxes,
    connected_components,
    convolve2d,
    equalize_histogram,
    gaussian_kernel,
    iou,
    linear_beta_schedule,
    motion_scores,
    nms,
    otsu_threshold,
    predict_x0,
    q_sample,
    read_text,
    render_text,
    sobel,
)

rng = np.random.default_rng(0)


def test_convolution_matches_scipy() -> None:
    img, k = rng.random((20, 17)), rng.random((3, 5))
    ref = signal.convolve2d(np.pad(img, ((1, 1), (2, 2)), mode="reflect"), k, mode="valid")
    np.testing.assert_allclose(convolve2d(img, k), ref, atol=1e-12)
    g = gaussian_kernel(5, 1.0)
    assert g.sum() == pytest.approx(1.0) and g[2, 2] == g.max()


def test_sobel_finds_vertical_edge() -> None:
    img = np.zeros((10, 10))
    img[:, 5:] = 1.0
    gx, gy, mag = sobel(img)
    assert gx[:, 4:6].min() > 0 and np.abs(gy).max() == pytest.approx(0.0)
    assert mag[:, 0].max() == 0.0


def test_histogram_equalisation_spreads_contrast() -> None:
    img = 0.4 + 0.1 * rng.random((50, 50))  # squeezed into [0.4, 0.5]
    out = equalize_histogram(img)
    assert out.min() == pytest.approx(0.0) and out.max() == pytest.approx(1.0)
    assert np.corrcoef(img.ravel(), out.ravel())[0, 1] > 0.95  # order preserved


def test_otsu_and_components_match_scipy() -> None:
    img = 0.2 + 0.05 * rng.normal(size=(40, 40))
    img[5:12, 5:15] = 0.8
    img[25:35, 20:22] = 0.8
    t = otsu_threshold(img)
    assert 0.3 < t < 0.7
    labels, n = connected_components(img > t)
    _, n_ref = ndimage.label(img > t)
    assert n == n_ref  # identical labelling to scipy (incl. noise specks Otsu lets through)
    boxes = bounding_boxes(labels, n, min_area=5)  # area filter removes the specks
    assert boxes == [(5, 5, 15, 12, 70), (20, 25, 22, 35, 20)]


def test_iou_nms_and_ap() -> None:
    assert iou((0, 0, 2, 2), (1, 1, 3, 3)) == pytest.approx(1 / 7)
    assert iou((0, 0, 1, 1), (2, 2, 3, 3)) == 0.0
    boxes = [(0.0, 0.0, 10.0, 10.0), (1.0, 1.0, 11.0, 11.0), (20.0, 20.0, 30.0, 30.0)]
    assert nms(boxes, [0.9, 0.8, 0.7], 0.5) == [0, 2]
    gts = {0: [(0.0, 0.0, 10.0, 10.0)], 1: [(0.0, 0.0, 10.0, 10.0)]}
    perfect = [(0, (0.0, 0.0, 10.0, 10.0), 0.9), (1, (0.0, 0.0, 10.0, 10.0), 0.8)]
    assert average_precision(perfect, gts) == pytest.approx(1.0)
    # A top-scored false positive: precision 0, 1/2, 2/3 at recall 0, .5, 1; the interpolated
    # envelope takes max precision at recall >= r, so both recall steps get 2/3.
    noisy = [(0, (50.0, 50.0, 60.0, 60.0), 0.95), *perfect]
    assert average_precision(noisy, gts) == pytest.approx(2 / 3)


def test_ocr_reads_serials_with_noise() -> None:
    for text in ["HEL-0042", "731-985", "E6"]:
        img = render_text(text) + 0.08 * rng.normal(size=render_text(text).shape)
        decoded, conf = read_text(np.clip(img, 0, 1))
        assert decoded == text
        assert float(np.median(conf)) > 0.9
    assert read_text(np.ones((10, 10))) == ("", [])


def test_diffusion_forward_process() -> None:
    abar = alpha_bar(linear_beta_schedule(1000))
    assert abar[0] > 0.999 and abar[-1] < 1e-4  # ends in (almost) pure noise
    assert np.all(np.diff(abar) < 0)
    x0 = rng.normal(size=(2000,))
    eps = rng.normal(size=(2000,))
    xt = q_sample(x0, 500, abar, eps)
    assert xt.var() == pytest.approx(1.0, abs=0.1)  # variance preserving
    np.testing.assert_allclose(predict_x0(xt, 500, abar, eps), x0, atol=1e-10)


def test_video_motion() -> None:
    frames = np.zeros((6, 20, 20))
    for t in range(3, 6):
        frames[t, 5:10, 2 + 3 * t : 6 + 3 * t] = 1.0  # object appears at t=3, then moves
    scores = motion_scores(frames)
    assert scores[:2].max() == 0.0 and scores[2] > 0 and scores[3] > 0
    masks = background_subtract(frames)
    assert not masks[:3].any() and masks[4].sum() > 0
