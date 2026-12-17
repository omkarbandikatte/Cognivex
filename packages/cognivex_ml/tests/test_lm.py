import numpy as np
import pytest

from cognivex_ml.lm import (
    BPETokenizer,
    MultiHeadSelfAttention,
    causal_mask,
    dequantize_int8,
    distillation_loss,
    dpo_loss,
    filter_logits,
    quantize_int8,
    rope,
    sample,
    scaled_dot_product_attention,
    sinusoidal_positions,
)

CORPUS = "the delivery is late. the delivery was late again. late delivery, refund please! " * 20
rng = np.random.default_rng(0)


def test_bpe_round_trip_and_compression() -> None:
    tok = BPETokenizer().train(CORPUS, vocab_size=270)
    for text in ["the delivery is late", "unseen wörds & émojis 🚚", "<|endoftext|>after"]:
        assert tok.decode(tok.encode(text)) == text
    assert len(tok.encode("the delivery is late")) < len(b"the delivery is late")
    assert tok.encode("<|endoftext|>") == [tok.special["<|endoftext|>"]]
    assert tok.vocab_size == 270
    with pytest.raises(ValueError):
        BPETokenizer().train(CORPUS, vocab_size=100)


def test_attention_matches_pytorch() -> None:
    torch = pytest.importorskip("torch")
    q, k, v = (rng.normal(size=(2, 5, 8)) for _ in range(3))
    ours, w = scaled_dot_product_attention(q, k, v, causal_mask(5))
    ref = torch.nn.functional.scaled_dot_product_attention(
        torch.tensor(q), torch.tensor(k), torch.tensor(v), is_causal=True
    )
    np.testing.assert_allclose(ours, ref.numpy(), atol=1e-10)
    assert np.allclose(np.triu(w[0], 1), 0.0)  # no attention to the future
    np.testing.assert_allclose(w.sum(-1), 1.0)


def test_rope_gives_relative_positions() -> None:
    q, k = rng.normal(size=(1, 8)), rng.normal(size=(1, 8))

    def score(m: int, n: int) -> float:
        qm = rope(q, np.array([m]))
        kn = rope(k, np.array([n]))
        return float((qm @ kn.T).item())

    assert score(3, 1) == pytest.approx(score(10, 8))  # same offset -> same score
    assert score(3, 1) != pytest.approx(score(3, 2))
    pe = sinusoidal_positions(16, 8)
    assert pe.shape == (16, 8) and np.abs(pe).max() <= 1.0


def test_kv_cache_matches_full_recompute() -> None:
    attn = MultiHeadSelfAttention(d_model=16, n_heads=4, seed=0)
    x = rng.normal(size=(6, 16))
    full = attn(x)
    attn.reset_cache()
    step = [attn(x[i : i + 1], use_cache=True) for i in range(6)]
    np.testing.assert_allclose(np.vstack(step), full, atol=1e-12)


def test_sampling_filters() -> None:
    logits = np.log(np.array([0.5, 0.3, 0.15, 0.05]))
    assert np.isinf(filter_logits(logits, top_k=2)[2:]).all()
    kept = np.isfinite(filter_logits(logits, top_p=0.75))
    assert kept.tolist() == [True, True, False, False]  # 0.5 + 0.3 >= 0.75
    draws = [sample(logits, rng, temperature=0.01) for _ in range(50)]
    assert set(draws) == {0}  # low temperature ~ greedy
    with pytest.raises(ValueError):
        filter_logits(logits, temperature=0)


def test_int8_quantisation_error_bound() -> None:
    w = rng.normal(size=(32, 64))
    w[0, 0] = 50.0  # outlier only affects row 0's scale
    q, scale = quantize_int8(w)
    err = np.abs(dequantize_int8(q, scale) - w)
    assert q.dtype == np.int8
    assert (err <= scale / 2 + 1e-12).all()
    assert err[1:].max() < err[0].max()


def test_distillation_and_dpo() -> None:
    t = rng.normal(size=(4, 10))
    assert distillation_loss(t, t) == pytest.approx(0.0, abs=1e-12)
    assert distillation_loss(rng.normal(size=(4, 10)), t) > 0
    # Policy prefers the chosen answer more than the reference does -> lower loss.
    good = dpo_loss(-1.0, -5.0, -3.0, -3.0)
    bad = dpo_loss(-5.0, -1.0, -3.0, -3.0)
    neutral = dpo_loss(-3.0, -3.0, -3.0, -3.0)
    assert good < neutral < bad
    assert neutral == pytest.approx(np.log(2))
