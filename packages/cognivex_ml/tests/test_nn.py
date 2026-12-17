"""Scratch autograd: gradient checks against finite differences and against PyTorch."""

import numpy as np
import pytest

from cognivex_ml.nn import (
    LSTM,
    MLP,
    SGD,
    Adam,
    Conv2d,
    Dropout,
    Linear,
    Tensor,
    bce_with_logits,
    cross_entropy,
    mse,
)
from cognivex_ml.optim import numerical_gradient

rng = np.random.default_rng(0)


def check_grad(build, shape: tuple[int, ...], atol: float = 1e-6) -> None:  # type: ignore[no-untyped-def]
    x0 = rng.normal(size=shape)
    x = Tensor(x0, requires_grad=True)
    build(x).backward()
    assert x.grad is not None
    num = numerical_gradient(lambda v: float(build(Tensor(v)).data), x0)
    np.testing.assert_allclose(x.grad, num, atol=atol, rtol=1e-5)


@pytest.mark.parametrize(
    "fn",
    [
        lambda x: (x * x + 3 * x).sum(),
        lambda x: (x / (x * x + 1.0)).sum(),
        lambda x: x.tanh().sum(),
        lambda x: x.sigmoid().mean(),
        lambda x: (x.exp() + 1.0).log().sum(),
        lambda x: x.relu().sum(),
        lambda x: x.max(axis=1).sum(),
        lambda x: x.log_softmax(axis=-1)[:, 0].sum(),
        lambda x: (x.transpose(1, 0) @ x).sum(),
        lambda x: x.reshape(6, 2)[1:4].sum(),
        lambda x: (x + Tensor(np.ones(4))).sum(axis=0).sum(),  # broadcasting
    ],
)
def test_elementwise_and_shape_grads(fn) -> None:  # type: ignore[no-untyped-def]
    check_grad(fn, (3, 4))


def test_losses_gradients() -> None:
    labels = np.array([0, 2, 1])
    check_grad(lambda z: cross_entropy(z, labels), (3, 3))
    y = Tensor(np.array([[1.0], [0.0], [1.0]]))
    check_grad(lambda z: bce_with_logits(z, y), (3, 1))
    check_grad(lambda z: mse(z, Tensor(np.zeros((3, 1)))), (3, 1))


def test_bce_is_stable_for_large_logits() -> None:
    loss = bce_with_logits(
        Tensor(np.array([[1000.0], [-1000.0]])), Tensor(np.array([[1.0], [0.0]]))
    )
    assert loss.data == pytest.approx(0.0, abs=1e-12)


def test_conv_and_lstm_gradients() -> None:
    conv = Conv2d(2, 3, k=3, stride=1, seed=1)
    check_grad(lambda x: conv(x).sum(), (1, 2, 5, 5))
    lstm = LSTM(3, 4, seed=2)
    check_grad(lambda x: lstm(x)[1].sum(), (2, 4, 3), atol=1e-5)


def test_matches_pytorch() -> None:
    torch = pytest.importorskip("torch")
    x0, w0 = rng.normal(size=(4, 3)), rng.normal(size=(3, 2))
    x, w = Tensor(x0, requires_grad=True), Tensor(w0, requires_grad=True)
    labels = np.array([0, 1, 1, 0])
    loss = cross_entropy((x @ w).tanh(), labels)
    loss.backward()
    tx = torch.tensor(x0, requires_grad=True)
    tw = torch.tensor(w0, requires_grad=True)
    tl = torch.nn.functional.cross_entropy(torch.tanh(tx @ tw), torch.tensor(labels))
    tl.backward()
    assert loss.data == pytest.approx(tl.item())
    assert w.grad is not None and x.grad is not None
    np.testing.assert_allclose(w.grad, tw.grad.numpy(), atol=1e-10)
    np.testing.assert_allclose(x.grad, tx.grad.numpy(), atol=1e-10)
    # Conv2d forward equals torch's conv2d with the same weights.
    conv = Conv2d(2, 3, k=3, stride=2, seed=0)
    img = rng.normal(size=(2, 2, 7, 7))
    ours = conv(Tensor(img)).data
    tweight = torch.tensor(conv.W.data.T.reshape(3, 2, 3, 3))
    ref = torch.nn.functional.conv2d(
        torch.tensor(img), tweight, torch.tensor(conv.b.data), stride=2
    )
    np.testing.assert_allclose(ours, ref.numpy(), atol=1e-10)


def test_mlp_learns_xor_with_adam() -> None:
    X = Tensor(np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float))
    y = np.array([0, 1, 1, 0])
    model = MLP([2, 8, 2], seed=3)
    opt = Adam(model.parameters(), lr=0.05)
    for _ in range(300):
        opt.zero_grad()
        loss = cross_entropy(model(X), y)
        loss.backward()
        opt.step()
    assert loss.data < 0.05
    assert (model(X).data.argmax(1) == y).all()


def test_sgd_momentum_reduces_loss() -> None:
    X = rng.normal(size=(64, 3))
    y = X @ np.array([[1.0], [-2.0], [0.5]]) + 0.1
    layer = Linear(3, 1, init="xavier")
    opt = SGD(layer.parameters(), lr=0.05, momentum=0.9)
    first: float | None = None
    for _ in range(200):
        opt.zero_grad()
        loss = mse(layer(Tensor(X)), Tensor(y))
        first = first if first is not None else float(loss.data)
        loss.backward()
        opt.step()
    assert first is not None and float(loss.data) < first / 100
    np.testing.assert_allclose(layer.W.data.ravel(), [1.0, -2.0, 0.5], atol=0.02)


def test_dropout_train_vs_eval() -> None:
    d = Dropout(0.5, seed=0)
    x = Tensor(np.ones((1000,)))
    out = d(x).data
    assert set(np.unique(out)) <= {0.0, 2.0}
    assert abs(out.mean() - 1.0) < 0.1  # inverted dropout preserves the expectation
    d.eval()
    np.testing.assert_array_equal(d(x).data, x.data)


def test_he_init_keeps_activation_scale() -> None:
    x = Tensor(rng.normal(size=(512, 256)))
    for i in range(10):
        x = Linear(256, 256, init="he", seed=i)(x).relu()
    assert 0.3 < float(np.sqrt((x.data**2).mean())) < 3.0  # no explosion/vanishing over 10 layers
