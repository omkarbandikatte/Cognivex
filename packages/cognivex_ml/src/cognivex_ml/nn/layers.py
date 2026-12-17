"""Neural-network layers built on the autograd `Tensor`.

Initialisation matters. Weights that are too large make activations explode; too small, and
signals vanish. **Xavier/Glorot** (var = 2 / (fan_in + fan_out)) keeps the variance stable for
tanh/sigmoid. **He/Kaiming** (var = 2 / fan_in) compensates for ReLU zeroing half its inputs.
"""

import itertools
from collections.abc import Iterator

import numpy as np

from cognivex_ml.nn.autograd import Tensor, concat


class Module:
    training = True

    def parameters(self) -> Iterator[Tensor]:
        for value in vars(self).values():
            if isinstance(value, Tensor) and value.requires_grad:
                yield value
            elif isinstance(value, Module):
                yield from value.parameters()
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, Module):
                        yield from item.parameters()

    def train(self, mode: bool = True) -> "Module":
        self.training = mode
        for value in vars(self).values():
            if isinstance(value, Module):
                value.train(mode)
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, Module):
                        item.train(mode)
        return self

    def eval(self) -> "Module":
        return self.train(False)

    def zero_grad(self) -> None:
        for p in self.parameters():
            p.zero_grad()


def init_weight(fan_in: int, fan_out: int, scheme: str, rng: np.random.Generator) -> Tensor:
    if scheme == "he":
        std = np.sqrt(2.0 / fan_in)
    elif scheme == "xavier":
        std = np.sqrt(2.0 / (fan_in + fan_out))
    else:
        raise ValueError(scheme)
    return Tensor(rng.normal(0.0, std, (fan_in, fan_out)), requires_grad=True)


class Linear(Module):
    def __init__(self, n_in: int, n_out: int, init: str = "he", seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.W = init_weight(n_in, n_out, init, rng)
        self.b = Tensor(np.zeros(n_out), requires_grad=True)

    def __call__(self, x: Tensor) -> Tensor:
        return x @ self.W + self.b


class Dropout(Module):
    """Inverted dropout: zero activations with probability p during training, scale the rest
    by 1/(1-p), so evaluation needs no change. It's a cheap ensemble of thinned networks."""

    def __init__(self, p: float = 0.5, seed: int = 0) -> None:
        self.p = p
        self.rng = np.random.default_rng(seed)

    def __call__(self, x: Tensor) -> Tensor:
        if not self.training or self.p == 0.0:
            return x
        mask = (self.rng.random(x.shape) >= self.p) / (1.0 - self.p)
        return x * mask


class MLP(Module):
    def __init__(self, sizes: list[int], dropout: float = 0.0, seed: int = 0) -> None:
        pairs = itertools.pairwise(sizes)
        self.layers = [Linear(a, b, seed=seed + i) for i, (a, b) in enumerate(pairs)]
        self.drop = Dropout(dropout, seed)

    def __call__(self, x: Tensor) -> Tensor:
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = self.drop(x.relu())
        return x


class Conv2d(Module):
    """2-D convolution as one matrix multiply over unfolded patches (the im2col trick).

    A conv layer slides the same small filter over the image: **weight sharing** (far fewer
    parameters than dense) and **translation equivariance** (a shifted input gives a shifted
    output). Output size: (H - k) / stride + 1.
    """

    def __init__(self, c_in: int, c_out: int, k: int, stride: int = 1, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.k, self.stride, self.c_out = k, stride, c_out
        self.W = init_weight(c_in * k * k, c_out, "he", rng)
        self.b = Tensor(np.zeros(c_out), requires_grad=True)

    def __call__(self, x: Tensor) -> Tensor:
        n, _, _, w = x.shape
        oh, ch, rows, cc = self._index_cache(x.shape)
        ow = (w - self.k) // self.stride + 1
        patches = x[(slice(None), ch, rows, cc)]  # differentiable gather (N, oh*ow, C*k*k)
        out = patches @ self.W + self.b  # (N, oh*ow, c_out)
        return out.transpose(0, 2, 1).reshape(n, self.c_out, oh, ow)

    def _index_cache(
        self, shape: tuple[int, ...]
    ) -> tuple[int, np.ndarray, np.ndarray, np.ndarray]:
        """Index arrays that unfold every k x k receptive field into one row (im2col)."""
        _, c, h, w = shape
        k, s = self.k, self.stride
        oh, ow = (h - k) // s + 1, (w - k) // s + 1
        i0 = np.tile(np.repeat(np.arange(k), k), c)
        i1 = s * np.repeat(np.arange(oh), ow)
        j0 = np.tile(np.arange(k), k * c)
        j1 = s * np.tile(np.arange(ow), oh)
        ch = np.repeat(np.arange(c), k * k)[None, :]
        return oh, ch, i0[None, :] + i1[:, None], j0[None, :] + j1[:, None]


class LSTMCell(Module):
    """One LSTM step.

        i, f, o = sigmoid(...)   input, forget and output gates
        g = tanh(...)            candidate
        c' = f * c + i * g       cell state: an additive path
        h' = o * tanh(c')

    The additive cell update lets gradients flow across many steps without being repeatedly
    multiplied by a weight matrix. That's what fixes the vanishing gradients of a plain RNN.
    The forget-gate bias starts at 1, so the cell remembers by default.
    """

    def __init__(self, n_in: int, n_hidden: int, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        self.n_hidden = n_hidden
        self.Wx = init_weight(n_in, 4 * n_hidden, "xavier", rng)
        self.Wh = init_weight(n_hidden, 4 * n_hidden, "xavier", rng)
        b = np.zeros(4 * n_hidden)
        b[n_hidden : 2 * n_hidden] = 1.0
        self.b = Tensor(b, requires_grad=True)

    def __call__(self, x: Tensor, h: Tensor, c: Tensor) -> tuple[Tensor, Tensor]:
        z = x @ self.Wx + h @ self.Wh + self.b
        H = self.n_hidden
        i = z[:, 0:H].sigmoid()
        f = z[:, H : 2 * H].sigmoid()
        g = z[:, 2 * H : 3 * H].tanh()
        o = z[:, 3 * H : 4 * H].sigmoid()
        c_next = f * c + i * g
        return o * c_next.tanh(), c_next


class LSTM(Module):
    """Runs an LSTMCell over a (batch, time, features) sequence; returns all hidden states."""

    def __init__(self, n_in: int, n_hidden: int, seed: int = 0) -> None:
        self.cell = LSTMCell(n_in, n_hidden, seed)

    def __call__(self, x: Tensor) -> tuple[Tensor, Tensor]:
        n, t, _ = x.shape
        h = Tensor(np.zeros((n, self.cell.n_hidden)))
        c = Tensor(np.zeros((n, self.cell.n_hidden)))
        outs = []
        for step in range(t):
            h, c = self.cell(x[:, step, :], h, c)
            outs.append(h.reshape(n, 1, self.cell.n_hidden))
        return concat(outs, axis=1), h
