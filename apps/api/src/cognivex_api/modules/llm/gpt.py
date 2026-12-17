"""A tiny decoder-only transformer (GPT) and LoRA, in PyTorch.

Block (pre-norm): x = x + Attn(LN(x)); x = x + MLP(LN(x)).
Pre-norm keeps the residual stream an identity path, so deep stacks train stably.
Attention uses `F.scaled_dot_product_attention(is_causal=True)`, which computes the same thing
as our NumPy version but with fused kernels (FlashAttention where available).
Weight tying: the output projection reuses the token embedding matrix. That saves parameters
and usually improves perplexity.

LoRA: freeze W and learn a low-rank update, W' = W + (alpha / r) * B A, with A (r x in) and
B (out x r). B starts at zero, so training starts exactly at the base model. The trainable
parameters are r * (in + out) instead of in * out. QLoRA does the same thing on a 4-bit
quantised frozen base.
"""

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F  # noqa: N812 (PyTorch convention)
from torch import nn


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int
    block_size: int = 64
    n_layer: int = 2
    n_head: int = 4
    d_model: int = 64
    dropout: float = 0.1


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.n_head, self.dropout = cfg.n_head, cfg.dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        q, k, v = self.qkv(x).split(d, dim=2)
        q, k, v = (z.view(b, t, self.n_head, d // self.n_head).transpose(1, 2) for z in (q, k, v))
        y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True, dropout_p=self.dropout if self.training else 0.0
        )
        out: torch.Tensor = self.proj(y.transpose(1, 2).contiguous().view(b, t, d))
        return out


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(cfg.d_model), nn.LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.d_model, 4 * cfg.d_model),
            nn.GELU(),
            nn.Linear(4 * cfg.d_model, cfg.d_model),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        out: torch.Tensor = x + self.mlp(self.ln2(x))
        return out


class GPT(nn.Module):
    def __init__(self, cfg: GPTConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos = nn.Embedding(cfg.block_size, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.head.weight = self.tok.weight  # weight tying
        self.apply(self._init)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear | nn.Embedding):
            nn.init.normal_(m.weight, 0.0, 0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        t = idx.shape[1]
        x = self.tok(idx) + self.pos(torch.arange(t, device=idx.device))
        for blk in self.blocks:
            x = blk(x)
        logits: torch.Tensor = self.head(self.ln_f(x))
        loss = None if targets is None else F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new: int,
        temperature: float = 0.8,
        top_k: int | None = 20,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        self.eval()
        for _ in range(max_new):
            logits, _ = self(idx[:, -self.cfg.block_size :])
            z = logits[:, -1] / temperature
            if top_k is not None:
                kth = torch.topk(z, min(top_k, z.shape[-1])).values[:, -1:]
                z = z.masked_fill(z < kth, float("-inf"))
            nxt = torch.multinomial(F.softmax(z, -1), 1, generator=generator)
            idx = torch.cat([idx, nxt], 1)
        return idx


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r: int = 4, alpha: float = 8.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.A = nn.Parameter(torch.randn(r, base.in_features) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r))
        self.scale = alpha / r

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.base(x) + (x @ self.A.T @ self.B.T) * self.scale
        return out

    def merged(self) -> nn.Linear:
        """Fold the update into W for zero-overhead inference."""
        lin = nn.Linear(
            self.base.in_features, self.base.out_features, bias=self.base.bias is not None
        )
        with torch.no_grad():
            lin.weight.copy_(self.base.weight + self.scale * self.B @ self.A)
            if self.base.bias is not None and lin.bias is not None:
                lin.bias.copy_(self.base.bias)
        return lin


def apply_lora(model: GPT, r: int = 4, alpha: float = 8.0) -> GPT:
    """Freeze everything, then add LoRA adapters to the attention qkv/proj layers."""
    for p in model.parameters():
        p.requires_grad_(False)
    for blk in model.blocks:
        attn = blk.attn
        if not isinstance(attn, CausalSelfAttention):
            raise TypeError("unexpected block layout")
        attn.qkv = LoRALinear(attn.qkv, r, alpha)  # type: ignore[assignment]
        attn.proj = LoRALinear(attn.proj, r, alpha)  # type: ignore[assignment]
    return model


def count_params(model: nn.Module) -> tuple[int, int]:
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
