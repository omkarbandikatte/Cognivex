"""Pre-train a tiny GPT on a tenant's ticket corpus, then LoRA fine-tune it on one category.

Pipeline: train the scratch BPE tokenizer on the corpus, encode it into one token stream with
<|endoftext|> separators, split it 90/10 *by document*, then train next-token prediction on
random windows. We report validation loss and perplexity against a unigram baseline. The
model must beat "predict the token frequencies" to have learned anything about context.

The model is small (~100k params) so it trains on CPU in seconds. It is an educational
artefact, not a useful assistant. Phase 07 routes real generation to proper models.
"""

import random
from typing import Any

import numpy as np
import torch
from sqlalchemy import select
from sqlalchemy.orm import Session

from cognivex_api.modules.llm.gpt import GPT, GPTConfig, apply_lora, count_params
from cognivex_api.modules.text.models import SupportTicket
from cognivex_ml.lm import BPETokenizer

EOT = "<|endoftext|>"


def _docs(session: Session, tenant_id: int, category: str | None = None) -> list[str]:
    q = select(SupportTicket.body).where(SupportTicket.tenant_id == tenant_id)
    if category:
        q = q.where(SupportTicket.category == category)
    return list(session.scalars(q))


def _stream(tok: BPETokenizer, docs: list[str]) -> torch.Tensor:
    ids: list[int] = []
    for d in docs:
        ids.extend(tok.encode(d))
        ids.append(tok.special[EOT])
    return torch.tensor(ids, dtype=torch.long)


def _batch(
    data: torch.Tensor, block: int, bs: int, g: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    ix = torch.randint(len(data) - block - 1, (bs,), generator=g)
    x = torch.stack([data[i : i + block] for i in ix])
    y = torch.stack([data[i + 1 : i + block + 1] for i in ix])
    return x, y


@torch.no_grad()
def _eval_loss(model: GPT, data: torch.Tensor, block: int) -> float:
    model.eval()
    n = (len(data) - 1) // block
    x = data[: n * block].view(n, block)
    y = data[1 : n * block + 1].view(n, block)
    _, loss = model(x, y)
    if loss is None:
        raise RuntimeError("targets were given, loss must exist")
    return float(loss)


def _unigram_loss(train: torch.Tensor, val: torch.Tensor, vocab: int) -> float:
    counts = torch.bincount(train, minlength=vocab).double() + 1.0
    logp = torch.log(counts / counts.sum())
    return float(-logp[val].mean())


def _train(
    model: GPT, train: torch.Tensor, steps: int, lr: float, g: torch.Generator
) -> list[float]:
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01
    )
    losses = []
    for _ in range(steps):
        model.train()
        x, y = _batch(train, model.cfg.block_size, 32, g)
        _, loss = model(x, y)
        if loss is None:
            raise RuntimeError("targets were given, loss must exist")
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
    return losses


def pretrain(
    session: Session, tenant_id: int, steps: int = 400, vocab_size: int = 384, seed: int = 0
) -> tuple[dict[str, Any], dict[str, Any]]:
    docs = _docs(session, tenant_id)
    if len(docs) < 50:
        raise ValueError("need at least 50 tickets to pre-train")
    random.Random(seed).shuffle(docs)
    cut = int(0.9 * len(docs))
    tok = BPETokenizer().train(" ".join(docs[:cut]), vocab_size=vocab_size, specials=(EOT,))
    train, val = _stream(tok, docs[:cut]), _stream(tok, docs[cut:])
    torch.manual_seed(seed)
    model = GPT(GPTConfig(vocab_size=tok.vocab_size))
    g = torch.Generator().manual_seed(seed)
    losses = _train(model, train, steps, 3e-3, g)
    val_loss = _eval_loss(model, val, model.cfg.block_size)
    uni = _unigram_loss(train, val, tok.vocab_size)
    meta = {
        "params": count_params(model)[0],
        "vocab_size": tok.vocab_size,
        "train_tokens": len(train),
        "chars_per_token": round(sum(len(d) for d in docs[:cut]) / len(train), 2),
        "first_train_loss": round(losses[0], 3),
        "val_loss": round(val_loss, 3),
        "val_perplexity": round(float(np.exp(val_loss)), 2),
        "unigram_val_loss": round(uni, 3),
        "beats_unigram": val_loss < uni,
    }
    return {"tokenizer": tok, "config": model.cfg, "state": model.state_dict()}, meta


def load(artefact: dict[str, Any]) -> tuple[BPETokenizer, GPT]:
    model = GPT(artefact["config"])
    model.load_state_dict(artefact["state"], strict=False)
    return artefact["tokenizer"], model


def lora_finetune(
    session: Session,
    tenant_id: int,
    artefact: dict[str, Any],
    category: str,
    steps: int = 150,
    seed: int = 0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Adapt the base model to one ticket category with LoRA; compare loss before/after."""
    tok, model = load(artefact)
    docs = _docs(session, tenant_id, category)
    if len(docs) < 20:
        raise ValueError(f"need at least 20 '{category}' tickets")
    random.Random(seed).shuffle(docs)
    cut = int(0.8 * len(docs))
    train, val = _stream(tok, docs[:cut]), _stream(tok, docs[cut:])
    block = model.cfg.block_size
    before = _eval_loss(model, val, block)
    apply_lora(model, r=4, alpha=8.0)
    total, trainable = count_params(model)
    _train(model, train, steps, 5e-3, torch.Generator().manual_seed(seed))
    after = _eval_loss(model, val, block)
    meta = {
        "category": category,
        "val_loss_before": round(before, 3),
        "val_loss_after": round(after, 3),
        "trainable_params": trainable,
        "total_params": total,
        "trainable_pct": round(100 * trainable / total, 2),
    }
    adapted = {"tokenizer": tok, "config": model.cfg, "lora_state": model.state_dict()}
    return adapted, meta


def generate(
    artefact: dict[str, Any],
    prompt: str,
    max_new: int = 40,
    temperature: float = 0.8,
    top_k: int = 20,
    seed: int = 0,
) -> dict[str, Any]:
    tok, model = load(artefact)
    ids = tok.encode(prompt) or [tok.special[EOT]]
    out = model.generate(
        torch.tensor([ids]),
        max_new,
        temperature,
        top_k,
        generator=torch.Generator().manual_seed(seed),
    )[0].tolist()
    new = out[len(ids) :]
    if tok.special[EOT] in new:
        new = new[: new.index(tok.special[EOT])]
    return {"prompt": prompt, "completion": tok.decode(new), "tokens_generated": len(new)}
