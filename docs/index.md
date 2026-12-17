# Cognivex Study Guide

Cognivex is an enterprise AI intelligence platform for a fictional manufacturer,
**Helio Components Ltd.** It is also a complete AI-engineering curriculum: every phase adds a
working feature to the platform, and every feature is built from first principles before the
production library version is used.

!!! info "How these notes were produced"
    The codebase was built ahead of study, phase by phase. These notes are the study path through
    it. Each phase page explains the intuition, the maths, the code you should read (with file
    paths), how to run it, and interview questions to test yourself. Nothing here is marked
    "mastered": mastery is demonstrated, not assumed.

## How to study a phase

1. Read the phase page top to bottom once, without the code.
2. Open each file listed under **Code tour** and read it next to the notes.
3. Run the commands under **Run it** and predict each output before you press Enter.
4. Close the notes and re-implement one scratch function yourself, then run its tests.
5. Answer the **Interview questions** out loud, including the "because".

## Getting started

```bash
git clone https://github.com/omkarbandikatte/Cognivex.git
cd Cognivex
make install     # uv sync: exact environment from uv.lock
make check       # lint + type check + tests
make docs-serve  # this site, locally
```

## Phases

| Phase | Topic | Notes |
|---|---|---|
| 00 | Workspace, Git, environments | [Phase 00](study/phase-00-workspace.md) |
| 01 | Maths, Python, DSA, platform core | [Phase 01](study/phase-01-foundations.md) |
| 02 | Data engineering: ingestion, quality, streaming, features | [Phase 02](study/phase-02-data-engineering.md) |
| 03 | Classical ML: scratch suite, churn, segments, anomalies, forecasts, recsys | [Phase 03](study/phase-03-classical-ml.md) |
| 04 | Deep learning: scratch autograd, CNN/LSTM, PyTorch forecaster and autoencoder | [Phase 04](study/phase-04-deep-learning.md) |
| 05 | NLP: TF-IDF, NB, word2vec, topics, NER, ticket router | [Phase 05](study/phase-05-nlp.md) |
| 06 | Transformers & LLMs: BPE, attention, RoPE, KV cache, tiny GPT, LoRA | [Phase 06](study/phase-06-transformers-llms.md) |
| 07 | GenAI gateway: routing, fallback, caching, structured output, tools, streaming | [Phase 07](study/phase-07-genai-gateway.md) |
| 08 | RAG: chunking, BM25, vector indexes, hybrid RRF, permissions, citations, evaluation | [Phase 08](study/phase-08-rag.md) |
| 09 | Vision: filters, CNN vs ViT, localisation, AP, transfer learning, OCR, diffusion | [Phase 09](study/phase-09-vision.md) |
| 10 | Audio: FFT, MFCC, VAD, DTW vs CNN, CTC, diarization, TTS, streaming | [Phase 10](study/phase-10-audio.md) |
| 11 | Agents: graph runtime, checkpoints, approval, idempotency, memory, eval, MCP | [Phase 11](study/phase-11-agents.md) |
| 12 | RL: bandits, DP, Q-learning, DQN, PPO, inventory control, online experiments | [Phase 12](study/phase-12-rl.md) |
| 13 | MLOps: registry + promotion gate, drift, metrics, tracing, caching, ONNX, load testing | [Phase 13](study/phase-13-mlops.md) |
| 14 | Security: audit chain, signing, prompt injection, output guard, adversarial, privacy, poisoning, fairness | [Phase 14](study/phase-14-security.md) |
| 15 | Azure: Bicep IaC, managed identity, passwordless Postgres, policy-as-code, cost (not deployed) | [Phase 15](study/phase-15-azure.md) |
| 16 | Capstone: one Helio journey through every module, exam, unassisted tasks, architecture defence | [Phase 16](study/phase-16-capstone.md) |
