# Tech Stack

Tools are introduced **when a module needs them**, never in advance. Each one is introduced with
its internals and the alternatives explained. Free and open-source tools are the default.

## 1. Verified local environment (Phase 00 inspection)

| Item | Found |
|---|---|
| Machine | Apple M2, 16 GB unified memory, arm64, macOS (Darwin 25) |
| Free disk | ~25 GB (94% used). **Constraint:** model and dataset budget required |
| Git / GitHub CLI | git 2.55, gh 2.95 (authenticated; scopes include `repo`, `workflow`) |
| Python | 3.12.13 and 3.14.6 present; **3.12 chosen** for ML library compatibility |
| Package manager | uv 0.13.7 |
| Node / npm | Node 24, npm 11 |
| Docker | 29.7 installed; daemon not running at inspection time |
| PostgreSQL | 16.14 (Homebrew), running; `pgvector` **not installed** yet |
| Azure CLI | Installed (updates available); **no resources will be created without approval** |
| ffmpeg | Installed |
| Not installed (needed later) | pgvector (Phase 08), Ollama (Phase 07), Tesseract (Phase 09) |

## 2. Stack by layer

| Layer | Choice | Introduced | Why / alternatives |
|---|---|---|---|
| Language | Python 3.12 (typed) | 01 | ML ecosystem; 3.14 support in PyTorch etc. not yet assumed |
| Env/deps | uv + `pyproject.toml` + lockfile | 00/01 | Fast, reproducible; alternatives: Poetry, pip-tools |
| Lint/format/types | ruff, mypy (strict) | 01 | ruff replaces flake8/isort/black |
| Testing | pytest, Hypothesis, pytest-cov | 01 | |
| Numerics | NumPy, SciPy, pandas (Polars optional) | 01 | |
| API | FastAPI, Pydantic v2, Uvicorn | 01 | Typed contracts, OpenAPI; alternatives: Django, Litestar |
| DB | PostgreSQL 16, SQLAlchemy 2.0, Alembic, psycopg 3 | 01 | |
| Vectors | pgvector | 08 | See SYSTEM_DESIGN §3; Qdrant only if justified |
| Analytics | DuckDB, Parquet/Arrow | 02 | |
| Validation | Pydantic, Pandera | 02 | |
| Orchestration | Prefect or Dagster (decided in 2.5) | 02 | |
| Streaming | Redis Streams; Kafka optional (2.7) | 02 | |
| Classical ML | scikit-learn, LightGBM/XGBoost, Optuna, SHAP, statsforecast | 03 | |
| Deep learning | PyTorch (MPS backend) | 04 | MLX optional for Apple-native inference |
| NLP | spaCy, Hugging Face Transformers, sentence-transformers | 05 | |
| LLM training | PyTorch, PEFT, TRL, bitsandbytes alternatives for MPS (MLX-LM) | 06 | QLoRA's bitsandbytes is CUDA-centric: MLX/CPU alternatives are evaluated |
| Local LLM runtime | Ollama and/or llama.cpp / MLX | 07 | Free, private, offline |
| Agents | Scratch loop → LangGraph; MCP Python SDK | 11 | |
| Vision | OpenCV, torchvision, Ultralytics YOLO (licence checked), open_clip, Tesseract | 09 | |
| Audio | librosa, torchaudio, faster-whisper/whisper.cpp, Silero VAD, pyannote (licence/token), Piper TTS | 10 | |
| RL | Gymnasium, PyTorch | 12 | |
| MLOps | MLflow, DVC, ONNX Runtime, Evidently (optional), OpenTelemetry, Langfuse (self-hosted, optional) | 13 | |
| Load testing | Locust or k6 | 13 | |
| Frontend | Next.js + TypeScript | 01 (minimal), grows with features | |
| Containers | Docker, Docker Compose | 01 | |
| CI | GitHub Actions | 01 | Free for public repos |
| IaC | Bicep (Azure-native) or Terraform (decided in 15.8) | 15 | |
| Cloud | Azure Container Apps, PostgreSQL Flexible Server, Blob, Key Vault, Monitor | 15 | **Approval required** |

## 3. Resource budget (disk ~25 GB free)

- One shared Hugging Face cache (`HF_HOME`), with an agreed max size; prune after each phase.
- Prefer models of ≤3B parameters, quantised (4-bit GGUF/MLX) for local LLM work. Rough sizes:
  a 0.5B model is ~0.4–1 GB; a 1.5–3B model at 4-bit is ~1–2 GB.
- Datasets: small samples locally; anything over ~1 GB needs approval and a cleanup plan.
- Docker: prune images and volumes regularly; keep a slim base image.
- **Recommendation:** free at least 20–30 GB more before Phase 06 (LLM weights and checkpoints).

## 4. Explicitly avoided unless justified

Kubernetes, Kafka, Spark, a separate vector DB, multiple agent frameworks, and paid
observability SaaS. Each one is only adopted with a written justification and, where
applicable, approval.
