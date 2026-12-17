"""A minimal experiment tracker (the core of what MLflow Tracking does).

A run records everything needed to reproduce and compare a training job: parameters,
metrics (optionally per step), the data fingerprint, code version and environment, plus the
artefact's digest. Runs are append-only JSON lines in a directory, so they diff in Git and
need no server.
"""

import hashlib
import json
import platform
import subprocess
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


def data_fingerprint(*arrays: Any) -> str:
    """SHA-256 over the raw bytes of the training arrays (and their shapes/dtypes).
    Same fingerprint + same code + same seed => the run is reproducible."""
    h = hashlib.sha256()
    for a in arrays:
        arr = np.ascontiguousarray(a)
        h.update(str((arr.shape, arr.dtype.str)).encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def git_revision(cwd: str | Path = ".") -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],  # noqa: S607 - fixed args, no user input
            cwd=cwd,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


@dataclass
class Run:
    experiment: str
    params: dict[str, Any]
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    started: float = field(default_factory=time.time)
    metrics: dict[str, list[tuple[int, float]]] = field(default_factory=dict)
    tags: dict[str, str] = field(default_factory=dict)

    def log_metric(self, key: str, value: float, step: int = 0) -> None:
        self.metrics.setdefault(key, []).append((step, float(value)))

    def final(self, key: str) -> float:
        return self.metrics[key][-1][1]


class Tracker:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def start(self, experiment: str, params: dict[str, Any], **tags: str) -> Run:
        env = {"python": platform.python_version(), "numpy": np.__version__, "git": git_revision()}
        return Run(experiment, params, tags={**env, **tags})

    def end(self, run: Run) -> None:
        with (self.root / f"{run.experiment}.jsonl").open("a") as f:
            f.write(json.dumps({**asdict(run), "ended": time.time()}, default=str) + "\n")

    def runs(self, experiment: str) -> list[dict[str, Any]]:
        path = self.root / f"{experiment}.jsonl"
        if not path.exists():
            return []
        return [json.loads(line) for line in path.read_text().splitlines() if line]

    def best(self, experiment: str, metric: str, maximise: bool = True) -> dict[str, Any] | None:
        scored = [r for r in self.runs(experiment) if metric in r["metrics"]]
        if not scored:
            return None
        key = lambda r: r["metrics"][metric][-1][1]  # noqa: E731
        return max(scored, key=key) if maximise else min(scored, key=key)
