"""Process-wide PyTorch settings that depend on the platform.

On Linux ARM64 (Docker on Apple Silicon, ARM cloud VMs), the PyTorch 2.16 CPU wheel's oneDNN
path for LSTM *inference* (eval + no_grad) raises "RuntimeError: could not create a primitive";
training mode is unaffected, which is why training succeeded and forecasting returned 500.
Found by running the capstone journey against the docker compose stack (macOS uses a different
backend, so the normal test suite never reaches this code path).

Disabled process-wide rather than per call: `torch.backends.mkldnn.flags()` toggles global
state, which is not safe while other request threads run models.
"""

import logging
import platform

import torch

log = logging.getLogger("cognivex")


def needs_onednn_workaround(system: str | None = None, machine: str | None = None) -> bool:
    system = system or platform.system()
    machine = (machine or platform.machine()).lower()
    return system == "Linux" and machine in {"aarch64", "arm64"}


def configure_torch() -> None:
    if needs_onednn_workaround() and torch.backends.mkldnn.enabled:
        torch.backends.mkldnn.enabled = False  # type: ignore[assignment]  # documented setter
        log.info("oneDNN disabled on Linux ARM64 (LSTM inference bug in this PyTorch build)")
