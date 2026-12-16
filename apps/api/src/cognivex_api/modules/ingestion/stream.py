"""Streaming simulation: a per-minute order-value stream with injected incidents.

Kafka isn't justified at Cognivex's local scale, so this uses an in-process generator. The
consumer logic (windows, detectors) is the part that carries over unchanged to Kafka/Event
Hubs consumers.
"""

from dataclasses import dataclass

import numpy as np

from cognivex_ml.data import SlidingWindow, StreamingZScoreDetector


@dataclass(frozen=True)
class StreamAlert:
    minute: int
    value: float
    z: float
    window_mean: float


def simulate_stream(
    minutes: int = 600, seed: int = 0, spikes: tuple[int, ...] = (200, 450)
) -> list[tuple[int, float]]:
    rng = np.random.default_rng(seed)
    t = np.arange(minutes)
    base = 1_000 + 200 * np.sin(2 * np.pi * t / 1440) + rng.normal(0, 40, minutes)
    for s in spikes:
        base[s] *= 3.0  # e.g. duplicated batch or fraud burst
    return [(int(m), float(v)) for m, v in zip(t, base, strict=True)]


def detect(events: list[tuple[int, float]], threshold: float = 4.0) -> list[StreamAlert]:
    detector = StreamingZScoreDetector(threshold=threshold, warmup=30)
    window = SlidingWindow(span=15)
    alerts = []
    for minute, value in events:
        mean = window.push(minute, value)
        flagged, z = detector.update(value)
        if flagged:
            alerts.append(StreamAlert(minute, round(value, 2), round(z, 2), round(mean, 2)))
    return alerts
