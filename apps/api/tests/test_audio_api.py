import io
import wave
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from cognivex_api.modules.audio import service
from cognivex_api.modules.audio.synth import SR, VOCAB, random_speaker, recording
from cognivex_api.modules.warehouse.seed import SeededTenant


def _h(t: dict[str, SeededTenant], role: str, slug: str = "helio") -> dict[str, str]:
    return {"X-API-Key": t[slug].keys[role]}


def _wav_file(x: np.ndarray) -> dict[str, tuple[str, bytes, str]]:
    return {"file": ("clip.wav", service.encode_wav(x), "audio/wav")}


def test_wav_decode_validation_and_resampling() -> None:
    with pytest.raises(service.AudioError):
        service.decode_wav(b"RIFF....not really")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:  # 8-bit audio is refused
        w.setnchannels(1)
        w.setsampwidth(1)
        w.setframerate(8000)
        w.writeframes(bytes(800))
    with pytest.raises(service.AudioError, match="16-bit"):
        service.decode_wav(buf.getvalue())
    buf = io.BytesIO()
    t = np.arange(8000) / 8000
    with wave.open(buf, "wb") as w:  # 1 s stereo at 8 kHz -> 1 s mono at 16 kHz
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(8000)
        tone = (0.5 * np.sin(2 * np.pi * 440 * t) * 32767).astype("<i2")
        w.writeframes(np.repeat(tone, 2).tobytes())
    x = service.decode_wav(buf.getvalue())
    assert abs(len(x) - SR) <= 2 and np.abs(x).max() == pytest.approx(0.5, abs=0.01)


def test_diarize_parsimony() -> None:
    assert service.diarize([np.array([5.0])] * 6) == [0] * 6  # one voice -> one speaker
    jitter = [np.array([4.80]), np.array([4.81]), np.array([4.79])]
    assert service.diarize(jitter) == [0, 0, 0]  # 1-2% pitch jitter is not a second person
    two = [np.array([4.6]), np.array([5.3]), np.array([4.62]), np.array([5.31]), np.array([4.59])]
    assert service.diarize(two) == [0, 1, 0, 1, 0]
    assert service.diarization_accuracy([0, 0, 1], [1, 1, 0]) == 1.0  # labels are arbitrary


@pytest.fixture(scope="module")
def trained(client: TestClient, tenants: dict[str, SeededTenant]) -> dict[str, Any]:
    body = {"n_speakers": 12, "epochs": 6, "eval_reps": 1}
    r = client.post("/v1/audio/train", json=body, headers=_h(tenants, "admin"))
    assert r.status_code == 201, r.text
    meta: dict[str, Any] = r.json()["meta"]
    return meta


def test_training_report(trained: dict[str, Any]) -> None:
    assert trained["by_snr"]["0"]["dtw"] >= 0.9
    assert trained["by_snr"]["-15"]["dtw"] < trained["by_snr"]["10"]["dtw"]  # noise hurts
    assert trained["dtw_ms_per_utterance"] > trained["cnn_ms_per_utterance"]


def test_tts_round_trip(
    client: TestClient, tenants: dict[str, SeededTenant], trained: dict[str, Any]
) -> None:
    h = _h(tenants, "viewer")
    wav = client.post("/v1/audio/synthesize", json={"text": "yes next stop"}, headers=h)
    assert wav.headers["content-type"] == "audio/wav"
    out = client.post(
        "/v1/audio/transcribe", files={"file": ("a.wav", wav.content, "audio/wav")}, headers=h
    ).json()
    assert out["text"] == "yes next stop" and out["speakers"] == 1
    assert client.post("/v1/audio/synthesize", json={"text": "hello"}, headers=h).status_code == 422


def test_two_speaker_recording(
    client: TestClient, tenants: dict[str, SeededTenant], trained: dict[str, Any]
) -> None:
    rng = np.random.default_rng(2024)
    spk = [random_speaker(rng), random_speaker(rng)]
    spk[1] = type(spk[1])(
        f0=spk[0].f0 + 70, tract=spk[1].tract, rate=spk[1].rate
    )  # clearly different voices
    script = [("yes", 0), ("no", 1), ("next", 0), ("repeat", 1), ("stop", 0)]
    x, turns = recording(script, spk, rng, snr_db=20)
    out = client.post(
        "/v1/audio/transcribe", files=_wav_file(x), headers=_h(tenants, "viewer")
    ).json()
    assert [s["word"] for s in out["segments"]] == [t.word for t in turns]
    assert [s["speaker"] for s in out["segments"]] == [0, 1, 0, 1, 0]
    for seg, turn in zip(out["segments"], turns, strict=True):
        assert abs(seg["start"] - turn.start) < 0.05
    orbit = client.post(
        "/v1/audio/transcribe", files=_wav_file(x), headers=_h(tenants, "viewer", "orbit")
    )
    assert orbit.status_code == 404


def test_streaming_matches_batch(
    client: TestClient, tenants: dict[str, SeededTenant], trained: dict[str, Any]
) -> None:
    store = client.app.state.model_store  # type: ignore[attr-defined]
    artefact = store.load(tenants["helio"].tenant_id, "voice_commands").model
    x = service.synthesize("no repeat yes")
    stream = service.StreamingRecogniser(artefact)
    words = []
    for i in range(0, len(x), SR // 10):  # 100 ms chunks
        words += stream.feed(x[i : i + SR // 10])
    assert [w["word"] for w in words] == ["no", "repeat", "yes"]
    assert set(VOCAB) >= {w["word"] for w in words}
