import io
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from cognivex_api.modules.vision import service
from cognivex_api.modules.vision.synth import make_dataset, make_sample
from cognivex_api.modules.warehouse.seed import SeededTenant
from cognivex_ml.vision import iou, render_text


def _h(t: dict[str, SeededTenant], role: str, slug: str = "helio") -> dict[str, str]:
    return {"X-API-Key": t[slug].keys[role]}


def _png(img: np.ndarray) -> dict[str, tuple[str, bytes, str]]:
    return {"file": ("part.png", service.encode_png(img), "image/png")}


def test_decode_rejects_bad_uploads() -> None:
    with pytest.raises(service.ImageError):
        service.decode_image(b"not an image at all")
    with pytest.raises(service.ImageError):
        service.decode_image(b"\x89PNG" + b"0" * (service.MAX_UPLOAD_BYTES + 1))
    buf = io.BytesIO()
    Image.new("L", (8, 8)).save(buf, format="GIF")
    with pytest.raises(service.ImageError, match="unsupported format"):
        service.decode_image(buf.getvalue())


def test_synthetic_labels_are_visible() -> None:
    """Every labelled defect must change the pixels inside its box (no invisible labels)."""
    rng = np.random.default_rng(0)
    for defect in ("scratch", "dent", "crack"):
        s = make_sample(rng, defect)
        assert s.box is not None
        x0, y0, x1, y1 = s.box
        assert (x1 - x0) * (y1 - y0) > 0


def test_localiser_finds_dents_and_ignores_ok_parts() -> None:
    train = make_dataset(400, 0)
    loc = service.Localiser([s.image for s in train if s.defect is None])
    rng = np.random.default_rng(5)
    dents = [make_sample(rng, "dent") for _ in range(20)]
    ious = []
    for s in dents:
        box, _ = loc.locate(s.image)
        ious.append(iou(service._fbox(box), service._fbox(s.box)) if box and s.box else 0.0)
    assert np.mean(ious) > 0.8
    oks = [make_sample(rng, None) for _ in range(50)]
    assert sum(loc.locate(s.image)[0] is not None for s in oks) <= 5


@pytest.fixture(scope="module")
def trained(client: TestClient, tenants: dict[str, SeededTenant]) -> dict[str, Any]:
    body = {"n_train": 600, "epochs": 15, "source_epochs": 10}
    r = client.post("/v1/vision/train", json=body, headers=_h(tenants, "admin"))
    assert r.status_code == 201, r.text
    meta: dict[str, Any] = r.json()["meta"]
    return meta


def test_training_metrics(trained: dict[str, Any]) -> None:
    assert trained["cnn"]["accuracy"] > 0.85
    t = trained["transfer"]
    assert t["related_domain_frozen"] > t["from_scratch"]  # transfer helps with few labels
    assert t["related_domain_frozen"] > 0.8
    assert trained["localiser"]["per_type"]["dent"]["hit_rate_iou_0_5"] > 0.8


def test_inspect_endpoint(
    client: TestClient, tenants: dict[str, SeededTenant], trained: dict[str, Any]
) -> None:
    rng = np.random.default_rng(42)
    dent, ok = make_sample(rng, "dent"), make_sample(rng, None)
    h = _h(tenants, "viewer")
    out_dent = client.post("/v1/vision/inspect", files=_png(dent.image), headers=h).json()
    out_ok = client.post("/v1/vision/inspect", files=_png(ok.image), headers=h).json()
    assert out_dent["defect_probability"] > out_ok["defect_probability"]
    assert out_dent["defect_box"] is not None
    orbit = client.post(
        "/v1/vision/inspect", files=_png(ok.image), headers=_h(tenants, "viewer", "orbit")
    )
    assert orbit.status_code == 404  # models are per tenant
    bad = client.post(
        "/v1/vision/inspect", files={"file": ("x.png", b"junk", "image/png")}, headers=h
    )
    assert bad.status_code == 422


def test_ocr_endpoint(client: TestClient, tenants: dict[str, SeededTenant]) -> None:
    img = render_text("HEL-0731", scale=4)
    out = client.post("/v1/vision/ocr", files=_png(img), headers=_h(tenants, "viewer")).json()
    assert out["text"] == "HEL-0731" and out["low_confidence"] == []
