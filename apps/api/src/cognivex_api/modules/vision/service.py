"""Visual inspection: classifiers, defect localisation, transfer learning and serial OCR."""

import io
import time
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray
from PIL import Image, UnidentifiedImageError
from sklearn.metrics import f1_score
from torch import nn

from cognivex_api.modules.vision.models import SmallCNN, TinyViT, count_params
from cognivex_api.modules.vision.synth import DEFECTS, SIZE, Sample, make_dataset
from cognivex_ml.vision import (
    average_precision,
    bounding_boxes,
    connected_components,
    iou,
    read_text,
)

FloatArray = NDArray[np.float64]
MAX_UPLOAD_BYTES = 2 * 1024 * 1024
MAX_PIXELS = 4096 * 4096
Image.MAX_IMAGE_PIXELS = MAX_PIXELS  # Pillow raises on larger images (decompression-bomb guard)


class ImageError(ValueError):
    pass


def decode_image(data: bytes, size: tuple[int, int] | None = (SIZE, SIZE)) -> FloatArray:
    """Untrusted bytes -> grayscale floats. Size-capped; format checked from content, not name."""
    if len(data) > MAX_UPLOAD_BYTES:
        raise ImageError("image larger than 2 MB")
    try:
        with Image.open(io.BytesIO(data)) as im:
            if im.format not in {"PNG", "JPEG", "BMP"}:
                raise ImageError(f"unsupported format {im.format}")
            im.load()
            gray = im.convert("L")
            if size is not None:
                gray = gray.resize(size, Image.Resampling.BILINEAR)
            return np.asarray(gray, dtype=np.float64) / 255.0
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError) as exc:
        raise ImageError(f"not a valid image: {exc}") from exc


def encode_png(img: FloatArray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def _normalise(img: FloatArray) -> FloatArray:
    """Per-image robust normalisation removes lighting gain/offset before comparison."""
    lo, hi = np.percentile(img, [5, 95])
    result: FloatArray = (img - lo) / max(hi - lo, 1e-6)
    return result


def _tensor(samples: list[Sample]) -> torch.Tensor:
    return torch.tensor(
        np.stack([_normalise(s.image) for s in samples]), dtype=torch.float32
    ).unsqueeze(1)


def _fit(
    model: nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
    epochs: int,
    lr: float,
    seed: int,
    frozen: nn.Module | None = None,
) -> None:
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-4
    )
    for _ in range(epochs):
        model.train()
        if frozen is not None:
            # requires_grad=False freezes weights but NOT BatchNorm running statistics: in train
            # mode they keep updating from the new data and silently corrupt the pretrained
            # features. Frozen parts must stay in eval mode. (This bug made transfer learning
            # score at chance in the first version.)
            frozen.eval()
        perm = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), 64):
            idx = perm[i : i + 64]
            loss: torch.Tensor = nn.functional.cross_entropy(model(X[idx]), y[idx])
            opt.zero_grad()
            loss.backward()  # type: ignore[no-untyped-call]  # torch leaves Tensor.backward unannotated
            opt.step()


@torch.no_grad()
def _predict(model: nn.Module, X: torch.Tensor) -> NDArray[np.float64]:
    model.eval()
    result: NDArray[np.float64] = torch.softmax(model(X), 1).numpy().astype(np.float64)
    return result


def _latency_ms(model: nn.Module, x: torch.Tensor, reps: int = 50) -> float:
    model.eval()
    with torch.no_grad():
        model(x)
        start = time.perf_counter()
        for _ in range(reps):
            model(x)
    return round((time.perf_counter() - start) / reps * 1000, 3)


class Localiser:
    """Reference-template differencing: the mean normalised OK image is the 'golden' part; pixels
    far from it (in units of per-pixel OK std) are anomalous. Classical, explainable, label-free
    (only OK images needed), and standard in fixed-pose industrial inspection."""

    def __init__(self, ok_images: list[FloatArray], z: float = 3.5, min_area: int = 2) -> None:
        stack = np.stack([_normalise(i) for i in ok_images])
        self.mean, self.std = stack.mean(0), stack.std(0) + 0.05
        self.z, self.min_area = z, min_area

    def heatmap(self, img: FloatArray) -> FloatArray:
        result: FloatArray = np.abs(_normalise(img) - self.mean) / self.std
        return result

    def locate(self, img: FloatArray) -> tuple[tuple[int, int, int, int] | None, float]:
        heat = self.heatmap(img)
        labels, n = connected_components(heat > self.z, connectivity=8)
        boxes = bounding_boxes(labels, n, self.min_area)
        if not boxes:
            return None, float(heat.max())
        # Assumes one defect per part: a thin crack fragments into several components after
        # thresholding, so the defect box is the union of all anomalous components.
        x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
        x1, y1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
        return (x0, y0, x1, y1), float(heat[y0:y1, x0:x1].max())


def _fbox(b: tuple[int, int, int, int] | None) -> tuple[float, float, float, float]:
    if b is None:
        raise ValueError("box required")
    return float(b[0]), float(b[1]), float(b[2]), float(b[3])


def train(
    seed: int = 0, n_train: int = 1200, n_test: int = 400, epochs: int = 30, source_epochs: int = 25
) -> tuple[dict[str, Any], dict[str, Any]]:
    torch.manual_seed(seed)
    train_s, test_s = make_dataset(n_train, seed), make_dataset(n_test, seed + 1)
    Xtr, Xte = _tensor(train_s), _tensor(test_s)
    ytr = torch.tensor([int(s.defect is not None) for s in train_s])
    yte = np.array([int(s.defect is not None) for s in test_s])
    results: dict[str, Any] = {}
    models: dict[str, nn.Module] = {}
    for name, model in (("cnn", SmallCNN()), ("vit", TinyViT())):
        _fit(model, Xtr, ytr, epochs, 3e-3 if name == "cnn" else 1e-3, seed)
        pred = _predict(model, Xte).argmax(1)
        results[name] = {
            "accuracy": round(float((pred == yte).mean()), 4),
            "defect_f1": round(float(f1_score(yte, pred)), 4),
            "params": count_params(model),
            "cpu_latency_ms_per_image": _latency_ms(model, Xte[:1]),
        }
        models[name] = model

    # Localisation, evaluated on true defects with IoU and AP, overall and per defect type.
    loc = Localiser([s.image for s in train_s if s.defect is None])
    located = [(i, s, *loc.locate(s.image)) for i, s in enumerate(test_s)]
    preds = [(i, _fbox(box), score) for i, _, box, score in located if box is not None]
    gts = {i: [_fbox(s.box)] for i, s, _, _ in located if s.box is not None}
    per_type: dict[str, Any] = {}
    for d in DEFECTS:
        ious = [
            iou(_fbox(box), _fbox(s.box)) if box else 0.0
            for _, s, box, _ in located
            if s.defect == d and s.box is not None
        ]
        per_type[d] = {
            "n": len(ious),
            "mean_iou": round(float(np.mean(ious)), 4),
            "hit_rate_iou_0_5": round(float(np.mean(np.array(ious) >= 0.5)), 4),
        }
    ok = [box for _, s, box, _ in located if s.defect is None]
    results["localiser"] = {
        "ap_at_0_5": round(average_precision(preds, gts, 0.5), 4),
        "ap_at_0_3": round(average_precision(preds, gts, 0.3), 4),
        "per_type": per_type,
        "false_alarm_rate_on_ok": round(sum(b is not None for b in ok) / max(len(ok), 1), 4),
    }
    results["transfer"] = transfer_learning(models["cnn"], seed, source_epochs=source_epochs)
    artefact = {"cnn_state": models["cnn"].state_dict(), "localiser": loc}
    return artefact, results


def _frozen_head(features: nn.Module, X: torch.Tensor, y: torch.Tensor, seed: int) -> SmallCNN:
    model = SmallCNN(len(DEFECTS))
    model.features.load_state_dict(features.state_dict())
    for p in model.features.parameters():
        p.requires_grad_(False)
    _fit(model, X, y, 80, 1e-2, seed, frozen=model.features)
    return model


def transfer_learning(
    binary_model: nn.Module, seed: int, n_few: int = 60, source_epochs: int = 25
) -> dict[str, Any]:
    """Defect *type* on the target product with only `n_few` labels. Compares:

    * features pretrained on a **related product line** with a rich 4-class task, frozen + new head
    * the same pretrained network fully fine-tuned
    * features from our own **binary** (defect yes/no) model, frozen + new head
    * training from scratch on the few labels
    Lesson: transfer helps when the source task forced the features the target needs. Binary
    defect detection learns "something is wrong", not which kind.
    """
    labels = [None, *DEFECTS]
    src = make_dataset(1500, seed + 10, defect_rate=0.75, domain="source")
    source_model = SmallCNN(len(labels))
    _fit(
        source_model,
        _tensor(src),
        torch.tensor([labels.index(s.defect) for s in src]),
        source_epochs,
        3e-3,
        seed,
    )
    few, test = make_dataset(n_few, seed + 2, 1.0), make_dataset(300, seed + 3, 1.0)
    Xf, Xt = _tensor(few), _tensor(test)
    yf = torch.tensor([DEFECTS.index(s.defect or "") for s in few])
    yt = np.array([DEFECTS.index(s.defect or "") for s in test])

    def acc(m: nn.Module) -> float:
        return round(float((_predict(m, Xt).argmax(1) == yt).mean()), 4)

    finetune = SmallCNN(len(DEFECTS))
    finetune.features.load_state_dict(source_model.features.state_dict())
    _fit(finetune, Xf, yf, 80, 1e-3, seed)
    scratch = SmallCNN(len(DEFECTS))
    _fit(scratch, Xf, yf, 80, 3e-3, seed)
    return {
        "n_labelled": n_few,
        "related_domain_frozen": acc(_frozen_head(source_model.features, Xf, yf, seed)),
        "related_domain_full_finetune": acc(finetune),
        "binary_task_frozen": acc(_frozen_head(binary_model.features, Xf, yf, seed)),  # type: ignore[arg-type]
        "from_scratch": acc(scratch),
        "chance": round(1 / len(DEFECTS), 4),
    }


def inspect(artefact: dict[str, Any], img: FloatArray) -> dict[str, Any]:
    model = SmallCNN()
    model.load_state_dict(artefact["cnn_state"])
    x = torch.tensor(_normalise(img), dtype=torch.float32)[None, None]
    p_defect = float(_predict(model, x)[0, 1])
    box, score = artefact["localiser"].locate(img)
    return {
        "defect_probability": round(p_defect, 4),
        "verdict": "defect" if p_defect >= 0.5 else "ok",
        "needs_review": 0.2 < p_defect < 0.8,
        "defect_box": list(box) if box else None,
        "anomaly_score": round(score, 3),
    }


def ocr(img: FloatArray) -> dict[str, Any]:
    text, conf = read_text(img)
    return {
        "text": text,
        "char_confidence": conf,
        "low_confidence": [i for i, c in enumerate(conf) if c < 0.7],
    }
