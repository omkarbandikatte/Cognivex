"""Training and inference for the neural insights.

**Demand forecasting:** an LSTM reads the last 28 days of order counts and predicts the next 7.
It's evaluated on the final 20% of days (the future) against **seasonal naive** ("same weekday
last week"). The result is stored either way, and `beats_baseline` is reported honestly.

**Order anomalies:** an autoencoder is trained on standardised order features. Orders whose
reconstruction error exceeds the 99.5th percentile are flagged.
"""

from typing import Any

import numpy as np
import torch
from sqlalchemy.orm import Session
from torch import nn

from cognivex_api.modules.neural.data import ORDER_FEATURES, daily_order_counts, order_feature_frame
from cognivex_api.modules.neural.models import AutoEncoder, DemandLSTM, make_windows

WINDOW, HORIZON = 28, 7
torch.set_num_threads(2)


def _seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def train_demand_lstm(
    session: Session, tenant_id: int, epochs: int = 60, seed: int = 0
) -> tuple[dict[str, Any], dict[str, Any]]:
    _seed(seed)
    s = daily_order_counts(session, tenant_id)
    y = s.to_numpy()
    if len(y) < 120:
        raise ValueError("need at least 120 days of history")
    split = int(len(y) * 0.8)
    mu, sd = y[:split].mean(), y[:split].std() or 1.0  # scaler fitted on training days only
    z = (y - mu) / sd
    X, Y = make_windows(z, WINDOW, HORIZON)
    first_test = split - WINDOW  # windows whose targets start at/after `split` are test
    Xtr, Ytr = (
        torch.tensor(X[:first_test], dtype=torch.float32),
        torch.tensor(Y[:first_test], dtype=torch.float32),
    )
    Xte, Yte = X[first_test:], Y[first_test:]

    model = DemandLSTM(hidden=32, horizon=HORIZON)
    opt = torch.optim.Adam(model.parameters(), lr=5e-3)
    loss_fn = nn.MSELoss()
    gen = torch.Generator().manual_seed(seed)
    losses = []
    for _ in range(epochs):
        perm = torch.randperm(len(Xtr), generator=gen)
        for i in range(0, len(Xtr), 64):
            idx = perm[i : i + 64]
            opt.zero_grad()
            loss = loss_fn(model(Xtr[idx]), Ytr[idx])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # guards against exploding gradients
            opt.step()
        losses.append(float(loss))

    model.eval()
    with torch.no_grad():
        pred = model(torch.tensor(Xte, dtype=torch.float32)).numpy() * sd + mu
    actual = Yte * sd + mu
    # Seasonal naive: tomorrow-at-horizon-h equals the same weekday in the last observed week.
    naive = np.stack([Xte[:, -7 + (h % 7), 0] for h in range(HORIZON)], axis=1) * sd + mu
    lstm_mae = float(np.abs(pred - actual).mean())
    naive_mae = float(np.abs(naive - actual).mean())
    meta = {
        "algorithm": "lstm",
        "window": WINDOW,
        "horizon": HORIZON,
        "epochs": epochs,
        "final_train_loss": round(losses[-1], 4),
        "test_days": int(len(y) - split),
        "test_mae": {"lstm": round(lstm_mae, 3), "seasonal_naive": round(naive_mae, 3)},
        "beats_baseline": lstm_mae < naive_mae,
        "scaler": {"mean": float(mu), "std": float(sd)},
        "last_date": str(s.index[-1].date()),
    }
    artefact = {"state_dict": model.state_dict(), "hidden": 32}
    return artefact, meta


def forecast_demand(
    artefact: dict[str, Any], meta: dict[str, Any], session: Session, tenant_id: int
) -> list[dict[str, Any]]:
    model = DemandLSTM(hidden=artefact["hidden"], horizon=meta["horizon"])
    model.load_state_dict(artefact["state_dict"])
    model.eval()
    s = daily_order_counts(session, tenant_id)
    mu, sd = meta["scaler"]["mean"], meta["scaler"]["std"]
    window = (s.to_numpy()[-meta["window"] :] - mu) / sd
    with torch.no_grad():
        out = model(torch.tensor(window, dtype=torch.float32).view(1, -1, 1)).numpy()[0] * sd + mu
    days = [s.index[-1] + np.timedelta64(h + 1, "D") for h in range(meta["horizon"])]
    return [
        {"date": str(d.date()), "orders": round(max(0.0, float(v)), 2)}
        for d, v in zip(days, out, strict=True)
    ]


def anomalous_orders(
    session: Session, tenant_id: int, epochs: int = 300, top: int = 10, seed: int = 0
) -> dict[str, Any]:
    _seed(seed)
    df = order_feature_frame(session, tenant_id)
    X = df[ORDER_FEATURES].to_numpy(dtype=np.float32)
    # Robust scaling (median / IQR): the anomalies themselves can't distort the scale.
    med = np.median(X, axis=0)
    iqr = np.subtract(*np.percentile(X, [75, 25], axis=0)) + 1e-6
    Xt = torch.tensor(((X - med) / iqr).astype(np.float32))
    model = AutoEncoder(len(ORDER_FEATURES))
    opt = torch.optim.Adam(model.parameters(), lr=1e-2)
    for _ in range(epochs):
        opt.zero_grad()
        loss = ((model(Xt) - Xt) ** 2).mean()
        loss.backward()
        opt.step()
    with torch.no_grad():
        err = ((model(Xt) - Xt) ** 2).mean(1).numpy()
    threshold = float(np.quantile(err, 0.995))
    df["reconstruction_error"] = err
    flagged = df[df["reconstruction_error"] > threshold].sort_values(
        "reconstruction_error", ascending=False
    )
    return {
        "method": "bounded-decoder autoencoder, robust-scaled; error > 99.5th percentile",
        "threshold": round(threshold, 4),
        "orders_scored": len(df),
        "anomalies": [
            {
                "order_id": int(r["order_id"]),
                "external_ref": r["external_ref"],
                "order_date": str(r["order_date"]),
                "value": round(float(r["value"]), 2),
                "max_quantity": int(r["max_qty"]),
                "reconstruction_error": round(float(r["reconstruction_error"]), 4),
            }
            for r in flagged.head(top).to_dict(orient="records")
        ],
    }
