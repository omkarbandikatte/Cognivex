"""Champion/challenger gate and drift monitoring for the churn model."""

from datetime import date
from typing import Any

import numpy as np
from sklearn.metrics import roc_auc_score
from sqlalchemy.orm import Session

from cognivex_api.core.model_store import ModelStore
from cognivex_api.core.observability import span
from cognivex_api.modules.features.service import FEATURE_COLUMNS, customer_features
from cognivex_api.modules.insights import churn
from cognivex_ml.mlops import chi_square_categorical, ks_statistic, mcnemar, paired_bootstrap, psi

NON_INFERIORITY = 0.01  # the challenger may be at most 0.01 AUC worse (CI lower bound)
MIN_AUC = 0.6


class MissingTrainingWindowError(ValueError):
    """The serving model's metadata cannot anchor a drift comparison."""


def _auc(y: np.ndarray[Any, Any], s: np.ndarray[Any, Any]) -> float:
    return float(roc_auc_score(y, s))


def evaluation_set(session: Session, tenant_id: int) -> Any:
    """The most recent 30% of snapshot dates, a forward-looking holdout shared by both models."""
    dates = churn._snapshot_dates(session, tenant_id)
    return churn.build_snapshots(session, tenant_id, dates[int(len(dates) * 0.7) :])


def compare(
    store: ModelStore, session: Session, tenant_id: int, champion: str | None, challenger: str
) -> dict[str, Any]:
    data = evaluation_set(session, tenant_id)
    X, y = data[FEATURE_COLUMNS + churn.CATEGORICAL], data["churned"].to_numpy()
    with span("gate.score"):
        chal = store.load(tenant_id, churn.MODEL_NAME, challenger).model.predict_proba(X)[:, 1]
        champ = (
            store.load(tenant_id, churn.MODEL_NAME, champion).model.predict_proba(X)[:, 1]
            if champion
            else None
        )
    report: dict[str, Any] = {
        "n_eval": len(y),
        "challenger": challenger,
        "champion": champion,
        "challenger_auc": round(_auc(y, chal), 4),
        "min_auc": MIN_AUC,
        "non_inferiority_margin": NON_INFERIORITY,
    }
    reasons = []
    if report["challenger_auc"] < MIN_AUC:
        reasons.append(f"challenger AUC {report['challenger_auc']} < minimum {MIN_AUC}")
    if champ is not None:
        diff, lo, hi = paired_bootstrap(y.astype(float), champ, chal, _auc, n_boot=500)
        b, c, p = mcnemar(y, (champ >= 0.5).astype(int), (chal >= 0.5).astype(int))
        report.update(
            champion_auc=round(_auc(y, champ), 4),
            auc_diff=round(diff, 4),
            auc_diff_ci95=[round(lo, 4), round(hi, 4)],
            mcnemar={
                "champion_only_correct": b,
                "challenger_only_correct": c,
                "p_value": round(p, 4),
            },
        )
        if lo < -NON_INFERIORITY:
            reasons.append(
                f"AUC difference CI lower bound {lo:.4f} < -{NON_INFERIORITY}: may be worse"
            )
    report["passed"] = not reasons
    report["reasons"] = reasons
    return report


def drift_report(
    store: ModelStore, session: Session, tenant_id: int, version: str | None, as_of: date
) -> dict[str, Any]:
    """Compare live features at `as_of` with the features at the end of training."""
    stored = store.load(tenant_id, churn.MODEL_NAME, version)
    window = stored.meta.get("train_window")
    if not window:  # e.g. an artifact saved outside the training pipeline
        raise MissingTrainingWindowError(
            f"model {stored.meta.get('version', version)} has no recorded training window; "
            "retrain it through the API so drift has a reference"
        )
    ref_date = date.fromisoformat(window[1])
    with span("drift.features"):
        ref, cur = (
            customer_features(session, tenant_id, ref_date),
            customer_features(session, tenant_id, as_of),
        )
    features: dict[str, Any] = {}
    for col in FEATURE_COLUMNS:
        r, c = ref[col].to_numpy(float), cur[col].to_numpy(float)
        p = psi(r, c)
        features[col] = {
            "psi": round(p, 4),
            "ks": round(ks_statistic(r, c), 4),
            "status": "drift" if p > 0.25 else "watch" if p > 0.1 else "stable",
        }
    for col in churn.CATEGORICAL:
        stat, pv = chi_square_categorical(
            ref[col].astype(str).tolist(), cur[col].astype(str).tolist()
        )
        features[col] = {
            "chi2": round(stat, 3),
            "p_value": round(pv, 4),
            "status": "drift" if pv < 0.01 else "stable",
        }
    cols = FEATURE_COLUMNS + churn.CATEGORICAL
    pred_psi = psi(
        stored.model.predict_proba(ref[cols])[:, 1], stored.model.predict_proba(cur[cols])[:, 1]
    )
    drifted = [k for k, v in features.items() if v["status"] == "drift"]
    return {
        "model_version": stored.meta["version"],
        "reference_date": str(ref_date),
        "as_of": str(as_of),
        "n_reference": len(ref),
        "n_current": len(cur),
        "features": features,
        "prediction_psi": round(pred_psi, 4),
        "drifted_features": drifted,
        "recommendation": "retrain" if drifted or pred_psi > 0.25 else "ok",
    }
