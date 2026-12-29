"""Frozen reference and challenger model training with PD, grades, and ECL."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import FEATURES


def _xgboost_model(seed: int):
    try:
        from xgboost import XGBClassifier
    except ImportError:
        return None
    return make_pipeline(SimpleImputer(strategy="median"), XGBClassifier(
        n_estimators=180, max_depth=4, learning_rate=.045, subsample=.85,
        colsample_bytree=.85, reg_lambda=2, eval_metric="logloss", random_state=seed,
        n_jobs=4,
    ))


def train_models(df: pd.DataFrame, output: Path, seed: int) -> dict:
    model_dir = output / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    dev = df[df.split == "development"]
    models = {
        "logistic_regression": make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                                               LogisticRegression(max_iter=600, C=.7, random_state=seed)),
        "random_forest": make_pipeline(SimpleImputer(strategy="median"), RandomForestClassifier(
            n_estimators=180, min_samples_leaf=35, max_features=.8,
            n_jobs=4, random_state=seed)),
    }
    xgb = _xgboost_model(seed)
    if xgb is not None:
        models["xgboost"] = xgb
    fit_x, fit_y = dev[FEATURES], dev.default_12m
    predictions: dict[str, pd.DataFrame] = {}
    for name, model in models.items():
        model.fit(fit_x, fit_y)
        joblib.dump(model, model_dir / f"{name}.joblib")
        for split in ["validation", "out_of_time"]:
            part = df[df.split == split]
            pd_hat = np.clip(model.predict_proba(part[FEATURES])[:, 1], 1e-5, 1 - 1e-5)
            grade = np.digitize(pd_hat, [0.005, .01, .02, .04, .08, .15, .30]) + 1
            predictions[f"{name}_{split}"] = pd.DataFrame({
                "loan_id": part.loan_id.to_numpy(), "split": split, "model": name,
                "actual": part.default_12m.to_numpy(), "pd": pd_hat,
                "grade": grade, "ead": part.ead.to_numpy(), "lgd": part.lgd.to_numpy(),
                "ecl": pd_hat * part.lgd.to_numpy() * part.ead.to_numpy(),
                "segment": part.segment.to_numpy(), "year": part.origination_date.dt.year.to_numpy(),
            })
    pred = pd.concat(predictions.values(), ignore_index=True)
    try:
        pred.to_parquet(output / "evidence" / "predictions.parquet", index=False)
    except ImportError:
        # DuckDB ships its Parquet writer and avoids making pyarrow mandatory.
        import duckdb
        con = duckdb.connect()
        try:
            con.register("prediction_frame", pred)
            con.execute("COPY prediction_frame TO ? (FORMAT PARQUET)", [str(output / "evidence" / "predictions.parquet")])
        finally:
            con.close()
    pred.to_csv(output / "evidence" / "predictions.csv.gz", index=False, compression="gzip")
    metadata = {"development_rows": int(len(dev)), "models": list(models),
                "frozen_reference": "logistic_regression", "features": FEATURES,
                "split_rule": "development <= 2022; validation=2023; out_of_time >= 2024",
                "lgd_ead": "row-level synthetic LGD and EAD; ECL=PD*LGD*EAD (undiscounted illustration)"}
    (model_dir / "model_card.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return {"models": models, "predictions": pred, "metadata": metadata}


def calibration_remediation(pred: pd.DataFrame, output: Path) -> pd.DataFrame:
    """Apply a validation-only logistic recalibration and evaluate untouched OOT performance."""
    from scipy.special import logit, expit
    from sklearn.linear_model import LogisticRegression
    ref = pred[(pred.model == "logistic_regression") & (pred.split == "validation")]
    rem = LogisticRegression(C=1e6).fit(logit(ref.pd.to_numpy()).reshape(-1, 1), ref.actual)
    records = []
    for split in ["validation", "out_of_time"]:
        part = pred[(pred.model == "logistic_regression") & (pred.split == split)].copy()
        new_pd = rem.predict_proba(logit(part.pd.to_numpy()).reshape(-1, 1))[:, 1]
        part["pd_remediated"] = np.clip(new_pd, 1e-5, 1-1e-5)
        part["ecl_remediated"] = part.pd_remediated * part.lgd * part.ead
        records.append(part)
    result = pd.concat(records, ignore_index=True)
    result.to_csv(output / "evidence" / "remediation_revalidation.csv.gz", index=False, compression="gzip")
    return result
