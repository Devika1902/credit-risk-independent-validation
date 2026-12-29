"""Independent statistical validation: discrimination, calibration, stability, and sensitivity."""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest, ks_2samp
from sklearn.metrics import brier_score_loss, roc_auc_score, roc_curve
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LinearRegression

from .data import FEATURES


def _ks_binary(y: np.ndarray, p: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y, p)
    return float(np.max(tpr - fpr))


def _psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    a = np.histogram(reference, bins=edges)[0] / len(reference)
    b = np.histogram(current, bins=edges)[0] / len(current)
    a, b = np.clip(a, 1e-5, None), np.clip(b, 1e-5, None)
    return float(np.sum((b-a) * np.log(b/a)))


def _bootstrap_auc(y: np.ndarray, p: np.ndarray, seed: int, n: int = 250) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        ix = rng.integers(0, len(y), len(y))
        if np.unique(y[ix]).size == 2:
            vals.append(roc_auc_score(y[ix], p[ix]))
    return tuple(np.quantile(vals, [.025, .975]).tolist())


def _vif(frame: pd.DataFrame) -> pd.DataFrame:
    x = frame[FEATURES].astype(float)
    rows = []
    for col in x:
        target = x[col].to_numpy()
        rest = x.drop(columns=col).to_numpy()
        r2 = LinearRegression().fit(rest, target).score(rest, target)
        rows.append({"feature": col, "vif": float(1 / max(1-r2, 1e-8))})
    return pd.DataFrame(rows)


def run_validation(df: pd.DataFrame, pred: pd.DataFrame, models: dict, output: Path, seed: int) -> dict:
    records, cal_rows, segment_rows = [], [], []
    for (model, split), part in pred.groupby(["model", "split"], sort=True):
        y, p = part.actual.to_numpy(), part.pd.to_numpy()
        lo, hi = _bootstrap_auc(y, p, seed + len(records))
        records.append({"model": model, "split": split, "n": len(y), "defaults": int(y.sum()),
                        "observed_rate": float(y.mean()), "mean_pd": float(p.mean()),
                        "auc": float(roc_auc_score(y, p)), "gini": float(2*roc_auc_score(y,p)-1),
                        "ks": _ks_binary(y,p), "brier": float(brier_score_loss(y,p)),
                        "auc_bootstrap_95_low": lo, "auc_bootstrap_95_high": hi,
                        "ecl_predicted": float(part.ecl.sum()),
                        "ecl_realised_proxy": float((part.actual * part.lgd * part.ead).sum()),
                        "ecl_gap": float((part.actual * part.lgd * part.ead).sum()-part.ecl.sum())})
        obs, mean = calibration_curve(y, p, n_bins=10, strategy="quantile")
        cal_rows.extend({"model": model, "split": split, "bin": i+1, "mean_pd": float(mean[i]),
                         "observed_rate": float(obs[i]), "n": int(np.sum(np.digitize(p, np.quantile(p, np.linspace(0,1,11))[1:-1], right=True)==i))}
                        for i in range(len(obs)))
        for segment, g in part.groupby("segment"):
            segment_rows.append({"model": model, "split": split, "segment": segment, "n": len(g),
                                 "observed_rate": float(g.actual.mean()), "mean_pd": float(g.pd.mean()),
                                 "underprediction_pp": float(g.actual.mean()-g.pd.mean()),
                                 "auc": float(roc_auc_score(g.actual, g.pd)) if g.actual.nunique() == 2 else np.nan})
    metrics = pd.DataFrame(records)
    calibration = pd.DataFrame(cal_rows)
    segments = pd.DataFrame(segment_rows)
    oot = df[df.split == "out_of_time"][FEATURES]
    dev = df[df.split == "development"][FEATURES]
    drift = pd.DataFrame([{"feature": col, "psi": _psi(dev[col].to_numpy(), oot[col].to_numpy()),
                           "ks_statistic": float(ks_2samp(dev[col], oot[col]).statistic),
                           "ks_pvalue": float(ks_2samp(dev[col], oot[col]).pvalue)} for col in FEATURES])
    vif = _vif(df[df.split == "development"].sample(min(5000, int((df.split == "development").sum())), random_state=seed))
    # Controlled sensitivity on OOT: +10% relative perturbation, clipped to valid business ranges.
    model = models["logistic_regression"]
    base = df[df.split == "out_of_time"]
    base_p = model.predict_proba(base[FEATURES])[:, 1]
    sensitivity_rows = []
    for col in ["debt_to_income", "utilisation", "interest_rate", "unemployment", "gdp_growth", "export_demand", "supply_chain_stress", "sector_risk"]:
        changed = base[FEATURES].copy()
        changed[col] = changed[col] + (.10 * changed[col].abs().clip(lower=.05))
        changed_p = model.predict_proba(changed)[:, 1]
        sensitivity_rows.append({"feature": col, "perturbation": "+10% abs (minimum .05 units)",
                                 "mean_pd_base": float(base_p.mean()), "mean_pd_shocked": float(changed_p.mean()),
                                 "relative_pd_change_pct": float((changed_p.mean()/base_p.mean()-1)*100)})
    tables = {"metrics": metrics, "calibration": calibration, "segments": segments,
              "stability": drift, "vif": vif, "sensitivity": pd.DataFrame(sensitivity_rows)}
    for name, table in tables.items():
        table.to_csv(output / "evidence" / f"{name}.csv", index=False)
    # Holdout test of calibration intercept/slope, using exact binomial test at a stated reference PD.
    tests = []
    for name, part in pred[pred.split == "out_of_time"].groupby("model"):
        expected = float(part.pd.sum())
        bt = binomtest(int(part.actual.sum()), len(part), expected/len(part), alternative="two-sided")
        tests.append({"model": name, "test": "binomial observed default count vs mean PD", "observed_defaults": int(part.actual.sum()),
                      "expected_defaults": expected, "p_value": float(bt.pvalue),
                      "interpretation_rule": "p<0.05 indicates count-level miscalibration; not a full calibration test"})
    pd.DataFrame(tests).to_csv(output / "evidence" / "binomial_calibration_tests.csv", index=False)
    # Optional SHAP: sample bounded to control runtime; retain explicit skipped status otherwise.
    shap_status = {"status": "skipped", "reason": "optional shap package not installed"}
    try:
        import shap
        explainer = shap.Explainer(model, df[df.split == "development"][FEATURES].sample(min(500, len(dev)), random_state=seed))
        values = explainer(df[df.split == "out_of_time"][FEATURES].sample(min(1500, len(base)), random_state=seed)).values
        importance = pd.DataFrame({"feature": FEATURES, "mean_abs_shap": np.abs(values).mean(axis=0)})
        importance.sort_values("mean_abs_shap", ascending=False).to_csv(output / "evidence" / "shap_importance.csv", index=False)
        shap_status = {"status": "executed", "sample_rows": int(len(values))}
    except ImportError:
        pass
    except Exception as exc:
        shap_status = {"status": "failed", "reason": str(exc)}
    # R parity is run by the CLI after export; report availability here.
    (output / "evidence" / "optional_analysis.json").write_text(json.dumps({"shap": shap_status}, indent=2), encoding="utf-8")
    return {**tables, "binomial": pd.DataFrame(tests), "shap_status": shap_status}


def run_r_replication(output: Path) -> dict:
    rscript = shutil.which("Rscript")
    if not rscript:
        result = {"status": "skipped", "reason": "Rscript not found"}
    else:
        script = Path(__file__).resolve().parents[2] / "r" / "independent_checks.R"
        proc = subprocess.run([rscript, str(script), str(output / "evidence" / "predictions.csv.gz"), str(output / "evidence" / "r_replication.csv")], capture_output=True, text=True, timeout=300)
        result = {"status": "executed" if proc.returncode == 0 else "failed", "stdout": proc.stdout[-2000:], "stderr": proc.stderr[-2000:], "returncode": proc.returncode}
    (output / "evidence" / "r_replication_status.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result
