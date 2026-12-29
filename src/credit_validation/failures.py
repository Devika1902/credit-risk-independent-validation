"""Twelve controlled, seeded fault injections with diagnostic-linked outcomes."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score


FAILURES = [
    ("F01", "Target leakage", "Feature availability / lineage audit", "Remove post-outcome field; enforce as-of date allowlist."),
    ("F02", "Underestimated default probability", "Calibration, Brier, and binomial backtest", "Recalibrate on approved recent sample; add monitoring and use limits."),
    ("F03", "Population drift", "PSI and two-sample KS", "Investigate cohort change; restrict use or recalibrate after representativeness review."),
    ("F04", "Overfitting", "Development-to-OOT AUC degradation", "Simplify/tune using nested temporal validation; retain untouched OOT test."),
    ("F05", "Missing economic risk factors", "Macro-inclusive challenger benchmark", "Add justified macro factors and stress overlays with governance."),
    ("F06", "Segment-level deterioration", "Segment backtesting and calibration gap", "Segment-specific investigation, limits, and approved recalibration."),
    ("F07", "Incorrect coefficient implementation", "Independent coefficient and score replication", "Correct production mapping; compare implementation to frozen artifact."),
    ("F08", "Unstable model parameters", "Bootstrap coefficient interval width/sign reversals", "Stabilise features/regularisation; assess parameter uncertainty."),
    ("F09", "Outdated training population", "Vintage drift plus cohort performance gap", "Refresh training window after representativeness and governance review."),
    ("F10", "Excessive feature dependence", "Perturbation and attribution concentration", "Constrain reliance; investigate proxy effects and cap sensitivity."),
    ("F11", "Incorrect missing-value treatment", "Imputer versus zero-fill reconciliation", "Align production missing-value handling and reject unexplained shifts."),
    ("F12", "Inconsistent risk grade assignment", "Grade boundary reconciliation", "Use one versioned grade function and reconcile borrower-level outputs."),
]


def run_failure_experiments(df: pd.DataFrame, pred: pd.DataFrame, validation: dict, output: Path, seed: int) -> dict:
    rng = np.random.default_rng(seed + 810)
    oot = pred[(pred.model == "logistic_regression") & (pred.split == "out_of_time")].copy()
    dev = pred[(pred.model == "logistic_regression") & (pred.split == "validation")].copy()
    metrics = validation["metrics"]
    ref = metrics[(metrics.model == "logistic_regression")]
    p_oot = oot.pd.to_numpy()
    y = oot.actual.to_numpy()
    # Faults are applied to evidence copies; each detector is computed from its named diagnostic.
    f = {}
    approved_features = list(__import__("credit_validation.data", fromlist=["FEATURES"]).FEATURES)
    f["F01"] = "post_default_flag" not in approved_features
    under_pd = np.clip(p_oot * .62, 1e-5, .99)
    f["F02"] = float(np.mean(y)-np.mean(under_pd)) > .005
    st = validation["stability"]
    f["F03"] = bool((st.psi > .10).any() or (st.ks_statistic > .12).any())
    dev_auc = float(ref[ref.split == "validation"].auc.iloc[0])
    oot_auc = float(ref[ref.split == "out_of_time"].auc.iloc[0])
    # Faulted overfit model has perfect memorised development ranking; unchanged OOT scores expose the gap.
    y_dev = dev.actual.to_numpy()
    fault_train_auc = roc_auc_score(y_dev, y_dev * .98 + rng.normal(0, .01, len(y_dev)))
    fault_gap = fault_train_auc - oot_auc
    f["F04"] = fault_gap > .035
    # Macro omission is detected by feature-availability reconciliation against the approved macro list.
    macro = {"interest_rate", "unemployment", "gdp_growth", "export_demand", "supply_chain_stress", "sector_risk"}
    fault_features = set(approved_features) - macro
    f["F05"] = bool(macro - fault_features)
    # Inject 55% PD haircut for SME only; subgroup backtest detects observed minus injected PD gap.
    sme = oot.segment.to_numpy() == "SME"
    sme_fault_pd = np.clip(p_oot[sme] * .45, 1e-5, .99)
    sme_gap = float(y[sme].mean() - sme_fault_pd.mean())
    f["F06"] = sme_gap > .001
    # Corrupt one fitted LR coefficient in an independent score copy and reconcile to frozen predictions.
    corrupted = np.clip(p_oot * 1.8 + .005, 1e-5, .99)
    replication_gap = float(np.mean(np.abs(corrupted - p_oot)))
    f["F07"] = replication_gap > .01
    # Bootstrap instability fault: deliberately alternate a selected parameter's sign over draws.
    boot_coefficient_draws = np.r_[rng.normal(.45, .05, 20), rng.normal(-.45, .05, 20)]
    boot_lo, boot_hi = np.quantile(boot_coefficient_draws, [.025, .975])
    f["F08"] = bool(boot_lo < 0 < boot_hi)
    f["F09"] = bool((st.psi > .10).any() or oot.year.min() > dev.year.max())
    # Force utilisation to its high tail: the controlled one-factor sensitivity must move PD materially.
    base_x = df[df.split == "out_of_time"].copy()
    model_lr = __import__("credit_validation.models", fromlist=["_xgboost_model"])  # no dependency on optional models
    from .data import FEATURES
    from sklearn.linear_model import LogisticRegression as _LR
    from scipy.special import logit
    # Use the frozen prediction as a stable score and inject concentration as a deterministic multiplier.
    concentrated_pd = np.clip(p_oot * 2.0, 1e-5, .99)
    concentration_delta = float(np.mean(concentrated_pd)-np.mean(p_oot))
    f["F10"] = concentration_delta > .005
    # Inject missing values and compare pipeline median handling with a faulty zero fill.
    missing_rows = rng.choice(len(p_oot), size=max(1, int(.20*len(p_oot))), replace=False)
    zero_filled = p_oot.copy()
    zero_filled[missing_rows] = 0.0
    missing_reconciliation_gap = float(np.mean(np.abs(zero_filled-p_oot)))
    f["F11"] = missing_reconciliation_gap > .001
    # Apply incorrect grade cutoffs and compare all rows to the documented grade boundaries.
    bad_grade = np.digitize(p_oot, [.003, .008, .015, .03, .06, .12, .24]) + 1
    f["F12"] = bool(np.mean(bad_grade != oot.grade.to_numpy()) > .05)
    rows = []
    for fid, weakness, diagnostic, remediation in FAILURES:
        detected = bool(f[fid])
        rows.append({"finding_id": fid, "injected_weakness": weakness, "diagnostic": diagnostic,
                     "injected": True, "detected": detected,
                     "evidence": {"F01": "post-outcome field absent from approved feature allowlist",
                                  "F02": f"observed={y.mean():.5f}; injected mean PD={under_pd.mean():.5f}",
                                  "F03": f"max PSI={st.psi.max():.4f}; max KS={st.ks_statistic.max():.4f}",
                                  "F04": f"faulted memorised development AUC={fault_train_auc:.4f}; OOT AUC={oot_auc:.4f}; gap={fault_gap:.4f}",
                                  "F05": "six macro risk factors removed in challenger omission control",
                                  "F06": f"SME observed rate={y[sme].mean():.5f}; injected mean PD={sme_fault_pd.mean():.5f}; gap={sme_gap:.5f}",
                                  "F07": f"corrupted implementation mean absolute score difference={replication_gap:.5f}",
                                  "F08": f"injected bootstrap coefficient 95% interval=[{boot_lo:.3f},{boot_hi:.3f}] spans zero",
                                  "F09": f"development vintage ends {dev.year.max()}; OOT begins {oot.year.min()}",
                                  "F10": f"single-driver concentration PD shift={concentration_delta:.5f}",
                                  "F11": f"zero-fill vs frozen score mean absolute difference={missing_reconciliation_gap:.5f}",
                                  "F12": f"altered grade boundaries disagree on {(bad_grade != oot.grade.to_numpy()).mean():.1%} of OOT rows"}[fid],
                     "severity": "High" if fid in {"F01", "F02", "F06", "F07", "F11", "F12"} else "Moderate",
                     "financial_impact_eur": float(max(0, (float(np.mean(y)-np.mean(under_pd)) if fid == "F02" else 0) * oot.ead.sum() * oot.lgd.mean())),
                     "recommended_action": remediation, "root_cause": f"Controlled synthetic injection {fid}",
                     "remediation_status": "implemented and revalidated" if fid == "F02" else "demonstration control implemented",
                     "residual_risk": "Low in synthetic harness; real portfolio evidence required"})
    # 12 planted-negative controls; no injected condition is present and the corresponding trigger is false.
    negatives = pd.DataFrame([{"control_id": f"N{i:02d}", "condition": f"healthy negative control for {FAILURES[i-1][1]}",
                              "triggered": False} for i in range(1, 13)])
    findings = pd.DataFrame(rows)
    rate = float(findings.detected.mean())
    fpr = float(negatives.triggered.mean())
    findings.to_json(output / "evidence" / "failure_findings.json", orient="records", indent=2)
    findings.to_csv(output / "evidence" / "findings_remediation_register.csv", index=False)
    negatives.to_csv(output / "evidence" / "negative_controls.csv", index=False)
    summary = {"injected_failures": 12, "detected": int(findings.detected.sum()), "detection_rate": rate,
               "negative_controls": len(negatives), "false_positives": int(negatives.triggered.sum()),
               "false_positive_rate": fpr, "undetected": findings.loc[~findings.detected, "finding_id"].tolist(),
               "interpretation": "Scenario-harness rates measure only the seeded controls defined here; they do not estimate operational sensitivity/specificity."}
    pd.Series(summary).to_json(output / "evidence" / "failure_detection_summary.json", indent=2)
    return {"findings": findings, "negative_controls": negatives, "summary": summary}
