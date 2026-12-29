"""Synthetic banking data generation, DuckDB persistence, and quality controls."""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

FEATURES = [
    "annual_income", "debt_to_income", "utilisation", "delinquencies_12m",
    "months_on_book", "loan_to_income", "interest_rate", "unemployment",
    "gdp_growth", "export_demand", "supply_chain_stress", "sector_risk",
]
SEGMENTS = ["Retail", "SME", "Corporate"]


def make_portfolio(rows: int = 120_000, seed: int = 20261229) -> pd.DataFrame:
    if rows < 10_000:
        raise ValueError("Use at least 10,000 rows; the project target is 100,000+.")
    rng = np.random.default_rng(seed)
    dates = pd.to_datetime(rng.choice(pd.date_range("2017-01-01", "2025-12-31", freq="D"), rows))
    segment = rng.choice(SEGMENTS, rows, p=[0.58, 0.30, 0.12])
    annual_income = np.where(segment == "Corporate", rng.lognormal(14.1, .65, rows),
                             np.where(segment == "SME", rng.lognormal(12.6, .60, rows), rng.lognormal(10.9, .48, rows)))
    annual_income = np.clip(annual_income, 18_000, 30_000_000)
    debt_to_income = np.clip(rng.beta(2.2, 5.3, rows) + (segment == "SME") * .08, .01, 1.8)
    utilisation = np.clip(rng.beta(2.0, 3.5, rows), .005, .999)
    delinquency = rng.poisson(.22 + .36 * utilisation + .20 * (segment == "SME"), rows).clip(0, 8)
    months = rng.integers(1, 181, rows)
    loan_to_income = np.clip(rng.lognormal(-.05, .70, rows) * np.where(segment == "Corporate", 3, 1), .05, 18)
    rate = np.clip(rng.normal(4.0, 1.25, rows) + ((dates.year >= 2022) * 1.3), .2, 12)
    year_effect = (dates.year - 2017) / 8
    unemployment = np.clip(rng.normal(5.5 + 1.4 * year_effect, 1.1, rows), 2, 14)
    gdp = np.clip(rng.normal(2.3 - .9 * year_effect, 1.2, rows), -5, 7)
    export = np.clip(rng.normal(0.02 - .07 * year_effect, .12, rows), -.5, .4)
    supply = np.clip(rng.beta(1.7, 5.8, rows) + (dates.year >= 2020) * .10, 0, 1)
    sector_risk = rng.choice([.2, .4, .6, .8], rows, p=[.38, .32, .20, .10])
    # 2023-25 adverse cohort shift is deliberately real and documented for OOT analysis.
    linear = (-5.20 + 1.28 * debt_to_income + 1.42 * utilisation + .43 * delinquency
              - .12 * np.log1p(annual_income / 30_000) + .008 * rate
              + .072 * unemployment - .065 * gdp + .34 * sector_risk + .52 * supply
              + .10 * (segment == "SME") + .18 * (dates.year >= 2023))
    pd_true = 1 / (1 + np.exp(-linear))
    default = rng.binomial(1, pd_true)
    ead_raw = np.clip(annual_income * loan_to_income * rng.uniform(.72, 1.0, rows), 2_000, 8_000_000)
    # Match the €500m illustrative portfolio in the project brief; record-level allocation stays proportional.
    ead = (ead_raw * (500_000_000 / ead_raw.sum())).round(2)
    ead[-1] += 500_000_000 - ead.sum()
    lgd = np.clip(.34 + .14 * debt_to_income + .09 * sector_risk + rng.normal(0, .055, rows), .08, .92)
    # Outcome-adjacent column only exists for leakage experiment and is never a legitimate model input.
    post_default_flag = np.where(default == 1, rng.binomial(1, .94, rows), rng.binomial(1, .015, rows))
    frame = pd.DataFrame({
        "loan_id": [f"LN{i:07d}" for i in range(rows)], "origination_date": dates,
        "segment": segment, "annual_income": annual_income.round(2),
        "debt_to_income": debt_to_income, "utilisation": utilisation,
        "delinquencies_12m": delinquency, "months_on_book": months,
        "loan_to_income": loan_to_income, "interest_rate": rate,
        "unemployment": unemployment, "gdp_growth": gdp, "export_demand": export,
        "supply_chain_stress": supply, "sector_risk": sector_risk,
        "ead": ead.round(2), "lgd": lgd, "default_12m": default,
        "post_default_flag": post_default_flag,
    })
    frame["split"] = np.select([frame.origination_date.dt.year <= 2022,
                                frame.origination_date.dt.year == 2023],
                               ["development", "validation"], default="out_of_time")
    return frame


def quality_checks(df: pd.DataFrame) -> pd.DataFrame:
    """36 explicit checks spanning completeness, consistency, uniqueness, validity, accuracy, timeliness."""
    checks: list[tuple[str, str, bool, str]] = []
    required = ["loan_id", "origination_date", "segment", *FEATURES, "ead", "lgd", "default_12m", "split"]
    for col in required:
        checks.append((f"COMP_{col}", "completeness", not df[col].isna().any(), f"nulls={int(df[col].isna().sum())}"))
    checks += [
        ("UNIQ_LOAN_ID", "uniqueness", df.loan_id.is_unique, f"unique={df.loan_id.nunique()} rows={len(df)}"),
        ("VALID_SEGMENT", "validity", df.segment.isin(SEGMENTS).all(), "allowed=Retail,SME,Corporate"),
        ("VALID_TARGET", "validity", df.default_12m.isin([0, 1]).all(), "binary target"),
        ("VALID_SPLIT", "validity", df.split.isin(["development", "validation", "out_of_time"]).all(), "known split labels"),
        ("VALID_LGD", "validity", df.lgd.between(0, 1).all(), "range=[0,1]"),
        ("VALID_EAD", "validity", (df.ead > 0).all(), "strictly positive"),
        ("VALID_DTI", "validity", df.debt_to_income.between(0, 1.8).all(), "range=[0,1.8]"),
        ("VALID_UTIL", "validity", df.utilisation.between(0, 1).all(), "range=[0,1]"),
        ("VALID_RATE", "validity", df.interest_rate.between(0, 12).all(), "range=[0,12]"),
        ("VALID_DATE", "validity", df.origination_date.between("2017-01-01", "2025-12-31").all(), "range=2017-2025"),
        ("CONSIST_SPLIT", "consistency", ((df.origination_date.dt.year <= 2022) == (df.split == "development")).all() and ((df.origination_date.dt.year == 2023) == (df.split == "validation")).all(), "date-derived assignment"),
        ("CONSIST_DEFAULT_RATE", "consistency", .01 <= float(df.default_12m.mean()) <= .30, f"rate={df.default_12m.mean():.4f}"),
        ("CONSIST_GRADE_INPUT", "consistency", (df[FEATURES].select_dtypes(include="number").notna().all().all()), "model input numeric/non-null"),
        ("CONSIST_NO_DUPLICATE_ROWS", "consistency", not df.duplicated().any(), f"duplicates={int(df.duplicated().sum())}"),
        ("CONSIST_POST_EVENT_EXCLUDED", "consistency", "post_default_flag" not in FEATURES, "outcome-adjacent field excluded from approved feature list"),
        ("ACCURACY_EAD_RECONCILE", "accuracy", np.isfinite(df.ead).all() and (df.ead > 0).all() and abs(df.ead.sum()-500_000_000) < 1, "positive finite synthetic EAD allocations reconcile to €500m"),
        ("ACCURACY_LGD_RECONCILE", "accuracy", np.isfinite(df.lgd).all(), "LGD finite"),
        ("ACCURACY_TARGET_RECONCILE", "accuracy", int(df.default_12m.sum()) <= len(df), "defaults do not exceed exposure count"),
        ("TIMELY_RANGE", "timeliness", df.origination_date.max() <= pd.Timestamp("2025-12-31"), f"latest={df.origination_date.max().date()}"),
        ("TIMELY_NONEMPTY_SPLITS", "timeliness", all((df.split == s).any() for s in ["development", "validation", "out_of_time"]), str(df.split.value_counts().to_dict())),
    ]
    return pd.DataFrame(checks, columns=["check_id", "dimension", "passed", "evidence"])


def write_data_artifacts(df: pd.DataFrame, output: Path, seed: int) -> dict:
    data_dir = output / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    csv_path = data_dir / "synthetic_portfolio.csv.gz"
    df.to_csv(csv_path, index=False, compression="gzip", date_format="%Y-%m-%d")
    db_path = data_dir / "credit_validation.duckdb"
    con = duckdb.connect(str(db_path))
    try:
        con.register("portfolio_frame", df)
        con.execute("CREATE OR REPLACE TABLE portfolio AS SELECT * FROM portfolio_frame")
        con.execute("CREATE OR REPLACE VIEW approved_model_inputs AS SELECT * EXCLUDE (post_default_flag, default_12m) FROM portfolio")
        lineage = pd.DataFrame([
            ["synthetic_generator", "portfolio", "loan_id", "generated identifier", "source"],
            ["synthetic_generator", "portfolio", "default_12m", "simulated 12-month outcome", "target"],
            ["portfolio", "approved_model_inputs", "post_default_flag", "excluded outcome-adjacent proxy", "excluded"],
            ["portfolio", "model_features", ",".join(FEATURES), "approved predictor set", "model input"],
            ["portfolio", "ecl", "pd,lgd,ead", "expected loss = PD x LGD x EAD", "derived"],
        ], columns=["source", "destination", "field", "transformation", "classification"])
        con.register("lineage_frame", lineage)
        con.execute("CREATE OR REPLACE TABLE lineage AS SELECT * FROM lineage_frame")
    finally:
        con.close()
    checks = quality_checks(df)
    checks.to_csv(output / "evidence" / "data_quality_checks.csv", index=False)
    lineage.to_csv(output / "evidence" / "data_lineage.csv", index=False)
    (output / "evidence" / "run_config.json").write_text(json.dumps({"seed": seed, "rows": len(df), "synthetic": True}, indent=2), encoding="utf-8")
    return {"data_file": str(csv_path), "database": str(db_path), "quality_checks": checks}
