"""Deterministic macroeconomic and geopolitical sensitivity scenarios."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from .data import FEATURES


SCENARIOS = {
    "unemployment_shock": {"unemployment": 3.0},
    "rate_shock": {"interest_rate": 2.5},
    "gdp_contraction": {"gdp_growth": -3.0},
    "export_demand_decline": {"export_demand": -.20},
    "supply_chain_disruption": {"supply_chain_stress": .35},
    "sector_deterioration": {"sector_risk": .20},
    "combined_adverse": {"unemployment": 3.0, "interest_rate": 2.5, "gdp_growth": -3.0,
                         "export_demand": -.20, "supply_chain_stress": .35, "sector_risk": .20},
}


def run_stress(df: pd.DataFrame, model, output: Path) -> pd.DataFrame:
    base = df[df.split == "out_of_time"].copy()
    base_pd = model.predict_proba(base[FEATURES])[:, 1]
    rows = []
    for name, changes in SCENARIOS.items():
        stressed = base[FEATURES].copy()
        for col, delta in changes.items():
            stressed[col] = stressed[col] + delta
        stressed["debt_to_income"] = stressed.debt_to_income.clip(0, 1.8)
        stressed["utilisation"] = stressed.utilisation.clip(0, 1)
        stressed["interest_rate"] = stressed.interest_rate.clip(0, 12)
        stressed["unemployment"] = stressed.unemployment.clip(2, 14)
        stressed["gdp_growth"] = stressed.gdp_growth.clip(-5, 7)
        stressed["export_demand"] = stressed.export_demand.clip(-.5, .4)
        stressed["supply_chain_stress"] = stressed.supply_chain_stress.clip(0, 1)
        stressed["sector_risk"] = stressed.sector_risk.clip(.0, 1)
        new_pd = model.predict_proba(stressed[FEATURES])[:, 1]
        ead_lgd = base.ead.to_numpy() * base.lgd.to_numpy()
        rows.append({"scenario": name, "shocks": str(changes), "rows": len(base),
                     "mean_pd_base": float(base_pd.mean()), "mean_pd_stressed": float(new_pd.mean()),
                     "relative_pd_change_pct": float((new_pd.mean()/base_pd.mean()-1)*100),
                     "portfolio_ecl_base_eur": float(np.sum(base_pd*ead_lgd)),
                     "portfolio_ecl_stressed_eur": float(np.sum(new_pd*ead_lgd)),
                     "incremental_ecl_eur": float(np.sum((new_pd-base_pd)*ead_lgd)),
                     "interpretation": "conditional model sensitivity; not a forecast or capital requirement"})
    result = pd.DataFrame(rows)
    result.to_csv(output / "evidence" / "stress_scenarios.csv", index=False)
    # Econometric association check: OLS logit default on macro features; descriptive, not causal.
    try:
        import statsmodels.api as sm
        use = df.sample(min(30_000, len(df)), random_state=17)
        x = sm.add_constant(use[["unemployment", "interest_rate", "gdp_growth", "export_demand", "supply_chain_stress", "sector_risk"]])
        fit = sm.GLM(use.default_12m, x, family=sm.families.Binomial()).fit()
        pd.DataFrame({"term": fit.params.index, "coefficient": fit.params.values,
                      "std_error": fit.bse.values, "p_value": fit.pvalues.values}).to_csv(output / "evidence" / "macro_glm.csv", index=False)
    except ImportError:
        pass
    return result
