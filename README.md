# Independent Credit Risk Model Validation & Hidden Failure Detection

A complete, reproducible model risk validation lab for a **synthetic** bank portfolio. It creates 120,000 borrower/loan records, develops logistic regression, random forest, and XGBoost models, runs independent quantitative and qualitative checks, injects twelve documented weaknesses, measures detection and financial effects, applies a transparent calibration remediation, and exports an audit evidence package.

> All records and euro amounts are synthetic. This is a research portfolio project, not a bank model, regulatory opinion, credit decision tool, or claim of regulatory compliance. Regulatory references are a navigation aid and require qualified legal/model-risk review for real use.

## Quick start

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[full]"
credit-validation run --seed 20261229 --rows 120000
```

Core mode (without optional extras) also runs:

```powershell
pip install -e .
python -m credit_validation run --seed 20261229 --rows 120000
```

The runner records which optional analyses ran and which were skipped. XGBoost, SHAP, MLflow, Streamlit, Statsmodels, R, and PowerPoint generation are supported where installed; no unavailable component is silently represented as executed. Main artifacts are written under `outputs/`.

## Project map

- `src/credit_validation/data.py` — deterministic synthetic borrower, loan, repayment, and macro data; DuckDB storage; 36 quality checks; lineage.
- `src/credit_validation/models.py` — time-separated development, validation, and out-of-time samples; logistic, random forest, optional XGBoost; PD, grades, EAD/LGD/ECL; frozen reference.
- `src/credit_validation/validation.py` — discrimination, calibration, binomial test, backtest, segment tests, PSI, KS, bootstrap, VIF, controlled sensitivities, explainability, and optional R parity.
- `src/credit_validation/failures.py` — 12 reproducible fault scenarios and detection evidence, false-positive accounting, impact, remediation, residual risk.
- `src/credit_validation/stress.py` — unemployment, rates, GDP, export, supply-chain and sector shocks with macro regression diagnostics.
- `src/credit_validation/reporting.py` — Markdown report, methodology assessment, findings register, regulatory matrix, audit manifest, HTML dashboard, and executive deck when optional package is installed.
- `src/credit_validation/cli.py` — one-command orchestration.
- `docs/` — methodology, assumptions, data dictionary, regulation source register, and interpretation guidance.
- `r/independent_checks.R` — independent R reproduction of core Python metrics.

## Failure experiment discipline

The experiment set includes F01–F12 from the brief. Each scenario is run against a seeded baseline and has an explicit expected signal. The detection rate is computed from scenario-level outcomes; it is not inferred from model accuracy. A finding is marked detected only when its assigned diagnostic rule fires. False-positive rate uses all planted-negative controls, whose outcomes are also exported. Faults are synthetic demonstrations, not estimates of real-world incident frequency.

## Reproducibility and audit trail

The run writes configuration and environment metadata, a content manifest, immutable synthetic input snapshots, model cards, validation tables, and machine-readable finding evidence. The seed and row count are explicit. The reference pipeline is frozen before the validation suite runs. All material assumptions and known limitations appear in the report.

## Outputs

`outputs/reports/independent_validation_report.md`, `outputs/dashboard/index.html`, `outputs/evidence/`, `outputs/regulatory/traceability_matrix.csv`, and `outputs/presentation/executive_risk_committee.pptx` (when `python-pptx` is installed).

## Included reference run

The checked-in run uses seed `20261229` and 120,000 synthetic loans with €500 million total EAD. It passed 39/39 quality checks. The frozen logistic reference's out-of-time AUC was 0.650 and Brier score 0.0371; observed default rate was 3.91% versus mean PD 3.23%. The scenario harness detected 12/12 planted failures and triggered 0/12 negative controls. These scenario counts are not estimates of real-world detection performance. In this environment XGBoost, SHAP, MLflow, R, and PowerPoint/PDF compilers were unavailable; the run used logistic regression and random forest, and records optional steps as skipped. The XGBoost, R, SHAP, MLflow, PowerPoint, and LaTeX source paths remain in the project for environments with those tools.

## Limitations

Synthetic generation can make relationships cleaner than real bank data. The simulated time axis is not a forecast and synthetic scenarios do not represent a calibrated macroeconomic model. Regulatory mapping is intentionally selected and high-level. ECL here is a simplified PD × LGD × EAD illustration; it is not IFRS 9 staging, discounted cash flow, or regulatory capital. No performance number should be copied to a resume until a completed run has produced and reviewed it.
