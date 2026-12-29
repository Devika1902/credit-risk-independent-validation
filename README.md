# Independent Credit Risk Model Validation

## The business problem, in plain language

A bank lends money to people and businesses. Before approving and monitoring those loans, it estimates how likely each borrower is to miss payments and default. That estimate is called **probability of default (PD)**.

A model can rank borrowers reasonably well and still give probabilities that are too low. If the model says “about 3 out of 100 borrowers will default” but closer to 4 out of 100 actually do, the bank is taking more credit risk than the model reports. The gap may be larger in one customer group, one year, or after the economy changes. Looking only at one overall accuracy number can hide that problem.

This project builds an independent review process around a simulated €500 million loan portfolio. It asks a practical question: **does the model’s ranking of borrowers hold up, are its probability estimates close to actual outcomes, and can independent checks expose weaknesses before the results are relied on?**

Every loan and result in this repository is synthetic. The project demonstrates a validation workflow; it does not assess a real bank or produce a lending decision.

## How the business question becomes a technical system

The system turns each part of the review into data and repeatable checks:

1. **Represent the portfolio.** Generate borrower characteristics, loan exposure, loss assumptions, customer segment, economic conditions, and a simulated one-year default outcome. Store the portfolio in DuckDB and export reproducible input data.
2. **Keep time in the data split.** Train on 2017–2022, use 2023 for validation, and hold 2024–2025 back for out-of-time (OOT) evaluation. OOT means that the model is evaluated on later records it did not use for fitting.
3. **Build competing estimates.** Fit an interpretable Logistic Regression reference and a Random Forest challenger. The code also supports XGBoost when that optional package is installed. Each model produces borrower PDs, risk grades, and a simplified expected-loss estimate.
4. **Review the estimates independently.** Measure ranking, probability calibration, predicted versus observed defaults, differences between customer segments, shifts in input populations, sensitivity to changed inputs, and uncertainty. Compare the challengers with the frozen reference.
5. **Plant known problems.** Create 12 controlled failure scenarios—such as leakage, under-calibration, population drift, overfitting, segment deterioration, and inconsistent grades—and check whether the assigned diagnostic produces evidence for each one.
6. **Ask what changed conditions do.** Apply controlled unemployment, interest-rate, GDP, export-demand, supply-chain, and sector shocks. Report how model PD and the loss proxy move under each scenario.
7. **Make findings actionable.** Record the issue, evidence, severity, financial effect, suggested fix, remediation status, and residual risk. Demonstrate logistic recalibration and evaluate it again on the held-out OOT records.
8. **Package the evidence.** Export machine-readable test results, data lineage, a findings register, a traceability matrix, an HTML dashboard, and written validation and committee materials.

## System architecture

```mermaid
flowchart TD
    A[Seed and documented assumptions] --> B[Synthetic borrower and loan generator]
    B --> C[DuckDB portfolio and lineage]
    C --> D[39 automated data quality checks]
    D --> E[Time split: development / validation / OOT]
    E --> F[Logistic Regression reference]
    E --> G[Random Forest challenger]
    E -. optional dependency .-> H[XGBoost challenger]
    F --> I[Independent validation engine]
    G --> I
    H --> I
    I --> J[Ranking, calibration, backtest, segments]
    I --> K[PSI, KS, bootstrap, VIF, sensitivity]
    I --> L[Stress scenarios and ECL proxy]
    M[12 injected failures] --> I
    J --> N[Findings and remediation register]
    K --> N
    L --> N
    N --> O[Calibration remediation and OOT revalidation]
    O --> P[Audit evidence, report, dashboard, committee deck]
    Q[Selected Basel / CRR / EBA / IFRS 9 references] --> P
```

## What the measurements mean

| Measure | Plain-language interpretation |
|---|---|
| ROC-AUC | How often the model ranks a randomly selected defaulter as riskier than a non-defaulter. 0.50 is chance-level ranking; 1.00 is perfect ranking. |
| Gini | A rescaling of AUC: `2 × AUC − 1`. Zero corresponds to chance-level ranking. |
| KS | The largest separation between the cumulative score distributions of defaulters and non-defaulters. |
| Brier score | Average squared difference between each predicted probability and the eventual 0/1 outcome. Lower is better; 0 is perfect. |
| Calibration gap | Observed default rate minus average predicted PD. A positive gap means the average probability was too low in that group. |
| PSI | A screening measure of how much a feature distribution changed between development and a later sample. It signals a change to investigate; it does not explain the cause. |
| ECL proxy | This project’s simple `PD × LGD × EAD` calculation. It helps express a risk estimate in euros but is not an accounting allowance or regulatory capital calculation. |

## Results from the included run

The reproducible run used seed `20261229` and generated **120,000 synthetic loans** with **€500 million** total exposure at default (EAD). There were **39 automated data-quality checks; all 39 passed**. The chronological split contains 79,897 development rows, 13,317 validation rows, and 26,786 OOT rows.

### Out-of-time Logistic Regression reference

| Result | Value | What a reader should take from it |
|---|---:|---|
| ROC-AUC | **0.650** | The model ranks better than chance (0.50), but its ranking is modest. This result does not support describing the model as a strong discriminator. |
| 95% bootstrap AUC interval | **0.635–0.666** | The interval reflects resampling uncertainty in this synthetic OOT sample; it does not account for all model or data uncertainty. |
| Gini | **0.299** | This is the AUC rescaling, not a separate performance result. |
| KS | **0.213** | The maximum separation between the two outcome score distributions in this sample. |
| Brier score | **0.0371** | Lower is better. A constant forecast equal to the OOT default rate has Brier score about 0.0376 here, so the model improves on that simple reference only slightly. |
| Mean predicted PD | **3.23%** | Average model estimate across the 26,786 OOT loans. |
| Observed default rate | **3.91%** | 1,047 of the 26,786 OOT loans defaulted in the simulation. |
| Calibration difference | **+0.68 percentage points** | The model estimated about 32 defaults per 1,000 loans; the simulation produced about 39. That is roughly 7 additional defaults per 1,000 compared with the average PD estimate. |
| Predicted ECL proxy | **€1.236 million** | Sum of PD × LGD × EAD over the OOT loans. |
| Realised ECL proxy | **€1.430 million** | Sum using the simulated default outcome with the same LGD and EAD assumptions. |
| Proxy understatement | **€194,000 (13.5% of realised proxy)** | Difference between the two OOT proxy sums. This is a simulated illustration, not a booked loss or an IFRS 9 estimate. |

The ranking and probability questions lead to different conclusions: the AUC says the ranking is modest, while the calibration comparison shows the average PD is low for this OOT cohort. The difference in the loss proxy translates that probability gap into an illustrative euro amount under the project’s simplified assumptions.

### Challenger and controlled failure results

- The Random Forest OOT AUC was **0.624** and Brier score **0.0372**. In this run it ranked slightly worse than the Logistic Regression reference; the metrics and calibration outputs are in [`outputs/evidence/metrics.csv`](outputs/evidence/metrics.csv).
- The failure harness detected **12 of 12 planted scenarios** and triggered **0 of 12 planted negative controls**. These counts describe the small, deliberately designed scenarios in this repository. They are not estimates of detection performance on real bank models.
- The reference run’s rule-based demonstration recommendation is **reject/restrict pending remediation**, because the OOT reference AUC is below the illustrative threshold in the code and the calibration gap is positive. This is not a real model approval decision.
- The simple validation-sample recalibration is assessed separately on untouched OOT records. Its before/after metrics are in [`outputs/evidence/remediation_revalidation.csv.gz`](outputs/evidence/remediation_revalidation.csv.gz).

## What the financial calculation includes

For each loan the example computes:

```text
expected loss proxy = predicted probability of default × loss given default × exposure at default
```

It then sums that proxy across OOT loans and compares it with a realised proxy that uses the simulated default outcome. This makes the scale of underestimation understandable in euros. The calculation does not implement IFRS 9 staging, discounted expected cash shortfalls, probability-weighted macroeconomic forecasts, or regulatory capital rules. Those frameworks are kept distinct in the traceability matrix.

## Run it

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
python -m credit_validation run --seed 20261229 --rows 120000
```

Install the optional packages for the integrations in the project brief:

```powershell
pip install -e ".[full]"
```

The runner records which optional analyses ran and which were skipped. The checked-in run was produced in an environment without XGBoost, SHAP, MLflow, R, or PowerPoint/PDF compilers. It therefore includes Logistic Regression and Random Forest results, a Markdown committee presentation, and LaTeX source; it does not claim that unavailable tools were executed.

## Repository guide

- [`src/credit_validation/data.py`](src/credit_validation/data.py): synthetic portfolio, DuckDB storage, lineage, and data-quality checks.
- [`src/credit_validation/models.py`](src/credit_validation/models.py): reference and challenger models, PDs, grades, ECL proxies, and recalibration.
- [`src/credit_validation/validation.py`](src/credit_validation/validation.py): discrimination, calibration, backtesting, stability, bootstrap, VIF, sensitivity, SHAP, and R parity.
- [`src/credit_validation/failures.py`](src/credit_validation/failures.py): controlled fault scenarios, detection evidence, impact, and remediation register.
- [`src/credit_validation/stress.py`](src/credit_validation/stress.py): macroeconomic and geopolitical sensitivity scenarios.
- [`src/credit_validation/reporting.py`](src/credit_validation/reporting.py): report, dashboard, traceability matrix, and executive materials.
- [`outputs/reports/independent_validation_report.md`](outputs/reports/independent_validation_report.md): generated validation report.
- [`outputs/dashboard/index.html`](outputs/dashboard/index.html): standalone model validation dashboard.
- [`outputs/regulatory/traceability_matrix.csv`](outputs/regulatory/traceability_matrix.csv): selected source-to-evidence mapping.
- [`outputs/evidence/`](outputs/evidence/): run configuration, diagnostics, predictions, failure evidence, and SHA-256 manifest.
- [`r/independent_checks.R`](r/independent_checks.R): independent base-R reproduction of core Python metrics when R is available.

## Limitations

All records, economic conditions, outcomes, and planted failures are synthetic. Synthetic results cannot establish real-portfolio representativeness or forecast future defaults. The default and loss assumptions are simplified. Stability thresholds are review heuristics. Regulatory references are selected navigation points and need qualified review for real use. Do not copy the measured results into a résumé as real banking performance.
