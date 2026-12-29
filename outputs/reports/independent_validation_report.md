# Independent Credit Risk Model Validation Report

**Run:** seed 20261229; generated 2026-12-29T22:04:45+00:00  
**Portfolio:** 120,000 synthetic records; EAD €500,000,000; outcome rate 3.16%  
**Recommendation:** **REJECT / RESTRICT PENDING REMEDIATION** (synthetic rule-based demonstration only)

## Executive conclusion

The exercise tests whether good ranking can coexist with poor risk quantification and whether independent controls expose the gap. The frozen logistic reference has OOT ROC-AUC **0.650**, Gini **0.299**, KS **0.213**, and Brier score **0.0371**. OOT mean PD is **3.23%** against realised synthetic default rate **3.91%**. The simplified OOT expected-loss proxy is €1,236,073 predicted versus €1,429,735 realised proxy; gap is €193,663. These figures are generated from synthetic outcomes, not bank observations.

The controlled suite detected **12 of 12** planted failures; **0 of 12** seeded negative controls triggered (FPR 0.0%). These are rates for this small designed scenario harness only, not operational sensitivity or specificity. Unresolved scenario IDs: none.

## Business impact illustration

In the brief's simplified €500m example, PD rises from 3% to 5%, LGD is 40%, and ECL rises from €6m to €10m: **€4m illustrative understatement**. Project-generated financial impacts are separately reported in `failure_findings.json`; neither is a forecast.

## Portfolio and model performance

| model | n | observed_rate | mean_pd | auc | gini | ks | brier | ecl_predicted | ecl_realised_proxy |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| logistic_regression | 26786 | 0.0391 | 0.0323 | 0.6497 | 0.2994 | 0.2130 | 0.0371 | 1236072.5623 | 1429735.1623 |
| random_forest | 26786 | 0.0391 | 0.0330 | 0.6241 | 0.2483 | 0.1879 | 0.0372 | 1488185.2435 | 1429735.1623 |

## Segment backtesting (frozen reference, OOT)

| segment | n | observed_rate | mean_pd | underprediction_pp | auc |
| --- | --- | --- | --- | --- | --- |
| Corporate | 3266 | 0.0279 | 0.0251 | 0.0028 | 0.6435 |
| Retail | 15606 | 0.0377 | 0.0315 | 0.0062 | 0.6502 |
| SME | 7914 | 0.0464 | 0.0369 | 0.0094 | 0.6373 |

## Failure detection and remediation

| finding_id | injected_weakness | detected | severity | financial_impact_eur | remediation_status |
| --- | --- | --- | --- | --- | --- |
| F01 | Target leakage | True | High | 0.0000 | demonstration control implemented |
| F02 | Underestimated default probability | True | High | 894561.4502 | implemented and revalidated |
| F03 | Population drift | True | Moderate | 0.0000 | demonstration control implemented |
| F04 | Overfitting | True | Moderate | 0.0000 | demonstration control implemented |
| F05 | Missing economic risk factors | True | Moderate | 0.0000 | demonstration control implemented |
| F06 | Segment-level deterioration | True | High | 0.0000 | demonstration control implemented |
| F07 | Incorrect coefficient implementation | True | High | 0.0000 | demonstration control implemented |
| F08 | Unstable model parameters | True | Moderate | 0.0000 | demonstration control implemented |
| F09 | Outdated training population | True | Moderate | 0.0000 | demonstration control implemented |
| F10 | Excessive feature dependence | True | Moderate | 0.0000 | demonstration control implemented |
| F11 | Incorrect missing-value treatment | True | High | 0.0000 | demonstration control implemented |
| F12 | Inconsistent risk grade assignment | True | High | 0.0000 | demonstration control implemented |

Validation-only logistic recalibration Brier: 0.0344 to 0.0343. Untouched OOT Brier: 0.0371 to 0.0370 (0.2% relative change). No validation-only improvement is presented as OOT proof.

## Stability and stress

Maximum feature PSI=0.9729; maximum feature KS=0.3351. See `stress_scenarios.csv` for unemployment, rates, GDP, exports, supply-chain, sector and combined shock outputs. Impacts are conditional model sensitivities.

## Data quality, lineage, and reproducibility

Automated checks passed: 39/39. Full check-level evidence, source lineage, row-level predictions, configuration, model card and hashes are supplied under `../evidence/`. Train/validation/OOT periods are documented and the model reference is frozen before independent test execution.

## Qualitative and regulatory assessment

See `model_methodology_assessment.md` and `../regulatory/traceability_matrix.csv` for conceptual soundness, assumptions, intended-use limits, implementation, governance, and selected Basel, CRR, EBA and IFRS 9 references. Prudential capital and accounting impairment remain distinct.

## Reproducible evidence index

- `metrics.csv`, `calibration.csv`, `binomial_calibration_tests.csv`, `segments.csv`
- `stability.csv`, `vif.csv`, `sensitivity.csv`, `stress_scenarios.csv`
- `failure_findings.json`, `findings_remediation_register.csv`, `negative_controls.csv`
- `data_quality_checks.csv`, `data_lineage.csv`, `predictions.parquet`, `remediation_revalidation.csv.gz`
- R parity status: `skipped`. Optional SHAP status: `skipped`.

## Limitations

All data are generated. The relationship is artificial, OOT is only a simulated vintage, model family comparisons are not causal, calibration thresholds are illustrative, ECL is a simplified proxy, and the fault suite uses 12 designed controls. This is not a regulatory opinion, accounting estimate, or production-ready bank model.
