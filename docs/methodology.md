# Independent validation methodology

## Scope and separation

The logistic regression is the frozen, interpretable reference. It is fit only on the development vintage (origination years 2017–2022). The 2023 cohort is the validation sample. 2024–2025 is held out for out-of-time (OOT) assessment. Random forest and XGBoost are challengers; validation results do not retroactively tune the reference. Recalibration is trained on the validation cohort and reported separately; OOT revalidation is the decision evidence.

## Quantitative tests

- Discrimination: ROC AUC, Gini = 2 × AUC − 1, and maximum TPR−FPR KS.
- Calibration: Brier score, quantile calibration plot table, mean PD versus observed rate, and exact binomial count test. The binomial test is explicitly limited; it is not a full calibration test.
- Backtesting: predicted and realised default counts/rates and simplified PD × LGD × EAD ECL proxy, overall and by segment/year.
- Stability: decile PSI (screening heuristic: 0.10 review, 0.25 material) and two-sample KS statistic/p-value by feature.
- Parameter uncertainty: seeded percentile bootstrap intervals for AUC. Coefficient-bootstrap design is recorded as a controlled F08 fault; full coefficient intervals are a known extension.
- Collinearity: VIF computed through auxiliary least-squares regressions.
- Sensitivity: one-feature-at-a-time controlled perturbations on OOT input rows.
- Explainability: optional SHAP summary when the dependency is available; otherwise explicit skipped status.
- R parity: independent base-R rank AUC, Gini, Brier and ECL summaries when Rscript is available.

## Qualitative assessment

The report reviews conceptual soundness, variable economic direction, population representativeness, outcome leakage, methodology limitations, code-to-model implementation, intended use and governance. Synthetic variables have known data-generating relationships; that makes the exercise auditable but does not confer external validity.

## Stress interpretation

Each macro/geopolitical shock is a deterministic conditional perturbation to OOT records. Results are model sensitivities, not forecasts, probability-weighted scenarios, capital requirements, or causal econometric estimates. The optional binomial GLM is descriptive.

## Remediation decision

Validation-cohort logistic recalibration is used as the demonstration remediation. It is then assessed on untouched OOT rows. The final recommendation is conditional on the generated metrics and caveats, not on a preselected pass outcome. See the run report and evidence CSVs.
