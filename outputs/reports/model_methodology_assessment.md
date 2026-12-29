# Model methodology and qualitative assessment

## Scope and model inventory

- Synthetic portfolio size: 120,000; simulated EAD: €500,000,000; default rate: 3.16%.
- Reference: frozen logistic regression, development vintage only.
- Challengers: Random Forest (XGBoost not installed; configured as optional).
- Intended use: demonstration of validation workflow, not credit approval, capital, or accounting impairment.

## Findings from qualitative review

1. **Conceptual soundness:** synthetic logistic data generation has known risk drivers. Directional plausibility is demonstrable; external empirical validity is absent.
2. **Economic interpretation:** higher DTI, utilisation, delinquencies, rates, unemployment, sector risk and supply stress are designed to increase risk; higher income and GDP/export demand reduce it. Validate monotonicity and rationale in any real portfolio.
3. **Assumptions:** one-year default target; constant LGD/EAD at row level; simplified point-in-time synthetic PD; no cure, prepayment, competing risks, collateral cash flows, discounting, or scenario weights.
4. **Representativeness:** generated Retail/SME/Corporate mix and synthetic cohort drift do not establish representativeness of any bank population.
5. **Implementation:** serialized pipelines, feature allowlist, row-level grade/ECL reconciliation and data lineage are included. Production parity is not claimed.
6. **Use and governance:** a real use decision requires approved thresholds, independent owners, change control, monitoring, limitations, and human governance.

## Recommendation

**REJECT / RESTRICT PENDING REMEDIATION.** This is a rule-driven synthetic demonstration decision. OOT reference AUC=0.650, Brier=0.0371; controlled failure detection=12/12; injected negative-control FPR=0.0%. The worst observed-minus-PD segment is SME at 0.94%.

Required conditions before any real use: source lineage and outcome definition sign-off; representative multi-cycle sample; independent implementation replication; approved calibration tolerances; segment monitoring; macro scenario validation; formal findings closure; model owner and validation sign-off. **This conditional recommendation is not a real model approval.**

## Regulatory boundary

See `../regulatory/traceability_matrix.csv`. Basel/CRR/EBA IRB requirements are prudential risk-rating context. The accounting impairment framework is separate. This report's PD×LGD×EAD sum is an undiscounted proxy and does not implement IFRS 9 staging, probability-weighted cash shortfalls, discounting, or reasonable/supportable forecast governance.
