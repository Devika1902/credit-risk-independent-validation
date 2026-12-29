# Executive Risk Committee | Credit model validation

## 1. Decision
**REJECT / RESTRICT PENDING REMEDIATION** for synthetic demonstration only. OOT AUC 0.650; observed default 3.91%; mean PD 3.23%.

## 2. Exposure and model performance
Synthetic EAD €500,000,000. OOT predicted ECL proxy €1,236,073; realised proxy €1,429,735; gap €193,663. These are not accounting ECL.

## 3. Portfolio split and model challenge
Development through 2022; validation 2023; OOT 2024–2025. Reference: Logistic Regression. Challengers: Random Forest and optional XGBoost. See report model table.

## 4. Hidden weakness experiments
Detected 12/12 designed failure scenarios; 0.0% seeded negative-control FPR. No operational performance inference.

## 5. Material segment and stress signals
Largest OOT segment underprediction: SME, 0.94%. Macro stress results are conditional model sensitivities, not forecasts.

## 6. Remediation and revalidation
Validation-sample logistic recalibration; OOT Brier 0.0371 → 0.0370. Final use decision remains conditional; residual risk and conditions in report.

## 7. Governance and regulatory boundaries
Selected Basel / CRR / EBA IRB references are distinct from IFRS 9 accounting impairment. Full traceability matrix included.

## 8. Required action
No real-world use. For real model evidence, require representative data, full implementation parity, documented thresholds, independent approval and formal findings closure.
