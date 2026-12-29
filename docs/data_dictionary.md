# Synthetic portfolio data dictionary

| Field | Meaning | Role | Availability |
|---|---|---|---|
| loan_id | Stable synthetic identifier | Key | Origination |
| origination_date | Simulated loan origination date (2017–2025) | Time | Origination |
| segment | Retail, SME, or Corporate | Segment | Origination |
| annual_income | Annual borrower income, EUR | Feature | Origination |
| debt_to_income | Debt-to-income ratio | Feature | Origination |
| utilisation | Credit utilisation ratio | Feature | Origination |
| delinquencies_12m | Prior 12 month delinquency count | Feature | Origination |
| months_on_book | Tenure months | Feature | Origination |
| loan_to_income | Loan to annual income | Feature | Origination |
| interest_rate | Contract rate, percentage points | Feature | Origination |
| unemployment, gdp_growth, export_demand | Synthetic macro state indicators | Features | Scenario/origination proxy |
| supply_chain_stress | Synthetic disruption index 0–1 | Feature | Scenario/origination proxy |
| sector_risk | Synthetic sector risk tier proxy | Feature | Origination |
| ead | Exposure at default, EUR | ECL input | Origination |
| lgd | Loss given default ratio | ECL input | Origination |
| default_12m | Simulated binary 12-month default outcome | Target | After observation window |
| post_default_flag | Strongly outcome-correlated post-event proxy | Leakage demonstration only; forbidden input | After default/outcome |
| split | Development / validation / out_of_time | Partition | Derived from date |

All fields are synthetic. “Accuracy” checks can verify internal arithmetic and range constraints only; they cannot establish source-system truth.
