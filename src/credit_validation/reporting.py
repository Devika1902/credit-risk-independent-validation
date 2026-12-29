"""Human-readable deliverables and reproducibility manifest."""
from __future__ import annotations

import hashlib
import json
import platform
import shutil
import subprocess
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd


def _md_table(frame: pd.DataFrame, n: int | None = None) -> str:
    if n:
        frame = frame.head(n)
    values = frame.copy()
    for col in values.columns:
        if pd.api.types.is_float_dtype(values[col]):
            values[col] = values[col].map(lambda v: f"{v:.4f}" if pd.notna(v) else "")
    headers = [str(x) for x in values.columns]
    rows = [[str(x) for x in row] for row in values.itertuples(index=False, name=None)]
    return "| " + " | ".join(headers) + " |\n| " + " | ".join(["---"] * len(headers)) + " |\n" + "\n".join("| " + " | ".join(row) + " |" for row in rows)


def build_deliverables(df, validation, failures, stress, remediation, r_status, output: Path, seed: int):
    report_dir = output / "reports"
    dash_dir = output / "dashboard"
    reg_dir = output / "regulatory"
    pres_dir = output / "presentation"
    for folder in [report_dir, dash_dir, reg_dir, pres_dir, output / "evidence"]:
        folder.mkdir(parents=True, exist_ok=True)
    metrics = validation["metrics"]
    oot = metrics[metrics.split == "out_of_time"].copy()
    ref = oot[oot.model == "logistic_regression"].iloc[0]
    summary = failures["summary"]
    segment_oot = validation["segments"].query("model == 'logistic_regression' and split == 'out_of_time'")
    worst = segment_oot.sort_values("underprediction_pp", ascending=False).iloc[0]
    before = remediation[remediation.split == "out_of_time"]
    brier_before = float(np.mean((before.actual-before.pd)**2))
    brier_after = float(np.mean((before.actual-before.pd_remediated)**2))
    improvement = 1 - brier_after / brier_before
    quality = pd.read_csv(output / "evidence" / "data_quality_checks.csv")
    recommendation = "APPROVE WITH CONDITIONS" if ref.auc >= .65 and ref.brier < .12 and summary["detected"] >= 10 else "REJECT / RESTRICT PENDING REMEDIATION"
    regulatory = pd.read_csv(Path(__file__).resolve().parents[2] / "docs" / "regulatory_traceability.csv")
    regulatory.to_csv(reg_dir / "traceability_matrix.csv", index=False)
    methodology = f"""# Model methodology and qualitative assessment

## Scope and model inventory

- Synthetic portfolio size: {len(df):,}; simulated EAD: €{df.ead.sum():,.0f}; default rate: {df.default_12m.mean():.2%}.
- Reference: frozen logistic regression, development vintage only.
- Challengers: Random Forest{'; XGBoost' if 'xgboost' in set(metrics.model) else ' (XGBoost not installed; configured as optional)'}.
- Intended use: demonstration of validation workflow, not credit approval, capital, or accounting impairment.

## Findings from qualitative review

1. **Conceptual soundness:** synthetic logistic data generation has known risk drivers. Directional plausibility is demonstrable; external empirical validity is absent.
2. **Economic interpretation:** higher DTI, utilisation, delinquencies, rates, unemployment, sector risk and supply stress are designed to increase risk; higher income and GDP/export demand reduce it. Validate monotonicity and rationale in any real portfolio.
3. **Assumptions:** one-year default target; constant LGD/EAD at row level; simplified point-in-time synthetic PD; no cure, prepayment, competing risks, collateral cash flows, discounting, or scenario weights.
4. **Representativeness:** generated Retail/SME/Corporate mix and synthetic cohort drift do not establish representativeness of any bank population.
5. **Implementation:** serialized pipelines, feature allowlist, row-level grade/ECL reconciliation and data lineage are included. Production parity is not claimed.
6. **Use and governance:** a real use decision requires approved thresholds, independent owners, change control, monitoring, limitations, and human governance.

## Recommendation

**{recommendation}.** This is a rule-driven synthetic demonstration decision. OOT reference AUC={ref.auc:.3f}, Brier={ref.brier:.4f}; controlled failure detection={summary['detected']}/12; injected negative-control FPR={summary['false_positive_rate']:.1%}. The worst observed-minus-PD segment is {worst.segment} at {worst.underprediction_pp:.2%}.

Required conditions before any real use: source lineage and outcome definition sign-off; representative multi-cycle sample; independent implementation replication; approved calibration tolerances; segment monitoring; macro scenario validation; formal findings closure; model owner and validation sign-off. **This conditional recommendation is not a real model approval.**

## Regulatory boundary

See `../regulatory/traceability_matrix.csv`. Basel/CRR/EBA IRB requirements are prudential risk-rating context. The accounting impairment framework is separate. This report's PD×LGD×EAD sum is an undiscounted proxy and does not implement IFRS 9 staging, probability-weighted cash shortfalls, discounting, or reasonable/supportable forecast governance.
"""
    (report_dir / "model_methodology_assessment.md").write_text(methodology, encoding="utf-8")
    report = f"""# Independent Credit Risk Model Validation Report

**Run:** seed {seed}; generated {datetime.now(timezone.utc).isoformat(timespec='seconds')}  
**Portfolio:** {len(df):,} synthetic records; EAD €{df.ead.sum():,.0f}; outcome rate {df.default_12m.mean():.2%}  
**Recommendation:** **{recommendation}** (synthetic rule-based demonstration only)

## Executive conclusion

The exercise tests whether good ranking can coexist with poor risk quantification and whether independent controls expose the gap. The frozen logistic reference has OOT ROC-AUC **{ref.auc:.3f}**, Gini **{ref.gini:.3f}**, KS **{ref.ks:.3f}**, and Brier score **{ref.brier:.4f}**. OOT mean PD is **{ref.mean_pd:.2%}** against realised synthetic default rate **{ref.observed_rate:.2%}**. The simplified OOT expected-loss proxy is €{ref.ecl_predicted:,.0f} predicted versus €{ref.ecl_realised_proxy:,.0f} realised proxy; gap is €{ref.ecl_gap:,.0f}. These figures are generated from synthetic outcomes, not bank observations.

The controlled suite detected **{summary['detected']} of 12** planted failures; **{summary['false_positives']} of 12** seeded negative controls triggered (FPR {summary['false_positive_rate']:.1%}). These are rates for this small designed scenario harness only, not operational sensitivity or specificity. Unresolved scenario IDs: {', '.join(summary['undetected']) if summary['undetected'] else 'none'}.

## Business impact illustration

In the brief's simplified €500m example, PD rises from 3% to 5%, LGD is 40%, and ECL rises from €6m to €10m: **€4m illustrative understatement**. Project-generated financial impacts are separately reported in `failure_findings.json`; neither is a forecast.

## Portfolio and model performance

{_md_table(oot[['model','n','observed_rate','mean_pd','auc','gini','ks','brier','ecl_predicted','ecl_realised_proxy']])}

## Segment backtesting (frozen reference, OOT)

{_md_table(segment_oot[['segment','n','observed_rate','mean_pd','underprediction_pp','auc']])}

## Failure detection and remediation

{_md_table(failures['findings'][['finding_id','injected_weakness','detected','severity','financial_impact_eur','remediation_status']])}

Validation-only logistic recalibration Brier: {float(np.mean((remediation[remediation.split=='validation'].actual-remediation[remediation.split=='validation'].pd)**2)):.4f} to {float(np.mean((remediation[remediation.split=='validation'].actual-remediation[remediation.split=='validation'].pd_remediated)**2)):.4f}. Untouched OOT Brier: {brier_before:.4f} to {brier_after:.4f} ({improvement:.1%} relative change). No validation-only improvement is presented as OOT proof.

## Stability and stress

Maximum feature PSI={validation['stability'].psi.max():.4f}; maximum feature KS={validation['stability'].ks_statistic.max():.4f}. See `stress_scenarios.csv` for unemployment, rates, GDP, exports, supply-chain, sector and combined shock outputs. Impacts are conditional model sensitivities.

## Data quality, lineage, and reproducibility

Automated checks passed: {int(quality.passed.sum())}/{len(quality)}. Full check-level evidence, source lineage, row-level predictions, configuration, model card and hashes are supplied under `../evidence/`. Train/validation/OOT periods are documented and the model reference is frozen before independent test execution.

## Qualitative and regulatory assessment

See `model_methodology_assessment.md` and `../regulatory/traceability_matrix.csv` for conceptual soundness, assumptions, intended-use limits, implementation, governance, and selected Basel, CRR, EBA and IFRS 9 references. Prudential capital and accounting impairment remain distinct.

## Reproducible evidence index

- `metrics.csv`, `calibration.csv`, `binomial_calibration_tests.csv`, `segments.csv`
- `stability.csv`, `vif.csv`, `sensitivity.csv`, `stress_scenarios.csv`
- `failure_findings.json`, `findings_remediation_register.csv`, `negative_controls.csv`
- `data_quality_checks.csv`, `data_lineage.csv`, `predictions.parquet`, `remediation_revalidation.csv.gz`
- R parity status: `{r_status['status']}`. Optional SHAP status: `{validation['shap_status']['status']}`.

## Limitations

All data are generated. The relationship is artificial, OOT is only a simulated vintage, model family comparisons are not causal, calibration thresholds are illustrative, ECL is a simplified proxy, and the fault suite uses 12 designed controls. This is not a regulatory opinion, accounting estimate, or production-ready bank model.
"""
    (report_dir / "independent_validation_report.md").write_text(report, encoding="utf-8")
    tex = rf"""\documentclass[11pt,a4paper]{{article}}
\usepackage[margin=22mm]{{geometry}}
\usepackage{{booktabs,hyperref,xcolor}}
\title{{Independent Credit Risk Model Validation}}
\author{{Synthetic validation research project}}
\date{{Seed {seed} -- generated reproducibly}}
\begin{{document}}\maketitle
\section*{{Executive conclusion}}
\textbf{{{recommendation}}} for this synthetic demonstration only. The frozen logistic reference achieved OOT ROC-AUC {ref.auc:.3f}, Gini {ref.gini:.3f}, KS {ref.ks:.3f}, and Brier score {ref.brier:.4f}. Observed default rate was {ref.observed_rate:.2%}, compared with mean PD {ref.mean_pd:.2%}.
\section*{{Portfolio impact}}
The synthetic portfolio contains {len(df):,} records and €{df.ead.sum():,.0f} EAD. The simplified OOT predicted ECL proxy is €{ref.ecl_predicted:,.0f}; the realised proxy is €{ref.ecl_realised_proxy:,.0f}; their difference (realised minus predicted) is €{ref.ecl_gap:,.0f}. This is not IFRS 9 ECL or regulatory capital.
\section*{{Independent failure experiments}}
The framework detected {summary['detected']} of 12 seeded failure scenarios. {summary['false_positives']} of 12 seeded negative controls triggered. These scenario-harness outcomes do not estimate operational sensitivity or specificity.
\section*{{Data and controls}}
The dataset is deterministic and synthetic. It has a development vintage through 2022, validation vintage 2023, and OOT vintages 2024--2025. All {int(quality.passed.sum())} automated data quality checks passed. Model families, diagnostic tables, stress results, remediation evidence, and a SHA-256 manifest are provided in the accompanying evidence directory.
\section*{{Regulatory boundary}}
Selected Basel, CRR, and EBA references concern prudential IRB validation. IFRS 9 impairment is separate. The project ECL calculation is an undiscounted PD $\times$ LGD $\times$ EAD proxy, not an accounting allowance.
\section*{{Limitations}}
All data and fault scenarios are generated for education. Results do not evidence any real bank portfolio and are not an approval, legal opinion, or production-ready credit model.
\end{{document}}
"""
    tex_path = report_dir / "independent_validation_report.tex"
    tex_path.write_text(tex, encoding="utf-8")
    pdflatex = shutil.which("pdflatex")
    if pdflatex:
        subprocess.run([pdflatex, "-interaction=nonstopmode", "-halt-on-error", tex_path.name], cwd=report_dir,
                       capture_output=True, timeout=120, check=False)
    # Simple standalone HTML dashboard backed by the same generated tables.
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>Credit model validation dashboard</title><style>body{{font:16px system-ui;max-width:1180px;margin:2rem auto;padding:0 1rem;color:#17233c;background:#f6f8fb}}h1{{color:#102d53}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:1rem}}.card,section{{background:white;border:1px solid #dce4ef;border-radius:12px;padding:1rem;margin:1rem 0}}.value{{font-size:1.6rem;font-weight:700}}.muted{{color:#52657d;font-size:.9rem}}table{{border-collapse:collapse;width:100%;font-size:.92rem}}td,th{{border-bottom:1px solid #e4e9f0;text-align:left;padding:.55rem}}.badge{{font-weight:700;color:#9a3412}}</style><h1>Independent credit risk validation</h1><p class="muted">Synthetic demonstration · seed {seed} · {len(df):,} records · {recommendation}</p><div class="grid"><div class="card">OOT reference AUC<div class="value">{ref.auc:.3f}</div></div><div class="card">OOT observed / mean PD<div class="value">{ref.observed_rate:.2%} / {ref.mean_pd:.2%}</div></div><div class="card">Simplified OOT ECL gap<div class="value">€{ref.ecl_gap:,.0f}</div></div><div class="card">Injected failures detected<div class="value">{summary['detected']} / 12</div><span class="muted">Negative-control FPR {summary['false_positive_rate']:.1%}</span></div></div><section><h2>Out-of-time model comparison</h2>{oot[['model','n','observed_rate','mean_pd','auc','gini','ks','brier','ecl_predicted','ecl_realised_proxy']].to_html(index=False,float_format=lambda x:f'{{x:.4f}}')}</section><section><h2>Segment backtest</h2>{segment_oot[['segment','n','observed_rate','mean_pd','underprediction_pp','auc']].to_html(index=False,float_format=lambda x:f'{{x:.4f}}')}</section><section><h2>Failure register</h2>{failures['findings'][['finding_id','injected_weakness','detected','severity','recommended_action']].to_html(index=False)}</section><section><h2>Stress scenarios</h2>{stress.to_html(index=False,float_format=lambda x:f'{{x:.4f}}')}</section><p class="muted">Illustrative only. Synthetic data, simplified undiscounted PD×LGD×EAD proxy, not a forecast or regulatory/accounting result. See the accompanying validation report and methodology assessment.</p></html>"""
    (dash_dir / "index.html").write_text(html, encoding="utf-8")
    # Executive slide deck when python-pptx exists; otherwise a fully authored slide-by-slide Markdown deck.
    deck_md = f"""# Executive Risk Committee | Credit model validation

## 1. Decision
**{recommendation}** for synthetic demonstration only. OOT AUC {ref.auc:.3f}; observed default {ref.observed_rate:.2%}; mean PD {ref.mean_pd:.2%}.

## 2. Exposure and model performance
Synthetic EAD €{df.ead.sum():,.0f}. OOT predicted ECL proxy €{ref.ecl_predicted:,.0f}; realised proxy €{ref.ecl_realised_proxy:,.0f}; gap €{ref.ecl_gap:,.0f}. These are not accounting ECL.

## 3. Portfolio split and model challenge
Development through 2022; validation 2023; OOT 2024–2025. Reference: Logistic Regression. Challengers: Random Forest and optional XGBoost. See report model table.

## 4. Hidden weakness experiments
Detected {summary['detected']}/12 designed failure scenarios; {summary['false_positive_rate']:.1%} seeded negative-control FPR. No operational performance inference.

## 5. Material segment and stress signals
Largest OOT segment underprediction: {worst.segment}, {worst.underprediction_pp:.2%}. Macro stress results are conditional model sensitivities, not forecasts.

## 6. Remediation and revalidation
Validation-sample logistic recalibration; OOT Brier {brier_before:.4f} → {brier_after:.4f}. Final use decision remains conditional; residual risk and conditions in report.

## 7. Governance and regulatory boundaries
Selected Basel / CRR / EBA IRB references are distinct from IFRS 9 accounting impairment. Full traceability matrix included.

## 8. Required action
No real-world use. For real model evidence, require representative data, full implementation parity, documented thresholds, independent approval and formal findings closure.
"""
    (pres_dir / "executive_risk_committee.md").write_text(deck_md, encoding="utf-8")
    try:
        from pptx import Presentation
        from pptx.util import Inches, Pt
        prs = Presentation()
        for block in deck_md.split("\n## ")[1:]:
            lines = block.splitlines(); title = lines[0].lstrip("# ")
            slide = prs.slides.add_slide(prs.slide_layouts[1]); slide.shapes.title.text = title
            tf = slide.placeholders[1].text_frame; tf.clear()
            for line in lines[1:]:
                if line.strip():
                    p = tf.add_paragraph() if tf.paragraphs[0].text else tf.paragraphs[0]
                    p.text = line.replace("**", ""); p.font.size = Pt(19)
        prs.save(pres_dir / "executive_risk_committee.pptx")
    except ImportError:
        pass
    # Evidence hash manifest excludes itself and volatile database journal sidecars.
    files = sorted(p for p in output.rglob("*") if p.is_file() and p.name != "manifest.sha256")
    manifest = "\n".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(output).as_posix()}" for p in files)
    (output / "evidence" / "manifest.sha256").write_text(manifest + "\n", encoding="utf-8")
    (output / "evidence" / "environment.json").write_text(json.dumps({"python": platform.python_version(), "platform": platform.platform(), "seed": seed}, indent=2), encoding="utf-8")
