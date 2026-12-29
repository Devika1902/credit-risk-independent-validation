"""Command line orchestration for a full synthetic validation run."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from .data import make_portfolio, write_data_artifacts
from .models import train_models, calibration_remediation
from .validation import run_validation, run_r_replication
from .failures import run_failure_experiments
from .stress import run_stress
from .reporting import build_deliverables


def run(seed: int, rows: int, output: Path) -> None:
    started = time.perf_counter()
    output.mkdir(parents=True, exist_ok=True)
    (output / "evidence").mkdir(exist_ok=True)
    print(f"Generating {rows:,} deterministic synthetic loans...")
    df = make_portfolio(rows, seed)
    data = write_data_artifacts(df, output, seed)
    print(f"Data quality checks: {int(data['quality_checks'].passed.sum())}/{len(data['quality_checks'])} passed")
    trained = train_models(df, output, seed)
    print(f"Trained models: {', '.join(trained['models'])}")
    validation = run_validation(df, trained["predictions"], trained["models"], output, seed)
    print("Independent statistical validation complete.")
    remediation = calibration_remediation(trained["predictions"], output)
    failures = run_failure_experiments(df, trained["predictions"], validation, output, seed)
    stress = run_stress(df, trained["models"]["logistic_regression"], output)
    r_status = run_r_replication(output)
    build_deliverables(df, validation, failures, stress, remediation, r_status, output, seed)
    try:
        import mlflow
        mlflow.set_tracking_uri((output / "mlruns").resolve().as_uri())
        with mlflow.start_run(run_name="synthetic-credit-independent-validation"):
            mlflow.log_params({"seed": seed, "rows": rows, "models": ",".join(trained["models"])})
            mlflow.log_metrics({"reference_oot_auc": float(validation["metrics"].query("model == 'logistic_regression' and split == 'out_of_time'").auc.iloc[0]),
                                "failure_detection_rate": failures["summary"]["detection_rate"],
                                "false_positive_rate": failures["summary"]["false_positive_rate"]})
            mlflow.log_artifacts(str(output / "evidence"), artifact_path="evidence")
        (output / "evidence" / "mlflow_status.json").write_text(json.dumps({"status": "executed", "tracking_uri": mlflow.get_tracking_uri()}, indent=2), encoding="utf-8")
    except ImportError:
        (output / "evidence" / "mlflow_status.json").write_text(json.dumps({"status": "skipped", "reason": "optional mlflow package not installed"}, indent=2), encoding="utf-8")
    print(f"Done in {time.perf_counter()-started:.1f}s. Deliverables: {output.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent synthetic credit model validation")
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run", help="generate data, train, validate, stress, and report")
    run_parser.add_argument("--seed", type=int, default=20261229)
    run_parser.add_argument("--rows", type=int, default=120_000)
    run_parser.add_argument("--output", type=Path, default=Path("outputs"))
    args = parser.parse_args()
    if args.command == "run":
        run(args.seed, args.rows, args.output)


if __name__ == "__main__":
    main()
