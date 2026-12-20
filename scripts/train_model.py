"""Train, compare, tune, calibrate, and save the HotelSigns cancellation model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.training import (
    DEFAULT_DATA_PATH,
    DEFAULT_MODEL_PATH,
    DEFAULT_REPORT_PATH,
    train_and_evaluate,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    args = parser.parse_args()

    result = train_and_evaluate(args.data, args.model, args.report)
    print(json.dumps({
        "cleaned_rows": result["dataset"]["rows_after_cleaning"],
        "selected_baseline": result["selection"]["selected_baseline"],
        "selected_candidate": result["selection"]["selected_candidate"],
        "tuned_parameters": result["selection"]["tuned_parameters"],
        "test_metrics": result["test_metrics"],
        "model_path": str(args.model),
        "report_path": str(args.report),
    }, indent=2))


if __name__ == "__main__":
    main()
