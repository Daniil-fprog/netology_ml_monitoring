"""Expose the latest labeled evaluation window to Prometheus."""

import argparse
import json
import math
from pathlib import Path
from time import sleep

from prometheus_client import Gauge, start_http_server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", default="combined",
                        choices=["reference", "control", "age_shift", "class_shift", "combined"])
    parser.add_argument("--results", type=Path, default=Path("reports/results.json"))
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()
    scenario = json.loads(args.results.read_text(encoding="utf-8"))["scenarios"][args.scenario]
    f1 = scenario["f1_bad"]
    if not math.isfinite(f1) or not 0 <= f1 <= 1:
        raise ValueError("Expected a finite F1 in [0, 1]")
    labels = {"model": "catboost", "scenario": args.scenario}
    Gauge("ml_model_f1", "Binary F1 for the bad credit class", labels.keys()).labels(**labels).set(f1)
    Gauge("ml_model_labeled_rows", "Number of labeled rows used for F1", labels.keys()).labels(
        **labels
    ).set(scenario["n"])
    start_http_server(args.port, addr=args.host)
    print(f"Serving {args.scenario} at http://{args.host}:{args.port}/metrics", flush=True)
    try:
        while True:
            sleep(1)
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
