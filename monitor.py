"""Reproduce the German Credit monitoring experiment."""

import argparse
import json
from pathlib import Path

import pandas as pd
from catboost import CatBoostClassifier
from evidently import Dataset, DataDefinition, Report
from evidently.presets import DataDriftPreset
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split


SEED = 42
NUMERIC = ["duration", "amount", "installment_rate", "residence", "age", "credits", "dependents"]
COLUMNS = [
    "checking", "duration", "history", "purpose", "amount", "savings", "employment",
    "installment_rate", "personal_status", "debtors", "residence", "property", "age",
    "other_plans", "housing", "credits", "job", "dependents", "telephone",
    "foreign_worker", "target",
]
SEX = {"A91": "male", "A92": "female", "A93": "male", "A94": "male", "A95": "female"}


def audit(frame, predictions):
    observed = frame.assign(prediction=predictions)
    groups = {}
    for sex, rows in observed.groupby("sex"):
        good = rows.target.eq("good")
        selected = rows.prediction.eq("good")
        groups[sex] = {
            "n": len(rows),
            "n_good": int(good.sum()),
            "favorable_rate": float(selected.mean()),
            "tpr_good": float(selected[good].mean()) if good.any() else None,
        }
    a, b = groups["female"], groups["male"]
    return {
        "groups": groups,
        "dp_gap_female_minus_male": a["favorable_rate"] - b["favorable_rate"],
        "equal_opportunity_gap_female_minus_male": (
            a["tpr_good"] - b["tpr_good"]
            if a["tpr_good"] is not None and b["tpr_good"] is not None else None
        ),
    }


def run(data_path, output):
    data = pd.read_csv(data_path, sep=r"\s+", names=COLUMNS)
    data["sex"] = data.personal_status.map(SEX)
    data["target"] = data.target.map({1: "good", 2: "bad"})
    if data.shape != (1000, 22) or data.isna().any().any():
        raise ValueError("Expected the complete original UCI German Credit dataset")
    train, holdout = train_test_split(
        data, test_size=0.4, stratify=data.target, random_state=SEED
    )
    reference, current = train_test_split(
        holdout, test_size=0.5, stratify=holdout.target, random_state=SEED
    )
    features = [c for c in COLUMNS if c not in {"personal_status", "target"}]
    model = CatBoostClassifier(
        iterations=300, depth=5, learning_rate=0.05, random_seed=SEED,
        thread_count=1, verbose=False, allow_writing_files=False,
        cat_features=[c for c in features if c not in NUMERIC],
    )
    model.fit(train[features], train.target)

    # Keep labels intact and change their proportions by sampling without replacement.
    prior = pd.concat([
        current[current.target.eq("bad")].sample(n=15, random_state=SEED),
        current[current.target.eq("good")],
    ])
    scenarios = {
        "reference": reference,
        "control": current,
        "age_shift": current.assign(age=current.age + 5),
        "class_shift": prior,
        "combined": prior.assign(age=prior.age + 5),
    }
    output.mkdir(parents=True, exist_ok=True)
    results = {"seed": SEED, "train_size": len(train), "scenarios": {}}
    monitored = features + ["target"]
    definition = DataDefinition(
        numerical_columns=NUMERIC,
        categorical_columns=[c for c in monitored if c not in NUMERIC],
    )
    ref = Dataset.from_pandas(reference[monitored], data_definition=definition)
    for name, frame in scenarios.items():
        predictions = model.predict(frame[features]).ravel()
        item = {
            "n": len(frame),
            "mean_age": float(frame.age.mean()),
            "bad_rate": float(frame.target.eq("bad").mean()),
            "f1_bad": float(f1_score(frame.target, predictions, pos_label="bad")),
            "fairness": audit(frame, predictions),
        }
        if name != "reference":
            report = Report([DataDriftPreset(
                per_column_method={"age": "ks", "target": "chisquare"},
                per_column_threshold={"age": 0.05, "target": 0.05},
                include_tests=False,
            )]).run(
                current_data=Dataset.from_pandas(frame[monitored], data_definition=definition),
                reference_data=ref,
            )
            report.save_html(str(output / f"drift_{name}.html"))
            item["drift"] = report.dict()["metrics"]
        results["scenarios"][name] = item
    (output / "results.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/german.data"))
    parser.add_argument("--output", type=Path, default=Path("reports"))
    args = parser.parse_args()
    run(args.data, args.output)
