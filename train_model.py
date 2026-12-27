"""Обучить CatBoost и измерить качество на контрольной выборке без дрейфа."""

import argparse
import json
from pathlib import Path

from catboost import CatBoostClassifier
from sklearn.metrics import accuracy_score, f1_score

from credit_data import FEATURES, NUMERIC, SEED, load_splits


def train_model(data_path, model_path, metrics_path):
    train, _, control = load_splits(data_path)

    model = CatBoostClassifier(
        iterations=300,
        depth=5,
        learning_rate=0.05,
        random_seed=SEED,
        thread_count=1,
        verbose=False,
        allow_writing_files=False,
        cat_features=[column for column in FEATURES if column not in NUMERIC],
    )
    model.fit(train[FEATURES], train.target)

    # Accuracy — доля правильных прогнозов. F1 для bad используется в алерте.
    predictions = model.predict(control[FEATURES]).ravel()
    metrics = {
        "scenario": "control",
        "train_size": len(train),
        "n": len(control),
        "accuracy": float(accuracy_score(control.target, predictions)),
        "f1_bad": float(f1_score(control.target, predictions, pos_label="bad")),
    }

    # Сохраняет модель
    model_path.parent.mkdir(parents=True, exist_ok=True)
    model.save_model(str(model_path))

    # Сохраняет метрики
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")

    print(
        f"Контроль: accuracy={metrics['accuracy']:.3f}, F1 bad={metrics['f1_bad']:.3f}"
    )
    print(f"Модель: {model_path}. Метрики: {metrics_path}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)

    # Получает аргументы при запсуке
    parser.add_argument("--data", type=Path, default=Path("data/german.data"))
    parser.add_argument("--model", type=Path, default=Path("data/catboost.cbm"))
    parser.add_argument(
        "--metrics", type=Path, default=Path("reports/baseline_metrics.json")
    )
    args = parser.parse_args()

    # Запускает обучение модели, ее сохранение и сохранение метрик
    train_model(args.data, args.model, args.metrics)
