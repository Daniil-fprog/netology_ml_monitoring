"""Проверить дрейф и качество сохранённой модели на изменённых данных."""

import argparse
import json
from pathlib import Path

import pandas as pd
from catboost import CatBoostClassifier
from evidently import Dataset, DataDefinition, Report
from evidently.presets import DataDriftPreset
from sklearn.metrics import f1_score

from credit_data import FEATURES, NUMERIC, SEED, load_splits


def audit(frame, predictions):
    # Сопоставляем прогнозы с фактическими метками и считаем метрики по группам.
    observed = frame.assign(prediction=predictions)

    groups = {}
    for sex, rows in observed.groupby("sex"):
        good = rows.target.eq("good")
        selected = rows.prediction.eq("good")

        groups[sex] = {
            "n": len(rows),
            "n_good": int(good.sum()),
            "favorable_rate": float(
                selected.mean()
            ),  # Доля прогнозов good во всей группе.
            # Доля верных прогнозов good среди строк с фактической меткой good.
            "tpr_good": float(selected[good].mean()) if good.any() else None,
        }

    # Разрывы считаем как показатель группы female минус показатель группы male.
    a, b = groups["female"], groups["male"]

    return {
        "groups": groups,
        "dp_gap_female_minus_male": a["favorable_rate"] - b["favorable_rate"],
        "equal_opportunity_gap_female_minus_male": (
            a["tpr_good"] - b["tpr_good"]
            if a["tpr_good"] is not None and b["tpr_good"] is not None
            else None
        ),
    }


def run(data_path, output, model_path):
    print(f"Читаю данные из {data_path}", flush=True)

    train, reference, current = load_splits(data_path)
    print(
        f"Эталон: {len(reference)} записей. Контроль: {len(current)} записей.",
        flush=True,
    )

    # Загружаем одну и ту же обученную модель для сравнения всех сценариев.
    print(f"Загружаю обученную модель из {model_path}", flush=True)
    model = CatBoostClassifier()
    model.load_model(str(model_path))

    # Оставляем все строки good и 15 случайных строк bad. Исходные метки сохраняются.
    prior = pd.concat(
        [
            current[current.target.eq("bad")].sample(n=15, random_state=SEED),
            current[current.target.eq("good")],
        ]
    )

    # В контроле исходные данные. В остальных окнах меняем возраст, доли классов или оба фактора.
    scenarios = {
        "reference": reference,
        "control": current,
        "age_shift": current.assign(age=current.age + 5),
        "class_shift": prior,
        "combined": prior.assign(age=prior.age + 5),
    }

    scenario_labels = {
        "reference": "эталон",
        "control": "контроль без сдвига",
        "age_shift": "возраст +5 лет",
        "class_shift": "изменение долей классов",
        "combined": "оба сдвига",
    }

    output.mkdir(parents=True, exist_ok=True)
    results = {"seed": SEED, "train_size": len(train), "scenarios": {}}

    # Evidently сравнивает признаки модели и фактическую метку с одним эталоном.
    monitored = FEATURES + ["target"]

    definition = DataDefinition(
        numerical_columns=NUMERIC,
        categorical_columns=[c for c in monitored if c not in NUMERIC],
    )

    ref = Dataset.from_pandas(reference[monitored], data_definition=definition)

    # Для каждого окна считаем F1 по классу bad и показатели fairness для прогноза good.
    for name, frame in scenarios.items():
        print(f"\n[{name}] {scenario_labels[name]}", flush=True)

        predictions = model.predict(frame[FEATURES]).ravel()

        item = {
            "n": len(frame),
            "mean_age": float(frame.age.mean()),
            "bad_rate": float(frame.target.eq("bad").mean()),
            "f1_bad": float(f1_score(frame.target, predictions, pos_label="bad")),
            "fairness": audit(frame, predictions),
        }

        print(
            f"  Записей: {item['n']}. Средний возраст: {item['mean_age']:.2f}. "
            f"Доля bad: {item['bad_rate']:.2%}. F1 bad={item['f1_bad']:.3f}.",
            flush=True,
        )

        # Эталон используется для сравнения. Отчёт о дрейфе создаём для остальных окон.
        if name != "reference":
            print("  Evidently сравнивает распределения с эталоном...", flush=True)

            report = Report(
                [
                    # Для возраста применяем критерий Колмогорова–Смирнова, для меток — χ².
                    # Для этих двух столбцов сигналом дрейфа служит p-value ниже 0,05.
                    DataDriftPreset(
                        per_column_method={"age": "ks", "target": "chisquare"},
                        per_column_threshold={"age": 0.05, "target": 0.05},
                        include_tests=False,
                    )
                ]
            ).run(
                current_data=Dataset.from_pandas(
                    frame[monitored], data_definition=definition
                ),
                reference_data=ref,
            )

            report_path = output / f"drift_{name}.html"
            report.save_html(str(report_path))

            item["drift"] = report.dict()["metrics"]

            for metric in item["drift"]:
                config = metric["config"]
                column = config.get("column")

                if column in {"age", "target"}:
                    p_value = metric["value"]

                    decision = (
                        "дрейф обнаружен"
                        if p_value < config["threshold"]
                        else "дрейф не обнаружен"
                    )

                    print(f"  {column}: p-value={p_value:.3g}, {decision}.", flush=True)

            print(f"  HTML-отчёт: {report_path}", flush=True)

        results["scenarios"][name] = item

    # Экспортёр Prometheus прочитает F1 и размер выбранного окна из этого файла.
    results_path = output / "results.json"
    results_path.write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )

    print(
        f"\nF1 bad: контроль={results['scenarios']['control']['f1_bad']:.3f}, "
        f"оба сдвига={results['scenarios']['combined']['f1_bad']:.3f}."
    )

    print(f"Метрики качества, fairness и дрейфа: {results_path}")


if __name__ == "__main__":
    # Пути к входным данным и папке результатов можно переопределить при запуске.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/german.data"))
    parser.add_argument("--output", type=Path, default=Path("reports"))
    parser.add_argument("--model", type=Path, default=Path("data/catboost.cbm"))
    args = parser.parse_args()

    if not args.model.is_file():
        parser.error(
            f"Модель {args.model} не найдена. Сначала запустите python train_model.py."
        )

    # Загружаем датасет (args.data) и обученную модель (args.model).
    # Имитируем дрейф, считаем F1 и метрики по группам, проверяем сдвиги в Evidently.
    # Метрики и HTML-отчёты сохраняем в папку args.output.
    run(args.data, args.output, args.model)
