"""Expose the latest labeled evaluation window to Prometheus."""

import argparse
import json
import math
from pathlib import Path
from time import sleep

from prometheus_client import Gauge, start_http_server


def main():
    parser = argparse.ArgumentParser(description=__doc__)

    # Выбираем сценарий мониторинга, файл результатов и адрес HTTP-сервера.
    parser.add_argument(
        "--scenario",
        default="combined",
        choices=["reference", "control", "age_shift", "class_shift", "combined"],
    )
    parser.add_argument("--results", type=Path, default=Path("reports/results.json"))
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--host", default="127.0.0.1")
    args = parser.parse_args()

    # monitor.py уже рассчитал метрики. Экспортёр читает JSON один раз при запуске.
    scenario = json.loads(args.results.read_text(encoding="utf-8"))["scenarios"][
        args.scenario
    ]
    f1 = scenario["f1_bad"]

    # Проверяем, что F1 — конечное число от 0 до 1.
    if not math.isfinite(f1) or not 0 <= f1 <= 1:
        raise ValueError("Expected a finite F1 in [0, 1]")

    # По меткам Prometheus различает временные ряды для моделей и сценариев.
    labels = {"model": "catboost", "scenario": args.scenario}

    # Gauge хранит текущее значение. Публикуем F1 для кредитного класса bad.
    Gauge("ml_model_f1", "Binary F1 for the bad credit class", labels.keys()).labels(
        **labels
    ).set(f1)

    # Отдельная метрика показывает размер размеченной выборки для расчёта F1.
    Gauge(
        "ml_model_labeled_rows", "Number of labeled rows used for F1", labels.keys()
    ).labels(**labels).set(scenario["n"])

    # Запускаем HTTP-сервер. Prometheus сам забирает значения с /metrics.
    start_http_server(args.port, addr=args.host)

    print(
        f"Serving {args.scenario} at http://{args.host}:{args.port}/metrics", flush=True
    )

    # Оставляем процесс работать, чтобы /metrics отвечал до остановки через Ctrl+C.
    try:
        while True:
            sleep(1)
    except KeyboardInterrupt:
        pass


# При прямом запуске файла условие выполняется и вызывается main().
# main() читает параметры запуска, берёт F1 и число записей выбранного сценария
# из JSON и запускает HTTP-сервер, который отдаёт эти метрики на /metrics.
# При импорте exporter условие не выполняется и сервер не запускается.
if __name__ == "__main__":
    main()
