"""Подготовка общего набора данных для обучения и мониторинга."""

import pandas as pd
from sklearn.model_selection import train_test_split


SEED = 42

# Числовые колонки
NUMERIC = [
    "duration",
    "amount",
    "installment_rate",
    "residence",
    "age",
    "credits",
    "dependents",
]

# Файл UCI без заголовка. Имена перечислены в порядке полей исходного файла.
COLUMNS = [
    "checking",
    "duration",
    "history",
    "purpose",
    "amount",
    "savings",
    "employment",
    "installment_rate",
    "personal_status",
    "debtors",
    "residence",
    "property",
    "age",
    "other_plans",
    "housing",
    "credits",
    "job",
    "dependents",
    "telephone",
    "foreign_worker",
    "target",
]

# Группы для fairness восстанавливаем из кодов совмещённого поля.
SEX = {"A91": "male", "A92": "female", "A93": "male", "A94": "male", "A95": "female"}

# target — фактическая метка, а personal_status и sex используются для аудита групп.
FEATURES = [column for column in COLUMNS if column not in {"personal_status", "target"}]


def load_splits(data_path):
    """Вернуть 600 строк обучения, 200 строк эталона и 200 строк контроля."""

    data = pd.read_csv(data_path, sep=r"\s+", names=COLUMNS)
    data["sex"] = data.personal_status.map(SEX)
    data["target"] = data.target.map({1: "good", 2: "bad"})

    if data.shape != (1000, 22) or data.isna().any().any():
        raise ValueError("Ожидается полный исходный набор German Credit от UCI")

    # Стратификация сохраняет доли классов, а фиксированный seed повторяет разбиение.
    train, holdout = train_test_split(
        data, test_size=0.4, stratify=data.target, random_state=SEED
    )

    # Отложенная выборка и тестовая
    reference, control = train_test_split(
        holdout, test_size=0.5, stratify=holdout.target, random_state=SEED
    )

    return train, reference, control
