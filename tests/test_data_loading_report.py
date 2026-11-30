"""Integration checks for the persisted initial data-loading report."""

from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
TRAIN_PATH = PROJECT_ROOT / "data" / "raw" / "train.csv"
TEST_PATH = PROJECT_ROOT / "data" / "raw" / "test.csv"
REPORT_PATH = PROJECT_ROOT / "reports" / "data_loading_report.md"
TARGET = "is_fraud"
ID_COLUMN = "id"


def _format_integer(value: int) -> str:
    return f"{value:,}".replace(",", " ")


def _format_percentage(value: float) -> str:
    return f"{value:.2f}".replace(".", ",") + " %"


def test_data_loading_report_matches_current_source_files() -> None:
    """Recalculate source metrics and detect an out-of-date report."""
    train = pd.read_csv(TRAIN_PATH)
    test = pd.read_csv(TEST_PATH)
    report = REPORT_PATH.read_text(encoding="utf-8")

    train_rows, train_columns = train.shape
    test_rows, test_columns = test.shape
    expected_test_columns = [column for column in train.columns if column != TARGET]
    schema_matches = expected_test_columns == test.columns.tolist()

    train_missing = int(train.isna().sum().sum())
    test_missing = int(test.isna().sum().sum())
    train_duplicates = int(train.duplicated().sum())
    test_duplicates = int(test.duplicated().sum())
    train_duplicates_without_id = int(train.drop(columns=ID_COLUMN).duplicated().sum())
    test_duplicates_without_id = int(test.drop(columns=ID_COLUMN).duplicated().sum())
    train_unique_ids = int(train[ID_COLUMN].nunique(dropna=False))
    test_unique_ids = int(test[ID_COLUMN].nunique(dropna=False))
    train_id_is_unique = bool(train[ID_COLUMN].is_unique)
    test_id_is_unique = bool(test[ID_COLUMN].is_unique)
    shared_ids = int(len(set(train[ID_COLUMN]).intersection(test[ID_COLUMN])))

    target_counts = train[TARGET].value_counts(dropna=False).sort_index()
    target_percentages = target_counts / len(train) * 100
    target_is_binary = set(train[TARGET].dropna().unique()) == {0.0, 1.0}

    common_dtypes_match = all(
        str(train[column].dtype) == str(test[column].dtype)
        for column in test.columns
    )
    feature_dtypes = test.drop(columns=ID_COLUMN).dtypes.map(str)
    numeric_features = int(feature_dtypes.isin(["int64", "float64"]).sum())
    categorical_features = int(feature_dtypes.isin(["object", "str", "category"]).sum())
    boolean_features = int((feature_dtypes == "bool").sum())

    # These values depend on the checked-in CSV version. The assertions below
    # compare the report dynamically with the current source files.
    assert f"| `train.csv` | {_format_integer(train_rows)} | {train_columns} |" in report, (
        "El informe está desactualizado: las dimensiones de train.csv no coinciden."
    )
    assert f"| `test.csv` | {_format_integer(test_rows)} | {test_columns} |" in report, (
        "El informe está desactualizado: las dimensiones de test.csv no coinciden."
    )
    assert (
        "Las columnas de `test.csv` coinciden exactamente, en nombre y orden, "
        "con las de `train.csv` al excluir `is_fraud`."
    ) in report if schema_matches else "no coinciden, en nombre y orden," in report, (
        "El informe está desactualizado: la conclusión sobre el esquema no coincide."
    )
    assert (
        "`is_fraud` solo aparece en `train.csv`." in report
        if TARGET in train and TARGET not in test
        else "no cumple el contrato esperado" in report
    ), "El informe está desactualizado: la disponibilidad de is_fraud no coincide."

    expected_dtype_summary = (
        f"{numeric_features} variables numéricas, {categorical_features} categóricas y "
        f"{boolean_features} booleanas, además de `{ID_COLUMN}`"
    )
    assert expected_dtype_summary in report, (
        "El informe está desactualizado: el resumen de tipos no coincide."
    )
    assert common_dtypes_match, "Los CSV actuales no tienen tipos coincidentes en sus columnas comunes."

    expected_quality_rows = [
        f"| Valores faltantes | {_format_integer(train_missing)} | {_format_integer(test_missing)} |",
        f"| Filas exactamente duplicadas | {_format_integer(train_duplicates)} | {_format_integer(test_duplicates)} |",
        (
            f"| Filas duplicadas al excluir `{ID_COLUMN}` | "
            f"{_format_integer(train_duplicates_without_id)} | "
            f"{_format_integer(test_duplicates_without_id)} |"
        ),
        (
            f"| IDs únicos | {_format_integer(train_unique_ids)} de {_format_integer(train_rows)} | "
            f"{_format_integer(test_unique_ids)} de {_format_integer(test_rows)} |"
        ),
    ]
    for expected_row in expected_quality_rows:
        assert expected_row in report, (
            f"El informe está desactualizado: falta o difiere la fila de calidad {expected_row!r}."
        )

    expected_id_sentence = (
        f"`{ID_COLUMN}` {'es único' if train_id_is_unique else 'no es único'} en `train.csv` y "
        f"{'es único' if test_id_is_unique else 'no es único'} en `test.csv`."
    )
    assert expected_id_sentence in report, (
        "El informe está desactualizado: la conclusión sobre unicidad de IDs no coincide."
    )
    assert f"Hay {_format_integer(shared_ids)} IDs compartidos entre `train.csv` y `test.csv`." in report, (
        "El informe está desactualizado: el solapamiento de IDs no coincide."
    )

    assert (
        f"Sus valores observados {'son binarios' if target_is_binary else 'no son exclusivamente binarios'}."
    ) in report, "El informe está desactualizado: la conclusión sobre los valores de is_fraud no coincide."
    for value, count in target_counts.items():
        label = "Legítima (`0`)" if value == 0 else "Fraude (`1`)"
        expected_row = (
            f"| {label} | {_format_integer(int(count))} | "
            f"{_format_percentage(float(target_percentages[value]))} |"
        )
        assert expected_row in report, (
            f"El informe está desactualizado: la distribución de is_fraud para {value} no coincide."
        )
