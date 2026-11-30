"""Utilities for profiling the initial fraud datasets and rendering their report."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd


VARIABLE_DEFINITIONS = {
    "id": "Identificador del registro.",
    "amount_usd": "Importe de la transacción en USD.",
    "hours_since_last_txn": "Horas transcurridas desde la transacción anterior.",
    "txn_count_last_24h": "Número de transacciones durante las últimas 24 horas.",
    "distance_from_home_km": "Distancia desde el hogar, en kilómetros.",
    "card_age_months": "Antigüedad de la tarjeta, en meses.",
    "customer_age": "Edad del cliente, en años.",
    "account_balance_usd": "Saldo de cuenta en USD.",
    "cvv_retry_count": "Número de reintentos del CVV.",
    "velocity_score": "Puntuación de velocidad de actividad transaccional.",
    "time_of_day_hour": "Hora del día de la transacción.",
    "day_of_week": "Día de la semana codificado numéricamente.",
    "merchant_risk_score": "Puntuación de riesgo del comercio.",
    "prior_disputes": "Número de disputas previas.",
    "merchant_category": "Categoría del comercio.",
    "card_type": "Tipo o red de tarjeta.",
    "auth_method": "Método de autenticación.",
    "channel": "Canal de la transacción.",
    "device_type": "Tipo de dispositivo o terminal.",
    "is_foreign_transaction": "Indicador de transacción extranjera.",
    "is_new_merchant": "Indicador de comercio nuevo para el cliente.",
    "used_vpn": "Indicador de uso de VPN.",
    "ip_country_mismatch": "Indicador de discrepancia entre el país de la IP y el esperado.",
    "billing_shipping_mismatch": "Indicador de discrepancia entre las direcciones de facturación y envío.",
    "is_ai_generated_scam_attempt": "Indicador de intento de estafa generado por IA.",
    "is_fraud": "Variable objetivo que identifica fraude. Solo está disponible en entrenamiento.",
}


def load_dataset(path: str | Path) -> pd.DataFrame:
    """Load a non-empty CSV file with clear error messages."""
    try:
        dataset = pd.read_csv(path)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"File not found: {path}") from exc
    except (pd.errors.EmptyDataError, pd.errors.ParserError, PermissionError) as exc:
        raise RuntimeError(f"Unable to load {path}: {exc}") from exc

    if dataset.empty:
        raise ValueError(f"The dataset is empty: {path}")

    return dataset


def profile_datasets(
    train: pd.DataFrame,
    test: pd.DataFrame,
    target: str,
    id_column: str,
) -> dict[str, Any]:
    """Return initial-load quality metrics without changing the input DataFrames."""
    train_columns = train.columns.tolist()
    test_columns = test.columns.tolist()
    expected_test_columns = [column for column in train_columns if column != target]
    common_columns = [column for column in test_columns if column in train.columns]
    dtype_matches = {
        column: str(train[column].dtype) == str(test[column].dtype)
        for column in common_columns
    }
    train_target_values = sorted(train[target].dropna().unique().tolist()) if target in train else []
    target_counts = (
        train[target].value_counts(dropna=False).sort_index().to_dict()
        if target in train
        else {}
    )
    target_distribution = [
        {
            "value": value,
            "count": int(count),
            "percentage": float(count / len(train) * 100),
        }
        for value, count in target_counts.items()
    ]

    return {
        "train_shape": tuple(train.shape),
        "test_shape": tuple(test.shape),
        "train_columns": train_columns,
        "test_columns": test_columns,
        "schema_matches": expected_test_columns == test_columns,
        "target_only_in_train": target in train and target not in test,
        "dtype_matches": dtype_matches,
        "train_dtypes": {column: str(dtype) for column, dtype in train.dtypes.items()},
        "test_dtypes": {column: str(dtype) for column, dtype in test.dtypes.items()},
        "train_missing": {column: int(count) for column, count in train.isna().sum().items()},
        "test_missing": {column: int(count) for column, count in test.isna().sum().items()},
        "train_duplicate_rows": int(train.duplicated().sum()),
        "test_duplicate_rows": int(test.duplicated().sum()),
        "train_duplicate_without_id": int(train.drop(columns=id_column).duplicated().sum()),
        "test_duplicate_without_id": int(test.drop(columns=id_column).duplicated().sum()),
        "train_id_unique": bool(train[id_column].is_unique),
        "test_id_unique": bool(test[id_column].is_unique),
        "train_id_unique_count": int(train[id_column].nunique(dropna=False)),
        "test_id_unique_count": int(test[id_column].nunique(dropna=False)),
        "id_overlap_count": int(len(set(train[id_column]).intersection(test[id_column]))),
        "train_id_min": train[id_column].min(),
        "train_id_max": train[id_column].max(),
        "test_id_min": test[id_column].min(),
        "test_id_max": test[id_column].max(),
        "target_values": train_target_values,
        "target_is_binary": set(train_target_values) == {0.0, 1.0},
        "target_distribution": target_distribution,
    }


def render_data_loading_report(
    profile: dict[str, Any],
    train: pd.DataFrame,
    test: pd.DataFrame,
    target: str,
    id_column: str,
) -> str:
    """Render a deterministic Markdown report from a dataset profile."""
    train_rows, train_columns = profile["train_shape"]
    test_rows, test_columns = profile["test_shape"]
    dtype_summary = _summarize_common_dtypes(profile, target, id_column)
    target_rows = "\n".join(
        f"| {_format_target_value(row['value'])} | {_format_integer(row['count'])} | "
        f"{_format_percentage(row['percentage'])} |"
        for row in profile["target_distribution"]
    )
    dictionary_rows = "\n".join(
        _render_dictionary_row(column, train, test, target, id_column)
        for column in train.columns
    )

    return f"""# Informe de carga y revisión inicial de datos

**Fuentes:** `data/raw/train.csv` y `data/raw/test.csv`  
**Objetivo del proyecto:** predecir si una transacción es fraudulenta (`{target}`).

## Hallazgos

### Estructura de los datasets

| Archivo | Filas | Columnas | Contenido |
|---|---:|---:|---|
| `train.csv` | {_format_integer(train_rows)} | {train_columns} | `{id_column}`, {train_columns - 2} variables explicativas y `{target}`. |
| `test.csv` | {_format_integer(test_rows)} | {test_columns} | `{id_column}` y las mismas {test_columns - 1} variables explicativas, sin `{target}`. |

- Las columnas de `test.csv` {'coinciden exactamente, en nombre y orden,' if profile['schema_matches'] else 'no coinciden, en nombre y orden,'} con las de `train.csv` al excluir `{target}`.
- `{target}` {'solo aparece en `train.csv`.' if profile['target_only_in_train'] else 'no cumple el contrato esperado entre train y test.'}
- Los tipos de las columnas comunes {'coinciden' if all(profile['dtype_matches'].values()) else 'no coinciden'} entre ambos archivos: {dtype_summary}.

### Calidad inicial

| Comprobación | `train.csv` | `test.csv` |
|---|---:|---:|
| Valores faltantes | {_format_integer(sum(profile['train_missing'].values()))} | {_format_integer(sum(profile['test_missing'].values()))} |
| Filas exactamente duplicadas | {_format_integer(profile['train_duplicate_rows'])} | {_format_integer(profile['test_duplicate_rows'])} |
| Filas duplicadas al excluir `{id_column}` | {_format_integer(profile['train_duplicate_without_id'])} | {_format_integer(profile['test_duplicate_without_id'])} |
| IDs únicos | {_format_integer(profile['train_id_unique_count'])} de {_format_integer(train_rows)} | {_format_integer(profile['test_id_unique_count'])} de {_format_integer(test_rows)} |

- `{id_column}` {'es único' if profile['train_id_unique'] else 'no es único'} en `train.csv` y {'es único' if profile['test_id_unique'] else 'no es único'} en `test.csv`.
- Hay {_format_integer(profile['id_overlap_count'])} IDs compartidos entre `train.csv` y `test.csv`.

### Variable objetivo

La variable objetivo es `{target}`: `0` representa una transacción legítima y `1` una transacción fraudulenta. Sus valores observados {'son binarios' if profile['target_is_binary'] else 'no son exclusivamente binarios'}.

| Clase | Registros en `train.csv` | Porcentaje |
|---|---:|---:|
{target_rows}

Las clases están desbalanceadas. La métrica oficial es ROC AUC, calculada a partir de probabilidades predichas.

## Diccionario de variables

Las definiciones de `{id_column}` e `{target}` proceden de la definición del problema. Las demás son descripciones inferidas de los nombres de columnas y de los valores observados.

| Variable | Definición | Valores / rango observado |
|---|---|---|
{dictionary_rows}
"""


def write_data_loading_report(report_path: str | Path, report: str) -> None:
    """Write a UTF-8 Markdown report without changing source datasets."""
    Path(report_path).write_text(report, encoding="utf-8")


def _summarize_common_dtypes(profile: dict[str, Any], target: str, id_column: str) -> str:
    common_dtypes = [
        dtype
        for column, dtype in profile["test_dtypes"].items()
        if column != id_column
    ]
    numeric_count = sum(dtype in {"int64", "float64"} for dtype in common_dtypes)
    categorical_count = sum(dtype in {"object", "str"} for dtype in common_dtypes)
    boolean_count = sum(dtype == "bool" for dtype in common_dtypes)
    return (
        f"{numeric_count} variables numéricas, {categorical_count} categóricas y "
        f"{boolean_count} booleanas, además de `{id_column}`"
    )


def _render_dictionary_row(
    column: str,
    train: pd.DataFrame,
    test: pd.DataFrame,
    target: str,
    id_column: str,
) -> str:
    definition = VARIABLE_DEFINITIONS.get(column, "Descripción inferida del nombre de la columna.")
    if column == id_column:
        values = (
            f"Entero único. Train: {_format_number(train[column].min())}–{_format_number(train[column].max())}; "
            f"test: {_format_number(test[column].min())}–{_format_number(test[column].max())}."
        )
    elif column == target:
        values = "`0`: legítima; `1`: fraude."
    elif pd.api.types.is_bool_dtype(train[column]):
        values = "Booleano: `False` o `True`."
    elif pd.api.types.is_numeric_dtype(train[column]):
        values = (
            f"{_format_number(train[column].min())}–{_format_number(train[column].max())} / "
            f"{_format_number(test[column].min())}–{_format_number(test[column].max())}."
        )
    else:
        categories = sorted(train[column].dropna().unique().tolist())
        values = f"{len(categories)} categorías: {', '.join(str(value) for value in categories)}."

    if column == "day_of_week":
        values += " La correspondencia con los días no está documentada."
    return f"| `{column}` | {definition} | {values} |"


def _format_integer(value: int) -> str:
    return f"{value:,}".replace(",", " ")


def _format_number(value: Any) -> str:
    if pd.isna(value):
        return "NA"
    if float(value).is_integer():
        return _format_integer(int(value))
    return f"{float(value):.2f}".replace(".", ",")


def _format_percentage(value: float) -> str:
    return f"{value:.2f}".replace(".", ",") + " %"


def _format_target_value(value: Any) -> str:
    if value == 0 or value == 0.0:
        return "Legítima (`0`)"
    if value == 1 or value == 1.0:
        return "Fraude (`1`)"
    return f"`{value}`"
