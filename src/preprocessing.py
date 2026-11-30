"""Data preparation based on the decisions of the EDA (reports/EDA_reports.md).

The module follows the anti-leakage rule of the project:

- ``prepare_features()`` applies fixed rules that learn nothing from the data
  (new features, fixed transformations, dropping the ID). It gives the same
  result for train.csv and test.csv, so it is applied outside the pipeline.
- ``build_preprocessor()`` returns the steps that learn from the data
  (imputation, one-hot, scaling). They go inside a ``Pipeline`` so they are
  fitted only with the training part of each fold.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


TARGET = "is_fraud"
ID_COL = "id"

# EDA section 1: day_of_week is an undocumented code, treated as categorical
CATEGORICAL_NUMERIC_COLS = ["day_of_week"]

CATEGORICAL_COLS = [
    "merchant_category",
    "card_type",
    "auth_method",
    "channel",
    "device_type",
    *CATEGORICAL_NUMERIC_COLS,
]

# EDA section 1: counts (cvv_retry_count, prior_disputes, txn_count_last_24h)
# stay numeric. EDA section 5: time_of_day_hour has a flat fraud rate, so it
# stays numeric without cyclic encoding.
NUMERIC_COLS = [
    "amount_usd",
    "hours_since_last_txn",
    "txn_count_last_24h",
    "distance_from_home_km",
    "card_age_months",
    "customer_age",
    "account_balance_usd",
    "cvv_retry_count",
    "velocity_score",
    "time_of_day_hour",
    "merchant_risk_score",
    "prior_disputes",
]

BOOLEAN_COLS = [
    "is_foreign_transaction",
    "is_new_merchant",
    "used_vpn",
    "ip_country_mismatch",
    "billing_shipping_mismatch",
    "is_ai_generated_scam_attempt",
]

# EDA section 7: fraud rate goes from 0.70 % (0 flags) to 83.93 % (4 flags)
RISK_FLAG_COLS = BOOLEAN_COLS
RISK_FLAGS_FEATURE = "n_risk_flags"

# EDA sections 5 and 6: strong skew (7.00 and 14.44) and many outliers.
# The transformation is only useful for linear models.
LOG1P_COLS = ["amount_usd", "account_balance_usd"]

# Columns produced by prepare_features(), grouped by the pipeline step they need
FEATURE_NUMERIC_COLS = [*NUMERIC_COLS, RISK_FLAGS_FEATURE]
FEATURE_CATEGORICAL_COLS = CATEGORICAL_COLS
FEATURE_BOOLEAN_COLS = BOOLEAN_COLS

RAW_FEATURE_COLS = [*NUMERIC_COLS, *CATEGORICAL_COLS, *BOOLEAN_COLS]


def prepare_features(data: pd.DataFrame, log_transform: bool = False) -> pd.DataFrame:
    """Apply the fixed rules decided in the EDA.

    The rules do not learn from the data, so they give the same result for
    train.csv and test.csv. The input DataFrame is not modified.

    Parameters
    ----------
    data:
        Raw rows from train.csv or test.csv. ``id`` and ``is_fraud`` are
        dropped if present, so the result contains only features.
    log_transform:
        If True, replaces ``amount_usd`` and ``account_balance_usd`` with
        ``log1p`` of their values, keeping the column names. Use it only for
        linear models; tree models do not need it (EDA section 6).

    Returns
    -------
    pd.DataFrame
        Features in a fixed column order: numeric, ``n_risk_flags``,
        categorical and boolean.
    """
    missing = [col for col in RAW_FEATURE_COLS if col not in data.columns]
    if missing:
        raise ValueError(f"Missing expected columns: {missing}")

    data = data.copy()

    # Booleans as 0/1 floats: float keeps any NaN so the pipeline imputer can fill it
    for col in BOOLEAN_COLS:
        data[col] = data[col].astype(float)

    # EDA section 7: number of active risk flags (NaN counts as not active)
    data[RISK_FLAGS_FEATURE] = data[RISK_FLAG_COLS].sum(axis=1)

    # EDA sections 5 and 6: reduce skew for linear models only
    if log_transform:
        for col in LOG1P_COLS:
            if (data[col] < 0).any():
                raise ValueError(f"{col} has negative values; log1p is not defined for them.")
            data[col] = np.log1p(data[col])

    # EDA sections 2 and 6: no rows are removed and outliers are not clipped.
    # The ID and the target are not features.
    return data[[*FEATURE_NUMERIC_COLS, *FEATURE_CATEGORICAL_COLS, *FEATURE_BOOLEAN_COLS]]


def build_preprocessor(scale_numeric: bool = False) -> ColumnTransformer:
    """Build the preparation steps that learn from the data.

    Parameters
    ----------
    scale_numeric:
        If True, adds ``StandardScaler`` to the numeric columns. Needed for
        linear models; tree models do not need it.

    Returns
    -------
    ColumnTransformer
        Unfitted transformer for the output of ``prepare_features()``.
    """
    # EDA section 2: there are no missing values; imputers are kept as protection
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))

    categorical_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        # EDA section 2: at most 12 categories, so one-hot creates few columns.
        # handle_unknown="ignore" covers categories that only appear in test.csv
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer([
        ("numeric", Pipeline(numeric_steps), FEATURE_NUMERIC_COLS),
        ("categorical", categorical_pipeline, FEATURE_CATEGORICAL_COLS),
        ("boolean", SimpleImputer(strategy="most_frequent"), FEATURE_BOOLEAN_COLS),
    ])
