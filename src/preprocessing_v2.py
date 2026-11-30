"""Data preparation v2, based on EDA3 (reports/EDA3_report.md).

Keeps every rule of ``src/preprocessing.py`` (v1, Experiment 1) and adds the
two features that passed the EDA3 checks:

- ``insistencia``: velocity_score minus the median velocity_score of rows with
  the same activity (txn_count_last_24h and quintile of hours_since_last_txn).
- Target encoding of the exact ``customer_age``.

Same anti-leakage rule as v1:

- ``prepare_features()`` applies fixed rules that learn nothing from the data.
  It gives the same result for train.csv and test.csv, so it is applied outside
  the pipeline.
- ``build_preprocessor()`` returns the steps that learn from the data. Both new
  features learn from the data (quintile edges and medians for insistencia, the
  fraud rate of each age for the encoding), so they go inside the pipeline and
  are fitted only with the training part of each fold.

v1 is not modified, so the saved Experiment 1 model keeps working.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler, TargetEncoder


TARGET = "is_fraud"
ID_COL = "id"
SOURCE_COL = "source"  # only in data/processed/train_plus_original.csv

# EDA1 section 1: day_of_week is an undocumented code, treated as categorical
CATEGORICAL_NUMERIC_COLS = ["day_of_week"]

CATEGORICAL_COLS = [
    "merchant_category",
    "card_type",
    "auth_method",
    "channel",
    "device_type",
    *CATEGORICAL_NUMERIC_COLS,
]

# EDA1 section 1: counts stay numeric. EDA1 section 5: time_of_day_hour has a
# flat fraud rate, so it stays numeric without cyclic encoding.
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

# EDA1 section 7: fraud rate goes from 0.70 % (0 flags) to 83.93 % (4 flags)
RISK_FLAG_COLS = BOOLEAN_COLS
RISK_FLAGS_FEATURE = "n_risk_flags"

# EDA1 sections 5 and 6: only useful for linear models
LOG1P_COLS = ["amount_usd", "account_balance_usd"]

# EDA3 section 06: inputs of insistencia
INSISTENCIA_FEATURE = "insistencia"
INSISTENCIA_INPUT_COLS = ["velocity_score", "txn_count_last_24h", "hours_since_last_txn"]

# EDA3 section 08: the exact age carries information beyond its smooth shape
AGE_COL = "customer_age"

# Columns produced by prepare_features(), grouped by the pipeline step they need
FEATURE_NUMERIC_COLS = [*NUMERIC_COLS, RISK_FLAGS_FEATURE]
FEATURE_CATEGORICAL_COLS = CATEGORICAL_COLS
FEATURE_BOOLEAN_COLS = BOOLEAN_COLS

RAW_FEATURE_COLS = [*NUMERIC_COLS, *CATEGORICAL_COLS, *BOOLEAN_COLS]


def prepare_features(data: pd.DataFrame, log_transform: bool = False) -> pd.DataFrame:
    """Apply the fixed rules (same as v1).

    The rules do not learn from the data, so they give the same result for
    train.csv and test.csv. The input DataFrame is not modified.

    Parameters
    ----------
    data:
        Raw rows from train.csv, test.csv or train_plus_original.csv. ``id``,
        ``is_fraud`` and ``source`` are dropped if present.
    log_transform:
        If True, replaces ``amount_usd`` and ``account_balance_usd`` with
        ``log1p`` of their values. Use it only for linear models.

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

    # EDA1 section 7: number of active risk flags (NaN counts as not active)
    data[RISK_FLAGS_FEATURE] = data[RISK_FLAG_COLS].sum(axis=1)

    if log_transform:
        for col in LOG1P_COLS:
            if (data[col] < 0).any():
                raise ValueError(f"{col} has negative values; log1p is not defined for them.")
            data[col] = np.log1p(data[col])

    # No rows are removed and outliers are not clipped (EDA1 sections 2 and 6).
    # Selecting the columns drops id, is_fraud and source.
    return data[[*FEATURE_NUMERIC_COLS, *FEATURE_CATEGORICAL_COLS, *FEATURE_BOOLEAN_COLS]]


class InsistenciaFeature(BaseEstimator, TransformerMixin):
    """velocity_score minus the median velocity_score of rows with the same activity.

    Activity is the pair (txn_count_last_24h, quintile of hours_since_last_txn).
    ``fit()`` learns the quintile edges and the median of each pair without
    using the target. Pairs never seen in ``fit()`` use the overall median.

    Expects the columns of ``INSISTENCIA_INPUT_COLS`` in that order.
    """

    def __init__(self, n_hour_bins: int = 5):
        self.n_hour_bins = n_hour_bins

    @staticmethod
    def _to_frame(X) -> pd.DataFrame:
        if isinstance(X, pd.DataFrame):
            return X[INSISTENCIA_INPUT_COLS].astype(float)
        return pd.DataFrame(np.asarray(X, dtype=float), columns=INSISTENCIA_INPUT_COLS)

    def _activity_keys(self, data: pd.DataFrame) -> pd.MultiIndex:
        hours = data["hours_since_last_txn"].to_numpy()
        # side="left" puts a value equal to an edge in the lower group, like pd.cut
        hour_group = np.searchsorted(self.hour_edges_, hours, side="left")
        hour_group = np.where(np.isnan(hours), -1, hour_group)
        return pd.MultiIndex.from_arrays(
            [data["txn_count_last_24h"].to_numpy(), hour_group],
            names=["txn_count_last_24h", "hour_group"],
        )

    def fit(self, X, y=None):
        data = self._to_frame(X)
        _, edges = pd.qcut(
            data["hours_since_last_txn"], q=self.n_hour_bins, retbins=True, duplicates="drop"
        )
        # Inner edges only: the lowest and highest groups stay open
        self.hour_edges_ = edges[1:-1]
        keys = self._activity_keys(data)
        self.medians_ = data["velocity_score"].groupby(keys).median()
        self.global_median_ = float(data["velocity_score"].median())
        self.n_features_in_ = len(INSISTENCIA_INPUT_COLS)
        return self

    def transform(self, X):
        data = self._to_frame(X)
        median = self.medians_.reindex(self._activity_keys(data)).to_numpy(dtype=float)
        median = np.where(np.isnan(median), self.global_median_, median)
        insistencia = data["velocity_score"].to_numpy() - median
        return insistencia.reshape(-1, 1)

    def get_feature_names_out(self, input_features=None):
        return np.array([INSISTENCIA_FEATURE], dtype=object)


def build_preprocessor(
    scale_numeric: bool = False,
    add_insistencia: bool = True,
    add_age_target: bool = True,
    random_state: int = 42,
) -> ColumnTransformer:
    """Build the preparation steps that learn from the data.

    Parameters
    ----------
    scale_numeric:
        If True, adds ``StandardScaler`` to the numeric columns and to
        insistencia. Needed for linear models; tree models do not need it.
    add_insistencia:
        Add the insistencia column (EDA3 section 06).
    add_age_target:
        Add the target encoding of the exact customer_age (EDA3 section 08).
        ``TargetEncoder.fit_transform`` uses internal cross fitting, so the
        training rows are never encoded with their own target.
    random_state:
        Seed of the internal folds of ``TargetEncoder``.

    Returns
    -------
    ColumnTransformer
        Unfitted transformer for the output of ``prepare_features()``.
    """
    # There are no missing values; imputers are kept as protection
    numeric_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scale", StandardScaler()))

    categorical_pipeline = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    transformers = [("numeric", Pipeline(numeric_steps), FEATURE_NUMERIC_COLS)]

    if add_insistencia:
        insistencia_steps = [
            ("insistencia", InsistenciaFeature()),
            ("impute", SimpleImputer(strategy="median")),
        ]
        if scale_numeric:
            insistencia_steps.append(("scale", StandardScaler()))
        transformers.append(("insistencia", Pipeline(insistencia_steps), INSISTENCIA_INPUT_COLS))

    if add_age_target:
        # Each age has at least 1 370 rows in train, so "auto" smoothing changes little.
        # Ages not seen in fit get the overall fraud rate.
        age_encoder = TargetEncoder(
            target_type="binary", smooth="auto", cv=5, shuffle=True, random_state=random_state
        )
        transformers.append(("age_target", age_encoder, [AGE_COL]))

    transformers += [
        ("categorical", categorical_pipeline, FEATURE_CATEGORICAL_COLS),
        ("boolean", SimpleImputer(strategy="most_frequent"), FEATURE_BOOLEAN_COLS),
    ]
    return ColumnTransformer(transformers)
