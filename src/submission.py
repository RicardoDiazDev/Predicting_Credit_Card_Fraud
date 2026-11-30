"""Create the Kaggle submission file from a fitted pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def create_submission(
    pipeline,
    X_test: pd.DataFrame,
    ids,
    output_path: str | Path,
    target: str = "is_fraud",
    id_column: str = "id",
    positive_class=1,
    overwrite: bool = False,
) -> pd.DataFrame:
    """Predict fraud probabilities for test.csv and write the submission CSV.

    The competition is scored with ROC AUC, so the file contains the
    probability of fraud, not the 0/1 class.

    Parameters
    ----------
    pipeline:
        Fitted estimator or Pipeline with ``predict_proba``.
    X_test:
        Test features prepared exactly as the pipeline expects. Fixed rules
        applied outside the pipeline (for example ``prepare_features`` in the
        notebooks) must already be applied.
    ids:
        Test IDs in the same row order as ``X_test``.
    output_path:
        Path of the CSV to write. Parent folders are created if needed.
    overwrite:
        If False, an existing file is not replaced, so earlier submissions
        are kept.

    Returns
    -------
    pd.DataFrame
        The submission with columns ``[id_column, target]``.
    """
    output_path = Path(output_path)
    if output_path.exists() and not overwrite:
        raise FileExistsError(
            f"{output_path} already exists. Use another name or overwrite=True."
        )

    ids = pd.Series(ids).reset_index(drop=True)
    if len(ids) != len(X_test):
        raise ValueError(f"ids has {len(ids)} rows but X_test has {len(X_test)}.")
    if ids.isna().any():
        raise ValueError("ids contains missing values.")
    if not ids.is_unique:
        raise ValueError("ids contains duplicated values.")
    if not hasattr(pipeline, "predict_proba"):
        raise TypeError("The pipeline must implement predict_proba.")

    probabilities = pipeline.predict_proba(X_test)
    classes = list(getattr(pipeline, "classes_", [0, 1]))
    if positive_class not in classes:
        raise ValueError(f"Class {positive_class!r} not found in the model classes {classes}.")
    fraud_proba = probabilities[:, classes.index(positive_class)]

    if np.isnan(fraud_proba).any():
        raise ValueError("The predictions contain NaN values.")
    if (fraud_proba < 0).any() or (fraud_proba > 1).any():
        raise ValueError("The predictions are not probabilities between 0 and 1.")

    submission = pd.DataFrame({id_column: ids.to_numpy(), target: fraud_proba})
    output_path.parent.mkdir(parents=True, exist_ok=True)
    submission.to_csv(output_path, index=False)
    return submission
