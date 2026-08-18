"""Metrics and streaming parser for the release's legacy score CSV."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

import numpy as np
from sklearn.metrics import (
    explained_variance_score,
    max_error,
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)

from .constants import EXPECTED_TABLE1, METRIC_ORDER, MODEL_ORDER, TABLE_METRICS


def score_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    """Return metrics in the exact order written by release v1."""

    mse = mean_squared_error(y_true, y_pred)
    return np.asarray(
        [
            r2_score(y_true, y_pred),
            mean_absolute_error(y_true, y_pred),
            mse,
            float(np.sqrt(mse)),
            median_absolute_error(y_true, y_pred),
            max_error(y_true, y_pred),
            explained_variance_score(y_true, y_pred),
        ],
        dtype=np.float64,
    )


def legacy_row(
    point_number: int,
    row: int,
    column: int,
    model_scores: dict[str, np.ndarray],
) -> list[object]:
    values: list[object] = [point_number, row, column]
    for model_name, scores in model_scores.items():
        values.append(model_name)
        # The upstream writer freezes every per-cell, per-model metric at four
        # decimal places before the domain-wide aggregation.
        values.extend(f"{float(value):.4f}" for value in scores)
    return values


def stream_legacy_means(
    paths: Iterable[str | Path],
    *,
    models: tuple[str, ...] = MODEL_ORDER,
) -> tuple[int, dict[str, np.ndarray]]:
    """Average one or more 75-column release-format CSVs without pandas."""

    sums = {name: np.zeros(len(METRIC_ORDER), dtype=np.float64) for name in models}
    counts = {name: 0 for name in models}
    rows = 0
    for path_like in paths:
        path = Path(path_like)
        with path.open("r", newline="", encoding="utf-8") as handle:
            reader = csv.reader(handle)
            for line_number, fields in enumerate(reader, start=1):
                if not fields:
                    continue
                expected = 3 + 8 * len(models)
                if len(fields) != expected:
                    raise ValueError(
                        f"{path}:{line_number}: expected {expected} fields, got {len(fields)}"
                    )
                for index, expected_name in enumerate(models):
                    offset = 3 + index * 8
                    actual_name = fields[offset]
                    if actual_name != expected_name:
                        raise ValueError(
                            f"{path}:{line_number}: expected {expected_name} at field "
                            f"{offset + 1}, got {actual_name!r}"
                        )
                    scores = np.asarray(fields[offset + 1 : offset + 8], dtype=float)
                    sums[expected_name] += scores
                    counts[expected_name] += 1
                rows += 1
    if rows == 0:
        raise ValueError("no score rows found")
    means = {name: sums[name] / counts[name] for name in models}
    return rows, means


def table_text(rows: int, means: dict[str, np.ndarray]) -> str:
    header = ["Metric", *means]
    lines = [f"Rows: {rows:,}", "\t".join(header)]
    for metric_index, metric in enumerate(METRIC_ORDER):
        values = [metric, *(f"{means[name][metric_index]:.4f}" for name in means)]
        lines.append("\t".join(values))
    return "\n".join(lines)


def verify_table1(means: dict[str, np.ndarray], decimals: int = 3) -> list[str]:
    """Return human-readable mismatches against the published six-row table."""

    failures: list[str] = []
    for metric_index, metric in enumerate(TABLE_METRICS):
        expected_row = EXPECTED_TABLE1[metric]
        for model_index, model in enumerate(MODEL_ORDER):
            actual = round(float(means[model][metric_index]), decimals)
            expected = round(float(expected_row[model_index]), decimals)
            if actual != expected:
                failures.append(
                    f"{metric}/{model}: expected {expected:.{decimals}f}, "
                    f"got {actual:.{decimals}f}"
                )
    return failures
