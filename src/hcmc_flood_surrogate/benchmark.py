"""Per-cell repeated holdout benchmark matching Code Ocean release v1."""

from __future__ import annotations

import csv
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
from sklearn.model_selection import train_test_split

from .constants import MODEL_ORDER
from .data import load_cube, score_target_cm, selected_points
from .metrics import legacy_row, score_predictions
from .models import make_model, validate_model_names
from .scenarios import standardized_scenarios


@dataclass(frozen=True)
class BenchmarkSettings:
    models: tuple[str, ...] = MODEL_ORDER
    repetitions: int = 5
    test_size: float = 0.30
    mlp_max_iter: int = 10_000
    seed: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "models", validate_model_names(self.models))
        if self.repetitions < 1:
            raise ValueError("repetitions must be positive")
        if not 0.0 < self.test_size < 1.0:
            raise ValueError("test_size must be between zero and one")


def benchmark_point(
    depth_m: np.ndarray,
    settings: BenchmarkSettings,
    *,
    point_seed: int | None = None,
) -> dict[str, np.ndarray]:
    """Benchmark all requested estimators for one spatial cell."""

    x = standardized_scenarios()
    y = score_target_cm(depth_m)
    groups = y > 0
    counts = np.bincount(groups.astype(np.int8), minlength=2)
    if np.count_nonzero(counts) < 2 or np.min(counts[counts > 0]) < 2:
        raise ValueError(
            "wet/dry-stratified splitting requires at least two dry and two wet scenarios"
        )
    if point_seed is not None:
        np.random.seed(point_seed)

    output: dict[str, np.ndarray] = {}
    for model_name in settings.models:
        repetitions: list[np.ndarray] = []
        for _ in range(settings.repetitions):
            x_train, x_test, y_train, y_test = train_test_split(
                x,
                y,
                test_size=settings.test_size,
                stratify=groups,
            )
            model = make_model(
                model_name,
                mlp_max_iter=settings.mlp_max_iter,
                random_state=None,
            )
            model.fit(x_train, y_train)
            repetitions.append(score_predictions(y_test, model.predict(x_test)))
        output[model_name] = np.mean(repetitions, axis=0)
    return output


def _benchmark_chunk(
    input_path: str,
    numbered_points: list[tuple[int, int, int]],
    settings: BenchmarkSettings,
) -> list[list[object]]:
    cube = load_cube(input_path)
    rows: list[list[object]] = []
    for point_number, row, column in numbered_points:
        point_seed = None
        if settings.seed is not None:
            point_seed = settings.seed + point_number
        scores = benchmark_point(
            cube[row, column, :], settings, point_seed=point_seed
        )
        rows.append(legacy_row(point_number, row, column, scores))
    return rows


def _chunks(
    values: list[tuple[int, int, int]], size: int
) -> Iterable[list[tuple[int, int, int]]]:
    for start in range(0, len(values), size):
        yield values[start : start + size]


def benchmark_cube(
    input_path: str | Path,
    output_path: str | Path,
    *,
    settings: BenchmarkSettings = BenchmarkSettings(),
    jobs: int = 1,
    chunk_size: int = 25,
    limit: int | None = None,
    num_shards: int = 1,
    shard_index: int = 0,
) -> tuple[Path, int]:
    """Write release-format scores for selected cells.

    Output is first written to `<name>.part` and atomically renamed on success.
    Shards use `numpy.array_split`, matching the release's domain split.
    """

    if jobs < 1 or chunk_size < 1:
        raise ValueError("jobs and chunk_size must be positive")
    if num_shards < 1 or not 0 <= shard_index < num_shards:
        raise ValueError("shard_index must satisfy 0 <= index < num_shards")

    source = Path(input_path).resolve()
    cube = load_cube(source)
    points = selected_points(cube)
    points = np.array_split(points, num_shards)[shard_index]
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        points = points[:limit]
    numbered = [
        (index + 1, int(point[0]), int(point[1]))
        for index, point in enumerate(points)
    ]
    del cube

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".part")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        if jobs == 1:
            for chunk in _chunks(numbered, chunk_size):
                writer.writerows(_benchmark_chunk(str(source), chunk, settings))
                handle.flush()
        else:
            with ProcessPoolExecutor(max_workers=jobs) as executor:
                futures = [
                    executor.submit(_benchmark_chunk, str(source), chunk, settings)
                    for chunk in _chunks(numbered, chunk_size)
                ]
                # Consume futures in submission order. Work still runs in
                # parallel, while the CSV retains the release's spatial order.
                for future in futures:
                    writer.writerows(future.result())
                    handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(destination)
    return destination, len(numbered)
