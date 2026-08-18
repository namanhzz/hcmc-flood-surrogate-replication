"""Full-map surrogate prediction using one independent model per grid cell."""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .data import continuous_target_cm, load_cube, selected_points
from .models import is_classifier_surrogate, make_model
from .scenarios import fitted_scaler, standardized_scenarios


def _predict_chunk(
    input_path: str,
    points: list[tuple[int, int]],
    model_name: str,
    x_predict: np.ndarray,
    mlp_max_iter: int,
    seed: int | None,
) -> list[tuple[int, int, float]]:
    cube = load_cube(input_path)
    x = standardized_scenarios()
    values: list[tuple[int, int, float]] = []
    for ordinal, (row, column) in enumerate(points):
        model_seed = None if seed is None else seed + ordinal
        model = make_model(
            model_name, mlp_max_iter=mlp_max_iter, random_state=model_seed
        )
        y = continuous_target_cm(cube[row, column, :])
        model.fit(x, y)
        prediction = max(0.0, float(model.predict(x_predict)[0]))
        values.append((row, column, prediction))
    return values


def predict_map(
    input_path: str | Path,
    output_path: str | Path,
    *,
    model_name: str = "GP",
    tide_m: float = 1.5,
    rain_mm: float = 65.0,
    jobs: int = 1,
    chunk_size: int = 50,
    limit: int | None = None,
    mlp_max_iter: int = 10_000,
    seed: int | None = None,
) -> tuple[Path, int]:
    """Fit on all 806 scenarios and save a 2-D centimetre prediction map."""

    model_name = model_name.upper()
    if is_classifier_surrogate(model_name):
        raise ValueError(
            "the release's continuous map path is not valid for LDA/NB; "
            "choose one of AB, DT, GP, KNN, NN, RF, or SVM"
        )
    if jobs < 1 or chunk_size < 1:
        raise ValueError("jobs and chunk_size must be positive")

    source = Path(input_path).resolve()
    cube = load_cube(source)
    points_array = selected_points(cube)
    if limit is not None:
        points_array = points_array[:limit]
    points = [(int(row), int(column)) for row, column in points_array]
    grid = np.zeros(cube.shape[:2], dtype=np.float32)
    del cube

    x_predict = fitted_scaler().transform(
        np.asarray([[tide_m, rain_mm]], dtype=np.float64)
    )
    chunks = [points[start : start + chunk_size] for start in range(0, len(points), chunk_size)]
    if jobs == 1:
        predictions = (
            _predict_chunk(
                str(source), chunk, model_name, x_predict, mlp_max_iter, seed
            )
            for chunk in chunks
        )
        for result in predictions:
            for row, column, value in result:
                grid[row, column] = value
    else:
        with ProcessPoolExecutor(max_workers=jobs) as executor:
            futures = [
                executor.submit(
                    _predict_chunk,
                    str(source),
                    chunk,
                    model_name,
                    x_predict,
                    mlp_max_iter,
                    seed,
                )
                for chunk in chunks
            ]
            for future in as_completed(futures):
                for row, column, value in future.result():
                    grid[row, column] = value

    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".part")
    with temporary.open("wb") as handle:
        np.save(handle, grid)
        handle.flush()
        os.fsync(handle.fileno())
    temporary.replace(destination)
    return destination, len(points)

