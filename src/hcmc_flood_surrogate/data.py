"""Data loading, spatial masking, synthetic fixtures, and DFS2 conversion."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .constants import (
    MASK_MIN_DEPTH_M,
    MASK_RAIN_MM,
    MASK_TIDE_M,
    SCENARIO_COUNT,
)
from .scenarios import dfs2_stems, scenario_index, tide_rain_scenarios


def load_cube(path: str | Path, *, mmap_mode: str | None = "r") -> np.ndarray:
    """Load a `(row, column, 806)` inundation-depth cube in metres."""

    cube = np.load(Path(path), mmap_mode=mmap_mode)
    if cube.ndim != 3 or cube.shape[-1] != SCENARIO_COUNT:
        raise ValueError(
            f"expected a 3-D array ending in {SCENARIO_COUNT} scenarios; "
            f"got {cube.shape}"
        )
    if not np.issubdtype(cube.dtype, np.number):
        raise TypeError(f"inundation cube must be numeric, got {cube.dtype}")
    return cube


def selected_points(
    cube: np.ndarray,
    *,
    min_depth_m: float = MASK_MIN_DEPTH_M,
    tide_m: float = MASK_TIDE_M,
    rain_mm: float = MASK_RAIN_MM,
) -> np.ndarray:
    """Select cells inundated in the release's T=2 m, R=200 mm mask scenario."""

    index = scenario_index(tide_m, rain_mm)
    mask_depth = np.nan_to_num(cube[:, :, index], nan=0.0)
    return np.argwhere(mask_depth >= min_depth_m)


def score_target_cm(depth_m: np.ndarray) -> np.ndarray:
    """Apply the release's score-table target transform.

    `astype(int)` truncates centimetres toward zero. MIKE+ depths are
    non-negative, so this acts as centimetre flooring.
    """

    clean = np.nan_to_num(np.ravel(depth_m), nan=0.0, posinf=0.0, neginf=0.0)
    return (clean * 100.0).astype(int)


def continuous_target_cm(depth_m: np.ndarray) -> np.ndarray:
    """Apply the release's continuous target transform used for map prediction."""

    clean = np.nan_to_num(np.ravel(depth_m), nan=0.0, posinf=0.0, neginf=0.0)
    return clean.astype(np.float64, copy=False) * 100.0


def make_demo_cube(
    output: str | Path,
    *,
    rows: int = 12,
    columns: int = 10,
) -> Path:
    """Create a small deterministic hydraulic-like cube for smoke tests.

    This fixture exercises the complete surrogate pipeline but is not a
    substitute for the authors' MIKE+ simulations.
    """

    if rows < 3 or columns < 3:
        raise ValueError("demo grid must be at least 3 x 3")
    scenarios = tide_rain_scenarios()
    tide = scenarios[:, 0][None, None, :]
    rain = scenarios[:, 1][None, None, :]
    rr, cc = np.meshgrid(
        np.linspace(0.0, 1.0, rows),
        np.linspace(0.0, 1.0, columns),
        indexing="ij",
    )
    local_threshold = 0.12 + 0.20 * rr + 0.10 * cc
    drainage_relief = 0.035 * np.sin(3.0 * np.pi * rr) * np.cos(2.0 * np.pi * cc)
    forcing = 0.0018 * rain + 0.13 * (tide + 0.6) + 0.000002 * rain**2
    interaction = 0.00035 * rain * np.maximum(tide, 0.0)
    depth = np.maximum(
        0.0,
        forcing + interaction - local_threshold[:, :, None] + drainage_relief[:, :, None],
    )
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, depth.astype(np.float32))
    return path


def convert_dfs2_directory(
    input_dir: str | Path,
    output: str | Path,
    *,
    item_name: str = "Maximum water depth",
    dtype: str = "float32",
) -> Path:
    """Stream the 806 release-named DFS2 maps into one NPY cube.

    Unlike the upstream `np.dstack` implementation, this uses an on-disk
    memory map and therefore does not require roughly 5.4 GB of free RAM.
    """

    try:
        import mikeio
    except ImportError as exc:  # pragma: no cover - optional proprietary format
        raise RuntimeError(
            "mikeio is required; install this package with the 'mike' extra"
        ) from exc

    source = Path(input_dir)
    stems = dfs2_stems()
    missing = [stem for stem in stems if not (source / f"{stem}.dfs2").is_file()]
    if missing:
        preview = ", ".join(f"{name}.dfs2" for name in missing[:5])
        raise FileNotFoundError(
            f"missing {len(missing)} of {len(stems)} DFS2 files; first: {preview}"
        )

    first = mikeio.read(source / f"{stems[0]}.dfs2")
    first_values = np.asarray(first[item_name][0].values)
    if first_values.ndim != 2:
        raise ValueError(f"expected a 2-D DFS2 item, got {first_values.shape}")

    destination = Path(output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + ".part")
    target = np.lib.format.open_memmap(
        temporary,
        mode="w+",
        dtype=np.dtype(dtype),
        shape=(*first_values.shape, len(stems)),
    )
    target[:, :, 0] = np.nan_to_num(first_values)
    for index, stem in enumerate(stems[1:], start=1):
        dataset = mikeio.read(source / f"{stem}.dfs2")
        values = np.asarray(dataset[item_name][0].values)
        if values.shape != first_values.shape:
            raise ValueError(
                f"{stem}.dfs2 has shape {values.shape}, expected {first_values.shape}"
            )
        target[:, :, index] = np.nan_to_num(values)
    target.flush()
    del target
    temporary.replace(destination)
    return destination

