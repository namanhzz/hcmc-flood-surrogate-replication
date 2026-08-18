"""Generate the exact 806 tide/rain forcing pairs used by release v1."""

from __future__ import annotations

import numpy as np
from sklearn.preprocessing import StandardScaler

from .constants import SCENARIO_COUNT


def tide_rain_scenarios() -> np.ndarray:
    """Return `(tide_m, rain_mm)` with tide in the outer loop.

    Integer counters avoid floating-point drift and mirror the original
    `range(-20, 32, 2)` / `range(0, 310, 10)` implementation.
    """

    rows = [
        (tide_tenths / 10.0, float(rain_mm))
        for tide_tenths in range(-20, 32, 2)
        for rain_mm in range(0, 310, 10)
    ]
    scenarios = np.asarray(rows, dtype=np.float64)
    if scenarios.shape != (SCENARIO_COUNT, 2):
        raise AssertionError(f"unexpected scenario shape: {scenarios.shape}")
    return scenarios


def fitted_scaler() -> StandardScaler:
    """Fit the same global StandardScaler used by the public release."""

    return StandardScaler().fit(tide_rain_scenarios())


def standardized_scenarios() -> np.ndarray:
    """Return standardized tide/rain features with shape `(806, 2)`."""

    scenarios = tide_rain_scenarios()
    return fitted_scaler().transform(scenarios)


def scenario_index(tide_m: float, rain_mm: float) -> int:
    """Return the unique release-order index for a forcing pair."""

    scenarios = tide_rain_scenarios()
    match = np.isclose(scenarios[:, 0], tide_m) & np.isclose(
        scenarios[:, 1], rain_mm
    )
    indices = np.flatnonzero(match)
    if len(indices) != 1:
        raise ValueError(
            f"scenario must be on the release grid: tide={tide_m}, rain={rain_mm}"
        )
    return int(indices[0])


def dfs2_stems() -> list[str]:
    """Return the exact 806 filename stems in processing order."""

    return [
        f"T{str(tide_tenths).zfill(3)}_R{str(rain_mm).zfill(3)}"
        for tide_tenths in range(-20, 32, 2)
        for rain_mm in range(0, 310, 10)
    ]

