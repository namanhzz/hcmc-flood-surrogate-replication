import numpy as np
import pytest

from hcmc_flood_surrogate.data import make_demo_cube
from hcmc_flood_surrogate.predict import predict_map


def test_predict_map_smoke(tmp_path):
    cube = make_demo_cube(tmp_path / "demo.npy", rows=5, columns=4)
    output, count = predict_map(
        cube,
        tmp_path / "map.npy",
        model_name="DT",
        tide_m=1.5,
        rain_mm=65.0,
        limit=2,
        seed=11,
    )
    grid = np.load(output)
    assert grid.shape == (5, 4)
    assert count == 2
    assert np.count_nonzero(grid) <= 2
    assert np.all(grid >= 0)


def test_classifier_map_is_rejected(tmp_path):
    cube = make_demo_cube(tmp_path / "demo.npy", rows=4, columns=4)
    with pytest.raises(ValueError, match="not valid for LDA/NB"):
        predict_map(cube, tmp_path / "map.npy", model_name="LDA", limit=1)

