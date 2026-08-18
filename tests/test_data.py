import numpy as np

from hcmc_flood_surrogate.data import (
    continuous_target_cm,
    load_cube,
    make_demo_cube,
    score_target_cm,
    selected_points,
)


def test_target_transforms_match_release():
    depth = np.array([0.0, 0.0099, 0.0101, 0.1239, np.nan])
    np.testing.assert_array_equal(score_target_cm(depth), [0, 0, 1, 12, 0])
    np.testing.assert_allclose(
        continuous_target_cm(depth), [0.0, 0.99, 1.01, 12.39, 0.0]
    )


def test_demo_cube_round_trip_and_mask(tmp_path):
    path = make_demo_cube(tmp_path / "demo.npy", rows=6, columns=5)
    cube = load_cube(path)
    assert cube.shape == (6, 5, 806)
    points = selected_points(cube)
    assert 0 < len(points) <= 30

