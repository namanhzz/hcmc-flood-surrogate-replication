import numpy as np

from hcmc_flood_surrogate.scenarios import (
    dfs2_stems,
    scenario_index,
    standardized_scenarios,
    tide_rain_scenarios,
)


def test_release_scenario_grid_and_order():
    scenarios = tide_rain_scenarios()
    assert scenarios.shape == (806, 2)
    np.testing.assert_array_equal(scenarios[0], [-2.0, 0.0])
    np.testing.assert_array_equal(scenarios[30], [-2.0, 300.0])
    np.testing.assert_array_equal(scenarios[31], [-1.8, 0.0])
    np.testing.assert_array_equal(scenarios[-1], [3.0, 300.0])
    assert scenario_index(2.0, 200.0) == 640


def test_standardization_and_dfs2_names():
    normalized = standardized_scenarios()
    np.testing.assert_allclose(normalized.mean(axis=0), [0.0, 0.0], atol=1e-14)
    np.testing.assert_allclose(normalized.std(axis=0), [1.0, 1.0], atol=1e-14)
    stems = dfs2_stems()
    assert stems[0] == "T-20_R000"
    assert stems[30] == "T-20_R300"
    assert stems[-1] == "T030_R300"

