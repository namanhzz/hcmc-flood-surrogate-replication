import csv

import numpy as np

from hcmc_flood_surrogate.benchmark import BenchmarkSettings, benchmark_cube
from hcmc_flood_surrogate.data import make_demo_cube
from hcmc_flood_surrogate.metrics import stream_legacy_means


def test_small_benchmark_writes_release_layout(tmp_path):
    cube_path = make_demo_cube(tmp_path / "demo.npy", rows=5, columns=4)
    output = tmp_path / "scores.csv"
    settings = BenchmarkSettings(
        models=("DT", "KNN"), repetitions=2, test_size=0.3, seed=7
    )
    path, count = benchmark_cube(
        cube_path,
        output,
        settings=settings,
        limit=2,
        chunk_size=1,
    )
    assert path == output
    assert count == 2
    with output.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    assert len(rows) == 2
    assert len(rows[0]) == 19  # point,row,column + 2 * (name + 7 metrics)
    assert rows[0][3] == "DT"
    assert rows[0][11] == "KNN"
    parsed_rows, means = stream_legacy_means([output], models=("DT", "KNN"))
    assert parsed_rows == 2
    assert means["DT"].shape == (7,)
    assert np.isfinite(means["KNN"]).all()

