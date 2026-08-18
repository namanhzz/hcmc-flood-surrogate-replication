import csv

import numpy as np

from hcmc_flood_surrogate.constants import METRIC_ORDER, MODEL_ORDER
from hcmc_flood_surrogate.metrics import (
    legacy_row,
    score_predictions,
    stream_legacy_means,
)


def test_metrics_order_and_legacy_streaming(tmp_path):
    y_true = np.array([0.0, 1.0, 2.0, 4.0])
    y_pred = np.array([0.0, 1.0, 3.0, 3.0])
    scores = score_predictions(y_true, y_pred)
    assert scores.shape == (len(METRIC_ORDER),)
    assert scores[1] == 0.5
    assert scores[2] == 0.5
    np.testing.assert_allclose(scores[3], np.sqrt(0.5))

    model_scores = {name: scores + index for index, name in enumerate(MODEL_ORDER)}
    path = tmp_path / "legacy.csv"
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(legacy_row(1, 2, 3, model_scores))
        writer.writerow(legacy_row(2, 4, 5, model_scores))
    count, means = stream_legacy_means([path])
    assert count == 2
    # Legacy CSV intentionally freezes each metric at four decimals.
    np.testing.assert_allclose(means["GP"], scores + 2, atol=5e-5, rtol=0)
