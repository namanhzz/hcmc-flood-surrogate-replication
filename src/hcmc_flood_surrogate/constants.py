"""Constants frozen from the article and Code Ocean release v1."""

from __future__ import annotations

MODEL_ORDER = ("AB", "DT", "GP", "KNN", "LDA", "NB", "NN", "RF", "SVM")
MODEL_LONG_NAMES = {
    "AB": "AdaBoost",
    "DT": "Decision Tree",
    "GP": "Gaussian Process",
    "KNN": "K Nearest Neighbors",
    "LDA": "Linear Discriminant Analysis",
    "NB": "Naive Bayes",
    "NN": "Neural Network",
    "RF": "Random Forest",
    "SVM": "Support Vector Machine",
}

METRIC_ORDER = ("R2", "MAE", "MSE", "RMSE", "MedAE", "MaxE", "EV")
TABLE_METRICS = METRIC_ORDER[:-1]

GRID_SHAPE = (1107, 1513)
SCENARIO_COUNT = 806
MASK_TIDE_M = 2.0
MASK_RAIN_MM = 200.0
MASK_MIN_DEPTH_M = 0.01

CAPSULE_ID = "98a64cad-b03b-4d0b-a635-1f975089e75c"
CAPSULE_SLUG = "5145834"
CAPSULE_VERSION = "v1.0"
CAPSULE_FILES_BASE = (
    "https://files.codeocean.com/files/verified/"
    f"{CAPSULE_ID}_{CAPSULE_VERSION}"
)

UPSTREAM_ASSETS = {
    "score": {
        "path": "data/processed_data/score_data.csv",
        "size": 126_441_475,
        "license": "CC BY-NC-SA 4.0",
    },
    "inundation": {
        "path": "data/processed_data/inundation_data.npy",
        "size": 5_399_848_712,
        "license": "CC BY-NC-SA 4.0",
    },
    "background": {
        "path": "data/processed_data/background.png",
        "size": 921_605,
        "license": "CC BY-NC-SA 4.0",
    },
    "calibration": {
        "path": "data/processed_data/calibration_data.csv",
        "size": 827,
        "license": "CC BY-NC-SA 4.0",
    },
    "validation": {
        "path": "data/processed_data/validation_data.csv",
        "size": 1_393,
        "license": "CC BY-NC-SA 4.0",
    },
}

EXPECTED_TABLE1 = {
    "R2": (0.954, 0.992, 0.997, 0.993, 0.696, 0.811, 0.995, 0.996, 0.918),
    "MAE": (2.923, 0.768, 0.535, 0.700, 4.741, 3.318, 0.723, 0.484, 2.778),
    "MSE": (15.477, 2.778, 1.643, 2.371, 97.079, 61.952, 2.335, 1.277, 34.691),
    "RMSE": (3.591, 1.471, 0.885, 1.308, 8.605, 6.970, 1.143, 0.973, 4.714),
    "MedAE": (2.515, 0.299, 0.320, 0.281, 1.774, 1.089, 0.396, 0.154, 1.064),
    "MaxE": (10.424, 8.010, 5.216, 6.989, 33.343, 35.218, 5.294, 5.699, 20.293),
}

