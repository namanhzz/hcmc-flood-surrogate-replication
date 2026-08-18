"""The nine estimator constructors from Code Ocean release v1."""

from __future__ import annotations

from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import AdaBoostRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from .constants import MODEL_ORDER


def make_model(
    short_name: str,
    *,
    mlp_max_iter: int = 10_000,
    random_state: int | None = None,
):
    """Construct one model with release defaults.

    Passing `random_state=None` is faithful to v1. Supplying a seed is an
    opt-in deterministic extension for experiments and CI.
    """

    name = short_name.upper()
    constructors = {
        "AB": lambda: AdaBoostRegressor(random_state=random_state),
        "DT": lambda: DecisionTreeRegressor(random_state=random_state),
        "GP": lambda: GaussianProcessRegressor(random_state=random_state),
        "KNN": KNeighborsRegressor,
        "LDA": LinearDiscriminantAnalysis,
        "NB": GaussianNB,
        "NN": lambda: MLPRegressor(
            max_iter=mlp_max_iter, random_state=random_state
        ),
        "RF": lambda: RandomForestRegressor(random_state=random_state),
        "SVM": SVR,
    }
    if name not in constructors:
        raise ValueError(f"unknown model {short_name!r}; choose from {MODEL_ORDER}")
    return constructors[name]()


def validate_model_names(names: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    normalized = tuple(name.upper() for name in names)
    unknown = [name for name in normalized if name not in MODEL_ORDER]
    if unknown:
        raise ValueError(f"unknown model(s): {', '.join(unknown)}")
    return normalized


def is_classifier_surrogate(name: str) -> bool:
    return name.upper() in {"LDA", "NB"}

