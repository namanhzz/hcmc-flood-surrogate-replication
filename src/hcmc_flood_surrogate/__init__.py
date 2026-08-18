"""Method-faithful HCMC urban-flood surrogate replication."""

from .constants import MODEL_ORDER, METRIC_ORDER
from .scenarios import scenario_index, standardized_scenarios, tide_rain_scenarios

__all__ = [
    "MODEL_ORDER",
    "METRIC_ORDER",
    "scenario_index",
    "standardized_scenarios",
    "tide_rain_scenarios",
]

__version__ = "0.1.0"

