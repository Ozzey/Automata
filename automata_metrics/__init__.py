"""Timed-automata verification of robotic task completion from one successful reference."""

from .automaton import AutomatonState, AutomatonTransition, DurationStats, Guard, TimedAutomaton
from .config import load_config
from .dataset import Dataset, Execution
from .distances import METRIC_KEYS, AutomataDistance, DistanceResult
from .pipeline import AutomatonFactory, build_dataset

__version__ = "1.0.0"

__all__ = [
    "AutomataDistance",
    "AutomatonFactory",
    "AutomatonState",
    "AutomatonTransition",
    "Dataset",
    "DistanceResult",
    "DurationStats",
    "Execution",
    "Guard",
    "METRIC_KEYS",
    "TimedAutomaton",
    "build_dataset",
    "load_config",
]
