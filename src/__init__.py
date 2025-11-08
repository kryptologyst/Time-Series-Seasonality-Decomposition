"""
Time Series Analysis Package

A comprehensive toolkit for time series analysis including decomposition,
forecasting, anomaly detection, and visualization.
"""

__version__ = "1.0.0"
__author__ = "Time Series Analysis Team"

from .data_utils import DataLoader, SyntheticDataGenerator, load_config, preprocess_data
from .models import (
    TimeSeriesDecomposer, TimeSeriesForecaster, DeepLearningForecaster,
    AnomalyDetector, check_stationarity
)
from .visualization import TimeSeriesVisualizer, InteractiveVisualizer, create_summary_dashboard

__all__ = [
    "DataLoader",
    "SyntheticDataGenerator", 
    "load_config",
    "preprocess_data",
    "TimeSeriesDecomposer",
    "TimeSeriesForecaster",
    "DeepLearningForecaster",
    "AnomalyDetector",
    "check_stationarity",
    "TimeSeriesVisualizer",
    "InteractiveVisualizer",
    "create_summary_dashboard"
]
