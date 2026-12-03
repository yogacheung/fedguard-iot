"""Detection subpackage."""
from .drift import AdaptiveThresholdCalibrator, DriftStatus, PageHinkleyDriftDetector

__all__ = [
    "AdaptiveThresholdCalibrator",
    "DriftStatus",
    "PageHinkleyDriftDetector",
]

try:
    from .autoencoder import AnomalyDetector, AnomalyResult, IoTAutoencoder

    __all__.extend(["IoTAutoencoder", "AnomalyDetector", "AnomalyResult"])
except ImportError:
    pass
