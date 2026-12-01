"""Monitoring module: drift detection and opt-in sensor diagnostics.

Diagnostics report observable telemetry symptoms, not confirmed hardware
faults. See pdm/monitoring/README.md for guidance on each check.
"""

from pdm.monitoring.drift import (
    detect_drift, DriftReport, DriftSeverity, SensorHealthResult, SensorHealthStatus,
)
from pdm.monitoring.baseline import capture_baseline, save_baseline, load_baseline
from pdm.monitoring.flatline import (
    detect_flatlines, FlatlineConfig, FlatlineResult, FlatlineStatus,
)
from pdm.monitoring.saturation import (
    detect_saturation, SaturationConfig, SaturationResult, SaturationStatus,
)
from pdm.monitoring.current_loop import (
    detect_current_loop, classify_current, CurrentBand, CurrentLoopConfig,
    CurrentLoopResult, CurrentLoopStatus,
)
from pdm.monitoring.dropout import (
    detect_dropouts, DropoutConfig, DropoutResult, DropoutStatus,
)
from pdm.monitoring.plausibility import (
    check_plausibility, PlausibilityConfig, PlausibilityResult, PlausibilityStatus,
    Relation,
)
from pdm.monitoring.edge import EdgeSensorMonitor  # after the diagnostics it imports

__all__ = [
    "EdgeSensorMonitor",
    "detect_drift",
    "DriftReport",
    "DriftSeverity",
    "SensorHealthResult",
    "SensorHealthStatus",
    "capture_baseline",
    "save_baseline",
    "load_baseline",
    "detect_flatlines",
    "FlatlineConfig",
    "FlatlineResult",
    "FlatlineStatus",
    "detect_saturation",
    "SaturationConfig",
    "SaturationResult",
    "SaturationStatus",
    "detect_current_loop",
    "classify_current",
    "CurrentBand",
    "CurrentLoopConfig",
    "CurrentLoopResult",
    "CurrentLoopStatus",
    "detect_dropouts",
    "DropoutConfig",
    "DropoutResult",
    "DropoutStatus",
    "check_plausibility",
    "PlausibilityConfig",
    "PlausibilityResult",
    "PlausibilityStatus",
    "Relation",
]
