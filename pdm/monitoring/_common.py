"""Helpers shared by the opt-in sensor diagnostics."""
from dataclasses import asdict
import math
from numbers import Real

import numpy as np
import pandas as pd


def finite_real(value, name: str) -> float:
    """Validate a configuration value as a finite real number (not a bool)."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(f"{name} must be a finite real number")
    try:
        number = float(value)
    except (OverflowError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite real number") from exc
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite real number")
    return number


def reading(value) -> float | None:
    """Return a finite float for a telemetry reading, else None.

    Timestamps, booleans, complex and missing values are not analog amplitudes.
    Numeric strings from telemetry ingestion are accepted.
    """
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (Real, str)):
        return None
    try:
        number = float(value)
    except (ValueError, OverflowError):
        return None
    return number if math.isfinite(number) else None


def normalize_reading(value):
    """Keep explicit nulls (None) distinct from invalid amplitudes ("invalid").

    The public detectors coerce numerically; this avoids turning timestamps,
    complex values or booleans into apparently valid amplitudes.
    """
    missing = pd.isna(value)
    if isinstance(missing, (bool, np.bool_)) and missing:
        return None
    number = reading(value)
    return number if number is not None else "invalid"


_RESULT_PROPERTIES = (
    "unusable_fraction", "rail_fraction", "dropout_fraction",
    "violation_fraction", "n_measurement", "ongoing", "ongoing_dropout",
    "ongoing_sustained", "intermittent_suspected", "sustained_suspected",
    "low_alarm_suspected", "high_alarm_suspected",
)


def result_details(result) -> dict:
    """JSON-compatible dict of a diagnostic result, with derived properties."""
    details = asdict(result)
    # dataclasses.asdict omits public derived fields.
    for attr in _RESULT_PROPERTIES:
        if hasattr(result, attr):
            details[attr] = getattr(result, attr)
    if hasattr(result, "severity"):
        details["severity"] = result.severity.value
    return details
