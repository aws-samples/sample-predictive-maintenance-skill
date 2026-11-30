"""Helpers shared by the opt-in sensor diagnostics."""
import math
from numbers import Real

import numpy as np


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
