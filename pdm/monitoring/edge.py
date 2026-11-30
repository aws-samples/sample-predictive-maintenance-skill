"""Bounded, opt-in sensor monitoring for one edge acquisition stream.

Uses receipt order and monotonic receipt times, not reconstructed acquisition
timestamps. No MQTT, inference, or filesystem operations are performed here.
"""

from collections import deque
from collections.abc import Mapping
from dataclasses import asdict
import math
from numbers import Integral, Real

import numpy as np
import pandas as pd

from pdm.monitoring import (
    CurrentLoopConfig, DropoutConfig, FlatlineConfig, PlausibilityConfig,
    Relation, SaturationConfig, check_plausibility, detect_current_loop,
    detect_drift, detect_dropouts, detect_flatlines, detect_saturation,
)
from pdm.monitoring._common import reading
from pdm.monitoring.baseline import FeatureBaseline


def _positive_integer(value, name):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral)
            or value < 1):
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


def _positive_real(value, name):
    if (isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
            or not math.isfinite(value) or value <= 0):
        raise ValueError(f"{name} must be finite and positive")
    return float(value)


def _mapping(value, name):
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be an object")
    return value


def _normalize(value):
    missing = pd.isna(value)
    if isinstance(missing, (bool, np.bool_)) and missing:
        return None
    number = reading(value)
    return number if number is not None else "invalid"


def _details(result):
    out = asdict(result)
    for attr in (
        "unusable_fraction", "rail_fraction", "dropout_fraction",
        "violation_fraction", "n_measurement", "ongoing", "ongoing_dropout",
        "ongoing_sustained", "intermittent_suspected", "sustained_suspected",
        "low_alarm_suspected", "high_alarm_suspected",
    ):
        if hasattr(result, attr):
            out[attr] = getattr(result, attr)
    if hasattr(result, "severity"):
        out["severity"] = result.severity.value
    return out


class EdgeSensorMonitor:
    """Evaluate configured checks on a bounded rolling window of raw readings.

    One instance is for one device and one source stream. All channels within
    a reading must be synchronized by the source for plausibility checks.
    The first report is emitted at warmup_samples, then every report_every
    accepted readings, independent of the model prediction outcome.
    """

    def __init__(self, config: Mapping):
        config = _mapping(config, "monitoring config")
        allowed = {
            "window_samples", "warmup_samples", "report_every",
            "max_gap_seconds", "baselines", "min_samples",
            "max_unusable_fraction", "flatlines", "saturation",
            "current_loops", "dropouts", "plausibility",
        }
        if set(config) - allowed:
            raise ValueError("unknown sensor monitoring configuration keys")
        for key in ("window_samples", "warmup_samples", "report_every", "max_gap_seconds"):
            if key not in config:
                raise ValueError(f"missing monitoring configuration: {key}")
        self.window_samples = _positive_integer(config["window_samples"], "window_samples")
        self.warmup_samples = _positive_integer(config["warmup_samples"], "warmup_samples")
        self.report_every = _positive_integer(config["report_every"], "report_every")
        self.max_gap_seconds = _positive_real(config["max_gap_seconds"], "max_gap_seconds")
        if self.warmup_samples > self.window_samples:
            raise ValueError("warmup_samples must not exceed window_samples")
        self.min_samples = _positive_integer(config.get("min_samples", 30), "min_samples")
        fraction = config.get("max_unusable_fraction", 0.10)
        if (isinstance(fraction, (bool, np.bool_)) or not isinstance(fraction, Real)
                or not 0 <= fraction <= 1):
            raise ValueError("max_unusable_fraction must be between 0 and 1")
        self.max_unusable_fraction = float(fraction)

        baseline_data = config.get("baselines", [])
        if not isinstance(baseline_data, list):
            raise ValueError("baselines must be an array")
        self.baselines = []
        for raw in baseline_data:
            baseline = FeatureBaseline(**_mapping(raw, "baseline"))
            if (not isinstance(baseline.name, str) or not baseline.name.strip()
                    or isinstance(baseline.n_samples, bool)
                    or not isinstance(baseline.n_samples, Integral)
                    or baseline.n_samples < 1
                    or not all(isinstance(v, Real) and not isinstance(v, bool)
                               and math.isfinite(v) for v in
                               (baseline.mean, baseline.std, baseline.min, baseline.max))
                    or baseline.std < 0 or baseline.min > baseline.max):
                raise ValueError("invalid raw-channel baseline")
            self.baselines.append(baseline)
        names = [b.name for b in self.baselines]
        if len(names) != len(set(names)):
            raise ValueError("duplicate baseline channel")
        if self.baselines and self.min_samples > self.window_samples:
            raise ValueError("min_samples must not exceed window_samples")

        self.checks = []
        columns = set(names)
        for name, cls, detector in (
            ("flatlines", FlatlineConfig, detect_flatlines),
            ("saturation", SaturationConfig, detect_saturation),
            ("current_loops", CurrentLoopConfig, detect_current_loop),
            ("dropouts", DropoutConfig, detect_dropouts),
            ("plausibility", PlausibilityConfig, check_plausibility),
        ):
            rules = {}
            for key, raw in _mapping(config.get(name, {}), name).items():
                if not isinstance(key, str) or not key.strip():
                    raise ValueError("diagnostic names must be nonempty strings")
                args = dict(_mapping(raw, key))
                if cls is PlausibilityConfig:
                    args["relation"] = Relation(args["relation"])
                    if not isinstance(args["inputs"], (list, tuple)):
                        raise ValueError("plausibility inputs must be an array")
                    args["inputs"] = tuple(args["inputs"])
                rule = cls(**args)
                if cls is DropoutConfig:
                    needed = max(rule.sustained_run_samples,
                                 2 * rule.min_recovered_episodes + 1)
                else:
                    needed = rule.min_consecutive_samples
                if needed > self.window_samples:
                    raise ValueError(f"{key}: diagnostic threshold exceeds window capacity")
                rules[key] = rule
                if cls is PlausibilityConfig:
                    columns.update((rule.measured, *rule.inputs))
                else:
                    columns.add(key)
            if rules:
                self.checks.append((name, rules, detector))
        if not columns:
            raise ValueError("configure at least one sensor diagnostic")
        self.columns = tuple(sorted(columns))
        self._rows = deque(maxlen=self.window_samples)
        self._last_receipt = None
        self._accepted = 0

    def reset(self):
        """Discard continuity at timeout, session boundary or restart."""
        self._rows.clear()
        self._last_receipt = None
        self._accepted = 0

    def observe(self, sample: Mapping, received_at: float) -> dict | None:
        """Accept one raw sample; return a report only at the configured cadence.

        A receipt gap greater than max_gap_seconds or a non-increasing
        receipt time starts a fresh window. Missing keys remain absent if
        never observed in the window; otherwise absent cells are null.
        """
        sample = _mapping(sample, "sample")
        if (isinstance(received_at, (bool, np.bool_)) or not isinstance(received_at, Real)
                or not math.isfinite(received_at)):
            raise ValueError("received_at must be a finite monotonic receipt time")
        if self._last_receipt is not None:
            delta = received_at - self._last_receipt
            if delta <= 0 or delta > self.max_gap_seconds:
                self.reset()
        self._last_receipt = float(received_at)
        self._rows.append({key: _normalize(sample[key])
                           for key in self.columns if key in sample})
        self._accepted += 1
        if (self._accepted < self.warmup_samples
                or (self._accepted - self.warmup_samples) % self.report_every):
            return None

        # Explicit index preserves row count even if every sample is empty.
        data = pd.DataFrame(list(self._rows), index=range(len(self._rows)), dtype=object)
        results = {}
        if self.baselines:
            report = detect_drift(
                data, self.baselines, min_samples=self.min_samples,
                max_unusable_fraction=self.max_unusable_fraction,
            )
            results["availability"] = [_details(r) for r in report.sensor_health_results]
        for name, rules, detector in self.checks:
            results[name] = [_details(r) for r in detector(data, rules)]
        return {
            "schema_version": 1,
            "window_samples": len(self._rows),
            "accepted_since_reset": self._accepted,
            "diagnostics": results,
        }
