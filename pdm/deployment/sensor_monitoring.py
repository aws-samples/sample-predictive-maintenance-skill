"""Opt-in monitoring of long-format raw batch telemetry.

No cloud calls, aggregation, interpolation or model-feature changes occur here.
Single-channel runs use their own timestamps; physical checks use an exact
timestamp union of only the required channels, with absent cells unusable.
"""

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta
import math
from numbers import Integral, Real

import numpy as np
import pandas as pd

from pdm.monitoring import (
    CurrentLoopConfig, DropoutConfig, FlatlineConfig, PlausibilityConfig,
    SaturationConfig, check_plausibility, detect_current_loop, detect_drift,
    detect_dropouts, detect_flatlines, detect_saturation,
)
from pdm.monitoring._common import reading
from pdm.monitoring.baseline import FeatureBaseline


def _name(value):
    return isinstance(value, str) and bool(value.strip())


@dataclass(frozen=True)
class BatchSensorMonitoringConfig:
    """Instrumentation-specific checks; only configured checks are evaluated.

    timestamp_col must identify actual acquisition timestamps. max_gap
    specifies the largest permitted interval within a continuous run.
    Baselines refer to raw channels, not aggregated model features.
    """

    timestamp_col: str
    max_gap: str | timedelta | pd.Timedelta
    baselines: tuple[FeatureBaseline, ...] = ()
    flatlines: Mapping[str, FlatlineConfig] = field(default_factory=dict)
    saturation: Mapping[str, SaturationConfig] = field(default_factory=dict)
    current_loops: Mapping[str, CurrentLoopConfig] = field(default_factory=dict)
    dropouts: Mapping[str, DropoutConfig] = field(default_factory=dict)
    plausibility: Mapping[str, PlausibilityConfig] = field(default_factory=dict)
    min_samples: int = 30
    max_unusable_fraction: float = 0.10

    def __post_init__(self):
        if not _name(self.timestamp_col):
            raise ValueError("timestamp_col must be a nonempty string")
        if not isinstance(self.max_gap, (str, timedelta, pd.Timedelta)):
            raise ValueError("max_gap must be an explicit positive duration")
        try:
            gap = pd.Timedelta(self.max_gap)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError("max_gap must be an explicit positive duration") from exc
        if pd.isna(gap) or gap <= pd.Timedelta(0):
            raise ValueError("max_gap must be an explicit positive duration")
        object.__setattr__(self, "max_gap", gap)
        if (isinstance(self.min_samples, (bool, np.bool_))
                or not isinstance(self.min_samples, Integral) or self.min_samples < 1):
            raise ValueError("min_samples must be a positive integer")
        fraction = self.max_unusable_fraction
        if (isinstance(fraction, (bool, np.bool_)) or not isinstance(fraction, Real)
                or not 0 <= fraction <= 1):
            raise ValueError("max_unusable_fraction must be between 0 and 1")
        if not isinstance(self.baselines, tuple):
            raise TypeError("baselines must be a tuple of FeatureBaseline values")
        names = []
        for baseline in self.baselines:
            if not isinstance(baseline, FeatureBaseline):
                raise TypeError("baselines must contain FeatureBaseline values")
            if (not _name(baseline.name)
                    or isinstance(baseline.n_samples, (bool, np.bool_))
                    or not isinstance(baseline.n_samples, Integral)
                    or baseline.n_samples < 1
                    or not all(math.isfinite(v) for v in
                               (baseline.mean, baseline.std, baseline.min, baseline.max))
                    or baseline.std < 0 or baseline.min > baseline.max):
                raise ValueError("baselines must have valid raw-channel statistics")
            names.append(baseline.name)
        if len(names) != len(set(names)):
            raise ValueError("baseline channel names must be unique")
        for attr, cls in (
            ("flatlines", FlatlineConfig), ("saturation", SaturationConfig),
            ("current_loops", CurrentLoopConfig), ("dropouts", DropoutConfig),
            ("plausibility", PlausibilityConfig),
        ):
            mapping = getattr(self, attr)
            if not isinstance(mapping, Mapping):
                raise TypeError(f"{attr} must be a mapping")
            if any(not _name(key) or not isinstance(value, cls)
                   for key, value in mapping.items()):
                raise ValueError(f"{attr} requires nonempty names and {cls.__name__} values")
            object.__setattr__(self, attr, dict(mapping))
        if not any((self.baselines, self.flatlines, self.saturation,
                    self.current_loops, self.dropouts, self.plausibility)):
            raise ValueError("configure at least one sensor diagnostic")


def _normalize_reading(value):
    # Preserve explicit nulls separately from invalid amplitudes. The public
    # drift/flatline APIs use numeric coercion; avoid converting timestamps,
    # complex values or booleans into apparently valid amplitudes.
    missing = pd.isna(value)
    if isinstance(missing, (bool, np.bool_)) and missing:
        return None
    number = reading(value)
    return number if number is not None else "invalid"


def _segments(wide, gap):
    if wide.empty:
        yield wide
        return
    cuts = np.flatnonzero(np.asarray(wide.index[1:] - wide.index[:-1] > gap)) + 1
    for start, end in zip([0, *cuts], [*cuts, len(wide)]):
        yield wide.iloc[start:end]


def _record(check, name, window, result):
    details = asdict(result)
    # Include public derived fields that dataclasses.asdict does not include.
    for attr in (
        "unusable_fraction", "rail_fraction", "dropout_fraction",
        "violation_fraction", "n_measurement", "ongoing", "ongoing_dropout",
        "ongoing_sustained", "intermittent_suspected", "sustained_suspected",
        "low_alarm_suspected", "high_alarm_suspected",
    ):
        if hasattr(result, attr):
            details[attr] = getattr(result, attr)
    if hasattr(result, "severity"):
        details["severity"] = result.severity.value
    return {
        "check": check,
        "name": name,
        "start": window.index[0].isoformat() if len(window) else None,
        "end": window.index[-1].isoformat() if len(window) else None,
        "result": details,
    }


def _channel_frame(channels, name):
    if name not in channels:
        return pd.DataFrame()
    return channels[name].to_frame(name)


def _device_report(rows, config):
    channels = {}
    for name, group in rows.groupby("sensor_name", sort=False, observed=True):
        # Object dtype preserves the distinction between null and invalid.
        channels[name] = pd.Series(
            [_normalize_reading(value) for value in group["sample_value"]],
            index=pd.DatetimeIndex(group["_time"]), dtype=object,
        ).sort_index()

    records = []
    for baseline in config.baselines:
        # Availability is a window-level check, not a consecutive-run check.
        wide = _channel_frame(channels, baseline.name)
        report = detect_drift(wide, [baseline], min_samples=config.min_samples,
                              max_unusable_fraction=config.max_unusable_fraction)
        records.append(_record("availability", baseline.name, wide,
                               report.sensor_health_results[0]))

    for check, mapping, detector in (
        ("flatline", config.flatlines, detect_flatlines),
        ("saturation", config.saturation, detect_saturation),
        ("current_loop", config.current_loops, detect_current_loop),
        ("dropout", config.dropouts, detect_dropouts),
    ):
        for name, rule in mapping.items():
            wide = _channel_frame(channels, name)
            for segment in _segments(wide, config.max_gap):
                result = detector(segment, {name: rule})[0]
                records.append(_record(check, name, segment, result))

    for name, rule in config.plausibility.items():
        required = (rule.measured, *rule.inputs)
        present = [channels[col].rename(col) for col in required if col in channels]
        # Do not use unrelated sensors' timestamps or nearest-neighbor joins.
        wide = pd.concat(present, axis=1).sort_index() if present else pd.DataFrame()
        if any(col not in wide.columns for col in required):
            result = check_plausibility(wide, {name: rule})[0]
            records.append(_record("plausibility", name, wide, result))
        else:
            for segment in _segments(wide, config.max_gap):
                result = check_plausibility(segment, {name: rule})[0]
                records.append(_record("plausibility", name, segment, result))
    return records


def monitor_batch_telemetry(
    telemetry: pd.DataFrame, config: BatchSensorMonitoringConfig,
    entity_col: str = "device_id",
) -> dict:
    """Return a JSON-compatible report for observed devices, without mutation.

    Reject ambiguous identifiers, invalid timestamps and duplicate
    device/channel/timestamp observations. No implicit resampling, filling
    or deduplication. Timestamp strings/datetimes are normalized to UTC;
    naive timestamps are interpreted as UTC. Numeric epochs are unsupported.
    """
    if not isinstance(config, BatchSensorMonitoringConfig):
        raise TypeError("config must be a BatchSensorMonitoringConfig")
    columns = [entity_col, "sensor_name", "sample_value", config.timestamp_col]
    if len(set(columns)) != len(columns) or not telemetry.columns.is_unique:
        raise ValueError("monitoring requires distinct, unique input columns")
    missing = [col for col in columns if col not in telemetry.columns]
    if missing:
        raise ValueError(f"missing monitoring columns: {missing}")

    # Internal names cannot collide with caller-selected column names.
    rows = telemetry.loc[:, columns].copy()
    rows.columns = ["_entity", "sensor_name", "sample_value", "_time"]
    if rows["_entity"].isna().any():
        raise ValueError("device identifiers must not be null")
    original_ids = rows["_entity"].drop_duplicates()
    normalized = original_ids.astype(str)
    if normalized.duplicated().any() or not normalized.map(_name).all():
        raise ValueError("device identifiers must be unambiguous nonempty strings after normalization")
    rows["_entity"] = rows["_entity"].astype(str)
    if not rows["sensor_name"].map(_name).all():
        raise ValueError("sensor names must be nonempty strings")
    if not rows["_time"].map(
        lambda value: isinstance(value, (str, date, datetime, np.datetime64))
    ).all():
        raise ValueError("monitoring timestamps must be datetime values or strings, not numeric epochs")
    rows["_time"] = pd.to_datetime(rows["_time"], format="mixed", errors="coerce", utc=True)
    if rows["_time"].isna().any():
        raise ValueError("monitoring timestamps must be valid")
    if rows.duplicated(["_entity", "sensor_name", "_time"]).any():
        raise ValueError("duplicate device/channel/timestamp observations")

    devices = []
    for entity, group in rows.groupby("_entity", sort=True, observed=True):
        devices.append({
            "entity_id": entity,
            "n_raw_rows": len(group),
            "diagnostics": _device_report(group, config),
        })
    return {
        "schema_version": 1,
        "entity_column": entity_col,
        "timestamp_column": config.timestamp_col,
        "max_gap": str(config.max_gap),
        "devices": devices,
    }
