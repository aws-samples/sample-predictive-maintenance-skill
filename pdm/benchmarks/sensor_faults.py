"""Reproducible synthetic sensor diagnostic benchmark (no model training).

Usage: python -m pdm.benchmarks.sensor_faults --seeds 0 1 2
Reports case-level detection and control-window false alarms, not hardware
diagnostic accuracy or sample-level classifier metrics.
"""

import argparse
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
import json
from numbers import Integral

import numpy as np
import pandas as pd

from pdm.monitoring import (
    CurrentLoopConfig, CurrentLoopStatus, DropoutConfig, FlatlineConfig,
    FlatlineStatus, PlausibilityConfig, PlausibilityStatus, Relation,
    SaturationConfig, SaturationStatus, SensorHealthStatus,
    capture_baseline, check_plausibility, detect_current_loop, detect_drift,
    detect_dropouts, detect_flatlines, detect_saturation,
)


WINDOW_SAMPLES = 48
WARMUP_SAMPLES = 12
ONSET_SAMPLE = 16  # zero-based row position
PERSISTENCE = 4
DEFAULT_SEEDS = (0, 1, 2)


@dataclass(frozen=True)
class Scenario:
    name: str
    diagnostic: str
    clean: pd.DataFrame
    faulted: pd.DataFrame
    onset_sample: int | None  # None: whole-window schema fault


@dataclass(frozen=True)
class CaseResult:
    seed: int
    scenario: str
    diagnostic: str
    onset_sample: int | None
    control_alert: bool
    premature_alert: bool
    detected: bool
    first_alert_sample: int | None
    latency_samples: int | None


def _seed(value: int) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Integral) or value < 0:
        raise ValueError("seeds must be nonnegative integers")
    return int(value)


def _normal(seed: int) -> pd.DataFrame:
    """Independent sensor readouts from a simple synthetic DC circuit.

    Independent small measurement errors are added to ideal physical values.
    This is a toy acquisition model, not a calibrated plant simulation.
    """
    rng = np.random.default_rng(_seed(seed))
    t = np.arange(WINDOW_SAMPLES)
    voltage = 24 + 0.8 * np.sin(t * 0.45)
    resistance = 12 + 0.2 * np.cos(t * 0.25)
    current = voltage / resistance
    temperature = 40 + 0.6 * np.sin(t * 0.4)
    noise = lambda scale: rng.normal(0, scale, len(t))
    return pd.DataFrame({
        "voltage_v": voltage + noise(0.01),
        "current_a": current + noise(0.002),
        "power_w": voltage * current + noise(0.03),
        "resistance_ohm": resistance + noise(0.005),
        "temperature_a_c": temperature + noise(0.02),
        "temperature_b_c": temperature + noise(0.02),
        "adc_code": np.rint(2048 + 900 * np.sin(t * 0.6) + noise(2)),
        "loop_ma": 12 + 4 * np.sin(t * 0.35) + noise(0.02),
    })


def make_scenarios(seed: int) -> list[Scenario]:
    """Paired deterministic controls and faults with explicit ground truth."""
    clean = _normal(seed)
    cases = []
    start = ONSET_SAMPLE
    stop = start + 12

    def add(name, diagnostic, column, value, end=stop):
        faulted = clean.copy(deep=True)
        faulted.iloc[start:end, faulted.columns.get_loc(column)] = value
        cases.append(Scenario(name, diagnostic, clean.copy(deep=True), faulted, start))

    cases.append(Scenario("missing_channel", "availability", clean.copy(deep=True),
                          clean.drop(columns=["current_a"]), None))
    add("unusable_samples", "availability", "current_a", np.nan)
    add("stuck_at", "flatline", "current_a", clean["current_a"].iloc[start - 1])
    add("upper_rail", "saturation", "adc_code", 4095)
    add("lower_rail", "saturation", "adc_code", 0)
    # Isolated rail hits are not sustained runs; the optional occupancy
    # criterion detects a high fraction over the accumulated window.
    add("repeated_clipping", "clipping", "adc_code",
        np.tile([4095, 2048, 0, 2048], 6), end=start + 24)
    add("loop_low_alarm", "current_loop", "loop_ma", 0)
    add("loop_high_alarm", "current_loop", "loop_ma", 22)
    add("intermittent_dropout", "dropout", "current_a",
        [np.nan, 2.0, np.nan, 2.0, np.nan, 2.0], end=start + 6)
    add("sustained_dropout", "dropout", "current_a", np.nan)
    add("dc_power_bias", "dc_power", "power_w", clean["power_w"].iloc[start:stop].to_numpy() + 12)
    add("resistance_bias", "ohms_law", "resistance_ohm",
        clean["resistance_ohm"].iloc[start:stop].to_numpy() + 3)
    add("redundant_sensor_bias", "redundant", "temperature_a_c",
        clean["temperature_a_c"].iloc[start:stop].to_numpy() + 3)
    return cases


def _detectors(seed: int) -> dict[str, Callable[[pd.DataFrame], bool]]:
    # Baselines are constructed independently of the evaluation windows.
    # Only sensor availability status is scored, not KS distribution drift.
    reference = _normal(seed + 1_000_003)
    baselines = capture_baseline(reference, ["current_a"])
    flatline = {"current_a": FlatlineConfig(0.0, PERSISTENCE)}
    saturation = {"adc_code": SaturationConfig(0, 4095, PERSISTENCE)}
    clipping = {"adc_code": SaturationConfig(
        0, 4095, PERSISTENCE, rail_fraction_threshold=0.20
    )}
    loop = {"loop_ma": CurrentLoopConfig.ne43_example(PERSISTENCE)}
    dropout = {"current_a": DropoutConfig(3, PERSISTENCE)}
    power = {"power": PlausibilityConfig(
        Relation.DC_POWER, "power_w", ("voltage_v", "current_a"), 1, 0.05, PERSISTENCE
    )}
    ohms = {"ohms": PlausibilityConfig(
        Relation.OHMS_LAW, "voltage_v", ("resistance_ohm", "current_a"), 0.1, 0.02, PERSISTENCE
    )}
    redundant = {"redundant": PlausibilityConfig(
        Relation.REDUNDANT, "temperature_a_c", ("temperature_b_c",), 0.3, 0, PERSISTENCE
    )}

    def availability(data):
        report = detect_drift(data, baselines, min_samples=8, max_unusable_fraction=0.10)
        return report.sensor_health_results[0].status in {
            SensorHealthStatus.MISSING_COLUMN, SensorHealthStatus.NO_VALID_SAMPLES,
            SensorHealthStatus.INSUFFICIENT_SAMPLES, SensorHealthStatus.DEGRADED,
        }

    def dropout_alert(data):
        result = detect_dropouts(data, dropout)[0]
        return result.intermittent_suspected or result.sustained_suspected

    def plausibility(data, config):
        return check_plausibility(data, config)[0].status == PlausibilityStatus.SUSPECTED_INCONSISTENCY

    return {
        "availability": availability,
        "flatline": lambda data: detect_flatlines(data, flatline)[0].status
        == FlatlineStatus.SUSPECTED_FLATLINE,
        "saturation": lambda data: detect_saturation(data, saturation)[0].status
        == SaturationStatus.SUSPECTED_SATURATION,
        "clipping": lambda data: detect_saturation(data, clipping)[0].status
        == SaturationStatus.SUSPECTED_SATURATION,
        "current_loop": lambda data: detect_current_loop(data, loop)[0].status
        == CurrentLoopStatus.SUSPECTED_ALARM,
        "dropout": dropout_alert,
        "dc_power": lambda data: plausibility(data, power),
        "ohms_law": lambda data: plausibility(data, ohms),
        "redundant": lambda data: plausibility(data, redundant),
    }


def _first_alert(data: pd.DataFrame, alert: Callable[[pd.DataFrame], bool]) -> int | None:
    for end in range(WARMUP_SAMPLES, len(data) + 1):
        if alert(data.iloc[:end]):
            return end - 1
    return None


def evaluate_case(
    seed: int, case: Scenario, alert: Callable[[pd.DataFrame], bool]
) -> CaseResult:
    """Score first alert on observed prefixes, or once for a schema fault."""
    if case.onset_sample is None:
        control_alert = bool(alert(case.clean))
        detected = bool(alert(case.faulted))
        return CaseResult(seed, case.name, case.diagnostic, None, control_alert,
                          False, detected, None, None)
    control_alert = _first_alert(case.clean, alert) is not None
    first = _first_alert(case.faulted, alert)
    premature = first is not None and first < case.onset_sample
    detected = first is not None and not premature
    latency = first - case.onset_sample if detected else None
    return CaseResult(seed, case.name, case.diagnostic, case.onset_sample,
                      control_alert, premature, detected, first, latency)


def _summarize(results: Sequence[CaseResult]) -> dict:
    n = len(results)
    latencies = [case.latency_samples for case in results if case.latency_samples is not None]
    detected = sum(case.detected for case in results)
    false_alarms = sum(case.control_alert for case in results)
    premature = sum(case.premature_alert for case in results)
    return {
        "fault_cases": n,
        "detected_cases": detected,
        "detection_rate": detected / n if n else None,
        "control_windows": n,
        "control_false_alarms": false_alarms,
        "control_false_alarm_rate": false_alarms / n if n else None,
        "premature_alert_cases": premature,
        "latency_case_count": len(latencies),
        "median_latency_samples": float(np.median(latencies)) if latencies else None,
        "max_latency_samples": max(latencies) if latencies else None,
    }


def run_benchmark(seeds: Sequence[int] = DEFAULT_SEEDS) -> dict:
    """Return a JSON-compatible, deterministic report; no files or cloud calls."""
    seeds = tuple(_seed(seed) for seed in seeds)
    if not seeds or len(seeds) != len(set(seeds)):
        raise ValueError("provide at least one seed, without duplicates")
    results = []
    for seed in seeds:
        detectors = _detectors(seed)
        for case in make_scenarios(seed):
            results.append(evaluate_case(seed, case, detectors[case.diagnostic]))
    names = sorted({case.scenario for case in results})
    return {
        "schema_version": 1,
        "seeds": list(seeds),
        "window_samples": WINDOW_SAMPLES,
        "warmup_samples": WARMUP_SAMPLES,
        "summary": _summarize(results),
        "by_scenario": {name: _summarize([case for case in results if case.scenario == name])
                        for name in names},
        "cases": [asdict(case) for case in results],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    args = parser.parse_args()
    try:
        report = run_benchmark(args.seeds)
    except ValueError as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
