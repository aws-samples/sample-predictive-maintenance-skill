"""Synthetic electronic diagnostic benchmark reproducibility and scoring tests."""

import json

import numpy as np
import pandas as pd
import pytest

from pdm.benchmarks.sensor_faults import (
    ONSET_SAMPLE, WARMUP_SAMPLES, WINDOW_SAMPLES, Scenario,
    evaluate_case, make_scenarios, run_benchmark,
)


def test_scenarios_are_reproducible_and_do_not_modify_controls():
    first, second = make_scenarios(7), make_scenarios(7)
    assert len(first) == 13
    assert len({case.name for case in first}) == len(first)
    for a, b in zip(first, second):
        pd.testing.assert_frame_equal(a.clean, b.clean)
        pd.testing.assert_frame_equal(a.faulted, b.faulted)
        assert len(a.clean) == len(a.faulted) == WINDOW_SAMPLES
        if a.onset_sample is not None:
            pd.testing.assert_frame_equal(a.clean.iloc[:a.onset_sample],
                                          a.faulted.iloc[:a.onset_sample])
            assert not a.clean.equals(a.faulted)
        else:
            assert "current_a" not in a.faulted
            pd.testing.assert_frame_equal(a.clean.drop(columns=["current_a"]), a.faulted)
    first[0].clean.iloc[0, 0] = -999
    assert first[1].clean.iloc[0, 0] != -999
    assert not make_scenarios(8)[0].clean.equals(second[0].clean)


def _toy(onset=ONSET_SAMPLE):
    control = pd.DataFrame({"x": np.zeros(WINDOW_SAMPLES)})
    fault = control.copy()
    fault.loc[onset:, "x"] = 1
    return Scenario("toy", "toy", control, fault, onset)


def test_latency_prefix_scoring_and_no_lookahead():
    case = _toy()
    lengths = []

    def alert(prefix):
        lengths.append(len(prefix))
        return prefix["x"].sum() >= 4

    result = evaluate_case(0, case, alert)
    assert result.detected and not result.control_alert and not result.premature_alert
    assert result.first_alert_sample == ONSET_SAMPLE + 3
    assert result.latency_samples == 3
    assert lengths[:WINDOW_SAMPLES-WARMUP_SAMPLES+1] == list(range(WARMUP_SAMPLES, WINDOW_SAMPLES+1))
    assert lengths[-1] == ONSET_SAMPLE + 4


def test_miss_and_premature_alert_are_not_successes():
    case = _toy()
    miss = evaluate_case(0, case, lambda _: False)
    assert not miss.detected and miss.latency_samples is None
    early = evaluate_case(0, case, lambda _: True)
    assert early.control_alert and early.premature_alert
    assert not early.detected and early.latency_samples is None
    assert early.first_alert_sample == WARMUP_SAMPLES - 1


def test_schema_fault_has_no_sample_latency():
    case = make_scenarios(0)[0]
    result = evaluate_case(0, case, lambda data: "current_a" not in data)
    assert result.detected and not result.control_alert
    assert result.first_alert_sample is None and result.latency_samples is None


@pytest.mark.parametrize("seeds", [[], [0, 0], [-1], [True], [1.5]])
def test_invalid_seeds(seeds):
    with pytest.raises(ValueError):
        run_benchmark(seeds)


def test_actual_diagnostics_benchmark_and_strict_json():
    report = run_benchmark([0, 1])
    assert report == run_benchmark([0, 1])
    assert json.loads(json.dumps(report, allow_nan=False)) == report
    summary = report["summary"]
    assert summary["fault_cases"] == summary["control_windows"] == 26
    # Fixed toy fixtures serve as a regression gate, not a field accuracy claim.
    assert summary["detected_cases"] == 26
    assert summary["control_false_alarms"] == summary["premature_alert_cases"] == 0
    assert summary["latency_case_count"] == 24
    assert summary["detection_rate"] == 1
    assert summary["control_false_alarm_rate"] == 0
    assert report["by_scenario"]["missing_channel"]["median_latency_samples"] is None
    # Stuck-at holds the last pre-fault value, which contributes the first
    # observation of the four-sample flatline run. Three injected readings
    # therefore trigger an alert two sample positions after onset.
    assert report["by_scenario"]["stuck_at"]["median_latency_samples"] == 2
    for case in report["cases"]:
        if case["scenario"] == "stuck_at":
            assert case["first_alert_sample"] == ONSET_SAMPLE + 2
    assert report["by_scenario"]["upper_rail"]["median_latency_samples"] == 3
    assert report["by_scenario"]["loop_low_alarm"]["median_latency_samples"] == 3
    assert report["by_scenario"]["intermittent_dropout"]["median_latency_samples"] == 5
    assert report["by_scenario"]["dc_power_bias"]["median_latency_samples"] == 3
    assert all(case["latency_samples"] is None or case["latency_samples"] >= 0
               for case in report["cases"])


def test_default_seed_summary_matches_documented_results():
    """Guards the published synthetic results against silent drift."""
    summary = run_benchmark((0, 1, 2))["summary"]
    assert summary["fault_cases"] == summary["detected_cases"] == 39
    assert summary["control_false_alarms"] == 0
    assert summary["premature_alert_cases"] == 0
    assert summary["latency_case_count"] == 36
    assert summary["median_latency_samples"] == 3
    assert summary["max_latency_samples"] == 8
