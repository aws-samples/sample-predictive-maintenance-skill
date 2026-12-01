"""Offline qualification of bounded edge monitoring and inference compatibility."""

import json
import logging
from dataclasses import asdict
from pathlib import Path
import sys
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from pdm.monitoring import capture_baseline
from pdm.monitoring.edge import EdgeSensorMonitor


def config(**overrides):
    return dict(window_samples=6, warmup_samples=3, report_every=2,
                max_gap_seconds=2, flatlines={"i": {
                    "tolerance": 0, "min_consecutive_samples": 3,
                }}, **overrides) if not overrides else {
                    **config(), **overrides,
                }


def test_bounded_window_cadence_and_raw_input_unchanged():
    monitor = EdgeSensorMonitor(config())
    raw = {"i": 7, "unconfigured": 123}
    reports = [monitor.observe(raw, t) for t in range(12)]
    assert raw == {"i": 7, "unconfigured": 123}
    assert [r["accepted_since_reset"] for r in reports if r] == [3, 5, 7, 9, 11]
    assert [r["window_samples"] for r in reports if r] == [3, 5, 6, 6, 6]
    assert reports[-2]["diagnostics"]["flatlines"][0]["ongoing"]
    assert set(monitor._rows[0]) == {"i"}


def test_gaps_nonincreasing_clock_and_explicit_reset():
    monitor = EdgeSensorMonitor(config())
    assert monitor.observe({"i": 1}, 0) is None
    assert monitor.observe({"i": 1}, 1) is None
    assert monitor.observe({"i": 1}, 10) is None
    assert monitor.observe({"i": 1}, 10) is None
    assert monitor.observe({"i": 1}, 11) is None
    assert monitor.observe({"i": 1}, 12)["accepted_since_reset"] == 3
    monitor.reset()
    assert monitor.observe({"i": 1}, 13) is None


def test_all_six_diagnostics_and_strict_json():
    baseline = asdict(capture_baseline(pd.DataFrame({"i": [1., 2., 3.]}), ["i"])[0])
    monitor = EdgeSensorMonitor(config(
        baselines=[baseline], min_samples=2,
        saturation={"adc": {"lower_limit": 0, "upper_limit": 4095,
                             "min_consecutive_samples": 3}},
        current_loops={"loop": {"low_alarm_ma": 3.6, "low_measurement_ma": 3.8,
                                 "nominal_min_ma": 4, "nominal_max_ma": 20,
                                 "high_measurement_ma": 20.5, "high_alarm_ma": 21,
                                 "min_consecutive_samples": 3}},
        dropouts={"gap": {"min_recovered_episodes": 2, "sustained_run_samples": 3}},
        plausibility={"power": {"relation": "dc_power", "measured": "p",
                               "inputs": ["v", "i"], "absolute_tolerance": 1,
                               "relative_tolerance": 0, "min_consecutive_samples": 3}},
    ))
    for t in range(3):
        report = monitor.observe({"i": 2, "v": 24, "p": 99, "adc": 4095,
                                  "loop": 22, "gap": None}, t)
    d = report["diagnostics"]
    assert d["availability"][0]["status"] == "available"
    assert d["flatlines"][0]["ongoing"]
    assert d["saturation"][0]["ongoing"]
    assert d["current_loops"][0]["ongoing"]
    assert d["dropouts"][0]["ongoing_sustained"]
    assert d["plausibility"][0]["ongoing"]
    json.dumps(report, allow_nan=False)


def test_missing_keys_nulls_invalid_values_and_zero():
    monitor = EdgeSensorMonitor(config(flatlines={}, dropouts={
        "missing": {"min_recovered_episodes": 2, "sustained_run_samples": 3},
        "i": {"min_recovered_episodes": 2, "sustained_run_samples": 3},
    }))
    for t, raw in enumerate([{"i": 0}, {}, {"i": True}]):
        report = monitor.observe(raw, t)
    missing, present = report["diagnostics"]["dropouts"]
    assert missing["status"] == "missing_column"
    assert (present["n_valid"], present["n_missing"], present["n_invalid"]) == (1, 1, 1)


@pytest.mark.parametrize("changes", [
    {"window_samples": 0}, {"warmup_samples": 7}, {"report_every": True},
    {"max_gap_seconds": np.inf}, {"max_gap_seconds": 0},
    {"flatlines": {}}, {"unknown": 1},
    {"flatlines": {"i": {"tolerance": 0, "min_consecutive_samples": 7}}},
])
def test_invalid_config(changes):
    with pytest.raises(ValueError):
        EdgeSensorMonitor(config(**changes))


@pytest.fixture
def component_module(monkeypatch):
    # The deployed component runs main.py from its own directory.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "edge_component"))
    import main
    return main


class Source:
    name = "test-source"
    def __init__(self, events):
        self.events = iter(events)
        self.continuity_token = None
        self.stopped = False
    def start(self):
        pass
    def read(self, timeout):
        try:
            self.continuity_token, value = next(self.events)
        except StopIteration:
            component = self.component
            component.stop()
            return None
        return value
    def stop(self):
        self.stopped = True


def _run(module, events, monitor_config, monkeypatch):
    source = Source(events)
    component = module.EdgeInferenceComponent(Path("."), source, 1, True,
                                                  monitoring_config=monitor_config)
    source.component = component
    component.load_model = Mock()
    component.setup_ipc = Mock()
    component.predict = Mock(side_effect=lambda raw: {"predictions": dict(raw)})
    component.publish_prediction = Mock()
    ticks = iter(range(100))
    monkeypatch.setattr(module.time, "monotonic", lambda: next(ticks))
    component.run()
    assert source.stopped
    return component


def test_local_loop_preserves_prediction_payload_and_resets_boundaries(component_module, monkeypatch, caplog):
    events = [(0, {"i": 7}), (0, {"i": 7}), (1, {"i": 7}),
              (1, {"i": 7}), (1, None), (1, {"i": 7}), (1, {"i": 7}),
              (1, {"i": 7})]
    with caplog.at_level(logging.INFO):
        enabled = _run(component_module, events, config(), monkeypatch)
    disabled = _run(component_module, events, None, monkeypatch)
    assert enabled.predict.call_args_list == disabled.predict.call_args_list
    assert enabled.publish_prediction.call_args_list == disabled.publish_prediction.call_args_list
    reports = [json.loads(rec.message.split("Sensor health: ", 1)[1])
               for rec in caplog.records if rec.message.startswith("Sensor health: ")]
    assert len(reports) == 1
    assert reports[0]["diagnostics"]["flatlines"][0]["ongoing"]


def test_monitor_failure_does_not_suppress_predictions(component_module, monkeypatch):
    source = Source([(0, {"i": 7})])
    component = component_module.EdgeInferenceComponent(Path("."), source, 1, True,
                                                           monitoring_config=config())
    source.component = component
    component.load_model = Mock()
    component.setup_ipc = Mock()
    component.predict = Mock(return_value={"predictions": {"x": 1}})
    component.publish_prediction = Mock()
    component.monitor.observe = Mock(side_effect=RuntimeError("diagnostic failure"))
    component.run()
    component.predict.assert_called_once_with({"i": 7})
    component.publish_prediction.assert_called_once_with({"predictions": {"x": 1}})
    assert source.stopped


def test_csv_replay_continuity_token_follows_delivered_rows(component_module, tmp_path):
    path = tmp_path / "unused.csv"
    source = component_module.CsvReplaySource(path)
    source._queue.put(({"i": 1}, 0))
    source._queue.put(({"i": 2}, 0))
    source._queue.put(({"i": 1}, 1))
    assert source.read(0) == {"i": 1} and source.continuity_token == 0
    assert source.read(0) == {"i": 2} and source.continuity_token == 0
    assert source.read(0) == {"i": 1} and source.continuity_token == 1
    assert source.read(0) is None


def test_greengrass_whole_number_floats_are_accepted():
    raw = config()
    raw.update(window_samples=6.0, warmup_samples=3.0, report_every=2.0)
    raw["flatlines"] = {"i": {"tolerance": 0, "min_consecutive_samples": 3.0}}
    monitor = EdgeSensorMonitor(raw)
    assert monitor.window_samples == 6
    with pytest.raises(ValueError, match="window_samples"):
        EdgeSensorMonitor({**raw, "window_samples": 6.5})


def test_max_gap_below_inference_interval_fails_startup(component_module):
    source = Source([])
    with pytest.raises(ValueError, match="inference interval"):
        component_module.EdgeInferenceComponent(
            Path("."), source, 60, True, monitoring_config=config(max_gap_seconds=15))
    component_module.EdgeInferenceComponent(
        Path("."), source, 60, True, monitoring_config=config(max_gap_seconds=150))


def test_monitor_is_exported_from_package():
    from pdm.monitoring import EdgeSensorMonitor as exported
    assert exported is EdgeSensorMonitor
