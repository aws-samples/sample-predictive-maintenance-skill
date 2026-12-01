"""Batch sensor monitoring contract and isolation tests, without AWS calls."""

import json
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

from pdm.deployment import batch
from pdm.deployment.sensor_monitoring import (
    BatchSensorMonitoringConfig, monitor_batch_telemetry,
)
from pdm.monitoring import (
    CurrentLoopConfig, DropoutConfig, FlatlineConfig, PlausibilityConfig,
    Relation, SaturationConfig, capture_baseline,
)


def config(**kwargs):
    return BatchSensorMonitoringConfig("ts", "2s", **kwargs)


def frame(samples, entity_col="device_id"):
    # (device, sensor, second, reading)
    return pd.DataFrame(
        [(device, sensor, pd.Timestamp("2026-01-01", tz="UTC") + pd.Timedelta(seconds=t), value)
         for device, sensor, t, value in samples],
        columns=[entity_col, "sensor_name", "ts", "sample_value"],
    )


def records(report, entity="a", check=None):
    device = next(d for d in report["devices"] if d["entity_id"] == entity)
    return [d for d in device["diagnostics"] if check is None or d["check"] == check]


def test_device_isolation_gap_splitting_and_sorting():
    rows = [("a", "i", t, 7) for t in [1, 0, 10, 11]]
    rows += [("b", "i", t, 7) for t in [1, 0, 2]]
    data = frame(rows).sample(frac=1, random_state=2)
    before = data.copy(deep=True)
    report = monitor_batch_telemetry(data, config(flatlines={"i": FlatlineConfig(0, 3)}))
    pd.testing.assert_frame_equal(data, before)
    a = records(report, "a")
    assert len(a) == 2
    assert all(r["result"]["status"] == "insufficient_samples" for r in a)
    assert a[0]["start"].endswith("00:00:00+00:00")
    assert records(report, "b")[0]["result"]["status"] == "suspected_flatline"


def test_all_six_checks_and_missing_channel_per_device():
    baselines = tuple(capture_baseline(pd.DataFrame({"i": [1., 2., 3.]}), ["i"]))
    cfg = config(
        baselines=baselines, min_samples=2,
        flatlines={"i": FlatlineConfig(0, 2)},
        saturation={"adc": SaturationConfig(0, 4095, 2)},
        current_loops={"loop": CurrentLoopConfig.ne43_example(2)},
        dropouts={"gap": DropoutConfig(2, 2)},
        plausibility={"power": PlausibilityConfig(Relation.DC_POWER, "p", ("v", "i"), 1, 0, 2)},
    )
    rows = []
    for t in range(4):
        for name, value in (("i", 2), ("adc", 4095), ("loop", 22),
                            ("gap", None), ("p", 70), ("v", 24)):
            rows.append(("a", name, t, value))
    rows += [("b", "unconfigured", t, 5) for t in range(4)]
    report = monitor_batch_telemetry(frame(rows), cfg)
    a = {r["check"]: r["result"] for r in records(report, "a")}
    assert a["availability"]["status"] == "available"
    assert a["flatline"]["status"] == "suspected_flatline"
    assert a["saturation"]["status"] == "suspected_saturation"
    assert a["current_loop"]["status"] == "suspected_alarm"
    assert a["dropout"]["status"] == "no_valid_samples"
    assert a["dropout"]["ongoing_sustained"]
    assert a["plausibility"]["status"] == "suspected_inconsistency"
    assert a["plausibility"]["ongoing"]
    b = {r["check"]: r["result"] for r in records(report, "b")}
    assert b["availability"]["status"] == "missing_column"
    assert b["flatline"]["status"] == "missing_column"
    assert b["plausibility"]["status"] == "missing_columns"
    assert set(b["plausibility"]["missing_columns"]) == {"p", "v", "i"}
    json.dumps(report, allow_nan=False)


def test_asynchronous_channels_do_not_manufacture_synchronization():
    rows = [("a", "v", t, 24) for t in [0, 2, 4]]
    rows += [("a", "i", t, 2) for t in [1, 3, 5]]
    rows += [("a", "p", t, 99) for t in [0, 2, 4]]
    cfg = config(
        flatlines={"v": FlatlineConfig(0, 3)},
        plausibility={"p": PlausibilityConfig(Relation.DC_POWER, "p", ("v", "i"), 1, 0, 2)},
    )
    report = monitor_batch_telemetry(frame(rows), cfg)
    assert records(report, check="flatline")[0]["result"]["longest_flatline_run"] == 3
    result = records(report, check="plausibility")[0]["result"]
    assert result["n_evaluated"] == 0
    assert result["n_unusable"] == 6
    assert result["status"] == "insufficient_samples"


def test_plausibility_runs_break_at_missing_rows_and_timestamp_gaps():
    rows = []
    for t in (0, 1, 2, 3, 20, 21):
        rows += [("a", "a", t, 9)]
        if t != 2:
            rows += [("a", "b", t, 1)]
    # Unrelated samples must not fill temporal gaps in this rule.
    rows += [("a", "other", t, 1) for t in range(4, 20)]
    cfg = config(plausibility={"r": PlausibilityConfig(Relation.REDUNDANT, "a", ("b",), 0, 0, 3)})
    result = records(monitor_batch_telemetry(frame(rows), cfg))
    assert len(result) == 2
    assert all(r["result"]["longest_violation_run"] == 2 for r in result)
    assert all(not r["result"]["ongoing"] for r in result)


def test_missing_invalid_and_zero_remain_distinct():
    rows = [("a", "i", t, v) for t, v in enumerate([0, None, True, 1+2j, pd.Timestamp("2026-01-01"), "0"])]
    cfg = config(dropouts={"i": DropoutConfig(2, 3)})
    result = records(monitor_batch_telemetry(frame(rows), cfg))[0]["result"]
    assert (result["n_valid"], result["n_missing"], result["n_invalid"]) == (2, 1, 3)
    assert result["n_sustained_episodes"] == 1


def test_timezone_normalization_and_custom_entity_column():
    data = frame([("a", "i", 0, 1), ("a", "i", 1, 1)], "asset")
    data["ts"] = ["2026-01-01T01:00:00+01:00", "2026-01-01T00:00:01Z"]
    report = monitor_batch_telemetry(data, config(flatlines={"i": FlatlineConfig(0, 2)}), "asset")
    assert report["entity_column"] == "asset"
    assert records(report)[0]["result"]["ongoing"]


@pytest.mark.parametrize("change,match", [
    ("missing_time", "missing monitoring columns"),
    ("invalid_time", "timestamps must be valid"),
    ("numeric_time", "not numeric epochs"),
    ("duplicate", "duplicate device/channel/timestamp"),
    ("null_device", "must not be null"),
    ("ambiguous_device", "unambiguous"),
    ("blank_sensor", "sensor names"),
    ("duplicate_columns", "unique input columns"),
])
def test_ambiguous_input_is_rejected(change, match):
    data = frame([("a", "i", 0, 1), ("a", "i", 1, 1)])
    if change == "missing_time":
        data = data.drop(columns="ts")
    elif change == "invalid_time":
        data["ts"] = ["bad", "2026-01-01"]
    elif change == "numeric_time":
        data["ts"] = [0, 1]
    elif change == "duplicate":
        data = pd.concat([data, data.iloc[:1]], ignore_index=True)
    elif change == "null_device":
        data["device_id"] = ["a", None]
    elif change == "ambiguous_device":
        data["device_id"] = [1, "1"]
    elif change == "blank_sensor":
        data["sensor_name"] = ["i", ""]
    else:
        data = pd.concat([data, data[["ts"]]], axis=1)
    with pytest.raises(ValueError, match=match):
        monitor_batch_telemetry(data, config(flatlines={"i": FlatlineConfig(0, 2)}))


@pytest.mark.parametrize("gap", ["0s", "-1s", "NaT", "nonsense", 2])
def test_invalid_gap(gap):
    with pytest.raises(ValueError, match="max_gap"):
        BatchSensorMonitoringConfig("ts", gap, flatlines={"i": FlatlineConfig(0, 2)})


def test_no_config_and_empty_telemetry():
    with pytest.raises(ValueError, match="at least one"):
        config()
    report = monitor_batch_telemetry(frame([]), config(dropouts={"i": DropoutConfig(2, 2)}))
    assert report["devices"] == []


class Pipeline(batch.BatchInferencePipeline):
    def load_metadata(self):
        return pd.DataFrame({"device_id": ["a", "b"]})

    def engineer_features(self, data):
        return data.fillna(0)


def test_opt_in_pipeline_preserves_predictions_and_upload_contract(monkeypatch):
    raw = frame([("a", "i", 0, 1), ("a", "i", 1, 1),
                 ("b", "i", 0, 2), ("b", "i", 1, 3)])
    monkeypatch.setattr(batch, "load_telemetry_window", lambda *args: raw.copy())
    predict = Mock(side_effect=lambda _, data: pd.DataFrame({"fault_proba": data["i_mean"] / 10}))
    monkeypatch.setattr(batch, "predict_proba", predict)
    uploads = []
    def upload(path, bucket, key):
        uploads.append((bucket, key, pd.read_csv(path)))
    s3 = Mock()
    s3.upload_file.side_effect = upload
    monkeypatch.setattr(batch.boto3, "client", lambda *args, **kwargs: s3)
    legacy = Pipeline("in", "out")
    enabled = Pipeline("in", "out", monitoring_config=config(flatlines={"i": FlatlineConfig(0, 2)}))
    first = legacy.run("2026-01-02")
    second = enabled.run("2026-01-02")
    pd.testing.assert_frame_equal(first, second)
    pd.testing.assert_frame_equal(predict.call_args_list[0].args[1],
                                  predict.call_args_list[1].args[1])
    assert legacy.last_sensor_health_report is None
    report = enabled.last_sensor_health_report
    assert report["prediction_date"] == "2026-01-02"
    assert records(report, "a")[0]["result"]["ongoing"]
    assert not records(report, "b")[0]["result"]["ongoing"]
    assert len(uploads) == 2
    assert all(bucket == "out" and key == "predictions/20260102/predictions.csv"
               for bucket, key, _ in uploads)
    pd.testing.assert_frame_equal(uploads[0][2], uploads[1][2])


def test_opt_in_schema_failure_is_visible_and_clears_previous_report(monkeypatch):
    raw = frame([("a", "i", 0, 1)]).drop(columns="ts")
    monkeypatch.setattr(batch, "load_telemetry_window", lambda *args: raw)
    predict = Mock()
    monkeypatch.setattr(batch, "predict_proba", predict)
    cloud = Mock()
    monkeypatch.setattr(batch.boto3, "client", cloud)
    enabled = Pipeline("in", "out", monitoring_config=config(flatlines={"i": FlatlineConfig(0, 2)}))
    enabled.last_sensor_health_report = {"stale": True}
    with pytest.raises(ValueError, match="missing monitoring columns"):
        enabled.run("2026-01-02")
    assert enabled.last_sensor_health_report is None
    predict.assert_not_called()
    cloud.assert_not_called()


def test_fail_open_continues_predictions_and_records_error(monkeypatch):
    raw = frame([("a", "i", 0, 1), ("a", "i", 1, 1)])
    bad = raw.drop(columns="ts")
    monkeypatch.setattr(batch, "load_telemetry_window", lambda *args: bad)
    monkeypatch.setattr(batch, "predict_proba",
                        lambda _, data: pd.DataFrame({"fault_proba": data["i_mean"] / 10}))
    s3 = Mock()
    monkeypatch.setattr(batch.boto3, "client", lambda *args, **kwargs: s3)
    pipeline = Pipeline("in", "out", monitoring_fail_open=True,
                        monitoring_config=config(flatlines={"i": FlatlineConfig(0, 2)}))
    predictions = pipeline.run("2026-01-02")
    assert len(predictions) == 1
    assert pipeline.last_sensor_health_report is None
    assert "missing monitoring columns" in pipeline.last_sensor_health_error
    s3.upload_file.assert_called_once()
    # The error is cleared on a subsequent successful run.
    monkeypatch.setattr(batch, "load_telemetry_window", lambda *args: raw.copy())
    pipeline.run("2026-01-02")
    assert pipeline.last_sensor_health_error is None
    assert pipeline.last_sensor_health_report is not None
