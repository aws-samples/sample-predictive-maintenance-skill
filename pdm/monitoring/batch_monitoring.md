# Optional sensor diagnostics during batch inference

The reusable `BatchInferencePipeline` can run configured sensor diagnostics
on raw long-format telemetry before aggregation or feature engineering.
Existing callers remain unchanged unless they supply a monitoring configuration.

```python
from pdm.deployment.sensor_monitoring import BatchSensorMonitoringConfig
from pdm.monitoring import FlatlineConfig, SaturationConfig, DropoutConfig

config = BatchSensorMonitoringConfig(
    timestamp_col="sample_timestamp",
    max_gap="2s",
    flatlines={"motor_current_a": FlatlineConfig(0.01, 5)},
    saturation={"adc_code": SaturationConfig(0, 4095, 5)},
    dropouts={"motor_current_a": DropoutConfig(3, 10)},
)

# MyPipeline is your existing BatchInferencePipeline subclass.
pipeline = MyPipeline("input-bucket", "output-bucket", monitoring_config=config)
predictions = pipeline.run("2026-01-02")
report = pipeline.last_sensor_health_report
```

The same configuration also accepts `current_loops` and `plausibility`
mappings and a tuple of raw-channel `baselines` for availability monitoring.
The availability check uses the sensor-health portion of detect_drift;
distribution drift is not emitted by this adapter. All thresholds are
instrumentation-specific, including the maximum acceptable inter-sample gap.
Do not use aggregated model-feature baselines as raw-channel references.

## Input and ordering contract

The input is the existing long-format batch telemetry: entity identifier
(default `device_id`), `sensor_name`, `sample_value` and an explicitly
configured acquisition timestamp column. Timestamp strings and datetimes
are normalized to UTC; naive timestamps are assumed UTC. Numeric epoch
values must be converted by the caller. Duplicate device/channel/timestamp
observations and ambiguous identifiers are rejected rather than averaged.
Identifiers are normalized to strings as in the existing batch aggregator,
with collisions rejected. Only devices observed in the supplied rows are
reported; absent devices require a separate inventory check.

For each device, single-channel diagnostics sort that channel's own
observations and split consecutive-run checks when the gap exceeds
`max_gap`. Unrelated sensors' timestamps do not create artificial dropouts.
Availability summarizes the whole observed channel window. A configured
channel that is absent has a missing-column result; a present channel with
null samples remains distinguishable. No missing expected timestamp rows
are reconstructed.

Plausibility rules align only their required channels at exactly equal
timestamps. Missing cells in that union are unusable and break runs.
There is no interpolation, resampling, nearest-neighbor join or implicit
synchronization. Split acquisition sessions before passing data if distinct
sessions can occur within the configured maximum gap; no session identifier
is inferred. Do not configure cross-channel rules for signals whose
timestamp equality does not establish meaningful synchronization.

## Input schema

The adapter expects the long format used by `load_telemetry_window` and
`aggregate_telemetry`: `entity_col` (default `device_id`), `sensor_name`,
`sample_value` and the configured `timestamp_col`. A subclass that overrides
`load_telemetry_window` with a different schema must supply these columns
(or run monitoring itself via `monitor_batch_telemetry`); otherwise the run
raises a missing-columns error, or is skipped with `monitoring_fail_open`.

## Output and failure contract

The JSON-compatible report contains one entry per observed device, with
diagnostic names, segment start/end timestamps, and underlying diagnostic
results and public flags. Absent channels have no segment bounds. Reports
are not equipment diagnoses or safety interlocks. Counts and flags reflect
the analyzed segment, not elapsed time or a device-wide health verdict.

The pure `monitor_batch_telemetry(telemetry, config, entity_col=...)` API
can also run without AWS or inference. The pipeline stores the report in
`last_sensor_health_report` and adds the prediction date. It resets that
attribute at the start of every run. With valid input, diagnostic alerts
never suppress or alter predictions. Existing prediction columns, return
type, feature engineering and S3 prediction key are unchanged. No report
is automatically uploaded; callers may persist it separately under their
own output-bucket permissions. The input bucket remains read-only.

Invalid monitoring inputs or configuration raise explicitly before
aggregation rather than silently returning a misleading report, and the
run stops. Pass `monitoring_fail_open=True` to continue with predictions
instead: the report stays `None`, the failure is printed and recorded in
`last_sensor_health_error`, and the attribute is reset on every run. When monitoring is disabled, the
legacy path has no timestamp requirement or monitoring work. A report
generated successfully can remain available if a subsequent prediction or
upload fails; its presence does not establish successful inference.

The adapter operates on in-memory telemetry. It does not deploy AWS
resources or add a streaming monitor. Qualification uses synthetic
telemetry and mocked cloud/model calls; actual plant and S3/SageMaker
runtime qualification is separate.
