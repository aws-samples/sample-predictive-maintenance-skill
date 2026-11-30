# Synthetic electronic fault benchmark

Run the opt-in monitoring diagnostics against deterministic synthetic DC
instrumentation windows, without cloud access, external datasets or model
training:

```bash
uv run python -m pdm.benchmarks.sensor_faults --seeds 0 1 2
```

The command writes strict JSON to stdout. Redirect it to a file of your choice
if desired. It does not update the model benchmark baselines or write artifacts
automatically. The Python API is `run_benchmark(seeds)`.

## Scenarios and protocol

Each seed generates a 48-row toy DC circuit and instrumentation trace with
small independent measurement errors. Every injected case has a paired
unaltered control from the same seed. The cases exercise all six monitoring
diagnostics, with separate configurations for rail occupancy and each physical
relationship.

| Diagnostic | Injected scenarios |
|---|---|
| Sensor availability | Missing channel, unusable current readings |
| Flatline | Stuck current measurement |
| Saturation | Upper rail, lower rail, repeated clipping peaks |
| Current loop | Low and high alarm currents |
| Dropout | Repeated recovered short gaps, sustained gap |
| Plausibility | DC power bias, resistance bias, redundant temperature bias |

Temporal faults start at zero-based sample 16. Starting with 12 supplied
samples, the benchmark evaluates successive prefixes only; the first alert
position is the last sample in the triggering prefix. No future observations
are passed to the diagnostic. A stuck-at injection holds the last pre-fault
measurement, so that observation can legitimately contribute to the
qualifying flatline run; latency is still measured from the injection onset.
Missing-column faults are assessed once on the
whole window and have no meaningful sample onset or latency.

The fixed configuration is deliberately transparent in the benchmark source.
For example, sustained diagnostics use four consecutive observations,
availability uses a 10% unusable fraction and minimum eight valid samples,
and recurrent clipping uses an optional 20% rail occupancy threshold.
Availability scores only sensor-health status, not statistical drift; its
reference is generated independently. Intermittent dropout requires three
fully observed recovered short episodes. Plausibility thresholds use both
absolute and relative residual tolerances.

## Metrics

- **Detection rate:** detected injected cases / all injected cases.
- **Control false-alarm rate:** paired control windows with any qualifying
  alert / all paired control windows. This is not a sample-level false-positive
  rate.
- **Premature alerts:** cases where the first prefix alert precedes the known
  fault onset. These are not counted as successful detections.
- **Latency:** first qualifying alert position minus onset position, in
  samples, only for successfully detected temporal cases. Schema faults,
  premature alerts and misses have null latency. The report includes the
  latency denominator, median and maximum.

The summary and per-scenario results include counts and denominators. The
case-level records include the seed, known onset, first alert position and
control outcome. Paired controls are reused across related scenarios, so
counts must not be treated as independent statistical trials.

## Limits

This is a small, synthetic, targeted diagnostic regression benchmark, not
a calibrated electrical plant model, real-world accuracy estimate or
machine-learning benchmark. The target diagnostic for each scenario is
selected in advance; the benchmark does not score cross-diagnostic alarm
attribution or prove that a reported symptom identifies a particular physical
fault. Thresholds and injected amplitudes are illustrative and must not be
used as hardware settings. Realistic measurement noise, operating states,
sampling gaps, field failure prevalence and hardware-in-the-loop testing
require separate evaluation. The latency measures expanding-window sample
detection, not CPU runtime, streaming performance or elapsed time.
