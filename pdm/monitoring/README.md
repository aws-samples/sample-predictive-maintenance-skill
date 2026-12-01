# Monitoring and sensor diagnostics

`pdm.monitoring` checks the telemetry that feeds a deployed model. Every
check is opt-in: none is wired into training or the SageMaker/edge inference
handlers. Each reports observable symptoms, not a confirmed hardware fault,
and each needs per-channel configuration based on the instrumentation. Run
them on a window of raw telemetry before imputation or zero-filling.

| Check | Question it answers | API | Guide |
|---|---|---|---|
| Distribution drift and sensor availability | Did a channel disappear, become mostly unusable, or shift its distribution? | `detect_drift` | [`pdm/README.md`](../README.md#sensor-availability-and-distribution-drift-monitoring) |
| Flatline | Is a channel stuck at, or near, one value? | `detect_flatlines` | [flatline.md](flatline.md) |
| Saturation | Does a channel sit at its lower or upper measurement rail? | `detect_saturation` | [saturation.md](saturation.md) |
| 4-20 mA current loop | Is a transmitter in a low or high alarm band? | `detect_current_loop` | [current_loop.md](current_loop.md) |
| Dropout | Are there recurring short or sustained gaps in valid readings? | `detect_dropouts` | [dropout.md](dropout.md) |
| Plausibility | Do synchronized measurements agree with P = V x I or V = R x I? | `check_plausibility` | [plausibility.md](plausibility.md) |

All public names are importable from `pdm.monitoring`, for example
`from pdm.monitoring import detect_flatlines, FlatlineConfig`.

For reproducible synthetic fault scenarios and detection/false-alarm/latency
metrics, see [sensor_fault_benchmark.md](sensor_fault_benchmark.md).
