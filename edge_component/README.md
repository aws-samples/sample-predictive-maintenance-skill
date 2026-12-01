# PdM Edge Inference Component

AWS IoT Greengrass component for running predictive maintenance inference on edge devices. Publishes predictions to AWS IoT Core via MQTT.

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│  Edge Device                                             │
│                                                          │
│  ┌──────────────┐     ┌──────────────┐     ┌─────────┐ │
│  │ SensorSource │────►│ PDM Model    │────►│ IoT Core│ │
│  │ (pluggable)  │     │ (.predict()) │     │ (MQTT)  │ │
│  └──────────────┘     └──────────────┘     └─────────┘ │
└─────────────────────────────────────────────────────────┘
```

The component has three parts:
1. **Sensor Source** — provides sensor readings (pluggable interface)
2. **PDM Model** — runs inference using the standard `pdm` library
3. **Publisher** — sends predictions to IoT Core (or stdout in local mode)

## Quick Start (Local Testing)

```bash
# 1. Prepare model and data (done by deploy_edge.sh in production)
cp -r <trained-model-dir> edge_component/model/
cp -r pdm/ edge_component/pdm/
python scripts/extract_device_data.py --input data/raw_test.csv --output edge_component/data/device_sensors.csv

# 2. Run locally
cd edge_component
python main.py --local --model-dir ./model --source csv --csv-path ./data/device_sensors.csv --interval 5
```

## Sensor Sources

The component uses a pluggable sensor source interface. A source produces sensor readings (one dict per reading) that the model consumes.

### Built-in Sources

| Source | `--source` | Description |
|--------|-----------|-------------|
| CSV Replay | `csv` | Replays rows from a CSV file at a fixed interval. Loops forever. |

### Selecting a Source

```bash
# CSV replay (default)
python main.py --local --model-dir ./model --source csv --csv-path ./data/sensors.csv --interval 30
```

On Greengrass, the source type and parameters come from the component configuration in `recipe.yaml`.

---

## Implementing a Custom Sensor Source

To connect the component to a real sensor (OPC-UA, MQTT, Modbus, serial, REST API, etc.), implement the `SensorSource` interface.

### Step 1: Create a new file in `sensor_sources/`

```python
# sensor_sources/opcua_source.py
from sensor_sources.base import SensorSource


class OpcuaSource(SensorSource):
    """Reads sensor values from an OPC-UA server."""

    def __init__(self, endpoint: str, node_ids: list[str], interval: float = 1.0):
        self.endpoint = endpoint
        self.node_ids = node_ids
        self.interval = interval
        self._client = None

    @property
    def name(self) -> str:
        return "opcua"

    def start(self) -> None:
        from opcua import Client
        self._client = Client(self.endpoint)
        self._client.connect()

    def read(self, timeout: float) -> dict | None:
        import time
        time.sleep(self.interval)
        values = {}
        for node_id in self.node_ids:
            node = self._client.get_node(node_id)
            values[node_id] = node.get_value()
        return values

    def stop(self) -> None:
        if self._client:
            self._client.disconnect()
```

### Step 2: Register it in `sensor_sources/__init__.py`

```python
from sensor_sources.base import SensorSource
from sensor_sources.csv_replay import CsvReplaySource
from sensor_sources.opcua_source import OpcuaSource  # add this

__all__ = ["SensorSource", "CsvReplaySource", "OpcuaSource"]
```

### Step 3: Add it to `main.py`'s `_build_source()`

```python
def _build_source(source_type: str, args, base: Path) -> SensorSource:
    if source_type == "csv":
        csv_path = args.csv_path or _find_sensor_csv(base / "data")
        return CsvReplaySource(csv_path=csv_path, interval=args.interval)
    elif source_type == "opcua":
        return OpcuaSource(
            endpoint=args.opcua_endpoint,
            node_ids=args.opcua_nodes,
            interval=args.interval,
        )
    ...
```

### The `SensorSource` Interface

```python
class SensorSource(ABC):

    @property
    def name(self) -> str:
        """Human-readable name for logging."""
        ...

    def start(self) -> None:
        """Initialize connections. Called once before the inference loop."""
        ...

    def read(self, timeout: float) -> dict | None:
        """Return the next reading as {feature_name: value}, or None on timeout."""
        ...

    def stop(self) -> None:
        """Clean up. Called once when the component shuts down. Must be idempotent."""
        ...
```

### Contract

| Method | Called | Expected behavior |
|--------|--------|-------------------|
| `start()` | Once, before loop | Open connections, start background threads. Raise on failure. |
| `read(timeout)` | Repeatedly | Return `dict[str, float]` or `None`. Must not block longer than `timeout`. |
| `stop()` | Once, on shutdown | Close connections. Safe to call multiple times. |

### Reading Format

`read()` must return a dict mapping **feature names** to **numeric values**:

```python
{
    "air_temp": 300.1,
    "process_temp": 310.5,
    "rot_speed": 1503,
    "torque": 40.2,
    "tool_wear": 108,
    "type_encoded": 1
}
```

- Keys should match the model's expected features (from `model/metadata.json["feature_names"]`)
- Extra keys are ignored
- Missing keys are filled with 0
- Values must be numeric (int or float)

### Example Implementations

| Use case | Source | Notes |
|----------|--------|-------|
| Demo/testing | `CsvReplaySource` | Replays a CSV file in a loop |
| Industrial equipment | OPC-UA client | See `opcua_source.py` example above |
| MQTT broker | Local MQTT subscriber | Subscribe to sensor topic, buffer last reading |
| Modbus RTU/TCP | Modbus client | Poll register addresses at interval |
| REST API | HTTP polling | GET endpoint, parse JSON response |
| Serial port | pyserial reader | Read from /dev/ttyUSB0, parse protocol |
| Greengrass local pub/sub | IPC subscriber | Receive from another Greengrass component |

---

## Output Format

Each prediction published to IoT Core is a JSON object:

```json
{
  "device_id": "pdm-edge-001",
  "timestamp": 1722345678.123,
  "formulation": "classification",
  "predictions": {
    "machine_failure_pred": 0,
    "machine_failure_proba": 0.047
  },
  "status": "success"
}
```

The `predictions` field depends on the model formulation:

| Formulation | Fields |
|-------------|--------|
| `anomaly_detection` | `anomaly_score`, `is_anomaly` |
| `classification` | `machine_failure_pred`, `machine_failure_proba` |
| `multilabel` | `{label}_pred`, `{label}_proba` (per label) |
| `rul` | `RUL_pred` |
| `survival` | Survival function values |

## Greengrass Deployment

See `infrastructure/edge/README.md` for CDK deployment and `scripts/deploy_edge.sh` for automated deployment.


## Optional local sensor health monitoring

The inference component can evaluate the existing six electronics diagnostics
on raw readings before model feature alignment or zero-fill. This is disabled
by default. Use a JSON file with `--sensor-monitoring-config` for local replay,
or set the Greengrass component's `SensorMonitoring` configuration object to
the same structure (empty object disables monitoring).

```json
{
  "window_samples": 120,
  "warmup_samples": 10,
  "report_every": 10,
  "max_gap_seconds": 150,
  "flatlines": {
    "motor_current_a": {"tolerance": 0.01, "min_consecutive_samples": 5}
  },
  "saturation": {
    "adc_code": {"lower_limit": 0, "upper_limit": 4095, "min_consecutive_samples": 5}
  },
  "dropouts": {
    "motor_current_a": {"min_recovered_episodes": 3, "sustained_run_samples": 10}
  }
}
```

For example, save this object to sensor-monitoring.json and add
`--sensor-monitoring-config sensor-monitoring.json` to the local command.
For Greengrass, merge the object into the existing component configuration
under SensorMonitoring. No changes to the MQTT access policy are required.
The local CLI configuration takes precedence if supplied.

`max_gap_seconds` must be at least the inference interval (60 s by default;
startup fails otherwise, since every sample would reset the window). Greengrass
may deliver whole numbers as floats; integer settings accept them. If the
component configuration cannot be read at startup, a warning is logged and
`SensorMonitoring` is not applied.

Other supported keys are `current_loops`, `plausibility` (relation string and
input column array), and `baselines` (array of raw-channel FeatureBaseline
objects, not aggregated model features), with optional `min_samples` and
`max_unusable_fraction`. Each rule uses the corresponding monitoring
dataclass fields; see [monitoring guides](../pdm/monitoring/README.md).
The availability check emits sensor-health results, not distribution drift.
Example thresholds are illustrative, not hardware recommendations.

The monitor retains only configured channels in a bounded rolling window.
Reports begin after warm-up and recur every configured number of accepted
readings. A source timeout, non-increasing monotonic receipt time, receipt
gap above max_gap_seconds, known continuity-token change or component
restart resets the window. CSV replay provides a continuity token for the
last delivered cycle, so unrelated replay cycles are not joined. Custom
sources can override the optional SensorSource.continuity_token property
when they know the session boundary.

Each source must represent one device and provide synchronized raw
measurements in a single reading for physical plausibility checks. Receipt
times are not acquisition timestamps; queued samples can arrive in bursts.
No resampling or missing timestamp reconstruction is performed. A timeout
resets the diagnostic window rather than fabricating a sensor reading.
An omitted key is missing within a window if that channel was otherwise
observed; a never-observed configured channel remains absent.

Reports are strict JSON in local component logs (stderr in local mode),
with diagnostic results, accepted sample count and window size. They do
not modify the prediction payload, suppress predictions or publish to an
additional MQTT topic. Invalid explicit configuration fails startup;
runtime diagnostic exceptions log an error and reset the window while
inference continues. There is no persistent report store, offline MQTT
delivery guarantee, or hard real-time timing guarantee. Memory is bounded
by the configured window and channel count; each report rescans the window,
so choose cadence and window size for the target hardware. This is
observational monitoring, not a hardware safety interlock.

Offline regression tests use synthetic samples and mocked model/publisher
calls. Actual Greengrass deployment and embedded hardware validation
remain separate.
