"""Explicit ego-frame exclusion bounds; these are not camera calibration evidence."""

from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path


FORMAT = "dashsplat-body-envelope-v1"
ENVIRONMENT_VARIABLE = "BODY_ENVELOPE_CONFIG"


@dataclass(frozen=True)
class BodyEnvelope:
    x_min_m: float
    x_max_m: float
    y_min_m: float
    y_max_m: float
    provenance: str
    config_path: str | None = None
    config_sha256: str | None = None

    def contains(self, x, y):
        """Strict boundary convention shared by matching and native fusion."""
        return ((x > self.x_min_m) & (x < self.x_max_m)
                & (y > self.y_min_m) & (y < self.y_max_m))

    def as_record(self):
        return dict(
            format=FORMAT, coordinate_frame="ego", units="m",
            x_min_m=self.x_min_m, x_max_m=self.x_max_m,
            y_min_m=self.y_min_m, y_max_m=self.y_max_m,
            provenance=self.provenance, config_path=self.config_path,
            config_sha256=self.config_sha256,
            explicit_config=self.config_path is not None,
            calibration_evidence=False,
        )


def load_body_envelope(legacy="pairs", path=None):
    """Read one optional config, retaining each producer's old defaults if absent."""
    defaults = {"pairs": (-.99, 3.75, -.94, .94),
                "ground": (-.98, 3.75, -1.05, 1.05)}
    if legacy not in defaults:
        raise ValueError("unknown body-envelope legacy producer")
    selected = path if path is not None else os.environ.get(ENVIRONMENT_VARIABLE)
    if selected is None:
        return BodyEnvelope(*defaults[legacy],
                            provenance=f"Historical upstream {legacy} exclusion; not a vehicle measurement")
    if not str(selected).strip():
        raise ValueError("body-envelope config path must not be empty")
    source = Path(selected).expanduser().resolve(strict=True)
    raw = source.read_bytes()
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("body-envelope config must be an object")
    if (data.get("format") != FORMAT or data.get("coordinate_frame") != "ego"
            or data.get("units") != "m"):
        raise ValueError("body-envelope config requires its declared format, ego frame and metre units")
    provenance = data.get("provenance")
    if not isinstance(provenance, str) or not provenance.strip():
        raise ValueError("body-envelope source provenance is required")
    keys = ("x_min_m", "x_max_m", "y_min_m", "y_max_m")
    values = [data.get(k) for k in keys]
    if any(isinstance(v, bool) or not isinstance(v, (int, float))
           or not math.isfinite(v) for v in values):
        raise ValueError("body-envelope bounds must be finite real numbers")
    if not (values[0] < values[1] and values[2] < values[3]):
        raise ValueError("body-envelope lower bounds must precede upper bounds")
    return BodyEnvelope(*map(float, values), provenance=provenance,
                        config_path=str(source), config_sha256=hashlib.sha256(raw).hexdigest())


def write_body_envelope_record(body, path):
    """Atomically publish a complete receipt without replacing it on failure."""
    path = Path(path)
    partial = path.with_name(path.name + ".partial")
    try:
        partial.write_text(json.dumps(body.as_record(), indent=2))
        os.replace(partial, path)
    finally:
        partial.unlink(missing_ok=True)
