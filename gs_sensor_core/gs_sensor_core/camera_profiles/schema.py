"""Camera profile schema: intrinsics + lens distortion + resolution +
frame_id + rate.

fx/fy/cx/cy and the distortion coefficients follow ROS `CameraInfo` /
OpenCV conventions: pixel (i, j) is centred at (i, j), and the
coefficients are those a calibration (e.g. `camera_calibration`) reports.
`distortion_model` is one of `DISTORTION_MODELS`, same names as
`CameraInfo.distortion_model`; all-zero `plumb_bob` (the default when the
keys are omitted) is an ideal pinhole.

Profiles are data (YAML), never Python -- see config/camera_profiles/*.yaml.
Adding a camera should never require a code change.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

_REQUIRED_KEYS = ("width", "height", "fx", "fy", "cx", "cy", "frame_id", "update_rate")

# CameraInfo.distortion_model name -> number of coefficients (CameraInfo.d order).
DISTORTION_MODELS = {
    "plumb_bob": 5,            # k1, k2, p1, p2, k3 (OpenCV pinhole)
    "rational_polynomial": 8,  # k1, k2, p1, p2, k3, k4, k5, k6 (OpenCV pinhole)
    "equidistant": 4,          # k1, k2, k3, k4 (OpenCV fisheye)
}


@dataclass(frozen=True)
class CameraProfile:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    frame_id: str
    update_rate: float
    distortion_model: str = "plumb_bob"
    distortion_coeffs: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0)

    def __post_init__(self):
        n = DISTORTION_MODELS.get(self.distortion_model)
        if n is None:
            raise ValueError(f"distortion_model must be one of {sorted(DISTORTION_MODELS)}, "
                             f"got {self.distortion_model!r}")
        if len(self.distortion_coeffs) != n:
            raise ValueError(f"{self.distortion_model} takes {n} distortion_coeffs, "
                             f"got {len(self.distortion_coeffs)}")

    @property
    def is_pinhole(self) -> bool:
        """True when there is no distortion to apply. An all-zero
        `equidistant` model is still a fisheye (r = f * theta), not a pinhole."""
        return self.distortion_model != "equidistant" and not any(self.distortion_coeffs)

    @staticmethod
    def from_yaml(path: str | Path) -> "CameraProfile":
        with open(path) as f:
            data = yaml.safe_load(f)
        missing = [k for k in _REQUIRED_KEYS if k not in data]
        if missing:
            raise ValueError(f"Camera profile {path} missing required keys: {missing}")
        model = str(data.get("distortion_model", "plumb_bob"))
        coeffs = data.get("distortion_coeffs")
        if coeffs is None:
            coeffs = [0.0] * DISTORTION_MODELS.get(model, 0)
        return CameraProfile(
            width=int(data["width"]),
            height=int(data["height"]),
            fx=float(data["fx"]),
            fy=float(data["fy"]),
            cx=float(data["cx"]),
            cy=float(data["cy"]),
            frame_id=str(data["frame_id"]),
            update_rate=float(data["update_rate"]),
            distortion_model=model,
            distortion_coeffs=tuple(float(c) for c in coeffs),
        )
