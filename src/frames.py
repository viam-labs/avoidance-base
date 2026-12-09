"""Resolve camera poses and the base footprint from the Viam frame system.

Poses stay in Viam's base frame: millimetres, +Y forward, +X right, +Z up.
A camera is usable only when it hangs from the configured base, directly or
through other frames, rather than from ``world``.

The frame system is read and posed by the robot-body library
(github.com/viam-labs/robot-body), which follows viam-server's own rules: a
camera mounted on an arm is posed through the arm's joints. It computes
orientation vectors itself, without ``viam.spatialmath``, which Python 3.8
machines (viam-sdk 0.72) do not have.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
from robot_body.frames import FrameTree
from robot_body.framesystem import FRAME_SYSTEM_TIMEOUT_S, abandon_after, fetch_frame_system_config

__all__ = [
    "FRAME_SYSTEM_TIMEOUT_S",
    "FrameTree",
    "abandon_after",
    "base_box_forward_lateral",
    "camera_pose_mm",
    "fetch_frame_system_config",
    "metres_to_millimetres",
    "resolve_footprint",
]


def camera_pose_mm(
    tree: FrameTree,
    camera: str,
    base: str,
    inputs: Optional[Mapping[str, Sequence[float]]] = None,
) -> Optional[np.ndarray]:
    """``base_T_camera`` (millimetres, Viam base axes), or ``None`` when the camera is not on the base.

    ``inputs`` are joint positions by component (degrees, or millimetres for a
    slide); a camera on an arm is posed with them, at zero without them.
    """
    if camera == base:
        return np.eye(4, dtype=float)
    if camera not in tree.frames or base not in tree.frames or not tree.hangs_from(camera, base):
        return None
    pose = tree.pose_in(camera, base, inputs, base_link=False)
    if pose is None:
        return None
    return metres_to_millimetres(pose)


def metres_to_millimetres(pose: np.ndarray) -> np.ndarray:
    """A 4×4 pose with its translation in millimetres."""
    out = np.array(pose, dtype=float)
    out[:3, 3] *= 1000.0
    return out


def _frame_entries(configs: Sequence[Any]) -> Dict[str, Any]:
    """Map frame name → frame entry (``Transform`` or the same shape)."""
    out: Dict[str, Any] = {}
    for cfg in configs:
        frame = getattr(cfg, "frame", None) or cfg
        name = str(getattr(frame, "reference_frame", "") or "")
        if name:
            out[name] = frame
    return out


def base_box_forward_lateral(
    configs: Sequence[Any],
    base_name: str,
) -> Optional[Tuple[float, float]]:
    """``(length_m, width_m)`` of the base box.

    Viam base axes: +Y forward is length, +X right is width.
    """
    frames = _frame_entries(configs)
    entry = frames.get(base_name)
    if entry is None:
        return None
    geom = getattr(entry, "physical_object", None)
    if geom is None or not geom.ByteSize():
        return None
    if geom.WhichOneof("geometry_type") != "box":
        return None
    dims = geom.box.dims_mm
    lateral = abs(float(dims.x)) / 1000.0
    forward = abs(float(dims.y)) / 1000.0
    if lateral < 1e-4 or forward < 1e-4:
        return None
    return forward, lateral


def resolve_footprint(
    box: Optional[Tuple[float, float]],
    *,
    length_m: Optional[float],
    width_m: Optional[float],
    robot_radius_m: float,
) -> Tuple[float, float]:
    """Length (forward) and width (lateral) in metres.

    An explicit side overrides the base box. A side that is still unset uses
    ``2 * robot_radius_m``. With neither box nor overrides, both sides do.
    """
    fallback = 2.0 * float(robot_radius_m)
    length = length_m if length_m is not None and length_m > 0 else None
    width = width_m if width_m is not None and width_m > 0 else None
    if box is not None:
        if length is None:
            length = float(box[0])
        if width is None:
            width = float(box[1])
    if length is None:
        length = fallback
    if width is None:
        width = fallback
    return length, width
