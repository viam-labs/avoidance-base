"""Parse camera point clouds and express them in the base frame."""

from __future__ import annotations

import math
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np


def parse_pcd(raw: bytes) -> np.ndarray:
    """Parse a Viam PCD into ``(N, 3)`` XYZ in the file's units.

    Supports ASCII and uncompressed little-endian binary clouds with x/y/z.
    Extra fields are ignored.
    """
    if not raw:
        return np.empty((0, 3))
    marker = raw.find(b"DATA ")
    if marker < 0:
        return np.empty((0, 3))
    newline = raw.find(b"\n", marker)
    if newline < 0:
        return np.empty((0, 3))
    header_text = raw[:newline].decode("ascii", errors="replace")
    data_fmt = raw[marker + 5 : newline].decode("ascii").strip().lower()
    body = raw[newline + 1 :]

    fields: List[str] = []
    sizes: List[int] = []
    types: List[str] = []
    counts: List[int] = []
    npoints = 0
    for line in header_text.splitlines():
        parts = line.split()
        if not parts:
            continue
        key = parts[0].upper()
        if key == "FIELDS":
            fields = parts[1:]
        elif key == "SIZE":
            sizes = [int(part) for part in parts[1:]]
        elif key == "TYPE":
            types = parts[1:]
        elif key == "COUNT":
            counts = [int(part) for part in parts[1:]]
        elif key == "POINTS":
            npoints = int(parts[1])
        elif key == "WIDTH" and npoints == 0:
            npoints = int(parts[1])
    if not counts:
        counts = [1] * len(fields)
    if not fields or not {"x", "y", "z"} <= set(fields):
        return np.empty((0, 3))

    if data_fmt == "ascii":
        rows = [row.split() for row in body.decode("ascii", errors="replace").splitlines() if row.strip()]
        if not rows:
            return np.empty((0, 3))
        array = np.array(rows, dtype=float)
        columns = {name: index for index, name in enumerate(fields)}
        return array[:, [columns["x"], columns["y"], columns["z"]]].astype(float)

    type_map = {
        ("F", 4): "f4",
        ("F", 8): "f8",
        ("U", 1): "u1",
        ("U", 2): "u2",
        ("U", 4): "u4",
        ("I", 1): "i1",
        ("I", 2): "i2",
        ("I", 4): "i4",
    }
    dtype_fields = []
    for name, size, kind, count in zip(fields, sizes, types, counts):
        numpy_type = type_map.get((kind.upper(), size), f"V{size}")
        for index in range(count):
            field_name = name if count == 1 else f"{name}_{index}"
            dtype_fields.append((field_name, np.dtype(numpy_type)))
    if not dtype_fields:
        return np.empty((0, 3))
    record = np.dtype(dtype_fields)
    if record.itemsize == 0:
        return np.empty((0, 3))
    if npoints == 0:
        npoints = len(body) // record.itemsize
    structured = np.frombuffer(body[: npoints * record.itemsize], dtype=record)
    names = set(structured.dtype.names or ())
    if not {"x", "y", "z"} <= names:
        return np.empty((0, 3))
    return np.stack([structured["x"], structured["y"], structured["z"]], axis=1).astype(float)


def cloud_to_millimetres(points: np.ndarray) -> np.ndarray:
    """Return ``points`` in millimetres.

    The camera API describes PCD coordinates as millimetres, but lidar and
    depth modules on a robot (Livox, Orbbec, and similar) write metres. A
    cloud whose nonzero radii sit under 100 is metres; a millimetre cloud of
    a real scene is hundreds to thousands.
    """
    points = np.asarray(points, dtype=float)
    if points.size == 0:
        return points
    return points * _millimetres_per_unit(points)


def _millimetres_per_unit(points: np.ndarray) -> float:
    """``1000`` for a cloud in metres, ``1`` for one in millimetres (see ``cloud_to_millimetres``)."""
    radii = np.linalg.norm(np.asarray(points, dtype=float)[:, :3], axis=1)
    radii = radii[np.isfinite(radii) & (radii > 1e-6)]
    if radii.size == 0 or float(np.median(radii)) >= 100.0:
        return 1.0
    return 1000.0


def _downsample(points: np.ndarray, max_points: int) -> np.ndarray:
    if max_points <= 0 or len(points) <= max_points:
        return points
    step = int(math.ceil(len(points) / float(max_points)))
    return points[:: max(1, step)]


# Cells for thinning obstacle points: this fine, coarsened (doubling, up to
# THIN_CELL_MAX_M) only when a cloud is too big for its budget even then.
THIN_CELL_M = 0.03
THIN_CELL_MAX_M = 0.24


def thin_by_cell(xy: np.ndarray, max_points: int, per_cell: int, cell_m: float = THIN_CELL_M) -> np.ndarray:
    """``xy`` with up to ``per_cell`` points kept in every occupied ``cell_m`` cell, at most ``max_points``.

    Taking every k-th point thins a chair leg (a few returns stacked in one
    spot) as hard as a wall, until it has fewer than the guard's
    ``min_points`` and is ignored. Here every occupied cell keeps points, a
    cell with ``per_cell`` returns keeps that many, and a wall with dozens per
    cell keeps the same few. Only when that is still over ``max_points`` do
    the cells double (to ``THIN_CELL_MAX_M``, then every k-th point). Kept
    points are not moved.
    """
    xy = np.asarray(xy)
    per_cell = max(1, int(per_cell))
    if len(xy) <= per_cell:
        return xy
    cell = float(cell_m)
    while True:
        keys = np.floor(xy[:, :2] / cell).astype(np.int64)
        key = keys[:, 0] * (1 << 32) + keys[:, 1]
        order = np.argsort(key, kind="stable")
        sorted_key = key[order]
        first = np.flatnonzero(np.r_[True, sorted_key[1:] != sorted_key[:-1]])
        sizes = np.diff(np.r_[first, len(key)])
        rank = np.arange(len(key)) - np.repeat(first, sizes)
        kept = np.sort(order[rank < per_cell])
        if max_points <= 0 or len(kept) <= max_points or cell >= THIN_CELL_MAX_M:
            return _downsample(xy[kept], max_points)
        cell *= 2.0


# A box ``(x_min, x_max, y_min, y_max, z_min, z_max)`` in the base frame, metres.
Box = Tuple[float, float, float, float, float, float]


def _near_boxes(
    points: np.ndarray, boxes: Sequence[Box], base_t_camera_mm: np.ndarray, mm_per_unit: float
) -> np.ndarray:
    """Which camera-frame ``points`` (cloud units) may lie in any of the base-frame ``boxes``.

    Each box is carried into the camera frame and bounded there, so the test
    runs on the raw cloud with no transform; it may take a little more than
    the boxes, never less.
    """
    camera_t_base = np.linalg.inv(np.asarray(base_t_camera_mm, dtype=float))
    bounds = []
    for x0, x1, y0, y1, z0, z1 in boxes:
        corners_mm = np.array([(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], dtype=float) * 1000.0
        seen = (corners_mm @ camera_t_base[:3, :3].T + camera_t_base[:3, 3]) / mm_per_unit
        bounds.append((seen.min(axis=0), seen.max(axis=0)))
    mask = np.zeros(len(points), dtype=bool)
    if not bounds:
        return mask
    # The boxes together, one axis at a time: only the narrowest axis is a
    # pass over the whole cloud, the others run on what it kept.
    lo = np.min([b[0] for b in bounds], axis=0).astype(np.float32)
    hi = np.max([b[1] for b in bounds], axis=0).astype(np.float32)
    axes = sorted(range(3), key=lambda axis: float(hi[axis] - lo[axis]))
    column = points[:, axes[0]]
    candidates = np.flatnonzero((column >= lo[axes[0]]) & (column <= hi[axes[0]]))
    for axis in axes[1:]:
        if candidates.size == 0:
            return mask
        column = points[candidates, axis]
        candidates = candidates[(column >= lo[axis]) & (column <= hi[axis])]
    if candidates.size == 0:
        return mask
    near = np.zeros(candidates.size, dtype=bool)
    subset = points[candidates]
    for box_lo, box_hi in bounds:
        near |= np.all((subset >= box_lo.astype(np.float32)) & (subset <= box_hi.astype(np.float32)), axis=1)
    mask[candidates[near]] = True
    return mask


def _stride(count: int, cap: int) -> int:
    """Keep every this-many-th of ``count`` returns to stay within ``cap`` (as ``_downsample``)."""
    if cap <= 0 or count <= cap:
        return 1
    return max(1, int(math.ceil(count / float(cap))))


def _into_base(
    points: np.ndarray,
    base_t_camera_mm: np.ndarray,
    mm_per_unit: float,
    thinned: bool,
    z_min_m: float,
    z_max_m: float,
    self_filter: Optional[Callable[[np.ndarray, bool], np.ndarray]],
) -> np.ndarray:
    """Camera-frame points (cloud units) to in-band ``(N, 3)`` base-frame metres, the robot's own dropped."""
    if points.size == 0:
        return np.empty((0, 3))
    points = np.asarray(points, dtype=float) * mm_per_unit
    rotation = np.asarray(base_t_camera_mm, dtype=np.float32)[:3, :3]
    translation = np.asarray(base_t_camera_mm, dtype=np.float32)[:3, 3]
    transformed_m = (points @ rotation.T + translation) * np.float32(0.001)
    band = (transformed_m[:, 2] >= z_min_m) & (transformed_m[:, 2] <= z_max_m)
    transformed_m = transformed_m[band]
    if transformed_m.size and self_filter is not None:
        own = np.asarray(self_filter(transformed_m, thinned), dtype=bool)
        if own.shape == (len(transformed_m),) and own.any():
            transformed_m = transformed_m[~own]
    return transformed_m


def prepare_base_points(
    points: np.ndarray,
    base_t_camera_mm: np.ndarray,
    *,
    z_min_m: float,
    z_max_m: float,
    footprint_length_m: float,
    footprint_width_m: float,
    max_range_m: float,
    max_points: int = 2500,
    self_filter: Optional[Callable[[np.ndarray, bool], np.ndarray]] = None,
    body_boxes_m: Sequence[Box] = (),
    per_cell: int = 3,
) -> np.ndarray:
    """Return ``(N, 2)`` obstacle XY in the base frame, metres.

    The result is cut to ``max_points`` by ``thin_by_cell``, keeping up to
    ``per_cell`` (the guard's ``min_points``) in every occupied cell.

    ``base_t_camera_mm`` is the camera pose in the base (+Y forward, +X right).
    Coordinates may be millimetres or metres; metres are detected from the
    cloud's scale. Invalid and ``(0, 0, 0)`` pixels are dropped. Points inside
    the unpadded footprint are dropped so the chassis does not count as an obstacle.

    ``self_filter``, when given, is called with in-band ``(N, 3)`` points
    (base frame, metres) and whether they were thinned, and returns which of
    them are the rest of the robot (an arm, a gripper, a cord hanging off
    one); those are dropped.

    Depth and lidar clouds are often hundreds of thousands of returns. The
    expensive transform and height filter run only after an early stride
    downsample, so a 10 Hz refresh cannot pin every core. Returns inside
    ``body_boxes_m`` (the robot's parts, grown by how far a cord may hang)
    are kept at full resolution for the self filter, up to the same budget:
    a cord is told apart by how few returns it gives, and thinning would make
    a chair leg look as sparse.
    """
    points = np.asarray(points, dtype=np.float32)
    if points.ndim != 2 or points.shape[1] < 3 or points.size == 0:
        return np.empty((0, 2), dtype=np.float32)
    points = points[:, :3]
    # Skip most invalid depth pixels before the median / transform work.
    keep = np.isfinite(points).all(axis=1) & np.any(points != 0.0, axis=1)
    points = points[keep]
    if points.size == 0:
        return np.empty((0, 2), dtype=np.float32)
    # Keep a few times the final budget so height / footprint filtering still
    # has room to drop returns, without transforming a full VGA depth cloud.
    pre_cap = max(int(max_points) * 4, int(max_points))
    mm_per_unit = _millimetres_per_unit(_downsample(points, pre_cap))

    def into_base(chunk: np.ndarray, thinned: bool) -> np.ndarray:
        return _into_base(chunk, base_t_camera_mm, mm_per_unit, thinned, z_min_m, z_max_m, self_filter)

    near = None
    if self_filter is not None and body_boxes_m:
        near = _near_boxes(points, body_boxes_m, base_t_camera_mm, mm_per_unit)
        if not near.any():
            near = None
    if near is None:
        step = _stride(len(points), pre_cap)
        transformed_m = into_base(points[::step], step > 1)
    else:
        near_points = points[near]
        near_step = _stride(len(near_points), pre_cap)
        # The rest is thinned by index, so the whole cloud is never copied.
        step = _stride(len(points) - len(near_points), pre_cap)
        rest = np.arange(0, len(points), step)
        rest = rest[~near[rest]]
        transformed_m = np.concatenate(
            [into_base(near_points[::near_step], near_step > 1), into_base(points[rest], step > 1)], axis=0
        )
    if transformed_m.size == 0:
        return np.empty((0, 2), dtype=np.float32)

    xy = transformed_m[:, :2]
    half_length = float(footprint_length_m) / 2.0
    half_width = float(footprint_width_m) / 2.0
    if half_length > 0.0 and half_width > 0.0:
        inside = (np.abs(xy[:, 0]) <= half_width) & (np.abs(xy[:, 1]) <= half_length)
        xy = xy[~inside]
    if xy.size == 0:
        return np.empty((0, 2), dtype=np.float32)
    if max_range_m > 0.0:
        radial = np.hypot(xy[:, 0], xy[:, 1])
        xy = xy[radial <= max_range_m]
    return thin_by_cell(xy, max_points, per_cell)
