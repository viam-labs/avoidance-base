"""Point cloud parse and base-frame transform tests."""

from __future__ import annotations

import numpy as np
import pytest
from viam.proto.common import Pose

from src.obstacles import parse_pcd, prepare_base_points
from tests.test_frames import _identity, _part, pose_matrix_in_destination


def _ascii(points: list[tuple[float, float, float]]) -> bytes:
    lines = [
        "VERSION .7",
        "FIELDS x y z",
        "SIZE 4 4 4",
        "TYPE F F F",
        "COUNT 1 1 1",
        f"WIDTH {len(points)}",
        "HEIGHT 1",
        f"POINTS {len(points)}",
        "DATA ascii",
    ]
    lines.extend(f"{x} {y} {z}" for x, y, z in points)
    return ("\n".join(lines) + "\n").encode()


def _binary(points: list[tuple[float, float, float]]) -> bytes:
    header = (
        "VERSION .7\n"
        "FIELDS x y z\n"
        "SIZE 4 4 4\n"
        "TYPE F F F\n"
        "COUNT 1 1 1\n"
        f"WIDTH {len(points)}\n"
        "HEIGHT 1\n"
        f"POINTS {len(points)}\n"
        "DATA binary\n"
    )
    body = np.asarray(points, dtype="<f4").tobytes()
    return header.encode() + body


def _camera_on_base(pose: Pose):
    return [
        _part("cart", "world", _identity(0, 0, 0)),
        _part("cam", "cart", pose),
    ]


def test_ascii_and_binary_pcd_match():
    points = [(0.0, 1000.0, 0.0), (10.0, 20.0, 30.0)]
    ascii_points = parse_pcd(_ascii(points))
    binary_points = parse_pcd(_binary(points))
    assert np.allclose(ascii_points, points)
    assert np.allclose(binary_points, points)


def test_huge_clouds_are_downsampled_before_the_transform():
    transform = pose_matrix_in_destination(_camera_on_base(_identity(0, 200, 300)), "cam", "cart")
    assert transform is not None
    # A VGA-scale metre cloud with one real obstacle ahead of the bumper.
    cloud = np.zeros((200_000, 3), dtype=np.float32)
    cloud[:, 1] = 3.0
    cloud[:, 2] = 0.2
    cloud[0] = (0.0, 1.0, 0.2)
    xy = prepare_base_points(
        cloud,
        transform,
        z_min_m=0.05,
        z_max_m=2.0,
        footprint_length_m=0.6,
        footprint_width_m=0.4,
        max_range_m=0.0,
        max_points=2500,
    )
    assert 0 < len(xy) <= 2500
    assert np.any(np.abs(xy[:, 1] - 1.2) < 0.05)


def test_body_and_optical_points_land_in_front_of_the_base():
    optical = Pose(x=0, y=200, z=300, o_x=0, o_y=1, o_z=0, theta=-90)
    body = _identity(0, 200, 300)
    cases = (
        (body, (0.0, 1000.0, 0.0)),
        (optical, (0.0, 0.0, 1000.0)),
        # Same optical aim, but the cloud is in metres (Livox / Orbbec).
        (optical, (0.0, 0.0, 1.0)),
    )
    for pose, raw_point in cases:
        transform = pose_matrix_in_destination(_camera_on_base(pose), "cam", "cart")
        assert transform is not None
        cloud = np.array([raw_point, (0.0, 0.0, 0.0), (0.0, 0.01, 0.0)], dtype=float)
        xy = prepare_base_points(
            cloud,
            transform,
            z_min_m=0.05,
            z_max_m=2.0,
            footprint_length_m=0.6,
            footprint_width_m=0.4,
            max_range_m=10.0,
        )
        assert xy.shape == (1, 2)
        assert abs(xy[0, 0]) < 1e-4
        assert abs(xy[0, 1] - 1.2) < 1e-4


def test_the_self_filter_drops_the_robot_and_learns_when_the_cloud_was_thinned():
    transform = pose_matrix_in_destination(_camera_on_base(_identity(0, 200, 300)), "cam", "cart")
    calls = []

    def own(points_m, thinned):
        calls.append((points_m.copy(), thinned))
        return points_m[:, 1] < 0.8  # an arm out to 0.8 m ahead

    cloud = np.array([(0.0, 0.5, 0.1), (0.0, 1.5, 0.1), (0.0, 0.5, 5.0)], dtype=np.float32)
    xy = prepare_base_points(
        cloud,
        transform,
        z_min_m=0.05,
        z_max_m=2.0,
        footprint_length_m=0.6,
        footprint_width_m=0.4,
        max_range_m=0.0,
        self_filter=own,
    )
    # The arm return is gone, the wall past it stays, and the filter only saw in-band points.
    assert xy.tolist() == [[0.0, pytest.approx(1.7)]]
    assert len(calls) == 1 and calls[0][1] is False
    assert calls[0][0].shape == (2, 3)
    # A cloud thinned before the transform says so: cords cannot be told apart in it.
    big = np.tile(cloud[:2], (10_000, 1))
    prepare_base_points(
        big,
        transform,
        z_min_m=0.05,
        z_max_m=2.0,
        footprint_length_m=0.6,
        footprint_width_m=0.4,
        max_range_m=0.0,
        max_points=1000,
        self_filter=own,
    )
    assert calls[-1][1] is True


def test_thinning_keeps_a_thin_obstacle_a_stride_would_lose():
    from src.obstacles import _downsample, thin_by_cell

    rng = np.random.default_rng(5)
    # A wall 3 m long with 6,000 returns, and a chair leg with 4 returns in one spot.
    wall = np.column_stack([rng.uniform(-1.5, 1.5, 6000), np.full(6000, 2.0)])
    leg = np.array([[0.4, 1.2], [0.405, 1.2], [0.41, 1.205], [0.4, 1.21]])
    xy = np.vstack([wall[:3000], leg, wall[3000:]])

    def leg_points(points):
        return int(np.sum(np.hypot(points[:, 0] - 0.4, points[:, 1] - 1.2) < 0.03))

    assert leg_points(_downsample(xy, 2000)) < 3  # every 4th point: the leg is no longer an obstacle
    thinned = thin_by_cell(xy, 2000, per_cell=3)
    assert leg_points(thinned) >= 3
    assert len(thinned) <= 2000
    # Kept points are the cloud's own, not moved.
    assert {tuple(p) for p in thinned.tolist()} <= {tuple(p) for p in xy.tolist()}
    # A ceiling smaller than the cells allow coarsens them, and holds.
    assert len(thin_by_cell(xy, 300, per_cell=3)) <= 300
