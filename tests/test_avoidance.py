"""Avoidance base command gating."""

from __future__ import annotations

import asyncio
import time

import numpy as np
import pytest
from robot_body import live
from viam.components.base import Vector3
from viam.proto.app.robot import ComponentConfig
from viam.utils import dict_to_struct

from src.avoidance_base import AvoidanceBase, ObstacleStop, parts_in_base_axes
from src.guard import GuardConfig, Twist


class _Child:
    def __init__(self) -> None:
        self.stopped = 0
        self.velocities: list[tuple[float, float]] = []

    async def stop(self, **kwargs):
        del kwargs
        self.stopped += 1

    async def set_velocity(self, linear, angular, **kwargs):
        del kwargs
        self.velocities.append((float(linear.y), float(angular.z)))

    async def is_moving(self) -> bool:
        return False

    async def do_command(self, command, **kwargs):
        del kwargs
        return {"forwarded": command.get("command")}


def _ready(points: np.ndarray) -> tuple[AvoidanceBase, _Child]:
    base = AvoidanceBase("avoid")
    child = _Child()
    base._child = child  # type: ignore[assignment]
    base._frames_ok = True
    base._camera_names = ["cam"]
    base._guard = GuardConfig(
        length_m=0.6,
        width_m=0.4,
        padding_m=0.05,
        stop_gap_m=0.04,
        time_to_collision_s=1.2,
        min_points=1,
    )
    base._clouds = {"cam": (time.monotonic(), points)}
    base._source_timeout_s = 0.5
    return base, child


def test_validate_config_requires_base_and_cameras():
    config = ComponentConfig(attributes=dict_to_struct({"base": "cart", "cameras": ["front", "rear"]}))
    required, optional = AvoidanceBase.validate_config(config)
    assert list(required) == ["cart", "front", "rear"]
    assert list(optional) == []
    with pytest.raises(ValueError):
        AvoidanceBase.validate_config(ComponentConfig(attributes=dict_to_struct({})))


def test_stale_cloud_and_near_obstacle_stop_the_child():
    async def _run() -> None:
        stale, child = _ready(np.empty((0, 2)))
        stale._clouds["cam"] = (time.monotonic() - 5.0, np.empty((0, 2)))
        await stale.set_velocity(Vector3(x=0, y=400, z=0), Vector3(x=0, y=0, z=0))
        assert child.velocities == []
        assert child.stopped == 1

        near, near_child = _ready(np.array([[0.0, 0.32]]))
        await near.set_velocity(Vector3(x=0, y=1000, z=0), Vector3(x=0, y=0, z=0))
        assert near_child.velocities == []
        assert near_child.stopped == 1
        await near.set_velocity(Vector3(x=0, y=-400, z=0), Vector3(x=0, y=0, z=0))
        assert near_child.velocities[-1][0] == pytest.approx(-400)

        far, far_child = _ready(np.array([[0.0, 0.85]]))
        await far.set_velocity(Vector3(x=0, y=1000, z=0), Vector3(x=0, y=0, z=0))
        assert far_child.stopped == 0
        sent_y, sent_w = far_child.velocities[-1]
        assert 300 < sent_y < 500
        assert sent_w == 0

        powered, power_child = _ready(np.empty((0, 2)))
        await powered.set_power(Vector3(x=0, y=1, z=0), Vector3(x=0, y=0, z=0))
        assert power_child.velocities[-1][0] == pytest.approx(500)

    asyncio.run(_run())


def test_move_straight_raises_when_the_obstacle_is_inside_the_stop_zone():
    async def _run() -> None:
        base, child = _ready(np.array([[0.0, 0.32]]))
        with pytest.raises(ObstacleStop):
            await base.move_straight(1000, 200)
        assert child.stopped >= 1

    asyncio.run(_run())


def test_a_stuck_child_command_does_not_hold_the_lock():
    async def _run() -> None:
        base, child = _ready(np.empty((0, 2)))
        started = asyncio.Event()
        release = asyncio.Event()

        async def _set_velocity(linear, angular, **kwargs):
            del linear, angular, kwargs
            started.set()
            await release.wait()

        child.set_velocity = _set_velocity  # type: ignore[method-assign]
        command = asyncio.create_task(base.set_velocity(Vector3(x=0, y=200, z=0), Vector3(x=0, y=0, z=0)))
        await started.wait()
        await asyncio.wait_for(base.stop(), timeout=0.5)
        assert child.stopped >= 1
        release.set()
        await command

    asyncio.run(_run())


def test_a_stuck_point_cloud_does_not_stall_the_next_refresh():
    async def _run() -> None:
        base, _child = _ready(np.empty((0, 2)))
        calls = {"n": 0}

        class _Camera:
            async def get_point_cloud(self, timeout=None):
                del timeout
                calls["n"] += 1
                if calls["n"] == 1:
                    await asyncio.Event().wait()
                return b"", "pointcloud/pcd"

        base._cameras = {"cam": _Camera()}  # type: ignore[assignment]
        base._poses_mm = {"cam": np.eye(4)}
        base._clouds = {}
        import src.avoidance_base as avoidance_base

        previous = avoidance_base.CLOUD_RPC_TIMEOUT_S
        avoidance_base.CLOUD_RPC_TIMEOUT_S = 0.05
        try:
            started = time.monotonic()
            await base._refresh_clouds()
            assert time.monotonic() - started < 0.5
            assert "cam" not in base._clouds
            await base._refresh_clouds()
            assert "cam" in base._clouds
        finally:
            avoidance_base.CLOUD_RPC_TIMEOUT_S = previous

    asyncio.run(_run())


def test_avoidance_status_is_not_forwarded():
    async def _run() -> None:
        base, child = _ready(np.empty((0, 2)))
        status = await base.do_command({"command": "avoidance_status"})
        assert status["action"] == "clear"
        assert status["frames_ok"] is True
        assert status["cameras"]["cam"]["age_s"] < 1.0
        forwarded = await base.do_command({"command": "other"})
        assert forwarded == {"forwarded": "other"}
        assert child.stopped == 0

    asyncio.run(_run())


# --- The rest of the robot (robot-body) ------------------------------------

_ARM_SVA = {
    "name": "arm",
    "kinematic_param_type": "SVA",
    "links": [
        {
            "id": "reach",
            "parent": "shoulder",
            "translation": {"x": 500},
            "geometry": {"type": "box", "x": 500, "y": 80, "z": 80, "translation": {"x": 250}},
        }
    ],
    "joints": [{"id": "shoulder", "type": "revolute", "parent": "world", "axis": {"z": 1}}],
}


def _arm_robot_configs():
    """A 400 x 600 mm cart with a one-joint arm on its front, pointing forward, a wrist camera on it."""
    from viam.proto.common import Pose
    from viam.proto.robot import FrameSystemConfig
    from viam.utils import dict_to_struct

    from tests.test_frames import _identity, _part

    arm = _part("arm", "cart", Pose(x=0, y=250, z=400, o_x=0, o_y=0, o_z=1, theta=90))
    arm = FrameSystemConfig(frame=arm.frame, kinematics=dict_to_struct(_ARM_SVA))
    return [
        _part("cart", "world", _identity(0, 0, 0), box=(400, 600, 300)),
        arm,
        _part("wrist-cam", "arm", _identity(0, 0, 0)),
    ]


class _Arm:
    def __init__(self, degrees: float) -> None:
        self.degrees = degrees

    async def get_joint_positions(self):
        from types import SimpleNamespace

        return SimpleNamespace(values=[self.degrees])


class _ArmRobot:
    def __init__(self, arm: _Arm) -> None:
        from types import SimpleNamespace

        self.arm = arm
        self.resource_names = [SimpleNamespace(name="arm", subtype="arm")]

    async def get_frame_system_config(self):
        return _arm_robot_configs()

    def get_component(self, resource_name):
        assert resource_name.name == "arm"
        return self.arm


async def _body_ready(base: AvoidanceBase, arm_degrees: float = 0.0) -> None:
    """Wait until the tracker has read the arm at ``arm_degrees``."""
    for _ in range(300):
        body = base._body
        if body is not None and list(body.snapshot.inputs.get("arm", ())) == [arm_degrees]:
            return
        await asyncio.sleep(0.01)
    raise AssertionError(f"robot body never read the arm at {arm_degrees} degrees")


def _arm_base(robot_body=True):
    base, child = _ready(np.empty((0, 2)))
    base._camera_names = ["wrist-cam"]
    base._base_name = "cart"
    base._body_settings = live.BodySettings.from_attrs({"robot_body": robot_body})
    base._frames_ok = False
    return base, child


def test_an_arm_is_part_of_the_robot_and_its_camera_rides_on_it(monkeypatch):
    import src.avoidance_base as avoidance_base

    arm = _Arm(0.0)
    monkeypatch.setattr(avoidance_base, "get_parent_robot", lambda: _ArmRobot(arm))

    async def _run() -> None:
        base, _child = _arm_base()
        try:
            await base._refresh_frames()
            assert base._frames_ok, base._frame_error
            assert base._moving_cameras == {"wrist-cam": ("arm",)}
            await _body_ready(base)
            # The arm sticks 0.45 m past the 0.3 m bumper: a part the guard sweeps.
            base._sync_parts()
            ((x0, x1, y0, y1),) = base._guard.parts
            assert (x0, x1) == pytest.approx((-0.04, 0.04))
            assert (y0, y1) == pytest.approx((0.25, 0.75))
            # The wrist camera is at the arm's end.
            assert base._camera_pose("wrist-cam")[:3, 3] == pytest.approx([0.0, 750.0, 400.0], abs=1e-6)
            # Returns on the arm are the robot; a wall past it is not.
            own = base._self_filter()
            seen = np.array([[0.0, 0.5, 0.4], [0.0, 1.2, 0.4]])
            assert own(seen, False).tolist() == [True, False]
            # Driving at a wall 1 m ahead: the gripper, not the bumper, sets how far is free.
            wall = np.stack([np.linspace(-1, 1, 21), np.full(21, 1.0)], axis=1)
            base._clouds = {"wrist-cam": (time.monotonic(), wall)}
            base._frames_ok = True
            result = base._evaluate(Twist(vy_mps=0.4))
            assert result.free_m < 0.25
            # Turn the shoulder 90 degrees: the arm and its camera swing to the left (-X).
            arm.degrees = 90.0
            await _body_ready(base, 90.0)
            assert base._camera_pose("wrist-cam")[:3, 3] == pytest.approx([-500.0, 250.0, 400.0], abs=1e-6)
            status = base._status()
            assert status["cameras"]["wrist-cam"]["moves_with"] == ["arm"]
            assert status["robot_body"]["moving_frames"] == ["arm"]
        finally:
            await base.close()
        assert base._body is None

    asyncio.run(_run())


def test_a_camera_on_an_arm_is_still_posed_when_robot_body_is_off(monkeypatch):
    import src.avoidance_base as avoidance_base

    monkeypatch.setattr(avoidance_base, "get_parent_robot", lambda: _ArmRobot(_Arm(0.0)))

    async def _run() -> None:
        base, _child = _arm_base(robot_body=False)
        try:
            await base._refresh_frames()
            assert base._frames_ok, base._frame_error
            await _body_ready(base)
            # The arm's joints are read to pose its camera...
            assert base._camera_pose("wrist-cam")[:3, 3] == pytest.approx([0.0, 750.0, 400.0], abs=1e-6)
            # ...but nothing is filtered and the arm is not swept.
            assert base._self_filter() is None
            assert base._body_boxes() == ()
            base._sync_parts()
            assert base._guard.parts == ()
            assert base._status()["robot_body"]["enabled"] is False
        finally:
            await base.close()

    asyncio.run(_run())


def test_cords_are_judged_before_a_big_cloud_is_thinned(monkeypatch):
    """A Livox-sized cloud (20k returns) is thinned to every 2nd return, which
    breaks a chair leg's chain of returns into single points that look like
    cords. Returns near the arm are judged at full resolution instead."""
    import src.avoidance_base as avoidance_base
    from src.obstacles import prepare_base_points

    monkeypatch.setattr(avoidance_base, "get_parent_robot", lambda: _ArmRobot(_Arm(0.0)))

    async def _run() -> None:
        base, _child = _arm_base()
        try:
            await base._refresh_frames()
            await _body_ready(base)
            # The arm: x within 0.04 m of the centerline, y 0.25 to 0.75 m, z 0.36 to 0.44 m.
            cord = [(0.10, 0.50, 0.40), (0.10, 0.51, 0.41)]  # 6 cm off the arm, 1 cm apart
            leg = [(-0.12, 0.60, 0.30 + 0.02 * k) for k in range(6)]  # 8 cm off, 2 cm spacing
            rng = np.random.default_rng(3)
            wall = np.column_stack([rng.uniform(-2, 2, 20_000), np.full(20_000, 3.0), rng.uniform(0.1, 1.5, 20_000)])
            cloud = np.vstack([wall[:10_000], cord, leg, wall[10_000:]]).astype(np.float32)
            dropped = []
            own = base._self_filter()

            def recording(points_m, thinned):
                mask = own(points_m, thinned)
                dropped.append((thinned, points_m[mask].round(2).tolist()))
                return mask

            boxes = base._body_boxes()
            assert boxes
            prepare_base_points(
                cloud,
                np.eye(4),  # a lidar at the base origin, in base axes
                z_min_m=0.05,
                z_max_m=2.0,
                footprint_length_m=0.6,
                footprint_width_m=0.4,
                max_range_m=0.0,
                self_filter=recording,
                body_boxes_m=boxes,
            )
            near_thinned, near_dropped = dropped[0]
            assert near_thinned is False
            assert sorted(near_dropped) == sorted([list(np.round(c, 2)) for c in cord])
            # The far part of the cloud was thinned; nothing near the arm was in it.
            assert dropped[1][0] is True and dropped[1][1] == []
            assert base._body.cords_dropped == 2
        finally:
            await base.close()

    asyncio.run(_run())


def test_parts_in_base_axes():
    from robot_body.live import Part

    parts = [
        Part("arm", 0.25, 0.75, -0.04, 0.04, 0.3, 0.5),  # ahead, in base_link (+x forward, +y left)
        Part("left", -0.1, 0.1, 0.25, 0.6, 0.3, 0.5),  # out to the left
        Part("mast", -0.1, 0.1, -0.1, 0.1, 0.3, 1.5),  # within the base
    ]
    rows = parts_in_base_axes(parts, 0.6, 0.4)
    assert rows[0] == pytest.approx((-0.04, 0.04, 0.25, 0.75))
    assert rows[1] == pytest.approx((-0.6, -0.25, -0.1, 0.1))
    assert len(rows) == 2


def test_validate_config_checks_robot_body():
    ok = ComponentConfig(attributes=dict_to_struct({"base": "cart", "cameras": ["front"], "robot_body": False}))
    AvoidanceBase.validate_config(ok)
    bad = ComponentConfig(
        attributes=dict_to_struct({"base": "cart", "cameras": ["front"], "robot_body": {"rate_hz": -1}})
    )
    with pytest.raises(ValueError):
        AvoidanceBase.validate_config(bad)
