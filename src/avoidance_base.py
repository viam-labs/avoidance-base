"""``viam-labs:base:avoidance``: a base that slows or stops for obstacles.

Commands are forwarded to an underlying base. ``SetVelocity`` and ``SetPower``
are latched and rechecked at ``control_rate_hz`` against point clouds refreshed
in the background at ``image_rate_hz``. ``MoveStraight`` and ``Spin`` run as
velocity loops so the same limit applies mid-motion.

The rest of the robot (arms, grippers, attachments that hang from the base in
the frame system) comes from the robot-body library: its returns are dropped
from the clouds, its parts are swept with the base, and a camera mounted on an
arm is posed through the arm's joints.
"""

from __future__ import annotations

import asyncio
import dataclasses
import math
import time
from typing import Any, ClassVar, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
from robot_body import live
from robot_body.frames import viam_to_base_link
from typing_extensions import Self
from viam.components.base import Base, Vector3
from viam.components.camera import Camera
from viam.logging import getLogger
from viam.proto.app.robot import ComponentConfig
from viam.proto.common import ResourceName
from viam.resource.base import ResourceBase
from viam.resource.registry import Registry, ResourceCreatorRegistration
from viam.resource.types import Model, ModelFamily
from viam.utils import ValueTypes, struct_to_dict

from .frames import (
    FrameTree,
    abandon_after,
    base_box_forward_lateral,
    camera_pose_mm,
    fetch_frame_system_config,
    metres_to_millimetres,
    resolve_footprint,
)
from .guard import GuardConfig, GuardResult, Twist, decide
from .obstacles import parse_pcd, prepare_base_points, thin_by_cell
from .runtime import get_parent_robot

LOGGER = getLogger(__name__)

DEFAULT_TIME_TO_COLLISION_S = 2.0
DEFAULT_STOP_GAP_M = 0.04
DEFAULT_PADDING_M = 0.05
DEFAULT_MIN_POINTS = 3
DEFAULT_SOURCE_TIMEOUT_S = 0.5
DEFAULT_CONTROL_RATE_HZ = 10.0
DEFAULT_IMAGE_RATE_HZ = 10.0
DEFAULT_Z_MIN_M = 0.05
DEFAULT_Z_MAX_M = 2.0
DEFAULT_ROBOT_RADIUS_M = 0.25
DEFAULT_ASSUMED_MAX_LINEAR_MPS = 0.5
CLOUD_RPC_TIMEOUT_S = 2.0
CHILD_RPC_TIMEOUT_S = 1.0
DEFAULT_ASSUMED_MAX_ANGULAR_DPS = 90.0
# Ceilings, not targets: clouds are thinned to a few points per 3 cm cell
# (``thin_by_cell``), which on G2-Genie's two Livox frames leaves about 4,000
# points; cells only coarsen past these. Each camera's cloud is also cut to
# 4 x MAX_CLOUD_POINTS (every k-th return) before its transform, which leaves a
# 20,000-point lidar frame whole and thins a VGA depth cloud ~15 times.
MAX_CLOUD_POINTS = 5000
GUARD_MAX_POINTS = 8000
# A part of the body this close to inside the base adds nothing to it.
PART_TOLERANCE_M = 0.01


class ObstacleStop(RuntimeError):
    """A straight move or spin was cut short because an obstacle was too close."""


class AvoidanceBase(Base):
    MODEL: ClassVar[Model] = Model(ModelFamily("viam-labs", "base"), "avoidance")

    def __init__(self, name: str):
        super().__init__(name)
        self._child: Optional[Base] = None
        self._cameras: Dict[str, Camera] = {}
        self._camera_names: list[str] = []
        self._base_name = ""
        self._guard = GuardConfig(length_m=0.5, width_m=0.5)
        self._source_timeout_s = DEFAULT_SOURCE_TIMEOUT_S
        self._control_rate_hz = DEFAULT_CONTROL_RATE_HZ
        self._image_rate_hz = DEFAULT_IMAGE_RATE_HZ
        self._z_min_m = DEFAULT_Z_MIN_M
        self._z_max_m = DEFAULT_Z_MAX_M
        self._max_range_m = 0.0
        self._robot_radius_m = DEFAULT_ROBOT_RADIUS_M
        self._length_override: Optional[float] = None
        self._width_override: Optional[float] = None
        self._assumed_max_linear_mps = DEFAULT_ASSUMED_MAX_LINEAR_MPS
        self._assumed_max_angular_dps = DEFAULT_ASSUMED_MAX_ANGULAR_DPS
        self._poses_mm: Dict[str, np.ndarray] = {}
        self._frames_ok = False
        self._frame_error = "frame system not loaded"
        self._frames_checked_at = 0.0
        self._clouds: Dict[str, Tuple[float, np.ndarray]] = {}
        self._latch = Twist()
        self._mode = "idle"
        self._motion_token: Optional[object] = None
        self._cancel_motion = asyncio.Event()
        self._gen = 0
        self._tasks: list[asyncio.Task] = []
        self._write_lock: Optional[asyncio.Lock] = None
        self._writing = False
        self._write_id = 0
        self._last_key: Optional[Tuple[float, float, float]] = None
        self._block_reason = ""
        self._last_result = GuardResult(Twist(), "stop", 0.0)
        self._closed = False
        # The rest of the robot: arms, grippers, attachments (robot-body).
        self._body_settings = live.BodySettings()
        self._body: Optional[live.BodyTracker] = None
        self._body_version = -1
        # Cameras that ride on a component with joints, and those components.
        self._moving_cameras: Dict[str, Tuple[str, ...]] = {}
        self._camera_notes: Dict[str, str] = {}

    @classmethod
    def validate_config(cls, config: ComponentConfig) -> tuple[Sequence[str], Sequence[str]]:
        attrs = struct_to_dict(config.attributes)
        base_name = attrs.get("base")
        cameras = attrs.get("cameras")
        if not isinstance(base_name, str) or not base_name:
            raise ValueError("base is required")
        if not isinstance(cameras, list) or not cameras or not all(isinstance(name, str) and name for name in cameras):
            raise ValueError("cameras must be a non-empty list of camera names")
        live.BodySettings.from_attrs(attrs)
        return [base_name, *cameras], []

    @classmethod
    def new(cls, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> Self:
        base = cls(config.name)
        base.reconfigure(config, dependencies)
        return base

    def reconfigure(self, config: ComponentConfig, dependencies: Mapping[ResourceName, ResourceBase]) -> None:
        attrs = struct_to_dict(config.attributes)
        base_name = str(attrs["base"])
        camera_names = [str(name) for name in attrs["cameras"]]
        child = dependencies.get(Base.get_resource_name(base_name))
        if child is None:
            raise ValueError(f"base {base_name!r} is not a dependency")
        cameras: Dict[str, Camera] = {}
        for name in camera_names:
            camera = dependencies.get(Camera.get_resource_name(name))
            if camera is None:
                raise ValueError(f"camera {name!r} is not a dependency")
            cameras[name] = camera  # type: ignore[assignment]

        self._gen += 1
        for task in self._tasks:
            task.cancel()
        self._tasks = []
        self._cancel_motion.set()
        self._motion_token = None
        self._mode = "idle"
        self._latch = Twist()
        self._last_key = None
        self._writing = False
        self._write_id += 1
        self._clouds = {}
        self._poses_mm = {}
        self._frames_ok = False
        self._frame_error = "frame system not loaded"
        self._frames_checked_at = 0.0
        live.release(self._body)
        self._body = None
        self._body_version = -1
        self._body_settings = live.BodySettings.from_attrs(attrs)
        self._moving_cameras = {}
        self._camera_notes = {}

        self._child = child  # type: ignore[assignment]
        self._cameras = cameras
        self._camera_names = camera_names
        self._base_name = base_name
        self._source_timeout_s = _positive(attrs, "source_timeout_s", DEFAULT_SOURCE_TIMEOUT_S)
        self._control_rate_hz = _positive(attrs, "control_rate_hz", DEFAULT_CONTROL_RATE_HZ)
        self._image_rate_hz = _positive(attrs, "image_rate_hz", DEFAULT_IMAGE_RATE_HZ)
        self._z_min_m = _float(attrs, "z_min", DEFAULT_Z_MIN_M)
        self._z_max_m = _float(attrs, "z_max", DEFAULT_Z_MAX_M)
        self._max_range_m = _float(attrs, "max_range_m", 0.0)
        self._robot_radius_m = _positive(attrs, "robot_radius", DEFAULT_ROBOT_RADIUS_M)
        self._length_override = _optional_positive(attrs, "footprint_length_m")
        self._width_override = _optional_positive(attrs, "footprint_width_m")
        self._assumed_max_linear_mps = _positive(attrs, "assumed_max_linear_mps", DEFAULT_ASSUMED_MAX_LINEAR_MPS)
        self._assumed_max_angular_dps = _positive(attrs, "assumed_max_angular_dps", DEFAULT_ASSUMED_MAX_ANGULAR_DPS)
        length, width = resolve_footprint(
            None,
            length_m=self._length_override,
            width_m=self._width_override,
            robot_radius_m=self._robot_radius_m,
        )
        self._set_guard(length, width, attrs)
        self._spawn()

    def _set_guard(self, length_m: float, width_m: float, attrs: Mapping[str, Any]) -> None:
        self._guard = GuardConfig(
            length_m=length_m,
            width_m=width_m,
            padding_m=_positive(attrs, "padding_m", DEFAULT_PADDING_M),
            stop_gap_m=_nonnegative(attrs, "stop_gap_m", DEFAULT_STOP_GAP_M),
            time_to_collision_s=_positive(attrs, "time_to_collision_s", DEFAULT_TIME_TO_COLLISION_S),
            min_points=max(1, int(_positive(attrs, "min_points", DEFAULT_MIN_POINTS))),
        )

    def _spawn(self) -> None:
        if self._closed:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        gen = self._gen
        self._tasks = [
            self._start_loop(loop, "images", gen),
            self._start_loop(loop, "control", gen),
        ]

    def _start_loop(self, loop: asyncio.AbstractEventLoop, which: str, gen: int) -> asyncio.Task:
        body = self._image_loop(gen) if which == "images" else self._control_loop(gen)
        task = loop.create_task(body, name=f"{self.name}-{which}")

        def _done(done: asyncio.Task) -> None:
            if self._closed or gen != self._gen or done.cancelled():
                return
            exc = done.exception()
            LOGGER.error("avoidance %r %s loop exited (%s); restarting", self.name, which, exc)
            try:
                restarted = self._start_loop(asyncio.get_running_loop(), which, gen)
            except RuntimeError:
                return
            self._tasks = [item for item in self._tasks if item is not done]
            self._tasks.append(restarted)

        task.add_done_callback(_done)
        return task

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._gen += 1
        self._cancel_motion.set()
        tasks = list(self._tasks)
        for task in tasks:
            task.cancel()
        for task in tasks:
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass
        self._tasks = []
        live.release(self._body)
        self._body = None
        if self._child is not None:
            try:
                await self._child.stop()
            except Exception:  # noqa: BLE001
                LOGGER.warning("avoidance %r failed to stop child on close", self.name)

    def _lock(self) -> asyncio.Lock:
        if self._write_lock is None:
            self._write_lock = asyncio.Lock()
        return self._write_lock

    async def _image_loop(self, gen: int) -> None:
        period = 1.0 / self._image_rate_hz
        next_due = time.monotonic()
        while gen == self._gen and not self._closed:
            now = time.monotonic()
            if now < next_due:
                await asyncio.sleep(next_due - now)
            started = time.monotonic()
            try:
                await self._refresh_frames()
                await self._refresh_clouds()
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                LOGGER.warning("avoidance %r image refresh failed: %s", self.name, exc)
            # Skip backlog instead of spinning catch-up refreshes that peg CPU.
            next_due = max(started + period, time.monotonic())

    def _note_frame_error(self, message: str) -> None:
        self._frames_ok = False
        if message != self._frame_error:
            LOGGER.warning("avoidance %r %s", self.name, message)
        self._frame_error = message

    async def _refresh_frames(self) -> None:
        now = time.monotonic()
        if self._frames_ok and now - self._frames_checked_at < 2.0:
            return
        robot = get_parent_robot()
        if robot is None:
            self._note_frame_error("module parent robot is unavailable")
            return
        try:
            configs = await fetch_frame_system_config(robot)
        except Exception as exc:  # noqa: BLE001
            self._note_frame_error(f"frame system read failed: {exc}")
            return
        self._frames_checked_at = time.monotonic()
        tree = FrameTree.from_configs(configs)
        poses: Dict[str, np.ndarray] = {}
        moving: Dict[str, Tuple[str, ...]] = {}
        missing: list[str] = []
        for name in self._camera_names:
            transform = camera_pose_mm(tree, name, self._base_name)
            if transform is None:
                missing.append(name)
                continue
            poses[name] = transform
            carriers = tuple(tree.depends_on(name))
            if carriers:
                moving[name] = carriers
        box = base_box_forward_lateral(configs, self._base_name)
        length, width = resolve_footprint(
            box,
            length_m=self._length_override,
            width_m=self._width_override,
            robot_radius_m=self._robot_radius_m,
        )
        if (length, width) != (self._guard.length_m, self._guard.width_m):
            # Which parts reach past the base depends on the base.
            self._body_version = -1
        self._guard = dataclasses.replace(self._guard, length_m=length, width_m=width)
        self._poses_mm = poses
        self._moving_cameras = moving
        self._ensure_body(robot, poses_cameras=bool(moving))
        if missing:
            self._note_frame_error(
                f"cameras {missing} are not framed on base {self._base_name!r}; "
                "parent each camera to that base (or a link under it), not world"
            )
            return
        self._frames_ok = True
        self._frame_error = ""

    @property
    def _body_filters(self) -> bool:
        """Whether the robot body filters the clouds and adds parts (``robot_body`` on)."""
        return self._body is not None and self._body_settings.enabled

    def _ensure_body(self, robot: Any, *, poses_cameras: bool) -> Optional[live.BodyTracker]:
        """The robot-body tracker for this base, started on first use.

        It runs with ``robot_body`` on, and also with it off when a camera
        rides on an arm: the arm's joints say where that camera points. With
        it off, nothing is filtered and no parts are added.
        """
        if self._body is None and (self._body_settings.enabled or poses_cameras):
            self._body = live.acquire(
                self._base_name,
                dataclasses.replace(self._body_settings, enabled=True),
                robot,
                asyncio.get_running_loop(),
                logger=lambda message: LOGGER.info("avoidance %r %s", self.name, message),
            )
            self._body_version = -1
        return self._body

    def _camera_pose(self, name: str) -> Optional[np.ndarray]:
        """Where camera ``name`` is in the base now (millimetres); None when unknown.

        A camera on an arm is posed with the arm's latest joints. Until those
        have been read, its clouds are not used, and driving holds once they
        go stale.
        """
        carriers = self._moving_cameras.get(name)
        if not carriers:
            return self._poses_mm.get(name)
        body = self._body
        pose = None
        if body is not None and all(c in body.snapshot.inputs for c in carriers):
            pose = body.pose_of(name, base_link=False)
        note = "" if pose is not None else f"joints of {list(carriers)} not read yet"
        if note != self._camera_notes.get(name, ""):
            if note:
                LOGGER.warning("avoidance %r camera %r rides on an arm whose %s", self.name, name, note)
            else:
                LOGGER.info("avoidance %r camera %r posed through %s", self.name, name, list(carriers))
            self._camera_notes[name] = note
        return None if pose is None else metres_to_millimetres(pose)

    def _self_filter(self):
        """``prepare_base_points``'s filter for the robot's own returns, or None."""
        body = self._body
        if not self._body_filters or body is None or not body.snapshot.shapes:
            return None

        def own(points_m: np.ndarray, thinned: bool) -> np.ndarray:
            return body.self_returns(viam_to_base_link(points_m), cords=not thinned)

        return own

    def _body_boxes(self) -> Tuple[Tuple[float, float, float, float, float, float], ...]:
        """Where returns stay at full resolution for the cord check: each part grown by ``cord_reach_m``.

        Boxes are ``(x_min, x_max, y_min, y_max, z_min, z_max)`` in Viam base
        axes, metres. Empty when cords are not looked for.
        """
        body = self._body
        settings = self._body_settings
        if not self._body_filters or body is None or settings.cord_max_points <= 0:
            return ()
        pad = max(settings.cord_reach_m, settings.filter_margin_m)
        return tuple(
            (
                -float(p.y_max) - pad,
                -float(p.y_min) + pad,
                float(p.x_min) - pad,
                float(p.x_max) + pad,
                float(p.z_min) - pad,
                float(p.z_max) + pad,
            )
            for p in body.parts()
        )

    def _sync_parts(self) -> None:
        """Copy the body's parts into the guard when the body has moved."""
        body = self._body
        if not self._body_filters or body is None:
            if self._guard.parts:
                self._guard = dataclasses.replace(self._guard, parts=())
            return
        version = body.version
        if version == self._body_version:
            return
        parts = parts_in_base_axes(body.parts(), self._guard.length_m, self._guard.width_m)
        self._guard = dataclasses.replace(self._guard, parts=parts)
        self._body_version = version

    async def _refresh_clouds(self) -> None:
        if not self._frames_ok:
            return

        async def _one(name: str) -> None:
            camera = self._cameras.get(name)
            pose = self._camera_pose(name)
            if camera is None or pose is None:
                return
            self_filter = self._self_filter()
            body_boxes = self._body_boxes() if self_filter is not None else ()
            try:
                data = await abandon_after(
                    camera.get_point_cloud(timeout=CLOUD_RPC_TIMEOUT_S),
                    CLOUD_RPC_TIMEOUT_S,
                )
            except TimeoutError:
                LOGGER.warning(
                    "avoidance %r camera %r point cloud timed out; retrying",
                    self.name,
                    name,
                )
                return
            raw = data[0] if isinstance(data, tuple) else data
            loop = asyncio.get_running_loop()
            length = self._guard.length_m
            width = self._guard.width_m
            min_points = self._guard.min_points
            points = await loop.run_in_executor(
                None,
                lambda: prepare_base_points(
                    parse_pcd(raw),
                    pose,
                    z_min_m=self._z_min_m,
                    z_max_m=self._z_max_m,
                    footprint_length_m=length,
                    footprint_width_m=width,
                    max_range_m=self._max_range_m,
                    max_points=MAX_CLOUD_POINTS,
                    self_filter=self_filter,
                    body_boxes_m=body_boxes,
                    per_cell=min_points,
                ),
            )
            self._clouds[name] = (time.monotonic(), points)

        results = await asyncio.gather(*(_one(name) for name in self._camera_names), return_exceptions=True)
        for name, result in zip(self._camera_names, results):
            if isinstance(result, Exception):
                LOGGER.warning("avoidance %r camera %r failed: %s", self.name, name, result)

    async def _control_loop(self, gen: int) -> None:
        period = 1.0 / self._control_rate_hz
        while gen == self._gen and not self._closed:
            started = time.monotonic()
            try:
                if self._mode == "velocity":
                    result = self._evaluate(self._latch)
                    await self._publish(result, mode_expected="velocity")
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                LOGGER.warning("avoidance %r control tick failed: %s", self.name, exc)
            await asyncio.sleep(max(0.0, period - (time.monotonic() - started)))

    def _observation(self) -> tuple[np.ndarray, bool]:
        """Merged base-frame points, and whether any camera is missing or stale."""
        if not self._frames_ok:
            return np.empty((0, 2)), True
        now = time.monotonic()
        chunks: list[np.ndarray] = []
        for name in self._camera_names:
            cached = self._clouds.get(name)
            if cached is None or now - cached[0] > self._source_timeout_s:
                return np.empty((0, 2)), True
            if cached[1].size:
                chunks.append(cached[1])
        if not chunks:
            return np.empty((0, 2)), False
        points = np.concatenate(chunks, axis=0)
        # Keep what every occupied cell needs to count as an obstacle, not every k-th point.
        return thin_by_cell(points, GUARD_MAX_POINTS, self._guard.min_points), False

    def _evaluate(self, twist: Twist) -> GuardResult:
        self._sync_parts()
        points, stale = self._observation()
        if stale or not self._frames_ok:
            reason = self._frame_error or self._stale_reason()
            if reason != self._block_reason:
                LOGGER.warning("avoidance %r holding motion: %s", self.name, reason)
                self._block_reason = reason
        elif self._block_reason:
            self._block_reason = ""
        result = decide(twist, points, self._guard, frames_ok=self._frames_ok, stale=stale)
        self._last_result = result
        return result

    def _stale_reason(self) -> str:
        now = time.monotonic()
        stale = []
        for name in self._camera_names:
            cached = self._clouds.get(name)
            if cached is None:
                stale.append(f"{name} has no cloud")
            elif now - cached[0] > self._source_timeout_s:
                stale.append(f"{name} cloud is {now - cached[0]:.1f}s old")
        return "camera cloud stale: " + ", ".join(stale) if stale else "camera cloud stale"

    async def _publish(self, result: GuardResult, *, mode_expected: str) -> None:
        async with self._lock():
            if self._mode != mode_expected or self._child is None or self._writing:
                return
            key = _twist_key(result)
            if key == self._last_key:
                return
            self._last_key = key
            self._write_id += 1
            write_id = self._write_id
            self._writing = True
            child = self._child
        try:
            await self._send_child(child, result)
        finally:
            async with self._lock():
                if self._write_id == write_id:
                    self._writing = False
                superseded = self._mode != mode_expected
        if superseded:
            try:
                await abandon_after(child.stop(), CHILD_RPC_TIMEOUT_S)
            except TimeoutError:
                LOGGER.warning("avoidance %r underlying base stop timed out", self.name)

    async def _send_child(self, child: Base, result: GuardResult) -> None:
        key = _twist_key(result)
        try:
            if key == (0.0, 0.0, 0.0):
                await abandon_after(child.stop(), CHILD_RPC_TIMEOUT_S)
            else:
                await abandon_after(
                    child.set_velocity(
                        Vector3(x=result.twist.vx_mps * 1000.0, y=result.twist.vy_mps * 1000.0, z=0.0),
                        Vector3(x=0.0, y=0.0, z=math.degrees(result.twist.wz_rad_s)),
                    ),
                    CHILD_RPC_TIMEOUT_S,
                )
        except TimeoutError:
            LOGGER.warning("avoidance %r underlying base command timed out; will retry", self.name)
            async with self._lock():
                if self._last_key == key:
                    self._last_key = None
        except Exception:
            LOGGER.warning("avoidance %r underlying base command failed; will retry", self.name)
            async with self._lock():
                if self._last_key == key:
                    self._last_key = None
            raise

    def _status(self) -> Dict[str, Any]:
        now = time.monotonic()
        cameras: Dict[str, Any] = {}
        half_length = self._guard.length_m / 2.0
        for name in self._camera_names:
            cached = self._clouds.get(name)
            points = None if cached is None else cached[1]
            info: Dict[str, Any] = {
                "age_s": None if cached is None else now - cached[0],
                "points": 0 if points is None else int(len(points)),
            }
            pose = self._camera_pose(name)
            if pose is not None:
                info["forward_y"] = float(pose[1, 2])
                info["origin_y_mm"] = float(pose[1, 3])
            if name in self._moving_cameras:
                info["moves_with"] = list(self._moving_cameras[name])
            if points is not None and len(points):
                ahead = points[:, 1]
                info["y_min"] = float(np.min(ahead))
                info["y_max"] = float(np.max(ahead))
                info["y_p50"] = float(np.median(ahead))
                info["behind"] = int(np.sum(ahead < -half_length))
            cameras[name] = info
        free = self._last_result.free_m
        return {
            "action": self._last_result.action,
            "free_m": None if not math.isfinite(free) else free,
            "frames_ok": self._frames_ok,
            "frame_error": self._frame_error,
            "footprint_m": {
                "length": self._guard.length_m,
                "width": self._guard.width_m,
            },
            # Boxes past the base (metres, +Y forward, +X right) swept with it.
            "parts_m": [
                {"x": [round(x0, 3), round(x1, 3)], "y": [round(y0, 3), round(y1, 3)]}
                for x0, x1, y0, y1 in self._guard.parts
            ],
            "robot_body": (
                {**self._body.status(), "enabled": self._body_settings.enabled}
                if self._body is not None
                else {"enabled": False}
            ),
            "cameras": cameras,
            "linear_mm_s": {
                "x": self._last_result.twist.vx_mps * 1000.0,
                "y": self._last_result.twist.vy_mps * 1000.0,
            },
            "angular_deg_s": {"z": math.degrees(self._last_result.twist.wz_rad_s)},
        }

    async def set_velocity(
        self,
        linear: Vector3,
        angular: Vector3,
        *,
        extra: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> None:
        del extra, timeout, kwargs
        self._begin_velocity(
            Twist(
                vx_mps=float(linear.x) / 1000.0,
                vy_mps=float(linear.y) / 1000.0,
                wz_rad_s=math.radians(float(angular.z)),
            )
        )
        await self._publish(self._evaluate(self._latch), mode_expected="velocity")

    async def set_power(
        self,
        linear: Vector3,
        angular: Vector3,
        *,
        extra: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> None:
        del extra, timeout, kwargs
        self._begin_velocity(
            Twist(
                vx_mps=float(linear.x) * self._assumed_max_linear_mps,
                vy_mps=float(linear.y) * self._assumed_max_linear_mps,
                wz_rad_s=math.radians(float(angular.z) * self._assumed_max_angular_dps),
            )
        )
        await self._publish(self._evaluate(self._latch), mode_expected="velocity")

    def _begin_velocity(self, twist: Twist) -> None:
        self._cancel_motion.set()
        self._motion_token = None
        self._mode = "velocity"
        self._latch = twist

    async def stop(
        self,
        *,
        extra: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> None:
        del extra, timeout, kwargs
        self._cancel_motion.set()
        self._motion_token = None
        self._latch = Twist()
        self._mode = "idle"
        self._last_result = GuardResult(Twist(), "stop", self._last_result.free_m)
        child = self._child
        async with self._lock():
            self._last_key = (0.0, 0.0, 0.0)
        if child is not None:
            try:
                await abandon_after(child.stop(), CHILD_RPC_TIMEOUT_S)
            except TimeoutError:
                LOGGER.warning("avoidance %r underlying base stop timed out", self.name)
                async with self._lock():
                    self._last_key = None

    async def move_straight(
        self,
        distance: int,
        velocity: float,
        *,
        extra: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> None:
        del extra, timeout
        if distance == 0 or velocity == 0:
            await self.stop()
            return
        signed_mm = float(distance if velocity >= 0 else -distance)
        speed_mps = abs(float(velocity)) / 1000.0
        direction = math.copysign(1.0, signed_mm)
        await self._run_motion(
            remaining=abs(signed_mm) / 1000.0,
            twist=Twist(vy_mps=direction * speed_mps),
            speed=speed_mps,
            operation=self.get_operation(kwargs),
            what="move_straight",
            angular=False,
        )

    async def spin(
        self,
        angle: float,
        velocity: float,
        *,
        extra: Optional[Dict[str, Any]] = None,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> None:
        del extra, timeout
        if angle == 0 or velocity == 0:
            await self.stop()
            return
        signed_deg = float(angle if velocity >= 0 else -angle)
        speed_rad_s = math.radians(abs(float(velocity)))
        direction = math.copysign(1.0, signed_deg)
        await self._run_motion(
            remaining=math.radians(abs(signed_deg)),
            twist=Twist(wz_rad_s=direction * speed_rad_s),
            speed=speed_rad_s,
            operation=self.get_operation(kwargs),
            what="spin",
            angular=True,
        )

    async def _run_motion(
        self,
        *,
        remaining: float,
        twist: Twist,
        speed: float,
        operation,
        what: str,
        angular: bool,
    ) -> None:
        token = object()
        self._motion_token = token
        self._cancel_motion = asyncio.Event()
        self._mode = "trajectory"
        self._latch = Twist()
        period = 1.0 / self._control_rate_hz
        try:
            while remaining > 1e-4:
                if self._motion_token is not token or self._cancel_motion.is_set():
                    return
                if await operation.is_cancelled():
                    return
                result = self._evaluate(twist)
                if result.action == "stop" or result.twist.planar_speed + abs(result.twist.wz_rad_s) < 1e-4:
                    raise ObstacleStop(
                        f"{what} stopped with {remaining:.3f} remaining: obstacle inside stopping distance"
                    )
                async with self._lock():
                    if self._motion_token is not token or self._mode != "trajectory" or self._writing:
                        return
                    key = _twist_key(result)
                    if key == self._last_key:
                        return
                    self._last_key = key
                    self._write_id += 1
                    write_id = self._write_id
                    self._writing = True
                    child = self._child
                if child is None:
                    async with self._lock():
                        if self._write_id == write_id:
                            self._writing = False
                    return
                try:
                    await self._send_child(child, result)
                finally:
                    async with self._lock():
                        if self._write_id == write_id:
                            self._writing = False
                step = min(period, remaining / max(speed, 1e-6))
                await asyncio.sleep(step)
                traveled = (abs(result.twist.wz_rad_s) if angular else result.twist.planar_speed) * step
                remaining -= traveled
        finally:
            if self._motion_token is token:
                self._motion_token = None
                self._mode = "idle"
                self._latch = Twist()
                child = self._child
                async with self._lock():
                    self._last_key = (0.0, 0.0, 0.0)
                if child is not None:
                    try:
                        await abandon_after(child.stop(), CHILD_RPC_TIMEOUT_S)
                    except TimeoutError:
                        LOGGER.warning("avoidance %r underlying base stop timed out", self.name)

    async def is_moving(self) -> bool:
        if self._mode == "trajectory":
            return True
        if self._child is None:
            return False
        return await self._child.is_moving()

    async def get_properties(self, *, timeout: Optional[float] = None, **kwargs) -> Base.Properties:
        del kwargs
        if self._child is None:
            raise RuntimeError(f"avoidance base {self.name!r} has no underlying base")
        return await self._child.get_properties(timeout=timeout)

    async def get_geometries(self, *, extra: Optional[Dict[str, Any]] = None, timeout: Optional[float] = None):
        if self._child is None:
            raise RuntimeError(f"avoidance base {self.name!r} has no underlying base")
        return await self._child.get_geometries(extra=extra, timeout=timeout)

    async def get_status(self, *, timeout: Optional[float] = None, **kwargs) -> Mapping[str, ValueTypes]:
        del kwargs
        if self._child is None:
            return self._status()
        try:
            child_status = await self._child.get_status(timeout=timeout)
        except Exception:  # noqa: BLE001
            child_status = {}
        return {"avoidance": self._status(), "base": dict(child_status)}

    async def do_command(
        self,
        command: Mapping[str, ValueTypes],
        *,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> Mapping[str, ValueTypes]:
        if command.get("command") == "avoidance_status":
            commanded = self._latch if self._mode == "velocity" else Twist()
            self._evaluate(commanded)
            return self._status()
        if self._child is None:
            raise RuntimeError(f"avoidance base {self.name!r} has no underlying base")
        return await self._child.do_command(command, timeout=timeout, **kwargs)


def _twist_key(result: GuardResult) -> Tuple[float, float, float]:
    return (
        round(result.twist.vx_mps, 4),
        round(result.twist.vy_mps, 4),
        round(result.twist.wz_rad_s, 4),
    )


def parts_in_base_axes(
    parts: Sequence[Any], length_m: float, width_m: float
) -> Tuple[Tuple[float, float, float, float], ...]:
    """robot-body parts (base_link: +x forward, +y left) as guard boxes in Viam base axes.

    Each becomes ``(x_min, x_max, y_min, y_max)`` with +Y forward and +X right.
    A part that stays within the base adds nothing and is left out.
    """
    half_length = length_m / 2.0 + PART_TOLERANCE_M
    half_width = width_m / 2.0 + PART_TOLERANCE_M
    rows = []
    for part in parts:
        x0, x1 = -float(part.y_max), -float(part.y_min)
        y0, y1 = float(part.x_min), float(part.x_max)
        if x0 >= -half_width and x1 <= half_width and y0 >= -half_length and y1 <= half_length:
            continue
        rows.append((x0, x1, y0, y1))
    return tuple(rows)


def _float(attrs: Mapping[str, Any], key: str, default: float) -> float:
    value = attrs.get(key, default)
    try:
        result = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(result):
        return default
    return result


def _positive(attrs: Mapping[str, Any], key: str, default: float) -> float:
    value = _float(attrs, key, default)
    return value if value > 0 else default


def _nonnegative(attrs: Mapping[str, Any], key: str, default: float) -> float:
    value = _float(attrs, key, default)
    return value if value >= 0 else default


def _optional_positive(attrs: Mapping[str, Any], key: str) -> Optional[float]:
    if key not in attrs or attrs[key] is None:
        return None
    value = _float(attrs, key, 0.0)
    if value <= 0:
        return None
    return value


Registry.register_resource_creator(
    Base.API,
    AvoidanceBase.MODEL,
    ResourceCreatorRegistration(AvoidanceBase.new, AvoidanceBase.validate_config),
)
