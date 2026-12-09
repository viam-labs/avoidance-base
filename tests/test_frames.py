"""Frame-system chain and footprint tests.

Orientation vectors themselves are tested in robot-body (its
tests/test_orientation.py), which took over this module's RDK port. These
check the module's use of it, from the same protos viam-server sends.
"""

from __future__ import annotations

import ast
import importlib
import math
import pathlib
import sys

import numpy as np
import pytest
from viam.proto.common import Geometry, Pose, PoseInFrame, RectangularPrism, Transform, Vector3
from viam.proto.robot import FrameSystemConfig

from src.frames import FrameTree, base_box_forward_lateral, camera_pose_mm, resolve_footprint


def _part(name: str, parent: str, pose: Pose, box: tuple[float, float, float] | None = None):
    geometry = None
    if box is not None:
        geometry = Geometry(box=RectangularPrism(dims_mm=Vector3(x=box[0], y=box[1], z=box[2])))
    return FrameSystemConfig(
        frame=Transform(
            reference_frame=name,
            pose_in_observer_frame=PoseInFrame(reference_frame=parent, pose=pose),
            physical_object=geometry,
        )
    )


def _identity(x: float, y: float, z: float) -> Pose:
    return Pose(x=x, y=y, z=z, o_x=0, o_y=0, o_z=1, theta=0)


def pose_matrix_in_destination(configs, frame_name: str, destination: str):
    """``destination_T_frame`` (millimetres), or ``None`` when the frame is not on it."""
    return camera_pose_mm(FrameTree.from_configs(configs), frame_name, destination)


def _rx(deg: float) -> np.ndarray:
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def test_camera_parented_to_world_is_rejected():
    configs = [
        _part("cart", "world", _identity(0, 0, 0)),
        _part("cam", "world", _identity(0, 200, 300)),
    ]
    assert pose_matrix_in_destination(configs, "cam", "cart") is None


def test_camera_chain_must_reach_the_base():
    configs = [
        _part("cart", "world", _identity(0, 0, 0)),
        _part("mast", "world", _identity(0, 100, 0)),
        _part("cam", "mast", _identity(0, 50, 0)),
    ]
    assert pose_matrix_in_destination(configs, "cam", "cart") is None
    assert pose_matrix_in_destination(configs, "missing", "cart") is None


def test_camera_mounted_through_a_link_on_the_base():
    configs = [
        _part("cart", "world", _identity(0, 0, 90), box=(400, 800, 200)),
        _part("mast", "cart", _identity(0, 100, 0)),
        _part("cam", "mast", _identity(10, 50, 200)),
    ]
    transform = pose_matrix_in_destination(configs, "cam", "cart")
    assert transform is not None
    assert transform[:3, 3] == pytest.approx([10.0, 150.0, 200.0])
    box = base_box_forward_lateral(configs, "cart")
    assert box == (0.8, 0.4)
    length, width = resolve_footprint(box, length_m=None, width_m=0.5, robot_radius_m=0.25)
    assert length == 0.8
    assert width == 0.5
    length, width = resolve_footprint(None, length_m=None, width_m=None, robot_radius_m=0.25)
    assert (length, width) == (0.5, 0.5)


def test_orbbec_forward_axis_is_base_forward():
    # Live cart: orbbec ov (0, 1, 0, -90). +Z is optical forward and must land on +Y.
    pose = Pose(x=0, y=230, z=310, o_x=0, o_y=1, o_z=0, theta=-90)
    configs = [
        _part("cart", "world", _identity(0, 0, 0)),
        _part("cam", "cart", pose),
    ]
    transform = pose_matrix_in_destination(configs, "cam", "cart")
    assert transform is not None
    point = transform[:3, :3] @ [0.0, 0.0, 1000.0] + transform[:3, 3]
    assert point == pytest.approx([0.0, 1230.0, 310.0], abs=1e-4)


def test_readme_camera_optical_example():
    # README: ov (x=0, y=-1, z=0, th=90). That is 90 degrees about +X: optical +X stays right, and
    # optical +Z (forward) points along base -Y.
    configs = [
        _part("cart", "world", _identity(0, 0, 0)),
        _part("cam", "cart", Pose(x=0, y=200, z=300, o_x=0, o_y=-1, o_z=0, theta=90)),
    ]
    rotation = pose_matrix_in_destination(configs, "cam", "cart")[:3, :3]
    np.testing.assert_allclose(rotation, _rx(90), atol=1e-12)
    np.testing.assert_allclose(rotation @ [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], atol=1e-12)
    np.testing.assert_allclose(rotation @ [0.0, 0.0, 1.0], [0.0, -1.0, 0.0], atol=1e-12)


def test_no_module_imports_viam_spatialmath():
    # viam.spatialmath needs viam-sdk releases that require Python 3.10+; Python 3.8 machines get
    # viam-sdk 0.72 without it. Keep it out of the module, including lazy imports inside functions.
    import robot_body

    roots = [
        pathlib.Path(__file__).resolve().parents[1].joinpath("src"),
        pathlib.Path(robot_body.__file__).resolve().parent,
    ]
    offenders = []
    for path in sorted(p for root in roots for p in root.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(), str(path))):
            if isinstance(node, ast.ImportFrom):
                names = [node.module or ""] + [f"{node.module}.{alias.name}" for alias in node.names]
            elif isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            else:
                continue
            if any(name == "viam.spatialmath" or name.startswith("viam.spatialmath.") for name in names):
                offenders.append(f"{path.name}:{node.lineno}")
    assert offenders == [], f"viam.spatialmath imported at {offenders}"


def test_frames_work_without_viam_spatialmath(monkeypatch):
    # viam.spatialmath only exists in viam-sdk releases that need Python 3.10+. On Python 3.8
    # (e.g. Jetson JetPack 5) pip installs viam-sdk 0.72, which doesn't have it.
    monkeypatch.setitem(sys.modules, "viam.spatialmath", None)
    frames = importlib.reload(importlib.import_module("src.frames"))
    configs = [
        _part("cart", "world", _identity(0, 0, 0)),
        _part("cam", "cart", Pose(x=0, y=230, z=310, o_x=0, o_y=1, o_z=0, theta=-90)),
    ]
    assert frames.camera_pose_mm(frames.FrameTree.from_configs(configs), "cam", "cart") is not None


def test_camera_on_an_arm_is_posed_through_its_joints():
    # A one-joint arm on the front of the cart, turning about +Z, reaching 400 mm
    # along its +X; a camera at its end.
    model = {
        "name": "arm",
        "kinematic_param_type": "SVA",
        "links": [{"id": "reach", "parent": "shoulder", "translation": {"x": 400}}],
        "joints": [{"id": "shoulder", "type": "revolute", "parent": "world", "axis": {"z": 1}}],
    }
    from viam.utils import dict_to_struct

    arm = FrameSystemConfig(
        frame=Transform(
            reference_frame="arm",
            pose_in_observer_frame=PoseInFrame(reference_frame="cart", pose=_identity(0, 300, 500)),
        ),
        kinematics=dict_to_struct(model),
    )
    configs = [
        _part("cart", "world", _identity(0, 0, 0)),
        arm,
        _part("wrist-cam", "arm", _identity(0, 0, 0)),
    ]
    tree = FrameTree.from_configs(configs)
    assert tree.depends_on("wrist-cam") == ["arm"]
    # Joint at 0: the arm's +X is the cart's +X (right).
    at_zero = camera_pose_mm(tree, "wrist-cam", "cart")
    assert at_zero[:3, 3] == pytest.approx([400.0, 300.0, 500.0])
    # Joint at 90: it swings to point forward.
    turned = camera_pose_mm(tree, "wrist-cam", "cart", {"arm": [90.0]})
    assert turned[:3, 3] == pytest.approx([0.0, 700.0, 500.0], abs=1e-9)
