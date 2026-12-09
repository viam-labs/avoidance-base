"""Stop versus slow decisions."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.guard import GuardConfig, Twist, body_reach_m, decide, regulate


def _cfg(**overrides) -> GuardConfig:
    values = dict(
        length_m=0.6,
        width_m=0.4,
        padding_m=0.05,
        stop_gap_m=0.04,
        time_to_collision_s=1.2,
        min_points=1,
    )
    values.update(overrides)
    return GuardConfig(**values)


def test_near_point_stops_and_farther_point_only_slows():
    cfg = _cfg()
    command = Twist(vy_mps=1.0)
    stopped = regulate(command, np.array([[0.0, 0.32]]), cfg)
    assert stopped.action == "stop"
    assert stopped.twist.vy_mps == 0.0

    slowed = regulate(command, np.array([[0.0, 0.85]]), cfg)
    assert slowed.action == "slow"
    assert 0.3 < slowed.twist.vy_mps < 0.5
    assert slowed.twist.wz_rad_s == 0.0


def test_speckle_below_min_points_is_ignored():
    cfg = _cfg(min_points=3)
    command = Twist(vy_mps=0.4)
    result = regulate(command, np.array([[0.0, 0.32], [0.01, 0.32]]), cfg)
    assert result.action == "clear"
    assert result.twist.vy_mps == 0.4


def test_stale_cloud_stops():
    result = decide(
        Twist(vy_mps=0.5),
        np.empty((0, 2)),
        _cfg(),
        frames_ok=True,
        stale=True,
    )
    assert result.action == "stop"
    assert result.twist.planar_speed == 0.0


def test_unresolved_frames_stop():
    result = decide(
        Twist(vy_mps=0.5),
        np.array([[0.0, 5.0]]),
        _cfg(),
        frames_ok=False,
        stale=False,
    )
    assert result.action == "stop"


def test_contact_ahead_blocks_forward_and_allows_reverse():
    cfg = _cfg()
    ahead = np.array([[0.0, 0.32]])
    forward = regulate(Twist(vy_mps=0.4), ahead, cfg)
    assert forward.action == "stop"
    assert forward.twist.vy_mps == 0.0

    reverse = regulate(Twist(vy_mps=-0.4), ahead, cfg)
    assert reverse.action == "clear"
    assert math.isclose(reverse.twist.vy_mps, -0.4)


def test_front_wall_blocks_approach_and_allows_reverse_or_strafe():
    cfg = _cfg(min_points=3)
    # Corners included: a 360 scan of a wall ahead is not only on the centerline.
    xs = np.linspace(-1.0, 1.0, 11)
    wall = np.stack([xs, np.full(xs.shape, 0.32)], axis=1)
    assert regulate(Twist(vy_mps=0.4), wall, cfg).action == "stop"
    reverse = regulate(Twist(vy_mps=-0.4), wall, cfg)
    assert reverse.action == "clear"
    assert math.isclose(reverse.twist.vy_mps, -0.4)
    strafe = regulate(Twist(vx_mps=0.4), wall, cfg)
    assert strafe.action == "clear"
    assert math.isclose(strafe.twist.vx_mps, 0.4)


def test_contact_on_both_ends_blocks_reverse_too():
    both = np.array([[0.0, 0.32], [0.0, -0.32]])
    assert regulate(Twist(vy_mps=-0.4), both, _cfg()).action == "stop"


def test_clear_path_keeps_the_command_and_curvature():
    result = regulate(Twist(vy_mps=0.3, wz_rad_s=0.2), np.array([[2.0, 0.0]]), _cfg())
    assert result.action == "clear"
    assert math.isclose(result.twist.vy_mps, 0.3)
    assert math.isclose(result.twist.wz_rad_s, 0.2)


# An arm held straight out ahead: 0.6 m past the 0.3 m bumper, 0.1 m wide.
ARM_AHEAD = ((-0.05, 0.05, 0.3, 0.9),)
# An arm held straight out to the right.
ARM_RIGHT = ((0.2, 0.9, -0.05, 0.05),)


def test_an_arm_held_out_stops_before_the_gripper_meets_a_wall():
    xs = np.linspace(-1.0, 1.0, 21)
    wall = np.stack([xs, np.full(xs.shape, 1.0)], axis=1)
    command = Twist(vy_mps=0.4)
    without = regulate(command, wall, _cfg())
    with_arm = regulate(command, wall, _cfg(parts=ARM_AHEAD))
    # The base alone has 0.65 m; the gripper only 0.05 m.
    assert without.free_m > 0.6
    assert with_arm.free_m < 0.1
    assert with_arm.twist.vy_mps < without.twist.vy_mps
    # Backing away is still free.
    assert regulate(Twist(vy_mps=-0.4), wall, _cfg(parts=ARM_AHEAD)).action == "clear"


def test_turning_does_not_swing_an_arm_through_a_post():
    post = np.array([[0.6, 0.3]])  # ahead and to the right, past the base's sweep
    assert regulate(Twist(wz_rad_s=0.5), post, _cfg()).action == "clear"
    # Counterclockwise swings the arm on the right forward, into the post.
    toward = regulate(Twist(wz_rad_s=0.5), post, _cfg(parts=ARM_RIGHT))
    assert toward.action in ("slow", "stop")
    assert toward.twist.wz_rad_s < 0.5
    # Clockwise swings it back, away from the post.
    assert regulate(Twist(wz_rad_s=-0.5), post, _cfg(parts=ARM_RIGHT)).action == "clear"


def test_something_under_the_arm_may_be_left_but_not_pushed_deeper():
    # A box under the outstretched arm, 2 cm in from its right edge.
    box = np.array([[0.03, 0.6]])
    cfg = _cfg(parts=ARM_AHEAD)
    # Strafing right brings it deeper under the arm; strafing left takes it out.
    assert regulate(Twist(vx_mps=0.2), box, cfg).action == "stop"
    assert regulate(Twist(vx_mps=-0.2), box, cfg).action == "clear"
    # Driving on along the arm is fine until the base would reach the box.
    forward = regulate(Twist(vy_mps=0.2), box, cfg)
    assert forward.free_m == pytest.approx(0.25, abs=0.03)


def test_parts_widen_the_turn_reach():
    assert body_reach_m(_cfg()) == pytest.approx(math.hypot(0.3, 0.2))
    assert body_reach_m(_cfg(parts=ARM_RIGHT)) == pytest.approx(math.hypot(0.9, 0.05))


def test_points_out_of_reach_are_left_out_without_changing_any_decision(monkeypatch):
    import src.guard as guard

    rng = np.random.default_rng(9)
    twists = [Twist(vy_mps=0.4), Twist(vy_mps=-0.3), Twist(wz_rad_s=0.8), Twist(vx_mps=0.2, wz_rad_s=-0.4)]
    configs = [_cfg(), _cfg(parts=ARM_AHEAD), _cfg(parts=ARM_RIGHT)]
    clouds = [rng.uniform(-3, 3, (300, 2)) for _ in range(15)]
    pruned = [[regulate(t, c, cfg) for t in twists for cfg in configs] for c in clouds]
    monkeypatch.setattr(guard, "_within_reach", lambda points, cfg, travel_m: points)
    whole = [[regulate(t, c, cfg) for t in twists for cfg in configs] for c in clouds]
    assert pruned == whole
