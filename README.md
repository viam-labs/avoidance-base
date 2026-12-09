# avoidance-base

Wraps a Viam base and slows or stops it when camera point clouds show an obstacle.

The module provides one model, `viam-labs:base:avoidance` (`rdk:component:base`). It forwards base commands to an underlying base. `SetVelocity` and `SetPower` are latched and rechecked against the latest clouds. `MoveStraight` and `Spin` run as velocity loops so the same limit applies while they are in progress. The module does not steer around obstacles: it keeps the commanded curvature and reduces speed so the robot stays about `time_to_collision_s` from a hit. The check follows the commanded direction, the same way Nav2's collision monitor uses a velocity polygon and an approach time. A wall already inside the padding blocks motion that closes on it, and does not block backing up or sliding along it.

Point clouds come from any camera that implements `GetPointCloud` (lidar, depth camera, ultrasonic models that publish a cloud, and so on). Each cloud is transformed into the underlying base frame with the machine frame system. A camera is ignored, and driving stays stopped, until that camera's frame parents to the configured base. A camera parented to `world` does not count.

Clouds are thinned before the check by keeping up to `min_points` points in each 3 cm cell. A wall gives up most of its returns, and a chair leg keeps enough to count as an obstacle (taking every k-th point would thin it away). The check itself only looks at points the robot could reach in the distance it checks ahead.

`GetPointCloud` runs in the background at `image_rate_hz`. Drive commands use the cached cloud and do not wait on the camera. If any camera's cloud is older than `source_timeout_s`, or the frame chain is unresolved, the safe command is zero. A camera or base call that never returns is abandoned, so the next tick can drive again instead of staying stopped until the module is restarted.

## Configuration

```json
{
  "name": "safe-base",
  "api": "rdk:component:base",
  "model": "viam-labs:base:avoidance",
  "attributes": {
    "base": "cart",
    "cameras": ["front-depth", "lidar"]
  }
}
```

Give `cart` a frame. Parent each camera to `cart` (or to a link whose parent chain reaches `cart`) and set the pose to the frame `GetPointCloud` is expressed in, in millimetres. Viam base axes are +Y forward, +X right, +Z up. The base frame's box geometry is the footprint: box Y is length, box X is width.

```json
{
  "name": "front-depth",
  "frame": {
    "parent": "cart",
    "translation": { "x": 0, "y": 200, "z": 300 },
    "orientation": { "type": "ov_degrees", "value": { "x": 0, "y": -1, "z": 0, "th": 90 } }
  }
}
```

The orientation above aims a camera-optical cloud (+Z forward, +X right, +Y down) along the base's +Y axis. A cloud that is already in base axes (lidar +Y forward) uses an identity orientation instead. The frame you configure has to be the frame the points are in.

## Arms and attachments

Everything that hangs from the base in the frame system and has a geometry is part of the robot: arms, grippers, a torso or head, a mast or tray. Arms, gantries and grippers are posed from their joints, read 5 times a second, through the kinematic models viam-server reports for them. Frames that hang from `world` without going through the base are not part of the robot. This comes from the [robot-body](https://github.com/viam-labs/robot-body) library, which nav-stack uses too.

- Points that land on the robot (within 4 cm of its shapes) are dropped, so an arm held out in front is not an obstacle. Slack cords hanging off an arm are dropped too: a cluster of at most 4 points, no more than 4 cm across, within 15 cm of the arm. A chair leg or a person there gives more and is kept. Points within 15 cm of the robot's parts are checked at full resolution, before the rest of a large cloud is thinned (a 20,000-point lidar frame is cut to every second point), because thinning would break a chair leg into single points that look like cords.
- Each arm with what is mounted on it, and each attachment that reaches past the base, is a box swept with the base. The robot slows and stops before the gripper meets a wall, and does not spin an outstretched arm through a person. Something already under an arm's box may be backed away from but not pushed deeper, and the base may not reach it.
- A camera mounted on an arm is posed through the arm's joints. Its clouds are not used until the arm's joints have been read, so driving holds until then.

The boxes are flat: an arm held high over a low table counts as if it were at the table's height. Height is not used because a camera only sees what is in its view, and a wall seen low down usually goes up past the arm.

`robot_body` is `true` (the default), `false`, or an object:

```json
"robot_body": { "rate_hz": 5, "filter_margin_m": 0.04, "exclude": ["camera-wrist"] }
```

| Key | Default | Meaning |
| --- | --- | --- |
| `rate_hz` | `5` | Joint reads per second |
| `filter_margin_m` | `0.04` | Points this close to the robot's shapes are the robot |
| `exclude` | `[]` | Frames whose shapes do not count (a geometry that is wrong) |
| `cord_reach_m`, `cord_max_points`, `cord_max_size_m` | `0.15`, `4`, `0.04` | What counts as a cord; `cord_max_points: 0` turns cords off |

With `"robot_body": false`, nothing is filtered and no parts are swept, but a camera mounted on an arm is still posed through the arm's joints.

Optional attributes:

| Attribute | Default | Meaning |
| --- | --- | --- |
| `time_to_collision_s` | `2.0` | Slow so this many seconds remain before the padded body hits |
| `stop_gap_m` | `0.04` | Zero the command when the free distance is inside this gap |
| `padding_m` | `0.05` | Extra keep-out around the footprint |
| `min_points` | `3` | Ignore clusters smaller than this |
| `source_timeout_s` | `0.5` | Stop when a camera cloud is older than this |
| `control_rate_hz` | `10` | How often the latched command is rechecked |
| `image_rate_hz` | `10` | How often each camera point cloud is refreshed |
| `z_min`, `z_max` | `0.05`, `2.0` | Height band in the base frame, metres |
| `max_range_m` | `0` | Drop points farther than this in XY; `0` keeps them |
| `robot_radius` | `0.25` | Footprint fallback when a side has no base box |
| `footprint_length_m`, `footprint_width_m` | unset | Override one side of the base box (Y forward, X right) |
| `assumed_max_linear_mps` | `0.5` | `SetPower` linear scale of `1` maps to this speed |
| `assumed_max_angular_dps` | `90` | `SetPower` angular scale of `1` maps to this yaw rate |
| `robot_body` | `true` | Arms and attachments, above |

`DoCommand` with `{"command": "avoidance_status"}` returns the last action (`clear`, `slow`, or `stop`), free distance, per-camera age, the boxes swept with the base (`parts_m`), and the robot body's state (`robot_body`: the frames read, points dropped as the robot, and how far its posed arms are from viam-server's own poses). Other commands are forwarded to the underlying base.
