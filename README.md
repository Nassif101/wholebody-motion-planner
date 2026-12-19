# wholebody-motion-planner

Whole-body motion planning for mobile manipulators: lattice route planning, a medium-horizon trajectory optimizer, a
real-time whole-body MPC, and lidar perception of workers and unmapped obstacles. A C++ library that runs in step with
a simulator or in real time, and a ROS 2 Jazzy node around it.

![The robot drives its panel through a simulated construction site](docs/showcase.webp)

*Parts of one tour on the simulated site of [mujoco-site-testbed](https://github.com/Nassif101/mujoco-site-testbed),
six times as fast. The robot carries a 1.2 × 1.2 m panel. Around a pallet that is not on its map (red) and that the
lidar finds (yellow); through two leaning passages, where the arm tilts the panel; under a low beam, not on the map
either; past a worker the lidar tracks (magenta); and through a 0.6 m gap with the panel upright. Orange is on the map,
blue is the route. The tour had 12 goals and 448 s of simulated time, without a contact:
[the whole tour as a video](https://github.com/Nassif101/wholebody-motion-planner/releases/download/v0.1.0/showcase_tour_2x.mp4),
twice as fast.*

## What is in it

```mermaid
flowchart LR
  scans["Lidar scans"] --> perception
  goal["Goal"] --> route
  known["Known map (boxes),<br/>pose, arm joints"] --> planner
  subgraph planner["Planner"]
    perception["Lidar<br/>perception"]
    route["Route<br/>planner"]
    medium["Medium-horizon<br/>planner<br/>2.5 Hz"]
    mpc["Whole-body<br/>MPC<br/>50 Hz"]
    stop["Stop<br/>check"]
    perception -- "cells" --> route
    perception -- "boxes, workers" --> medium & mpc
    route -- "route" --> medium & mpc
    medium -- "plan" --> mpc --> stop
  end
  stop --> robot["Base twist,<br/>arm trajectory"]
```

- **Route planner.** A port of Nav2's Smac Lattice planner (1.3.13) with a differential-drive lattice on a 0.05 m
  occupancy map; each route is checked against the robot's swept footprint before it is adopted.
- **Medium-horizon planner.** Piecewise Bézier trajectories of the base and the arm over a few seconds, optimized by
  sequential convex programming from several seeds (arm postures), with the arm's static torque within its limits, at
  2.5 Hz.
- **Whole-body MPC.** 50 Hz over the base and the six-joint arm: collision rows against boxes (FCL), posture terms, a
  QP solved by HPIPM or OSQP. For an arm on a joint trajectory controller it streams the plan as a trajectory.
- **Lidar perception.** The robot's own returns and the known map's are taken out of each scan; what stays is
  confirmed over time in a voxel layer and becomes boxes for the MPC and the medium planner and occupied cells for the
  route planner. A route that a perceived obstacle blocks is planned again.
- **Workers.** People the lidar tracks walking or finds standing get a wider clearance. The robot leaves a walking
  worker's path clear and waits; a standing worker in the way is a block in the route map. A much longer way round is
  taken only after a wait, in case the worker walks on; with no way at all the planner then reports "blocked" and keeps
  the goal. A robot that the wait leaves inside the worker's clearance, with no room to turn, first backs straight off
  and plans again.
- **Stop check.** Every command is swept to rest (the base, the arm and the panel, with the commands' delay) against
  the boxes and movers; one that leaves no room to stop is replaced by a hold.
- **Planner.** Goals in, one command per cycle out, over a `Robot` interface: a simulator, a ROS adapter or a robot
  driver ([planner.hpp](include/wholebody/planner.hpp), [robot.hpp](include/wholebody/robot.hpp)).
- **A ROS 2 node** that runs the same planner on a robot behind topics, with goals through Nav2's `NavigateToPose`
  action ([With ROS 2](#with-ros-2)).
- **A test-bed adapter** that runs the planner on the scenarios of
  [mujoco-site-testbed](https://github.com/Nassif101/mujoco-site-testbed), in batches or live for a viewer such as
  [mujoco-unity-viewer](https://github.com/Nassif101/mujoco-unity-viewer).

## Build

Linux (x86-64 or aarch64), CMake 3.24 or newer, a C++17 compiler, and Eigen 3, nlohmann-json, yaml-cpp, FCL and urdfdom
(Ubuntu 24.04: `sudo apt install cmake g++ libeigen3-dev nlohmann-json3-dev libyaml-cpp-dev libfcl-dev liburdfdom-dev
zlib1g-dev libgtest-dev`). The build downloads the QP solvers (OSQP, HPIPM with BLASFEO, DAQP), the geometry of
[nav2-hull-footprint](https://github.com/Nassif101/nav2-hull-footprint) and, for the test-bed adapter, mujoco-site-testbed
with MuJoCo (`-DWHOLEBODY_TESTBED=OFF` leaves it out). The solvers need a generator with one configuration: Unix
Makefiles or Ninja.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DWHOLEBODY_ROS=OFF   # without the ROS node, also where ROS is sourced
cmake --build build -j
ctest --test-dir build
```

## Use

```cpp
#include "wholebody/planner.hpp"

namespace wb = wholebody;

int main()
{
  // What the robot knows: boxes in the map frame (name, centre, full size), here a fenced yard and a crate
  wb::KnownMap map;
  const auto box = [](const char * name, double x, double y, double sx, double sy) {
    return wb::Box{name, {x, y, 0.25}, {sx, sy, 0.5}};
  };
  map.boxes = {box("north", 3, 3, 8.2, 0.1), box("south", 3, -3, 8.2, 0.1), box("west", -1, 0, 0.1, 6),
               box("east", 7, 0, 0.1, 6), box("crate", 2.5, 0, 1.0, 1.2)};

  // The robot: base x, y, yaw and the arm's six joints (the carry pose of robot/payload.json); a kinematic stand-in here
  wb::mpc::State start;
  start << 0, 0, 0, 0, 0.968, -1.735, 0, 0.767, 0;
  wb::KinematicRobot robot(start, wb::mpc::Breakaway{});

  wb::Planner planner({}, map, robot);  // the installed configuration
  if (planner.submit_goal({5.0, 0.0, 0.0}).action != wb::planner::GoalAction::Accepted) return 1;
  while (planner.step()) {  // one 20 ms cycle: the route search's share, then one command
  }
  return planner.goal()->state == wb::planner::GoalState::Reached ? 0 : 1;  // around the crate, in about 28 s
}
```

```cmake
find_package(wholebody_motion_planner REQUIRED)  # after `cmake --install build --prefix <prefix>`
target_link_libraries(my_app PRIVATE wholebody::wholebody)
```

A real robot implements `Robot` (its clock, its measured state, the twist and joint velocities it executed, and one
command per cycle). Call `step()` every cycle while the robot runs: each call sends exactly one command, a hold when no
goal is active (it returns false then; the hold brakes from the last command, so keep calling until the robot rests). A
call that throws may have sent none: stop the robot. A call runs the cycle's whole work in the caller's thread, the
medium planner's plans included: most take a few milliseconds, one with a plan as long as the medium planner's
iteration budget takes (`iteration_budget`, 30 iterations, at most 10 s; with `iteration_budget = 0` a plan stops at
`solve_cap_s`, 0.28 s in [medium.yaml](config/medium.yaml)).

That fits a simulator that waits for the planner. For a robot whose clock runs on, set `PlannerConfig::realtime`: the
medium planner and the perception then work on threads of their own, a cycle no longer waits for them, and a plan takes
effect `solve_cap_s` after it was asked for (later if it was ready later; with `delivery = Ready`, as soon as it is
ready). The robot then also gives its running clock (`Robot::now()`, read from those threads) and the cycles a late
step skipped (`Robot::cycles_advanced()`); `Planner::realtime_counts()` tells what was late. The planner needs:

- **A known map**: the boxes the robot may meet, in the map frame, and optionally a 0.05 m occupancy map of the
  obstacles at a base's height (`KnownMap::route_map`, map_server's format). Without one, the route planner's map spans
  the boxes plus 2 m: a goal beyond that is refused as outside the map.
- **Lidar scans** (optional): `Robot::take_scans()` hands over the scans finished since the last cycle: points in the
  sensor's frame, the sensor's pose in the map frame for each batch of points, times on the robot's clock, each scan
  ending after the one before. Without them the planner plans on the known map alone.
- **An accurate pose**: the base's pose in the map frame and the arm's joints every cycle; there is no localization
  inside.
- **The robot's description**: [robot/](robot/) (the URDF, the panel and the arm's named poses) and
  [config/operating_envelope.yaml](config/operating_envelope.yaml) (speeds, accelerations, the base's static friction,
  the commands' delay, joint bounds); `PlannerConfig` names other files.

The configuration is in [config/](config/): the MPC ([wholebody_mpc.yaml](config/wholebody_mpc.yaml)), its tracking
model, the medium-horizon planner ([medium.yaml](config/medium.yaml); a 5 Hz and a four-joint variant) and the route
planner ([routing.yaml](config/routing.yaml)). A key the loaders do not know is an error that names it.

## On the test bed

```bash
build/wholebody_testbed_run --scenario v2_worker_crossing_nav --out run   # --mode ideal, --seed N, --mpc-only, ...
```

The run takes the test bed's realistic plant (delays, a skid-steer base, the arm's servos and joint trajectory
controller) and writes `run/summary.json` (each goal: reached, its time, the closest approach, contacts) and
`run/run.mmlog`. The scenarios are the test bed's. Perception is on unless `--no-perception` is given, and the simulated
lidar with it: obstacles missing from the map (a pallet, a low beam) and workers reach the planners through it alone.
`--no-stop-check` switches the stop check off. The summary's `controller.counts` give the routes, the re-plans, the
"blocked" reports, the stop check's holds, the scans, the most perceived boxes at one time, the cycles with a worker
and the back-offs.

By default the plant waits for the planner (lockstep), and a seed gives the same run every time. `--realtime` runs the
plant at 1x on its own thread and the planner in real time: a cycle that takes longer than 20 ms misses cycles
(`missed_cycles` in the summary), and `controller.realtime` gives the plans asked for, finished, stopped and late, the
median delay from asking for a plan to its taking effect, and the perception's backlog. Such a run depends on the
host's speed and does not repeat exactly.

One run says little about a closed loop. The test bed's `campaign.py` runs the tool over scenarios and seeds and tables
the results (it is in the build tree with the test bed):

```bash
campaign=build/_deps/mujoco_site_testbed-src/tools/campaign.py
python3 $campaign run --command 'build/wholebody_testbed_run --scenario {scenario} --seed {seed} --out {out}' \
  --scenarios v2_unknown_pallet_nav,v2_worker_crossing_nav --seeds 1-20 --out batch --jobs 4
python3 $campaign table batch
```

To give destinations while it runs, and to watch it, start the planner as a server:

```bash
build/wholebody_testbed_serve   # port 7700 of this machine; --any-address, --port N, --mode ideal, --mpc-only, ...
```

A client chooses a scenario, runs it at a speed, pauses and steps it, and sends goals; it gets the robot, the workers, the
lidar's points, the goals, the route, the medium planner's plans and the MPC's. The run is in lockstep at any speed: the
same goals at the same cycles give the same run as `wholebody_testbed_run`, but for the time a goal may take: 300 s here,
where a batch run has the scenario's limit. The test bed's
[PROTOCOL.md](https://github.com/Nassif101/mujoco-site-testbed/blob/main/PROTOCOL.md) describes the stream, and
[live_planner.hpp](include/wholebody/testbed/live_planner.hpp) what the planner adds to it. With `--any-address` the
server takes clients from the network; it has no password.

## With ROS 2

ROS 2 Jazzy on Ubuntu 24.04, with `ros-dev-tools` for `vcs`, `rosdep` and `colcon`. The demo runs the node on the test
bed's bridge, a simulated robot with the topics of a real one:

```bash
mkdir -p ws/src && cd ws && git clone https://github.com/Nassif101/wholebody-motion-planner src/wholebody-motion-planner
vcs import src < src/wholebody-motion-planner/demo.repos       # mujoco-site-testbed
rosdep install --from-paths src --ignore-src -y
colcon build --cmake-args -DCMAKE_BUILD_TYPE=Release
source install/setup.bash
ros2 launch wholebody_motion_planner demo.launch.py scenario:=v2_unknown_pallet_nav
```

![RViz on the demo: the robot tilts its panel under a sloping beam](docs/rviz.jpg)

Give it a goal with RViz's "2D Goal Pose", or with the action:

```bash
ros2 action send_goal --feedback /navigate_to_pose nav2_msgs/action/NavigateToPose \
  "{pose: {header: {frame_id: map}, pose: {position: {x: 4.0, y: -5.5}, orientation: {w: 1.0}}}}"
```

The scenarios and their goals are in the test bed's
[catalog](https://github.com/Nassif101/mujoco-site-testbed/blob/main/data/scenarios/catalog.yaml). On a computer that
does not keep up, `real_time_factor:=0.5` slows the simulation down.

**What the node needs from a robot:**

- an accurate pose in the map: the odometry, and TF from its frame to `map` (the test bed gives ground truth; on a robot
  a localization does);
- the joint states of the arm's six joints, as often as the odometry, 50 Hz or more;
- the lidar's cloud, with a transform from its frame to the base; the robot itself may be in it;
- a base that takes `geometry_msgs/Twist` (not `TwistStamped`) and stops when the commands stop;
- a `joint_trajectory_controller` for the arm;
- all of it stamped on one clock, the node's.

On your own robot, with a map of the site as a file of boxes:

```bash
ros2 run wholebody_motion_planner planner_node --ros-args -p boxes:=my_map.yaml
```

The node is called `wholebody_planner`. It waits until everything above is there, says what it waits for, and takes
goals from then on. It runs the planner in real time: the medium planner and the perception on threads of their own, and
a cycle that comes late skips cycles. Without the test bed in the workspace, give `rosdep install` the option
`--skip-keys mujoco_site_testbed`.

| Topic or action | Type | |
|---|---|---|
| `navigate_to_pose` | `nav2_msgs/action/NavigateToPose` | a goal in `map`; a new one replaces the running one; `behavior_tree` is ignored |
| `goal_pose` | `geometry_msgs/PoseStamped` | a goal without a result |
| `odom`, `joint_states`, `livox/lidar`, `/tf` | `Odometry`, `JointState`, `PointCloud2`, TF | the robot's state and scans |
| `cmd_vel`, `arm_controller/joint_trajectory` | `Twist`, `JointTrajectory` | the commands; after a second of standing still `cmd_vel` falls silent |
| `~/route`, `~/plan` | `nav_msgs/Path` | the route it follows; the base's poses in the MPC's last plan |
| `~/perceived` | `visualization_msgs/MarkerArray` | what the lidar perception sees: obstacles yellow, workers magenta |
| `~/payload` | `visualization_msgs/Marker` | the carried panel as the planner models it, at the tool |
| `/diagnostics` | `diagnostic_msgs/DiagnosticArray` | late cycles and plans, scans, stop-check holds, ... |

| Parameter | Default | |
|---|---|---|
| `boxes` | (needed) | the known map: a file of boxes in the map frame, as [load_boxes](include/wholebody/known_map.hpp) reads it |
| `route_map`, `route_map_boxes` | none, 0 | a 2D map (`map_server`'s YAML) for the route planner, and how many of the first boxes it already shows |
| `perception`, `lidar` | `true` | `false` for both: plan on the known map alone |
| `medium`, `stop_check` | `true` | the medium-horizon planner; the stop check |
| `delivery` | `assumed_delay` | when a plan or a perception update takes effect: after the delay a lockstep run assumes, or `ready` |
| `goal_timeout_s`, `stall_s` | 120, 0 (off) | a goal fails after this long, or after this long without progress |
| `state_timeout_s`, `cloud_timeout_s` | 2, 2 | without a new state (wall time) or a usable cloud for so long the node stops the robot and ends |
| `map_frame`, `arm_joints` | `map`, the URDF's | the name TF has for the map's frame, also the goals' (a boxes file always says `map`); the arm's joints from shoulder pan to wrist 3 |
| `mpc_config`, `medium_config`, `routing_config`, `robot_dir`, `envelope` | the installed files | `PlannerConfig`'s files |
| `tracking_model`, `turn_gain_correction` | the installed model, `true` | `none`: the unicycle |

When the robot's state stops coming, its clock runs backwards or the lidar goes blind, the node sends the base a zero
twist, ends the goal with the reason and exits with status 1; the arm finishes the trajectory it was sent last, up to
two seconds of it. Ctrl-C stops the robot the same way. When the localization stops, the clouds can no longer be placed
in the map, and the node ends as when the lidar goes blind; with `lidar` false the robot drives on with the last
transform from the odometry's frame to the map, and the node warns and counts `stale_pose_cycles` in the diagnostics.

## How it was checked

- About 1200 GoogleTest cases, on x86-64 and aarch64 in CI. The real-time tests and the node's were also run under
  ThreadSanitizer. A test comment's "Mutant: ..." names a deliberately broken variant of the code that the test was seen
  to fail on.
- The planner makes the decisions of the framework it was taken from. Runs of that framework on the test bed's plant
  were recorded and are replayed cycle by cycle, the robot's side and every lidar scan as recorded
  ([test_reference.cpp](test/planner/test_reference.cpp)): the planner gives every command within 1e-6 and the same
  goal events. The shipped recording is a run through door B. Four runs with the lidar (the unmapped pallet, the low
  beam, the crossing worker, the worker who stops in the lane) are too large to ship; replayed the same way, every
  command of theirs came out identical. The recordings were made by an optimized aarch64 build, where GCC fuses
  multiply-adds. A build that rounds otherwise (x86-64, a Debug build) differs in the last bits, and the first medium
  plan breaks a near-tie between seeds the other way: the test runs in a Release build by GCC on aarch64 only and is
  skipped elsewhere.
- In closed loop on the test bed (the pallet, the low beam, the two worker scenarios and the showcase; seeds 1 to 3)
  the planner and that framework both reached every goal without a contact, with times about 2 s apart at most. In
  real time, on a 10-core host, both reached the goals of the open yard and of the crossing worker; the planner missed
  no cycle and no plan was late.
- That framework was evaluated with the perception and the stop check on, as they are by default here, in step with a
  plant on MuJoCo 3.17. The test bed runs MuJoCo 4.2.0.
- Through ROS, the node drove the open yard, the pallet, the low beam, the two worker scenarios and the showcase once
  each at real-time speed on the same host: every goal reached without a contact, at most 2 cycles in a run late, with
  times like those of the runs without ROS (the open yard in 46 s both ways, the showcase in 88 s). The 12-goal tour at
  the top of this page ran once at real-time speed (454 s, no contact, 7 of 22,651 cycles late, no plan late) and once
  at half of it, beside the renderer, for the pictures.
- A single closed-loop run depends on the floating-point rounding (with or without fused multiply-adds: aarch64 and
  x86-64 differ in the last bits, and a closed loop amplifies that); compare runs as distributions over seeds.

## Limits

- Simulation only, and one robot: a skid-steer base with a six-joint arm that carries a panel. The tracking model, the
  stop check's braking values and the tuning are that robot's.
- The perception takes for an obstacle whatever stays in the scans and is not on the map, and for a worker what it
  tracks walking or finds standing with a person's size. An unmapped pallet seen from one side can pass for a standing
  worker for a few seconds.
- Only a standing worker is backed off from. A box that first appears about 1.4 m or less ahead stops the robot nose
  to it with no route out, and a goal for a robot that stands nose to a box fails (its start is occupied).
- A robot that stands 4 to 6 cm beside a perceived box finds a route, but the MPC does not drive it off; at 7 cm it
  drives.
- A standing worker's body is also an obstacle in the route map. Where the body alone closes a passage, the long way
  round is taken at once, without the wait; and where there is no other way, the goal can fail for want of a route in
  the moment the worker walks off, before the body's cells are cleared: give it again.
- Over ROS a cloud is one instant: per-point times are not used, and a turning robot's scan is as sharp as its lidar
  driver makes it.
- In real time the stop check assumes that the planner keeps its 20 ms period. A command that a late cycle leaves in
  effect for longer is not in its sweep.
- A worker who starts to walk within about 1.5 s of the robot's arrival is passed with less than the workers'
  clearance.
- `stall_s` counts a robot that waits short of a walking worker's path as stalled: set it longer than such a wait.
- A goal given in the cycle after another goal ended is still planned on that goal's worker blocks, and fails if
  they leave it no route: give it again.

## License

Apache-2.0, © 2026 Mohamad Nassif. See `NOTICE` for the ported Nav2, OMPL and tf2 code and the solvers the library links.
