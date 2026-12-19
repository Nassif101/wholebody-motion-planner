#pragma once
// The robot the planner drives, one cycle at a time: a simulator's robot, a ROS adapter, or a robot driver. It reports
// its measured state and executes one command per cycle.
#include <optional>
#include <vector>

#include "wholebody/known_map.hpp"
#include "wholebody/mpc/arm_stream.hpp"
#include "wholebody/mpc/kinematic_plant.hpp"
#include "wholebody/mpc/model.hpp"
#include "wholebody/routing/observation.hpp"

namespace wholebody
{
using mpc::ArmTrajectory;

struct RobotCommand
{
  double v = 0.0, omega = 0.0;       // base twist (m/s, rad/s)
  Vec6 arm_velocity = Vec6::Zero();  // the arm's joint velocities, for a robot that takes them
  // For an arm that follows trajectories: the trajectory in effect, from its start time on. It is sent every cycle; a
  // new one has a new start time. nullopt: keep the trajectory in effect (none before the first).
  std::optional<ArmTrajectory> arm_trajectory;
};

class Robot
{
public:
  virtual ~Robot() = default;
  virtual double time() const = 0;                    // the robot's clock (s): the time of state()
  // The robot's clock now. The default, time(), is right for a robot that stands still in time while the planner
  // works (a lockstep simulator), and only for that one. A robot whose clock runs on (PlannerConfig::realtime) must
  // override it with the running clock: it is read when a command is handed over, and by the planner's own threads at
  // any time until the planner is destroyed, also while the robot steps. So it must be safe to call from any thread
  // (the default is not: it reads what step() writes), finite, and never run backwards.
  virtual double now() const { return time(); }
  virtual const mpc::State & state() const = 0;       // measured: base pose in the map frame, arm joints
  virtual const mpc::Control & executed() const = 0;  // the base twist and arm joint velocities it executed last
  virtual bool at_rest() const = 0;                   // the base at rest
  // true: the arm follows the trajectories the planner sends (a joint trajectory controller); false: joint velocities.
  virtual bool follows_arm_trajectories() const { return false; }
  // One cycle's command: a simulator advances by dt; a robot sends it and returns.
  virtual void step(const RobotCommand & command, double dt) = 0;
  // The cycles the last step moved the robot's clock: 1 in lockstep; more after a late cycle of a real-time robot.
  virtual long cycles_advanced() const { return 1; }
  // The lidar scans finished since the last call, oldest first; none without a lidar. Points are in the sensor's
  // frame, each batch with the sensor's pose in the map frame at its time. Times are on this robot's clock: each scan
  // ends after the one before it and not after time(). The planner takes them every cycle and works through all of
  // them within that cycle (in real time on a thread of its own, when it gets to them); a scan that breaks these
  // rules is dropped.
  virtual std::vector<routing::LidarObservation> take_scans() { return {}; }
};

// A kinematic stand-in: ideal actuators that execute the commanded velocities, with the base's static friction (from
// rest the base does not move while both base commands are below the breakaway).
class KinematicRobot : public Robot
{
public:
  KinematicRobot(const mpc::State & start, const mpc::Breakaway & breakaway, double t0 = 0.0)
  : plant_{start, mpc::Control::Zero(), breakaway}, t_(t0)
  {
  }
  double time() const override { return t_; }
  const mpc::State & state() const override { return plant_.x; }
  const mpc::Control & executed() const override { return plant_.executed; }
  bool at_rest() const override { return plant_.at_rest(); }
  void step(const RobotCommand & command, double dt) override;

private:
  mpc::KinematicPlant plant_;
  double t_;
};
}  // namespace wholebody
