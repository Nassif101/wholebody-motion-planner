#pragma once
// The planner on mujoco-site-testbed: the runner's SimRobot as the planner's Robot, and what the planner knows of a
// scenario.
#include <site_testbed/runner.hpp>

#include "wholebody/known_map.hpp"
#include "wholebody/robot.hpp"

namespace wholebody::testbed
{
// The measured state and the executed twist and joint velocities as the plant reports them. In the realistic mode the
// arm follows the planner's trajectories (the plant's joint trajectory controller); in the ideal mode it takes joint
// velocities. The lidar's scans, when the run has the lidar on (site_testbed::RunOptions::lidar). In a real-time run
// (site_testbed::RunOptions::realtime) the plant's running clock and the cycles a late step missed.
class SimRobotAdapter : public Robot
{
public:
  explicit SimRobotAdapter(site_testbed::SimRobot & robot);
  double time() const override { return robot_.time(); }
  double now() const override { return robot_.now(); }
  const mpc::State & state() const override;
  const mpc::Control & executed() const override;
  bool at_rest() const override { return robot_.base_at_rest(); }
  bool follows_arm_trajectories() const override { return trajectories_; }
  void step(const RobotCommand & command, double dt) override;
  long cycles_advanced() const override { return robot_.cycles_advanced(); }
  std::vector<routing::LidarObservation> take_scans() override;

private:
  site_testbed::SimRobot & robot_;
  bool trajectories_;
  mutable mpc::State x_ = mpc::State::Zero();
  mutable mpc::Control executed_ = mpc::Control::Zero();
  site_testbed::ArmReference arm_;  // the trajectory in effect, sent with every command
};

// What the planner knows of a scenario: the site's boxes, then the scenario's known obstacles, and the site's map
// (map.yaml beside its model, when there is one), which holds the site's boxes.
KnownMap known_map(const site_testbed::Scenario & scenario);
}  // namespace wholebody::testbed
