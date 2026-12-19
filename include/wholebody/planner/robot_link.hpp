#pragma once
// The robot as the MPC's closed loop drives it: the caller's Robot behind the stepper's plant interface. For an arm
// that follows trajectories it adds the arm command path: the MPC sees the arm reference it streamed (re-anchored on
// the measured joints), and each cycle's command carries the trajectory to send.
#include <memory>
#include <optional>
#include <vector>

#include "hull_footprint/robot_model.hpp"
#include "wholebody/mpc/arm_command_path.hpp"
#include "wholebody/mpc/closed_loop_plant.hpp"
#include "wholebody/planner/perception_feed.hpp"
#include "wholebody/robot.hpp"

namespace wholebody::planner
{
class RobotLink : public mpc::ClosedLoopPlant
{
public:
  // The arm command path from the MPC's limits, configuration and collision primitives (used only when the robot's arm
  // follows trajectories). Reads the robot's state. `feed`, when given, puts what the lidar perceived into the
  // planners' world at the start of each cycle (it must outlive the link). `realtime`: the robot's clock runs on while
  // a cycle is computed, so an arm trajectory starts at the hand-over (Robot::now()), not at the cycle's time, and is
  // made for that start.
  RobotLink(Robot & robot, const mpc::Limits & limits, const mpc::MpcConfig & config,
            const std::vector<hull_footprint::Primitive> & primitives, PerceptionFeed * feed = nullptr,
            bool realtime = false);

  const mpc::State & state() const override { return x_; }
  const mpc::Control & executed() const override { return executed_; }
  bool at_rest() const override { return robot_.at_rest(); }
  void step(const mpc::Control & command, const mpc::CycleOutput & cycle, double t, double dt) override;
  void update_world(mpc::World & world, double t) override;
  std::optional<Eigen::Matrix<double, 6, 1>> previous_arm_velocity() const override;
  long cycles_advanced() const override { return robot_.cycles_advanced(); }

  // Whether the robot's last report was finite. One that is not leaves state(), executed() and the arm reference as
  // they were: the MPC never sees it (the planner holds the robot).
  bool report_finite() const { return finite_; }
  const mpc::CycleOutput & last_cycle() const { return last_cycle_; }  // the cycle of the last command sent

private:
  void refresh();

  Robot & robot_;
  PerceptionFeed * feed_;
  bool realtime_;
  std::unique_ptr<mpc::ArmCommandPath> path_;
  std::optional<ArmTrajectory> last_arm_;
  const mpc::World * world_ = nullptr;
  mpc::State measured_ = mpc::State::Zero();
  mpc::State x_ = mpc::State::Zero();
  mpc::Control executed_ = mpc::Control::Zero();
  mpc::CycleOutput last_cycle_;
  bool finite_ = false;
};
}  // namespace wholebody::planner
