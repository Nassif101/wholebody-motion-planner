#include "wholebody/planner/robot_link.hpp"

#include <algorithm>
#include <cmath>

namespace wholebody::planner
{
RobotLink::RobotLink(Robot & robot, const mpc::Limits & limits, const mpc::MpcConfig & config,
                     const std::vector<hull_footprint::Primitive> & primitives, PerceptionFeed * feed,
                     bool realtime)
: robot_(robot), feed_(feed), realtime_(realtime)
{
  if (robot_.follows_arm_trajectories()) path_ = std::make_unique<mpc::ArmCommandPath>(limits, config, primitives);
  refresh();
}

void RobotLink::step(const mpc::Control & command, const mpc::CycleOutput & cycle, double t, double dt)
{
  last_cycle_ = cycle;
  RobotCommand c;
  c.v = command(0);
  c.omega = command(1);
  c.arm_velocity = command.tail<6>();
  if (path_) {
    // the controller starts a trajectory on receipt: at the cycle's time, or in real time at the hand-over, now
    const double handed = realtime_ ? std::max(t, robot_.now()) : t;
    if (auto sent = path_->command(cycle, measured_, t, world_, command.head<2>(), handed - t)) {
      sent->start_time = handed;
      last_arm_ = *sent;
    }
    c.arm_trajectory = last_arm_;
  }
  robot_.step(c, dt);
  refresh();
}

void RobotLink::update_world(mpc::World & world, double t)
{
  world_ = &world;  // valid while the stepper runs; the hold's obstacle check reads it
  if (feed_) feed_->apply(world, t);
}

std::optional<Eigen::Matrix<double, 6, 1>> RobotLink::previous_arm_velocity() const
{
  if (!path_) return std::nullopt;
  return path_->reference_v();
}

void RobotLink::refresh()
{
  const mpc::State & measured = robot_.state();
  const mpc::Control & executed = robot_.executed();
  finite_ = std::isfinite(robot_.time()) && measured.allFinite() && executed.allFinite();
  if (!finite_) return;  // the MPC keeps the last finite report
  measured_ = measured;
  executed_ = executed;
  if (path_) {  // the MPC sees the arm reference; the arm's executed velocity is the reference's, sampled now
    x_ = path_->mpc_state(measured_, robot_.time());
    executed_.tail<6>() = path_->reference_v();
  } else {
    x_ = measured_;
  }
}
}  // namespace wholebody::planner
