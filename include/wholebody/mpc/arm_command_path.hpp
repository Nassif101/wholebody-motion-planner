#pragma once
// The arm command path, for an arm that follows streamed trajectories (a joint trajectory controller): the MPC's arm
// state is the last trajectory sent, sampled since it was sent, unless it is farther than 0.15 rad from the measured
// joints (a re-anchor); Ok and Fallback cycles stream the plan (point 0 on the reference, the plan's points by
// plan_stream_points, a braking tail at rest); braking, holding, stale and blocked cycles send one braking hold
// (safe_arm_hold, with the cycle's tracking model); goal and failure cycles send nothing here (the caller holds the
// arm when the goal ends).
#include <optional>
#include <vector>

#include "hull_footprint/robot_model.hpp"
#include "wholebody/mpc/collision.hpp"
#include "wholebody/mpc/controller.hpp"
#include "wholebody/mpc/formulation.hpp"
#include "wholebody/mpc/world.hpp"
#include "wholebody/mpc/arm_stream.hpp"

namespace wholebody::mpc
{
class ArmCommandPath
{
public:
  ArmCommandPath(const Limits & limits, const MpcConfig & config,
                 const std::vector<hull_footprint::Primitive> & primitives);
  void reset();

  // the MPC's state at `t`: the measured one with the arm replaced by the reference (the last trajectory sent, sampled at
  // t - its send time) while every joint is within 0.15 rad of the measured joints; else the measured joints (a
  // re-anchor). Before anything was sent: the measured state. Sets reference_v() and reanchored().
  State mpc_state(const State & measured, double t);
  const Eigen::Matrix<double, 6, 1> & reference_v() const { return reference_v_; }
  bool reanchored() const { return reanchored_; }

  // The trajectory to send for cycle `out` at `t` (stamped for the controller to start on receipt: start_time is set by
  // the caller), or nullopt to keep the last one. `world` (may be null: the hold is not checked) and `base_vw` (the
  // base command) feed the hold's obstacle check. `offset_s`: the state-to-command latency, the time from `t` to the
  // hand-over (the controller's start): the stream's points and the MPC's reference count from the hand-over; 0, the
  // default: a lockstep simulation's instant cycle.
  std::optional<ArmTrajectory> command(const CycleOutput & out, const State & measured, double t, const World * world,
                                       const Eigen::Vector2d & base_vw, double offset_s = 0.0);

private:
  ArmTrajectory stream(const Plan & plan, double offset_s);
  // `tracking`: the cycle's tracking model (CycleOutput::tracking_model), which the hold's base braking rolls out with
  ArmTrajectory hold(const State & measured, double t, const World * world, const Eigen::Vector2d & base_vw,
                     const TrackingModel & tracking);

  Limits limits_;
  MpcConfig config_;
  CollisionModel collision_;
  std::optional<ArmTrajectory> sent_;
  double sent_at_ = 0.0;
  bool held_ = false, reanchored_ = false;
  Eigen::Matrix<double, 6, 1> reference_v_ = Eigen::Matrix<double, 6, 1>::Zero();
};
}  // namespace wholebody::mpc
