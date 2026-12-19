#include "wholebody/mpc/arm_command_path.hpp"

#include <algorithm>

#include "wholebody/mpc/arm_stream.hpp"

namespace wholebody::mpc
{
namespace
{
constexpr double kTailS = 0.5;         // shortest braking tail after the horizon
constexpr double kMinLeadS = 0.005;    // a streamed point closer than this to now is already due
constexpr double kReanchorRad = 0.15;  // reference farther than this from the measured joints: re-anchor
// A live robot streams with the state-to-command latency as the offset (a few ms, host-dependent); a lockstep
// simulation's cycle is instantaneous, so 0 (deterministic: command's default); a real-time simulation passes its
// hand-over's latency. The transport delay is the robot's command delay.
}  // namespace

ArmCommandPath::ArmCommandPath(const Limits & limits, const MpcConfig & config,
                               const std::vector<hull_footprint::Primitive> & primitives)
: limits_(limits), config_(config), collision_(primitives, config.collision)
{
}

void ArmCommandPath::reset()
{
  sent_.reset();
  sent_at_ = 0.0;
  held_ = false;
  reanchored_ = false;
  reference_v_.setZero();
}

State ArmCommandPath::mpc_state(const State & measured, double t)
{
  State x = measured;
  reanchored_ = false;
  reference_v_.setZero();
  if (!sent_) return x;
  Vec6 q, v;
  ArmTrajectory since_sent = *sent_;
  since_sent.start_time = sent_at_;  // sampled from the send time (the controller starts on receipt)
  sample_stream(since_sent, measured.tail<6>(), t, q, v);
  reference_v_ = v.cwiseMax(-limits_.qd_max).cwiseMin(limits_.qd_max);
  // the robot's joint states are never stale
  if ((q - measured.tail<6>()).cwiseAbs().maxCoeff() <= kReanchorRad) {
    x.tail<6>() = q;
    return x;
  }
  reanchored_ = true;
  return x;
}

std::optional<ArmTrajectory> ArmCommandPath::command(const CycleOutput & out, const State & measured, double t,
                                                     const World * world, const Eigen::Vector2d & base_vw,
                                                     double offset_s)
{
  const double handed = t + offset_s;  // the controller starts what is sent on receipt: the reference counts from then
  switch (out.status) {
    case CycleStatus::Ok:
    case CycleStatus::Fallback:
      if (out.plan.u.empty() || out.plan.x.size() != out.plan.u.size() + 1) return std::nullopt;  // no plan to stream
      sent_ = stream(out.plan, offset_s);
      sent_at_ = handed;
      held_ = false;
      return sent_;
    case CycleStatus::Braking:
    case CycleStatus::StaleState:
    case CycleStatus::Holding:
    case CycleStatus::Blocked:
      // the back-off's swing: a hold marked to stream its arm plan, as a tracking cycle's
      if (out.status == CycleStatus::Holding && out.stream_arm_plan && !out.plan.u.empty() &&
          out.plan.x.size() == out.plan.u.size() + 1) {
        sent_ = stream(out.plan, offset_s);
        sent_at_ = handed;
        held_ = false;
        return sent_;
      }
      if (held_) return std::nullopt;  // one braking hold per hold
      sent_ = hold(measured, handed, world, base_vw, out.tracking_model);  // the cycle's model
      sent_at_ = handed;
      held_ = true;
      return sent_;
    case CycleStatus::Failed:
    case CycleStatus::GoalReached:
      break;
  }
  return std::nullopt;
}

// The stream: point 0 on the plan's stage 0 advanced by the offset at the reference velocity, the plan's
// points, a braking tail that ends at rest (constant deceleration, at least kTailS and long enough for every joint's
// acceleration limit).
ArmTrajectory ArmCommandPath::stream(const Plan & plan, double offset_s)
{
  const int n = static_cast<int>(plan.u.size());
  const Vec6 v0 = reference_v_;
  const Vec6 q0 = (plan.x[0].tail<6>() + offset_s * v0).cwiseMax(limits_.q_min).cwiseMin(limits_.q_max);
  std::vector<Eigen::Matrix<double, 6, 1>> plan_q(static_cast<size_t>(n + 1)), plan_u(static_cast<size_t>(n));
  for (int k = 0; k <= n; ++k) plan_q[static_cast<size_t>(k)] = plan.x[static_cast<size_t>(k)].tail<6>();
  for (int k = 0; k < n; ++k) plan_u[static_cast<size_t>(k)] = plan.u[static_cast<size_t>(k)].tail<6>();
  const std::vector<StreamPoint> points =
    plan_stream_points(plan_q, plan_u, config_.dt, offset_s, kMinLeadS, config_.stream_dense_s, config_.stream_dense_dt_s);
  ArmTrajectory r;
  r.points.push_back({0.0, q0, v0});
  for (const auto & p : points) r.points.push_back({p.t, p.q, p.v});
  const Vec6 v = plan.u[static_cast<size_t>(n - 1)].tail<6>();
  const double tail = std::max(kTailS, (v.cwiseAbs().array() / limits_.qdd_max.array()).maxCoeff());
  const Vec6 end = (plan.x[static_cast<size_t>(n)].tail<6>() + 0.5 * tail * v).cwiseMax(limits_.q_min).cwiseMin(limits_.q_max);
  r.points.push_back({std::max(n * config_.dt - offset_s, kMinLeadS) + tail, end, Vec6::Zero()});
  return r;
}

// The hold: from the reference now (the measured joints if it is farther than kReanchorRad from
// them), the constant-deceleration stop checked against the obstacles (safe_arm_hold).
ArmTrajectory ArmCommandPath::hold(const State & measured, double t, const World * world, const Eigen::Vector2d & base_vw,
                                   const TrackingModel & tracking)
{
  Vec6 q = measured.tail<6>(), v = Vec6::Zero();
  if (sent_) {
    ArmTrajectory since_sent = *sent_;
    since_sent.start_time = sent_at_;
    Vec6 q_ref;
    sample_stream(since_sent, q, t, q_ref, v);
    v = v.cwiseMax(-limits_.qd_max).cwiseMin(limits_.qd_max);
    if ((q_ref - q).cwiseAbs().maxCoeff() <= kReanchorRad) q = q_ref;
  }
  State at = measured;
  at.tail<6>() = q;
  double duration = 0.0;
  Vec6 target;
  if (world) {
    const ArmHold checked = safe_arm_hold(collision_, *world, t, at, v, limits_, base_vw, tracking);
    duration = checked.duration_s;
    target = checked.target;
  } else {  // unchecked: the plain constant-deceleration stop
    duration = std::max(kArmHoldMinS, (v.cwiseAbs().array() / limits_.qdd_max.array()).maxCoeff());
    target = (q + 0.5 * duration * v).cwiseMax(limits_.q_min).cwiseMin(limits_.q_max);
  }
  ArmTrajectory r;
  r.points.push_back({0.0, q, v});
  r.points.push_back({duration, target, Vec6::Zero()});
  return r;
}
}  // namespace wholebody::mpc
