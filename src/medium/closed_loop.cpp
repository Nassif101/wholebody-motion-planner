#include "wholebody/medium/closed_loop.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <deque>
#include <set>
#include <sstream>
#include <stdexcept>

#include "wholebody/mpc/kinematic_plant.hpp"
#include "wholebody/mpc/medium_switch.hpp"
#include "wholebody/mpc/statics.hpp"

namespace wholebody::medium
{
namespace
{
constexpr double kExecutedSlackM = 1e-3;  // as the medium layer's feasibility threshold (slack_feasible_m)
constexpr double kReplanMinLeftM = 0.05;  // a replan needs this much route left beyond the robot

std::string side_of(const std::string & homotopy)
{
  if (homotopy.rfind("left", 0) == 0) return "left";
  if (homotopy.rfind("right", 0) == 0) return "right";
  return "";
}
}  // namespace

void SideTracker::observe(const std::string & homotopy)
{
  const std::string side = side_of(homotopy);
  if (side.empty() || side == last) return;
  if (first.empty()) first = side;
  else ++switches;
  last = side;
  sequence.push_back(side);
}

std::string ClosedLoopResult::fallback_summary() const
{
  std::ostringstream out;
  for (const auto & [reason, count] : fallbacks) out << reason << " " << count << "; ";
  return out.str();
}

ClosedLoopResult run_closed_loop(mpc::Controller & mpc, MediumPlanner & medium, const mpc::MpcConfig & mpc_config,
                                 const mpc::PostureTargets & posture, const mpc::Route & route,
                                 const wholebody::XYYaw & goal, const mpc::State & start,
                                 const mpc::World & world, const std::vector<hull_footprint::Primitive> & primitives,
                                 const ClosedLoopOptions & o)
{
  mpc::KinematicClosedLoop plant(start, medium.problem().limits().breakaway);
  return run_closed_loop(mpc, medium, mpc_config, posture, route, goal, plant, world, primitives, o);
}

ClosedLoopStepper::ClosedLoopStepper(mpc::Controller & mpc, MediumPlanner & medium, const mpc::MpcConfig & mpc_config,
                                     const mpc::PostureTargets & posture, const mpc::Route & route,
                                     const wholebody::XYYaw & goal, mpc::ClosedLoopPlant & plant,
                                     mpc::World world, const std::vector<hull_footprint::Primitive> & primitives,
                                     const ClosedLoopOptions & o)
: mpc_(mpc), medium_(medium), mpc_config_(mpc_config), posture_(posture), goal_(goal), plant_(plant), world_(std::move(world)),
  o_(o), dt_(1.0 / o.mpc_rate_hz), medium_period_(1.0 / medium.problem().config().rate_hz),
  torque_limits_(medium.problem().config().torque_limits_nm), clearance_(primitives, mpc::CollisionConfig{}), sw_(mpc_config),
  active_(route), active_goal_s_(route.project(Eigen::Vector2d(goal[0], goal[1]), route.length(), 1.0).s),
  next_medium_(o.start_time_s), next_update_(o.start_time_s + o.route_update_period_s), goal_started_at_(o.start_time_s)
{
  if (o_.realtime) {  // the real-time mode
    if (!o_.realtime->clock) throw std::invalid_argument("ClosedLoopStepper: the real-time mode needs the simulator's clock");
    if (!std::isfinite(o_.fixed_latency_s))
      throw std::invalid_argument("ClosedLoopStepper: the real-time mode needs fixed_latency_s (a reproducible run's delay)");
  }
  mpc_.start(route, goal, {}, posture_);
  if (o_.medium) medium_.set_route(active_, goal, route_id_);
  r_.end_status = "timeout";
  last_command_ = o_.initial_command;
  if (o_.realtime) {
    rt_ = o_.realtime->counts ? o_.realtime->counts : std::make_shared<RealtimeCounts>();
    if (o_.medium) worker_ = std::make_unique<MediumWorker>(medium_, o_.realtime->clock);
  }
}

ClosedLoopStepper::~ClosedLoopStepper() { end_medium(); }

void ClosedLoopStepper::end_medium()
{
  if (!worker_) return;
  // a result the loop has not taken yet still counts (its latency, a miss), with no callback: the owner may be going
  // away
  if (!worker_->busy()) {
    try {
      if (auto result = worker_->take()) count_result(*result);
    } catch (...) {
    }
  }
  stop_worker(false);
}

void ClosedLoopStepper::set_worker_inputs(std::optional<WorkerPlanInputs> inputs)
{
  if (!inputs && worker_inputs_) {
    // the planner outlives the stepper; in the real-time mode start_request sets them (the worker may be solving)
    if (!worker_) medium_.set_slow_zones({});
    worker_plan_stops_.clear();
    followed_stop_.reset();
    deep_latched_.clear();
    hold_boxes_.clear();
  }
  worker_inputs_ = std::move(inputs);
}

void ClosedLoopStepper::carry_plan_stop(uint64_t from, uint64_t to)
{
  // MediumPlanner::set_route gives the plan it carries on a new plan id. Its stop at a
  // worker's box goes with it, or the hold at the plan's end would lapse until the next medium plan is delivered
  const auto stop = worker_plan_stops_.find(from);
  if (stop != worker_plan_stops_.end()) worker_plan_stops_[to] = stop->second;
}

bool ClosedLoopStepper::worker_hold(double t, const mpc::Control & command)
{
  // in a walking worker's path there is no stopping short any more: stop as soon as it can.
  // Kept kWorkerHoldS after the last cycle inside, so a strip whose edge wavers does not make the robot start and stop.
  constexpr double kWorkerHoldS = 0.5;
  if (!worker_inputs_) return false;
  const mpc::State & x = plant_.state();
  const FittedReservations fitted = fit_reservations(medium_.problem(), x, worker_inputs_->reserved, worker_inputs_->grown_m, t);
  if (fitted.stop) worker_hold_until_ = t + kWorkerHoldS;
  // at (within 2 cm of) or past the end of a followed plan that stops at a reserved box: the MPC would drive on from
  // there
  constexpr double kPlanEndM = 0.02;
  const bool at_plan_stop =
    followed_stop_ && (x.head<2>() - followed_stop_->at).dot(followed_stop_->direction) > -kPlanEndM;
  // deep inside a standing worker's clearance. Each deep box counts for kWorkerHoldS after it
  // was last deep (a detection that comes and goes must not release the MPC at full command in the gaps). Refused: a
  // command that would bring the robot closer to the worker (judged on the command held for kLookS: one cycle's motion
  // is below the distance's resolution; the base on its arc, the joints at their rates); and driving forward (any
  // forward speed on a curve wider than kTurnRadiusM: the MPC's turns on the spot carry a little speed, and a speed
  // threshold would let the robot creep in bursts below it) while the
  // worker is still to be passed: straight on by a quarter, a half and a whole robot length the robot must never be
  // deeper and must end out of the deep range (less deep is not enough: the depth is the smallest overlap, and falls
  // as soon as the overlap left along the track is the smaller one, with the robot still sliding past). Passed:
  // everything else (a turn away, driving on from a worker level with the robot's side or behind it).
  constexpr double kLookS = 0.5, kCloserM = 1e-3, kRobotLengthM = 1.4, kTurnRadiusM = 0.3, kDrivingMps = 1e-3;
  hold_boxes_.clear();
  for (const mpc::ObstacleBox & box : fitted.boxes)
    if (box.name.size() >= 5 && box.name.compare(box.name.size() - 5, 5, "/stop") == 0) hold_boxes_.push_back(box);
  for (const mpc::ObstacleBox & box : fitted.deep) deep_latched_[box.name] = {box, t + kWorkerHoldS};
  for (auto it = deep_latched_.begin(); it != deep_latched_.end();) it = it->second.second > t + 1e-9 ? std::next(it) : deep_latched_.erase(it);
  // a box still counted as deep that is not reported this cycle: the worker's own box,
  // as fit_reservations hands the medium planner a deep one, in the world the hold's arm stop is checked in
  for (const auto & [name, latched] : deep_latched_) {
    if (std::any_of(hold_boxes_.begin(), hold_boxes_.end(), [&](const mpc::ObstacleBox & b) { return b.name == name; })) continue;
    mpc::ObstacleBox own = latched.first;
    own.size.x() = std::max(0.0, own.size.x() - 2.0 * worker_inputs_->grown_m);
    own.size.y() = std::max(0.0, own.size.y() - 2.0 * worker_inputs_->grown_m);
    hold_boxes_.push_back(std::move(own));
  }
  bool refused = false;
  if (!deep_latched_.empty()) {
    const MediumProblem & problem = medium_.problem();
    mpc::State ahead = x;
    const double yaw_mid = x(2) + 0.5 * command(1) * kLookS;
    ahead(0) += command(0) * std::cos(yaw_mid) * kLookS;
    ahead(1) += command(0) * std::sin(yaw_mid) * kLookS;
    ahead(2) += command(1) * kLookS;
    ahead.tail<6>() += command.tail<6>() * kLookS;
    const bool driving = command(0) > kDrivingMps && command(0) > kTurnRadiusM * std::abs(command(1));
    for (const auto & [name, latched] : deep_latched_) {
      const mpc::ObstacleBox & box = latched.first;
      const double depth = problem.margin_violation(x, box, t);
      if (problem.margin_violation(ahead, box, t) > depth + kCloserM) refused = true;
      if (!driving) continue;
      bool leaving = true;
      for (const double share : {0.25, 0.5, 1.0}) {
        mpc::State on = x;
        on(0) += share * kRobotLengthM * std::cos(x(2));
        on(1) += share * kRobotLengthM * std::sin(x(2));
        const double there = problem.margin_violation(on, box, t);
        leaving = leaving && there <= depth + kCloserM && (share < 1.0 || there <= kDeepToleranceM);
      }
      if (!leaving) refused = true;
    }
  }
  return at_plan_stop || refused || t < worker_hold_until_ - 1e-9;
}

bool ClosedLoopStepper::step()
{
  if (done_) return false;
  const double t = time();
  // without a deadline: t - start > timeout; a goal manager's deadline is absolute
  const bool expired = std::isfinite(absolute_deadline_) ? t > absolute_deadline_ + 1e-9
                                                         : t - goal_started_at_ > o_.timeout_s;
  if (expired) {
    timed_out_ = true;
    finish();
    return false;
  }
  plant_.update_world(world_, t);  // the plant's movers, for this cycle's medium plan and the MPC
  // a finished plan is taken before any route change (lockstep queues it first)
  if (worker_) worker_idle(t);
  if (o_.route_update_period_s > 0.0 && t >= next_update_ - 1e-9) {
    next_update_ += o_.route_update_period_s;
    // the replanned path starts where the robot is and follows the rest of the route
    const double s_robot = active_.project_range(plant_.state().head<2>(), 0.0, active_.length()).s;
    if (s_robot < active_.length() - kReplanMinLeftM) {
      std::vector<Eigen::Vector2d> points{plant_.state().head<2>()};
      double s = 0.0;
      for (size_t i = 0; i < active_.points().size(); ++i) {
        if (i > 0) s += (active_.points()[i] - active_.points()[i - 1]).norm();
        if (s > s_robot + kReplanMinLeftM) points.push_back(active_.points()[i]);
      }
      if (points.size() < 2) points.push_back(active_.points().back());
      active_ = mpc::Route(std::move(points));
      active_goal_s_ = active_.project(Eigen::Vector2d(goal_[0], goal_[1]), active_.length(), 1.0).s;
      mpc_.update_goal(active_, goal_, {});
      ++route_id_;
      ++r_.route_updates;
      if (o_.medium) {
        sw_.route_changed(mpc_);
        // the published plan carried on under the new route_id: it is published once a cycle in flight has
        // published (a route change is taken between cycles), and the MPC sees it the next cycle (no solve).
        // The real-time mode: while the medium planner solves, the carry waits for that solve, whose plan it carries.
        if (worker_) deferred_change_.reset();  // a newer change replaces a deferred one (no second carry)
        if (worker_ && !worker_idle(t)) {
          deferred_change_ = t;
          ++rt_->deferred_changes;
        } else {
          carry_incumbent(t);
        }
      }
    }
  }
  if (o_.medium && t >= next_medium_ - 1e-9) {
    next_medium_ += medium_period_;
    if (worker_) {  // the request on the worker, or owed while it is busy
      if (worker_idle(t)) {
        request_owed_ = false;
        start_request(t);
      } else {
        request_owed_ = true;
        ++rt_->late_requests;
      }
    } else {
      Eigen::Matrix<double, 9, 1> rate;
      rate << plant_.executed()(0) * std::cos(plant_.state()(2)), plant_.executed()(0) * std::sin(plant_.state()(2)),
        plant_.executed()(1), plant_.executed().tail<6>();
      // the medium planner plans in the world with the workers' reserved boxes; the MPC and the stop check keep world_
      const mpc::World * planning = &world_;
      mpc::World with_reservations;
      if (worker_inputs_) {
        FittedReservations fitted = fit_reservations(medium_.problem(), plant_.state(), worker_inputs_->reserved, worker_inputs_->grown_m, t);
        medium_.set_slow_zones(worker_inputs_->slow);
        with_reservations = world_.with_extra_movers(fitted.boxes, t);
        planning = &with_reservations;
      }
      const PlanOutput & out = medium_.plan(t, plant_.state(), rate, *planning);
      const double latency = std::isnan(o_.fixed_latency_s) ? out.solve_s : o_.fixed_latency_s;
      accept_plan(t, plant_.state(), *planning, out, t + std::ceil(latency / dt_ - 1e-9) * dt_);
    }
  } else if (worker_ && request_owed_ && worker_idle(t)) {
    request_owed_ = false;
    start_request(t);
  }
  while (!pending_.empty() && pending_.front().at <= t + 1e-9) {
    Delivery & d = pending_.front();
    // against the route active now (a plan for an older route may not fit it: it is rejected there)
    try {
      sw_.set_plan(mpc::MediumReference(std::move(d.samples), active_, d.splice_s, posture_.comfort,
                                         mpc_config_.medium_speed_index), d.plan_id,
                   d.route_id, d.stamp, d.feasible);
      if (rt_) rt_->effects.push_back({d.plan_id, d.route_id, d.stamp, t});  // the real-time mode
      // the plan the MPC follows now, and whether it stops at a reserved box (older plans' entries go)
      const auto stop = worker_plan_stops_.find(d.plan_id);
      followed_stop_ = stop != worker_plan_stops_.end() ? std::optional<PlanStop>(stop->second) : std::nullopt;
      // (its own entry stays: a same-goal route change carries the plan on under a new id, and its stop with it:
      // carry_plan_stop)
      worker_plan_stops_.erase(worker_plan_stops_.begin(), worker_plan_stops_.lower_bound(d.plan_id));
    } catch (const std::invalid_argument &) {
    }
    pending_.pop_front();
  }
  last_fallback_.clear();
  if (o_.medium) {
    const mpc::MediumFallback reason = sw_.update(mpc_, t, plant_.state().head<2>(), route_id_, active_, active_goal_s_);
    if (sw_.following()) {
      ++r_.following_cycles;
      if (infeasible_[sw_.plan_id()]) {
        ++r_.followed_infeasible_cycles;
        followed_infeasible_.insert(sw_.plan_id());
      }
    } else {
      last_fallback_ = mpc::to_string(reason);
      ++r_.fallbacks[last_fallback_];
    }
  }
  if (const auto v = plant_.previous_arm_velocity()) {  // the arm's part from the reference's velocity
    mpc::Control previous = mpc_.last_command();
    previous.tail<6>() = *v;
    mpc_.reset_command(previous);
  }
  const mpc::CycleOutput & out = mpc_.step(t, plant_.state(), true, world_, plant_.at_rest());
  ++r_.mpc_cycles;
  ++mpc_cycles_stepped_;
  last_mpc_timing_ = out.timing;
  last_status_ = out.status;
  last_gate_ = {out.gate_slack,   out.gate_violation,      out.gate_unsafe, out.gate_dwelling,
                out.gate_depth_m, out.gate_depth_stage1_m, out.lin_error_m, out.guard_tripped, out.guard_depth_m,
                out.gate_pair,    out.gate_gradient,       out.gate_gradient_kink,
                out.tracking};
  r_.time_s = t;
  if (out.status == mpc::CycleStatus::GoalReached || out.status == mpc::CycleStatus::Failed)
    r_.end_status = mpc::to_string(out.status);
  if (out.status == mpc::CycleStatus::GoalReached) {
    r_.reached = true;
    finish();
    return false;
  }
  if (out.status == mpc::CycleStatus::Failed) {
    finish();
    return false;
  }
  last_model_ = out.tracking_model;
  last_planned_ = out.plan.u.empty() ? mpc::Control::Zero() : out.plan.u.front();
  // The command-boundary hook. `out` aliases the MPC's output: a refusal sends a separate hold (never a
  // zeroed base under an Ok/Fallback status, whose plan the realistic arm path would still stream).
  // A command refused for a worker is sent as a hold, like a refusal of the guard. Decided first: such a command is
  // never sent, so the guard is not asked about it (its refusal would be counted and ask for a re-plan); the hold is
  // shown to the hold observer, as the goal manager's holds are.
  bool allowed = true;
  backing_off_ = backoff_begun_ = false;
  last_worker_hold_ = worker_hold(t, out.command);
  if (last_worker_hold_) {
    allowed = false;
    ++worker_hold_cycles_;
    if (o_.hold_observer) o_.hold_observer(t, plant_.state());
  } else if (o_.command_guard) {
    try {
      allowed = o_.command_guard(t, plant_.state(), out);
    } catch (...) {
      allowed = false;
    }
  }
  // Execution evidence describes what was sent: a refused proposal's status and slack are not
  // executed; the result's end status is the sent output's.
  if (!allowed) {
    // a hold for a worker stops the arm too, and that stop is checked against the
    // world the plant has (safe_arm_hold here, the realistic arm path through the same object). For this hold's
    // sending the world carries the workers' stop boxes, so the stopping arm does not swing the panel into a worker
    // only the medium planner knows; the MPC's world is as before again after it.
    std::optional<mpc::World> own;
    if (last_worker_hold_ && !hold_boxes_.empty()) {
      own = world_;
      world_ = world_.with_extra_movers(hold_boxes_, t);
    }
    const mpc::CycleOutput held = holding_output(mpc::CycleStatus::Blocked, out.tracking_model);
    last_status_ = held.status;
    last_command_ = held.command;
    r_.end_status = mpc::to_string(held.status);
    plant_.step(held.command, held, t, dt_);
    mpc_.record_external_command(t, held.command);  // same-time correction: the MPC's history has what was sent
    if (own) world_ = std::move(*own);
  } else {
    holding_ = false;
    last_command_ = out.command;
    r_.end_status = mpc::to_string(out.status);
    if (out.status == mpc::CycleStatus::Ok && out.max_slack > kExecutedSlackM) {
      ++r_.executed_slack_plans;
      r_.max_executed_slack_m = std::max(r_.max_executed_slack_m, out.max_slack);
    }
    plant_.step(out.command, out, t, dt_);
  }
  if (o_.on_cycle) o_.on_cycle(t, plant_.state());
  account_safety(t, true);
  const Joints tau = statics_.torque(plant_.state().tail<6>());
  for (int j = 0; j < 6; ++j)
    if (std::isfinite(torque_limits_(j))) r_.max_torque_ratio = std::max(r_.max_torque_ratio, std::abs(tau(j)) / torque_limits_(j));
  advance_clock();
  r_.final_state = plant_.state();
  return true;
}

mpc::CycleOutput ClosedLoopStepper::holding_output(const mpc::CycleStatus status, const mpc::TrackingModel & model)
{
  // The MPC's braking hold (Controller::brake with arm_hold), without a solve: base at the envelope's braking limits
  // from the command sent last, arm velocities from those sent when the hold began to zero at a constant deceleration
  const mpc::Limits & l = medium_.problem().limits();
  if (!holding_) {
    holding_ = true;
    hold_v0_ = last_command_.tail<6>();
    // The arm stop checked against the obstacles (mpc::safe_arm_hold, as the path of an arm that
    // follows trajectories chooses it), so the ideal plant, which executes these velocities, stops the same way:
    // the constant deceleration over the checked duration (made faster near obstacles), or the emergency stop
    const mpc::ArmHold checked = mpc::safe_arm_hold(mpc_.collision(), world_, time(), plant_.state(), hold_v0_, l,
                                                    last_command_.head<2>(), model);
    hold_duration_s_ = checked.duration_s;
    hold_emergency_ = !std::isfinite(checked.decel_factor);
    hold_q0_ = plant_.state().tail<6>();
    hold_elapsed_s_ = 0.0;
  }
  const double s0 = std::min(1.0, hold_elapsed_s_ / hold_duration_s_);
  hold_elapsed_s_ += dt_;
  const double s1 = std::min(1.0, hold_elapsed_s_ / hold_duration_s_);
  mpc::CycleOutput out;
  out.status = status;
  out.command.head<2>() = mpc::brake_base(last_command_.head<2>(), dt_, l, l.breakaway);
  // Each tick sends the interval's average velocity of the checked position profile, so the executed
  // joints are on the checked stop at every tick: the parabola q0 + v0 T (s - s^2 / 2) within the joint limits, or the
  // emergency Hermite q0 + v0 T s (1 - s)^2 (safe_arm_hold's curves)
  const auto position = [&](double f) -> Joints {
    if (hold_emergency_) return hold_q0_ + hold_v0_ * (hold_duration_s_ * f * (1.0 - f) * (1.0 - f));
    return (hold_q0_ + hold_v0_ * (hold_duration_s_ * (f - 0.5 * f * f))).cwiseMax(l.q_min).cwiseMin(l.q_max);
  };
  out.command.tail<6>() = (position(s1) - position(s0)) / dt_;
  out.tracking_model = model;
  out.tracking = Eigen::Vector3d(1.0 + model.turn_delta_inf, 1.0 + model.turn_delta_zero, model.sideslip);
  out.x0_planned = plant_.state();
  return out;
}

void ClosedLoopStepper::clear_cycle_diagnostics()
{
  last_fallback_.clear();
  last_gate_ = Gate{};
  last_planned_ = mpc::Control::Zero();
}

bool ClosedLoopStepper::step_holding()
{
  const double t = time();
  plant_.update_world(world_, t);  // the movers, and the world the realistic arm path checks its hold against
  clear_cycle_diagnostics();
  last_worker_hold_ = false;
  backing_off_ = backoff_begun_ = false;
  // As in step(), the previous interval's arm part becomes the velocity the plant actually streamed
  // (the realistic arm path sends its own checked stop), before this tick appends it to the MPC's delay history
  if (const auto v = plant_.previous_arm_velocity()) {
    mpc::Control previous = mpc_.last_command();
    previous.tail<6>() = *v;
    mpc_.reset_command(previous);
  }
  if (o_.hold_observer) o_.hold_observer(t, plant_.state());
  const mpc::CycleOutput held = holding_output(mpc::CycleStatus::Holding, last_model_);
  last_status_ = held.status;
  last_command_ = held.command;
  plant_.step(held.command, held, t, dt_);
  mpc_.record_external_command(t, held.command);
  if (o_.on_cycle) o_.on_cycle(t, plant_.state());
  account_safety(t, false);  // no goal is tracked: run-level evidence only
  advance_clock();
  return true;
}

bool ClosedLoopStepper::step_backing_off(double speed_mps, double swing_radps, double swing_max_rad)
{
  // The back-off. A hold's tick with one part replaced: the base straight back from rest,
  // ramped at the envelope's acceleration to speed_mps, or the arm's first joint turned (the swing), never both, and
  // neither while the other still moves. Every other tick is the plain hold: it brakes a base still moving and stops
  // the arm (its checked stop: after a swing from the swing's rate, what the realistic arm path sends at the first
  // plain hold). Refused is said only with base and arm at rest.
  constexpr double kLookS = 0.5, kCloserM = 1e-3, kNearM = 0.10;
  constexpr double kArmReachM = 1.3;  // no part of the arm is farther from the first joint's axis: a swing's travel
  const double t = time();
  plant_.update_world(world_, t);
  clear_cycle_diagnostics();
  last_worker_hold_ = false;
  next_medium_ = std::max(next_medium_, t);  // no medium plans to catch up on after the back-off
  if (const auto v = plant_.previous_arm_velocity()) {  // as in step_holding: the arm part the plant streamed
    mpc::Control previous = mpc_.last_command();
    previous.tail<6>() = *v;
    mpc_.reset_command(previous);
  }
  const mpc::Limits & l = medium_.problem().limits();
  const Eigen::Vector2d base_before = last_command_.head<2>();
  const bool swinging = backoff_begun_ && backoff_swing_rate_ != 0.0;  // the last tick was a swing's
  if (swinging) holding_ = false;  // the hold from here: the arm's checked stop from the swing's rate
  const mpc::CycleOutput hold = holding_output(mpc::CycleStatus::Holding, last_model_);
  mpc::CycleOutput out = hold;
  const mpc::State & x = plant_.state();
  // At rest is what the plant's arm does: the realistic arm follows its own braking hold after a swing (0.5 s
  // at least), whatever this stepper's command says; the hold's stop here has the same length (mpc::safe_arm_hold)
  constexpr double kRestRadps = 1e-6;
  const auto streamed = plant_.previous_arm_velocity();
  const bool arm_at_rest =
    !swinging && hold.command.tail<6>().isZero() && (!streamed || streamed->cwiseAbs().maxCoeff() < kRestRadps);
  const bool base_at_rest = base_before.isZero();
  const std::vector<mpc::ObstacleBox> obstacles = world_.at(0.0, t);
  const bool first_tick = !backoff_begun_;  // of this back-off (the ticks since the last step or hold): where the robot stood
  backoff_begun_ = true;

  // May a command that takes the robot from x to `then` within kLookS (no part moving farther than travel_m)
  // be sent? "" when it may; else the check and the pair, and in `what` the boxes it is about.
  const auto refusal = [&](const mpc::State & then, double travel_m, std::vector<mpc::ObstacleBox> * what) -> std::string {
    // the way there counts, not its end alone (a corner of the panel swung past a reading is
    // nearest to it on the way): the states a quarter, a half, three quarters and all of the way
    constexpr int kLookSamples = 4;
    std::array<mpc::State, kLookSamples> way;
    for (int i = 0; i < kLookSamples; ++i) way[static_cast<std::size_t>(i)] = x + (then - x) * (static_cast<double>(i + 1) / kLookSamples);
    if (worker_inputs_) {
      // No nearer to any worker than the robot stood. The worker as the robot knows them: the box their reserved
      // box was grown from (their own, or a walking worker's strip) and what stands in the reserved box (with the
      // lidar their cells, which reach a cell beyond the box the track gives them). Within the reserved box's reach
      // the robot's distance to that, the least over its parts, must not shrink below what it was when the back-off
      // began. (Not "no deeper into the reserved box": a box's depth is measured by its shortest way out, which
      // calls a sideways drift of millimetres "deeper" while the robot backs away from the worker, and "less deep"
      // while the panel nears the worker's cells.)
      const double reach = std::max(0.0, worker_inputs_->grown_m) + kNearM;
      for (const mpc::ObstacleBox & box : worker_inputs_->reserved) {
        std::vector<mpc::ObstacleBox> worker(1, box);
        worker[0].size.head<2>() = (box.size.head<2>().array() - 2.0 * worker_inputs_->grown_m).max(0.01).matrix();
        for (const mpc::ObstacleBox & o : obstacles)
          if (over_footprint(box, o.pose.translation())) worker.push_back(o);  // in the box's frame
        // nearest_each's entries beyond exact_below are lower bounds beyond it: the least is exact when it is below
        const auto least = [&](const mpc::State & at, double exact_below) {
          mpc::NearestPair best;
          best.distance = std::numeric_limits<double>::infinity();
          for (const mpc::NearestPair & pair : clearance_.nearest_each(at, worker, exact_below))
            if (pair.distance < best.distance) best = pair;
          return best;
        };
        const auto stood = backoff_stood_.find(box.name);
        const double floor = stood != backoff_stood_.end() ? stood->second
                                                           : (backoff_stood_[box.name] = least(x, std::numeric_limits<double>::infinity()).distance);
        mpc::NearestPair there;
        there.distance = std::numeric_limits<double>::infinity();
        for (const mpc::State & at : way)
          if (const mpc::NearestPair pair = least(at, reach); pair.distance < there.distance) there = pair;
        if (there.distance >= reach) continue;
        if (there.distance < floor - kCloserM && there.distance < least(x, reach + travel_m).distance - kCloserM) {
          if (what) *what = worker;
          return "worker: " + box.name + " (" + there.link + ")";
        }
      }
    }
    // and no nearer to anything that is then closer than kNearM
    const auto now = clearance_.nearest_each(x, obstacles, 2.0 * kNearM + travel_m);
    for (const mpc::State & at : way) {
      const auto there = clearance_.nearest_each(at, obstacles, 2.0 * kNearM);
      for (std::size_t i = 0; i < there.size() && i < now.size(); ++i)
        if (there[i].distance < kNearM && there[i].distance < now[i].distance - kCloserM) {
          if (what) *what = {obstacles[i]};
          return "obstacle: " + obstacles[i].name + " (" + there[i].link + ")";
        }
    }
    return "";
  };
  if (first_tick) {
    backoff_stood_.clear();
    backoff_swung_ = backoff_swing_rate_ = 0.0;
    backoff_swing_side_ = 0;
    backoff_swing_from_ = x(3);
    backoff_swing_spent_ = false;
    backoff_way_from_ = x.head<2>();
    backoff_way_ticks_ = 0;
  }
  const auto guard_allows = [&](const mpc::CycleOutput & command) {
    if (!o_.command_guard) return true;
    try {
      return o_.command_guard(t, x, command);
    } catch (...) {
      return false;
    }
  };
  const double qdd_dt = l.qdd_max(0) * dt_;
  const auto ramped = [&](double target) { return std::clamp(target, backoff_swing_rate_ - qdd_dt, backoff_swing_rate_ + qdd_dt); };

  // In a walking worker's path the robot stops as soon as it can, and backing is no
  // stopping (fit_reservations' test, as step() asks it). The distance rule cannot say it: inside a strip the distance
  // to it is the shortest way out, sideways, which backing along the strip does not change.
  std::string path;
  if (worker_inputs_) {
    const auto ends_with = [](const std::string & name, const std::string & tail) {
      return name.size() >= tail.size() && name.compare(name.size() - tail.size(), tail.size(), tail) == 0;
    };
    for (const mpc::ObstacleBox & box : worker_inputs_->reserved)
      if ((ends_with(box.name, "/ahead") || ends_with(box.name, "/back")) && medium_.problem().margin_violation(x, box, t) > 0.0) {
        path = box.name;
        break;
      }
  }

  // the back-off's own command: from rest, or going on
  std::string why;
  std::vector<mpc::ObstacleBox> what;
  bool swing_answers = false;  // refused by a worker's or an obstacle's distance: what the swing is for
  const bool base_astray = base_before(0) > 0.0 || base_before(1) != 0.0;  // forward or turning: braked first
  const double speed = std::min(speed_mps, l.v_max);  // the envelope's, whatever the config says
  if (!(speed_mps > 0.0)) {
    why = "no speed";
  } else if (!path.empty()) {
    why = "worker path: " + path;
  } else if (!base_astray) {
    mpc::State ahead = x;  // the command held for kLookS at the speed it ramps to: the look does not grow with the ramp
    ahead(0) -= speed * std::cos(x(2)) * kLookS;
    ahead(1) -= speed * std::sin(x(2)) * kLookS;
    why = refusal(ahead, speed * kLookS, &what);
    swing_answers = !why.empty();
  }
  enum class Tick { Back, Swing, Stop, Refused } tick = Tick::Stop;
  double swing_rate = 0.0;
  if (why.empty() && !base_astray && arm_at_rest) {
    // commanded back for kStallS without kStallM of way (something unseen behind the robot, wheels
    // that slip): the back-off ends; else it would go on to the goal's deadline
    constexpr double kStallS = 1.0, kStallM = 0.01;
    if ((x.head<2>() - backoff_way_from_).norm() >= kStallM) {
      backoff_way_from_ = x.head<2>();
      backoff_way_ticks_ = 0;
    } else if (backoff_way_ticks_ * dt_ >= kStallS - 1e-9) {  // the ticks the backward command was sent
      why = "stalled";
    }
  }
  if (why.empty() && !base_astray && arm_at_rest) {
    out.command(0) = std::max(-speed, base_before(0) - l.accel * dt_);
    out.command(1) = 0.0;
    if (guard_allows(out)) tick = Tick::Back;  // the stop check, as for every command
    else why = "stop_check";
  }  // else, with nothing against the back-off: the hold brakes the base or stops the arm first
  if (!why.empty()) {
    // The back-off's command is refused. By a worker or an obstacle, base at rest and the arm at rest or swinging:
    // the swing. Else the hold, until base and arm are at rest, and then the end.
    std::string no_swing;
    if (swing_answers && swing_radps > 0.0 && swing_max_rad > 0.0 && base_at_rest && (swinging || arm_at_rest)) {
      // what is sent is a plan of `stages` at the rate and the stream's braking tail (the arm's stop, at least
      // kArmHoldMinS): the rate is kept to what stops in that tail, and the checks look as far as that goes
      const double rate_max = std::min({swing_radps, mpc::kArmHoldMinS * l.qdd_max(0), l.qd_max(0)});
      const auto stop_rad = [&](double rate) { return 0.5 * rate * std::max(mpc::kArmHoldMinS, rate / l.qdd_max(0)); };
      const int stages = std::max(1, static_cast<int>(std::floor(0.5 * kLookS / mpc_config_.dt + 1e-9)));
      const double look = std::max(rate_max * kLookS, rate_max * stages * mpc_config_.dt + stop_rad(rate_max));
      const auto swung_to = [&](double dq) {
        mpc::State at = x;
        at(3) += dq;
        return at;
      };
      if (backoff_swing_side_ == 0) {  // the side on which the distance to what refused the back-off grows
        const auto least = [&](const mpc::State & at) {
          double d = std::numeric_limits<double>::infinity();
          for (const mpc::NearestPair & pair : clearance_.nearest_each(at, what)) d = std::min(d, pair.distance);
          return d;
        };
        const double here = least(x), left = least(swung_to(look)), right = least(swung_to(-look));
        if (std::max(left, right) > here + kCloserM) backoff_swing_side_ = left > right ? 1 : -1;
      }
      const double side = backoff_swing_side_;
      const mpc::State there = swung_to(side * look);
      if (backoff_swing_spent_) {
        no_swing = "limit";
      } else if (backoff_swing_side_ == 0) {
        no_swing = "no side";
      } else if (there(3) < l.q_min(0) || there(3) > l.q_max(0)) {
        no_swing = "joint limit";
      } else if (!(no_swing = refusal(there, look * kArmReachM, nullptr)).empty()) {
      } else if (const double base_then = clearance_.panel_base_distance(there);
                 base_then < kNearM && base_then < clearance_.panel_base_distance(x) - kCloserM) {
        no_swing = "base: " + std::to_string(base_then);
      } else {
        // on towards the swing's rate, or as it is: the faster that the rest of the limit still stops, the joint's
        // travel so far and the arm's stop from that rate counted (the joint's, not this stepper's commands)
        const double before = std::abs(backoff_swing_rate_), swung = std::abs(x(3) - backoff_swing_from_);
        double rate = 0.0;
        for (const double candidate : {std::abs(ramped(side * rate_max)), before})
          if (candidate > 0.0 && swung + candidate * dt_ + stop_rad(candidate) <= swing_max_rad) {
            rate = candidate;
            break;
          }
        if (rate > 0.0) {
          // The realistic plant's arm follows a streamed plan, never the command's joint velocities: the swing goes
          // out as a hold whose arm part is a short plan at the swing's rate from the joints now
          mpc::CycleOutput swing = hold;
          swing.command.tail<6>().setZero();
          swing.command(2) = side * rate;
          swing.stream_arm_plan = true;
          swing.plan = mpc::Plan{};
          mpc::Control stage = mpc::Control::Zero();
          stage(2) = side * rate;
          mpc::State at = x;
          swing.plan.x.push_back(at);
          for (int k = 0; k < stages; ++k) {
            at(3) += side * rate * mpc_config_.dt;
            swing.plan.u.push_back(stage);
            swing.plan.x.push_back(at);
          }
          if (guard_allows(swing)) {
            tick = Tick::Swing;
            swing_rate = side * rate;
            out = swing;
          } else {
            no_swing = "stop_check";
          }
        } else {
          no_swing = "limit";
          backoff_swing_spent_ = true;  // no further swing in this back-off (not a creep up to the limit in bursts)
        }
      }
    }
    if (tick != Tick::Swing) {
      out = hold;
      if (base_at_rest && arm_at_rest) {
        tick = Tick::Refused;
        if (!no_swing.empty()) why += "; no swing: " + no_swing;
      } else {
        tick = Tick::Stop;
      }
    }
  }
  if (tick == Tick::Stop) out = hold;
  if (tick == Tick::Back) ++backoff_way_ticks_;
  backoff_swing_rate_ = swing_rate;
  if ((tick == Tick::Stop || tick == Tick::Refused) && o_.hold_observer) o_.hold_observer(t, plant_.state());
  backing_off_ = tick != Tick::Refused;
  backoff_refusal_ = backing_off_ ? "" : why;
  last_status_ = out.status;
  last_command_ = out.command;
  plant_.step(out.command, out, t, dt_);
  backoff_swung_ = std::abs(plant_.state()(3) - backoff_swing_from_);  // the joint's travel
  mpc_.record_external_command(t, out.command);
  if (o_.on_cycle) o_.on_cycle(t, plant_.state());
  account_safety(t, false);
  advance_clock();
  return true;
}

void ClosedLoopStepper::account_safety(double t, bool goal_local)
{
  const auto nearest = clearance_.nearest(plant_.state(), world_.at(0.0, t));
  ++safety_.ticks;
  if (nearest) safety_.min_clearance_m = std::min(safety_.min_clearance_m, nearest->distance);
  if (!goal_local) return;
  if (nearest) r_.min_clearance_m = std::min(r_.min_clearance_m, nearest->distance);
}

void ClosedLoopStepper::adopt_route(const mpc::Route & route, const wholebody::XYYaw & goal,
                                    uint64_t route_id, bool new_goal, double absolute_deadline)
{
  if (!new_goal && (done_ || route_id <= route_id_))
    throw std::invalid_argument("ClosedLoopStepper::adopt_route: a same-goal route needs a running goal and a newer route_id");
  const double t = time();
  active_ = route;
  goal_ = goal;
  active_goal_s_ = active_.project(Eigen::Vector2d(goal_[0], goal_[1]), active_.length(), 1.0).s;
  route_id_ = route_id;
  if (!new_goal) {
    mpc_.update_goal(active_, goal_, {});
    ++r_.route_updates;
    if (o_.medium) {
      sw_.route_changed(mpc_);
      if (worker_) deferred_change_.reset();  // a newer change replaces a deferred one (no second carry)
      if (worker_ && !worker_idle(t)) {  // the carry waits for the running solve
        deferred_change_ = t;
        ++rt_->deferred_changes;
      } else {
        carry_incumbent(t);  // the incumbent carries on under the new route_id
      }
    }
    return;
  }
  if (worker_) stop_worker(true);  // a new goal: the running solve is of no use
  mpc_.start(active_, goal_, {}, posture_);  // clears the MPC's pointer into the switch's plan before the switch is replaced
  sw_ = mpc::MediumSwitch(mpc_config_);
  worker_plan_stops_.clear();  // no plan is followed any more
  followed_stop_.reset();
  deep_latched_.clear();
  pending_.clear();
  infeasible_.clear();
  followed_infeasible_.clear();
  sides_ = SideTracker{};
  if (o_.medium) medium_.set_route(active_, goal_, route_id_, true);  // fresh the medium planner planning, even at the same coordinates
  next_medium_ = t;
  next_update_ = t + o_.route_update_period_s;
  goal_started_at_ = t;
  absolute_deadline_ = absolute_deadline;
  r_ = ClosedLoopResult{};
  r_.end_status = "timeout";
  done_ = false;
  timed_out_ = false;
}

ClosedLoopResult ClosedLoopStepper::snapshot() const
{
  ClosedLoopResult r = r_;
  if (done_) return r;  // finish() materialized them; a later goal's trackers start empty
  r.final_state = plant_.state();
  r.first_side = sides_.first;
  r.homotopy_switches_after_first = sides_.switches;
  r.side_sequence = sides_.sequence;
  r.followed_infeasible_plans = static_cast<int>(followed_infeasible_.size());
  return r;
}

void ClosedLoopStepper::continue_with(const mpc::Route & route, const wholebody::XYYaw & goal,
                                      uint64_t route_id)
{
  if (!done_ || !r_.reached || timed_out_)
    throw std::invalid_argument("ClosedLoopStepper::continue_with: the current leg must have reached its goal");
  const double t = time();
  if (worker_) stop_worker(true);  // the next leg plans afresh
  active_ = route;
  goal_ = goal;
  active_goal_s_ = active_.project(Eigen::Vector2d(goal_[0], goal_[1]), active_.length(), 1.0).s;
  route_id_ = route_id;
  mpc_.start(active_, goal_, {}, posture_);
  mpc_.record_external_command(t, last_command_);  // the command in effect, not the leg's unsent goal-reached output
  sw_ = mpc::MediumSwitch(mpc_config_);
  worker_plan_stops_.clear();  // no plan is followed any more
  followed_stop_.reset();
  deep_latched_.clear();
  pending_.clear();
  if (o_.medium) medium_.set_route(active_, goal_, route_id_, true);
  next_medium_ = t;
  next_update_ = t + o_.route_update_period_s;
  r_.reached = false;
  r_.end_status = "timeout";
  done_ = false;
}

void ClosedLoopStepper::accept_plan(double t, const mpc::State & x, const mpc::World & planning, const PlanOutput & out,
                                    double at)
{
  if (worker_inputs_ && out.samples.size() >= 2) {
    // does this plan end at a reserved box (its last state within 3 cm of the medium planner's margin of one)? Such
    // a plan goes no further because of a worker; it need not end at rest (the medium planner crawls up to the margin)
    const PlanSample & last = out.samples.back();
    mpc::State end = x;
    end.head<3>() << last.x, last.y, last.yaw;
    end.tail<6>() = last.q;
    const auto & reserved = planning.movers_at(0.0, t);
    const bool at_a_box = std::any_of(reserved.begin(), reserved.end(), [&](const mpc::ObstacleBox & box) {
      return box.name.rfind("reserve/", 0) == 0 && medium_.problem().margin_violation(end, box, t) > -0.03;
    });
    // (a plan that goes nowhere gets no stop: the medium planner's plan for a turn in place is one, and a stop at the
    // robot's own place would refuse the turn itself)
    const Eigen::Vector2d travel(last.x - out.samples.front().x, last.y - out.samples.front().y);
    if (at_a_box && travel.norm() > 1e-6) worker_plan_stops_[out.plan_id] = {Eigen::Vector2d(last.x, last.y), travel.normalized()};
  }
  if (o_.on_plan) o_.on_plan(t, x, out);
  ++r_.medium_cycles;
  r_.medium_solve_s.push_back(out.solve_s);
  r_.medium_capped += out.capped;
  r_.medium_infeasible += out.status == "infeasible";
  if (out.status == "ok") sides_.observe(out.homotopy);  // a plan published infeasible is no side choice
  infeasible_[out.plan_id] = out.status == "infeasible";
  if (out.samples.size() >= 2) {
    Delivery d{at, {}, out.splice_s, out.planned_at, out.plan_id, out.route_id,
               mpc::medium_plan_feasibility(out.status, out.feasible_mpc, mpc_config_.medium_feasibility)};
    for (const auto & smp : out.samples) d.samples.push_back({smp.s, smp.x, smp.y, smp.yaw, smp.speed, smp.q, smp.t});
    pending_.push_back(std::move(d));
  }
}

void ClosedLoopStepper::carry_incumbent(double t)
{
  const uint64_t carried_from = medium_.last_plan().plan_id;
  if (medium_.set_route(active_, goal_, route_id_)) {
    const PlanOutput & carried = medium_.last_plan();
    carry_plan_stop(carried_from, carried.plan_id);
    const double at = std::max(t + dt_, pending_.empty() ? 0.0 : pending_.back().at);
    Delivery d{at, {}, carried.splice_s, carried.planned_at, carried.plan_id, carried.route_id,
               mpc::medium_plan_feasibility(carried.status, carried.feasible_mpc, mpc_config_.medium_feasibility)};
    for (const auto & smp : carried.samples) d.samples.push_back({smp.s, smp.x, smp.y, smp.yaw, smp.speed, smp.q, smp.t});
    infeasible_[carried.plan_id] = carried.status == "infeasible";
    pending_.push_back(std::move(d));
  }
}

bool ClosedLoopStepper::worker_idle(double t)
{
  // busy() first, then take(): an idle worker cannot finish anything between the two, so a result is never left behind
  if (worker_->busy()) return false;
  if (auto result = worker_->take()) accept_result(t, *result);
  if (deferred_change_) {  // after the plan it carries is queued, as lockstep orders them
    const double changed_at = *deferred_change_;
    deferred_change_.reset();
    carry_incumbent(changed_at);
  }
  return true;
}

void ClosedLoopStepper::count_result(const MediumResult & result)
{
  const double requested = result.request.t;
  rt_->latency_s.push_back(result.completed_at - requested);
  rt_->solve_wall_s.push_back(result.wall_s);
  rt_->deadline_cuts += result.out.deadline_cut;
  if (result.completed_at > requested + o_.fixed_latency_s + 1e-9) {
    ++rt_->misses;
    rt_->misses_cut += result.out.deadline_cut;
  }
}

void ClosedLoopStepper::accept_result(double t, MediumResult & result)
{
  const double requested = result.request.t, cap = o_.fixed_latency_s;
  count_result(result);
  // the first cycle at or after it was ready (and not before this one), then, by the reproducible rule, not before the
  // assumed delay after its request
  const double ready = o_.start_time_s + std::ceil((result.completed_at - o_.start_time_s) / dt_ - 1e-9) * dt_;
  double at = std::max(ready, t);
  if (o_.realtime->rule == DeliveryRule::AssumedDelay) at = std::max(at, requested + std::ceil(cap / dt_ - 1e-9) * dt_);
  rt_->deliveries += result.out.samples.size() >= 2;
  accept_plan(requested, result.request.state, result.request.world, result.out, at);
}

void ClosedLoopStepper::start_request(double t)
{
  // as the inline tick builds it
  MediumRequest request;
  request.t = t;
  request.state = plant_.state();
  request.rate << plant_.executed()(0) * std::cos(plant_.state()(2)), plant_.executed()(0) * std::sin(plant_.state()(2)),
    plant_.executed()(1), plant_.executed().tail<6>();
  if (worker_inputs_) {
    FittedReservations fitted = fit_reservations(medium_.problem(), plant_.state(), worker_inputs_->reserved, worker_inputs_->grown_m, t);
    medium_.set_slow_zones(worker_inputs_->slow);
    request.world = world_.with_extra_movers(fitted.boxes, t);
  } else {
    medium_.set_slow_zones({});  // the worker is idle: the zones a cleared worker input left are cleared here
    request.world = world_;
  }
  worker_->start(std::move(request));
  ++rt_->requests;
}

void ClosedLoopStepper::stop_worker(bool keep_result)
{
  deferred_change_.reset();  // first: a take() that rethrows leaves no stale deferral
  request_owed_ = false;
  if (keep_result && !worker_->busy())
    if (auto result = worker_->take()) accept_result(time(), *result);
  const long before = worker_->stopped();
  worker_->stop();
  rt_->stopped += worker_->stopped() - before;
}

void ClosedLoopStepper::advance_clock()
{
  const long n = std::max(1L, plant_.cycles_advanced());
  k_ += n;
  if (n == 1) return;
  // a late loop's skipped cycles (the plant moved on with the last command)
  if (rt_) rt_->skipped_cycles += n - 1;
  next_medium_ = std::max(next_medium_, time());  // the next cycle plans; no burst of the ticks inside the skip
  if (o_.route_update_period_s > 0.0) next_update_ = std::max(next_update_, time());
  if (holding_) hold_elapsed_s_ += static_cast<double>(n - 1) * dt_;  // the hold's checked stop follows the time
}

void ClosedLoopStepper::finish()
{
  done_ = true;
  r_.final_state = plant_.state();
  r_.first_side = sides_.first;
  r_.homotopy_switches_after_first = sides_.switches;
  r_.side_sequence = sides_.sequence;
  r_.followed_infeasible_plans = static_cast<int>(followed_infeasible_.size());
}

ClosedLoopResult run_closed_loop(mpc::Controller & mpc, MediumPlanner & medium, const mpc::MpcConfig & mpc_config,
                                 const mpc::PostureTargets & posture, const mpc::Route & route,
                                 const wholebody::XYYaw & goal, mpc::ClosedLoopPlant & plant,
                                 mpc::World world, const std::vector<hull_footprint::Primitive> & primitives,
                                 const ClosedLoopOptions & o)
{
  ClosedLoopStepper stepper(mpc, medium, mpc_config, posture, route, goal, plant, std::move(world), primitives, o);
  while (stepper.step()) {
  }
  return stepper.result();
}
}  // namespace wholebody::medium
