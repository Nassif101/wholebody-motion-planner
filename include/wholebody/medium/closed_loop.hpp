#pragma once
// The closed loop: the MPC at its rate on a plant (the kinematic plant, a simulated or a real robot), the medium
// planner at its rate from the plant's state, each plan visible to the MPC (MediumSwitch, reference_source medium) at
// its start time plus its measured compute time rounded up to the next MPC cycle. Without the medium layer the same
// loop is the MPC alone on its route.
#include <deque>
#include <functional>
#include <limits>
#include <optional>
#include <map>
#include <set>
#include <string>
#include <vector>

#include <memory>

#include "hull_footprint/robot_model.hpp"
#include "wholebody/medium/delivery_rule.hpp"
#include "wholebody/medium/medium_worker.hpp"
#include "wholebody/medium/planner.hpp"
#include "wholebody/mpc/closed_loop_plant.hpp"
#include "wholebody/mpc/controller.hpp"
#include "wholebody/mpc/medium_switch.hpp"
#include "wholebody/mpc/statics.hpp"
#include "wholebody/mpc/references.hpp"

namespace wholebody::medium
{
class ClosedLoopStepper;

// A plan that took effect (the MPC's switch accepted it): its ids, the time it was requested (a carried plan: its own
// planned_at) and the cycle it took effect.
struct RealtimeEffect
{
  uint64_t plan_id = 0, route_id = 0;
  double requested_at = 0.0, took_effect_at = 0.0;
};

// What real time cost the medium planner, over every stepper that shares it (the planner makes one per run).
struct RealtimeCounts
{
  long requests = 0;          // requests started on the worker
  long late_requests = 0;     // ticks that found the worker busy (or a change deferred): started at the first idle cycle
  long deliveries = 0;        // results with a plan (two samples or more) queued to take effect
  long misses = 0;            // results ready later than request + fixed_latency_s
  long misses_cut = 0;        // misses whose plan the wall-clock cap cut (deadline_cut)
  long deadline_cuts = 0;     // results the wall-clock cap cut before their iteration budget
  long stopped = 0;           // solves ended by a fresh start (never delivered)
  long deferred_changes = 0;  // same-goal route changes that waited for the running solve
  long skipped_cycles = 0;    // the MPC cycles the plant moved on while the loop was late
  std::vector<double> latency_s;     // per result: ready minus requested (the simulator's clock)
  std::vector<double> solve_wall_s;  // per result: plan()'s wall time
  std::vector<RealtimeEffect> effects;
};

// The real-time mode: the medium planner on a worker thread, read against `clock` (the simulator's time, read on the
// worker when a plan is done). `counts` may be shared by a run's steppers; null: the stepper keeps its own.
struct MediumRealtime
{
  DeliveryRule rule = DeliveryRule::AssumedDelay;
  std::function<double()> clock;
  std::shared_ptr<RealtimeCounts> counts;
};

struct ClosedLoopOptions
{
  double mpc_rate_hz = 50.0;
  double timeout_s = 120.0;
  bool medium = true;  // false: the MPC alone on the same plant
  // A plan's latency (s, rounded up to the next MPC cycle) instead of its measured compute time; NaN: measured. With
  // a planner cap above every cycle's compute the loop is then independent of the host's load (the tests).
  double fixed_latency_s = std::numeric_limits<double>::quiet_NaN();
  // Called with every medium plan, its cycle time and the plant's state.
  std::function<void(double, const wholebody::mpc::State &, const PlanOutput &)> on_plan;
  // Called after every MPC cycle's plant step with the cycle's time and the plant's new state (a caller's checks, its
  // run log).
  std::function<void(double, const wholebody::mpc::State &)> on_cycle;
  // A route planner's replans of the same goal (0: none): every this many seconds the MPC takes a new route from the
  // plant's position along the rest of the route (update_goal) and announces it with the next route_id, as a live
  // route planner does.
  double route_update_period_s = 0.0;
  // The first cycle's time: a mission's next goal continues the plant's clock (its commands are stamped with it); the
  // timeout counts from it.
  double start_time_s = 0.0;
  // The command in effect when the stepper starts (a continuing run's last sent command): the base brake and the arm
  // hold start from it. The MPC's own history is the caller's (record_external_command).
  mpc::Control initial_command = mpc::Control::Zero();
  // Last command-boundary check. False (or an exception) replaces any proposed output with a
  // controlled base/arm hold; the held command still advances the plant and simulation clock.
  std::function<bool(double, const mpc::State &, const mpc::CycleOutput &)> command_guard;
  // Called on every cycle step_holding() holds (no command is proposed), with the
  // time and the state after the world's update, before the hold is sent; it cannot change the hold. Also on
  // every cycle held for a worker (the hold replaces the command before the guard sees it).
  std::function<void(double, const mpc::State &)> hold_observer;
  // The medium planner on a worker thread with the delivery rule (nullopt, the default:
  // inline). Needs a finite fixed_latency_s (a reproducible run's delay) and a clock
  // (std::invalid_argument at construction).
  std::optional<MediumRealtime> realtime;
};

// The swing sides of a run's ok plans (homotopy labels): the first, the sequence of side changes and the switches after
// the first (a plan without a side, comfort or lowered, keeps the last side: right -> lowered -> left is a switch).
struct SideTracker
{
  std::string first, last;
  std::vector<std::string> sequence;
  int switches = 0;
  void observe(const std::string & homotopy);
};

// Safety evidence over every physics tick the stepper ran, goal or no goal: tracking, guard refusals, planning,
// idle and completion holds. ClosedLoopResult's clearance field covers a goal's tracking ticks only. Ground truth (true
// clearance, contacts) is the simulator's to measure, not the planner's.
struct RunSafety
{
  double min_clearance_m = std::numeric_limits<double>::infinity();  // the executor's model clearance
  int ticks = 0;
};

struct ClosedLoopResult
{
  bool reached = false;
  std::string end_status;  // the MPC's last status (goal_reached, failed, ...) or "timeout"
  double time_s = 0.0;
  mpc::State final_state = mpc::State::Zero();
  int mpc_cycles = 0, following_cycles = 0, route_updates = 0;
  std::map<std::string, int> fallbacks;  // the MPC cycles by fallback reason (MediumSwitch)
  // The MPC cycles that executed a plan (Ok) whose collision slack exceeded 1 mm, and the largest such slack
  int executed_slack_plans = 0;
  double max_executed_slack_m = 0.0;
  double min_clearance_m = std::numeric_limits<double>::infinity();  // true 3D, every primitive and box
  double max_torque_ratio = 0.0;  // largest |static torque| / limit over the plant's joints
  int medium_cycles = 0, medium_capped = 0, medium_infeasible = 0;
  std::vector<double> medium_solve_s;
  std::string first_side;  // the first swing side a plan chose ("" if none)
  int homotopy_switches_after_first = 0;  // SideTracker::switches
  std::vector<std::string> side_sequence;
  // The MPC cycles that followed a medium plan published as infeasible (the MPC takes it, its own rows still hold), and
  // how many such plans it followed
  int followed_infeasible_cycles = 0, followed_infeasible_plans = 0;
  std::string fallback_summary() const;
};

// The loop one MPC cycle at a time: the constructor starts the goal on both
// (as run_closed_loop), step() runs one cycle and returns false once the run has ended (goal reached, failed or timed
// out; the cycle that ends it is counted), result() is the run so far. run_closed_loop is this stepped to the end.
class ClosedLoopStepper
{
public:
  ClosedLoopStepper(mpc::Controller & mpc, MediumPlanner & medium, const mpc::MpcConfig & mpc_config,
                    const mpc::PostureTargets & posture, const mpc::Route & route,
                    const wholebody::XYYaw & goal, mpc::ClosedLoopPlant & plant, mpc::World world,
                    const std::vector<hull_footprint::Primitive> & primitives, const ClosedLoopOptions & options);
  ~ClosedLoopStepper();  // the real-time mode: stops the medium planner's worker (a running solve ends within one SCP iteration)
  ClosedLoopStepper(const ClosedLoopStepper &) = delete;
  ClosedLoopStepper & operator=(const ClosedLoopStepper &) = delete;
  bool step();
  // The real-time mode's counts (null without it); whether the medium planner's worker has a request
  // waiting or running; block until it has none (tests).
  const RealtimeCounts * realtime_counts() const { return rt_.get(); }
  bool medium_busy() const { return worker_ && worker_->busy(); }
  // The run's end in the real-time mode (a fresh start's kind): a finished result is counted (no callback),
  // a running solve stopped and counted. Idempotent; nothing inline. The destructor does the same.
  void end_medium();
  void wait_medium_idle()
  {
    if (worker_) worker_->wait_idle();
  }
  // Install an accepted route without recreating the plant/controller/executor, at the next cycle's
  // time(). Same-goal updates (the goal still running; route_id above the current one, else std::invalid_argument)
  // keep the goal's statistics, deadline and pending medium deliveries, as a route update does. A new goal rearms a
  // terminal executor and resets everything goal-local (result, deadline, medium deliveries and incumbent, switch,
  // side tracking); the plant, the MPC's command/tracking history and the clock continue. A finite absolute deadline
  // (the goal manager's: it includes time already spent planning) replaces timeout_s from now.
  void adopt_route(const mpc::Route & route, const wholebody::XYYaw & goal,
                   uint64_t route_id, bool new_goal,
                   double absolute_deadline = std::numeric_limits<double>::quiet_NaN());
  // The next leg of the same goal after this leg reached (a turn in place, then the
  // drive). The goal's result keeps accumulating (cycles, fallbacks, extrema, side and infeasible tracking) and its
  // timeout window and deadline stay; the MPC starts on the new route with the command actually in effect as its last
  // command, so its rate limits continue from what the plant received (the leg's goal-reached output was never sent).
  // std::invalid_argument unless the current leg ended reached.
  void continue_with(const mpc::Route & route, const wholebody::XYYaw & goal, uint64_t route_id);
  // One solver-free holding tick (planning, idle, or after the goal ended): the base brakes at the envelope's limits
  // from the command sent last, the arm's velocities ramp to zero (the MPC's braking hold), status Holding for the
  // plant (the realistic arm path sends its one braking hold). The MPC records the sent command
  // (record_external_command). The goal's result is unchanged; time(), the plant and the last-cycle diagnostics
  // advance. Returns true.
  bool step_holding();
  bool holding() const { return holding_; }  // the last tick sent the executor's hold (step_holding or the guard)
  // The back-off: one cycle of a straight back-off at `speed_mps` (> 0) in place of a hold: the base straight back
  // within the envelope's rates, no turn, the arm as in a hold, no MPC solve. Sent only when the command, held for 0.5 s, does not take the robot
  // nearer to a worker than it stood when the back-off began, within their reserved box's reach (the worker: the box
  // the reserved one was grown from and what stands in the reserved box; the distance the least over the robot's
  // parts), brings it no nearer to anything then closer than 0.10 m, the robot is in no walking worker's path,
  // and the command guard allows it; else the hold is sent. A base still moving forward or turning is braked first
  // (the hold). A back-off is the run of these ticks since the last step or hold.
  // The swing: with swing_radps > 0 and swing_max_rad > 0, a back-off command refused by the worker check or
  // the 0.10 m check is answered, base and arm at rest, by turning the arm's first joint at swing_radps to the side
  // on which the distance to what refused it grows, under the same checks, the joint's limits and the panel's
  // distance to the base, at most swing_max_rad per back-off (the ticks since the last step or hold; the joint's
  // travel, the arm's stop after the swing included). The base stands while the arm swings and the arm while the base
  // backs: at rest is what the plant's arm does (previous_arm_velocity(), where the plant streams the arm) and the
  // hold's checked stop. backing_off(): the back-off goes on (backing, swinging, or the hold that brakes the base or
  // stops the arm for the other); false once it is refused, which is said only with base and arm at rest.
  bool step_backing_off(double speed_mps, double swing_radps = 0.0, double swing_max_rad = 0.0);
  bool backing_off() const { return backing_off_; }
  double backoff_swung() const { return backoff_swung_; }  // rad the first joint has turned in this back-off (the plant's)
  // Why the back-off ended refused: "" (it goes on), "worker path: <reserved strip>", "worker: <reserved box> (<robot
  // link>)", "obstacle: <name> (<robot link>)", "stop_check", "stalled" (commanded back for 1 s without a centimetre of
  // way) or "no speed"; with the swing on, a worker's or an
  // obstacle's is followed by "; no swing: <limit | no side | joint limit | base: <m> | worker: ... | obstacle: ... |
  // stop_check>".
  const std::string & backoff_refusal() const { return backoff_refusal_; }
  uint64_t route_id() const { return route_id_; }
  bool done() const { return done_; }
  bool timed_out() const { return timed_out_; }  // ended by the timeout (result().end_status keeps the MPC's last status)
  double time() const { return o_.start_time_s + static_cast<double>(k_) * dt_; }  // the next cycle's time
  const ClosedLoopResult & result() const { return r_; }
  // result() with the live side and followed-infeasible summaries materialized, as finish() would, without ending the
  // goal: for archiving a goal that is superseded or expired while running
  ClosedLoopResult snapshot() const;
  const RunSafety & run_safety() const { return safety_; }
  // The last cycle's the MPC status and, with the medium layer, its fallback reason ("" while following a plan).
  mpc::CycleStatus last_status() const { return last_status_; }
  const std::string & last_fallback() const { return last_fallback_; }
  // The medium plan the MPC follows this cycle, 0 while it does not follow one
  uint64_t following_plan_id() const { return sw_.following() ? sw_.plan_id() : 0; }
  // The last MPC cycle's slack gate (CycleOutput's gate_slack, gate_violation, gate_unsafe): diagnostics only.
  struct Gate
  {
    double slack = 0.0, violation = 0.0;
    bool unsafe = false;
    bool dwell = false;  // holding with a passing plan inside the resume dwell (the decision trace)
    // The deepest gated pair's violation, its stage-1 prediction, the plan's linearization error (NaN
    // without the MPC's diagnostics or without a solve)
    double depth = 0.0, depth_stage1 = 0.0, lin_error = std::numeric_limits<double>::quiet_NaN();
    bool guard_tripped = false;  // the measured-depth guard held
    double guard_depth = 0.0;
    // The deepest pair and its distance gradient
    std::string pair;
    Eigen::Matrix<double, 9, 1> gradient = Eigen::Matrix<double, 9, 1>::Zero();
    Eigen::Matrix<double, 9, 1> kink = Eigen::Matrix<double, 9, 1>::Zero();  // forward minus backward slope
    // The tracking model the cycle planned with, g_inf, g_0, sideslip k (CycleOutput::tracking)
    Eigen::Vector3d tracking = Eigen::Vector3d(1.0, 1.0, 0.0);
  };
  const Gate & last_gate() const { return last_gate_; }
  // The command the MPC sent the plant in the last stepped cycle (zero before the first): diagnostics.
  const mpc::Control & last_command() const { return last_command_; }
  // The last MPC cycle's timing and the MPC cycles stepped so far
  const mpc::CycleTiming & last_mpc_timing() const { return last_mpc_timing_; }
  long mpc_cycles_stepped() const { return mpc_cycles_stepped_; }
  // The first control of the MPC's plan in that cycle (before the output stage: rate band, boxes, breakaway boost; zero
  // without a plan): diagnostics.
  const mpc::Control & last_planned() const { return last_planned_; }
  const mpc::World & world() const { return world_; }
  // What the worker policy hands the medium planner. With inputs, every medium plan from now on is made
  // in a copy of the world with the reserved boxes as zero-velocity movers (fit_reservations: a strip the robot is
  // already in is left out; a stop box it is in is shrunk) and with the slow zones. The MPC, the stop check and the arm
  // hold keep the stepper's own world. The stepper refuses the MPC's command and sends the braking hold, as for a
  // refusal of the command guard (status Blocked), while the robot is inside a walking worker's strip (too late to stop
  // short of it) and for kWorkerHoldS after; when it has reached the end of a plan that stops at a reserved box;
  // and, deep inside the clearance of a standing worker or within kWorkerHoldS of it, for every command that
  // would bring it closer to that worker or drive forward while the worker is still to be passed (the others pass:
  // a turn away, driving on from a worker level with the robot's side or behind it). Such a hold's arm stop is
  // checked with the workers' stop boxes in the world. nullopt (the default): no worker inputs.
  void set_worker_inputs(std::optional<WorkerPlanInputs> inputs);
  // The route the MPC follows now (the given one, then each re-plan's).
  const mpc::Route & route() const { return active_; }
  // The cycles held because the robot was inside a walking worker's strip, over the stepper's life.
  long worker_hold_cycles() const { return worker_hold_cycles_; }
  bool last_worker_hold() const { return last_worker_hold_; }  // the last stepped cycle was such a hold

private:
  void finish();
  void account_safety(double t, bool goal_local);  // after each plant step
  // The executor's hold for this tick from the command sent last (starts the arm's ramp on the first held tick).
  mpc::CycleOutput holding_output(const mpc::CycleStatus status, const mpc::TrackingModel & model);
  void clear_cycle_diagnostics();

  struct Delivery
  {
    double at;
    std::vector<mpc::MediumSample> samples;
    double splice_s, stamp;
    uint64_t plan_id, route_id;
    std::optional<bool> feasible = true;  // the status is not infeasible; nullopt for stale_reused
  };
  // The post-plan bookkeeping of a plan made from state `x` at `t` in `planning` (the worker stops, on_plan, the
  // statistics, the side tracker) and its delivery at `at`: inline right after plan(), in the real-time mode when the
  // worker's result is taken.
  void accept_plan(double t, const mpc::State & x, const mpc::World & planning, const PlanOutput & out, double at);
  // A same-goal route change's carry (set_route keeps the incumbent under the new route_id), at lockstep's time.
  void carry_incumbent(double t);
  // The real-time mode: true when the worker is idle with nothing left to take; a finished result is
  // taken (accepted by the rule) and a deferred change applied first. False while it is busy.
  bool worker_idle(double t);
  void accept_result(double t, MediumResult & result);
  void count_result(const MediumResult & result);  // its latency, wall time, misses and cuts (no delivery)
  void start_request(double t);
  // Stops the medium planner's worker (a fresh start, the stepper's end). With keep_result, a finished result is taken
  // and accepted first, as lockstep would have run its post-plan block at its tick.
  void stop_worker(bool keep_result);
  // k_ by the plant's cycles_advanced(); after a skip the medium ticks and route updates resume from now (no burst)
  // and a hold's checked stop profile follows the time that passed.
  void advance_clock();
  std::unique_ptr<MediumWorker> worker_;
  std::shared_ptr<RealtimeCounts> rt_;
  std::optional<double> deferred_change_;  // a same-goal change's time, waiting for the running solve
  bool request_owed_ = false;              // a tick found the worker busy
  mpc::Controller & mpc_;
  MediumPlanner & medium_;
  mpc::MpcConfig mpc_config_;
  mpc::PostureTargets posture_;
  wholebody::XYYaw goal_;
  mpc::ClosedLoopPlant & plant_;
  mpc::World world_;
  std::optional<WorkerPlanInputs> worker_inputs_;  // the worker policy's inputs
  long worker_hold_cycles_ = 0;
  bool last_worker_hold_ = false;
  bool backing_off_ = false;
  bool backoff_begun_ = false;  // a back-off's ticks run since the last step or hold
  std::string backoff_refusal_;
  double backoff_swung_ = 0.0;
  double backoff_swing_rate_ = 0.0;  // the swing's rate sent last (signed), 0 when the arm is not swinging
  int backoff_swing_side_ = 0;       // the side chosen for this back-off's swing (0: not yet)
  double backoff_swing_from_ = 0.0;  // the first joint when the back-off began
  bool backoff_swing_spent_ = false; // the swing was stopped for its limit: no further swing in this back-off
  Eigen::Vector2d backoff_way_from_ = Eigen::Vector2d::Zero();  // where the base last made a centimetre of way ...
  int backoff_way_ticks_ = 0;                                   // ... and the ticks it was commanded back since
  std::map<std::string, double> backoff_stood_;  // per reserved box: the distance to its worker when the back-off began
  double worker_hold_until_ = -std::numeric_limits<double>::infinity();
  // The command must not be sent: the robot is in a walking worker's strip (or was within kWorkerHoldS), or at the
  // end of a plan that stops at a reserved box, or deep inside a standing worker's clearance and `command` would
  // bring it closer or drive on past it.
  bool worker_hold(double t, const mpc::Control & command);
  // A medium plan that ends at a worker's reserved box (it goes no further because of it): where, and the direction
  // it arrives in. The MPC reads the end of a medium plan as "continue on the route" (MediumReference::beyond_samples),
  // so a robot that inches past the end of such a plan would drive on into a box only the medium planner knows: once it
  // reaches the end of the plan it follows, the stepper holds. Per plan id until delivered;
  // the one of the plan followed now.
  struct PlanStop
  {
    Eigen::Vector2d at, direction;
  };
  // The stop boxes the robot was deep inside within kWorkerHoldS, as last seen deep, and until when each counts (a
  // box that is not deep for a cycle must not release the MPC at full command); the stop boxes as fitted
  // this cycle, for the world a worker hold's arm stop is checked in.
  std::map<std::string, std::pair<mpc::ObstacleBox, double>> deep_latched_;
  std::vector<mpc::ObstacleBox> hold_boxes_;
  std::map<uint64_t, PlanStop> worker_plan_stops_;
  void carry_plan_stop(uint64_t from, uint64_t to);  // a plan carried on under a new id keeps its stop
  std::optional<PlanStop> followed_stop_;
  ClosedLoopOptions o_;
  double dt_, medium_period_;
  Joints torque_limits_;
  mpc::CollisionModel clearance_;
  mpc::GeneratedStaticTorque statics_;
  mpc::MediumSwitch sw_;
  std::deque<Delivery> pending_;
  std::map<uint64_t, bool> infeasible_;  // plan_id -> published infeasible
  std::set<uint64_t> followed_infeasible_;
  SideTracker sides_;
  RunSafety safety_;
  mpc::Route active_;  // the MPC's route: the given one, then each replan's
  double active_goal_s_;
  uint64_t route_id_ = 1;
  double next_medium_, next_update_;
  double goal_started_at_ = 0.0, absolute_deadline_ = std::numeric_limits<double>::quiet_NaN();
  bool holding_ = false;
  Joints hold_v0_ = Joints::Zero();  // the arm velocities sent when the hold started
  double hold_duration_s_ = 0.0, hold_elapsed_s_ = 0.0;
  bool hold_emergency_ = false;  // safe_arm_hold chose the emergency stop
  Joints hold_q0_ = Joints::Zero();  // the joints when the hold started (its stop's origin)
  mpc::TrackingModel last_model_{};  // the last MPC cycle's tracking model (the realistic arm hold's base braking)
  long k_ = 0;
  bool done_ = false, timed_out_ = false;
  mpc::CycleStatus last_status_ = mpc::CycleStatus::Holding;
  std::string last_fallback_;
  Gate last_gate_;
  mpc::Control last_command_ = mpc::Control::Zero();
  mpc::CycleTiming last_mpc_timing_;
  long mpc_cycles_stepped_ = 0;
  mpc::Control last_planned_ = mpc::Control::Zero();
  ClosedLoopResult r_;
};

// `mpc` built for mpc_config at o.mpc_rate_hz (mpc::build_controller), `medium` the planner (its config's rate),
// `posture` the MPC's posture targets, `primitives` the robot's (the clearance the result reports). Starts the goal on both.
ClosedLoopResult run_closed_loop(mpc::Controller & mpc, MediumPlanner & medium, const mpc::MpcConfig & mpc_config,
                                 const mpc::PostureTargets & posture, const mpc::Route & route,
                                 const wholebody::XYYaw & goal, const mpc::State & start,
                                 const mpc::World & world, const std::vector<hull_footprint::Primitive> & primitives,
                                 const ClosedLoopOptions & options);

// The same on any plant (its state at the start is the run's start); the world gets the plant's movers every cycle.
ClosedLoopResult run_closed_loop(mpc::Controller & mpc, MediumPlanner & medium, const mpc::MpcConfig & mpc_config,
                                 const mpc::PostureTargets & posture, const mpc::Route & route,
                                 const wholebody::XYYaw & goal, mpc::ClosedLoopPlant & plant,
                                 mpc::World world, const std::vector<hull_footprint::Primitive> & primitives,
                                 const ClosedLoopOptions & options);
}  // namespace wholebody::medium
