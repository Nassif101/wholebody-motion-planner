#pragma once
// The MPC controller loop without ROS: one MPC cycle per step (nominal from the previous plan,
// collision rows, tightness, QP build and solve), the command output stage (rate limit relative
// to the command sent last, breakaway from rest, dead zone), the slack gate (holding instead of a
// plan that pushes into an obstacle) and the failure handling (fallback to the shifted previous
// plan, braking, stale state, goal). The caller (the planner, or a ROS node) owns the robot's
// interfaces and calls step() at its rate.
#include <chrono>
#include <limits>
#include <memory>
#include <optional>
#include <vector>

#include "wholebody/mpc/collision.hpp"
#include "wholebody/mpc/formulation.hpp"
#include "wholebody/mpc/qp.hpp"
#include "wholebody/mpc/tracking_estimator.hpp"
#include "wholebody/mpc/references.hpp"
#include "wholebody/mpc/route.hpp"
#include "wholebody/mpc/world.hpp"
#include "wholebody/known_map.hpp"

namespace wholebody::mpc
{
constexpr int kDefaultFallbackCycles = 3;

// The cycles a loop at rate_hz runs in `seconds`: ceil(seconds * rate_hz), an exact product not
// rounded up (e.g. the caller's statistics reserve, an hour at its rate). Throws
// std::invalid_argument for a non-positive time or rate.
long cycles_in(double seconds, double rate_hz);
// The fallback budget in cycles for a time budget at a loop rate: cycles_in(seconds,
// rate_hz), so the controller rides out the same stall at any rate (0.3 s: 6 cycles at 20 Hz,
// 15 at 50 Hz). Throws std::invalid_argument for a non-positive time or rate.
int fallback_cycles_for(double seconds, double rate_hz);
// The arm's braking hold: from the joint velocities v to zero at a constant
// deceleration over T = max(kArmHoldMinS, max_j |v_j| / qdd_max_j), all joints together.
constexpr double kArmHoldMinS = 0.5;

// The arm's braking hold checked against the obstacles (an unchecked hold extrapolated
// q + v T / 2 into a shelf, a contact). From the reference (q0 = x's joints, v0) with the base at x braking from
// base_vw at the envelope's limits (brake_base; its travel is part of the check): the constant-deceleration stop
// above (a trajectory controller's Hermite to q0 + v0 T / 2), sampled at kHoldSamples points evenly in displacement and
// once more where the base has stopped; when it would bring the arm or panel closer than min(the clearance with the arm
// frozen at q0 along the base's path, the margin) - kHoldTolM, the stop is made kHoldFaster times faster
// (duration / k), and failing that the arm stops at q0 within kHoldEmergencyS (a Hermite from (q0, v0) to (q0, 0),
// which overshoots by about 4/27 v0 T; checked and reported too). Stops faster than the qualified 0.61 rad/s^2
// (factors > 1) are unqualified emergency stops: they reduce the risk, their physical tracking is not verified.
// decel_factor is k (infinity for the stop at q0); clearance_m the smallest clearance along the chosen stop.
constexpr int kHoldSamples = 8;
constexpr double kHoldTolM = 1e-3, kHoldEmergencyS = 0.1;
constexpr double kHoldFaster[] = {2.0, 4.0, 8.0};
struct ArmHold
{
  Eigen::Matrix<double, 6, 1> target;
  double duration_s;
  double decel_factor;
  double clearance_m;  // the smallest clearance along the chosen stop
};
// The second QP iteration's step check: the largest (margin - true distance) of `rows` on stages 1..last_stage, 0 when
// none is inside its margin; a second iterate may exceed the first's by kIter2ViolationTolM (solver noise).
constexpr double kIter2ViolationTolM = 1e-6;
double worst_violation(const std::vector<DistanceRow> & rows, int last_stage);
// The slack the gate allows a row. Outside its margin: the tolerance T (for an arm or panel row, not `base`, the arm
// tolerance when set). Inside it by `violation`: under the original increment rule the violation plus solver
// noise (no deeper); under absolute (slack_gate_inside) the larger of T and that (a depth bound).
double gate_allowance(double violation, bool base, const SlackGate & gate);
// The measured-depth guard (SlackGate::depth_guard_m). A pair inside its margin this cycle: its key, its
// measured violation and its row's outside tolerance T. A reference depth per pair: T when first seen within T, its
// depth when first seen deeper (latched); it follows the pair down, never up; pairs no longer inside are forgotten.
struct DepthGuardPair
{
  int primitive, link;
  std::string obstacle;
  double depth, tolerance;
};
struct DepthGuardRef
{
  int primitive, link;
  std::string obstacle;
  double ref;
  int missing = 0;  // cycles in a row without this pair among the cycle's rows
};
// A pair missing from the cycle's rows (they follow the nominal: the closest pairs per stage) keeps its reference this
// many cycles (1 s at 50 Hz), so it cannot return deeper and latch anew; a pair measured outside is forgotten at once.
constexpr int kDepthGuardGraceCycles = 50;
// Updates `refs` to this cycle's `pairs` (those of depth 0: measured outside, forgotten; refs of pairs not among them:
// kept kDepthGuardGraceCycles); true when a pair is deeper than its reference plus `guard_m`.
bool depth_guard_step(std::vector<DepthGuardRef> & refs, const std::vector<DepthGuardPair> & pairs, double guard_m);
// Mid-stage rows: the pairs chosen at the midpoints of the intervals k -> k+1,
// k = 1..K-1 (K = ceil(horizon_s / dt), at most the plan's last control), as CollisionModel::rows chooses them; each
// a stage-k row whose gradients go through the half-step model, d/dx_k = g A and d/du_k = g B. The interval 0 -> 1 is
// not covered (stage 0 is fixed and carries no rows).
// `tracking`: the prediction's tracking model for the half steps.
std::vector<DistanceRow> midstage_rows(const CollisionModel & collision, const Plan & nominal, double dt, double now,
                                       const World & world, double horizon_s, CollisionStats * stats = nullptr,
                                       const TrackingModel & tracking = TrackingModel{});
// Each stage's rows followed by its mid-stage rows, in stage order (the slack gate's slack-to-row mapping).
std::vector<DistanceRow> merge_stage_rows(std::vector<DistanceRow> stage, std::vector<DistanceRow> mid);
// An iterate's measures for the step check: its worst violation on the first kIter2NearStages stages (the motion about
// to be executed) and over the gate's horizon, and its objective. The second iterate is kept only if neither violation
// is larger (beyond kIter2ViolationTolM) and its cost is at most (1 + cost_tolerance) times the first's. The near-term
// condition is an implementation choice: with the horizon alone, iterates that cut far-stage violation while
// taking the next stages closer were kept, and the unit loop under a 1.34 m beam came to 0.042 m (one iteration 0.051).
constexpr int kIter2NearStages = 3;
struct Iter2Measure
{
  double near = 0.0, horizon = 0.0, cost = 0.0;
};
bool accept_second_iterate(const Iter2Measure & first, const Iter2Measure & second, double cost_tolerance);

// The slack gate's allowance above a pair's current violation when the pair is already inside the
// margin: the solver's numerical noise only (under the increment rule a plan may not take such a pair deeper;
// under absolute it may to the tolerance's depth; a pair outside the margin gets SlackGate::tolerance_m).
constexpr double kGateInsideAllowanceM = 1e-4;
constexpr double kGoalXyM = 0.15;    // as Nav2's goal checker
constexpr double kGoalYawRad = 0.15;

// The command sent to the base: per base component, |c| below the dead zone becomes zero; then,
// while the base is measured at rest and no remaining component reaches its breakaway, the base
// command (v, omega) is scaled up until the larger one (relative to its breakaway) reaches it,
// which keeps the commanded curvature: that one becomes exactly +-breakaway. The arm velocities
// pass unchanged.
Control breakaway_output(const Control & planned, bool base_at_rest, const Breakaway & b);
// The output stage with the plan's own first control `planned` beside the command
// `clamped` to send (the plan's control within the boxes and the rate band). With follow_plan false the original stage
// above. With true, from rest a base component is lifted to its breakaway only when it has the sign of the plan's
// component and the plan's component is outside its dead zone; a component the rate band leaves opposing the plan, or
// whose plan is inside the dead zone, goes out as clamped (dead zone applied). Without that, a kick in one direction
// latched: the rate band kept its sign and the boost re-kicked it against a plan turning back (the depth ratchet).
Control breakaway_output(const Control & clamped, const Control & planned, bool base_at_rest, const Breakaway & b,
                         bool follow_plan);

// The base command one braking step later: (v, omega) towards zero by the envelope's braking limits
// (decel, yaw_decel) over elapsed_s, never past zero, components below the dead zone zeroed. Holds,
// braking and the caller's ramp after a goal ends use it.
Eigen::Vector2d brake_base(const Eigen::Vector2d & from, double elapsed_s, const Limits & l, const Breakaway & b);

// `tracking`: the base's braking rolled out with this tracking model.
ArmHold safe_arm_hold(const CollisionModel & collision, const World & world, double now, const State & x,
                      const Eigen::Matrix<double, 6, 1> & v0, const Limits & l,
                      const Eigen::Vector2d & base_vw = Eigen::Vector2d::Zero(),
                      const TrackingModel & tracking = TrackingModel{});

// The base counts as at rest when its measured |v| and |omega| are below Breakaway::rest_*.
bool base_at_rest(double linear_mps, double yaw_radps, const Breakaway & b);

enum class CycleStatus { Ok, Fallback, Braking, Failed, GoalReached, StaleState, Holding, Blocked };
const char * to_string(CycleStatus status);

// Seconds per part of a cycle: linearize = advancing the nominal (shifted previous plan rolled out
// from the measured state), collision = rows and the comfort pose's clearance, setup = the QP build
// (model Jacobians and assembly), solve = the backend's update and solve, total = the whole step.
// With the preparation/feedback split, prep_s is the preparation this cycle used (made after the
// previous cycle's command) and feedback_s the in-cycle part; both 0 without it.
// diagnostics_s: the diagnostics' measurements (ControllerOptions::diagnostics), left out of total_s.
struct CycleTiming
{
  double linearize_s = 0.0, collision_s = 0.0, setup_s = 0.0, solve_s = 0.0, total_s = 0.0;
  double prep_s = 0.0, feedback_s = 0.0, diagnostics_s = 0.0;
};

struct CycleOutput
{
  CycleStatus status = CycleStatus::Failed;
  Control command = Control::Zero();  // to send now (base: v, omega; arm: joint velocities)
  // From the state used this cycle: base poses and joint positions (x), base commands and joint
  // velocities (u). Braking, failed and goal plans hold the arm (zero joint velocities); a holding
  // plan follows the arm's braking hold (from the joint velocities sent last to zero).
  Plan plan;
  // A hold whose arm part is `plan`, to be sent to the arm as a tracking cycle's plan is (the back-off's swing,
  // ClosedLoopStepper::step_backing_off). The MPC never sets it: its holds carry a plan and send the arm's braking
  // hold.
  bool stream_arm_plan = false;
  CycleTiming timing;
  CollisionStats collision;
  int iterations = 0;
  bool solve_failed = false;  // a solve was due this cycle and failed (or the deadline cap skipped it)
  bool time_limited = false;  // the deadline cap ended or skipped the solve (status time_limit)
  // A second QP iteration ran (qp_iterations 2) and its iterate was kept, or it ran and the step check kept the first.
  bool iter2_used = false, iter2_rejected = false;
  // With ControllerOptions::diagnostics: the largest |linearized - true| distance of the solved plan's collision
  // rows within the slack gate's horizon (m); NaN without diagnostics, without a solve or without such a row.
  double lin_error_m = std::numeric_limits<double>::quiet_NaN();
  // The same over the mid-stage rows, at the solved plan's half-step midpoints.
  double midstage_lin_error_m = std::numeric_limits<double>::quiet_NaN();
  double max_slack = 0.0;
  // Slack gate of a solved cycle with the gate on (0 and false otherwise: with the gate off no pair
  // distance is computed, as in the original MPC's cycle): among the rows of the stages within the
  // gate's horizon, the one whose slack exceeds its allowance the most (its slack and its pair's
  // current violation) when any does, else the largest slack there and 0. The allowance is the
  // tolerance for a pair outside the margin (no current violation) and, for a pair inside it, the violation (plus
  // kGateInsideAllowanceM; no deeper) or under slack_gate_inside absolute the larger of that and the tolerance
  // (gate_allowance). gate_unsafe: some slack exceeds its
  // allowance (while holding, over the resume horizon).
  double gate_slack = 0.0;
  double gate_violation = 0.0;
  bool gate_unsafe = false;
  // The decision trace: holding with a plan that passes the gate but waits out the resume dwell (false otherwise).
  bool gate_dwelling = false;
  // Among the gated rows with slack, the deepest pair's current violation (margin minus
  // its distance at the measured state) and that pair's stage-1 slack (the plan's linearized violation one stage
  // ahead); 0 without such a row or with the gate off.
  double gate_depth_m = 0.0, gate_depth_stage1_m = 0.0;
  // With ControllerOptions::diagnostics only (empty / zero otherwise): that deepest pair as
  // "<primitive>|<link>|<obstacle>" (indices of the model's primitives and link_index) and the gradient of its distance
  // with respect to the state at the gate's state x0 (the MPC's state, not the plant's true pose: the realistic plant's
  // arm joints there are the arm reference): the central difference of CollisionModel::pair_gradient, and its kink
  // (forward minus backward slope; non-zero where the closest features switch).
  // The tracking model this cycle planned with (its QP, rollout and holds; a prepared QP's own),
  // whole and as g_inf, g_0, sideslip k: the online correction's estimate with tracking_adaptation, the fixed model
  // otherwise. The arm command path brakes with it.
  TrackingModel tracking_model;
  Eigen::Vector3d tracking = Eigen::Vector3d(1.0, 1.0, 0.0);
  // The state the QP started from: the measured state (joints clamped into their bounds) advanced to
  // actuation through the commands sent within the model's delays (advance_to_actuation); the measured state without
  // delays, or on a cycle without a QP. The gate's measured depth and the guard keep the measured state.
  State x0_planned = State::Zero();
  std::string gate_pair;
  Eigen::Matrix<double, kNx, 1> gate_gradient = Eigen::Matrix<double, kNx, 1>::Zero();
  Eigen::Matrix<double, kNx, 1> gate_gradient_kink = Eigen::Matrix<double, kNx, 1>::Zero();
  // The measured-depth guard held this cycle (SlackGate::depth_guard_m); the deepest measured violation
  // among the cycle's row pairs (0 with the guard off).
  bool guard_tripped = false;
  double guard_depth_m = 0.0;
  double manipulability = 0.0;  // of the measured state
  double tightness = 0.0;       // alpha of the posture preference this cycle
  // The side picker's choice this cycle and, from the cycle that chose, its scores (comfort, tight...).
  PostureChoice posture_choice = PostureChoice::None;
  std::vector<double> probe_scores;
  double plan_time = 0.0;       // time of the plan's stage 0: the step's now in every status (a
                                // Fallback plan's controls are shifted by whole stages, but its
                                // states are rolled out from the state measured now)
};

// Switches of the cycle; the defaults are the original MPC. period_s is the controller's cycle
// period: 0 turns the time-based parts off (the deadline cap and the second iteration's budget).
struct ControllerOptions
{
  int qp_iterations = 1;
  double iter2_budget = 0.5;
  double iter2_cost_tolerance = 0.01;
  bool warm_start = true;
  bool deadline_cap = false;
  double period_s = 0.0;
  double publish_margin_s = 0.002;
  bool rti_split = false;
  RtiDeviation rti_max_deviation;
  // Diagnostic measurements (CycleOutput::lin_error_m); they never change a cycle's outcome.
  bool diagnostics = false;
  // breakaway_output's follow_plan (MpcConfig::breakaway_follows_plan).
  bool breakaway_follows_plan = false;
  // The online correction of the formulation's tracking model (MpcConfig::tracking_adaptation).
  bool tracking_adaptation = false;
  // The correction learns the sideslip too (MpcConfig::tracking_adapt_sideslip)
  bool tracking_adapt_sideslip = true;
};

// The options of wholebody_mpc.yaml for a loop at period_s.
ControllerOptions controller_options(const MpcConfig & config, double period_s);

class Controller
{
public:
  // `formulation` and `collision` must use the same per-stage row budget; the tightness filter
  // and the slack gate take their margin from `collision`. Throws std::invalid_argument for a null
  // solver, a budget mismatch, a negative fallback count, a non-positive goal tolerance or gate
  // horizon, or a negative gate tolerance.
  Controller(Formulation formulation, CollisionModel collision, std::unique_ptr<QpSolver> solver,
             Breakaway breakaway, int fallback_cycles = kDefaultFallbackCycles, double goal_xy_m = kGoalXyM,
             double goal_yaw_rad = kGoalYawRad, SlackGate slack_gate = SlackGate{},
             ControllerOptions options = ControllerOptions{});
  // Not copyable or movable: the QP inputs point at the controller's own route.
  Controller(const Controller &) = delete;
  Controller & operator=(const Controller &) = delete;

  // A new goal (also preempting a running one): the route (map frame), the goal pose, the panel
  // references (empty: unscripted) and the posture targets. The plan restarts from the measured
  // state; the command sent last (rate limits) and the tightness filter carry over. The first
  // cycle projects the measured state onto the whole route; later cycles search around the
  // previous cycle's progress (Inputs::s0_hint).
  void start(const Route & route, const wholebody::XYYaw & goal, std::vector<PanelReference> refs,
             PostureTargets posture);

  // The active goal's route, goal pose and references change in place (a route update,
  // e.g. a replanned route): the mode, the failures in a row, the warm plan and its nominal, the
  // tightness filter and the posture targets carry over. A latched Failed or GoalReached stays
  // latched (start() begins a new goal). The first cycle after it projects the measured state
  // onto the whole new route, later cycles around the previous cycle's progress again.
  void update_goal(const Route & route, const wholebody::XYYaw & goal,
                   std::vector<PanelReference> refs);

  // The route the active goal is tracked on changes in place (the
  // medium plan's route, or back to the Nav2 route), with its goal's arc length and the first cycle's progress hint;
  // everything update_goal carries over carries over, and the goal pose stays.
  void replace_route(const Route & route, double goal_s, double s0_hint);
  // The medium reference the next cycles build with (its heading, speed and posture; no tightness, no side picker);
  // null: the original MPC. It must outlive its use (the caller swaps it with replace_route). start() clears it.
  // With the plan's age at this cycle and how its speed is read (Inputs::medium_age_s and
  // medium_speed_index; MediumSwitch sets them every cycle it follows).
  // And the trajectory index's lag lead (Inputs::medium_max_lead_m).
  void set_medium(const MediumReference * medium, double age_s = 0.0,
                  MediumSpeedIndex index = MediumSpeedIndex::Arc, double max_lead_m = 0.3)
  {
    inputs_.medium = medium;
    inputs_.medium_age_s = age_s;
    inputs_.medium_speed_index = index;
    inputs_.medium_max_lead_m = max_lead_m;
  }
  const MediumReference * medium() const { return inputs_.medium; }

  // One cycle at time `now` (seconds, monotonic) from the measured state `x`. The controller is
  // single-threaded: call start, step, prepare, reset_command and note_failure from one thread. The
  // returned reference aliases the controller's own output buffer, which the next step
  // overwrites: copy what must outlive it (for example before handing it to another thread). `state_fresh` false
  // (missing or stale joint states, odometry or TF) brakes at once and fails once stopped.
  // The output stays valid until the next call (no allocation for it per cycle).
  // Statuses: Ok; Fallback (solver failure while tracking: the shifted previous plan, up to
  // fallback_cycles in a row); Holding (the solve succeeded but its plan failed the slack gate, or
  // passed it within the resume dwell: it is not executed; the base decelerates at the envelope's
  // braking limits from the command sent last, the arm follows its braking hold from the joint
  // velocities sent last (started once per hold), the plan continues braking, and the next cycle
  // linearizes around the held plan; a held solve is no failure, so it neither uses the fallback
  // budget nor ends the goal. A solver failure while holding also holds (the held plan is never
  // executed), counts towards the fallback budget and restarts the resume dwell; missed deadlines
  // noted while holding count too); Braking (more than fallback_cycles failures in a row: the base
  // decelerates at the envelope's braking limits, the arm holds); StaleState (braking because of
  // `state_fresh`); Failed (braking finished: zero command, latched until start); GoalReached
  // (within the goal tolerance: zero command, latched until start). Throws std::logic_error before
  // the first start(). `base_stamp`: when the base pose in x was measured (the caller: its TF stamp, on the clock of
  // `now`); NaN: at `now` (a lockstep simulation). With tracking_adaptation the online correction observes each
  // distinct measurement once, over its own interval, under the command sent last; a repeated stamp adds nothing, a
  // stale state or a step back in time restarts its window.
  const CycleOutput & step(double now, const State & x, bool state_fresh, const World & world, bool base_at_rest,
                           double base_stamp = std::numeric_limits<double>::quiet_NaN());

  // The caller sent a base command itself (a zero on cancel, on a failure it detected or at the
  // goal's end): the next cycle's rate band and braking start from `sent`, not from the command
  // the controller output last.
  void reset_command(const Control & sent = Control::Zero());

  // The caller advanced one solver-free control/physics tick and sent this command at now.
  // Preserve the learned tracking estimate, but interrupt adaptation's measurement pairing,
  // record delay history, invalidate RTI/warm plans, and use this timestamp for the next rate band.
  // No QP is solved. Calls are serialized with step(); same-time correction is allowed, time rewind is not.
  void record_external_command(double now, const Control & sent);
  // The commands sent so far within the delay history, each from its time to the next (diagnostics and tests).
  const std::vector<SentCommand> & sent_history() const { return sent_; }

  // Counts the last step as a failure although its output was used (the caller calls it when the
  // cycle overran its period). A step whose solve already failed is not counted twice. More than
  // fallback_cycles failures in a row (solver failures or missed deadlines) brake from the next
  // step on, as in step(). No effect outside tracking (braking, failed, goal reached).
  void note_failure();

  // Blocked by a collision monitor between the MPC and the base: while on, every cycle holds
  // as a slack-gate hold does (no plan executed, base braking, the arm's braking hold, plans every cycle)
  // and reports CycleStatus::Blocked; off resumes through the gate's resume rule.
  void set_external_hold(bool on) { external_hold_ = on; }

  // The start of the caller's cycle (the caller's timer callback), for the deadline cap of the next step() only: the
  // budget is the period less what the cycle used before the solve. Without it the next step() counts from its own
  // start.
  void set_cycle_start(std::chrono::steady_clock::time_point start) { cycle_start_ = start; }

  // The preparation/feedback split (ControllerOptions::rti_split): called right after a
  // step() that executed a plan (Ok), it prepares the next cycle at t_next from the state the model predicts with the
  // command just sent: the nominal, the collision rows, the tightness and side choice and the QP. The next step() at
  // t_next (within half a cycle: the smaller of a stage and the period) with a measured state within rti_max_deviation
  // of the prediction only sets the QP's first state and solves; otherwise it restores what the preparation advanced
  // and runs the full cycle. No effect without rti_split, after another status, or before a goal.
  void prepare(double t_next, const World & world);
  // The state the pending preparation predicts for its t_next (nullptr without one): RTI diagnostics and tests.
  const State * prepared_prediction() const { return prepared_ ? &prepared_->x_pred : nullptr; }

  // The command sent last (after the output stage).
  const Control & last_command() const { return last_command_; }
  // The latest solved plan (held or executed), N + 1 states; empty before the first solve. Read only.
  const Plan & plan() const { return nominal_; }
  const Formulation & formulation() const { return formulation_; }
  const CollisionModel & collision() const { return collision_; }
  const ControllerOptions & options() const { return options_; }

private:
  enum class Mode { Tracking, Braking, Failed, GoalReached };

  // One cycle's linearization: the QP, its collision rows and the side channel the cycle reports.
  struct Linearized
  {
    QpProblem qp;
    std::vector<DistanceRow> rows;
    double hint_used = 0.0;  // the progress hint the QP was built with
    CycleTiming timing;      // linearize_s, collision_s, setup_s
    CollisionStats collision;
    double tightness = 0.0;
    PostureChoice posture_choice = PostureChoice::None;
    std::vector<double> probe_scores;
    TrackingModel model;  // the tracking model the QP was built with
  };
  // What linearize() advances, kept by prepare() so an unused preparation can be undone.
  struct Snapshot
  {
    Plan nominal;
    double plan_time = 0.0;
    bool fresh_plan = true;
    TightnessFilter tightness;
    SidePicker picker;
    Inputs inputs{};
  };
  struct Prepared
  {
    double t_next = 0.0;
    State x_pred = State::Zero();
    Control last_command = Control::Zero();
    double prep_s = 0.0;
    Linearized lin;
    Snapshot before;
  };
  // Advances the nominal to `now` from x0 and builds the cycle's QP (filter_dt: the tightness filter's step).
  void linearize(double now, const State & x0, const World & world, double filter_dt, Linearized & out);
  Snapshot snapshot() const;
  void restore(const Snapshot & s);
  // Undoes an unused preparation (what it advanced carries over goals: the tightness filter, the side picker).
  void discard_preparation();
  // The measured state at actuation with the formulation's model (its joints clamped), and the command in
  // effect at t (the last sent at or before it; zero before the history)
  State actuation_state(const State & measured, double now) const;
  Control command_in_effect(double t) const;
  // The cycle's tracking model into the output (tracking_model, tracking).
  void report_tracking(const TrackingModel & m)
  {
    out_.tracking_model = m;
    out_.tracking = Eigen::Vector3d(1.0 + m.turn_delta_inf, 1.0 + m.turn_delta_zero, m.sideslip);
  }

  void set_goal(const Route & route, const wholebody::XYYaw & goal,
                std::vector<PanelReference> refs);
  // The base at the envelope's braking limits from the command sent last; the arm holds (zero
  // joint velocities) or, with arm_hold, follows the braking hold started at the hold's entry.
  void brake(double elapsed, const State & x, bool arm_hold = false);
  void hold(const State & x);
  bool at_goal(const State & x) const;
  // The slack gate on a solution's slack for `rows` (the rows the QP was built from) at the
  // measured state x0: true when no row of a stage within the gate's horizon has more slack than
  // its allowance: the tolerance for a pair outside the margin, its current violation for a pair
  // inside it. Sets out_.gate_slack, gate_violation and gate_unsafe.
  // The largest |row.distance + gradient dx - true distance at the applied plan| over the rows of stages
  // 1..the gate's horizon (NaN without such a row). After apply_in_place: nominal_ is the plan.
  // With `midstage`, over the mid-stage rows instead (predicted with du, true at the half-step midpoint).
  double linearization_error(const std::vector<DistanceRow> & rows, const QpSolution & solution, const World & world,
                             double now, bool midstage = false) const;
  bool gate_passes(const std::vector<DistanceRow> & rows, const Eigen::VectorXd & slack, const State & x0,
                   const World & world, double now, double horizon_s);

  Formulation formulation_;
  // The online correction (with tracking_adaptation) and the previous cycle's measured base pose and time,
  // the start of the transition it observes next
  std::optional<TrackingEstimator> estimator_;
  Eigen::Vector3d observed_pose_ = Eigen::Vector3d::Zero();
  double observed_at_ = 0.0;
  bool have_observed_ = false;
  // The commands sent in the last kSentHistoryS (the command each cycle left in last_command_, at that
  // cycle's time), for the state at actuation and the correction's delayed regressor
  std::vector<SentCommand> sent_;
  State last_measured_ = State::Zero();  // the last tracking cycle's measured state, joints clamped
  static constexpr double kSentHistoryS = 0.25;
  CollisionModel collision_;
  std::unique_ptr<QpSolver> solver_;
  Breakaway breakaway_;
  int fallback_cycles_;
  double goal_xy_m_, goal_yaw_rad_;
  // The measured-depth guard's reference depth per pair: the pairs inside their margin last cycle.
  std::vector<DepthGuardRef> guard_refs_;
  // Sets out_.guard_tripped / guard_depth_m and the references; true when the guard holds this cycle.
  bool depth_guard_trips(const std::vector<DistanceRow> & rows, const State & x0, const World & world, double now);
  SlackGate gate_;
  ControllerOptions options_;
  TightnessFilter tightness_;
  SidePicker picker_;  // carries over goals like the tightness filter
  std::vector<double> probe_comfort_;
  std::vector<std::vector<double>> probe_tights_;
  RouteProbe probe_route_;            // the route probe of the choosing cycle
  std::vector<State> route_samples_;  // its base poses

  std::optional<Route> route_;
  Inputs inputs_{};  // per goal: route, goal, references, posture; per cycle: x0, last command, tightness,
                     // the progress hint
  Eigen::Vector2d goal_xy_ = Eigen::Vector2d::Zero();
  Mode mode_ = Mode::Tracking;
  bool fresh_plan_ = true;  // the next cycle starts from hold(x) instead of the previous plan
  int failures_ = 0;        // failures in a row (solver failures and noted missed deadlines)
  int failures_at_step_ = 0;  // failures_ before the last step (note_failure counts a cycle once)
  double plan_time_ = 0.0;  // time of the plan's stage 0
  double last_time_ = 0.0;  // time of the last command
  bool have_last_time_ = false;
  Control last_command_ = Control::Zero();
  bool was_holding_ = false;  // the last step held, by the gate or blocked (the arm's braking hold continues)
  bool externally_sent_ = false;  // no current measured state/plan exists for an RTI preparation
  bool external_hold_ = false;
  std::optional<std::chrono::steady_clock::time_point> cycle_start_;
  Linearized linearized_;
  std::optional<Prepared> prepared_;
  State last_x0_ = State::Zero();  // the (clamped) state the last tracking cycle started from
  double last_prep_s_ = 0.0;       // the last preparation's time (the deadline cap reserves it under the split)
  double resume_since_ = std::numeric_limits<double>::quiet_NaN();  // holding: plans pass since then
  Eigen::Matrix<double, 6, 1> arm_hold_v0_ = Eigen::Matrix<double, 6, 1>::Zero();
  double arm_hold_duration_ = kArmHoldMinS, arm_hold_t_ = 0.0;
  bool solver_ready_ = false;
  QpSolution warm_;
  bool have_warm_ = false;
  Plan nominal_;  // the plan the next QP linearizes around (the latest solved plan, held or not,
                  // advanced to now; executed by a Fallback only outside a hold)
  CycleOutput out_;
};
}  // namespace wholebody::mpc
