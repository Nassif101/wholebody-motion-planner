#pragma once
// The medium-horizon problem: the base pose (x, y, yaw) and the masked arm joints as
// trajectories in a TrajectoryBasis over the horizon, a cost and constraints evaluated at time samples, and their
// linearization around a nominal trajectory as one dense QP in the step of the free parameters (SCP).
//
// QP variables: the parameter steps of every coordinate (coordinate-major, free_parameters() each), then one slack
// s >= 0 per kind of soft row (collision in m, torque as a fraction of its limit, base speed in m/s) and one for the
// hull rows a nominal violates, each with the same L1 and quadratic weights (a slack per kind: a slack shared across
// kinds let a violated collision row pay for a reversing base); the trust region is a box on the parameter steps. Hull
// rows (the masked joints' position, velocity and acceleration, the yaw rate and the base accelerations, by the
// convex-hull property) are hard where the nominal meets them and elastic (the hull slack) on the side it violates,
// so the QP stays feasible and the step moves back inside; feasibility is judged on the exact trajectory
// (violations()).
#include <map>
#include <memory>
#include <limits>
#include <string>
#include <utility>
#include <optional>
#include <vector>

#include <Eigen/Core>

#include "wholebody/medium/bezier.hpp"
#include "wholebody/medium/dense_qp.hpp"
#include "wholebody/medium/workers.hpp"
#include "hull_footprint/robot_model.hpp"
#include "wholebody/mpc/collision.hpp"
#include "wholebody/mpc/formulation.hpp"
#include "wholebody/mpc/route.hpp"
#include "wholebody/mpc/statics.hpp"
#include "wholebody/mpc/world.hpp"

namespace wholebody::medium
{
using Joints = Eigen::Matrix<double, 6, 1>;

struct MediumWeights
{
  double progress = 10.0;      // speed along the route towards the reference speed (the MPC's progress term)
  double contour = 0.5;        // normal offset from the route (weak)
  double goal_heading = 5.0;   // final yaw towards the goal yaw, ramped in over the last kGoalHeadingM
  double goal_position = 10.0; // final position towards the goal point, ramped in over the last kProgressTaperM
  // hinge below clearance_target_m on each sample's closest obstacle row; 5-12 pass the door, beam and gate behaviour
  // tests, 20 stalled the plans in a door (each cycle deferred the passage) and 2 lost the gate's side
  double clearance = 8.0;
  double comfort = 0.05;       // |q - q_comfort|^2 over the masked joints (weak: a tight pose held over the horizon
                               // must cost less than the bounded progress pull, or no plan commits to a
                               // reconfiguration)
  // on top of comfort where the comfort pose has clearance on the route (RouteTask::comfort_scale): the arm held at it
  // in free space, the pull released ahead of a conflict (with six joints the pan drifted on approaches)
  double comfort_free = 5.0;  // at a gate beside a shelf 0.5 and 2 still switched side; 5 holds one
  double smooth_base = 1.0;    // integral of the squared acceleration of x, y and yaw
  double smooth_arm = 1.0;     // ... and of the masked joints
  double skid = 50.0;          // squared body-frame lateral velocity
  // The joints towards the kept passable posture (RouteTask::passage_pose) from lead_s before the
  // passage to its end; 0: off (the shipped value; the cost terms then carry no passage_lead)
  double passage_lead = 0.0;
  // The contour weight rises from `contour` to this over the last kProgressTaperM
  // before the goal (as goal_position's ramp), so the base arrives on the route's line; 0 (or <= contour): off
  double goal_contour = 0.0;
  // The hinge 0.5 w dt max(0, passage_clearance_m - d)^2 over the states that pass the passage ahead
  // (MediumProblem::passage_clearance: the plan's samples in it, its last posture beyond its end; d the arm and panel's
  // least distance, not the base's, dt each state's time); 0: off (the cost terms then carry none)
  double passage_clearance = 0.0;
  double slack = 1000.0;       // L1 weight of the shared slack (and of a violation in the merit)
  double slack_quadratic = 1e4;
};

struct ScpConfig
{
  int max_iter = 15;  // 10 left most seeds short of convergence (6 joints most of all)
  double trust_init = 0.5;   // box on the parameter steps (m or rad of a control point: the map is orthonormal)
  double trust_min = 1e-3;
  double trust_max = 2.0;
  double step_tol = 1e-3;    // converged when the accepted step's largest component is below this
  double merit_tol = 1e-4;   // ... or the merit changes by less than this, relative
};

// medium.yaml (every key optional with these defaults; an unknown key throws
// std::runtime_error naming it).
struct MediumConfig
{
  double rate_hz = 5.0;
  BezierSpec bezier{3, 6, 8.0, 2};  // 6 segments with 6 joints (4 rang at stops)
  // all six (most seeds converge within 15 iterations; 4 joints with 8 segments is the
  // comparison option: pan, lift, elbow, wrist_2)
  std::vector<std::string> arm_joints = {"shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
                                         "wrist_1_joint",      "wrist_2_joint",       "wrist_3_joint"};
  double collision_dt = 0.16;  // collision and cost samples (s; 0.15 beat 0.1 with 8 segments, and faster;
                               // 0.16 the nearest whole fraction of the horizon)
  double torque_dt = 0.16;     // torque rows every this (s; a multiple of collision_dt)
  double base_margin_m = 0.12;
  double arm_margin_m = 0.05;
  // The medium planner plans with arm_margin_m + this in its collision rows only (margins.plan_extra_arm; 0: none).
  // The MPC's margin (arm_margin_m) stays the speed and comfort schedules' and the plans' judgement for the MPC
  // (feasible_mpc).
  double plan_extra_arm_m = 0.0;
  // The passage ahead in the route task (schedule_speed), each seed's posture judged passable or blocked; false: off.
  bool passage_commitment = false;
  // a plan ending this far before the passage's start, or inside it, is committed to it (m, > 0)
  double commit_m = 1.0;
  // The lead term (weights.passage_lead) acts from this long before the passage, at the seeds'
  // speed there (s, > 0)
  double lead_s = 3.5;
  // At a passage after a turn of the route, of the side pose seeds
  // (the pan beyond kPanSideRad: vertical_carry, vertical_carry_right) only the one on the inside of that turn is
  // offered (MediumPlanner, passage_turn); false: off
  bool inside_side_seed = false;
  // At a passage after a turn of the route a feasible plan panned to
  // the outside of that turn is not eligible while another feasible one is (MediumPlanner, side_eligible); false: off
  bool inside_side_rule = false;
  // The compact edge-on pose, its pan to the left (the planner's seed pose "edge_on"; "edge_on_right" is its mirror,
  // mirrored_pose). edge_seed: in front of a passage the one on the inside of the route's turn is a pose seed (both on
  // a straight approach). lead_edge: the lead term (weights.passage_lead) pulls to that pose, where it passes the
  // passage, instead of to the first passable plan's posture. Both false: off.
  std::optional<Joints> edge_pose;
  bool edge_seed = false, lead_edge = false;
  // passage.tilt_seeds and passage.tilt_seed_gain_m: pose seeds with the panel rolled by
  // the forearm, in the seeds' "pose+joint:offset" form (MediumPlanner::seed_pose). In front of a passage one is
  // offered only where its room through the passage (passage_room) exceeds the comfort pose's and every other
  // offered pose's by the gain (m, >= 0), and only while the passage begins ahead of the robot. Rooms are compared,
  // not passing: at a door a named pose is expected to have the most room. Needs passage_commitment (no passage
  // is built without it). Empty: none.
  std::vector<std::string> tilt_seeds;
  double tilt_seed_gain_m = 0.02;
  // The passage clearance term's target (m)
  double passage_clearance_m = 0.10;
  // The pose seed whose plan last won passable for the passage
  // ahead is among the next cycles' seeds until that passage is behind; false: off
  bool retry_passable_seed = false;
  // The progress reference's taper towards the goal (mpc::goal_taper_speed),
  // a = goal_taper_decel_share x the envelope's deceleration for decel; linear: the default
  mpc::GoalTaper goal_taper = mpc::GoalTaper::Linear;
  double goal_taper_decel_share = 0.5;
  // The MPC's collision.contact_points for the SCP's rows and merit: hull points within contact_band_m of each pair's
  // distance get their own rows (one closest-point row mispredicts turns at parallel faces). Off: on a room entry they
  // cost about 45 % more time for no feasibility gain.
  bool contact_points = false;
  double contact_band_m = 0.02;
  double clearance_target_m = 0.25;
  double speed_fraction = 0.8;  // the route reference moves at this share of the envelope's v_max
  // The seeds' speed (paced_route) is the reference times this where the robot (its measured arm, on the route) has no
  // clearance beyond its margins, rising to 1 at clearance_target_m (from full-speed seeds the SCP rarely
  // finds the slower feasible plan in a tight place; the cost keeps the full reference).
  double tight_speed_scale = 0.5;
  MediumWeights weights;
  ScpConfig scp;
  double slack_feasible_m = 0.001;
  double homotopy_hysteresis = 0.15;
  // a plan on the other swing side than the last published one (left <-> right) must be this much cheaper than the
  // best on that side (a side switch mid-approach is a full arm swing); < 0: homotopy_hysteresis
  double side_hysteresis = -1.0;
  double solve_cap_s = 0.14;  // the planning budget; 10 ms left for the last SCP iteration's overrun (cycle p99 <= 150 ms)
  double full_multistart_period_s = 2.0;  // with seeds_per_cycle 0: every seed again after this
  // Pose seeds solved each cycle beside the incumbent, in turn (the periodic full multi-start set the cycle's
  // p99); a new route or a requested full multi-start still solves every seed. 0: the periodic full multi-start.
  int seeds_per_cycle = 1;
  double sample_ds = 0.1;
  double sample_dyaw = 0.1;
  // Also a sample at least every this much plan time (s; the MPC's trajectory index); 0 = off.
  double sample_dt = 0.0;
  // N m per joint in the model's order; infinity: none (shoulder_pan). Defaults:
  // 60 % of the URDF efforts (as medium.yaml)
  Joints torque_limits_nm = (Joints() << std::numeric_limits<double>::infinity(), 96.0, 54.0, 24.0, 18.0, 12.0).finished();
  std::vector<std::string> seeds = {"previous", "vertical_carry", "vertical_carry_right", "fold", "fold_back",
                                    "level_extension"};
  std::string qp_backend = "daqp";  // the fastest of the three here
  // The seeds of a cycle solved side by side on this many workers (1: one
  // after another, the serial loop); above 1 with qp_backend daqp only
  int parallel_seeds = 1;
  // The medium planner's own range of the shoulder pan, +- this (rad; 0: the URDF's range)
  double pan_limit_rad = 0.0;
  // The worker policy's switch and values (workers.hpp); policy false: off's behaviour
  WorkerConfig workers;
  double qp_tolerance = 1e-6;
};
MediumConfig load_medium_config(const std::string & yaml_path);

// The coordinates of a trajectory: x, y, yaw, then the masked joints (indices into the model's six).
std::vector<int> joint_indices(const std::vector<std::string> & arm_joints);

// Control points per coordinate (rows: x, y, yaw, then the masked joints in joint_indices order); the joints not
// masked stay at q_rest. Built with Trajectory::from_parameters or by the planner's seeds.
struct Trajectory
{
  Eigen::MatrixXd control_points;  // coordinates x control_points()
  Joints q_rest = Joints::Zero();
};

// What a QP row is (MediumQp::rows, index for index with qp.A's rows).
enum class RowKind { Collision, Torque, Speed, Hull };
struct RowInfo
{
  RowKind kind;
  int sample;                    // time sample index (t = sample * collision_dt); hull rows: -1
  mpc::DistanceRow collision{};  // collision rows: the pair
  int joint = -1;                // torque rows: the joint
};

// The slack variables after the parameter steps (MediumQp::parameters + slot).
enum SlackSlot { kCollisionSlack = 0, kTorqueSlack = 1, kSpeedSlack = 2, kHullSlack = 3, kSlacks = 4 };

// Wall time of one linearize() by part: the collision pass with its rows and hinge, the static
// torque rows, the cost terms (route, comfort, skid, goal, smoothness), and the base speed and hull rows with the
// assembly of A.
struct LinearizeTiming
{
  double collision_s = 0.0, torque_s = 0.0, cost_s = 0.0, assemble_s = 0.0, total_s = 0.0;
};

struct MediumQp
{
  LinearizeTiming timing;
  DenseQp qp;
  std::vector<RowInfo> rows;
  int parameters = 0;  // the parameter steps; then the kSlacks slack variables (SlackSlot)
};

// The largest violation per kind at a trajectory (0 when none).
struct Violations
{
  double collision_m = 0.0;  // margin - distance over every collision row
  // The same at the MPC's margin (arm_margin_m without plan_extra_arm_m; base rows unchanged)
  double collision_mpc_m = 0.0;
  double torque = 0.0;       // (|tau| - L) / L
  double speed_mps = 0.0;    // below 0 or above v_max along the heading
  double hull = 0.0;         // beyond a hull bound, in the bound's own unit (rad, rad/s, rad/s^2, m/s^2)
  // The violating collision row with the largest margin - distance: its
  // link's name (mpc::link_name), its obstacle, its signed distance and its time (sample * collision_dt). Empty and
  // NaN when no row violates.
  std::string deepest_link, deepest_obstacle;
  double deepest_distance = std::numeric_limits<double>::quiet_NaN();
  double deepest_t = std::numeric_limits<double>::quiet_NaN();
  double soft() const { return std::max({collision_m, torque, speed_mps}); }  // the largest soft violation
  // The merit's (and the QP model's, at dp = 0) price of these violations: slack * v + 0.5 slack_quadratic * v^2 per
  // kind.
  double penalty(double slack, double slack_quadratic) const;
};

// The route to plan along: the MPC route, the goal's arc length and yaw, and the arc length the robot is at.
// One collision pass of a trajectory (mpc::CollisionModel::rows over its samples), handed from merit() to linearize().
using CollisionRows = std::vector<mpc::DistanceRow>;

// The route stretch where the comfort pose on the route conflicts (keeps less than the MPC's margins),
// the first one from the robot on: its arc lengths (start, end, and the middle of its deepest samples).
struct Passage
{
  double s_start = 0.0, s_end = 0.0, s_narrowest = 0.0;
};

// How close a plan's arm and panel come to the obstacles while it passes a passage (+infinity with
// none within the collision activation distance), and where.
struct PassageClearance
{
  double distance_m = 0.0;
  int sample = -1;  // the plan's sample where it is closest; -1: the plan's last posture placed beyond its end
  mpc::State at = mpc::State::Zero();  // the robot there (base pose and joints)
  Eigen::Matrix<double, 1, mpc::kNx> gradient = Eigen::Matrix<double, 1, mpc::kNx>::Zero();  // d(distance)/d(state)
};

struct RouteTask
{
  const mpc::Route * route = nullptr;
  double goal_s = 0.0;
  double goal_yaw = 0.0;
  double s0 = 0.0;
  // The seeds' speed share along the route (MediumProblem::schedule_speed), every scale_ds from scale_s0; empty: 1
  // everywhere. The cost's reference speed does not use it.
  std::vector<double> speed_scale;
  // The comfort pull's share along the route (weights.comfort_free), on the same grid; empty: 0 everywhere.
  std::vector<double> comfort_scale;
  double scale_s0 = 0.0, scale_ds = 0.1;
  // Where the seeds' speed share is capped (the slow pass by a standing worker; schedule_speed
  // applies them to speed_scale). Empty: no cap.
  std::vector<SlowZone> slow;
  // the passage ahead (schedule_speed, only with MediumConfig::passage_commitment)
  std::optional<Passage> passage;
  // The passable posture kept for that passage (MediumPlanner), the lead term's target
  std::optional<Joints> passage_pose;
  // The passage clearance's target for that passage (MediumPlanner: the smaller of
  // passage.clearance_m and the best room of the comfort pose and the pose seeds over it); none: passage.clearance_m
  std::optional<double> passage_target_m;
};

class MediumProblem
{
public:
  // The robot's collision `primitives` with `collision` (pairs per sample, activation, self rows; its margins are
  // replaced by the config's base_margin_m and arm_margin_m, its contact points by contact_points and contact_band_m),
  // `statics` the torques, `q_comfort` the comfort pose.
  // Throws std::invalid_argument for an unknown arm joint name, a non-positive sample time or an activation distance
  // below clearance_target_m.
  MediumProblem(MediumConfig config, mpc::Limits limits,
                const std::vector<hull_footprint::Primitive> & primitives, mpc::CollisionConfig collision,
                std::shared_ptr<const mpc::StaticTorque> statics, Joints q_comfort);

  const MediumConfig & config() const { return config_; }
  // A collision row's margin at the MPC's (arm_margin_m for the arm and panel rows, the base row's own).
  double mpc_margin(const wholebody::mpc::DistanceRow & row) const;
  const TrajectoryBasis & basis() const { return *basis_; }
  int coordinates() const { return 3 + static_cast<int>(joints_.size()); }
  const std::vector<int> & joints() const { return joints_; }
  const Joints & comfort() const { return q_comfort_; }
  const mpc::Limits & limits() const { return limits_; }
  int samples() const { return static_cast<int>(times_.size()); }  // including t = 0
  double sample_time(int k) const { return times_[k]; }

  // A trajectory through `start` (base pose and joints) with `start_rate` (d/dt of x, y, yaw and the six joints) whose
  // free parameters `params` (coordinates x free_parameters) are its deviation, through the map, from the start state
  // continued at its rate (zero: p0 + v0 t in every coordinate).
  Trajectory from_parameters(const mpc::State & start, const Eigen::Matrix<double, 9, 1> & start_rate,
                             const Eigen::MatrixXd & params) const;
  Eigen::MatrixXd parameters(const Trajectory & t) const;
  // The trajectory from (start, start_rate) closest in least squares to recorded `states` at `times` (s from the start,
  // within the horizon; yaw unwrapped along them from the start's): a seed from recorded motion.
  Trajectory fit(const mpc::State & start, const Eigen::Matrix<double, 9, 1> & start_rate,
                 const std::vector<double> & times, const std::vector<mpc::State> & states) const;  // coordinates x free_parameters
  mpc::State state_at(const Trajectory & t, int sample) const;
  // d/dt of (x, y, yaw) at a sample, and of the six joints (zero for the joints not masked).
  Eigen::Matrix<double, 9, 1> rate_at(const Trajectory & t, int sample) const;

  // Fills task.speed_scale over the reach of a plan from task.s0: the robot with `measured`'s arm placed on the route
  // every 0.1 m (at its heading), its clearance beyond the margins over the obstacles (the smallest within 0.2 m behind
  // and 0.6 m ahead, so a plan slows before a tight passage) mapped to tight_speed_scale at none and 1 at
  // clearance_target_m - arm margin and beyond. A sample's movers are where they are when the robot reaches it at the
  // nominal speed; the passage (task.passage) is the static geometry's.
  void schedule_speed(RouteTask & task, const mpc::State & measured, const mpc::World & world, double now) const;
  // The forward speed's bounds `t` s into the plan from the start speed v0: [0, v_max], widened to what braking (decel)
  // reaches from a v0 outside it (a start reversing or too fast is not the plan's to undo at once).
  std::pair<double, double> speed_bounds(double v0, double t) const;
  // How deep the robot at `x` is inside the medium planner's margins of `box` (m): the largest margin less distance
  // over its collision rows against the box, as the medium planner's rows would have it at a plan's start; not
  // positive: clear of it.
  double margin_violation(const mpc::State & x, const mpc::ObstacleBox & box, double now) const;

  // task.speed_scale at arc length s (its nearest entry; 1 when empty).
  double speed_scale(const RouteTask & task, double s) const;
  // task.comfort_scale at arc length s (its nearest entry; 0 when empty): 1 where the comfort pose on the route has
  // clearance_target_m - arm margin beyond its margins over the next kComfortAheadM, 0 at a conflict.
  double comfort_scale(const RouteTask & task, double s) const;
  // The lead term's weight at arc length s (weights.passage_lead from lead_s before task.passage's
  // start, at the seeds' speed there, to its end; 0 without a passage, a kept posture or the weight).
  double lead_weight(const RouteTask & task, double s) const;
  // With a passage ahead or around the robot (task.passage, the robot not past its end), how close the
  // arm and panel (not the base) come to the obstacles while `t` passes it: the least over the plan's samples within
  // the passage and, beyond the plan's end, its last posture placed on the route every kPassageDs (the passable check's
  // arc lengths, at the route's pose and heading); sample, at and gradient are that state's (placed: sample -1, the
  // gradient's joint part only). The cost (weights.passage_clearance) sums the hinge over all those states, each by
  // its time; the placed states against the static geometry alone, the plan's samples against
  // its time-indexed rows. nullopt when nothing of the passage is judged.
  std::optional<PassageClearance> passage_clearance(const Trajectory & t, const RouteTask & task,
                                                    const mpc::World & world, double now) const;
  // The least distance of the arm and panel rows (not the base's) to the obstacles with the posture
  // `q` placed on the route over the passage (task.passage, from its start to its end every kPassageDs, at the route's
  // pose: as the term places a plan's last posture); +infinity with no row within the activation distance; nullopt
  // without a passage. Against the known and perceived boxes alone.
  std::optional<double> passage_room(const Joints & q, const RouteTask & task, const mpc::World & world, double now) const;

  // `rows` (optional): the collision pass of `nominal` against (world, now), as merit() hands it out; computed when
  // null.
  MediumQp linearize(const Trajectory & nominal, const RouteTask & task, const mpc::World & world, double now,
                     double trust, const CollisionRows * rows = nullptr) const;
  // The cost at `t` (route projections and collision pairs evaluated at t itself) plus Violations::penalty, as the QP
  // prices its slacks. `violations` (optional) receives the violations of the same evaluation, `rows` (optional) its
  // collision pass.
  double merit(const Trajectory & t, const RouteTask & task, const mpc::World & world, double now,
               Violations * violations = nullptr, CollisionRows * rows = nullptr) const;
  // The cost terms at `t` by name (progress, contour, goal_position, goal_heading, clearance, comfort, smooth, skid),
  // each sum_k 0.5 w r^2 (samples weighted by collision_dt) as merit() adds them.
  std::map<std::string, double> cost_terms(const Trajectory & t, const RouteTask & task, const mpc::World & world,
                                           double now) const;
  Violations violations(const Trajectory & t, const mpc::World & world, double now) const;
  // The least distance beyond the MPC's margin (mpc_margin: without the planning extra) over t's obstacle
  // rows after the start (negative inside a margin; +infinity with no obstacle within the activation distance).
  double clearance(const Trajectory & t, const mpc::World & world, double now) const;
  // Whether the arm at `q` can pass task.passage without a large reconfiguration: the base on the
  // route every kPassageDs over the passage, at each arc length the best over a small sideways and heading search;
  // blocked when at some arc length that best misses the MPC's margins on the obstacle rows by more than kBlockedDepthM
  // (0.1 m; generous: a posture mid-turn towards a passing one is not called blocked). True without a passage.
  // `from_s`: where the check starts (the plan's end; its own rows judge it up to there); NaN: the passage's start.
  // True when nothing of the passage is left beyond it. Against the known and perceived boxes alone (a
  // mover frozen where it is now made a passage it was walking through look blocked; `now` unused).
  bool passable(const Joints & q, const RouteTask & task, const mpc::World & world, double now,
                double from_s = std::numeric_limits<double>::quiet_NaN()) const;
  // Whether the base at `x` is wedged at task.passage: a base primitive
  // within the MPC's base margin + kWedgeSlackM of an obstacle and a heading more than kWedgeHeadingRad off the route's
  // at the passage's narrowest point. False without a passage. Against the static geometry alone.
  bool base_wedged(const mpc::State & x, const RouteTask & task, const mpc::World & world, double now) const;
  // The progress reference speed at arc length s: v_nom tapered towards the goal (config goal_taper: linear over the
  // last kProgressTaperM or a constant deceleration), never below the breakaway before it, 0 at it.
  double target_speed(double s, const RouteTask & task) const;
  // violations(t).soft(): the shared slack the QP needs at dp = 0.
  double max_slack(const Trajectory & t, const mpc::World & world, double now) const;
  // True when the hull rows hold at `t` (within the QP backends' 1e-6).
  bool hull_ok(const Trajectory & t) const;
  // t with the parameter step dp (the first parameters entries of a QP solution; the slack is ignored).
  Trajectory apply(const Trajectory & t, const Eigen::VectorXd & dp) const;

private:
  // The states judged for the passage clearance (passage_clearance): the plan's samples within the
  // passage (weight collision_dt, faded out over kClearanceTaperM beyond its ends) and its last posture placed on the
  // route at the passage's arc lengths beyond the plan's end (weight: the time the seeds' speed takes over the stretch
  // each stands for that the plan does not reach), each with its arm and panel rows' least distance; `judged` whether
  // any state was.
  struct ClearancePoint
  {
    int sample;  // -1: placed
    double weight_s;
    double distance_m;
    Eigen::Matrix<double, 1, mpc::kNx> gradient;
    mpc::State at;
  };
  std::vector<ClearancePoint> passage_clearance_points(const std::vector<mpc::State> & X, const CollisionRows & plan_rows,
                                                       const RouteTask & task, const mpc::World & world, double now,
                                                       bool * judged = nullptr) const;
  struct Evaluation;
  // The cost terms (with a task) and the violations of `t`, from one collision pass.
  Evaluation evaluate(const Trajectory & t, const RouteTask * task, const mpc::World & world, double now,
                      CollisionRows * rows = nullptr) const;
  double hull_violation(const Trajectory & t) const;

  MediumConfig config_;
  mpc::Limits limits_;
  mpc::CollisionModel collision_;
  std::shared_ptr<const mpc::StaticTorque> statics_;
  Joints q_comfort_;
  std::unique_ptr<TrajectoryBasis> basis_;
  std::vector<int> joints_;
  std::vector<double> times_;
  std::vector<Eigen::MatrixXd> sm_;  // per derivative 0..2: samples x free_parameters (basis rows times the map)
  std::vector<Eigen::MatrixXd> s_;   // per derivative 0..2: samples x control_points
  std::vector<Eigen::MatrixXd> hull_;  // per derivative 0..2: the hull rows (derivative control points) a bound needs
  Eigen::MatrixXd gram_;              // free_parameters x free_parameters: map^T G map
  std::vector<int> torque_samples_;
};
}  // namespace wholebody::medium
