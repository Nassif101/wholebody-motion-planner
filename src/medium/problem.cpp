#include "wholebody/medium/problem.hpp"

#include <Eigen/QR>

#include "wholebody/mpc/model.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace wholebody::medium
{
namespace
{
constexpr double kInf = std::numeric_limits<double>::infinity();
// The passage check's grid (MediumProblem::passable) and the passage's deepest samples' tolerance
// (coarse: about 225 poses for a 1.6 m passage, one collision pass of about 3 ms; the blocked postures miss by tens of
// centimetres, so a coarse grid does not blur the class)
constexpr double kPassageDs = 0.2, kPassageLateralM = 0.1, kPassageLateralStepM = 0.05, kPassageYawRad = 0.15,
                 kPassageYawStepRad = 0.075, kPassageDeepestTolM = 0.001;
// A posture is blocked when at some arc length of the passage even its best offset misses the MPC's margins by more
// than this: it needs a large reconfiguration to pass. The check judges the posture a plan is at where it ends, which
// may be mid-turn; measured on raised gaps between two braces (0.54 and 0.42 m, the planner's solutions and runs on the
// test bed): the edge-on postures miss by 0.02-0.07 m, level_extension by 0.115-0.17 m, the face-on and folded ones by
// 0.2-0.7 m.
constexpr double kBlockedDepthM = 0.10;
// The passage clearance's plan samples fade in and out over this beyond the passage's ends (a sample
// stepping into the passage adds its share continuously, as the placed posture's stretches give theirs up)
constexpr double kClearanceTaperM = 0.2;
// A wedged base (MediumProblem::base_wedged): within the MPC's base margin + this of an obstacle
// and further than this off the route's heading at the passage (the door wedges: 0.8-1.0 rad; passing runs enter
// within about 0.1 rad of the door axis; the gap's passing bases are yawed 0.07-0.17 rad)
constexpr double kWedgeSlackM = 0.01, kWedgeHeadingRad = 0.3;
constexpr double kRegularization = 1e-6;  // on the parameter block of H: strictly positive definite (DAQP)
constexpr double kFixedRowGradient = 1e-12;
constexpr double kHullTolerance = 1e-6;   // the QP backends' accuracy on an active bound
using Clock = std::chrono::steady_clock;
double since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

double wrap(double a) { return std::atan2(std::sin(a), std::cos(a)); }

// A row of the cost or of a constraint over the QP variables.
using Row = Eigen::RowVectorXd;

// 0.5 w (r0 + J dp)^2 into H and g.
void add_residual(Eigen::MatrixXd & H, Eigen::VectorXd & g, double w, double r0, const Row & J)
{
  H.noalias() += w * J.transpose() * J;
  g.noalias() += w * r0 * J.transpose();
}

bool is_obstacle_row(const mpc::DistanceRow & row)
{
  return row.obstacle != "floor" && row.obstacle.rfind("self/", 0) != 0;
}

// The route's unit tangent at s: the chord over +-kTangentChordM, as the MPC's (it turns continuously through corners).
Eigen::Vector2d tangent(const mpc::Route & route, double s)
{
  const Eigen::Vector2d chord = route.at(s + mpc::kTangentChordM) - route.at(s - mpc::kTangentChordM);
  if (chord.norm() > 1e-9) return chord.normalized();
  const double h = route.heading_at(s);
  return {std::cos(h), std::sin(h)};
}

// The goal heading's weight factor: 0 farther than kGoalHeadingM from the goal, rising linearly to 1 at it.
double goal_closeness(double goal_s, double s) { return std::clamp(1.0 - (goal_s - s) / mpc::kGoalHeadingM, 0.0, 1.0); }
// The goal position's: the same over the progress taper (kProgressTaperM).
double goal_approach(double goal_s, double s) { return std::clamp(1.0 - (goal_s - s) / mpc::kProgressTaperM, 0.0, 1.0); }
// The contour weight at arc length s (weights.goal_contour ramped in as the goal position)
double contour_weight(const MediumWeights & w, double goal_s, double s)
{
  return w.goal_contour > w.contour ? w.contour + (w.goal_contour - w.contour) * goal_approach(goal_s, s) : w.contour;
}
}  // namespace

double Violations::penalty(double slack, double slack_quadratic) const
{
  double total = 0.0;
  for (const double v : {collision_m, torque, speed_mps, hull}) total += slack * v + 0.5 * slack_quadratic * v * v;
  return total;
}

struct MediumProblem::Evaluation
{
  std::map<std::string, double> terms{{"progress", 0.0}, {"contour", 0.0}, {"goal_position", 0.0}, {"goal_heading", 0.0},
                                      {"clearance", 0.0},
                                      {"comfort", 0.0}, {"smooth", 0.0}, {"skid", 0.0}};
  Violations violations;
};

std::vector<int> joint_indices(const std::vector<std::string> & arm_joints)
{
  std::vector<int> out;
  for (const auto & name : arm_joints) {
    const auto it = std::find(mpc::kArmJoints.begin(), mpc::kArmJoints.end(), name);
    if (it == mpc::kArmJoints.end()) throw std::invalid_argument("MediumProblem: unknown arm joint " + name);
    const int j = static_cast<int>(it - mpc::kArmJoints.begin());
    if (std::find(out.begin(), out.end(), j) != out.end())
      throw std::invalid_argument("MediumProblem: arm joint " + name + " listed twice");
    out.push_back(j);
  }
  return out;
}

double MediumProblem::mpc_margin(const mpc::DistanceRow & row) const
{
  return row.base ? row.margin : config_.arm_margin_m;  // at the MPC's margins
}

MediumProblem::MediumProblem(MediumConfig config, mpc::Limits limits,
                             const std::vector<hull_footprint::Primitive> & primitives,
                             mpc::CollisionConfig collision, std::shared_ptr<const mpc::StaticTorque> statics,
                             Joints q_comfort)
: config_(std::move(config)),
  limits_([&] {
    // The medium planner's own range of the shoulder pan (pan_limit_rad > 0), within the URDF's
    if (config_.pan_limit_rad > 0.0) {
      limits.q_min(0) = std::max(limits.q_min(0), -config_.pan_limit_rad);
      limits.q_max(0) = std::min(limits.q_max(0), config_.pan_limit_rad);
    }
    return std::move(limits);
  }()),
  collision_([&] {
    collision.margin_m = config_.arm_margin_m + config_.plan_extra_arm_m;  // the planning margin
    collision.base_margin_m = config_.base_margin_m;
    collision.contact_points = config_.contact_points;
    collision.contact_band_m = config_.contact_band_m;
    if (collision.activation_m < config_.clearance_target_m)
      throw std::invalid_argument("MediumProblem: the collision activation distance is below clearance_target_m");
    return mpc::CollisionModel(primitives, collision);
  }()),
  statics_(std::move(statics)),
  q_comfort_(q_comfort),
  basis_(std::make_unique<PiecewiseBezier>(config_.bezier)),
  joints_(joint_indices(config_.arm_joints))
{
  if (!(config_.collision_dt > 0.0) || !(config_.torque_dt > 0.0))
    throw std::invalid_argument("MediumProblem: sample times must be positive");
  if (!statics_) throw std::invalid_argument("MediumProblem: no static torque model");
  const double T = basis_->horizon_s();
  const int K = static_cast<int>(std::round(T / config_.collision_dt));
  for (int k = 0; k <= K; ++k) times_.push_back(std::min(T, k * config_.collision_dt));
  const int n = basis_->control_points();
  for (int r = 0; r <= 2; ++r) {
    Eigen::MatrixXd S(samples(), n);
    for (int k = 0; k < samples(); ++k) S.row(k) = basis_->basis(times_[k], r);
    s_.push_back(S);
    sm_.push_back(S * basis_->map());
    const Eigen::MatrixXd D = basis_->derivative_control_points(r);
    const auto rows = basis_->hull_rows(r);
    Eigen::MatrixXd hull(rows.size(), n);
    for (size_t i = 0; i < rows.size(); ++i) hull.row(i) = D.row(rows[i]);
    hull_.push_back(hull);
  }
  gram_ = basis_->map().transpose() * basis_->acceleration_gram() * basis_->map();
  const int stride = std::max(1, static_cast<int>(std::round(config_.torque_dt / config_.collision_dt)));
  for (int k = stride; k < samples(); k += stride) torque_samples_.push_back(k);
  if (torque_samples_.empty() || torque_samples_.back() != samples() - 1) torque_samples_.push_back(samples() - 1);
}

Trajectory MediumProblem::from_parameters(const mpc::State & start, const Eigen::Matrix<double, 9, 1> & start_rate,
                                          const Eigen::MatrixXd & params) const
{
  Trajectory t;
  t.q_rest = start.tail<6>();
  t.control_points.resize(coordinates(), basis_->control_points());
  for (int c = 0; c < coordinates(); ++c) {
    const int i = c < 3 ? c : 3 + joints_[c - 3];
    t.control_points.row(c) = (basis_->map() * params.row(c).transpose() + basis_->linear(start(i), start_rate(i))).transpose();
  }
  return t;
}

Eigen::MatrixXd MediumProblem::parameters(const Trajectory & t) const
{
  // The deviation from the trajectory's own start line lies in the map's range (orthonormal columns): map^T recovers
  // it.
  Eigen::MatrixXd out(coordinates(), basis_->free_parameters());
  const Eigen::RowVectorXd b0 = basis_->basis(0.0, 0), b1 = basis_->basis(0.0, 1);
  for (int c = 0; c < coordinates(); ++c) {
    const Eigen::VectorXd cp = t.control_points.row(c).transpose();
    out.row(c) = (basis_->map().transpose() * (cp - basis_->linear(b0.dot(cp), b1.dot(cp)))).transpose();
  }
  return out;
}

Trajectory MediumProblem::fit(const mpc::State & start, const Eigen::Matrix<double, 9, 1> & start_rate,
                               const std::vector<double> & times, const std::vector<mpc::State> & states) const
{
  if (times.size() != states.size() || times.empty()) throw std::invalid_argument("MediumProblem::fit: no samples");
  const int nf = basis_->free_parameters(), n = static_cast<int>(times.size());
  Eigen::MatrixXd A(n, nf);
  for (int j = 0; j < n; ++j) A.row(j) = basis_->basis(times[static_cast<size_t>(j)], 0) * basis_->map();
  const auto solver = A.colPivHouseholderQr();
  Eigen::MatrixXd params(coordinates(), nf);
  for (int c = 0; c < coordinates(); ++c) {
    const int i = c < 3 ? c : 3 + joints_[c - 3];
    const Eigen::VectorXd line = basis_->linear(start(i), start_rate(i));
    Eigen::VectorXd b(n);
    double previous = start(i);
    for (int j = 0; j < n; ++j) {
      double v = states[static_cast<size_t>(j)](i);
      if (i == 2) v = previous + std::remainder(v - previous, 2.0 * M_PI);  // unwrap the yaw along the samples
      previous = v;
      b(j) = v - basis_->basis(times[static_cast<size_t>(j)], 0).dot(line);
    }
    params.row(c) = solver.solve(b).transpose();
  }
  return from_parameters(start, start_rate, params);
}

mpc::State MediumProblem::state_at(const Trajectory & t, int sample) const
{
  mpc::State x;
  x.tail<6>() = t.q_rest;
  const Eigen::VectorXd values = t.control_points * s_[0].row(sample).transpose();
  x.head<3>() = values.head<3>();
  for (size_t m = 0; m < joints_.size(); ++m) x(3 + joints_[m]) = values(3 + static_cast<int>(m));
  return x;
}

Eigen::Matrix<double, 9, 1> MediumProblem::rate_at(const Trajectory & t, int sample) const
{
  Eigen::Matrix<double, 9, 1> r = Eigen::Matrix<double, 9, 1>::Zero();
  const Eigen::VectorXd values = t.control_points * s_[1].row(sample).transpose();
  r.head<3>() = values.head<3>();
  for (size_t m = 0; m < joints_.size(); ++m) r(3 + joints_[m]) = values(3 + static_cast<int>(m));
  return r;
}

Trajectory MediumProblem::apply(const Trajectory & t, const Eigen::VectorXd & dp) const
{
  const int nf = basis_->free_parameters();
  if (dp.size() < coordinates() * nf) throw std::invalid_argument("MediumProblem::apply: step too short");
  Trajectory out = t;
  for (int c = 0; c < coordinates(); ++c)
    out.control_points.row(c) += (basis_->map() * dp.segment(c * nf, nf)).transpose();
  return out;
}

double MediumProblem::target_speed(double s, const RouteTask & task) const
{
  // The full reference, whatever the speed schedule (which shapes the seeds only: a lower reference in tight places
  // made waiting in front of them cheap, and the plans stalled before a beam or a gate instead of reconfiguring).
  if (s >= task.goal_s) return 0.0;
  const double v_nom = config_.speed_fraction * limits_.v_max;
  // Linear (the default) or a constant deceleration towards the goal
  return mpc::goal_taper_speed(config_.goal_taper, v_nom, task.goal_s - s, config_.goal_taper_decel_share * limits_.decel,
                               limits_.breakaway.linear_mps);
}

void MediumProblem::schedule_speed(RouteTask & task, const mpc::State & measured, const mpc::World & world,
                                   double now) const
{
  if (task.route == nullptr) throw std::invalid_argument("MediumProblem::schedule_speed: no route");
  constexpr double kDs = 0.1, kBehindM = 0.2, kAheadM = 0.6;
  const double length = task.route->length();
  const double s_end = std::min(length, task.s0 + config_.speed_fraction * limits_.v_max * basis_->horizon_s());
  // A sample's movers where they are when the robot reaches it at the
  // nominal speed; the samples behind the start, now.
  const double v_nom = std::max(config_.speed_fraction * limits_.v_max, 1e-3);
  const auto arrival = [&](double s) { return std::max(0.0, s - task.s0) / v_nom; };
  // the robot on the route from kBehindM behind the start to kAheadM beyond the reach
  std::vector<double> at, times;
  std::vector<mpc::State> X;
  for (double s = task.s0 - kBehindM; s <= s_end + kAheadM + 1e-9; s += kDs) {
    const double sc = std::clamp(s, 0.0, length);
    mpc::State x = measured;
    x.head<2>() = task.route->at(sc);
    x(2) = task.route->heading_at(sc);
    at.push_back(s);
    times.push_back(arrival(s));
    X.push_back(x);
  }
  std::vector<double> free(X.size(), kInf);
  for (const auto & row : collision_.rows_at(X, times, now, world, nullptr))
    if (is_obstacle_row(row)) free[row.stage] = std::min(free[row.stage], row.distance - mpc_margin(row));
  const double full = config_.clearance_target_m - config_.arm_margin_m;
  task.scale_s0 = task.s0;
  task.scale_ds = kDs;
  task.speed_scale.clear();
  for (double s = task.s0; s <= s_end + 1e-9; s += kDs) {
    double tightest = kInf;
    for (size_t i = 0; i < at.size(); ++i)
      if (at[i] >= s - kBehindM - 1e-9 && at[i] <= s + kAheadM + 1e-9) tightest = std::min(tightest, free[i]);
    const double share = std::clamp(tightest / full, 0.0, 1.0);
    double scale = config_.tight_speed_scale + (1.0 - config_.tight_speed_scale) * share;
    if (!task.slow.empty()) {  // the slow pass by a standing worker
      const Eigen::Vector2d at_s = task.route->at(std::clamp(s, 0.0, length));
      for (const SlowZone & zone : task.slow)
        if (((at_s - zone.center).cwiseAbs() - zone.half).maxCoeff() <= 0.0) scale = std::min(scale, zone.scale);
    }
    task.speed_scale.push_back(scale);
  }
  // The comfort pull (weights.comfort_free): the comfort pose on the route from the start to kComfortAheadM beyond the
  // reach; released (0) where it conflicts within kComfortAheadM ahead, so a swing or a lowering there stays cheap.
  constexpr double kComfortAheadM = 1.5;
  std::vector<double> at_c, times_c;
  std::vector<mpc::State> Xc;
  for (double s = task.s0 - kBehindM; s <= s_end + kComfortAheadM + 1e-9; s += kDs) {
    const double sc = std::clamp(s, 0.0, length);
    mpc::State x = measured;
    x.head<2>() = task.route->at(sc);
    x(2) = task.route->heading_at(sc);
    x.tail<6>() = q_comfort_;
    at_c.push_back(s);
    times_c.push_back(arrival(s));
    Xc.push_back(x);
  }
  std::vector<double> free_c(Xc.size(), kInf);
  for (const auto & row : collision_.rows_at(Xc, times_c, now, world, nullptr))
    if (is_obstacle_row(row)) free_c[row.stage] = std::min(free_c[row.stage], row.distance - mpc_margin(row));
  task.comfort_scale.clear();
  for (double s = task.s0; s <= s_end + 1e-9; s += kDs) {
    double tightest = kInf;
    for (size_t i = 0; i < at_c.size(); ++i)
      if (at_c[i] >= s - kBehindM - 1e-9 && at_c[i] <= s + kComfortAheadM + 1e-9) tightest = std::min(tightest, free_c[i]);
    task.comfort_scale.push_back(std::clamp(tightest / full, 0.0, 1.0));
  }
  // The passage, the first stretch of comfort-pose samples below the MPC's margins from the robot on (not
  // the samples behind it: a passage whose end is behind the robot is gone)
  task.passage.reset();
  if (!config_.passage_commitment) return;
  // The passage is the static geometry's; with movers in the world the comfort samples are
  // judged again against the known and perceived boxes alone
  std::vector<double> fixed_c = free_c;
  if (!world.movers_at(0.0, now).empty()) {
    fixed_c.assign(Xc.size(), kInf);
    for (const auto & row : collision_.static_rows(Xc, world, nullptr))
      if (is_obstacle_row(row)) fixed_c[row.stage] = std::min(fixed_c[row.stage], row.distance - mpc_margin(row));
  }
  size_t first = 0;
  while (first < at_c.size() && (at_c[first] < task.s0 - 1e-9 || !(fixed_c[first] < 0.0))) ++first;
  if (first == at_c.size()) return;
  size_t last = first;
  while (last + 1 < at_c.size() && fixed_c[last + 1] < 0.0) ++last;
  double deepest = kInf;
  for (size_t i = first; i <= last; ++i) deepest = std::min(deepest, fixed_c[i]);
  // the middle of the deepest samples (a penetration depth saturates over a run of them)
  size_t lo = last, hi = first;
  for (size_t i = first; i <= last; ++i)
    if (fixed_c[i] <= deepest + kPassageDeepestTolM) lo = std::min(lo, i), hi = std::max(hi, i);
  auto clamped = [&](double s) { return std::clamp(s, 0.0, length); };
  task.passage = Passage{clamped(at_c[first]), clamped(at_c[last]), clamped(0.5 * (at_c[lo] + at_c[hi]))};
}

std::pair<double, double> MediumProblem::speed_bounds(double v0, double t) const
{
  return {std::min(0.0, v0 + limits_.decel * t), std::max(limits_.v_max, v0 - limits_.decel * t)};
}

double MediumProblem::lead_weight(const RouteTask & task, double s) const
{
  const double w = config_.weights.passage_lead;
  if (!(w > 0.0) || !task.passage || !task.passage_pose) return 0.0;
  const double lead_m =
    config_.lead_s * config_.speed_fraction * limits_.v_max * speed_scale(task, task.passage->s_start);
  return s >= task.passage->s_start - lead_m && s <= task.passage->s_end ? w : 0.0;
}

double MediumProblem::comfort_scale(const RouteTask & task, double s) const
{
  if (task.comfort_scale.empty()) return 0.0;
  const long i = std::lround((s - task.scale_s0) / task.scale_ds);
  return task.comfort_scale[static_cast<size_t>(std::clamp<long>(i, 0, static_cast<long>(task.comfort_scale.size()) - 1))];
}

double MediumProblem::margin_violation(const mpc::State & x, const mpc::ObstacleBox & box, double now) const
{
  const mpc::World world = mpc::World().with_extra_movers({box}, now);
  double worst = -kInf;
  for (const auto & row : collision_.rows_at({x}, {0.0}, now, world, nullptr))
    if (!row.midstage && row.obstacle == box.name) worst = std::max(worst, row.margin - row.distance);
  return worst;
}

double MediumProblem::speed_scale(const RouteTask & task, double s) const
{
  if (task.speed_scale.empty()) return 1.0;
  const long i = std::lround((s - task.scale_s0) / task.scale_ds);
  return task.speed_scale[static_cast<size_t>(std::clamp<long>(i, 0, static_cast<long>(task.speed_scale.size()) - 1))];
}

std::optional<PassageClearance> MediumProblem::passage_clearance(const Trajectory & t, const RouteTask & task,
                                                                 const mpc::World & world, double now) const
{
  std::vector<mpc::State> X(samples());
  for (int k = 0; k < samples(); ++k) X[k] = state_at(t, k);
  bool judged = false;
  const auto points =
    passage_clearance_points(X, collision_.rows(X, config_.collision_dt, now, world, nullptr), task, world, now, &judged);
  if (!judged) return std::nullopt;
  PassageClearance out;
  out.distance_m = kInf;
  for (const auto & p : points)
    if (p.distance_m < out.distance_m) out = PassageClearance{p.distance_m, p.sample, p.at, p.gradient};
  return out;
}

std::optional<double> MediumProblem::passage_room(const Joints & q, const RouteTask & task, const mpc::World & world,
                                                  double /*now: the static geometry*/) const
{
  if (!task.passage || task.route == nullptr) return std::nullopt;
  const Passage & p = *task.passage;
  const int ns = std::max(1, static_cast<int>(std::ceil((p.s_end - p.s_start) / kPassageDs - 1e-9))) + 1;
  std::vector<mpc::State> placed;
  placed.reserve(static_cast<size_t>(ns));
  for (int i = 0; i < ns; ++i) {
    const double s = std::min(p.s_end, p.s_start + i * kPassageDs);
    mpc::State x = mpc::State::Zero();
    x.head<2>() = task.route->at(s);
    x(2) = task.route->heading_at(s);
    x.tail<6>() = q;
    placed.push_back(x);
  }
  double room = kInf;
  for (const auto & row : collision_.static_rows(placed, world, nullptr))  // static geometry
    if (!row.midstage && !row.base && is_obstacle_row(row)) room = std::min(room, row.distance);
  return room;
}

std::vector<MediumProblem::ClearancePoint> MediumProblem::passage_clearance_points(
  const std::vector<mpc::State> & X, const CollisionRows & plan_rows, const RouteTask & task, const mpc::World & world,
  double /*now: its placed part is the static geometry's*/, bool * judged) const
{
  std::vector<ClearancePoint> out;
  if (judged != nullptr) *judged = false;
  if (!task.passage || task.route == nullptr || task.s0 > task.passage->s_end) return out;
  const Passage & p = *task.passage;
  const int K = static_cast<int>(X.size());
  // the plan's samples along the route, as the cost projects them: each weighted by its time, the full share within
  // the passage, fading to none over kClearanceTaperM beyond its ends
  const double window = std::max(1.0, 3.0 * limits_.v_max * config_.collision_dt);
  std::vector<double> share(K, 0.0);
  double s_hint = task.s0, s_last = task.s0;
  bool any = false;
  for (int k = 1; k < K; ++k) {
    s_hint = s_last = task.route->project(X[k].head<2>(), s_hint, window).s;
    share[k] = std::clamp((s_last - (p.s_start - kClearanceTaperM)) / kClearanceTaperM, 0.0, 1.0) *
               std::clamp((p.s_end + kClearanceTaperM - s_last) / kClearanceTaperM, 0.0, 1.0);
    any = any || share[k] > 0.0;
  }
  // the rest of the passage, beyond the plan's end: its last posture placed on the route at the passable check's arc
  // lengths (every kPassageDs from the passage's start, at the route's pose: an offset search per point would cost ~25x
  // the rows), each standing for its stretch of the passage, weighted by the time the seeds' speed takes over the part
  // of that stretch the plan does not reach (so a stretch gives its share up continuously as the plan reaches into it)
  std::vector<mpc::State> placed;
  std::vector<double> placed_weight;
  const double reached = std::max(p.s_start, s_last);
  const int ns = std::max(1, static_cast<int>(std::ceil((p.s_end - p.s_start) / kPassageDs - 1e-9))) + 1;
  for (int i = 0; i < ns && reached < p.s_end; ++i) {
    const double s = std::min(p.s_end, p.s_start + i * kPassageDs);
    const double lo = std::max({p.s_start, s - 0.5 * kPassageDs, reached}), hi = std::min(p.s_end, s + 0.5 * kPassageDs);
    if (hi <= lo) continue;
    mpc::State x = mpc::State::Zero();
    x.head<2>() = task.route->at(s);
    x(2) = task.route->heading_at(s);
    x.tail<6>() = X[K - 1].tail<6>();
    placed.push_back(x);
    const double speed = config_.speed_fraction * limits_.v_max * speed_scale(task, s);
    placed_weight.push_back((hi - lo) / std::max(speed, 1e-3));
  }
  if (!any && placed.empty()) return out;
  if (judged != nullptr) *judged = true;
  // per state, its arm and panel rows' least distance to the obstacles (not the base's)
  auto least = [](const CollisionRows & rows, int n, std::vector<const mpc::DistanceRow *> & best) {
    best.assign(n, nullptr);
    for (const auto & row : rows)
      if (row.stage >= 0 && row.stage < n && !row.midstage && !row.base && is_obstacle_row(row) &&
          (!best[row.stage] || row.distance < best[row.stage]->distance))
        best[row.stage] = &row;
  };
  std::vector<const mpc::DistanceRow *> best;
  least(plan_rows, K, best);
  for (int k = 1; k < K; ++k)
    if (share[k] > 0.0 && best[k])
      out.push_back({k, config_.collision_dt * share[k], best[k]->distance, best[k]->gradient, X[k]});
  if (!placed.empty()) {
    const CollisionRows rows = collision_.static_rows(placed, world, nullptr);  // static geometry alone
    least(rows, static_cast<int>(placed.size()), best);
    for (size_t i = 0; i < placed.size(); ++i) {
      if (!best[i]) continue;
      Eigen::Matrix<double, 1, mpc::kNx> g = best[i]->gradient;
      g.head<3>().setZero();  // the base pose is the route's, not the plan's: only the joints answer
      out.push_back({-1, placed_weight[i], best[i]->distance, g, placed[i]});
    }
  }
  return out;
}

MediumQp MediumProblem::linearize(const Trajectory & nominal, const RouteTask & task, const mpc::World & world,
                                  double now, double trust, const CollisionRows * rows_in) const
{
  if (task.route == nullptr) throw std::invalid_argument("MediumProblem::linearize: no route");
  const auto t_start = Clock::now();
  const int nf = basis_->free_parameters(), C = coordinates(), np = C * nf, n = np + kSlacks, K = samples();
  const int collision_slack = np + kCollisionSlack, torque_slack = np + kTorqueSlack, speed_slack = np + kSpeedSlack,
            hull_slack = np + kHullSlack;
  const auto & w = config_.weights;
  const double dt = config_.collision_dt;
  MediumQp out;
  out.parameters = np;
  DenseQp & qp = out.qp;
  qp.H = Eigen::MatrixXd::Zero(n, n);
  qp.g = Eigen::VectorXd::Zero(n);

  std::vector<mpc::State> X(K);
  std::vector<Eigen::Matrix<double, 9, 1>> V(K);
  for (int k = 0; k < K; ++k) {
    X[k] = state_at(nominal, k);
    V[k] = rate_at(nominal, k);
  }
  // The QP row of coordinate c's r-th derivative at sample k.
  auto J = [&](int c, int r, int k) {
    Row row = Row::Zero(n);
    row.segment(c * nf, nf) = sm_[r].row(k);
    return row;
  };
  // The QP row of d(value)/d(state) . grad at sample k (state index -> coordinate; joints not planned are fixed).
  auto through_state = [&](const Eigen::Matrix<double, 1, mpc::kNx> & grad, int k) {
    Row row = Row::Zero(n);
    for (int i = 0; i < 3; ++i)
      if (grad(i) != 0.0) row.segment(i * nf, nf) += grad(i) * sm_[0].row(k);
    for (size_t m = 0; m < joints_.size(); ++m) {
      const double gi = grad(3 + joints_[m]);
      if (gi != 0.0) row.segment((3 + static_cast<int>(m)) * nf, nf) += gi * sm_[0].row(k);
    }
    return row;
  };

  // ---- cost ----
  auto t_part = Clock::now();
  const double window = std::max(1.0, 3.0 * limits_.v_max * dt);
  double s_hint = task.s0;
  for (int k = 1; k < K; ++k) {
    const Eigen::Vector2d p = X[k].head<2>();
    const auto proj = task.route->project(p, s_hint, window);
    s_hint = proj.s;
    const Eigen::Vector2d tan = tangent(*task.route, proj.s);
    const Eigen::Vector2d nrm(-tan.y(), tan.x());
    // progress: the speed along the route towards the reference speed (a bounded pull)
    add_residual(qp.H, qp.g, w.progress * dt, tan.dot(V[k].head<2>()) - target_speed(proj.s, task),
                 tan.x() * J(0, 1, k) + tan.y() * J(1, 1, k));
    // contour: normal offset at the projection
    add_residual(qp.H, qp.g, w.contour * dt, nrm.dot(p - proj.point), nrm.x() * J(0, 0, k) + nrm.y() * J(1, 0, k));
    // The line-up: the ramp's extra contour weight as its own residual, only when it is on
    // (off, it adds no arithmetic)
    if (w.goal_contour > w.contour)
      if (const double extra = contour_weight(w, task.goal_s, proj.s) - w.contour; extra > 0.0)
        add_residual(qp.H, qp.g, extra * dt, nrm.dot(p - proj.point), nrm.x() * J(0, 0, k) + nrm.y() * J(1, 0, k));
    // comfort
    for (size_t m = 0; m < joints_.size(); ++m)
      add_residual(qp.H, qp.g, (w.comfort + w.comfort_free * comfort_scale(task, proj.s)) * dt,
                   X[k](3 + joints_[m]) - q_comfort_(joints_[m]),
                   J(3 + static_cast<int>(m), 0, k));
    // The lead term, towards the kept passable posture ahead of the passage
    if (const double lw = lead_weight(task, proj.s); lw > 0.0)
      for (size_t m = 0; m < joints_.size(); ++m)
        add_residual(qp.H, qp.g, lw * dt, X[k](3 + joints_[m]) - (*task.passage_pose)(joints_[m]),
                     J(3 + static_cast<int>(m), 0, k));
    // skid: body-frame lateral velocity
    const double c = std::cos(X[k](2)), s = std::sin(X[k](2));
    add_residual(qp.H, qp.g, w.skid * dt, -s * V[k](0) + c * V[k](1),
                 -s * J(0, 1, k) + c * J(1, 1, k) + (-c * V[k](0) - s * V[k](1)) * J(2, 0, k));
  }
  // goal heading, ramped in over the last kGoalHeadingM before the goal
  {
    const auto proj = task.route->project(X[K - 1].head<2>(), s_hint, window);
    const double closeness = goal_closeness(task.goal_s, proj.s);
    if (closeness > 0.0)
      add_residual(qp.H, qp.g, w.goal_heading * closeness, wrap(X[K - 1](2) - task.goal_yaw), J(2, 0, K - 1));
    const double approach = goal_approach(task.goal_s, proj.s);
    if (approach > 0.0) {
      const Eigen::Vector2d d = X[K - 1].head<2>() - task.route->at(task.goal_s);
      add_residual(qp.H, qp.g, w.goal_position * approach, d.x(), J(0, 0, K - 1));
      add_residual(qp.H, qp.g, w.goal_position * approach, d.y(), J(1, 0, K - 1));
    }
  }
  // smoothness: 0.5 w c^T G c per coordinate, in the parameters
  for (int c = 0; c < C; ++c) {
    const double wc = c < 3 ? w.smooth_base : w.smooth_arm;
    qp.H.block(c * nf, c * nf, nf, nf) += wc * gram_;
    qp.g.segment(c * nf, nf) += wc * basis_->map().transpose() * basis_->acceleration_gram() *
                                nominal.control_points.row(c).transpose();
  }

  out.timing.cost_s = since(t_part);
  t_part = Clock::now();
  // ---- rows ----
  std::vector<Row> rows;
  std::vector<double> lo, hi;
  auto push = [&](const Row & row, double l, double u, RowInfo info) {
    rows.push_back(row);
    lo.push_back(l);
    hi.push_back(u);
    out.rows.push_back(info);
  };
  // collision (soft, metres) and the clearance hinge on each sample's closest obstacle row (a hinge on every row would
  // price a legal tight passage, under a beam or through a door, per pair and stall the plan in front of it)
  CollisionRows computed;
  if (rows_in == nullptr) computed = collision_.rows(X, dt, now, world, nullptr);  // no stats: no dropped count
  const CollisionRows & collision_rows = rows_in != nullptr ? *rows_in : computed;
  std::vector<const mpc::DistanceRow *> closest(K, nullptr);
  for (const auto & row : collision_rows) {
    if (row.stage <= 0 || row.stage >= K) continue;
    if (is_obstacle_row(row) && (!closest[row.stage] || row.distance < closest[row.stage]->distance))
      closest[row.stage] = &row;
    Row grad = through_state(row.gradient, row.stage);
    grad(collision_slack) = 1.0;  // margin - d <= J dp + s
    push(grad, row.margin - row.distance, kInf, RowInfo{RowKind::Collision, row.stage, row, -1});
  }
  for (int k = 1; k < K; ++k)
    if (closest[k] && closest[k]->distance < config_.clearance_target_m)
      add_residual(qp.H, qp.g, w.clearance * dt, config_.clearance_target_m - closest[k]->distance,
                   -through_state(closest[k]->gradient, k));
  // The passage clearance, only when it is on (off, it adds no arithmetic)
  if (w.passage_clearance > 0.0) {
    const double target = task.passage_target_m.value_or(config_.passage_clearance_m);  // the passage target
    for (const auto & pt : passage_clearance_points(X, collision_rows, task, world, now))
      if (pt.distance_m < target)
        add_residual(qp.H, qp.g, w.passage_clearance * pt.weight_s, target - pt.distance_m,
                     -through_state(pt.gradient, pt.sample >= 0 ? pt.sample : K - 1));
  }
  out.timing.collision_s = since(t_part);
  t_part = Clock::now();
  // static torque (soft, as a fraction of the limit): |tau_j| / L_j <= 1
  for (const int k : torque_samples_) {
    const Joints q = X[k].tail<6>();
    const Joints tau = statics_->torque(q);
    const Eigen::Matrix<double, 6, 6> Jt = statics_->jacobian(q);
    for (int j = 0; j < 6; ++j) {
      const double L = config_.torque_limits_nm(j);
      if (!std::isfinite(L)) continue;
      Eigen::Matrix<double, 1, mpc::kNx> grad = Eigen::Matrix<double, 1, mpc::kNx>::Zero();
      grad.tail<6>() = Jt.row(j) / L;
      Row row = through_state(grad, k);
      if (row.head(np).norm() < kFixedRowGradient && std::abs(tau(j)) <= L) continue;  // nothing to bound
      Row up = row, down = row;
      up(torque_slack) = -1.0;
      down(torque_slack) = 1.0;
      push(up, -kInf, 1.0 - tau(j) / L, RowInfo{RowKind::Torque, k, {}, j});
      push(down, -1.0 - tau(j) / L, kInf, RowInfo{RowKind::Torque, k, {}, j});
    }
  }
  out.timing.torque_s = since(t_part);
  t_part = Clock::now();
  // forward-only base speed (soft, m/s): 0 <= v <= v_max, from the start speed within braking (speed_bounds)
  const double v_start = std::cos(X[0](2)) * V[0](0) + std::sin(X[0](2)) * V[0](1);
  for (int k = 1; k < K; ++k) {
    const double c = std::cos(X[k](2)), s = std::sin(X[k](2));
    const double v = c * V[k](0) + s * V[k](1);
    const auto [v_lo, v_hi] = speed_bounds(v_start, sample_time(k));
    Row row = c * J(0, 1, k) + s * J(1, 1, k) + (-s * V[k](0) + c * V[k](1)) * J(2, 0, k);
    Row up = row, down = row;
    up(speed_slack) = -1.0;
    down(speed_slack) = 1.0;
    push(down, v_lo - v, kInf, RowInfo{RowKind::Speed, k, {}, -1});
    push(up, -kInf, v_hi - v, RowInfo{RowKind::Speed, k, {}, -1});
  }
  // hull rows: hard where the nominal meets the bound, elastic (the hull slack) on a violated side
  auto hull = [&](int c, int r, double lower, double upper) {
    const Eigen::MatrixXd & D = hull_[r];
    const Eigen::VectorXd value = D * nominal.control_points.row(c).transpose();
    const Eigen::MatrixXd DM = D * basis_->map();
    for (int i = 0; i < D.rows(); ++i) {
      Row row = Row::Zero(n);
      row.segment(c * nf, nf) = DM.row(i);
      const RowInfo info{RowKind::Hull, -1, {}, c};
      if (value(i) > upper) {
        push(row, lower - value(i), kInf, info);
        Row elastic = row;
        elastic(hull_slack) = -1.0;
        push(elastic, -kInf, upper - value(i), info);
      } else if (value(i) < lower) {
        push(row, -kInf, upper - value(i), info);
        Row elastic = row;
        elastic(hull_slack) = 1.0;
        push(elastic, lower - value(i), kInf, info);
      } else {
        push(row, lower - value(i), upper - value(i), info);
      }
    }
  };
  for (size_t m = 0; m < joints_.size(); ++m) {
    const int c = 3 + static_cast<int>(m), j = joints_[m];
    hull(c, 0, limits_.q_min(j), limits_.q_max(j));
    hull(c, 1, -limits_.qd_max(j), limits_.qd_max(j));
    hull(c, 2, -limits_.qdd_max(j), limits_.qdd_max(j));
  }
  hull(2, 1, -limits_.omega_max, limits_.omega_max);
  const double accel = std::max(limits_.accel, limits_.decel);
  hull(0, 2, -accel, accel);
  hull(1, 2, -accel, accel);

  qp.A.resize(static_cast<int>(rows.size()), n);
  for (size_t i = 0; i < rows.size(); ++i) qp.A.row(static_cast<int>(i)) = rows[i];
  qp.lA = Eigen::Map<Eigen::VectorXd>(lo.data(), static_cast<int>(lo.size()));
  qp.uA = Eigen::Map<Eigen::VectorXd>(hi.data(), static_cast<int>(hi.size()));

  // ---- slacks, regularization, trust region ----
  qp.H.topLeftCorner(np, np).diagonal().array() += kRegularization;
  qp.lb = Eigen::VectorXd::Constant(n, -trust);
  qp.ub = Eigen::VectorXd::Constant(n, trust);
  for (int s = np; s < n; ++s) {
    qp.H(s, s) += w.slack_quadratic;
    qp.g(s) += w.slack;
    qp.lb(s) = 0.0;
    qp.ub(s) = kInf;
  }
  out.timing.assemble_s = since(t_part);
  out.timing.total_s = since(t_start);
  return out;
}

MediumProblem::Evaluation MediumProblem::evaluate(const Trajectory & t, const RouteTask * task,
                                                  const mpc::World & world, double now, CollisionRows * rows_out) const
{
  const auto & w = config_.weights;
  const double dt = config_.collision_dt;
  const int K = samples();
  Evaluation e;
  std::vector<mpc::State> X(K);
  std::vector<Eigen::Matrix<double, 9, 1>> V(K);
  for (int k = 0; k < K; ++k) {
    X[k] = state_at(t, k);
    V[k] = rate_at(t, k);
  }
  // collision: the clearance hinge and the margin violation from one pass
  std::vector<double> closest(K, kInf);
  CollisionRows pass = collision_.rows(X, dt, now, world, nullptr);  // no stats: no dropped count
  for (const auto & row : pass) {
    if (row.stage <= 0 || row.stage >= K) continue;
    if (row.margin - row.distance > e.violations.collision_m) {
      e.violations.collision_m = row.margin - row.distance;
      e.violations.deepest_link = mpc::link_name(row.link);
      e.violations.deepest_obstacle = row.obstacle;
      e.violations.deepest_distance = row.distance;
      e.violations.deepest_t = row.stage * dt;
    }
    e.violations.collision_mpc_m = std::max(e.violations.collision_mpc_m, mpc_margin(row) - row.distance);
    if (is_obstacle_row(row)) closest[row.stage] = std::min(closest[row.stage], row.distance);
  }
  for (int k = 1; k < K; ++k)
    if (closest[k] < config_.clearance_target_m) {
      const double h = config_.clearance_target_m - closest[k];
      e.terms["clearance"] += 0.5 * w.clearance * dt * h * h;
    }
  if (task != nullptr && w.passage_clearance > 0.0) {  // only when it is on
    double & term = e.terms["passage_clearance"];
    const double target = task->passage_target_m.value_or(config_.passage_clearance_m);  // the passage target
    for (const auto & pt : passage_clearance_points(X, pass, *task, world, now))
      if (pt.distance_m < target) {
        const double h = target - pt.distance_m;
        term += 0.5 * w.passage_clearance * pt.weight_s * h * h;
      }
  }
  if (rows_out != nullptr) *rows_out = std::move(pass);
  for (const int k : torque_samples_) {
    const Joints tau = statics_->torque(X[k].tail<6>());
    for (int j = 0; j < 6; ++j) {
      const double L = config_.torque_limits_nm(j);
      if (std::isfinite(L)) e.violations.torque = std::max(e.violations.torque, (std::abs(tau(j)) - L) / L);
    }
  }
  const double v_start = std::cos(X[0](2)) * V[0](0) + std::sin(X[0](2)) * V[0](1);
  for (int k = 1; k < K; ++k) {
    const double v = std::cos(X[k](2)) * V[k](0) + std::sin(X[k](2)) * V[k](1);
    const auto [v_lo, v_hi] = speed_bounds(v_start, sample_time(k));
    e.violations.speed_mps = std::max({e.violations.speed_mps, v_lo - v, v - v_hi});
  }
  e.violations.hull = hull_violation(t);
  if (task == nullptr) return e;

  if (task->route == nullptr) throw std::invalid_argument("MediumProblem: no route");
  const double window = std::max(1.0, 3.0 * limits_.v_max * dt);
  double s_hint = task->s0;
  for (int k = 1; k < K; ++k) {
    const Eigen::Vector2d p = X[k].head<2>();
    const auto proj = task->route->project(p, s_hint, window);
    s_hint = proj.s;
    const Eigen::Vector2d tan = tangent(*task->route, proj.s);
    const double speed_error = tan.dot(V[k].head<2>()) - target_speed(proj.s, *task);
    e.terms["progress"] += 0.5 * w.progress * dt * speed_error * speed_error;
    const double contour = Eigen::Vector2d(-tan.y(), tan.x()).dot(p - proj.point);
    e.terms["contour"] += 0.5 * w.contour * dt * contour * contour;
    if (w.goal_contour > w.contour)  // see linearize
      e.terms["contour"] += 0.5 * (contour_weight(w, task->goal_s, proj.s) - w.contour) * dt * contour * contour;
    const double comfort_weight = w.comfort + w.comfort_free * comfort_scale(*task, proj.s);
    for (const int j : joints_) {
      const double d = X[k](3 + j) - q_comfort_(j);
      e.terms["comfort"] += 0.5 * comfort_weight * dt * d * d;
    }
    if (w.passage_lead > 0.0) {  // the term only when it is on
      double & lead = e.terms["passage_lead"];
      if (const double lw = lead_weight(*task, proj.s); lw > 0.0)
        for (const int j : joints_) {
          const double d = X[k](3 + j) - (*task->passage_pose)(j);
          lead += 0.5 * lw * dt * d * d;
        }
    }
    const double lateral = -std::sin(X[k](2)) * V[k](0) + std::cos(X[k](2)) * V[k](1);
    e.terms["skid"] += 0.5 * w.skid * dt * lateral * lateral;
  }
  const auto proj = task->route->project(X[K - 1].head<2>(), s_hint, window);
  const double closeness = goal_closeness(task->goal_s, proj.s);
  if (closeness > 0.0) {
    const double d = wrap(X[K - 1](2) - task->goal_yaw);
    e.terms["goal_heading"] += 0.5 * w.goal_heading * closeness * d * d;
  }
  const double approach = goal_approach(task->goal_s, proj.s);
  if (approach > 0.0)
    e.terms["goal_position"] +=
      0.5 * w.goal_position * approach * (X[K - 1].head<2>() - task->route->at(task->goal_s)).squaredNorm();
  for (int c = 0; c < coordinates(); ++c) {
    const double wc = c < 3 ? w.smooth_base : w.smooth_arm;
    const Eigen::VectorXd cp = t.control_points.row(c).transpose();
    e.terms["smooth"] += 0.5 * wc * cp.dot(basis_->acceleration_gram() * cp);
  }
  return e;
}

std::map<std::string, double> MediumProblem::cost_terms(const Trajectory & t, const RouteTask & task,
                                                        const mpc::World & world, double now) const
{
  return evaluate(t, &task, world, now).terms;
}

Violations MediumProblem::violations(const Trajectory & t, const mpc::World & world, double now) const
{
  return evaluate(t, nullptr, world, now).violations;
}

double MediumProblem::max_slack(const Trajectory & t, const mpc::World & world, double now) const
{
  return violations(t, world, now).soft();
}

double MediumProblem::merit(const Trajectory & t, const RouteTask & task, const mpc::World & world, double now,
                            Violations * violations, CollisionRows * rows) const
{
  const Evaluation e = evaluate(t, &task, world, now, rows);
  if (violations != nullptr) *violations = e.violations;
  double total = 0.0;
  for (const auto & [name, value] : e.terms) total += value;
  return total + e.violations.penalty(config_.weights.slack, config_.weights.slack_quadratic);
}

double MediumProblem::clearance(const Trajectory & t, const mpc::World & world, double now) const
{
  std::vector<mpc::State> X(samples());
  for (int k = 0; k < samples(); ++k) X[k] = state_at(t, k);
  double least = kInf;
  for (const auto & row : collision_.rows(X, config_.collision_dt, now, world, nullptr))
    if (row.stage > 0 && is_obstacle_row(row)) least = std::min(least, row.distance - mpc_margin(row));
  return least;
}

bool MediumProblem::base_wedged(const mpc::State & x, const RouteTask & task, const mpc::World & world,
                                double /*now: the static geometry*/) const
{
  if (!task.passage || task.route == nullptr) return false;
  const double off = std::atan2(std::sin(x(2) - task.route->heading_at(task.passage->s_narrowest)),
                                std::cos(x(2) - task.route->heading_at(task.passage->s_narrowest)));
  if (std::abs(off) <= kWedgeHeadingRad) return false;
  for (const auto & row : collision_.static_rows({x}, world, nullptr))  // the passage's posts
    if (row.base && is_obstacle_row(row) && row.distance - mpc_margin(row) < kWedgeSlackM) return true;
  return false;
}

bool MediumProblem::passable(const Joints & q, const RouteTask & task, const mpc::World & world,
                             double /*now: the static geometry*/,
                             double from_s) const
{
  if (!task.passage || task.route == nullptr) return true;
  Passage p = *task.passage;
  if (!std::isnan(from_s)) p.s_start = std::max(p.s_start, from_s);  // the plan's rows judge it up to its end
  if (p.s_start > p.s_end + 1e-9) return true;
  const int nl = static_cast<int>(std::lround(kPassageLateralM / kPassageLateralStepM));
  const int ny = static_cast<int>(std::lround(kPassageYawRad / kPassageYawStepRad));
  const int per_s = (2 * nl + 1) * (2 * ny + 1);
  const int ns = std::max(1, static_cast<int>(std::ceil((p.s_end - p.s_start) / kPassageDs - 1e-9))) + 1;
  std::vector<mpc::State> X;
  X.reserve(static_cast<size_t>(ns * per_s));
  for (int i = 0; i < ns; ++i) {
    const double s = std::min(p.s_end, p.s_start + i * kPassageDs);
    const Eigen::Vector2d at = task.route->at(s);
    const double heading = task.route->heading_at(s);
    const Eigen::Vector2d normal(-std::sin(heading), std::cos(heading));
    for (int l = -nl; l <= nl; ++l)
      for (int y = -ny; y <= ny; ++y) {
        mpc::State x = mpc::State::Zero();
        x.head<2>() = at + l * kPassageLateralStepM * normal;
        x(2) = heading + y * kPassageYawStepRad;
        x.tail<6>() = q;
        X.push_back(x);
      }
  }
  // every pose's least obstacle distance beyond the MPC's margins (one pass), against the static geometry (a
  // mover frozen where it is now made a passage it was walking through look blocked)
  std::vector<double> free(X.size(), kInf);
  for (const auto & row : collision_.static_rows(X, world, nullptr))
    if (is_obstacle_row(row) && !row.midstage) free[row.stage] = std::min(free[row.stage], row.distance - mpc_margin(row));
  for (int i = 0; i < ns; ++i) {
    const auto begin = free.begin() + i * per_s;
    if (*std::max_element(begin, begin + per_s) < -kBlockedDepthM) return false;  // every pose here misses widely
  }
  return true;
}

double MediumProblem::hull_violation(const Trajectory & t) const
{
  double worst = 0.0;
  auto check = [&](int c, int r, double lower, double upper) {
    const Eigen::VectorXd value = hull_[r] * t.control_points.row(c).transpose();
    if (value.size() > 0) worst = std::max({worst, lower - value.minCoeff(), value.maxCoeff() - upper});
  };
  for (size_t m = 0; m < joints_.size(); ++m) {
    const int c = 3 + static_cast<int>(m), j = joints_[m];
    check(c, 0, limits_.q_min(j), limits_.q_max(j));
    check(c, 1, -limits_.qd_max(j), limits_.qd_max(j));
    check(c, 2, -limits_.qdd_max(j), limits_.qdd_max(j));
  }
  check(2, 1, -limits_.omega_max, limits_.omega_max);
  const double accel = std::max(limits_.accel, limits_.decel);
  check(0, 2, -accel, accel);
  check(1, 2, -accel, accel);
  return worst;
}

bool MediumProblem::hull_ok(const Trajectory & t) const { return hull_violation(t) <= kHullTolerance; }
}  // namespace wholebody::medium
