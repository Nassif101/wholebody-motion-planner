#include "wholebody/medium/planner.hpp"

#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>

#include <Eigen/Cholesky>
#include <Eigen/Geometry>

#include "wholebody/medium/seed_lanes.hpp"
#include "wholebody/mpc/model.hpp"

namespace wholebody::medium
{
namespace
{
using Clock = std::chrono::steady_clock;
double since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }

constexpr double kFitRidge = 1e-6;
constexpr double kSampleStepS = 0.02;  // the dense time step the arc-length samples are taken from
constexpr double kSeedYawBlendS = 1.0;  // a pose seed turns from the measured yaw to the route's over this
constexpr double kResumeMaxAgeS = 2.0;  // a cut-short seed's iterate older than this is not gone on from
constexpr double kHoldFirstJointShare = 0.5;  // a hold-first seed moves each joint at this share of its speed limit
// When the cheapest feasible plan waits, a feasible one reaching at least this much further along the route wins
constexpr double kProgressGainM = 0.25;
// ... when it slows below this share of its reach (door_105 at an iteration budget of 26: the comfort plan still went
// 1.2 m, 62 % of its reach, while a swing through door B went 0.5 m further; it turned infeasible before it waited)
constexpr double kSlowingShare = 0.75;
// While the published plan waits, the incumbent runs at most this many SCP iterations: the pose seeds get the rest

double wrap(double a) { return std::atan2(std::sin(a), std::cos(a)); }
// `a` moved by whole turns to within pi of `reference`.
double unwrap_to(double a, double reference) { return reference + wrap(a - reference); }
// The swing side of a homotopy label ("left", "right" or "").
std::string side_of(const std::string & label)
{
  if (label.rfind("left", 0) == 0) return "left";
  if (label.rfind("right", 0) == 0) return "right";
  return "";
}
double smoothstep(double u)
{
  u = std::clamp(u, 0.0, 1.0);
  return u * u * (3.0 - 2.0 * u);
}
}  // namespace

std::vector<Eigen::Vector3d> paced_route(const mpc::Route & route, double s0, double goal_s, const mpc::State & start,
                                         double v_start, double w_start, const std::function<double(double)> & v_ref,
                                         const mpc::Limits & limits, const std::vector<double> & times, double hold_s)
{
  constexpr double kStep = 0.01;      // integration step (s)
  constexpr double kYawGain = 2.0;    // yaw rate per heading error (1/s)
  constexpr double kScanStep = 0.05;  // corner look-ahead resolution (m)
  constexpr double kLookM = 0.1;      // the yaw steers by the heading this far ahead (so a stop at a corner turns)
  goal_s = std::clamp(goal_s, s0, route.length());
  // from the measured speed and turn rate (forward only); the limits below bring them to the pace
  double s = std::min(s0, goal_s), yaw = start(2), v = std::max(0.0, v_start), w = w_start, t = 0.0;
  // the start's offset from the route, faded out over the first second (the route's speed is kept)
  const Eigen::Vector2d offset = start.head<2>() - route.at(s);
  std::vector<Eigen::Vector3d> out;
  out.reserve(times.size());
  auto pose = [&] {
    const Eigen::Vector2d p = route.at(s) + (1.0 - smoothstep(t / kSeedYawBlendS)) * offset;
    return Eigen::Vector3d(p.x(), p.y(), yaw);
  };
  for (const double target : times) {
    while (t + 0.5 * kStep < target) {
      const double error = wrap(route.heading_at(std::min(goal_s, s + kLookM)) - yaw);
      // yaw: towards the heading, the rate within omega_max and changed within yaw_accel
      const double w_want = std::clamp(kYawGain * error, -limits.omega_max, limits.omega_max);
      w += std::clamp(w_want - w, -limits.yaw_accel * kStep, limits.yaw_accel * kStep);
      // speed: falls with the heading error; brakes for the next corner beyond kTurnInPlaceRad and for the goal
      double v_allowed = t < hold_s ? 0.0 : v_ref(s) * std::clamp(1.0 - std::abs(error) / kTurnInPlaceRad, 0.0, 1.0);
      // (stopping where the look-ahead point has just passed the corner, so the heading there is the next leg's)
      const double reach = v * v / (2.0 * limits.decel) + kLookM + 2.0 * kScanStep;
      for (double d = kLookM + kScanStep; d <= reach && s + d <= goal_s; d += kScanStep)
        if (std::abs(wrap(route.heading_at(s + d) - yaw)) > kTurnInPlaceRad) {
          v_allowed = std::min(v_allowed, std::sqrt(2.0 * limits.decel * (d - kLookM)));
          break;
        }
      v_allowed = std::min(v_allowed, std::sqrt(2.0 * limits.decel * std::max(0.0, goal_s - s)));
      v += std::clamp(v_allowed - v, -limits.decel * kStep, limits.accel * kStep);
      yaw += w * kStep;
      s = std::min(goal_s, s + v * kStep);
      t += kStep;
    }
    out.push_back(pose());
  }
  return out;
}

MediumPlanner::MediumPlanner(MediumProblem problem, std::unique_ptr<DenseQpSolver> solver,
                             std::map<std::string, Joints> seed_poses, Eigen::Vector3d panel_half_size)
: problem_(std::move(problem)),
  solver_(std::move(solver)),
  seed_poses_(std::move(seed_poses)),
  panel_half_(panel_half_size),
  cap_s_(problem_.config().solve_cap_s),
  commitment_rule_(problem_.config().passage_commitment)
{
  if (!solver_) throw std::invalid_argument("MediumPlanner: no QP solver");
  // The seeds side by side, each worker with its own solver (DAQP only: its result does not depend
  // on what its worker solved before; a config built in code skips the loader's check). The check reads
  // the config's backend: every caller makes the injected solver from it (make_dense_solver(qp_backend, ...)).
  const MediumConfig & config = problem_.config();
  if (config.parallel_seeds < 1) throw std::invalid_argument("MediumPlanner: parallel_seeds must be at least 1");
  if (config.parallel_seeds > 1) {
    if (config.qp_backend != "daqp")
      throw std::invalid_argument("MediumPlanner: parallel_seeds above 1 needs qp_backend daqp, not " + config.qp_backend);
    pool_ = std::make_unique<SeedPool>(config.parallel_seeds, std::move(solver_), config.qp_backend,
                                       DenseQpOptions{config.qp_tolerance});
  }
  for (const auto & name : problem_.config().seeds)
    if (name != "previous") seed_pose(name);  // throws for a seed that is not a known pose (or one offset)
  for (const auto & name : problem_.config().tilt_seeds) seed_pose(name);  // as a seed: a known pose, planned joints
  mpc::State comfort = mpc::State::Zero();
  comfort.tail<6>() = problem_.comfort();
  comfort_top_ = panel_top(comfort);
  // Least squares of the sample values in the free parameters (the same for every coordinate).
  const int K = problem_.samples(), nf = problem_.basis().free_parameters();
  Eigen::MatrixXd SM(K, nf);
  for (int k = 0; k < K; ++k) SM.row(k) = problem_.basis().basis(problem_.sample_time(k), 0) * problem_.basis().map();
  const Eigen::MatrixXd normal = SM.transpose() * SM + kFitRidge * Eigen::MatrixXd::Identity(nf, nf);
  fit_ = normal.ldlt().solve(SM.transpose());
}

bool MediumPlanner::set_route(const mpc::Route & route, const wholebody::XYYaw & goal,
                              uint64_t route_id, bool force_new_goal)
{
  const bool same_goal = !force_new_goal && route_ && std::abs(goal[0] - goal_[0]) < 1e-6 && std::abs(goal[1] - goal_[1]) < 1e-6 &&
                         std::abs(wrap(goal[2] - goal_[2])) < 1e-6;
  route_.emplace(route);
  goal_ = goal;
  route_id_ = route_id;
  new_route_ = true;
  s0_hint_ = std::numeric_limits<double>::quiet_NaN();
  if (!same_goal) {
    last_.reset();
    incumbent_.clear();
    waiting_ = false;
    blocked_ = false;
    kept_pose_.reset();
    kept_at_.reset();
    inside_side_ = 0;
    inside_at_.reset();
    edge_judged_at_.reset();
    origin_.clear();
    retry_seed_.clear();
    retry_at_.reset();
    last_side_.clear();
    resume_.clear();
    out_ = PlanOutput{};
    return false;
  }
  if (out_.samples.empty()) return false;
  // the published plan on the new route: its end projected from its start's projection on (the replan starts where
  // the robot is, so the old splice would point past the new route's arc lengths)
  out_.route_id = route_id_;
  out_.plan_id = ++plan_id_;
  const Eigen::Vector2d first(out_.samples.front().x, out_.samples.front().y);
  const Eigen::Vector2d end(out_.samples.back().x, out_.samples.back().y);
  const double s_first = route_->project_range(first, 0.0, route_->length()).s;
  out_.splice_s = route_->project_range(end, s_first, route_->length()).s;
  return true;
}

Joints MediumPlanner::seed_pose(const std::string & name) const
{
  const size_t plus = name.find('+');
  const std::string stem = name.substr(0, plus);
  Joints q;
  // The configured edge-on pose and its mirror (passage.edge_pose; no named pose)
  if (problem_.config().edge_pose && stem == kEdgeSeed) {
    q = *problem_.config().edge_pose;
  } else if (problem_.config().edge_pose && stem == kEdgeSeedRight) {
    q = mirrored_pose(*problem_.config().edge_pose);
  } else {
    const auto base = seed_poses_.find(stem);
    if (base == seed_poses_.end()) throw std::invalid_argument("MediumPlanner: seed " + name + " is not a known pose");
    q = base->second;
  }
  for (size_t at = plus; at != std::string::npos;) {
    const size_t next = name.find('+', at + 1);
    const std::string part = name.substr(at + 1, next == std::string::npos ? std::string::npos : next - at - 1);
    const size_t colon = part.find(':');
    if (colon == std::string::npos) throw std::invalid_argument("MediumPlanner: seed " + name + ": joint:offset expected");
    const std::string joint = part.substr(0, colon), value = part.substr(colon + 1);
    const auto it = std::find(mpc::kArmJoints.begin(), mpc::kArmJoints.end(), joint);
    if (it == mpc::kArmJoints.end()) throw std::invalid_argument("MediumPlanner: seed " + name + ": unknown joint " + joint);
    const int j = static_cast<int>(it - mpc::kArmJoints.begin());
    const auto & planned = problem_.joints();
    if (std::find(planned.begin(), planned.end(), j) == planned.end())
      throw std::invalid_argument("MediumPlanner: seed " + name + ": " + joint + " is not a planned joint");
    size_t used = 0;
    double offset = 0.0;
    try {
      offset = std::stod(value, &used);
    } catch (const std::exception &) {
      used = 0;
    }
    if (used == 0 || used != value.size() || !std::isfinite(offset))
      throw std::invalid_argument("MediumPlanner: seed " + name + ": bad offset " + value);
    q(j) += offset;
    at = next;
  }
  return q;
}

double MediumPlanner::panel_top(const mpc::State & x) const
{
  const Eigen::Isometry3d panel = mpc::link_pose(mpc::link_index("panel"), x);
  double top = panel.translation().z();
  for (int i = 0; i < 3; ++i) top += std::abs(panel.linear()(2, i)) * panel_half_(i);
  return top;
}

std::string MediumPlanner::homotopy_label(const Trajectory & t) const
{
  double pan_max = 0.0, pan_min = 0.0, lowest = 1e9;
  for (int k = 0; k < problem_.samples(); ++k) {
    const mpc::State x = problem_.state_at(t, k);
    pan_max = std::max(pan_max, x(3));
    pan_min = std::min(pan_min, x(3));
    lowest = std::min(lowest, panel_top(x));
  }
  std::string label;
  if (pan_max > kPanSideRad || pan_min < -kPanSideRad) label = pan_max >= -pan_min ? "left" : "right";
  if (lowest < comfort_top_ - kLoweredM) label += label.empty() ? "lowered" : "+lowered";
  return label.empty() ? "comfort" : label;
}

Trajectory MediumPlanner::fit(const mpc::State & start, const Eigen::Matrix<double, 9, 1> & rate,
                              const Eigen::MatrixXd & targets) const
{
  const int C = problem_.coordinates(), K = problem_.samples();
  // The start line (zero parameters), then the parameters that bring each coordinate closest to its targets.
  const Trajectory line = problem_.from_parameters(start, rate, Eigen::MatrixXd::Zero(C, problem_.basis().free_parameters()));
  Eigen::MatrixXd params(C, problem_.basis().free_parameters());
  for (int c = 0; c < C; ++c) {
    Eigen::VectorXd residual(K);
    for (int k = 0; k < K; ++k)
      residual(k) = targets(k, c) - problem_.basis().basis(problem_.sample_time(k), 0).dot(line.control_points.row(c).transpose());
    params.row(c) = (fit_ * residual).transpose();
  }
  return problem_.from_parameters(start, rate, params);
}

Trajectory MediumPlanner::pose_seed(const Joints & pose, const mpc::State & start, const Eigen::Matrix<double, 9, 1> & rate,
                                    const RouteTask & task, bool hold_first) const
{
  const int C = problem_.coordinates(), K = problem_.samples();
  const double T = problem_.basis().horizon_s();
  const double v = problem_.config().speed_fraction * problem_.limits().v_max;
  std::vector<double> times(K);
  for (int k = 0; k < K; ++k) times[k] = problem_.sample_time(k);
  // the joints reach the pose over the first half of the horizon, or (hold first) at a share of their speed limits
  // (a smoothstep peaks at 1.5 times its mean rate) while the base holds
  double reach_s = 0.5 * T;
  if (hold_first) {
    reach_s = 0.0;
    for (const int j : problem_.joints())
      reach_s = std::max(reach_s, 1.5 * std::abs(pose(j) - start(3 + j)) /
                                    (kHoldFirstJointShare * problem_.limits().qd_max(j)));
    reach_s = std::clamp(reach_s, 0.5, 0.5 * T);
  }
  // the base: along the route as the skid-steer drives it (paced_route)
  const double v_start = rate(0) * std::cos(start(2)) + rate(1) * std::sin(start(2));
  const auto base = paced_route(*task.route, task.s0, task.goal_s, start, v_start, rate(2),
                                [&](double s) { return v * problem_.speed_scale(task, s); }, problem_.limits(), times,
                                hold_first ? reach_s : 0.0);
  Eigen::MatrixXd targets(K, C);
  for (int k = 0; k < K; ++k) {
    targets.row(k).head<3>() = base[static_cast<size_t>(k)].transpose();
    // the masked joints: to the pose, then held
    const double u = smoothstep(times[k] / reach_s);
    for (size_t m = 0; m < problem_.joints().size(); ++m) {
      const int j = problem_.joints()[m];
      targets(k, 3 + static_cast<int>(m)) = start(3 + j) + u * (pose(j) - start(3 + j));
    }
  }
  return fit(start, rate, targets);
}

Trajectory MediumPlanner::shifted(const Trajectory & t, double planned_at, double now, const mpc::State & start,
                                  const Eigen::Matrix<double, 9, 1> & rate) const
{
  const int C = problem_.coordinates(), K = problem_.samples();
  const double T = problem_.basis().horizon_s();
  const double shift = std::max(0.0, now - planned_at);
  // The curve at t + shift (held at its end beyond the horizon), its yaw unwrapped to the measured yaw.
  const Eigen::VectorXd yaw_then = t.control_points.row(2) * problem_.basis().basis(std::min(shift, T), 0).transpose();
  // whole turns between the published yaw and the measured one (the measured yaw is wrapped to (-pi, pi])
  const double turns = unwrap_to(yaw_then(0), start(2)) - yaw_then(0);
  Eigen::MatrixXd targets(K, C);
  for (int k = 0; k < K; ++k) {
    const Eigen::VectorXd values =
      t.control_points * problem_.basis().basis(std::min(problem_.sample_time(k) + shift, T), 0).transpose();
    targets.row(k) = values.transpose();
    targets(k, 2) += turns;
  }
  return fit(start, rate, targets);
}

bool MediumPlanner::moving(const std::vector<PlanSample> & samples, const RouteTask & task, double share) const
{
  const auto & cfg = problem_.config();
  if (task.route->is_stationary()) {
    if (samples.empty()) return false;
    // Zero XY progress is expected for a heading goal. Distinguish useful angular motion
    // from a genuine wait so a blocked turn still widens the next cycle's multistart.
    const double before = std::abs(wrap(task.goal_yaw - samples.front().yaw));
    const double after = std::abs(wrap(task.goal_yaw - samples.back().yaw));
    const double reach = problem_.limits().omega_max * problem_.basis().horizon_s();
    return before < cfg.sample_dyaw || after < cfg.sample_dyaw ||
           before - after >= share * std::min(reach, before);
  }
  const double reach = cfg.speed_fraction * problem_.limits().v_max * problem_.basis().horizon_s();
  const double remaining = task.goal_s - task.s0;
  return !samples.empty() && (remaining < 0.1 || samples.back().s >= share * std::min(reach, remaining));
}

bool MediumPlanner::waits(const std::vector<PlanSample> & samples, const RouteTask & task, double share) const
{
  if (moving(samples, task, share)) return false;
  // a plan short for a turn in place (as paced_route: a heading beyond kTurnInPlaceRad of the yaw on the route within
  // the distance moving asks for) is no wait
  const auto & cfg = problem_.config();
  const double reach = cfg.speed_fraction * problem_.limits().v_max * problem_.basis().horizon_s();
  const double ahead = share * std::min(reach, task.goal_s - task.s0);
  for (double d = 0.1; d <= ahead + 1e-9; d += 0.05)
    if (std::abs(wrap(task.route->heading_at(std::min(task.goal_s, task.s0 + d)) - samples.front().yaw)) > kTurnInPlaceRad)
      return false;
  return true;
}

double MediumPlanner::progress(const Trajectory & t, const RouteTask & task) const
{
  const Eigen::Vector2d end = t.control_points.topRows(2) * problem_.basis().basis(problem_.basis().horizon_s(), 0).transpose();
  return task.route->project_range(end, task.s0, task.route->length()).s - task.s0;
}

bool same_homotopy(const std::string & a, const std::string & b)
{
  auto bare = [](const std::string & label) {
    for (const std::string suffix : {"+pass", "+blocked"})
      if (label.size() >= suffix.size() && label.compare(label.size() - suffix.size(), suffix.size(), suffix) == 0)
        return label.substr(0, label.size() - suffix.size());
    return label;
  };
  return bare(a) == bare(b);
}

bool outside_pan(double pan_min, double pan_max, int inside_side)
{
  if (inside_side > 0) return pan_min < -kPanSideRad;
  if (inside_side < 0) return pan_max > kPanSideRad;
  return false;
}

std::vector<bool> side_eligible(const std::vector<SideCandidate> & candidates)
{
  auto inside = [](const SideCandidate & c) { return c.feasible && !c.outside; };
  const bool any = std::any_of(candidates.begin(), candidates.end(), inside);
  std::vector<bool> out;
  for (const auto & c : candidates) out.push_back(any ? inside(c) : c.feasible);
  return out;
}

std::vector<bool> commitment_eligible(const std::vector<CommitmentCandidate> & candidates)
{
  auto unblocked = [](const CommitmentCandidate & c) { return c.feasible && c.passable != std::optional<bool>(false); };
  const bool any = std::any_of(candidates.begin(), candidates.end(), unblocked);
  std::vector<bool> out;
  for (const auto & c : candidates) out.push_back(any ? unblocked(c) : c.feasible);
  return out;
}

Joints mirrored_pose(const Joints & q)
{
  Joints m = q;
  m(0) = -q(0);
  m(3) = -q(3);
  m(5) = -q(5);
  return m;
}

double passage_turn(const mpc::Route & route, const Passage & passage)
{
  constexpr double kStep = 0.05;
  const double a = std::max(0.0, passage.s_start - kPassageApproachM), b = std::min(route.length(), passage.s_narrowest);
  double turn = 0.0, heading = route.heading_at(a);
  for (double s = a; s < b;) {
    s = std::min(b, s + kStep);
    const double next = route.heading_at(s);
    turn += wrap(next - heading);
    heading = next;
  }
  return turn;
}

int inside_side(double turn) { return turn >= kPassageTurnRad ? 1 : turn <= -kPassageTurnRad ? -1 : 0; }

bool waits_under_commitment(bool waits, bool rule_chose_costlier, bool judged, bool moves)
{
  return waits || (rule_chose_costlier && !judged && !moves);
}

// The passable cache's posture resolution (rad) and the passage's (m)
constexpr double kPassableCacheRad = 0.05, kPassableCacheM = 0.05;
// A passage starting this far beyond the kept passage's narrowest point is another passage (m)
constexpr double kNewPassageM = 1.0;

std::optional<bool> MediumPlanner::passes(const Trajectory & t, const RouteTask & task, const mpc::World & world,
                                          double now)
{
  if (!task.passage) return std::nullopt;
  const auto & p = *task.passage;
  // the plan's own collision rows judge it up to its end; its last posture over the rest of the passage (a
  // plan that lowers the arm under a beam or turns through a door changes its posture inside the passage)
  const double end_s = task.s0 + progress(t, task);
  if (end_s >= p.s_end) return std::nullopt;  // it crosses the whole passage: its rows judged it
  if (end_s < p.s_start - problem_.config().commit_m) return std::nullopt;  // not committed: not judged
  const mpc::State last = problem_.state_at(t, problem_.samples() - 1);
  if (problem_.base_wedged(last, task, world, now)) return false;  // the base ends skewed against an obstacle (door)
  const Joints q = last.tail<6>();
  const std::vector<long> passage{static_cast<long>(route_id_), std::lround(p.s_end / kPassableCacheM)};
  if (passage != passable_key_) {
    passable_cache_.clear();
    passable_key_ = passage;
  }
  std::vector<long> key(7);
  for (int j = 0; j < 6; ++j) key[j] = std::lround(q(j) / kPassableCacheRad);
  key[6] = std::lround(std::max(end_s, p.s_start) / kPassableCacheM);  // where the check starts
  const auto hit = passable_cache_.find(key);
  if (hit != passable_cache_.end()) return hit->second;
  return passable_cache_[key] = problem_.passable(q, task, world, now, end_s);
}

// Samples closer than this in arc length (a turn on the spot) share one.
constexpr double kSameArcM = 1e-3;

// The plan in time, to draw it, every 0.1 s; the MPC never reads it
std::vector<std::array<double, 10>> MediumPlanner::display_of(const Trajectory & t) const
{
  constexpr double kDisplayStepS = 0.1;
  const double T = problem_.basis().horizon_s();
  std::vector<std::array<double, 10>> out;
  const int steps = static_cast<int>(std::floor(T / kDisplayStepS + 1e-9));
  for (int i = 0; i <= steps; ++i) {
    const double time = std::min(T, i * kDisplayStepS);
    const Eigen::VectorXd value = t.control_points * problem_.basis().basis(time, 0).transpose();
    Joints q = problem_.comfort();
    for (size_t m = 0; m < problem_.joints().size(); ++m) q(problem_.joints()[m]) = value(3 + static_cast<int>(m));
    std::array<double, 10> row{time, value(0), value(1), value(2)};
    for (int j = 0; j < 6; ++j) row[4 + j] = q(j);
    out.push_back(row);
  }
  return out;
}

std::vector<PlanSample> MediumPlanner::samples_of(const Trajectory & t) const
{
  const double T = problem_.basis().horizon_s();
  const auto & cfg = problem_.config();
  std::vector<PlanSample> out;
  double s = 0.0, s_last = 0.0, yaw_last = 0.0, t_last = 0.0;
  Eigen::Vector2d p_prev;
  auto sample_at = [&](double time, double arc) {
    const Eigen::VectorXd value = t.control_points * problem_.basis().basis(time, 0).transpose();
    const Eigen::VectorXd rate = t.control_points * problem_.basis().basis(time, 1).transpose();
    PlanSample ps;
    ps.s = arc;
    ps.t = time;
    ps.x = value(0);
    ps.y = value(1);
    ps.yaw = value(2);
    ps.speed = rate.head<2>().norm();
    ps.q = problem_.comfort();
    for (size_t m = 0; m < problem_.joints().size(); ++m) ps.q(problem_.joints()[m]) = value(3 + static_cast<int>(m));
    return ps;
  };
  const int steps = static_cast<int>(std::ceil(T / kSampleStepS));
  for (int i = 0; i <= steps; ++i) {
    const double time = std::min(T, i * kSampleStepS);
    const Eigen::Vector2d p = (t.control_points.topRows(2) * problem_.basis().basis(time, 0).transpose());
    if (i > 0) s += (p - p_prev).norm();
    p_prev = p;
    PlanSample ps = sample_at(time, s);
    // While the base stays at the last sample (within kSameArcM of its arc), that sample's
    // time moves on: a sample's t is when the base leaves it, so a planned wait shows in the times (the MPC's time
    // index). Only t changes: the arc-length references (position, yaw, speed, posture) are the sample's as taken.
    const bool dwelling = !out.empty() && s - s_last < kSameArcM;
    // With sample_dt > 0 also at least every sample_dt of plan time (an arm motion or a turn without
    // base travel gets samples in time); 0 keeps the arc and yaw samples only
    const bool timed = cfg.sample_dt > 0.0 && !out.empty() && time - t_last >= cfg.sample_dt - 1e-9;
    if (out.empty() || s - s_last >= cfg.sample_ds || std::abs(ps.yaw - yaw_last) >= cfg.sample_dyaw || timed ||
        i == steps) {
      if (i == steps && !out.empty() && s - s_last < 1e-9 && std::abs(ps.yaw - yaw_last) < 1e-9) {  // nothing new
        out.back().t = time;
        break;
      }
      // a turn on the spot: the base's drift in the curve is no arc length (the MPC takes a run of equal ones' last
      // yaw)
      if (!out.empty() && s - s_last < kSameArcM) ps.s = s_last;
      out.push_back(ps);
      s_last = ps.s;
      yaw_last = ps.yaw;
      t_last = time;
    } else if (dwelling) {
      out.back().t = time;
    }
  }
  return out;
}

FittedReservations fit_reservations(const MediumProblem & problem, const mpc::State & x, std::vector<mpc::ObstacleBox> reserved,
                                    double grown_m, double now)
{
  constexpr double kClearM = 0.005;  // the start is left this clear of a shrunk box (the medium planner calls 1 mm of slack infeasible)
  const auto ends_with = [](const std::string & name, const char * suffix) {
    const std::string tail(suffix);
    return name.size() >= tail.size() && name.compare(name.size() - tail.size(), tail.size(), tail) == 0;
  };
  FittedReservations out;
  for (mpc::ObstacleBox & box : reserved) {
    const double depth = problem.margin_violation(x, box, now);
    if (!(depth > 0.0)) {
      out.boxes.push_back(std::move(box));
      continue;
    }
    if (ends_with(box.name, "/ahead") || ends_with(box.name, "/back")) {
      out.stop = true;  // in a walking worker's path: stop as soon as it can; the strip would make every plan infeasible
      continue;
    }
    // a stop box. A little inside (tracking error beside a standing worker): the box gives way by that much. Deeper
    // (a worker stopped close to the robot, or the tolerance is used up): the medium planner gets the worker's own box,
    // or the box would give way a little more every cycle; the box as given is listed as deep, and the stepper refuses
    // the commands that would bring the robot closer to it (not every command).
    const bool deep = depth > kDeepToleranceM;
    if (deep) out.deep.push_back(box);
    const double shrink = deep ? std::max(0.0, grown_m) : std::clamp(depth + kClearM, 0.0, std::max(0.0, grown_m));
    box.size.x() = std::max(0.0, box.size.x() - 2.0 * shrink);
    box.size.y() = std::max(0.0, box.size.y() - 2.0 * shrink);
    out.boxes.push_back(std::move(box));
  }
  return out;
}

const PlanOutput & MediumPlanner::plan(double now, const mpc::State & measured, const Eigen::Matrix<double, 9, 1> & rate,
                                       const mpc::World & world)
{
  if (!route_) throw std::logic_error("MediumPlanner::plan: no route");
  const auto t0 = Clock::now();
  const auto deadline = t0 + std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(cap_s_));
  int iterations_left = iteration_budget_;
  int * const budget = iteration_budget_ > 0 ? &iterations_left : nullptr;
  auto expired = [&] { return Clock::now() >= deadline || (budget && *budget <= 0) || stop_requested(); };
  const auto & cfg = problem_.config();

  RouteTask task;
  task.route = &*route_;
  task.goal_s = route_->length();
  task.goal_yaw = goal_[2];
  task.s0 = std::isnan(s0_hint_) ? route_->project_range(measured.head<2>(), 0.0, route_->length()).s
                                 : route_->project(measured.head<2>(), s0_hint_, 1.0).s;
  s0_hint_ = task.s0;
  task.slow = slow_;  // the slow pass by a standing worker
  problem_.schedule_speed(task, measured, world, now);
  // The posture kept for this passage, the lead term's target. The passage's arc lengths move with
  // the robot every cycle (the scan's grid starts behind it) and with route updates, so the passage is identified by
  // where its narrowest point was when the posture was kept: no passage, or one whose start lies
  // more than kNewPassageM beyond that point (a later passage) or whose end lies before it, clears it.
  if (!task.passage) {
    kept_pose_.reset();
    kept_at_.reset();
  } else if (kept_at_) {
    const double s = route_->project_range(*kept_at_, 0.0, route_->length()).s;
    if (task.passage->s_start > s + kNewPassageM || task.passage->s_end < s - kNewPassageM) {
      kept_pose_.reset();
      kept_at_.reset();
    }
  }
  // The inside of the route's turn at the passage (passage_inside_side), kept for the passage
  // (identified by its narrowest point in the world, as the kept posture's): a route update starting at the robot no
  // longer has the turn behind it.
  const bool lead_edge = cfg.lead_edge && cfg.weights.passage_lead > 0.0;
  if (cfg.inside_side_seed || cfg.edge_seed || lead_edge || cfg.inside_side_rule) {
    if (!task.passage) {
      inside_side_ = 0;
      inside_at_.reset();
    } else {
      if (inside_at_) {
        const double s = route_->project_range(*inside_at_, 0.0, route_->length()).s;
        if (task.passage->s_start > s + kNewPassageM || task.passage->s_end < s - kNewPassageM) {
          inside_side_ = 0;
          inside_at_.reset();
        }
      }
      if (inside_side_ == 0) {
        inside_side_ = inside_side(passage_turn(*route_, *task.passage));
        if (inside_side_ != 0) inside_at_ = route_->at(task.passage->s_narrowest);
      }
    }
  }
  // passage.lead_edge: the lead term's target is the edge-on pose on the inside of the turn (the left one
  // first on a straight approach) when it passes the passage, judged once per passage and side; where it does not
  // pass (a beam) there is no target (the first passable plan's posture is not kept either, below)
  if (lead_edge) {
    if (!task.passage) {
      edge_judged_at_.reset();
    } else if (!kept_pose_) {
      bool judged = false;
      if (edge_judged_at_ && edge_judged_side_ == inside_side_) {
        const double s = route_->project_range(*edge_judged_at_, 0.0, route_->length()).s;
        judged = !(task.passage->s_start > s + kNewPassageM || task.passage->s_end < s - kNewPassageM);
      }
      if (!judged) {
        edge_judged_at_ = route_->at(task.passage->s_narrowest);
        edge_judged_side_ = inside_side_;
        for (const int side : {1, -1}) {
          if (inside_side_ == -side) continue;
          const Joints q = side > 0 ? *cfg.edge_pose : mirrored_pose(*cfg.edge_pose);
          if (!problem_.passable(q, task, world, now)) continue;
          kept_pose_ = q;
          kept_at_ = route_->at(task.passage->s_narrowest);
          break;
        }
      }
    }
  }
  task.passage_pose = kept_pose_;

  const bool periodic = cfg.seeds_per_cycle == 0 && now - last_full_ >= cfg.full_multistart_period_s;
  // A route update for the same goal keeps the incumbent (set_route); with the pose seeds in turn it needs no full
  // multi-start (the MPC replans often: in the store room 48 updates in 683 cycles, each 0.18 s of full multi-start).
  const bool full = !last_ || (new_route_ && cfg.seeds_per_cycle == 0) || full_requested_ || periodic;
  // The incumbent first: the published plan carried on, or, with none, the measured joints held.
  std::vector<std::pair<std::string, Trajectory>> seeds;
  if (last_) seeds.emplace_back("previous", shifted(*last_, last_now_, now, measured, rate));
  else seeds.emplace_back("hold", pose_seed(measured.tail<6>(), measured, rate, task));
  const bool last_ok = out_.status == "ok";  // the published plan before this cycle's
  std::vector<std::string> poses;
  for (const auto & name : cfg.seeds)
    if (name != "previous") poses.push_back(name);
  // At a passage after a turn of the route, the side seeds on the outside of the turn are not offered
  // (a pan to the outside makes the plan cut the corner into the door post)
  if (cfg.inside_side_seed && inside_side_ != 0)
    poses.erase(std::remove_if(poses.begin(), poses.end(), [&](const std::string & name) {
                  const double pan = seed_pose(name)(0);
                  return inside_side_ > 0 ? pan < -kPanSideRad : pan > kPanSideRad;
                }), poses.end());
  // passage.edge_seed: in front of a passage the edge-on pose on the inside of the turn is a pose seed too
  // (both on a straight approach)
  if (cfg.edge_seed && task.passage) {
    if (inside_side_ >= 0) poses.push_back(kEdgeSeed);
    if (inside_side_ <= 0) poses.push_back(kEdgeSeedRight);
  }
  // passage.tilt_seeds: in front of a passage a tilt seed is a pose seed too where its room
  // through the passage exceeds the comfort pose's and every pose's offered above by passage.tilt_seed_gain_m. The
  // rule compares rooms and does not ask whether a pose passes: at a door or a level beam a named pose is
  // expected to have the most room. The room is of the passage
  // as known this cycle, so a seed can join once more of a tilted passage is seen. Only while the passage begins ahead
  // of the robot: inside it the rooms are of its rest, where a panel held forward is already beyond the obstacle and
  // beats every pose over the base (raised gaps and a room's door on their last half metre). So from the passage's
  // start on, a plan born from a tilt seed lives on as the incumbent alone: the escalation inside a passage and
  // passage.retry_passable_seed do not offer the seed again. An admitted seed counts toward the passage clearance's
  // target below, as every offered pose does.
  // (A pose's room is asked for by the rule here and again by the target below, on
  // the same task, world and time: one sweep per cycle and pose, inside the solve cap.)
  std::vector<std::pair<Joints, std::optional<double>>> rooms;
  const auto room_of = [&](const Joints & q) -> std::optional<double> {
    for (const auto & [pose, room] : rooms)
      if (pose == q) return room;
    rooms.emplace_back(q, problem_.passage_room(q, task, world, now));
    return rooms.back().second;
  };
  if (!cfg.tilt_seeds.empty() && task.passage && task.passage->s_start > task.s0 + 1e-9) {
    double best = -std::numeric_limits<double>::infinity();
    if (const auto room = room_of(problem_.comfort())) best = *room;
    for (const auto & name : poses)
      if (const auto room = room_of(seed_pose(name))) best = std::max(best, *room);
    std::vector<std::string> tilted;
    for (const auto & name : cfg.tilt_seeds) {
      const auto room = room_of(seed_pose(name));
      if (room && *room > best + cfg.tilt_seed_gain_m) tilted.push_back(name);
    }
    poses.insert(poses.end(), tilted.begin(), tilted.end());
  }
  // The passage clearance's target for this passage, each cycle (the passage grows
  // as more of it is seen): passage.clearance_m, or less where neither the comfort pose nor a pose seed offered keeps
  // that much over the passage (raised gaps): the best one's room, so the best posture the passage allows pays nothing
  if (cfg.weights.passage_clearance > 0.0 && task.passage) {
    double best = -std::numeric_limits<double>::infinity();
    auto consider = [&](const Joints & q) {
      if (const auto room = room_of(q)) best = std::max(best, *room);
    };
    consider(problem_.comfort());
    // (every pose the planner knows, whatever seeds are offered this cycle: with the seeds off the target
    // collapsed to the carry pose's own room and switched the term off)
    for (const auto & [name, q] : seed_poses_) consider(q);
    for (const auto & name : poses)
      if (!seed_poses_.count(name)) consider(seed_pose(name));  // the edge poses, when configured
    if (best > -std::numeric_limits<double>::infinity()) task.passage_target_m = std::min(cfg.passage_clearance_m, best);
  }
  // A pose seed: on from its last iterate when the cap cut its last turn short (under load the swing
  // seeds never finished from a cold start), else from the pose; while the published plan waits or is blocked
  // (holding_first), holding first (a seed that drives while it swings would put the panel into the frame it waits at).
  std::set<std::string> resumed, held;
  auto pose_seed_named = [&](const std::string & name, bool hold) {
    const auto it = resume_.find(name);  // removed once the seed is solved (a widened cycle may not reach it)
    if (it != resume_.end()) {
      const auto [traj, at] = it->second;
      if (now - at <= kResumeMaxAgeS) {
        resumed.insert(name);
        return shifted(traj, at, now, measured, rate);
      }
    }
    if (hold) held.insert(name);
    return pose_seed(seed_pose(name), measured, rate, task, hold);
  };
  if (full) {
    for (const auto & name : poses) seeds.emplace_back(name, pose_seed_named(name, holding_first()));
    rotation_ = 0;
  } else {
    for (int i = 0; i < cfg.seeds_per_cycle && i < static_cast<int>(poses.size()); ++i) {
      const std::string & name = poses[rotation_++ % poses.size()];
      seeds.emplace_back(name, pose_seed_named(name, holding_first()));
    }
  }
  // The pose seed whose plan last won passable for this passage, on
  // top of this cycle's, while that passage is ahead (identified by its narrowest point in the world, as the kept
  // posture's): a warm-started winner relaxes back to a blocked posture within a cycle, its seed must stay in the pool
  if (cfg.retry_passable_seed) {
    if (!task.passage) {
      retry_seed_.clear();
      retry_at_.reset();
    } else if (retry_at_) {
      const double s = route_->project_range(*retry_at_, 0.0, route_->length()).s;
      if (task.passage->s_start > s + kNewPassageM || task.passage->s_end < s - kNewPassageM) {
        retry_seed_.clear();
        retry_at_.reset();
      }
    }
    if (!retry_seed_.empty() && std::find(poses.begin(), poses.end(), retry_seed_) != poses.end() &&
        std::none_of(seeds.begin(), seeds.end(), [&](const auto & seed) { return seed.first == retry_seed_; }))
      seeds.emplace_back(retry_seed_, pose_seed_named(retry_seed_, holding_first()));
  }

  PlanOutput out;
  out.route_id = route_id_;
  out.plan_id = ++plan_id_;
  out.full_multistart = full;
  out.passage = task.passage;
  out.s0 = task.s0;
  out.passage_target = task.passage_target_m;
  std::vector<ScpResult> results;
  std::vector<int> kept;  // indices into results of the distinct solutions
  std::set<std::string> completed;  // the seeds whose SCP the cap did not cut
  // One solved seed's bookkeeping, in seed order (both loops): resume, timings, statistics, the merge.
  auto take = [&](const std::string & name, size_t index, ScpResult r) {
    if (index > 0) {
      resume_.erase(name);
      if (r.interrupted) resume_[name] = {r.traj, now};
    }
    out.linearize_s += r.linearize_s;
    out.qp_s += r.qp_s;
    out.merit_s += r.merit_s;
    out.linearize_parts.collision_s += r.linearize_parts.collision_s;
    out.linearize_parts.torque_s += r.linearize_parts.torque_s;
    out.linearize_parts.cost_s += r.linearize_parts.cost_s;
    out.linearize_parts.assemble_s += r.linearize_parts.assemble_s;
    out.linearize_parts.total_s += r.linearize_parts.total_s;
    SeedStats st;
    st.name = name;
    st.homotopy = homotopy_label(r.traj);
    // The posture class at the passage, for the solved seeds that end committed to it (within
    // commit_m before it or inside it; passes: unset for a plan that crosses it or ends further back)
    if (task.passage && r.iterations > 0 && !r.interrupted) {
      st.passable = passes(r.traj, task, world, now);
      if (st.passable) st.homotopy += *st.passable ? "+pass" : "+blocked";
    }
    // At a passage after a turn, whether the solution pans to the outside of that turn
    if (cfg.inside_side_rule && task.passage && inside_side_ != 0) {
      double pan_min = 0.0, pan_max = 0.0;
      for (int k = 0; k < problem_.samples(); ++k) {
        const double pan = problem_.state_at(r.traj, k)(3);
        pan_min = std::min(pan_min, pan);
        pan_max = std::max(pan_max, pan);
      }
      st.outside = outside_pan(pan_min, pan_max, inside_side_);
    }
    st.merit = r.merit;
    st.slack = r.violations.soft();
    st.progress_m = progress(r.traj, task);
    st.resumed = resumed.count(name) > 0;
    st.held = held.count(name) > 0;
    st.solve_s = r.solve_s;
    st.iterations = r.iterations;
    st.converged = r.converged;
    st.feasible = r.feasible;
    st.violations = r.violations;
    st.interrupted = r.interrupted;
    const bool usable = !r.interrupted;  // a seed the cap cut short is dropped this cycle
    if (usable) completed.insert(name);
    for (const int i : kept)
      if (usable && (results[i].traj.control_points - r.traj.control_points).lpNorm<Eigen::Infinity>() < kMergeTolerance) {
        st.merged = true;
        // the same solution: keep the better one (feasible first, then cheaper), with its own statistics
        if ((r.feasible && !results[i].feasible) || (r.feasible == results[i].feasible && r.merit < results[i].merit)) {
          // the better one takes the slot (its result and statistics); the replaced seed is listed as merged
          std::swap(results[i], r);
          std::swap(out.seeds[i], st);
          out.seeds[i].merged = false;
          st.merged = true;
        }
        break;
      }
    if (!st.merged && usable) kept.push_back(static_cast<int>(results.size()));
    results.push_back(std::move(r));
    out.seeds.push_back(st);
  };
  // An incumbent that turns infeasible on a cycle of seeds in turn (the last plan was ok), or a published plan that
  // waits: every other pose seed too (one seed in turn may be the wrong side at a gate; one seed a cycle never
  // finished in front of gates and doors), in turn order within the cap; while an incumbent stays
  // infeasible the seeds go on in turn (a start inside a margin: every cycle would be a full multi-start).
  // An incumbent that ends committed with a blocked posture too (with the commitment rule).
  // Called right after the incumbent's take, before any later seed can merge into its slot.
  auto escalate_after_incumbent = [&] {
    const bool incumbent_blocked = commitment_rule_ && out.seeds.back().passable && !*out.seeds.back().passable;
    if (!full && ((last_ok && !results[0].feasible) || waiting_ || incumbent_blocked)) {
      for (size_t i = 0; i < poses.size(); ++i) {
        const std::string & other = poses[(rotation_ + i) % poses.size()];
        if (std::none_of(seeds.begin(), seeds.end(), [&](const auto & s) { return s.first == other; }))
          // holding first as the cycle's other seeds (from the next cycle once blocked: a hold in the same cycle
          // passed fewer door runs and no more gap runs)
          seeds.emplace_back(other, pose_seed_named(other, holding_first()));
      }
    }
  };
  if (!pool_) {
    // the serial loop: the seeds one after another, sharing the cycle's budget
    for (size_t index = 0; index < seeds.size(); ++index) {
      const std::string name = seeds[index].first;
      Trajectory seed = std::move(seeds[index].second);
      if (!results.empty() && expired()) {  // the incumbent is always attempted
        out.capped = true;
        out.deadline_cut = out.deadline_cut || Clock::now() >= deadline;
        break;
      }
      ScpResult r;
      if (index == 0 && (waiting_ || blocked_)) {  // A blocked incumbent too
        // the incumbent goes on from a plan that does not get anywhere: a few iterations, the rest to the pose seeds;
        // cut by this share it is a solution as at max_iter, not one the cap interrupted
        int share = budget ? std::min(*budget, kWaitingIncumbentIterations) : kWaitingIncumbentIterations;
        const int given = share;
        r = solve_scp(problem_, *solver_, std::move(seed), task, world, now, deadline, &share, stop_);
        if (budget) *budget -= given - share;
        if (r.interrupted && share <= 0 && Clock::now() < deadline && (!budget || *budget > 0) && !stop_requested())
          r.interrupted = false;
      } else {
        r = solve_scp(problem_, *solver_, std::move(seed), task, world, now, deadline, budget, stop_);
      }
      take(name, index, std::move(r));
      if (expired()) {
        out.capped = true;
        out.deadline_cut = out.deadline_cut || Clock::now() >= deadline;
      }
      if (index == 0) escalate_after_incumbent();
    }
  } else {
    // The seeds known now side by side (round 1), the incumbent's escalation, its
    // seeds side by side (round 2); the bookkeeping on this thread in seed order. Each worker has a lane of the cycle's
    // budget (SeedLanes: a reproducible run's stand-in for the clock; without a budget the lanes only trace). A seed
    // whose lane is spent, or whose turn comes after the deadline, is not started; `capped` is a seed not started or
    // interrupted, never a lane that finished at exactly 0.
    SeedLanes lanes(pool_->workers(), budget ? iteration_budget_ : 0);
    auto run_round = [&](size_t first, size_t last) {
      const size_t n = last - first;
      lanes.begin_round();
      std::vector<ScpResult> round(n);
      std::vector<char> started(n, 0);
      std::vector<SeedPool::Job> jobs;
      jobs.reserve(n);
      for (size_t j = 0; j < n; ++j)
        jobs.push_back([&, j](DenseQpSolver & solver, int lane) {  // job j runs on worker j % N, lanes.lane(j)
          const size_t index = first + j;
          if (index > 0 && (Clock::now() >= deadline || (lanes.bounded() && lanes.left(lane) <= 0) || stop_requested()))
            return;
          started[j] = 1;
          Trajectory seed = std::move(seeds[index].second);
          ScpResult & r = round[j];
          if (index == 0 && (waiting_ || blocked_)) {  // the waiting incumbent's share, as in the serial loop, from its lane
            int share = lanes.bounded() ? std::min(lanes.left(lane), kWaitingIncumbentIterations) : kWaitingIncumbentIterations;
            const int given = share;
            r = solve_scp(problem_, solver, std::move(seed), task, world, now, deadline, &share, stop_);
            lanes.spend(lane, given - share);
            if (r.interrupted && share <= 0 && Clock::now() < deadline && (!lanes.bounded() || lanes.left(lane) > 0) &&
                !stop_requested())
              r.interrupted = false;
          } else if (lanes.bounded()) {
            int share = lanes.left(lane);
            const int given = share;
            r = solve_scp(problem_, solver, std::move(seed), task, world, now, deadline, &share, stop_);
            lanes.spend(lane, given - share);
          } else {
            r = solve_scp(problem_, solver, std::move(seed), task, world, now, deadline, nullptr, stop_);
            lanes.spend(lane, r.iterations);  // the trace only
          }
        });
      const auto round_t0 = Clock::now();
      pool_->run(jobs);
      out.round_wall_s.push_back(since(round_t0));
      std::vector<int> spent(static_cast<size_t>(pool_->workers()));
      for (int l = 0; l < pool_->workers(); ++l) spent[static_cast<size_t>(l)] = lanes.spent(l);
      out.round_lanes.push_back(std::move(spent));
      return std::make_pair(std::move(round), std::move(started));
    };
    auto take_round = [&](size_t first, std::vector<ScpResult> & round, const std::vector<char> & started) {
      for (size_t j = 0; j < round.size(); ++j) {
        const size_t index = first + j;
        if (!started[j]) {
          out.capped = true;
          continue;
        }
        if (round[j].interrupted) out.capped = true;
        take(seeds[index].first, index, std::move(round[j]));
        if (index == 0) escalate_after_incumbent();
      }
    };
    const size_t round1 = seeds.size();
    auto [first_round, first_started] = run_round(0, round1);
    take_round(0, first_round, first_started);
    if (seeds.size() > round1) {
      auto [second_round, second_started] = run_round(round1, seeds.size());
      take_round(round1, second_round, second_started);
    }
    if (out.capped) out.deadline_cut = out.deadline_cut || Clock::now() >= deadline;
  }
  // A cycle whose incumbent the cap cut short: the last valid plan again, with its own planning time; with none, the
  // incumbent seed as it is.
  const bool solved = !results.empty() && results[0].iterations > 0 && !results[0].interrupted;
  if (!solved) {
    if (!out_.samples.empty()) {
      out_.status = "stale_reused";
      out_.route_id = route_id_;
      out_.plan_id = out.plan_id;
      out_.capped = true;
      out_.deadline_cut = out.deadline_cut;
      out_.full_multistart = full;
      out_.seeds = out.seeds;
      out_.linearize_s = out.linearize_s;
      out_.qp_s = out.qp_s;
      out_.homotopy_switched = false;
      out_.solve_s = since(t0);
      out_.waiting = waiting_;
      out_.passage = out.passage;  // this cycle's passage and start, with this cycle's seeds
      out_.round_lanes = out.round_lanes;  // this cycle's rounds, not the reused plan's
      out_.round_wall_s = out.round_wall_s;
      out_.s0 = out.s0;
      out_.display.clear();  // its times count from the old planned_at
      out_.stopped = stop_requested();
      return out_;
    }
    out.status = "infeasible";
    out.feasible_mpc = false;
    out.capped = true;
    out.seed = seeds.front().first;
    const Trajectory & unsolved = results.empty() ? seeds.front().second : results.front().traj;
    out.homotopy = homotopy_label(unsolved);
    out.planned_at = now;
    out.samples = samples_of(unsolved);
    const Eigen::Vector2d end(out.samples.back().x, out.samples.back().y);
    out.splice_s = route_->project_range(end, task.s0, route_->length()).s;
    out.solve_s = since(t0);
    out.display = display_of(unsolved);  // after the timing: not part of any budget
    out.waiting = waiting_;
    out.stopped = stop_requested();
    out_ = std::move(out);
    return out_;
  }

  // The cheapest feasible distinct solution, else the one with the least slack; then the homotopy hysteresis.
  // A feasible one that ends committed with a blocked posture is not eligible while
  // another feasible one is.
  auto blocked = [&](int i) { return commitment_rule_ && out.seeds[i].passable && !*out.seeds[i].passable; };
  std::vector<bool> allowed(results.size());
  {
    // A feasible plan panned to the outside of the route's turn is not
    // eligible while another feasible one is (outside pans ran wide and under-turned into the outside obstacle)
    std::vector<bool> feasible(results.size(), false);
    {
      std::vector<SideCandidate> sides(results.size());
      for (const int i : kept) sides[i] = {results[i].feasible, out.seeds[i].outside.value_or(false)};
      feasible = side_eligible(sides);
    }
    std::vector<CommitmentCandidate> candidates(results.size());
    for (const int i : kept) candidates[i] = {feasible[i], out.seeds[i].passable};
    const auto eligible_now = commitment_eligible(candidates);
    for (size_t i = 0; i < results.size(); ++i) allowed[i] = commitment_rule_ ? eligible_now[i] : feasible[i];
  }
  auto eligible_feasible = [&](int i) { return results[i].feasible && allowed[i]; };
  int best = -1;
  for (const int i : kept)
    if (eligible_feasible(i) && (best < 0 || results[i].merit < results[best].merit)) best = i;
  bool any_feasible = best >= 0;
  if (!any_feasible)
    for (const int i : kept)
      if (best < 0 || results[i].violations.soft() < results[best].violations.soft()) best = i;
  // The cheapest feasible plan slows (waits at kSlowingShare): only the feasible ones reaching kProgressGainM further
  // along the route stay eligible (a comfort plan creeping to a door stayed about as cheap as a swing
  // through it, so the robot waited there); when it moves, the ones that slow are not eligible either (the
  // hysteresis below would bring a slowing incumbent back). The cheapest eligible one, with the homotopy hysteresis
  // among them and on the last published side too (SideTracker: right -> comfort -> left is a switch).
  std::vector<int> eligible;
  for (const int i : kept)
    if (eligible_feasible(i)) eligible.push_back(i);
  if (any_feasible && waits(samples_of(results[best].traj), task, kSlowingShare)) {
    const double reached = progress(results[best].traj, task);
    std::vector<int> movers;
    for (const int i : eligible)
      if (progress(results[i].traj, task) >= reached + kProgressGainM) movers.push_back(i);
    if (!movers.empty()) {
      eligible = movers;
      best = eligible.front();
      for (const int i : eligible)
        if (results[i].merit < results[best].merit) best = i;
    }
  } else if (any_feasible) {
    std::vector<int> moving;
    for (const int i : eligible)
      if (!waits(samples_of(results[i].traj), task, kSlowingShare)) moving.push_back(i);
    eligible = moving;  // holds best
  }
  std::string label = out.seeds[best].homotopy;
  auto keep_if_close = [&](auto && same, double hysteresis) {
    int held = -1;
    for (const int i : eligible)
      if (same(i) && (held < 0 || results[i].merit < results[held].merit)) held = i;
    if (held >= 0 && held != best && results[best].merit > (1.0 - hysteresis) * results[held].merit) {
      best = held;
      label = out.seeds[best].homotopy;
    }
  };
  if (!incumbent_.empty() && !same_homotopy(label, incumbent_) && any_feasible)
    keep_if_close([&](int i) { return same_homotopy(out.seeds[i].homotopy, incumbent_); }, cfg.homotopy_hysteresis);
  if (any_feasible && !last_side_.empty() && !side_of(label).empty() && side_of(label) != last_side_)
    keep_if_close([&](int i) { return side_of(out.seeds[i].homotopy) == last_side_; },
                  cfg.side_hysteresis < 0.0 ? cfg.homotopy_hysteresis : cfg.side_hysteresis);
  out.homotopy_switched = !side_of(incumbent_).empty() && !side_of(label).empty() && side_of(label) != side_of(incumbent_);
  out.status = any_feasible ? "ok" : "infeasible";
  out.feasible_mpc = feasible_for_mpc(results[best].violations, cfg);
  out.seed = out.seeds[best].name;
  out.homotopy = label;
  out.cost = results[best].merit;
  out.samples = samples_of(results[best].traj);
  const Eigen::Vector2d end(out.samples.back().x, out.samples.back().y);
  out.splice_s = route_->project_range(end, task.s0, route_->length()).s;

  out.planned_at = now;
  last_ = results[best].traj;
  last_now_ = now;
  incumbent_ = label;
  // An unjudged plan that does not move, chosen by the rule over a cheaper feasible blocked one,
  // waits (not a judged passable one)
  bool rule_chose_costlier = false;
  if (commitment_rule_ && any_feasible)
    for (const int i : kept)
      rule_chose_costlier = rule_chose_costlier || (results[i].feasible && blocked(i) && results[i].merit < results[best].merit);
  waiting_ = any_feasible && waits_under_commitment(waits(out.samples, task), rule_chose_costlier,
                                                    out.seeds[best].passable.has_value(), moving(out.samples, task));
  // The first published feasible plan that passes the passage (judged passable, or crossing it)
  // gives the posture kept for it: its posture at the sample nearest the narrowest point past the start, else its last
  // (not with passage.lead_edge, whose target is the fixed edge-on pose or none)
  if (cfg.weights.passage_lead > 0.0 && !cfg.lead_edge && task.passage && any_feasible && !kept_pose_) {  // only when on
    const auto & p = *task.passage;
    const double end_s = task.s0 + progress(results[best].traj, task);
    const bool crosses = !out.seeds[best].passable && end_s >= p.s_end;
    if (out.seeds[best].passable.value_or(false) || crosses) {
      int at = problem_.samples() - 1;
      double nearest = std::numeric_limits<double>::infinity();
      for (int k = 0; k < problem_.samples(); ++k) {
        const mpc::State x = problem_.state_at(results[best].traj, k);
        const double s = route_->project_range(x.head<2>(), task.s0, route_->length()).s;
        if (s >= p.s_start - 1e-9 && std::abs(s - p.s_narrowest) < nearest) nearest = std::abs(s - p.s_narrowest), at = k;
      }
      kept_pose_ = problem_.state_at(results[best].traj, at).tail<6>();
      kept_at_ = route_->at(p.s_narrowest);
    }
  }
  // The published plan's origin (a "previous" winner carries its plan's on); a passable winner's
  // pose seed is the one retried for its passage
  const std::string origin = out.seed == "previous" ? origin_ : out.seed;
  if (cfg.retry_passable_seed && task.passage && any_feasible && out.seeds[best].passable.value_or(false) &&
      std::find(poses.begin(), poses.end(), origin) != poses.end()) {
    retry_seed_ = origin;
    retry_at_ = route_->at(task.passage->s_narrowest);
  }
  origin_ = origin;
  blocked_ = blocked(best);
  if (any_feasible && !side_of(label).empty()) last_side_ = side_of(label);  // an ok plan's side only
  resume_.erase(out.seed);  // the published one goes on as the incumbent
  if (!out.capped) {
    new_route_ = false;
    full_requested_ = false;
    if (full) last_full_ = now;
  } else if (full && cfg.seeds_per_cycle > 0) {
    // Seeds in turn: a capped full multi-start is not retried (a cap it always meets made every cycle one);
    // the seeds in turn go on from the first pose seed it did not complete. (seeds_per_cycle 0: retried.)
    new_route_ = false;
    full_requested_ = false;
    last_full_ = now;
    rotation_ = 0;
    while (rotation_ < poses.size() && completed.count(poses[rotation_])) ++rotation_;
  }
  out.solve_s = since(t0);
  out.display = display_of(results[best].traj);  // after the timing: not part of any budget
  out.waiting = waiting_;
  out.stopped = stop_requested();
  out_ = std::move(out);
  return out_;
}
}  // namespace wholebody::medium
