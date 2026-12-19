#include <algorithm>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>

#include "wholebody/medium/problem.hpp"
#include "yaml_json.hpp"

namespace wholebody::medium
{
namespace
{
namespace wb = wholebody;

// Every key of `node` must be one of `known` (a misspelt key would silently keep its default).
void only(const wb::Json & node, const std::set<std::string> & known, const std::string & where)
{
  if (!node.is_object()) throw std::runtime_error(where + ": expected a mapping");
  for (const auto & item : node.items())
    if (!known.count(item.key())) throw std::runtime_error(where + ": unknown key " + item.key());
}

double number(const wb::Json & node, const char * key, double fallback, const std::string & where)
{
  if (!node.contains(key)) return fallback;
  const auto & v = node.at(key);
  if (!v.is_number()) throw std::runtime_error(where + ": " + key + " must be a number");
  return v.get<double>();
}

bool boolean(const wb::Json & node, const char * key, bool fallback, const std::string & where)
{
  if (!node.contains(key)) return fallback;
  const auto & v = node.at(key);
  if (!v.is_boolean()) throw std::runtime_error(where + ": " + key + " must be true or false");
  return v.get<bool>();
}

int integer(const wb::Json & node, const char * key, int fallback, const std::string & where)
{
  if (!node.contains(key)) return fallback;
  const auto & v = node.at(key);
  if (!v.is_number_integer()) throw std::runtime_error(where + ": " + key + " must be an integer");
  return v.get<int>();
}

std::vector<std::string> strings(const wb::Json & node, const char * key, std::vector<std::string> fallback,
                                 const std::string & where)
{
  if (!node.contains(key)) return fallback;
  const auto & v = node.at(key);
  if (!v.is_array()) throw std::runtime_error(where + ": " + key + " must be a list");
  std::vector<std::string> out;
  for (const auto & item : v) {
    if (!item.is_string()) throw std::runtime_error(where + ": " + key + " entries must be strings");
    out.push_back(item.get<std::string>());
  }
  return out;
}
}  // namespace

MediumConfig load_medium_config(const std::string & yaml_path)
{
  const wb::Json root = wb::load_yaml_file(yaml_path);
  const std::string where = yaml_path;
  MediumConfig c;
  if (root.is_null()) return c;
  only(root, {"rate_hz", "bezier", "arm_joints", "collision_dt", "torque_dt", "margins", "contact_points",
              "contact_band_m", "clearance_target_m", "speed_fraction", "tight_speed_scale", "weights", "scp", "slack_feasible_m", "homotopy_hysteresis", "side_hysteresis", "solve_cap_s",
              "full_multistart_period_s", "seeds_per_cycle", "parallel_seeds", "sample_ds", "sample_dyaw", "sample_dt", "torque_limits_nm", "seeds", "qp_backend",
              "qp_tolerance", "passage", "goal_taper", "goal_taper_decel_share", "pan_limit_rad", "workers"},
       where);
  c.rate_hz = number(root, "rate_hz", c.rate_hz, where);
  if (root.contains("bezier")) {
    const auto & b = root.at("bezier");
    only(b, {"degree", "segments", "horizon_s", "continuity"}, where + ": bezier");
    c.bezier.degree = integer(b, "degree", c.bezier.degree, where);
    c.bezier.segments = integer(b, "segments", c.bezier.segments, where);
    c.bezier.horizon_s = number(b, "horizon_s", c.bezier.horizon_s, where);
    c.bezier.continuity = integer(b, "continuity", c.bezier.continuity, where);
  }
  c.arm_joints = strings(root, "arm_joints", c.arm_joints, where);
  c.collision_dt = number(root, "collision_dt", c.collision_dt, where);
  c.torque_dt = number(root, "torque_dt", c.torque_dt, where);
  if (root.contains("margins")) {
    const auto & m = root.at("margins");
    only(m, {"base", "arm", "plan_extra_arm"}, where + ": margins");
    c.base_margin_m = number(m, "base", c.base_margin_m, where);
    c.arm_margin_m = number(m, "arm", c.arm_margin_m, where);
    c.plan_extra_arm_m = number(m, "plan_extra_arm", c.plan_extra_arm_m, where);
    if (!(std::isfinite(c.plan_extra_arm_m) && c.plan_extra_arm_m >= 0.0))
      throw std::runtime_error(where + ": margins.plan_extra_arm must be finite and >= 0");
  }
  c.contact_points = boolean(root, "contact_points", c.contact_points, where);
  c.contact_band_m = number(root, "contact_band_m", c.contact_band_m, where);
  c.clearance_target_m = number(root, "clearance_target_m", c.clearance_target_m, where);
  c.speed_fraction = number(root, "speed_fraction", c.speed_fraction, where);
  c.tight_speed_scale = number(root, "tight_speed_scale", c.tight_speed_scale, where);
  if (root.contains("weights")) {
    const auto & w = root.at("weights");
    only(w, {"progress", "contour", "goal_position", "goal_heading", "clearance", "comfort", "comfort_free", "smooth_base",
             "smooth_arm", "skid", "passage_lead", "goal_contour", "passage_clearance", "slack", "slack_quadratic"},
         where + ": weights");
    auto & o = c.weights;
    o.progress = number(w, "progress", o.progress, where);
    o.contour = number(w, "contour", o.contour, where);
    o.goal_position = number(w, "goal_position", o.goal_position, where);
    o.goal_heading = number(w, "goal_heading", o.goal_heading, where);
    o.clearance = number(w, "clearance", o.clearance, where);
    o.comfort = number(w, "comfort", o.comfort, where);
    o.comfort_free = number(w, "comfort_free", o.comfort_free, where);
    o.smooth_base = number(w, "smooth_base", o.smooth_base, where);
    o.smooth_arm = number(w, "smooth_arm", o.smooth_arm, where);
    o.skid = number(w, "skid", o.skid, where);
    o.passage_lead = number(w, "passage_lead", o.passage_lead, where);
    o.goal_contour = number(w, "goal_contour", o.goal_contour, where);
    if (!(std::isfinite(o.goal_contour) && o.goal_contour >= 0.0))
      throw std::runtime_error(where + ": weights.goal_contour must be finite and >= 0");
    if (!(std::isfinite(o.passage_lead) && o.passage_lead >= 0.0))
      throw std::runtime_error(where + ": weights.passage_lead must be finite and >= 0");
    o.passage_clearance = number(w, "passage_clearance", o.passage_clearance, where);
    if (!(std::isfinite(o.passage_clearance) && o.passage_clearance >= 0.0))
      throw std::runtime_error(where + ": weights.passage_clearance must be finite and >= 0");
    o.slack = number(w, "slack", o.slack, where);
    o.slack_quadratic = number(w, "slack_quadratic", o.slack_quadratic, where);
  }
  if (root.contains("scp")) {
    const auto & s = root.at("scp");
    only(s, {"max_iter", "trust_init", "trust_min", "trust_max", "step_tol", "merit_tol"}, where + ": scp");
    auto & o = c.scp;
    o.max_iter = integer(s, "max_iter", o.max_iter, where);
    o.trust_init = number(s, "trust_init", o.trust_init, where);
    o.trust_min = number(s, "trust_min", o.trust_min, where);
    o.trust_max = number(s, "trust_max", o.trust_max, where);
    o.step_tol = number(s, "step_tol", o.step_tol, where);
    o.merit_tol = number(s, "merit_tol", o.merit_tol, where);
  }
  c.slack_feasible_m = number(root, "slack_feasible_m", c.slack_feasible_m, where);
  c.homotopy_hysteresis = number(root, "homotopy_hysteresis", c.homotopy_hysteresis, where);
  c.side_hysteresis = number(root, "side_hysteresis", c.side_hysteresis, where);
  c.solve_cap_s = number(root, "solve_cap_s", c.solve_cap_s, where);
  c.full_multistart_period_s = number(root, "full_multistart_period_s", c.full_multistart_period_s, where);
  c.seeds_per_cycle = integer(root, "seeds_per_cycle", c.seeds_per_cycle, where);
  if (c.seeds_per_cycle < 0) throw std::runtime_error(where + ": seeds_per_cycle must not be negative");
  c.parallel_seeds = integer(root, "parallel_seeds", c.parallel_seeds, where);
  if (c.parallel_seeds < 1) throw std::runtime_error(where + ": parallel_seeds must be at least 1");
  c.sample_ds = number(root, "sample_ds", c.sample_ds, where);
  c.sample_dyaw = number(root, "sample_dyaw", c.sample_dyaw, where);
  c.sample_dt = number(root, "sample_dt", c.sample_dt, where);
  if (!(c.sample_dt >= 0.0)) throw std::runtime_error(where + ": sample_dt must be >= 0 (0: off)");
  if (root.contains("goal_taper")) {
    const auto & v = root.at("goal_taper");
    if (!v.is_string() || (v.get<std::string>() != "linear" && v.get<std::string>() != "decel"))
      throw std::runtime_error(where + ": goal_taper must be linear or decel");
    c.goal_taper = v.get<std::string>() == "decel" ? mpc::GoalTaper::Decel : mpc::GoalTaper::Linear;
  }
  c.goal_taper_decel_share = number(root, "goal_taper_decel_share", c.goal_taper_decel_share, where);
  if (!(c.goal_taper_decel_share > 0.0 && c.goal_taper_decel_share <= 1.0))
    throw std::runtime_error(where + ": goal_taper_decel_share must be in (0, 1]");
  if (root.contains("passage")) {  // Passage commitment
    const auto & m = root.at("passage");
    only(m, {"commitment", "commit_m", "lead_s", "inside_side_seed", "inside_side_rule", "edge_pose", "edge_seed", "lead_edge", "clearance_m",
             "retry_passable_seed", "tilt_seeds", "tilt_seed_gain_m"},
         where + ": passage");
    if (m.contains("edge_pose") && !m.at("edge_pose").is_null()) {
      const auto & e = m.at("edge_pose");
      if (!e.is_array() || e.size() != 6) throw std::runtime_error(where + ": passage.edge_pose must list six joint values");
      Joints q;
      for (int j = 0; j < 6; ++j) {
        if (!e[j].is_number() || !std::isfinite(e[j].get<double>()))
          throw std::runtime_error(where + ": passage.edge_pose entries must be numbers");
        q(j) = e[j].get<double>();
      }
      c.edge_pose = q;
    }
    // the tilt seeds (pose seeds, so not the incumbent's name)
    c.tilt_seeds = strings(m, "tilt_seeds", c.tilt_seeds, where + ": passage");
    if (std::find(c.tilt_seeds.begin(), c.tilt_seeds.end(), "previous") != c.tilt_seeds.end())
      throw std::runtime_error(where + ": passage.tilt_seeds lists pose seeds (previous is the incumbent)");
    c.tilt_seed_gain_m = number(m, "tilt_seed_gain_m", c.tilt_seed_gain_m, where);
    if (!(std::isfinite(c.tilt_seed_gain_m) && c.tilt_seed_gain_m >= 0.0))
      throw std::runtime_error(where + ": passage.tilt_seed_gain_m must be finite and >= 0");
    c.edge_seed = boolean(m, "edge_seed", c.edge_seed, where);
    c.lead_edge = boolean(m, "lead_edge", c.lead_edge, where);
    if ((c.edge_seed || c.lead_edge) && !c.edge_pose)
      throw std::runtime_error(where + ": passage.edge_seed and passage.lead_edge need passage.edge_pose");
    c.inside_side_seed = boolean(m, "inside_side_seed", c.inside_side_seed, where);
    c.inside_side_rule = boolean(m, "inside_side_rule", c.inside_side_rule, where);
    c.passage_commitment = boolean(m, "commitment", c.passage_commitment, where);
    // a passage is built only with the commitment: without it no tilt seed is ever offered
    if (!c.tilt_seeds.empty() && !c.passage_commitment)
      throw std::runtime_error(where + ": passage.tilt_seeds needs passage.commitment");
    c.commit_m = number(m, "commit_m", c.commit_m, where);
    if (!(std::isfinite(c.commit_m) && c.commit_m > 0.0))
      throw std::runtime_error(where + ": passage.commit_m must be finite and > 0");
    c.lead_s = number(m, "lead_s", c.lead_s, where);
    if (!(std::isfinite(c.lead_s) && c.lead_s > 0.0)) throw std::runtime_error(where + ": passage.lead_s must be finite and > 0");
    c.passage_clearance_m = number(m, "clearance_m", c.passage_clearance_m, where);
    if (!(std::isfinite(c.passage_clearance_m) && c.passage_clearance_m > c.arm_margin_m))
      throw std::runtime_error(where + ": passage.clearance_m must be finite and above margins.arm");
    c.retry_passable_seed = boolean(m, "retry_passable_seed", c.retry_passable_seed, where);
  }
  if (root.contains("torque_limits_nm")) {
    const auto & t = root.at("torque_limits_nm");
    if (!t.is_array() || t.size() != 6) throw std::runtime_error(where + ": torque_limits_nm must list six values");
    for (int j = 0; j < 6; ++j) {
      if (t[j].is_null()) c.torque_limits_nm(j) = std::numeric_limits<double>::infinity();
      else if (t[j].is_number() && t[j].get<double>() > 0.0) c.torque_limits_nm(j) = t[j].get<double>();
      else throw std::runtime_error(where + ": torque_limits_nm entries must be positive numbers or null");
    }
  }
  c.seeds = strings(root, "seeds", c.seeds, where);
  if (root.contains("qp_backend")) {
    if (!root.at("qp_backend").is_string()) throw std::runtime_error(where + ": qp_backend must be a string");
    c.qp_backend = root.at("qp_backend").get<std::string>();
  }
  c.qp_tolerance = number(root, "qp_tolerance", c.qp_tolerance, where);
  c.pan_limit_rad = number(root, "pan_limit_rad", c.pan_limit_rad, where);
  if (!(std::isfinite(c.pan_limit_rad) && c.pan_limit_rad >= 0.0))
    throw std::runtime_error(where + ": pan_limit_rad must be finite and >= 0 (0: off)");
  if (root.contains("workers")) {  // the worker policy
    const auto & m = root.at("workers");
    const std::string in = where + ": workers";
    only(m, {"policy", "clearance_m", "still_s", "wait_s", "detour_ratio", "detour_m", "reserve_ahead_s", "reserve_back_s",
             "still_speed_mps", "walk_speed_mps", "walk_s", "walk_m", "band_half_m", "reach_m", "slow_pass_scale",
             "slow_pass_m", "backoff_m", "backoff_speed_mps", "backoff_swing_rad", "backoff_swing_radps"},
         in);
    WorkerConfig & w = c.workers;
    w.policy = boolean(m, "policy", w.policy, in);
    w.clearance_m = number(m, "clearance_m", w.clearance_m, in);
    w.still_s = number(m, "still_s", w.still_s, in);
    w.wait_s = number(m, "wait_s", w.wait_s, in);
    w.detour_ratio = number(m, "detour_ratio", w.detour_ratio, in);
    w.detour_m = number(m, "detour_m", w.detour_m, in);
    w.reserve_ahead_s = number(m, "reserve_ahead_s", w.reserve_ahead_s, in);
    w.reserve_back_s = number(m, "reserve_back_s", w.reserve_back_s, in);
    w.still_speed_mps = number(m, "still_speed_mps", w.still_speed_mps, in);
    w.walk_speed_mps = number(m, "walk_speed_mps", w.walk_speed_mps, in);
    w.walk_s = number(m, "walk_s", w.walk_s, in);
    w.walk_m = number(m, "walk_m", w.walk_m, in);
    w.band_half_m = number(m, "band_half_m", w.band_half_m, in);
    w.reach_m = number(m, "reach_m", w.reach_m, in);
    w.slow_pass_scale = number(m, "slow_pass_scale", w.slow_pass_scale, in);
    w.slow_pass_m = number(m, "slow_pass_m", w.slow_pass_m, in);
    w.backoff_m = number(m, "backoff_m", w.backoff_m, in);
    w.backoff_speed_mps = number(m, "backoff_speed_mps", w.backoff_speed_mps, in);
    w.backoff_swing_rad = number(m, "backoff_swing_rad", w.backoff_swing_rad, in);
    w.backoff_swing_radps = number(m, "backoff_swing_radps", w.backoff_swing_radps, in);
    for (const double v : {w.clearance_m, w.still_s, w.wait_s, w.detour_ratio, w.detour_m, w.reserve_ahead_s, w.reserve_back_s,
                           w.still_speed_mps, w.walk_speed_mps, w.walk_s, w.walk_m, w.band_half_m, w.reach_m,
                           w.slow_pass_scale, w.slow_pass_m, w.backoff_m, w.backoff_speed_mps, w.backoff_swing_rad,
                           w.backoff_swing_radps})
      if (!(std::isfinite(v) && v >= 0.0)) throw std::runtime_error(in + ": values must be finite and >= 0");
    if (!(w.clearance_m >= c.arm_margin_m)) throw std::runtime_error(in + ": clearance_m must not be below margins.arm");
    if (!(w.slow_pass_scale > 0.0 && w.slow_pass_scale <= 1.0)) throw std::runtime_error(in + ": slow_pass_scale must be in (0, 1]");
    if (!(w.backoff_speed_mps > 0.0)) throw std::runtime_error(in + ": backoff_speed_mps must be above 0");
    if (!(w.backoff_swing_radps > 0.0)) throw std::runtime_error(in + ": backoff_swing_radps must be above 0");
    if (!(w.walk_speed_mps > w.still_speed_mps)) throw std::runtime_error(in + ": walk_speed_mps must be above still_speed_mps");
    if (!(w.band_half_m > 0.0 && w.reach_m > 0.0)) throw std::runtime_error(in + ": band_half_m and reach_m must be > 0");
  }
  if (!(c.rate_hz > 0.0) || !(c.collision_dt > 0.0) || !(c.torque_dt > 0.0) || !(c.solve_cap_s > 0.0) ||
      !(c.sample_ds > 0.0) || !(c.sample_dyaw > 0.0) || !(c.qp_tolerance > 0.0))
    throw std::runtime_error(where + ": rates, sample times, the solve cap and the QP tolerance must be positive");
  if (!(c.contact_band_m >= 0.0)) throw std::runtime_error(where + ": contact_band_m must not be negative");
  // A sample time that does not divide the horizon (or the torque interval) would shorten the last interval silently.
  auto multiple = [](double a, double b) { return std::abs(a / b - std::round(a / b)) < 1e-9 && std::round(a / b) >= 1; };
  if (!multiple(c.bezier.horizon_s, c.collision_dt) || !multiple(c.torque_dt, c.collision_dt))
    throw std::runtime_error(where + ": bezier.horizon_s and torque_dt must be whole multiples of collision_dt");
  if (!(c.speed_fraction > 0.0 && c.speed_fraction <= 1.0))
    throw std::runtime_error(where + ": speed_fraction must be in (0, 1]");
  if (!(c.tight_speed_scale > 0.0 && c.tight_speed_scale <= 1.0))
    throw std::runtime_error(where + ": tight_speed_scale must be in (0, 1]");
  const auto & s = c.scp;
  if (!(s.trust_min > 0.0 && s.trust_min <= s.trust_init && s.trust_init <= s.trust_max) || s.max_iter < 1 ||
      !(s.step_tol > 0.0) || !(s.merit_tol > 0.0))
    throw std::runtime_error(where + ": scp needs 0 < trust_min <= trust_init <= trust_max, max_iter >= 1 and positive "
                                     "tolerances");
  const auto & w = c.weights;
  for (const double v : {w.progress, w.contour, w.goal_position, w.goal_heading, w.clearance, w.comfort, w.smooth_base, w.smooth_arm,
                         w.skid, w.slack, w.slack_quadratic})
    if (!(v >= 0.0) || !std::isfinite(v)) throw std::runtime_error(where + ": weights must be finite and >= 0");
  if (c.qp_backend != "hpipm" && c.qp_backend != "osqp" && c.qp_backend != "daqp")
    throw std::runtime_error(where + ": qp_backend must be hpipm, osqp or daqp, not " + c.qp_backend);
  // Side-by-side solves are checked with DAQP only (its result does not depend on what its worker
  // solved before; OSQP keeps its scaling between same-shaped solves; HPIPM is not checked)
  if (c.parallel_seeds > 1 && c.qp_backend != "daqp")
    throw std::runtime_error(where + ": parallel_seeds above 1 needs qp_backend daqp, not " + c.qp_backend);
  return c;
}
}  // namespace wholebody::medium
