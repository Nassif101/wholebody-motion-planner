// The medium problem: trajectories, cost, constraints and their linearization.
#include <gtest/gtest.h>

#include <unistd.h>

#include <cstdio>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <random>
#include <tuple>

#include <Eigen/Eigenvalues>
#include <Eigen/QR>

#include "medium_support.hpp"
#include "wholebody/medium/scp.hpp"

namespace
{
using namespace medium_test;

// A trajectory starting at `start` at rest whose parameters move it about `speed` m/s along +x (a least-squares fit of
// the x coordinate to x0 + speed t; every other coordinate holds still).
medium::Trajectory moving(const medium::MediumProblem & p, const mpc::State & start, double speed)
{
  Eigen::Matrix<double, 9, 1> rate = Eigen::Matrix<double, 9, 1>::Zero();
  rate(0) = speed;
  const medium::Trajectory rest = p.from_parameters(start, rate, Eigen::MatrixXd::Zero(p.coordinates(), p.basis().free_parameters()));
  // Fit x(t) = x0 + speed t at the samples: minimise |S M p + S c0 - target|.
  const int K = p.samples();
  Eigen::MatrixXd SM(K, p.basis().free_parameters());
  Eigen::VectorXd r(K);
  for (int k = 0; k < K; ++k) {
    const Eigen::RowVectorXd b = p.basis().basis(p.sample_time(k), 0);
    SM.row(k) = b * p.basis().map();
    r(k) = start(0) + speed * p.sample_time(k) - b.dot(rest.control_points.row(0).transpose());
  }
  Eigen::MatrixXd params = Eigen::MatrixXd::Zero(p.coordinates(), p.basis().free_parameters());
  params.row(0) = SM.colPivHouseholderQr().solve(r).transpose();
  return p.from_parameters(start, rate, params);
}

medium::RouteTask task_on(const mpc::Route & route)
{
  medium::RouteTask t;
  t.route = &route;
  t.goal_s = route.length();
  t.goal_yaw = 0.0;
  t.s0 = 0.0;
  return t;
}

TEST(MediumConfig, DefaultsLoad)
{
  const medium::MediumConfig c = medium::load_medium_config(share() + "/config/medium.yaml");
  const medium::MediumConfig d;
  // the profile that a slow host keeps up with: 2.5 Hz with twice the cap; the
  // design rate, 5 Hz, is medium_5hz.yaml (a faster host)
  EXPECT_DOUBLE_EQ(c.rate_hz, 2.5);
  EXPECT_EQ(c.bezier.degree, 3);
  EXPECT_EQ(c.bezier.segments, 6);  // (6 joints, 6 segments, 15 iterations); 4 rang at stops
  EXPECT_DOUBLE_EQ(c.bezier.horizon_s, 8.0);
  EXPECT_EQ(c.bezier.continuity, 2);
  EXPECT_EQ(c.arm_joints, d.arm_joints);
  EXPECT_EQ(c.arm_joints.size(), 6u);
  EXPECT_DOUBLE_EQ(c.collision_dt, 0.16);  // the horizon's whole fraction nearest 0.15
  EXPECT_DOUBLE_EQ(c.base_margin_m, 0.12);
  EXPECT_DOUBLE_EQ(c.arm_margin_m, 0.05);
  EXPECT_FALSE(c.contact_points);  // available, off for now
  EXPECT_DOUBLE_EQ(c.contact_band_m, 0.02);
  EXPECT_DOUBLE_EQ(c.clearance_target_m, 0.25);
  EXPECT_DOUBLE_EQ(c.tight_speed_scale, 0.5);
  EXPECT_DOUBLE_EQ(c.weights.clearance, 8.0);  // 20 stalled the plans in a door
  EXPECT_DOUBLE_EQ(c.weights.comfort_free, 5.0);  // 0.5 and 2 let the pan drift (a swing-side switch)
  EXPECT_DOUBLE_EQ(c.homotopy_hysteresis, 0.15);
  EXPECT_DOUBLE_EQ(c.side_hysteresis, 0.5);  // at a gate beside a shelf 0.15 still switched sides
  EXPECT_DOUBLE_EQ(c.solve_cap_s, 0.28);  // 70 % of the period, as 0.14 s at 5 Hz
  EXPECT_DOUBLE_EQ(c.full_multistart_period_s, 2.0);
  EXPECT_DOUBLE_EQ(c.sample_ds, 0.1);
  EXPECT_DOUBLE_EQ(c.slack_feasible_m, 0.001);
  EXPECT_EQ(c.scp.max_iter, 15);
  EXPECT_TRUE(std::isinf(c.torque_limits_nm(0)));
  // 60 % of the URDF efforts (160, 90, 40, 30, 20 N m)
  EXPECT_DOUBLE_EQ(c.torque_limits_nm(1), 96.0);
  EXPECT_DOUBLE_EQ(c.torque_limits_nm(2), 54.0);
  EXPECT_DOUBLE_EQ(c.torque_limits_nm(3), 24.0);
  EXPECT_DOUBLE_EQ(c.torque_limits_nm(4), 18.0);
  EXPECT_DOUBLE_EQ(c.torque_limits_nm(5), 12.0);
  EXPECT_EQ(c.seeds, d.seeds);
  EXPECT_EQ(c.qp_backend, "daqp");     // the fastest of the three here
  EXPECT_DOUBLE_EQ(c.torque_dt, 0.16);  // every sample
  EXPECT_DOUBLE_EQ(c.speed_fraction, d.speed_fraction);
  EXPECT_DOUBLE_EQ(c.qp_tolerance, 1e-6);
  EXPECT_DOUBLE_EQ(c.weights.progress, d.weights.progress);
  EXPECT_DOUBLE_EQ(c.weights.skid, 5000.0);  // The struct's 50 slid at passages
  EXPECT_DOUBLE_EQ(d.weights.skid, 50.0);
  EXPECT_DOUBLE_EQ(c.weights.slack, d.weights.slack);
  EXPECT_DOUBLE_EQ(c.scp.trust_init, d.scp.trust_init);
  EXPECT_DOUBLE_EQ(c.scp.merit_tol, d.scp.merit_tol);
}

TEST(MediumConfig, InconsistentValuesThrow)
{
  const auto dir = std::filesystem::temp_directory_path();
  int i = 0;
  for (const char * text : {"scp:\n  trust_init: 5.0\n  trust_max: 2.0\n", "weights:\n  comfort: -1.0\n",
                            "speed_fraction: 1.5\n", "torque_dt: 0.25\n", "qp_backend: qpoases\n"}) {
    const auto path = dir / ("medium_bad_" + std::to_string(i++) + "_" + std::to_string(::getpid()) + ".yaml");
    std::ofstream(path) << text;
    EXPECT_THROW(medium::load_medium_config(path.string()), std::runtime_error) << text;
  }
}

TEST(MediumConfig, SideHysteresisLoadsAndDefaultsToTheHomotopyOne)
{
  // side_hysteresis: a plan on the other swing side than the last published one must be this much cheaper (a side
  // switch mid-approach is a full arm swing); absent (< 0) the homotopy hysteresis applies
  EXPECT_LT(medium::MediumConfig{}.side_hysteresis, 0.0);
  const auto path = std::filesystem::temp_directory_path() / ("medium_side_" + std::to_string(::getpid()) + ".yaml");
  std::ofstream(path) << "side_hysteresis: 0.4\n";
  EXPECT_DOUBLE_EQ(medium::load_medium_config(path.string()).side_hysteresis, 0.4);
}

TEST(MediumConfig, SampleDtLoadsOffByDefaultAndRefusesANegativeValue)
{
  // Samples also by time (the MPC's trajectory index); 0 = off (the struct's default, arc and yaw
  // samples only); the shipped profiles 0.2 with skid 5000
  EXPECT_DOUBLE_EQ(medium::MediumConfig{}.sample_dt, 0.0);
  for (const char * name : {"medium.yaml", "medium_5hz.yaml", "medium_4joint.yaml"}) {
    const auto c = medium::load_medium_config(share() + "/config/" + name);
    EXPECT_DOUBLE_EQ(c.sample_dt, 0.2) << name;
    EXPECT_DOUBLE_EQ(c.weights.skid, 5000.0) << name;
  }
  const auto dir = std::filesystem::temp_directory_path();
  const auto good = dir / ("medium_dt_" + std::to_string(::getpid()) + ".yaml");
  std::ofstream(good) << "sample_dt: 0.2\n";
  EXPECT_DOUBLE_EQ(medium::load_medium_config(good.string()).sample_dt, 0.2);
  const auto bad = dir / ("medium_dt_bad_" + std::to_string(::getpid()) + ".yaml");
  std::ofstream(bad) << "sample_dt: -0.1\n";
  EXPECT_THROW(medium::load_medium_config(bad.string()), std::runtime_error);
}

TEST(MediumConfig, PlanExtraArmLoadsOffByDefaultAndRefusesANegativeValue)
{
  // Margins.plan_extra_arm (the medium planner's collision rows at arm + this), 0 in the shipped profiles
  EXPECT_DOUBLE_EQ(medium::MediumConfig{}.plan_extra_arm_m, 0.0);
  EXPECT_DOUBLE_EQ(medium::load_medium_config(share() + "/config/medium.yaml").plan_extra_arm_m, 0.0);
  const auto dir = std::filesystem::temp_directory_path();
  const auto good = dir / ("medium_extra_" + std::to_string(::getpid()) + ".yaml");
  std::ofstream(good) << "margins:\n  plan_extra_arm: 0.02\n";
  EXPECT_DOUBLE_EQ(medium::load_medium_config(good.string()).plan_extra_arm_m, 0.02);
  const auto bad = dir / ("medium_extra_bad_" + std::to_string(::getpid()) + ".yaml");
  std::ofstream(bad) << "margins:\n  plan_extra_arm: -0.01\n";
  EXPECT_THROW(medium::load_medium_config(bad.string()), std::runtime_error);
}

TEST(MediumConfig, ParallelSeedsLoadsAndRefusesBadValues)
{
  // parallel_seeds (1: one after another), at least 1, above 1 with DAQP only (the OSQP backend keeps its
  // scaling between same-shaped solves)
  EXPECT_EQ(medium::MediumConfig{}.parallel_seeds, 1);
  for (const char * name : {"medium.yaml", "medium_5hz.yaml", "medium_4joint.yaml"}) {
    const std::string path = share() + "/config/" + name;
    EXPECT_EQ(medium::load_medium_config(path).parallel_seeds, 1) << name;
    std::stringstream text;
    text << std::ifstream(path).rdbuf();
    EXPECT_NE(text.str().find("\nparallel_seeds: 1"), std::string::npos) << name << " names the key";
  }
  const auto dir = std::filesystem::temp_directory_path();
  auto load = [&](const std::string & name, const std::string & text) {
    const auto path = dir / (name + "_" + std::to_string(::getpid()) + ".yaml");
    std::ofstream(path) << text;
    return medium::load_medium_config(path.string());
  };
  EXPECT_EQ(load("medium_parallel_4", "parallel_seeds: 4\n").parallel_seeds, 4);
  EXPECT_THROW(load("medium_parallel_0", "parallel_seeds: 0\n"), std::runtime_error);
  EXPECT_THROW(load("medium_parallel_osqp", "parallel_seeds: 4\nqp_backend: osqp\n"), std::runtime_error);
  EXPECT_THROW(load("medium_parallel_hpipm", "parallel_seeds: 2\nqp_backend: hpipm\n"), std::runtime_error);
  EXPECT_EQ(load("medium_serial_osqp", "parallel_seeds: 1\nqp_backend: osqp\n").parallel_seeds, 1);
}

// The workers block (the worker policy's switch and values; off by default).
TEST(MediumConfig, LoadsTheWorkersBlock)
{
  const medium::WorkerConfig d = medium::MediumConfig{}.workers;
  EXPECT_FALSE(d.policy);
  EXPECT_DOUBLE_EQ(d.clearance_m, 0.4);
  EXPECT_DOUBLE_EQ(d.still_s, 2.0);
  EXPECT_DOUBLE_EQ(d.wait_s, 10.0);
  EXPECT_DOUBLE_EQ(d.detour_ratio, 0.25);
  EXPECT_DOUBLE_EQ(d.detour_m, 5.0);
  EXPECT_DOUBLE_EQ(d.reserve_ahead_s, 3.0);
  EXPECT_DOUBLE_EQ(d.reserve_back_s, 1.0);
  EXPECT_DOUBLE_EQ(d.still_speed_mps, 0.15);
  EXPECT_DOUBLE_EQ(d.walk_speed_mps, 0.3);
  EXPECT_DOUBLE_EQ(d.walk_s, 0.5);
  EXPECT_DOUBLE_EQ(d.walk_m, 0.3);
  EXPECT_DOUBLE_EQ(d.band_half_m, 0.385);
  EXPECT_DOUBLE_EQ(d.reach_m, 6.0);
  EXPECT_DOUBLE_EQ(d.slow_pass_scale, 0.5);
  EXPECT_DOUBLE_EQ(d.slow_pass_m, 1.0);
  EXPECT_DOUBLE_EQ(d.backoff_m, 0.0);  // a config that does not name it backs off from no one
  EXPECT_DOUBLE_EQ(d.backoff_speed_mps, 0.15);
  EXPECT_DOUBLE_EQ(d.backoff_swing_rad, 0.0);  // nor swings the arm
  EXPECT_DOUBLE_EQ(d.backoff_swing_radps, 0.2);
  // every shipped profile names the block, on (the 4-joint
  // profile too, so that the three stay in step); a config that does not name it has the policy off (above)
  for (const char * name : {"medium.yaml", "medium_5hz.yaml", "medium_4joint.yaml"}) {
    const std::string path = share() + "/config/" + name;
    const medium::WorkerConfig w = medium::load_medium_config(path).workers;
    EXPECT_TRUE(w.policy) << name;
    EXPECT_DOUBLE_EQ(w.clearance_m, 0.4) << name;
    EXPECT_DOUBLE_EQ(w.wait_s, 10.0) << name;
    EXPECT_DOUBLE_EQ(w.backoff_m, 0.6) << name;  // the back-off
    EXPECT_DOUBLE_EQ(w.backoff_speed_mps, 0.15) << name;
    EXPECT_DOUBLE_EQ(w.backoff_swing_rad, 0.3) << name;  // the swing before the back-off
    EXPECT_DOUBLE_EQ(w.backoff_swing_radps, 0.2) << name;
    std::stringstream text;
    text << std::ifstream(path).rdbuf();
    EXPECT_NE(text.str().find("\nworkers:\n  policy: true"), std::string::npos) << name;
  }
  const auto dir = std::filesystem::temp_directory_path();
  auto load = [&](const std::string & name, const std::string & text) {
    const auto path = dir / (name + "_" + std::to_string(::getpid()) + ".yaml");
    std::ofstream(path) << text;
    return medium::load_medium_config(path.string());
  };
  const medium::WorkerConfig w = load("medium_workers", "workers:\n  policy: true\n  clearance_m: 0.5\n  wait_s: 12.0\n  reach_m: 4.0\n").workers;
  EXPECT_TRUE(w.policy);
  EXPECT_DOUBLE_EQ(w.clearance_m, 0.5);
  EXPECT_DOUBLE_EQ(w.wait_s, 12.0);
  EXPECT_DOUBLE_EQ(w.reach_m, 4.0);
  EXPECT_DOUBLE_EQ(w.still_s, 2.0);  // the others keep their defaults
  // values that make no sense: a clearance below the medium planner's arm margin, a slow pass that speeds up, walking
  // slower than still
  EXPECT_THROW(load("medium_workers_c", "workers:\n  clearance_m: 0.01\n"), std::runtime_error);
  EXPECT_THROW(load("medium_workers_s", "workers:\n  slow_pass_scale: 1.5\n"), std::runtime_error);
  EXPECT_THROW(load("medium_workers_b", "workers:\n  backoff_speed_mps: 0.0\n"), std::runtime_error);
  EXPECT_THROW(load("medium_workers_c", "workers:\n  backoff_m: -0.1\n"), std::runtime_error);
  EXPECT_THROW(load("medium_workers_d", "workers:\n  backoff_swing_rad: -0.1\n"), std::runtime_error);
  EXPECT_THROW(load("medium_workers_e", "workers:\n  backoff_swing_radps: 0.0\n"), std::runtime_error);
  // Keys that do not exist
  EXPECT_THROW(load("medium_workers_pr", "workers:\n  panel_range_m: 1.0\n"), std::runtime_error);
  EXPECT_THROW(load("medium_workers_pw", "workers:\n  panel_weight: 0.0\n"), std::runtime_error);
  EXPECT_THROW(load("medium_workers_w", "workers:\n  walk_speed_mps: 0.1\n"), std::runtime_error);
  EXPECT_THROW(load("medium_workers_t", "workers:\n  still_s: -1.0\n"), std::runtime_error);
}

TEST(MediumConfig, RejectsAnUnknownWorkersKey)
{
  const auto path = std::filesystem::temp_directory_path() / ("medium_workers_unknown_" + std::to_string(::getpid()) + ".yaml");
  std::ofstream(path) << "workers:\n  clearence_m: 0.4\n";
  try {
    medium::load_medium_config(path.string());
    FAIL() << "no exception";
  } catch (const std::runtime_error & e) {
    EXPECT_NE(std::string(e.what()).find("clearence_m"), std::string::npos) << e.what();
  }
}

TEST(MediumConfig, UnknownKeyThrows)
{
  const auto path = std::filesystem::temp_directory_path() / ("medium_unknown_key_" + std::to_string(::getpid()) + ".yaml");
  std::ofstream(path) << "rate_hz: 5.0\nweights:\n  progres: 3.0\n";
  try {
    medium::load_medium_config(path.string());
    FAIL() << "no exception";
  } catch (const std::runtime_error & e) {
    EXPECT_NE(std::string(e.what()).find("progres"), std::string::npos) << e.what();
  }
}

TEST(Problem, FromParametersHoldsTheStartState)
{
  medium::MediumConfig c;
  c.arm_joints = {"shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_2_joint"};  // wrist_1 not planned
  const auto p = problem(c);
  const mpc::State start = state(1.0, -2.0, 0.3, pose("carry"));
  Eigen::Matrix<double, 9, 1> rate;
  rate << 0.2, 0.1, -0.05, 0.0, 0.1, -0.2, 0.0, 0.3, 0.0;
  std::mt19937 rng(1);
  std::normal_distribution<double> g(0.0, 0.3);
  Eigen::MatrixXd params(p.coordinates(), p.basis().free_parameters());
  for (int i = 0; i < params.size(); ++i) params(i) = g(rng);
  const medium::Trajectory t = p.from_parameters(start, rate, params);
  EXPECT_LT((p.state_at(t, 0) - start).norm(), 1e-10);
  const Eigen::Matrix<double, 9, 1> r0 = p.rate_at(t, 0);
  for (int i = 0; i < 3; ++i) EXPECT_NEAR(r0(i), rate(i), 1e-10);
  for (const int j : p.joints()) EXPECT_NEAR(r0(3 + j), rate(3 + j), 1e-10);
  EXPECT_LT((p.parameters(t) - params).norm(), 1e-10);
  // wrist_1 and wrist_3 are not planned: they stay at the start.
  EXPECT_DOUBLE_EQ(p.state_at(t, p.samples() - 1)(3 + 3), start(3 + 3));
}

TEST(Problem, ZeroParametersAreTheConstantVelocityCurve)
{
  // The curve the parameters deviate from: the start state continued at its rate (a straight line in each coordinate),
  // so a zero step keeps every joint where it is when it starts at rest.
  const auto p = problem();
  const mpc::State start = state(1.0, -2.0, 0.3, pose("carry"));
  Eigen::Matrix<double, 9, 1> rate = Eigen::Matrix<double, 9, 1>::Zero();
  rate(0) = 0.25;
  const medium::Trajectory t = p.from_parameters(start, rate, Eigen::MatrixXd::Zero(p.coordinates(), p.basis().free_parameters()));
  for (int k = 0; k < p.samples(); ++k) {
    const mpc::State x = p.state_at(t, k);
    EXPECT_NEAR(x(0), 1.0 + 0.25 * p.sample_time(k), 1e-9);
    EXPECT_NEAR((x.tail<7>() - start.tail<7>()).norm(), 0.0, 1e-9);
  }
  EXPECT_TRUE(p.hull_ok(t));
}

TEST(Problem, UnknownJointThrows)
{
  medium::MediumConfig c;
  c.arm_joints = {"shoulder_pan_joint", "elbow"};
  EXPECT_THROW(problem(c), std::invalid_argument);
}

TEST(Problem, CollisionRowsMatchFiniteDifferences)
{
  // A box ahead of the panel (carry pose, top 1.32 m): the panel and arm rows come within the activation distance. The
  // box and the robot are turned (generic witness points: with the panel's edge parallel to a face the distance has a
  // kink, where a central difference and the rows' one-sided gradient legitimately differ).
  const auto p = problem();
  const auto route = straight_route(0.0, 10.0);
  const auto world = world_of({{"box", Eigen::Vector3d(2.2, 0.2, 1.0), Eigen::Vector3d(0.3, 2.0, 2.0), 0.4}});
  const medium::Trajectory t = moving(p, state(0.0, 0.0, 0.1, pose("carry")), 0.3);
  const medium::MediumQp lin = p.linearize(t, task_on(route), world, 0.0, 1.0);
  mpc::CollisionConfig cc;
  cc.margin_m = p.config().arm_margin_m;
  cc.base_margin_m = p.config().base_margin_m;
  cc.contact_points = p.config().contact_points;
  const mpc::CollisionModel model(primitives(), cc);
  std::mt19937 rng(2);
  std::normal_distribution<double> g(0.0, 1.0);
  Eigen::VectorXd v(lin.parameters);
  for (int i = 0; i < v.size(); ++i) v(i) = g(rng);
  v.normalize();
  const double h = 1e-4;  // the GJK distance is accurate to about 1e-9 m (as test_collision in wholebody::mpc)
  int checked = 0, close = 0, corners = 0;
  for (size_t i = 0; i < lin.rows.size(); ++i) {
    const auto & info = lin.rows[i];
    if (info.kind != medium::RowKind::Collision) continue;
    if (info.collision.corner >= 0) {  // a hull point against the pair's plane: its own distance
      EXPECT_NEAR(lin.qp.lA(static_cast<int>(i)), info.collision.margin - info.collision.distance, 1e-12);
      ++corners;
      continue;
    }
    const double d0 = model.pair_distance(p.state_at(t, info.sample), info.collision, world, 0.0);
    const double up = model.pair_distance(p.state_at(p.apply(t, h * v), info.sample), info.collision, world, 0.0);
    const double down = model.pair_distance(p.state_at(p.apply(t, -h * v), info.sample), info.collision, world, 0.0);
    const double predicted = lin.qp.A.row(static_cast<int>(i)).head(lin.parameters).dot(v);
    // The mapping from the state to the parameters, exactly: the row is the MPC's state gradient times d state / d p.
    const mpc::State dx = (p.state_at(p.apply(t, h * v), info.sample) - p.state_at(p.apply(t, -h * v), info.sample)) / (2 * h);
    EXPECT_NEAR(predicted, info.collision.gradient.dot(dx), 1e-9) << "row " << i;
    // The true distance, within the MPC's gradient accuracy: FCL's GJK witness points lie up to about 1 cm from the
    // true ones on the panel box, so rotational derivatives are off by about 0.01 per radian (a property
    // of the rows; the merit uses exact distances).
    // (At a change of the closest feature, where the robot passes the box, the distance has a kink and the row's
    // one-sided gradient legitimately differs from a central difference: most rows, not every row.)
    close += std::abs(predicted - (up - down) / (2 * h)) <= 2e-2;
    // margin - d0 <= J dp + s
    EXPECT_NEAR(lin.qp.lA(static_cast<int>(i)), info.collision.margin - d0, 1e-9);
    EXPECT_DOUBLE_EQ(lin.qp.A(static_cast<int>(i), lin.parameters + medium::kCollisionSlack), 1.0);
    ++checked;
  }
  EXPECT_GT(checked, 20);
  EXPECT_GE(close, 0.9 * checked) << close << " of " << checked;
}

TEST(Problem, ContactPointsAddCornerRows)
{
  // With contact_points the pairs near the box also get rows at the panel's and the base's corners, each priced at its
  // own distance to the pair's plane (never nearer than the pair).
  medium::MediumConfig c;
  c.contact_points = true;
  const auto p = problem(c);
  const auto route = straight_route(0.0, 10.0);
  const auto world = world_of({{"box", Eigen::Vector3d(2.2, 0.2, 1.0), Eigen::Vector3d(0.3, 2.0, 2.0), 0.4}});
  const medium::Trajectory t = moving(p, state(0.0, 0.0, 0.1, pose("carry")), 0.3);
  const medium::MediumQp lin = p.linearize(t, task_on(route), world, 0.0, 1.0);
  int corners = 0;
  for (size_t i = 0; i < lin.rows.size(); ++i) {
    const auto & info = lin.rows[i];
    if (info.kind != medium::RowKind::Collision || info.collision.corner < 0) continue;
    EXPECT_NEAR(lin.qp.lA(static_cast<int>(i)), info.collision.margin - info.collision.distance, 1e-12);
    ++corners;
  }
  EXPECT_GT(corners, 0);
  const auto off = problem().linearize(t, task_on(route), world, 0.0, 1.0);
  for (const auto & info : off.rows) EXPECT_LT(info.collision.corner, 0);
}

TEST(Problem, TorqueRowsMatchFiniteDifferences)
{
  const auto p = problem();
  const auto route = straight_route(0.0, 10.0);
  const auto world = world_of({});
  mpc::State start = state(0.0, 0.0, 0.0, pose("carry"));
  Eigen::Matrix<double, 9, 1> rate = Eigen::Matrix<double, 9, 1>::Zero();
  rate(3 + 1) = 0.2;  // shoulder_lift moving
  const medium::Trajectory t = p.from_parameters(start, rate, Eigen::MatrixXd::Zero(p.coordinates(), p.basis().free_parameters()));
  const medium::MediumQp lin = p.linearize(t, task_on(route), world, 0.0, 1.0);
  std::mt19937 rng(3);
  std::normal_distribution<double> g(0.0, 1.0);
  Eigen::VectorXd v(lin.parameters);
  for (int i = 0; i < v.size(); ++i) v(i) = g(rng);
  const double eps = 1e-6;
  int checked = 0;
  for (size_t i = 0; i < lin.rows.size(); ++i) {
    const auto & info = lin.rows[i];
    if (info.kind != medium::RowKind::Torque) continue;
    const double tau0 = statics()->torque(p.state_at(t, info.sample).tail<6>())(info.joint);
    const double tau1 = statics()->torque(p.state_at(p.apply(t, eps * v), info.sample).tail<6>())(info.joint);
    // The rows are in fractions of the joint's limit (the shared slack is a fraction there).
    const double L = p.config().torque_limits_nm(info.joint);
    const double predicted = L * lin.qp.A.row(static_cast<int>(i)).head(lin.parameters).dot(eps * v);
    EXPECT_NEAR(predicted, tau1 - tau0, 1e-4 * eps * std::max(1.0, v.norm())) << "row " << i;
    ++checked;
  }
  EXPECT_GT(checked, 10);
}

TEST(Problem, SkidResidualZeroForStraightForwardMotion)
{
  const auto p = problem();
  const auto route = straight_route(0.0, 10.0);
  const auto world = world_of({});
  const medium::Trajectory t = moving(p, state(0.0, 0.0, 0.0, pose("carry")), 0.3);
  EXPECT_LT(p.cost_terms(t, task_on(route), world, 0.0).at("skid"), 1e-12);
  // Sideways (yaw +90 deg while moving along +x) pays it.
  const medium::Trajectory sideways = moving(p, state(0.0, 0.0, M_PI / 2, pose("carry")), 0.3);
  EXPECT_GT(p.cost_terms(sideways, task_on(route), world, 0.0).at("skid"), 1e-3);
}

TEST(Problem, ViolationsArePerKind)
{
  medium::MediumConfig c;
  c.torque_limits_nm(1) = 24.4;  // the shoulder limit level_extension exceeds
  const auto p = problem(c);
  const auto world = world_of({});
  const medium::Violations fine = p.violations(moving(p, state(0.0, 0.0, 0.0, pose("carry")), 0.2), world, 0.0);
  EXPECT_LT(fine.collision_m, 0.0 + 1e-9);
  EXPECT_LT(fine.speed_mps, 1e-9);
  EXPECT_LT(fine.torque, 1e-9);
  EXPECT_LT(fine.hull, 1e-9);
  // Reversing: the forward-only rows.
  const medium::Violations back = p.violations(moving(p, state(0.0, 0.0, 0.0, pose("carry")), -0.2), world, 0.0);
  EXPECT_NEAR(back.speed_mps, 0.2, 1e-6);
  EXPECT_NEAR(p.max_slack(moving(p, state(0.0, 0.0, 0.0, pose("carry")), -0.2), world, 0.0), 0.2, 1e-6);
  // level_extension: 95.7 N m at the shoulder against 24.4, as a fraction of the limit.
  const medium::Violations heavy = p.violations(moving(p, state(0.0, 0.0, 0.0, pose("level_extension")), 0.1), world, 0.0);
  EXPECT_NEAR(heavy.torque, (95.7 - 24.4) / 24.4, 0.01);
}

TEST(Problem, ViolationsNameTheDeepestRow)
{
  // The violating collision row with the largest margin - distance, as the merit's rows show it
  const auto p = problem();
  const auto world = world_of({{"box", Eigen::Vector3d(1.6, 0.2, 1.0), Eigen::Vector3d(0.3, 2.0, 2.0), 0.4}});
  const medium::Trajectory t = moving(p, state(0.0, 0.0, 0.1, pose("carry")), 0.3);
  medium::CollisionRows rows;
  p.merit(t, task_on(straight_route(0.0, 10.0)), world, 0.0, nullptr, &rows);
  const mpc::DistanceRow * deepest = nullptr;
  for (const auto & row : rows)
    if (row.stage > 0 && row.stage < p.samples() && (!deepest || row.margin - row.distance > deepest->margin - deepest->distance))
      deepest = &row;
  ASSERT_NE(deepest, nullptr);
  ASSERT_GT(deepest->margin - deepest->distance, 0.0) << "the case must violate";
  const medium::Violations v = p.violations(t, world, 0.0);
  EXPECT_EQ(v.deepest_obstacle, deepest->obstacle);
  EXPECT_EQ(v.deepest_obstacle, "box");
  EXPECT_EQ(v.deepest_link, mpc::link_name(deepest->link));
  EXPECT_DOUBLE_EQ(v.deepest_distance, deepest->distance);
  EXPECT_DOUBLE_EQ(v.deepest_t, deepest->stage * p.config().collision_dt);
  EXPECT_DOUBLE_EQ(v.collision_m, deepest->margin - deepest->distance);
}

TEST(Problem, ViolationsWithoutCollisionLeaveTheDeepestEmpty)
{
  const auto p = problem();
  const medium::Violations v = p.violations(moving(p, state(0.0, 0.0, 0.0, pose("carry")), 0.2), world_of({}), 0.0);
  EXPECT_LE(v.collision_m, 0.0);
  EXPECT_EQ(v.deepest_obstacle, "");
  EXPECT_EQ(v.deepest_link, "");
  EXPECT_TRUE(std::isnan(v.deepest_distance));
  EXPECT_TRUE(std::isnan(v.deepest_t));
}

TEST(Problem, TorqueSlackIsAFractionOfTheLimit)
{
  // The QP's slack and the merit's violation agree on the torque rows: with no room to move, the QP's slack is the
  // largest torque violation as a fraction of its limit (the other soft rows hold).
  const auto p = problem();
  const auto route = straight_route(0.0, 10.0);
  const medium::Trajectory t = moving(p, state(0.0, 0.0, 0.0, pose("level_extension")), 0.1);
  const medium::MediumQp lin = p.linearize(t, task_on(route), world_of({}), 0.0, 1e-9);
  const auto r = medium::make_dense_solver("daqp")->solve(lin.qp, nullptr);
  ASSERT_TRUE(r.ok) << r.status;
  EXPECT_NEAR(r.x(lin.parameters + medium::kTorqueSlack), p.violations(t, world_of({}), 0.0).torque, 1e-4);
}

TEST(Problem, SpeedRowsMatchFiniteDifferences)
{
  const auto p = problem();
  const auto route = straight_route(0.0, 10.0);
  const medium::Trajectory t = moving(p, state(0.0, 0.0, 0.2, pose("carry")), 0.2);
  const medium::MediumQp lin = p.linearize(t, task_on(route), world_of({}), 0.0, 1.0);
  std::mt19937 rng(5);
  std::normal_distribution<double> g(0.0, 1.0);
  Eigen::VectorXd v(lin.parameters);
  for (int i = 0; i < v.size(); ++i) v(i) = g(rng);
  v.normalize();
  const double h = 1e-5;
  auto speed = [&](const medium::Trajectory & tr, int k) {
    const mpc::State x = p.state_at(tr, k);
    const auto rate = p.rate_at(tr, k);
    return std::cos(x(2)) * rate(0) + std::sin(x(2)) * rate(1);
  };
  int checked = 0;
  for (size_t i = 0; i < lin.rows.size(); ++i) {
    if (lin.rows[i].kind != medium::RowKind::Speed) continue;
    const int k = lin.rows[i].sample;
    const double fd = (speed(p.apply(t, h * v), k) - speed(p.apply(t, -h * v), k)) / (2 * h);
    EXPECT_NEAR(lin.qp.A.row(static_cast<int>(i)).head(lin.parameters).dot(v), fd, 1e-6) << "sample " << k;
    ++checked;
  }
  EXPECT_EQ(checked, 2 * (p.samples() - 1));
}

TEST(Problem, ProgressPullIsBounded)
{
  // Standing still costs at most the speed deficit over the horizon (the MPC's progress term), not a lag that grows
  // with time (a reference running ahead pulled the MPC into a blocking obstacle, formulation.cpp).
  const auto p = problem();
  const auto route = straight_route(0.0, 50.0);
  const double v_nom = p.config().speed_fraction * limits().v_max;
  const auto still = p.cost_terms(moving(p, state(0.0, 0.0, 0.0, pose("carry")), 0.0), task_on(route), world_of({}), 0.0);
  EXPECT_LE(still.at("progress"), 0.5 * p.config().weights.progress * v_nom * v_nom * p.basis().horizon_s() * 1.001);
  const auto cruising =
    p.cost_terms(moving(p, state(0.0, 0.0, 0.0, pose("carry")), v_nom), task_on(route), world_of({}), 0.0);
  EXPECT_LT(cruising.at("progress"), 1e-9);
}

// The seeds' speed share is at most a slow zone's scale where the route
// runs through it, and unchanged elsewhere. No zone: the schedule as before.
TEST(Problem, SlowZoneCapsTheSpeedShare)
{
  const auto p = problem();
  const auto route = straight_route(0.0, 8.0);
  const auto start = state(0.0, 0.0, 0.0, pose("carry"));
  auto plain = task_on(route), slowed = task_on(route);
  slowed.slow.push_back({Eigen::Vector2d(1.25, 1.0), Eigen::Vector2d(0.25, 1.5), 0.5});  // the route's s 1.0-1.5
  p.schedule_speed(plain, start, world_of({}), 0.0);
  p.schedule_speed(slowed, start, world_of({}), 0.0);
  ASSERT_EQ(plain.speed_scale.size(), slowed.speed_scale.size());
  ASSERT_GE(plain.speed_scale.size(), 18u);  // the reach of a plan
  for (size_t i = 0; i < plain.speed_scale.size(); ++i) {
    const double s = plain.scale_s0 + plain.scale_ds * static_cast<double>(i);
    if (s > 1.0 + 1e-6 && s < 1.5 - 1e-6) {
      EXPECT_LE(slowed.speed_scale[i], 0.5 + 1e-12) << s;
      EXPECT_DOUBLE_EQ(plain.speed_scale[i], 1.0) << s;  // open space: the cap is the zone's doing
    } else if (s < 1.0 - 1e-6 || s > 1.5 + 1e-6) {
      EXPECT_DOUBLE_EQ(slowed.speed_scale[i], plain.speed_scale[i]) << s;
    }
  }
  EXPECT_DOUBLE_EQ(p.speed_scale(slowed, 1.2), 0.5);
  // a zone the route does not enter caps nothing; of two zones over a point the lower scale holds
  auto beside = task_on(route);
  beside.slow.push_back({Eigen::Vector2d(1.25, 3.0), Eigen::Vector2d(0.25, 0.5), 0.5});
  p.schedule_speed(beside, start, world_of({}), 0.0);
  EXPECT_EQ(beside.speed_scale, plain.speed_scale);
  slowed.slow.push_back({Eigen::Vector2d(1.1, 0.0), Eigen::Vector2d(0.06, 0.2), 0.25});
  p.schedule_speed(slowed, start, world_of({}), 0.0);
  EXPECT_DOUBLE_EQ(p.speed_scale(slowed, 1.1), 0.25);
  EXPECT_DOUBLE_EQ(p.speed_scale(slowed, 1.4), 0.5);
}

TEST(Problem, GoalHeadingRampsIn)
{
  // The goal heading's weight rises with closeness to the goal (no jump at kGoalHeadingM).
  const auto p = problem();
  const auto world = world_of({});
  auto at = [&](double goal_x) {
    const auto route = straight_route(0.0, goal_x);
    auto task = task_on(route);
    task.goal_yaw = 1.0;
    return p.cost_terms(moving(p, state(0.0, 0.0, 0.0, pose("carry")), 0.0), task, world, 0.0).at("goal_heading");
  };
  EXPECT_DOUBLE_EQ(at(5.0), 0.0);
  EXPECT_NEAR(at(mpc::kGoalHeadingM + 1e-6), at(mpc::kGoalHeadingM - 1e-6), 1e-4);
  EXPECT_GT(at(0.01), at(0.3));
}

TEST(Problem, StationaryRouteHasFiniteYawCostAndLinearizationAcrossTheWrap)
{
  const auto p = problem();
  const auto route = mpc::Route::stationary(Eigen::Vector2d(1.0, -2.0), -M_PI + 0.08);
  auto task = task_on(route);
  task.goal_yaw = -M_PI + 0.08;
  const auto start = state(1.0, -2.0, M_PI - 0.08, pose("carry"));
  const auto trajectory = p.from_parameters(start, Eigen::Matrix<double, 9, 1>::Zero(),
    Eigen::MatrixXd::Zero(p.coordinates(), p.basis().free_parameters()));
  p.schedule_speed(task, start, world_of({}), 0.0);
  const auto terms = p.cost_terms(trajectory, task, world_of({}), 0.0);
  for (const auto & [name, value] : terms) EXPECT_TRUE(std::isfinite(value)) << name;
  EXPECT_GT(terms.at("goal_heading"), 0.0);
  EXPECT_NEAR(terms.at("progress"), 0.0, 1e-12);
  const auto linearized = p.linearize(trajectory, task, world_of({}), 0.0, 1.0);
  EXPECT_TRUE(linearized.qp.H.allFinite());
  EXPECT_TRUE(linearized.qp.g.allFinite());
  EXPECT_TRUE(linearized.qp.A.allFinite());
  const int index = 2 * p.basis().free_parameters();  // first free parameter of yaw
  Eigen::VectorXd delta = Eigen::VectorXd::Zero(linearized.qp.g.size());
  delta(index) = 1e-5;
  const auto sum = [&](const medium::Trajectory & t) {
    double value = 0.0;
    for (const auto & term : p.cost_terms(t, task, world_of({}), 0.0)) value += term.second;
    return value;
  };
  const double derivative = (sum(p.apply(trajectory, delta)) - sum(p.apply(trajectory, -delta))) / 2e-5;
  EXPECT_NEAR(linearized.qp.g(index), derivative, 1e-4);
}

TEST(Problem, GoalPositionRampsIn)
{
  const auto p = problem();
  auto at = [&](double goal_x) {
    const auto route = straight_route(0.0, goal_x);
    return p.cost_terms(moving(p, state(0.0, 0.0, 0.0, pose("carry")), 0.0), task_on(route), world_of({}), 0.0)
      .at("goal_position");
  };
  EXPECT_DOUBLE_EQ(at(5.0), 0.0);
  EXPECT_NEAR(at(mpc::kProgressTaperM + 1e-6), at(mpc::kProgressTaperM - 1e-6), 1e-4);
  EXPECT_NEAR(at(0.5), 0.5 * p.config().weights.goal_position * 0.5 * 0.25, 1e-9);  // half the ramp, 0.5 m away
}

TEST(Problem, QpStepReducesAHullViolation)
{
  // A seed past a joint limit: the violated hull rows are elastic (their own slack) and the QP step moves back in.
  // shoulder_pan: no gravity torque, so the hull is the only violation.
  const auto p = problem();
  Joints past = pose("carry");
  past(0) = limits().q_max(0) + 0.05;
  const auto route = straight_route(0.0, 10.0);
  const medium::Trajectory t = moving(p, state(0, 0, 0, past), 0.2);
  // The start itself is fixed: move it back inside from the second control point on (the hull rows exclude the start).
  const medium::MediumQp lin = p.linearize(t, task_on(route), world_of({}), 0.0, 1.0);
  const auto r = medium::make_dense_solver("daqp")->solve(lin.qp, nullptr);
  ASSERT_TRUE(r.ok) << r.status;
  const medium::Trajectory next = p.apply(t, r.x.head(lin.parameters));
  EXPECT_LT(p.violations(next, world_of({}), 0.0).hull, 0.5 * p.violations(t, world_of({}), 0.0).hull);
  EXPECT_GT(p.merit(t, task_on(route), world_of({}), 0.0), p.merit(next, task_on(route), world_of({}), 0.0));
}

TEST(Problem, LinearizeReportsItsSplit)
{
  const auto p = problem();
  const auto route = straight_route(0.0, 10.0);
  const auto world = world_of({{"box", Eigen::Vector3d(2.2, 0.2, 1.0), Eigen::Vector3d(0.3, 2.0, 2.0), 0.4}});
  const medium::MediumQp lin = p.linearize(moving(p, state(0.0, 0.0, 0.1, pose("carry")), 0.2), task_on(route), world, 0.0, 1.0);
  const auto & t = lin.timing;
  EXPECT_GT(t.collision_s, 0.0);
  EXPECT_GT(t.torque_s, 0.0);
  EXPECT_GE(t.cost_s, 0.0);
  EXPECT_GE(t.assemble_s, 0.0);
  EXPECT_GT(t.total_s, 0.0);
  EXPECT_LE(t.collision_s + t.torque_s + t.cost_s + t.assemble_s, t.total_s * 1.001 + 1e-6);
}

TEST(Problem, TrustRegionAndSlackBounds)
{
  const auto p = problem();
  const auto route = straight_route(0.0, 10.0);
  const medium::MediumQp lin = p.linearize(moving(p, state(0, 0, 0, pose("carry")), 0.3), task_on(route), world_of({}), 0.0, 0.25);
  EXPECT_EQ(lin.qp.H.rows(), lin.parameters + medium::kSlacks);  // the parameter steps, then a slack per kind
  EXPECT_EQ(lin.parameters, p.coordinates() * p.basis().free_parameters());
  for (int i = 0; i < lin.parameters; ++i) {
    EXPECT_DOUBLE_EQ(lin.qp.lb(i), -0.25);
    EXPECT_DOUBLE_EQ(lin.qp.ub(i), 0.25);
  }
  for (int i = lin.parameters; i < lin.parameters + medium::kSlacks; ++i) {
    EXPECT_DOUBLE_EQ(lin.qp.lb(i), 0.0);
    EXPECT_TRUE(std::isinf(lin.qp.ub(i)));
  }
  // H positive definite (DAQP factorizes it).
  EXPECT_GT(Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(lin.qp.H).eigenvalues().minCoeff(), 0.0);
}

TEST(Problem, HullRowsBoundJointLimitsBetweenSamples)
{
  // The comfort pose beyond the elbow's upper limit pulls the QP step towards it; the hull rows stop the whole curve
  // at the limit, not only the samples.
  Joints beyond = pose("carry");
  beyond(2) = limits().q_max(2) + 1.0;
  medium::MediumConfig c;
  c.weights.comfort = 1e4;
  const medium::MediumProblem p(c, limits(), primitives(), mpc::CollisionConfig{}, statics(), beyond);
  Joints near = pose("carry");
  near(2) = limits().q_max(2) - 0.05;
  const auto route = straight_route(0.0, 10.0);
  const medium::Trajectory t = moving(p, state(0, 0, 0, near), 0.0);
  const medium::MediumQp lin = p.linearize(t, task_on(route), world_of({}), 0.0, 2.0);
  const auto r = medium::make_dense_solver("daqp")->solve(lin.qp, nullptr);
  ASSERT_TRUE(r.ok) << r.status;
  const medium::Trajectory next = p.apply(t, r.x.head(lin.parameters));
  EXPECT_TRUE(p.hull_ok(next));
  const int elbow = static_cast<int>(std::find(p.joints().begin(), p.joints().end(), 2) - p.joints().begin());
  double highest = -1e9;
  for (int i = 0; i <= 4000; ++i)
    highest = std::max(highest, p.basis().basis(p.basis().horizon_s() * i / 4000.0, 0).dot(next.control_points.row(3 + elbow).transpose()));
  EXPECT_LE(highest, limits().q_max(2) + 1e-6);
  EXPECT_GT(highest, limits().q_max(2) - 0.05);  // it did move towards the limit
}

TEST(Problem, ViolatedHardRowsKeepTheQpFeasible)
{
  // The nominal already past a joint limit: dp = 0 with the slacks is feasible.
  const auto p = problem();
  Joints past = pose("carry");
  past(2) = limits().q_max(2) + 0.02;
  const auto route = straight_route(0.0, 10.0);
  const medium::Trajectory t = moving(p, state(0, 0, 0, past), 0.2);
  EXPECT_FALSE(p.hull_ok(t));
  const medium::MediumQp lin = p.linearize(t, task_on(route), world_of({}), 0.0, 0.5);
  Eigen::VectorXd zero = Eigen::VectorXd::Constant(lin.parameters + medium::kSlacks, 1e3);  // large slacks satisfy every
  zero.head(lin.parameters).setZero();                                                    // soft and violated hull row
  const Eigen::VectorXd Ax = lin.qp.A * zero;
  for (int i = 0; i < Ax.size(); ++i) {
    EXPECT_GE(Ax(i), lin.qp.lA(i) - 1e-9) << "row " << i;
    EXPECT_LE(Ax(i), lin.qp.uA(i) + 1e-9) << "row " << i;
  }
}

TEST(Problem, QpGradientPredictsTheMeritChange)
{
  // Away from hinge kinks and with no violation, the QP's linear term is the exact merit gradient (Gauss-Newton:
  // J^T r), so a small step changes the merit by g . dp to first order.
  const auto p = problem();
  const auto route = straight_route(0.0, 10.0, 0.1);
  const auto world = world_of({{"box", Eigen::Vector3d(3.0, 0.9, 1.0), Eigen::Vector3d(0.3, 0.3, 2.0), 0.5}});
  // 0.2 m/s: well inside the speed rows (at the envelope's v_max a speed row sits on its bound, a kink of the merit).
  const medium::Trajectory t = moving(p, state(0.0, 0.0, 0.05, pose("carry")), 0.2);
  ASSERT_LT(p.max_slack(t, world, 0.0), 1e-9);
  const medium::MediumQp lin = p.linearize(t, task_on(route), world, 0.0, 1.0);
  std::mt19937 rng(4);
  std::normal_distribution<double> g(0.0, 1.0);
  Eigen::VectorXd v(lin.parameters);
  for (int i = 0; i < v.size(); ++i) v(i) = g(rng);
  v.normalize();
  const double eps = 1e-4;  // above the GJK distance noise in the clearance term
  const double m0 = p.merit(t, task_on(route), world, 0.0);
  const double m1 = p.merit(p.apply(t, eps * v), task_on(route), world, 0.0);
  const double m2 = p.merit(p.apply(t, -eps * v), task_on(route), world, 0.0);
  const double fd = (m1 - m2) / (2 * eps);
  EXPECT_NEAR(lin.qp.g.head(lin.parameters).dot(v), fd, 1e-3 * std::max(1.0, std::abs(fd))) << "merit " << m0;
}
}  // namespace

TEST(Problem, FitRecoversATrajectoryFromItsSamples)
{
  // Samples of a representable trajectory (its yaw wrapped into (-pi, pi], as recorded states are) fit back to it:
  // any seed from recorded motion.
  const auto p = problem();
  std::mt19937 rng(5);
  std::normal_distribution<double> g(0.0, 0.3);
  Eigen::MatrixXd params(p.coordinates(), p.basis().free_parameters());
  for (int i = 0; i < params.size(); ++i) params(i) = g(rng);
  mpc::State start = state(1.0, -2.0, 3.0, pose("carry"));  // near +pi: the samples wrap
  Eigen::Matrix<double, 9, 1> rate = Eigen::Matrix<double, 9, 1>::Zero();
  rate(0) = 0.2;
  rate(2) = 0.3;
  const medium::Trajectory truth = p.from_parameters(start, rate, params);
  std::vector<double> times;
  std::vector<mpc::State> states;
  for (double t = 0.0; t <= p.basis().horizon_s() + 1e-9; t += 0.02) {
    times.push_back(t);
    mpc::State x = p.state_at(truth, 0);
    const Eigen::VectorXd values = truth.control_points * p.basis().basis(t, 0).transpose();
    x.head<3>() = values.head<3>();
    x(2) = std::remainder(x(2), 2.0 * M_PI);
    const auto & names = p.config().arm_joints;
    for (size_t m = 0; m < names.size(); ++m) {
      const auto j = std::find(mpc::kArmJoints.begin(), mpc::kArmJoints.end(), names[m]) - mpc::kArmJoints.begin();
      x(3 + j) = values(3 + static_cast<int>(m));
    }
    states.push_back(x);
  }
  ASSERT_GT(std::abs(states.back()(2) - states.front()(2)), 1.0);  // wrapped somewhere along the way
  const medium::Trajectory fitted = p.fit(start, rate, times, states);
  EXPECT_LT((fitted.control_points - truth.control_points).cwiseAbs().maxCoeff(), 1e-6);
}

TEST(Problem, SpeedScheduleSlowsThroughATightPassage)
{
  // A 1.05 m door 1.6 m along a straight route (within a plan's reach); carry is wider than the door: the schedule is 1
  // at the start, the tight scale in the door and already below 1 before it (the window looks ahead); 1 everywhere
  // without obstacles.
  const auto p = problem();
  const auto route = straight_route(0.0, 10.0);
  auto post = [](const char * name, double y0, double y1) {
    return wb::Box{name, Eigen::Vector3d(1.6, 0.5 * (y0 + y1), 1.0), Eigen::Vector3d(0.2, y1 - y0, 2.0), 0.0};
  };
  const auto world = world_of({post("left", 0.525, 3.0), post("right", -3.0, -0.525)});
  medium::RouteTask task = task_on(route);
  const mpc::State measured = state(0.0, 0.0, 0.0, pose("carry"));
  p.schedule_speed(task, measured, world, 0.0);
  ASSERT_GT(task.speed_scale.size(), 16u);
  EXPECT_DOUBLE_EQ(task.scale_s0, 0.0);
  EXPECT_NEAR(p.speed_scale(task, 1.6), p.config().tight_speed_scale, 1e-12);
  EXPECT_LT(p.speed_scale(task, 1.2), 1.0);
  EXPECT_GT(p.speed_scale(task, 0.0), p.speed_scale(task, 1.6));
  EXPECT_DOUBLE_EQ(p.speed_scale(task, 100.0), task.speed_scale.back());
  medium::RouteTask open = task_on(route);
  p.schedule_speed(open, measured, world_of({}), 0.0);
  for (const double v : open.speed_scale) EXPECT_DOUBLE_EQ(v, 1.0);
}

TEST(Problem, TheSpeedSchedulePlacesAMoverWhereItIsWhenTheRobotArrives)
{
  // a route sample's movers where they are when the robot reaches it at the
  // nominal speed (0.24 m/s). A fast mover crossing the route 1.3 m ahead (6 m/s, on the route at 1.67 s) is there when
  // the robot reaches s = 0.4 and well clear of the route at every other sample's time (its 2 s cap leaves it 2 m off):
  // the schedule is tight from the start (its window looks 0.6 m ahead) and 1 from s = 1.1 on. With the samples placed
  // collision_dt apart (0.1 m each: the old timing) it stood on the route for the samples at 0.8 and 0.9 m instead.
  // Mutant: the old timing
  const auto p = problem();
  const auto route = straight_route(0.0, 10.0);
  const double v_nom = p.config().speed_fraction * limits().v_max;
  const double crossing = 0.4 / v_nom;
  mpc::World world;
  const Eigen::Vector3d size(0.5, 0.5, 1.8);
  world.update_mover("worker", Eigen::Vector2d(1.3, -6.0 * (crossing + 0.1)), size, -0.1);  // +6 m/s along y
  world.update_mover("worker", Eigen::Vector2d(1.3, -6.0 * crossing), size, 0.0);
  medium::RouteTask task = task_on(route);
  p.schedule_speed(task, state(0.0, 0.0, 0.0, pose("carry")), world, 0.0);
  EXPECT_LT(p.speed_scale(task, 0.0), 1.0) << "the robot reaches the crossing at s = 0.4 as the mover does";
  EXPECT_DOUBLE_EQ(p.speed_scale(task, 1.1), 1.0) << "the mover is gone by then";
  EXPECT_DOUBLE_EQ(p.speed_scale(task, 1.5), 1.0);
}

TEST(Problem, PlanningMarginWidensOnlyTheCollisionRows)
{
  // Margins.plan_extra_arm widens the arm and panel margin in the medium planner's collision rows only; the
  // violation at the MPC's margin (collision_mpc_m) and the speed and comfort schedules stay as without it
  medium::MediumConfig wide;
  wide.plan_extra_arm_m = 0.02;
  const auto p0 = problem(), p2 = problem(wide);
  // a slab over the robot from 0.9 m up that the arm and panel reach into (penetrating: the deepest rows are arm rows,
  // violated at both margins; the base stays well below it)
  const auto world = world_of({wb::Box{"slab", Eigen::Vector3d(0.9, 0.0, 1.5), Eigen::Vector3d(2.2, 4.0, 1.2), 0.0}});
  const auto t = moving(p0, state(0.0, 0.0, 0.0, pose("carry")), 0.0);
  const medium::Violations v0 = p0.violations(t, world, 0.0), v2 = p2.violations(t, world, 0.0);
  ASSERT_GT(v0.collision_m, 0.0);
  EXPECT_NEAR(v2.collision_m, v0.collision_m + 0.02, 1e-9);
  EXPECT_NEAR(v2.collision_mpc_m, v0.collision_m, 1e-9);
  EXPECT_NEAR(v0.collision_mpc_m, v0.collision_m, 1e-12) << "without the extra the two are one";
  // the schedules in a world they grade (in the slab above every window clamps to 0 at both
  // margins): a higher slab, from 1.45 m up, that the carry pose passes under within the schedules' reach
  const auto high = world_of({wb::Box{"slab", Eigen::Vector3d(0.9, 0.0, 2.05), Eigen::Vector3d(2.2, 4.0, 1.2), 0.0}});
  const auto route = straight_route(0.0, 10.0);
  medium::RouteTask a = task_on(route), b = task_on(route);
  p0.schedule_speed(a, state(0.0, 0.0, 0.0, pose("carry")), high, 0.0);
  p2.schedule_speed(b, state(0.0, 0.0, 0.0, pose("carry")), high, 0.0);
  int graded = 0;
  for (std::size_t i = 0; i < a.speed_scale.size(); ++i) graded += a.speed_scale[i] > 0.0 && a.speed_scale[i] < 1.0;
  ASSERT_GT(graded, 0) << "the schedule grades nothing: the test cannot tell the margins apart";
  EXPECT_EQ(a.speed_scale, b.speed_scale);
  EXPECT_EQ(a.comfort_scale, b.comfort_scale);
}

// raised braces (raised above the base, 0.4 m deep, from 0.75 m up) around a gap `width` wide at x = 0.
static mpc::World braces(double width)
{
  const double half = 0.5 * width + 0.5;
  return world_of({wb::Box{"brace_left", Eigen::Vector3d(0.0, half, 1.475), Eigen::Vector3d(0.4, 1.0, 1.45), 0.0},
                   wb::Box{"brace_right", Eigen::Vector3d(0.0, -half, 1.475), Eigen::Vector3d(0.4, 1.0, 1.45), 0.0}});
}

static medium::MediumConfig passage_on()
{
  medium::MediumConfig c;
  c.passage_commitment = true;
  return c;
}

TEST(MediumConfig, PassageKeysLoadOffByDefaultAndRefuseABadCommit)
{
  // Passage.commitment (off by default) and passage.commit_m (> 0)
  EXPECT_FALSE(medium::MediumConfig{}.passage_commitment);
  EXPECT_DOUBLE_EQ(medium::MediumConfig{}.commit_m, 1.0);
  // the shipped profiles turn it on; the code default stays off
  for (const std::string profile : {"medium.yaml", "medium_5hz.yaml", "medium_4joint.yaml"})
    EXPECT_TRUE(medium::load_medium_config(share() + "/config/" + profile).passage_commitment)
      << profile;
  const auto dir = std::filesystem::temp_directory_path();
  const auto good = dir / ("medium_passage_" + std::to_string(::getpid()) + ".yaml");
  std::ofstream(good) << "passage:\n  commitment: true\n  commit_m: 0.8\n";
  const auto c = medium::load_medium_config(good.string());
  EXPECT_TRUE(c.passage_commitment);
  EXPECT_DOUBLE_EQ(c.commit_m, 0.8);
  const auto bad = dir / ("medium_passage_bad_" + std::to_string(::getpid()) + ".yaml");
  std::ofstream(bad) << "passage:\n  commit_m: 0.0\n";
  EXPECT_THROW(medium::load_medium_config(bad.string()), std::runtime_error);
}

TEST(Problem, PassageIsTheFirstComfortConflictAhead)
{
  // the route stretch where the comfort pose on the route conflicts (free below the MPC's margin), only with the switch
  const auto route = straight_route(-2.0, 2.0);
  const auto world = braces(0.42);
  const auto x = state(-1.5, 0.0, 0.0, pose("carry"));
  medium::RouteTask on = task_on(route), off = task_on(route);
  on.s0 = off.s0 = 0.5;
  problem(passage_on()).schedule_speed(on, x, world, 0.0);
  problem().schedule_speed(off, x, world, 0.0);
  EXPECT_FALSE(off.passage.has_value());
  ASSERT_TRUE(on.passage.has_value());
  EXPECT_LT(on.passage->s_start, on.passage->s_narrowest);
  EXPECT_LT(on.passage->s_narrowest, on.passage->s_end);
  EXPECT_LT(on.passage->s_start, 1.8) << "the comfort panel reaches the braces before the base does";
  EXPECT_GT(on.passage->s_end, 2.0);
  EXPECT_NEAR(on.passage->s_narrowest, 2.0, 0.3) << "the deepest conflict is about the braces' centre";
  // no obstacle: no passage
  medium::RouteTask open = task_on(route);
  open.s0 = 0.5;
  problem(passage_on()).schedule_speed(open, x, world_of({}), 0.0);
  EXPECT_FALSE(open.passage.has_value());
}

TEST(Problem, FaceOnIsBlockedAndEdgeOnPassesTheGap)
{
  // the posture placed through the passage with a small sideways and heading search keeps the MPC's margin, or not
  const auto route = straight_route(-2.0, 2.0);
  const auto world = braces(0.54);
  const auto p = problem(passage_on());
  medium::RouteTask task = task_on(route);
  task.s0 = 0.5;
  p.schedule_speed(task, state(-1.5, 0.0, 0.0, pose("carry")), world, 0.0);
  ASSERT_TRUE(task.passage.has_value());
  EXPECT_FALSE(p.passable(pose("carry"), task, world, 0.0));
  EXPECT_TRUE(p.passable(pose("vertical_carry"), task, world, 0.0));
  EXPECT_TRUE(p.passable(pose("vertical_carry_right"), task, world, 0.0));
  medium::RouteTask none = task_on(route);
  EXPECT_TRUE(p.passable(pose("carry"), none, world, 0.0)) << "without a passage every posture passes";
  // the tightest raised gap: the edge-on panel keeps about 0.056 m at its best offset, between the check's grid
  // points; the medium planner's own passing postures execute about 0.047 m: the check
  // must not call them blocked
  const auto tight = braces(0.42);
  medium::RouteTask t42 = task_on(route);
  t42.s0 = 0.5;
  p.schedule_speed(t42, state(-1.5, 0.0, 0.0, pose("carry")), tight, 0.0);
  ASSERT_TRUE(t42.passage.has_value());
  EXPECT_TRUE(p.passable(pose("vertical_carry"), t42, tight, 0.0));
  EXPECT_FALSE(p.passable(pose("carry"), t42, tight, 0.0));
  EXPECT_FALSE(p.passable(pose("level_extension"), t42, tight, 0.0));
}

TEST(Problem, APassageBehindTheRobotIsDropped)
{
  // The passage is scanned from the robot on; inside it the passage starts at the robot, past its
  // end there is none
  const auto route = straight_route(-2.0, 2.0);
  const auto world = braces(0.42);
  const auto p = problem(passage_on());
  medium::RouteTask before = task_on(route), inside = task_on(route), past = task_on(route);
  before.s0 = 0.5;
  p.schedule_speed(before, state(-1.5, 0.0, 0.0, pose("vertical_carry")), world, 0.0);
  ASSERT_TRUE(before.passage.has_value());
  inside.s0 = 2.0;
  p.schedule_speed(inside, state(0.0, 0.0, 0.0, pose("vertical_carry")), world, 0.0);
  ASSERT_TRUE(inside.passage.has_value());
  EXPECT_GE(inside.passage->s_start, 2.0 - 1e-9);
  EXPECT_NEAR(inside.passage->s_end, before.passage->s_end, 0.11);
  past.s0 = before.passage->s_end + 0.15;
  p.schedule_speed(past, state(past.s0 - 2.0, 0.0, 0.0, pose("vertical_carry")), world, 0.0);
  EXPECT_FALSE(past.passage.has_value()) << "end " << before.passage->s_end;
}

TEST(Problem, PassableJudgesThePassageFromWhereThePlanEnds)
{
  // A plan's own collision rows judge it up to its end; the check holds its last posture over the
  // rest of the passage only (a plan that lowers the arm under a beam changes its posture inside the passage)
  const auto route = straight_route(-2.0, 2.0);
  const auto world = braces(0.42);
  const auto p = problem(passage_on());
  medium::RouteTask task = task_on(route);
  task.s0 = 0.5;
  p.schedule_speed(task, state(-1.5, 0.0, 0.0, pose("carry")), world, 0.0);
  ASSERT_TRUE(task.passage.has_value());
  EXPECT_FALSE(p.passable(pose("carry"), task, world, 0.0, task.passage->s_start));
  EXPECT_FALSE(p.passable(pose("carry"), task, world, 0.0, 1.9)) << "the braces are still ahead";
  EXPECT_TRUE(p.passable(pose("carry"), task, world, 0.0, task.passage->s_end + 0.05)) << "nothing of it left";
}

TEST(Problem, ThePassageLogicJudgesTheStaticGeometryAlone)
{
  // the passage, its room, the passable and the wedge checks are about the static geometry. A
  // worker standing in a 0.42 m raised gap now (one it may walk out of) changes none of them; alone on an open route it
  // makes no passage. Mutant: the movers frozen where they are now (as before)
  const auto route = straight_route(-2.0, 2.0);
  const auto p = problem(passage_on());
  const auto x = state(-1.5, 0.0, 0.0, pose("carry"));
  const mpc::World statics = braces(0.42);
  mpc::World with = statics;
  with.update_mover("worker", Eigen::Vector2d(0.0, 0.0), Eigen::Vector3d(0.3, 0.3, 1.8), 0.0);
  medium::RouteTask a = task_on(route), b = task_on(route);
  a.s0 = b.s0 = 0.5;
  p.schedule_speed(a, x, statics, 0.0);
  p.schedule_speed(b, x, with, 0.0);
  ASSERT_TRUE(a.passage.has_value());
  ASSERT_TRUE(b.passage.has_value());
  EXPECT_DOUBLE_EQ(b.passage->s_start, a.passage->s_start);
  EXPECT_DOUBLE_EQ(b.passage->s_end, a.passage->s_end);
  EXPECT_DOUBLE_EQ(b.passage->s_narrowest, a.passage->s_narrowest);
  EXPECT_TRUE(p.passable(pose("vertical_carry"), b, with, 0.0)) << "the edge-on panel passes the gap (the braces')";
  EXPECT_EQ(p.passage_room(pose("vertical_carry"), b, with, 0.0), p.passage_room(pose("vertical_carry"), a, statics, 0.0));
  mpc::World alone = world_of({});
  alone.update_mover("worker", Eigen::Vector2d(0.0, 0.0), Eigen::Vector3d(0.5, 0.5, 1.8), 0.0);
  medium::RouteTask open = task_on(route);
  open.s0 = 0.5;
  p.schedule_speed(open, x, alone, 0.0);
  EXPECT_FALSE(open.passage.has_value()) << "a worker on the route is no passage";
}

TEST(Problem, ASkewedBaseAtADoorPostIsWedged)
{
  // A base within the MPC's base margin (+ 0.01 m) of an
  // obstacle AND more than 0.3 rad off the route's heading at the passage is wedged; aligned it is not, even that close
  // (R4's door: posts 1.05 m apart, the wheels 0.73 m wide, the base margin 0.12 m: about 4 cm a side)
  const auto route = straight_route(-3.0, 2.0);
  const auto world = world_of({wb::Box{"post_left", Eigen::Vector3d(0.0, 0.625, 1.0), Eigen::Vector3d(0.1, 0.2, 2.0), 0.0},
                               wb::Box{"post_right", Eigen::Vector3d(0.0, -0.625, 1.0), Eigen::Vector3d(0.1, 0.2, 2.0), 0.0}});
  const auto p = problem(passage_on());
  medium::RouteTask task = task_on(route);
  task.s0 = 1.0;
  p.schedule_speed(task, state(-2.0, 0.0, 0.0, pose("vertical_carry")), world, 0.0);
  task.passage = medium::Passage{2.6, 3.4, 3.0};  // the door at x = 0 (s = 3)
  const auto q = pose("vertical_carry");
  EXPECT_TRUE(p.base_wedged(state(-0.4, 0.15, 0.9, q), task, world, 0.0)) << "skewed into the post";
  EXPECT_FALSE(p.base_wedged(state(-0.4, 0.06, 0.0, q), task, world, 0.0)) << "aligned, close to the post";
  EXPECT_FALSE(p.base_wedged(state(-2.0, 0.0, 0.9, q), task, world, 0.0)) << "skewed, far from the posts";
  medium::RouteTask none = task_on(route);
  EXPECT_FALSE(p.base_wedged(state(-0.4, 0.15, 0.9, q), none, world, 0.0)) << "no passage";
}

TEST(MediumConfig, PassageLeadKeysLoadOffByDefault)
{
  // Passage.lead_s (> 0, 3.5 s) and weights.passage_lead (>= 0; 0: off, the shipped value)
  EXPECT_DOUBLE_EQ(medium::MediumConfig{}.lead_s, 3.5);
  EXPECT_DOUBLE_EQ(medium::MediumConfig{}.weights.passage_lead, 0.0);
  const auto shipped = medium::load_medium_config(share() + "/config/medium.yaml");
  EXPECT_DOUBLE_EQ(shipped.weights.passage_lead, 0.0);
  const auto dir = std::filesystem::temp_directory_path();
  const auto good = dir / ("medium_lead_" + std::to_string(::getpid()) + ".yaml");
  std::ofstream(good) << "passage:\n  lead_s: 2.0\nweights:\n  passage_lead: 5.0\n";
  const auto c = medium::load_medium_config(good.string());
  EXPECT_DOUBLE_EQ(c.lead_s, 2.0);
  EXPECT_DOUBLE_EQ(c.weights.passage_lead, 5.0);
  const auto bad = dir / ("medium_lead_bad_" + std::to_string(::getpid()) + ".yaml");
  std::ofstream(bad) << "passage:\n  lead_s: 0.0\n";
  EXPECT_THROW(medium::load_medium_config(bad.string()), std::runtime_error);
}

TEST(Problem, LeadTermActsFromLeadSBeforeThePassage)
{
  // The joints pulled towards the kept passable posture on the samples from lead_s (at the seeds'
  // speed there) before the passage's start to its end; zero before that window and without a kept posture
  medium::MediumConfig c = passage_on();
  c.weights.passage_lead = 5.0;
  const auto p = problem(c);
  const auto route = straight_route(0.0, 10.0);
  medium::RouteTask task = task_on(route);
  task.passage = medium::Passage{4.0, 4.8, 4.4};
  const double lead_m = c.lead_s * c.speed_fraction * p.limits().v_max;  // no speed schedule: the full share
  auto lead = [&](double x0, double speed, const std::optional<Joints> & kept) {
    medium::RouteTask t = task;
    t.s0 = x0;
    t.passage_pose = kept;
    return p.cost_terms(moving(p, state(x0, 0.0, 0.0, pose("carry")), speed), t, world_of({}), 0.0).at("passage_lead");
  };
  EXPECT_DOUBLE_EQ(lead(0.0, 0.1, pose("vertical_carry")), 0.0) << "the plan ends (0.8 m) before the window (" << 4.0 - lead_m << ")";
  // standing still lead_m / 2 before the passage: inside the window, not yet in the passage
  EXPECT_GT(lead(4.0 - 0.5 * lead_m, 0.0, pose("vertical_carry")), 0.0) << "inside the window, before the passage";
  EXPECT_DOUBLE_EQ(lead(4.0 - 1.5 * lead_m, 0.0, pose("vertical_carry")), 0.0) << "standing before the window";
  EXPECT_DOUBLE_EQ(lead(4.0 - 0.5 * lead_m, 0.0, std::nullopt), 0.0) << "no kept posture";
  EXPECT_NEAR(lead(4.0 - 0.5 * lead_m, 0.0, pose("carry")), 0.0, 1e-12) << "already at the kept posture (to the fit's rounding)";
}

TEST(Problem, LeadTermGradientPredictsTheMeritChange)
{
  // the term enters the QP as the comfort term does (Gauss-Newton on q - q_kept): its linear term is the merit's
  // gradient
  medium::MediumConfig c = passage_on();
  c.weights.passage_lead = 5.0;
  const auto p = problem(c), p0 = problem(passage_on());
  const auto route = straight_route(0.0, 10.0, 0.1);
  medium::RouteTask task = task_on(route);
  task.passage = medium::Passage{1.2, 2.0, 1.6};
  task.passage_pose = pose("vertical_carry");
  const auto world = world_of({});
  const medium::Trajectory t = moving(p, state(0.0, 0.0, 0.05, pose("carry")), 0.2);
  const medium::MediumQp lin = p.linearize(t, task, world, 0.0, 1.0), lin0 = p0.linearize(t, task, world, 0.0, 1.0);
  std::mt19937 rng(7);
  std::normal_distribution<double> g(0.0, 1.0);
  Eigen::VectorXd v(lin.parameters);
  for (int i = 0; i < v.size(); ++i) v(i) = g(rng);
  v.normalize();
  const double eps = 1e-4;
  auto term = [&](const medium::Trajectory & x) { return p.cost_terms(x, task, world, 0.0).at("passage_lead"); };
  const double fd = (term(p.apply(t, eps * v)) - term(p.apply(t, -eps * v))) / (2 * eps);
  const double g_term = (lin.qp.g.head(lin.parameters) - lin0.qp.g.head(lin0.parameters)).dot(v);
  ASSERT_GT(std::abs(fd), 1e-6) << "the step moves the term";
  EXPECT_NEAR(g_term, fd, 1e-3 * std::max(1.0, std::abs(fd)));
}

TEST(MediumConfig, ArrivalKeysLoadOffByDefault)
{
  // Weights.goal_contour (0: off), goal_taper (linear | decel), goal_taper_decel_share (0, 1]
  const medium::MediumConfig d;
  EXPECT_DOUBLE_EQ(d.weights.goal_contour, 0.0);
  EXPECT_EQ(d.goal_taper, mpc::GoalTaper::Linear);
  EXPECT_DOUBLE_EQ(d.goal_taper_decel_share, 0.5);
  const auto shipped = medium::load_medium_config(share() + "/config/medium.yaml");
  EXPECT_DOUBLE_EQ(shipped.weights.goal_contour, 0.0);
  EXPECT_EQ(shipped.goal_taper, mpc::GoalTaper::Linear);
  const auto dir = std::filesystem::temp_directory_path();
  const auto good = dir / ("medium_arrival_" + std::to_string(::getpid()) + ".yaml");
  std::ofstream(good) << "weights:\n  goal_contour: 20.0\ngoal_taper: decel\ngoal_taper_decel_share: 0.4\n";
  const auto c = medium::load_medium_config(good.string());
  EXPECT_DOUBLE_EQ(c.weights.goal_contour, 20.0);
  EXPECT_EQ(c.goal_taper, mpc::GoalTaper::Decel);
  EXPECT_DOUBLE_EQ(c.goal_taper_decel_share, 0.4);
  for (const std::string bad : {"goal_taper: sqrt\n", "goal_taper_decel_share: 0.0\n", "weights:\n  goal_contour: -1.0\n"}) {
    const auto f = dir / ("medium_arrival_bad_" + std::to_string(::getpid()) + ".yaml");
    std::ofstream(f) << bad;
    EXPECT_THROW(medium::load_medium_config(f.string()), std::runtime_error) << bad;
  }
}

TEST(Problem, GoalContourRampsInOverTheLastMetre)
{
  // The line-up: the contour weight rises from weights.contour to weights.goal_contour over the last
  // kProgressTaperM before the goal (as the goal position's ramp); off (0) it is weights.contour everywhere
  medium::MediumConfig c;
  c.weights.goal_contour = 20.0;
  const auto p = problem(c), p0 = problem();
  auto contour = [&](const medium::MediumProblem & q, double goal_x) {
    const auto route = straight_route(0.0, goal_x, 0.0);
    // the robot 0.1 m beside the route, standing: the contour term is its offset's
    return q.cost_terms(moving(q, state(0.0, 0.1, 0.0, pose("carry")), 0.0), task_on(route), world_of({}), 0.0)
      .at("contour");
  };
  EXPECT_NEAR(contour(p, 5.0), contour(p0, 5.0), 1e-12) << "far from the goal: the plain weight";
  EXPECT_GT(contour(p, 0.5), 5.0 * contour(p0, 0.5)) << "half way into the ramp";
  EXPECT_GT(contour(p, 0.1), contour(p, 0.5)) << "nearer the goal, more";
}

TEST(Problem, GoalContourEntersTheQpNearTheGoalOnly)
{
  // the QP's contour residual carries the ramped weight (Gauss-Newton with the weight frozen at the nominal, as the
  // goal position's ramp): near the goal its linear term differs from the plain weight's, far from it not
  medium::MediumConfig c;
  c.weights.goal_contour = 20.0;
  const auto p = problem(c), p0 = problem();
  auto g = [&](const medium::MediumProblem & q, double goal_x) {
    const auto route = straight_route(0.0, goal_x, 0.0);
    const medium::Trajectory t = moving(q, state(0.0, 0.1, 0.0, pose("carry")), 0.05);  // 0.1 m beside the route
    const medium::MediumQp lin = q.linearize(t, task_on(route), world_of({}), 0.0, 1.0);
    return Eigen::VectorXd(lin.qp.g.head(lin.parameters));
  };
  EXPECT_LT((g(p, 20.0) - g(p0, 20.0)).lpNorm<Eigen::Infinity>(), 1e-12) << "far from the goal";
  EXPECT_GT((g(p, 0.8) - g(p0, 0.8)).lpNorm<Eigen::Infinity>(), 1e-3) << "inside the ramp";
}

TEST(Problem, DecelTaperIsTheTargetSpeedNearTheGoal)
{
  // The steady braking: the progress reference d before the goal is goal_taper_speed's
  medium::MediumConfig c;
  c.goal_taper = mpc::GoalTaper::Decel;
  const auto p = problem(c), p0 = problem();
  const auto route = straight_route(0.0, 10.0);
  const auto task = task_on(route);
  const double v_nom = c.speed_fraction * p.limits().v_max, floor = p.limits().breakaway.linear_mps;
  for (const double d : {0.05, 0.3, 0.8, 3.0}) {
    EXPECT_NEAR(p.target_speed(10.0 - d, task),
                mpc::goal_taper_speed(mpc::GoalTaper::Decel, v_nom, d, c.goal_taper_decel_share * p.limits().decel, floor),
                1e-12) << d;
    EXPECT_NEAR(p0.target_speed(10.0 - d, task), mpc::goal_taper_speed(mpc::GoalTaper::Linear, v_nom, d, 0.0, floor), 1e-12)
      << "linear unchanged at " << d;
  }
}

TEST(Problem, MarginViolationCountsEveryLinkAgainstTheBox)
{
  // How deep the robot is inside the medium planner's margins of a worker's box is the largest margin
  // less distance over ALL its links. The collision rows keep the 8 closest pairs of a stage by distance (floor and
  // self pairs among them), and the base's margin (0.12 m) is larger than the arm's (0.05 m): a base link a little
  // farther from the box than eight arm, panel and floor pairs was left out, and the depth came out too small (the
  // stepper's holds and fit_reservations read it). Against a model that keeps every pair: worker-sized boxes all
  // round the robot, at 3 to 15 cm from its hull, in three arm poses.
  const medium::MediumConfig c = medium::load_medium_config(share() + "/config/medium.yaml");
  const auto p = problem(c);
  mpc::CollisionConfig cc;
  cc.margin_m = c.arm_margin_m + c.plan_extra_arm_m;
  cc.base_margin_m = c.base_margin_m;
  cc.contact_points = c.contact_points;
  cc.contact_band_m = c.contact_band_m;
  cc.pairs_per_stage = 1000;
  const mpc::CollisionModel every(primitives(), cc);
  int compared = 0, differ = 0;
  double worst = 0.0;
  for (const char * name : {"carry", "vertical_carry", "fold"}) {
    const mpc::State x = state(0.0, 0.0, 0.0, pose(name));
    for (int k = 0; k < 72; ++k) {
      const double a = k * M_PI / 36.0;
      for (const double r : {0.55, 0.65, 0.75, 0.85, 0.95, 1.05, 1.15}) {
        for (const Eigen::Vector2d & size : {Eigen::Vector2d(0.5, 0.5), Eigen::Vector2d(1.2, 1.2), Eigen::Vector2d(4.2, 1.2)}) {
          for (const double turn : {0.0, M_PI / 4, M_PI / 2}) {
            // (the worker's own box, its box with the clearance, a walking worker's strip; the far ones pushed out so
            // that their near face stays at the same distances)
            mpc::ObstacleBox box{"reserve/w/stop", Eigen::Isometry3d::Identity(), Eigen::Vector3d(size.x(), size.y(), 1.8)};
            const double out = r + 0.5 * size.y() - 0.25;
            box.pose.translation() = Eigen::Vector3d(out * std::cos(a), out * std::sin(a), 0.9);
            box.pose.linear() = Eigen::AngleAxisd(a + M_PI / 2 + turn, Eigen::Vector3d::UnitZ()).toRotationMatrix();
            const mpc::World world = mpc::World().with_extra_movers({box}, 0.0);
            double reference = -std::numeric_limits<double>::infinity();
            for (const auto & row : every.rows_at({x}, {0.0}, 0.0, world, nullptr))
              if (!row.midstage && row.obstacle == box.name) reference = std::max(reference, row.margin - row.distance);
            if (!(reference > -0.1)) continue;  // only where the box is near a margin
            const double got = p.margin_violation(x, box, 0.0);
            ++compared;
            if (std::abs(got - reference) > 1e-9) {
              ++differ;
              worst = std::max(worst, reference - got);
            }
          }
        }
      }
    }
  }
  EXPECT_GT(compared, 200);
  EXPECT_EQ(differ, 0) << "largest depth missed: " << worst << " m";
}

TEST(Problem, ClearanceIsKeptOverTheMpcMarginWithAPlanningExtra)
{
  // The kept clearance a run reports is over the MPC's margin, not the medium planner's planning margin
  medium::MediumConfig wide;
  wide.plan_extra_arm_m = 0.02;
  const auto p0 = problem(), p2 = problem(wide);
  const auto world = world_of({wb::Box{"slab", Eigen::Vector3d(0.9, 0.0, 2.05), Eigen::Vector3d(2.2, 4.0, 1.2), 0.0}});
  const auto t = moving(p0, state(0.0, 0.0, 0.0, pose("carry")), 0.0);
  const double c0 = p0.clearance(t, world, 0.0);
  ASSERT_TRUE(std::isfinite(c0));
  EXPECT_NEAR(p2.clearance(t, world, 0.0), c0, 1e-12);
}

TEST(Problem, FeasibleForTheMpcJudgesTheCollisionAtItsMargin)
{
  // a solution violating the medium planner's planning margin by 0.01 m but not the MPC's: infeasible for the medium
  // planner, feasible for the MPC
  medium::MediumConfig c;
  c.plan_extra_arm_m = 0.02;
  medium::Violations v;
  v.collision_m = 0.01;
  v.collision_mpc_m = 0.0;
  EXPECT_FALSE(medium::feasible(v, c));
  EXPECT_TRUE(medium::feasible_for_mpc(v, c));
  v.collision_mpc_m = 0.002;  // beyond slack_feasible_m at the MPC's margin too
  EXPECT_FALSE(medium::feasible_for_mpc(v, c));
  v.collision_mpc_m = 0.0;
  v.torque = 0.01;  // the other kinds as feasible() judges them
  EXPECT_FALSE(medium::feasible_for_mpc(v, c));
}

TEST(Problem, ProgressIgnoresTheSpeedSchedule)
{
  // The schedule shapes the seeds only: the cost's reference stays the full one (a lower reference made waiting cheap).
  const auto p = problem();
  const auto route = straight_route(0.0, 20.0);
  const medium::Trajectory t = moving(p, state(0.0, 0.0, 0.0, pose("carry")), 0.1);
  medium::RouteTask full = task_on(route), slow = task_on(route);
  slow.speed_scale.assign(200, 0.5);
  EXPECT_DOUBLE_EQ(p.cost_terms(t, full, world_of({}), 0.0).at("progress"), p.cost_terms(t, slow, world_of({}), 0.0).at("progress"));
}

TEST(Problem, SpeedBoundsStartFromTheMeasuredSpeed)
{
  // A start already reversing at 0.12 m/s (the MPC creeps back, recorded): the forward-only bound reaches 0 at the
  // braking limit from it (and v_max from above), so the first samples ask only what the base can do; a plan that keeps
  // reversing still violates it by the full 0.12 m/s.
  const auto p = problem();
  const double v0 = -0.12, decel = p.limits().decel, vmax = p.limits().v_max;
  EXPECT_DOUBLE_EQ(p.speed_bounds(v0, 0.1).first, v0 + decel * 0.1);
  EXPECT_DOUBLE_EQ(p.speed_bounds(v0, 1.0).first, 0.0);
  EXPECT_DOUBLE_EQ(p.speed_bounds(v0, 0.1).second, vmax);
  EXPECT_DOUBLE_EQ(p.speed_bounds(vmax + 0.1, 0.1).second, vmax + 0.1 - decel * 0.1);
  EXPECT_DOUBLE_EQ(p.speed_bounds(0.1, 0.0).first, 0.0);
  const mpc::State start = state(0.0, 0.0, 0.0, pose("carry"));
  Eigen::Matrix<double, 9, 1> rate = Eigen::Matrix<double, 9, 1>::Zero();
  rate(0) = v0;
  const medium::Trajectory reversing =
    p.from_parameters(start, rate, Eigen::MatrixXd::Zero(p.coordinates(), p.basis().free_parameters()));
  EXPECT_NEAR(p.violations(reversing, world_of({}), 0.0).speed_mps, -v0, 1e-6);
  // the rows: the first sample's lower row at min(0, v0 + decel t) - v
  const auto lin = p.linearize(reversing, task_on(straight_route(0.0, 10.0)), world_of({}), 0.0, 1.0);
  bool found = false;
  for (size_t i = 0; i < lin.rows.size(); ++i)
    if (lin.rows[i].kind == medium::RowKind::Speed && lin.rows[i].sample == 1 && std::isfinite(lin.qp.lA(static_cast<int>(i)))) {
      EXPECT_NEAR(lin.qp.lA(static_cast<int>(i)), v0 + decel * p.sample_time(1) - v0, 1e-9);
      found = true;
    }
  EXPECT_TRUE(found);
}

TEST(Problem, LinearizeFromTheMeritsCollisionRowsIsTheSame)
{
  // The SCP's merit check at an accepted step computes the collision rows its next linearization needs: handed over,
  // they give the same QP as a fresh pass (one collision pass per accepted step instead of two).
  const auto p = problem();
  const auto route = straight_route(0.0, 10.0);
  const auto world = world_of({{"box", Eigen::Vector3d(2.2, 0.2, 1.0), Eigen::Vector3d(0.3, 2.0, 2.0), 0.4}});
  const medium::Trajectory t = moving(p, state(0.0, 0.0, 0.1, pose("carry")), 0.3);
  medium::CollisionRows rows;
  medium::Violations v;
  const double m = p.merit(t, task_on(route), world, 0.0, &v, &rows);
  EXPECT_DOUBLE_EQ(m, p.merit(t, task_on(route), world, 0.0));
  ASSERT_FALSE(rows.empty());
  const auto fresh = p.linearize(t, task_on(route), world, 0.0, 1.0);
  const auto reused = p.linearize(t, task_on(route), world, 0.0, 1.0, &rows);
  EXPECT_EQ(fresh.qp.H, reused.qp.H);
  EXPECT_EQ(fresh.qp.g, reused.qp.g);
  EXPECT_EQ(fresh.qp.A, reused.qp.A);
  EXPECT_EQ(fresh.qp.lA, reused.qp.lA);
  EXPECT_EQ(fresh.qp.uA, reused.qp.uA);
  EXPECT_EQ(fresh.rows.size(), reused.rows.size());
}

TEST(Problem, ClearanceIsTheSmallestDistanceBeyondTheMargins)
{
  // The plan's clearance: over its samples (after the start) and obstacle rows, the least distance beyond the row's
  // margin; negative inside a margin; +infinity with nothing within the activation distance.
  const auto p = problem();
  const auto world = world_of({{"box", Eigen::Vector3d(2.2, 0.2, 1.0), Eigen::Vector3d(0.3, 2.0, 2.0), 0.4}});
  const medium::Trajectory t = moving(p, state(0.0, 0.0, 0.1, pose("carry")), 0.3);
  medium::CollisionRows rows;
  p.merit(t, task_on(straight_route(0.0, 10.0)), world, 0.0, nullptr, &rows);
  double least = std::numeric_limits<double>::infinity();
  for (const auto & row : rows)
    if (row.stage > 0 && row.obstacle != "floor" && row.obstacle.rfind("self/", 0) != 0)
      least = std::min(least, row.distance - row.margin);
  ASSERT_TRUE(std::isfinite(least));
  EXPECT_DOUBLE_EQ(p.clearance(t, world, 0.0), least);
  EXPECT_TRUE(std::isinf(p.clearance(t, world_of({}), 0.0)));
}

TEST(MediumConfig, TheFiveHertzProfileLoads)
{
  // medium_5hz.yaml: the same problem at the design rate for a faster host, the cap 0.14 s (10 ms for the last
  // iteration's overrun: cycle p99 <= 150 ms, 75 % of the period)
  const auto fast = medium::load_medium_config(share() + "/config/medium_5hz.yaml");
  const auto slow = medium::load_medium_config(share() + "/config/medium.yaml");
  EXPECT_DOUBLE_EQ(fast.rate_hz, 5.0);
  EXPECT_DOUBLE_EQ(fast.solve_cap_s, 0.14);
  EXPECT_EQ(fast.arm_joints, slow.arm_joints);
  EXPECT_EQ(fast.bezier.segments, slow.bezier.segments);
  EXPECT_DOUBLE_EQ(fast.collision_dt, slow.collision_dt);
  EXPECT_EQ(fast.scp.max_iter, slow.scp.max_iter);
  EXPECT_EQ(fast.seeds, slow.seeds);
  EXPECT_DOUBLE_EQ(fast.weights.comfort_free, slow.weights.comfort_free);
  EXPECT_DOUBLE_EQ(fast.side_hysteresis, slow.side_hysteresis);
  EXPECT_EQ(fast.tilt_seeds, slow.tilt_seeds);  // (the same seeds at both rates)
  EXPECT_DOUBLE_EQ(fast.tilt_seed_gain_m, slow.tilt_seed_gain_m);
}

TEST(MediumConfig, TheFourJointOptionLoads)
{
  // The comparison option: pan, lift, elbow and wrist_2 with 8 segments, every other value
  // the default's.
  const medium::MediumConfig four = medium::load_medium_config(share() + "/config/medium_4joint.yaml");
  const medium::MediumConfig six = medium::load_medium_config(share() + "/config/medium.yaml");
  EXPECT_EQ(four.arm_joints,
            (std::vector<std::string>{"shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_2_joint"}));
  EXPECT_EQ(four.bezier.segments, 8);
  EXPECT_EQ(four.scp.max_iter, six.scp.max_iter);
  EXPECT_DOUBLE_EQ(four.collision_dt, six.collision_dt);
  EXPECT_DOUBLE_EQ(four.solve_cap_s, six.solve_cap_s);
  EXPECT_DOUBLE_EQ(four.rate_hz, six.rate_hz);
  EXPECT_EQ(four.seeds, six.seeds);
}

TEST(Problem, ComfortPullHoldsInFreeSpaceAndReleasesBeforeAConflict)
{
  // Where the comfort pose has clearance on the route the arm is pulled to it with
  // weights.comfort_free on top of the weak comfort weight; ahead of a place where comfort would conflict (a door
  // narrower than the panel) the pull releases, so a swing there stays cheap. Without a schedule: no extra pull.
  medium::MediumConfig c;
  c.weights.comfort_free = 2.0;
  const auto p = problem(c);
  const auto route = straight_route(0.0, 10.0);
  auto post = [](const char * name, double y0, double y1) {
    return wb::Box{name, Eigen::Vector3d(3.0, 0.5 * (y0 + y1), 1.0), Eigen::Vector3d(0.2, y1 - y0, 2.0), 0.0};
  };
  // (a door 3 m ahead: carry's panel reaches about 0.7 m ahead of the base)
  const auto world = world_of({post("left", 0.525, 3.0), post("right", -3.0, -0.525)});
  medium::RouteTask task = task_on(route);
  p.schedule_speed(task, state(0.0, 0.0, 0.0, pose("carry")), world, 0.0);
  ASSERT_FALSE(task.comfort_scale.empty());
  EXPECT_DOUBLE_EQ(p.comfort_scale(task, 0.0), 1.0);  // the door beyond the look-ahead from the start
  EXPECT_DOUBLE_EQ(p.comfort_scale(task, 1.9), 0.0);  // released ahead of the door (carry conflicts in it)
  EXPECT_DOUBLE_EQ(p.comfort_scale(task_on(route), 0.0), 0.0);  // no schedule: no extra pull
  // the pan held 0.4 rad off comfort costs more where the pull holds
  Joints off = pose("carry");
  off(0) += 0.4;
  const medium::Trajectory t = moving(p, state(0.0, 0.0, 0.0, off), 0.0);
  medium::RouteTask free_task = task_on(route), conflict_task = task_on(route);
  free_task.comfort_scale.assign(200, 1.0);
  conflict_task.comfort_scale.assign(200, 0.0);
  const double free_cost = p.cost_terms(t, free_task, world_of({}), 0.0).at("comfort");
  const double conflict_cost = p.cost_terms(t, conflict_task, world_of({}), 0.0).at("comfort");
  EXPECT_NEAR(free_cost / conflict_cost, (c.weights.comfort + 2.0) / c.weights.comfort, 1e-6);
}

TEST(MediumConfig, InsideSideSeedLoadsOffByDefault)
{
  // Passage.inside_side_seed (false by default, in the code and in the shipped configs)
  EXPECT_FALSE(medium::MediumConfig{}.inside_side_seed);
  for (const std::string name : {"medium.yaml", "medium_5hz.yaml", "medium_4joint.yaml"})
    EXPECT_FALSE(medium::load_medium_config(share() + "/config/" + name).inside_side_seed) << name;
  const auto dir = std::filesystem::temp_directory_path();
  const auto good = dir / ("medium_inside_" + std::to_string(::getpid()) + ".yaml");
  std::ofstream(good) << "passage:\n  inside_side_seed: true\n";
  EXPECT_TRUE(medium::load_medium_config(good.string()).inside_side_seed);
  const auto bad = dir / ("medium_inside_bad_" + std::to_string(::getpid()) + ".yaml");
  std::ofstream(bad) << "passage:\n  inside_side_seed: 1.5\n";
  EXPECT_THROW(medium::load_medium_config(bad.string()), std::runtime_error);
}

TEST(MediumConfig, EdgePoseKeysLoadOffByDefault)
{
  // Passage.edge_pose (six joint values, the left edge-on pose; none: off), passage.edge_seed
  // and passage.lead_edge (false; each needs the pose)
  EXPECT_FALSE(medium::MediumConfig{}.edge_pose.has_value());
  EXPECT_FALSE(medium::MediumConfig{}.edge_seed);
  EXPECT_FALSE(medium::MediumConfig{}.lead_edge);
  for (const std::string name : {"medium.yaml", "medium_5hz.yaml", "medium_4joint.yaml"}) {
    const auto shipped = medium::load_medium_config(share() + "/config/" + name);
    EXPECT_FALSE(shipped.edge_pose.has_value()) << name;
    EXPECT_FALSE(shipped.edge_seed || shipped.lead_edge) << name;
  }
  const auto dir = std::filesystem::temp_directory_path();
  const auto good = dir / ("medium_edge_" + std::to_string(::getpid()) + ".yaml");
  std::ofstream(good) << "passage:\n  edge_pose: [0.34, 0.92, -1.31, 0.92, 1.63, 0.04]\n  edge_seed: true\n  lead_edge: true\n";
  const auto c = medium::load_medium_config(good.string());
  ASSERT_TRUE(c.edge_pose.has_value());
  EXPECT_DOUBLE_EQ((*c.edge_pose)(0), 0.34);
  EXPECT_DOUBLE_EQ((*c.edge_pose)(5), 0.04);
  EXPECT_TRUE(c.edge_seed);
  EXPECT_TRUE(c.lead_edge);
  int n = 0;
  for (const std::string text : {"passage:\n  edge_pose: [0.34, 0.92, -1.31, 0.92, 1.63]\n", "passage:\n  edge_seed: true\n",
                                 "passage:\n  lead_edge: true\n", "passage:\n  edge_pose: [0, 0, 0, 0, 0, x]\n"}) {
    const auto bad = dir / ("medium_edge_bad_" + std::to_string(::getpid()) + "_" + std::to_string(n++) + ".yaml");
    std::ofstream(bad) << text;
    EXPECT_THROW(medium::load_medium_config(bad.string()), std::runtime_error) << text;
  }
}

TEST(MediumConfig, TiltSeedKeysLoadOffInCodeAndOnInTheSixJointProfiles)
{
  // passage.tilt_seeds (pose seeds "pose+joint:offset"; none: off) and
  // passage.tilt_seed_gain_m (0.02 m). The six-joint profiles ship two seeds rolling the forearm, one each way; the
  // four-joint option, which does not plan wrist_1, none.
  EXPECT_TRUE(medium::MediumConfig{}.tilt_seeds.empty());
  EXPECT_DOUBLE_EQ(medium::MediumConfig{}.tilt_seed_gain_m, 0.02);
  for (const std::string name : {"medium.yaml", "medium_5hz.yaml"}) {
    const auto shipped = medium::load_medium_config(share() + "/config/" + name);
    ASSERT_EQ(shipped.tilt_seeds.size(), 2u) << name;
    for (const auto & seed : shipped.tilt_seeds) EXPECT_NE(seed.find("wrist_1_joint:"), std::string::npos) << seed;
    EXPECT_NE(shipped.tilt_seeds[0], shipped.tilt_seeds[1]) << name;
    EXPECT_DOUBLE_EQ(shipped.tilt_seed_gain_m, 0.02) << name;
  }
  EXPECT_TRUE(medium::load_medium_config(share() + "/config/medium_4joint.yaml").tilt_seeds.empty());
  const auto dir = std::filesystem::temp_directory_path();
  const auto good = dir / ("medium_tilt_" + std::to_string(::getpid()) + ".yaml");
  std::ofstream(good) << "passage:\n  commitment: true\n  tilt_seeds: [\"level_extension+wrist_1_joint:0.5\", fold]\n"
                         "  tilt_seed_gain_m: 0.05\n";
  const auto c = medium::load_medium_config(good.string());
  EXPECT_EQ(c.tilt_seeds, (std::vector<std::string>{"level_extension+wrist_1_joint:0.5", "fold"}));
  EXPECT_DOUBLE_EQ(c.tilt_seed_gain_m, 0.05);
  int n = 0;
  for (const std::string text : {"passage:\n  tilt_seeds: 3\n", "passage:\n  tilt_seeds: [1, 2]\n",
                                 "passage:\n  tilt_seed_gain_m: -0.01\n", "passage:\n  tilt_seed_gain_m: x\n",
                                 "passage:\n  tilt_seeds: [previous]\n",
                                 // without the commitment no passage is built and no seed is ever offered
                                 "passage:\n  tilt_seeds: [fold]\n", "passage:\n  commitment: false\n  tilt_seeds: [fold]\n"}) {
    const auto bad = dir / ("medium_tilt_bad_" + std::to_string(::getpid()) + "_" + std::to_string(n++) + ".yaml");
    std::ofstream(bad) << text;
    EXPECT_THROW(medium::load_medium_config(bad.string()), std::runtime_error) << text;
  }
}

// --- the passage clearance ---

// A door at x = 0 across a route along +x from x = -4 (the door at s = 4): posts 1.05 m apart, 0.06 m thick and 0.22 m
// deep up to 2.1 m, a header above (the frames of the test bed's door B and room R4's door)
static mpc::World door_world()
{
  return world_of({wb::Box{"jamb_left", Eigen::Vector3d(0.0, 0.555, 1.05), Eigen::Vector3d(0.22, 0.06, 2.1), 0.0},
                   wb::Box{"jamb_right", Eigen::Vector3d(0.0, -0.555, 1.05), Eigen::Vector3d(0.22, 0.06, 2.1), 0.0},
                   wb::Box{"header", Eigen::Vector3d(0.0, 0.0, 2.55), Eigen::Vector3d(0.22, 1.17, 0.9), 0.0}});
}

// The posture the robot passed door B with: the panel about half a metre across the door.
static Joints blend()
{
  Joints q;
  q << 0.48, 0.84, -1.42, 0.97, 1.65, 0.12;
  return q;
}

static medium::MediumConfig clearance_on(double weight = 200.0, double target = 0.15)
{
  medium::MediumConfig c = passage_on();
  c.weights.passage_clearance = weight;
  c.passage_clearance_m = target;
  return c;
}

static medium::RouteTask door_task(const mpc::Route & route, double s0)
{
  medium::RouteTask t = task_on(route);
  t.s0 = s0;
  t.passage = medium::Passage{3.4, 4.6, 4.0};
  return t;
}

TEST(MediumConfig, PassageClearanceKeysAreOffInCodeAndOnInTheShippedProfiles)
{
  // weights.passage_clearance (>= 0; 0: off), passage.clearance_m (above the arm margin; 0.10),
  // passage.retry_passable_seed (false)
  EXPECT_DOUBLE_EQ(medium::MediumConfig{}.weights.passage_clearance, 0.0);
  EXPECT_DOUBLE_EQ(medium::MediumConfig{}.passage_clearance_m, 0.10);
  EXPECT_FALSE(medium::MediumConfig{}.retry_passable_seed);
  for (const std::string name : {"medium.yaml", "medium_5hz.yaml", "medium_4joint.yaml"}) {
    const auto shipped = medium::load_medium_config(share() + "/config/" + name);
    // the shipped profiles turn the term on; the code default stays off
    EXPECT_DOUBLE_EQ(shipped.weights.passage_clearance, 200.0) << name;
    EXPECT_DOUBLE_EQ(shipped.passage_clearance_m, 0.15) << name;
    EXPECT_FALSE(shipped.retry_passable_seed) << name;
  }
  const auto dir = std::filesystem::temp_directory_path();
  const auto good = dir / ("medium_clearance_" + std::to_string(::getpid()) + ".yaml");
  std::ofstream(good) << "passage:\n  clearance_m: 0.15\n  retry_passable_seed: true\nweights:\n  passage_clearance: 200.0\n";
  const auto c = medium::load_medium_config(good.string());
  EXPECT_DOUBLE_EQ(c.passage_clearance_m, 0.15);
  EXPECT_TRUE(c.retry_passable_seed);
  EXPECT_DOUBLE_EQ(c.weights.passage_clearance, 200.0);
  int n = 0;
  for (const std::string text : {"passage:\n  clearance_m: 0.05\n", "weights:\n  passage_clearance: -1.0\n"}) {
    const auto bad = dir / ("medium_clearance_bad_" + std::to_string(::getpid()) + "_" + std::to_string(n++) + ".yaml");
    std::ofstream(bad) << text;
    EXPECT_THROW(medium::load_medium_config(bad.string()), std::runtime_error) << text;
  }
}

TEST(Problem, PassageClearanceIsOffWithoutTheWeightOrAPassage)
{
  const auto route = straight_route(-4.0, 3.0);
  const auto world = door_world();
  const auto p = problem(clearance_on());
  const medium::Trajectory still = moving(p, state(-3.0, 0.0, 0.0, blend()), 0.0);
  // off: no term at all
  EXPECT_EQ(problem(passage_on()).cost_terms(still, door_task(route, 1.0), world, 0.0).count("passage_clearance"), 0u);
  // on, without a passage: nothing to price
  medium::RouteTask none = task_on(route);
  none.s0 = 1.0;
  EXPECT_FALSE(p.passage_clearance(still, none, world, 0.0).has_value());
  EXPECT_DOUBLE_EQ(p.cost_terms(still, none, world, 0.0).at("passage_clearance"), 0.0);
  // on, with the robot past the passage's end: nothing either
  EXPECT_FALSE(p.passage_clearance(moving(p, state(0.8, 0.0, 0.0, blend()), 0.0), door_task(route, 4.8), world, 0.0)
                 .has_value());
}

TEST(Problem, PassageClearancePricesTheEndPostureOverThePassage)
{
  // a plan ending before the door: its last posture placed on the route over the passage (s 3.4-4.6, every 0.2 m);
  // the blend's panel comes within about 0.06 m of a post 0.2-0.4 m past the door line (its rear passes it), the
  // upright panel keeps 0.18 m of the header and more of the posts
  const auto route = straight_route(-4.0, 3.0);
  const auto world = door_world();
  const auto p = problem(clearance_on(200.0, 0.15));
  auto plan = [&](const Joints & q) { return moving(p, state(-3.0, 0.0, 0.0, q), 0.0); };
  const auto b = p.passage_clearance(plan(blend()), door_task(route, 1.0), world, 0.0);
  const auto v = p.passage_clearance(plan(pose("vertical_carry")), door_task(route, 1.0), world, 0.0);
  ASSERT_TRUE(b.has_value() && v.has_value());
  EXPECT_EQ(b->sample, -1) << "the end posture placed";
  EXPECT_NEAR(b->at(1), 0.0, 1e-9) << "on the route";
  EXPECT_GT(b->at(0), 0.1) << "past the door line";
  EXPECT_NEAR(b->distance_m, 0.06, 0.01);
  EXPECT_NEAR(v->distance_m, 0.18, 0.01);
  auto term = [&](const Joints & q) {
    return p.cost_terms(plan(q), door_task(route, 1.0), world, 0.0).at("passage_clearance");
  };
  EXPECT_GT(term(blend()), 0.0);
  EXPECT_DOUBLE_EQ(term(pose("vertical_carry")), 0.0);
  // a lower target prices less of the blend's pass
  const auto p10 = problem(clearance_on(200.0, 0.10));
  EXPECT_LT(p10.cost_terms(plan(blend()), door_task(route, 1.0), world, 0.0).at("passage_clearance"), term(blend()));
}

TEST(Problem, PassageClearanceUsesThePlansOwnSamplesWithinThePassage)
{
  const auto route = straight_route(-4.0, 3.0);
  const auto world = door_world();
  const auto p = problem(clearance_on());
  // 0.2 m/s from x = -1: the plan passes the whole passage (x -0.6 to 0.6) within its 8 s
  const auto c = p.passage_clearance(moving(p, state(-1.0, 0.0, 0.0, blend()), 0.2), door_task(route, 3.0), world, 0.0);
  ASSERT_TRUE(c.has_value());
  ASSERT_GE(c->sample, 1) << "a sample of the plan's own";
  EXPECT_NEAR(c->at(1), 0.0, 1e-6) << "the plan's own base pose";
  EXPECT_GT(c->at(0), 0.1) << "past the door line, where the panel's rear passes the post";
  EXPECT_NEAR(c->distance_m, 0.06, 0.01);
}

TEST(Problem, PassageClearanceIgnoresTheBaseRows)
{
  // low walls 0.085 m beside the wheels at the narrowest point: only the base is near them, the panel a metre above
  const auto route = straight_route(-4.0, 3.0);
  const auto walls = world_of({wb::Box{"low_left", Eigen::Vector3d(0.0, 0.5, 0.15), Eigen::Vector3d(0.4, 0.1, 0.3), 0.0},
                               wb::Box{"low_right", Eigen::Vector3d(0.0, -0.5, 0.15), Eigen::Vector3d(0.4, 0.1, 0.3), 0.0}});
  const auto p = problem(clearance_on());
  const medium::Trajectory t = moving(p, state(-3.0, 0.0, 0.0, pose("carry")), 0.0);
  const auto c = p.passage_clearance(t, door_task(route, 1.0), walls, 0.0);
  ASSERT_TRUE(c.has_value());
  EXPECT_GT(c->distance_m, 0.3) << "the walls are 0.085 m from the wheels";
  EXPECT_DOUBLE_EQ(p.cost_terms(t, door_task(route, 1.0), walls, 0.0).at("passage_clearance"), 0.0);
}

TEST(Problem, PassageClearanceGradientPredictsTheMeritChange)
{
  // the hinge enters the QP as the clearance hinge does (Gauss-Newton on target - d through the row's gradient): for
  // the placed end posture through the last sample's joints, for the plan's own sample through its whole state
  const auto route = straight_route(-4.0, 3.0);
  const auto world = door_world();
  // (target 0.10 m: the blend is priced from about 0.1 to 0.5 m past the door line, none where the samples fade; the
  // moving plan reaches past the passage, so no placed stretch varies with the step)
  const auto p = problem(clearance_on(200.0, 0.10)), p0 = problem(passage_on());
  for (const auto & [x0, speed, s0] : {std::tuple{-3.0, 0.0, 1.0}, std::tuple{-1.0, 0.25, 3.0}}) {
    const medium::RouteTask task = door_task(route, s0);
    const medium::Trajectory t = moving(p, state(x0, 0.0, 0.0, blend()), speed);
    ASSERT_GT(p.cost_terms(t, task, world, 0.0).at("passage_clearance"), 0.0) << x0;
    const medium::MediumQp lin = p.linearize(t, task, world, 0.0, 1.0), lin0 = p0.linearize(t, task, world, 0.0, 1.0);
    std::mt19937 rng(11);
    std::normal_distribution<double> g(0.0, 1.0);
    Eigen::VectorXd v(lin.parameters);
    for (int i = 0; i < v.size(); ++i) v(i) = g(rng);
    v.normalize();
    const double eps = 1e-4;
    auto term = [&](const medium::Trajectory & x) { return p.cost_terms(x, task, world, 0.0).at("passage_clearance"); };
    const double fd = (term(p.apply(t, eps * v)) - term(p.apply(t, -eps * v))) / (2 * eps);
    const double g_term = (lin.qp.g.head(lin.parameters) - lin0.qp.g.head(lin0.parameters)).dot(v);
    ASSERT_GT(std::abs(fd), 1e-6) << x0 << ": the step moves the term";
    EXPECT_NEAR(g_term, fd, 1e-3 * std::max(1.0, std::abs(fd))) << x0;
  }
}

// The weights pinned. A beam 0.08 m above the carried panel's top (1.32 m) along the
// whole route: every judged state keeps the same distance, so the term is 0.5 w h^2 times the summed weights.
static mpc::World beam_over_route()
{
  return world_of({wb::Box{"beam", Eigen::Vector3d(-1.0, 0.0, 1.45), Eigen::Vector3d(8.0, 2.0, 0.1), 0.0}});
}

TEST(Problem, PassageClearanceWeighsEachStateByItsTime)
{
  // the passage s 3.4-4.6 (x -0.6 to 0.6); the seeds' speed there v (no speed schedule: the full share)
  const auto route = straight_route(-4.0, 3.0);
  const auto world = beam_over_route();
  const auto c = clearance_on(200.0, 0.15);
  const auto p = problem(c);
  const double v = c.speed_fraction * p.limits().v_max, horizon = (p.samples() - 1) * c.collision_dt;
  auto at = [&](double x) {
    const medium::Trajectory t = moving(p, state(x, 0.0, 0.0, pose("carry")), 0.0);
    const medium::RouteTask task = door_task(route, x + 4.0);
    const auto pc = p.passage_clearance(t, task, world, 0.0);
    EXPECT_TRUE(pc.has_value());
    const double h = 0.15 - pc->distance_m;
    return std::pair{p.cost_terms(t, task, world, 0.0).at("passage_clearance"), 0.5 * 200.0 * h * h};
  };
  {  // standing 2.6 m before the passage: no sample in it, the last posture over all of it (1.2 m at v)
    const auto [term, unit] = at(-3.0);
    ASSERT_GT(unit, 0.0);
    EXPECT_NEAR(term, unit * 1.2 / v, 1e-9 * term);
  }
  {  // standing at the door: every sample in it (the horizon), the last posture over the unreached 0.6 m only
    const auto [term, unit] = at(0.0);
    EXPECT_NEAR(term, unit * (horizon + 0.6 / v), 1e-9 * term);
  }
  {  // standing 0.1 m before it: the samples at half their share (the fade), the last posture over all of it
    const auto [term, unit] = at(-0.7);
    EXPECT_NEAR(term, unit * (0.5 * horizon + 1.2 / v), 1e-9 * term);
  }
}

TEST(Problem, PassageClearanceIsContinuousAsThePlanReachesIntoThePassage)
{
  // the plan's end swept from 2.6 m before the passage to its end (speeds 0.05-0.45 m/s over the 8 s): samples enter
  // as the placed stretches give their share up, without a step (a sample's whole share at once would be ~0.08)
  const auto route = straight_route(-4.0, 3.0);
  const auto world = beam_over_route();
  const auto p = problem(clearance_on(200.0, 0.15));
  const medium::RouteTask task = door_task(route, 1.0);
  double last = -1.0, largest_step = 0.0;
  for (double speed = 0.05; speed <= 0.45 + 1e-9; speed += 0.0005) {
    const double term = p.cost_terms(moving(p, state(-3.0, 0.0, 0.0, pose("carry")), speed), task, world, 0.0)
                          .at("passage_clearance");
    if (last >= 0.0) largest_step = std::max(largest_step, std::abs(term - last));
    last = term;
  }
  EXPECT_LT(largest_step, 0.03);
}

TEST(Problem, PassageClearanceGradientHoldsWithSamplesAndThePlacedPostureTogether)
{
  // a plan ending inside the passage (x 0.2 of the door's -0.6 to 0.6): its samples and its placed last posture both
  // priced; a step in the joints only (the base, and so each state's weight, unchanged) moves the term by g . dp
  const auto route = straight_route(-4.0, 3.0);
  const auto world = door_world();
  const auto p = problem(clearance_on(200.0, 0.10)), p0 = problem(passage_on());
  const medium::RouteTask task = door_task(route, 3.0);
  const medium::Trajectory t = moving(p, state(-1.0, 0.0, 0.0, blend()), 0.15);
  ASSERT_GT(p.cost_terms(t, task, world, 0.0).at("passage_clearance"), 0.0);
  const medium::MediumQp lin = p.linearize(t, task, world, 0.0, 1.0), lin0 = p0.linearize(t, task, world, 0.0, 1.0);
  const int nf = p.basis().free_parameters();
  std::mt19937 rng(13);
  std::normal_distribution<double> g(0.0, 1.0);
  Eigen::VectorXd v = Eigen::VectorXd::Zero(lin.parameters);
  for (int i = 3 * nf; i < v.size(); ++i) v(i) = g(rng);  // the joints' parameters only
  v.normalize();
  const double eps = 1e-4;
  auto term = [&](const medium::Trajectory & x) { return p.cost_terms(x, task, world, 0.0).at("passage_clearance"); };
  const double fd = (term(p.apply(t, eps * v)) - term(p.apply(t, -eps * v))) / (2 * eps);
  const double g_term = (lin.qp.g.head(lin.parameters) - lin0.qp.g.head(lin0.parameters)).dot(v);
  ASSERT_GT(std::abs(fd), 1e-6);
  EXPECT_NEAR(g_term, fd, 1e-3 * std::max(1.0, std::abs(fd)));
}

// --- the passage clearance's target per passage ---

TEST(Problem, PassageRoomIsTheArmAndPanelsLeastDistanceOverThePassage)
{
  // a posture placed on the route over the whole passage (as the term places the last posture): the upright panel
  // keeps 0.18 m (the header), the blend about 0.06 m (its rear at a post); nothing without a passage
  const auto route = straight_route(-4.0, 3.0);
  const auto world = door_world();
  const auto p = problem(clearance_on());
  const auto up = p.passage_room(pose("vertical_carry"), door_task(route, 1.0), world, 0.0);
  const auto b = p.passage_room(blend(), door_task(route, 1.0), world, 0.0);
  ASSERT_TRUE(up.has_value() && b.has_value());
  EXPECT_NEAR(*up, 0.18, 0.01);
  EXPECT_NEAR(*b, 0.06, 0.01);
  medium::RouteTask none = task_on(route);
  EXPECT_FALSE(p.passage_room(blend(), none, world, 0.0).has_value());
}

TEST(Problem, PassageClearanceUsesTheTasksTarget)
{
  // RouteTask::passage_target_m (the planner's target for the passage) replaces passage.clearance_m
  const auto route = straight_route(-4.0, 3.0);
  const auto world = door_world();
  const auto p = problem(clearance_on(200.0, 0.15));
  const medium::Trajectory t = moving(p, state(-3.0, 0.0, 0.0, blend()), 0.0);
  auto term = [&](std::optional<double> target) {
    medium::RouteTask task = door_task(route, 1.0);
    task.passage_target_m = target;
    return p.cost_terms(t, task, world, 0.0).at("passage_clearance");
  };
  ASSERT_GT(term(std::nullopt), 0.0);
  EXPECT_DOUBLE_EQ(term(0.15), term(std::nullopt));
  EXPECT_DOUBLE_EQ(term(0.05), 0.0) << "the blend keeps about 0.06 m";
  EXPECT_LT(term(0.08), term(0.15));
}

TEST(MediumConfig, InsideSideRuleIsOffInCodeAndOnInTheShippedProfiles)
{
  // Passage.inside_side_rule (the code default false)
  EXPECT_FALSE(medium::MediumConfig{}.inside_side_rule);
  for (const std::string name : {"medium.yaml", "medium_5hz.yaml", "medium_4joint.yaml"})
    // on in the shipped profiles; the code default stays off
    EXPECT_TRUE(medium::load_medium_config(share() + "/config/" + name).inside_side_rule) << name;
  const auto good = std::filesystem::temp_directory_path() / ("medium_side_rule_" + std::to_string(::getpid()) + ".yaml");
  std::ofstream(good) << "passage:\n  inside_side_rule: true\n";
  EXPECT_TRUE(medium::load_medium_config(good.string()).inside_side_rule);
}

// --- the pan limit ---

TEST(Problem, PanLimitTightensTheShoulderPansRange)
{
  // pan_limit_rad (0: off, the URDF's range): the medium planner's own range of the shoulder pan, so a plan cannot
  // carry the panel far past edge-on (with the weak carry pull off the pan drifted to 2.2-2.9 rad in the tight straight
  // gaps)
  EXPECT_DOUBLE_EQ(medium::MediumConfig{}.pan_limit_rad, 0.0);
  EXPECT_GT(problem().limits().q_max(0), 2.9);
  medium::MediumConfig c;
  c.pan_limit_rad = 1.9;
  const auto p = problem(c);
  EXPECT_DOUBLE_EQ(p.limits().q_max(0), 1.9);
  EXPECT_DOUBLE_EQ(p.limits().q_min(0), -1.9);
  EXPECT_DOUBLE_EQ(p.limits().q_max(1), problem().limits().q_max(1)) << "the other joints keep their range";
  // a plan holding the pan at 2.5 rad violates the hull only with the limit
  Joints q = pose("vertical_carry");
  q(0) = 2.5;
  const auto world = world_of({});
  EXPECT_LT(problem().violations(moving(p, state(0.0, 0.0, 0.0, q), 0.0), world, 0.0).hull, 1e-9);
  EXPECT_NEAR(p.violations(moving(p, state(0.0, 0.0, 0.0, q), 0.0), world, 0.0).hull, 0.6, 1e-6);
}

TEST(MediumConfig, PanLimitLoadsOffByDefaultAndRefusesANegativeValue)
{
  for (const std::string name : {"medium.yaml", "medium_5hz.yaml", "medium_4joint.yaml"})
    EXPECT_DOUBLE_EQ(medium::load_medium_config(share() + "/config/" + name).pan_limit_rad, 0.0) << name;
  const auto dir = std::filesystem::temp_directory_path();
  const auto good = dir / ("medium_pan_" + std::to_string(::getpid()) + ".yaml");
  std::ofstream(good) << "pan_limit_rad: 1.9\n";
  EXPECT_DOUBLE_EQ(medium::load_medium_config(good.string()).pan_limit_rad, 1.9);
  const auto bad = dir / ("medium_pan_bad_" + std::to_string(::getpid()) + ".yaml");
  std::ofstream(bad) << "pan_limit_rad: -1.0\n";
  EXPECT_THROW(medium::load_medium_config(bad.string()), std::runtime_error);
}
