// The medium planner on synthetic scenes: multi-start SCP, selection, homotopy
// hysteresis, the solve cap and the arc-length samples. The closed loops advance the measured state along each
// published plan by 0.2 s (a kinematic stand-in for the MPC and the robot).
#include <gtest/gtest.h>
#include <chrono>
#include <thread>
#include <set>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

#include "wholebody/medium/planner.hpp"
#include "wholebody/medium/scp.hpp"
#include "medium_support.hpp"

namespace
{
using namespace medium_test;

medium::MediumConfig test_config()
{
  medium::MediumConfig c;
  c.torque_dt = 0.48;   // fewer torque rows (every third sample): these tests check behaviour
  c.solve_cap_s = 5.0;  // no cap in behaviour tests
  return c;
}

medium::MediumPlanner planner(medium::MediumConfig c = test_config())
{
  std::map<std::string, Joints> poses;
  for (const auto & item : payload().at("poses_rad").items()) poses[item.key()] = pose(item.key());
  const Eigen::Vector3d half = primitives().back().dims;  // the payload box, appended last (half extents)
  return medium::MediumPlanner(problem(c), medium::make_dense_solver(c.qp_backend, medium::DenseQpOptions{c.qp_tolerance}),
                            poses, half);
}

wb::Box wall(double x0, double x1, double y0, double y1, double z0 = 0.0, double z1 = 2.0)
{
  return {"wall", Eigen::Vector3d(0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)),
          Eigen::Vector3d(x1 - x0, y1 - y0, z1 - z0), 0.0};
}

struct Loop
{
  medium::MediumPlanner & p;
  mpc::State x;
  Eigen::Matrix<double, 9, 1> rate = Eigen::Matrix<double, 9, 1>::Zero();
  double now = 0.0;

  // One cycle: plan, then move to the plan's state 0.2 s ahead.
  const medium::PlanOutput & step(const mpc::World & world)
  {
    const auto & out = p.plan(now, x, rate, world);
    const medium::Trajectory * t = p.last_trajectory();
    x = p.problem().state_at(*t, 2);
    rate = p.problem().rate_at(*t, 2);
    now += 0.2;
    return out;
  }
};

TEST(Planner, ShortRouteEndsAtGoal)
{
  // 1.5 m to the goal: the reference speed tapers over the last metre (as the MPC's), so the plans arrive over several
  // horizons (receding); the robot settles at the goal without overshooting it, slowing down on the way in.
  auto pl = planner();
  const mpc::Route route = straight_route(0.0, 1.5);
  pl.set_route(route, {1.5, 0.0, 0.0}, 1);
  Loop loop{pl, state(0, 0, 0, pose("carry"))};
  double furthest = 0.0;
  for (int cycle = 0; cycle < 100; ++cycle) {
    const auto & out = loop.step(world_of({}));
    ASSERT_EQ(out.status, "ok") << "cycle " << cycle;
    furthest = std::max(furthest, loop.x(0));
    for (size_t i = 1; i < out.samples.size(); ++i)
      // slowing down, but never planned below the breakaway before the goal (as the MPC)
      if (out.samples[i].x > 1.0)
        EXPECT_LE(out.samples[i].speed, std::max(out.samples[i - 1].speed, limits().breakaway.linear_mps) + 1e-3)
          << out.samples[i].x;
    EXPECT_LE(out.splice_s, route.length() + 1e-9);
  }
  EXPECT_LT(std::abs(loop.x(0) - 1.5), 0.03) << loop.x(0);
  EXPECT_LE(furthest, 1.52);
}

namespace
{
// The plan's base position at time tau, linear between its display samples (every 0.1 s).
Eigen::Vector2d base_at(const medium::PlanOutput & out, double tau)
{
  const auto & d = out.display;
  for (size_t i = 1; i < d.size(); ++i)
    if (tau <= d[i][0]) {
      const double u = (tau - d[i - 1][0]) / (d[i][0] - d[i - 1][0]);
      return Eigen::Vector2d(d[i - 1][1] + u * (d[i][1] - d[i - 1][1]), d[i - 1][2] + u * (d[i][2] - d[i - 1][2]));
    }
  return Eigen::Vector2d(d.back()[1], d.back()[2]);
}
}  // namespace

// ---- reservations the robot is already inside, and the stop plan ----
namespace
{
mpc::ObstacleBox reserved_box(const std::string & name, double x0, double x1, double y0, double y1)
{
  mpc::ObstacleBox b{name, Eigen::Isometry3d::Identity(), Eigen::Vector3d(x1 - x0, y1 - y0, 1.8)};
  b.pose.translation() = Eigen::Vector3d(0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.9);
  return b;
}
}  // namespace

TEST(Planner, MarginViolationMeasuresHowDeepTheStartIsInABox)
{
  const auto pl = planner();
  const auto & p = pl.problem();
  const mpc::State x = state(0.0, 0.0, 0.0, pose("carry"));
  EXPECT_LE(p.margin_violation(x, reserved_box("far", 3.0, 4.0, -1.0, 1.0), 0.0), 0.0);  // clear of it
  const double near = p.margin_violation(x, reserved_box("near", 0.52, 2.0, -1.0, 1.0), 0.0);
  const double nearer = p.margin_violation(x, reserved_box("nearer", 0.49, 2.0, -1.0, 1.0), 0.0);
  EXPECT_GT(near, 0.0);  // within the medium planner's margins of the robot
  EXPECT_NEAR(nearer - near, 0.03, 1e-3);
}

TEST(Planner, FitReservationsDropsAStripAndShrinksAStopBox)
{
  const auto pl = planner();
  const auto & p = pl.problem();
  const mpc::State x = state(0.0, 0.0, 0.0, pose("carry"));
  // clear of the robot: untouched, no stop
  const auto clear = medium::fit_reservations(p, x, {reserved_box("reserve/w/ahead", 3.0, 4.2, -2.0, 2.0), reserved_box("reserve/w/stop", 3.0, 4.2, 1.0, 2.2)}, 0.35, 0.0);
  EXPECT_FALSE(clear.stop);
  ASSERT_EQ(clear.boxes.size(), 2u);
  EXPECT_DOUBLE_EQ(clear.boxes[0].size.x(), 1.2);
  // the robot inside a walking worker's strip: the strip is dropped and the robot must stop (it stops as soon as
  // it can); the strip behind a worker counts the same
  for (const char * name : {"reserve/w/ahead", "reserve/w/back"}) {
    const auto inside = medium::fit_reservations(p, x, {reserved_box(name, -0.6, 0.6, -2.0, 2.0)}, 0.35, 0.0);
    EXPECT_TRUE(inside.stop) << name;
    EXPECT_TRUE(inside.boxes.empty()) << name;
  }
  // within the margins of a stop box by up to 5 cm (tracking error while passing): shrunk just enough that the start
  // is clear of it; the robot does not stop and the box keeps its name. Mutant: dropped
  const mpc::ObstacleBox stop = reserved_box("reserve/w/stop", 0.54, 2.0, -0.6, 0.6);
  const double depth = p.margin_violation(x, stop, 0.0);
  ASSERT_GT(depth, 0.0);
  ASSERT_LT(depth, 0.05);
  const auto shrunk = medium::fit_reservations(p, x, {stop}, 0.35, 0.0);
  EXPECT_FALSE(shrunk.stop);
  ASSERT_EQ(shrunk.boxes.size(), 1u);
  EXPECT_EQ(shrunk.boxes.front().name, "reserve/w/stop");
  EXPECT_LE(p.margin_violation(x, shrunk.boxes.front(), 0.0), 0.0);
  EXPECT_NEAR(stop.size.x() - shrunk.boxes.front().size.x(), 2.0 * (depth + 0.005), 1e-9);
  EXPECT_NEAR(stop.size.y() - shrunk.boxes.front().size.y(), 2.0 * (depth + 0.005), 1e-9);
  // deeper than that (a worker stopped close to the robot, or the tolerance is used up): the box goes back to the
  // worker's own, and the original is listed as `deep`: the stepper then refuses the commands that would bring the
  // robot closer to it (not every command, and whatever side the worker is on)
  const mpc::ObstacleBox close = reserved_box("reserve/w/stop", 0.46, 2.0, -0.6, 0.6);
  const auto deep = medium::fit_reservations(p, x, {close}, 0.35, 0.0);
  EXPECT_FALSE(deep.stop);
  ASSERT_EQ(deep.boxes.size(), 1u);
  EXPECT_NEAR(deep.boxes.front().size.x(), 1.54 - 0.7, 1e-9);
  ASSERT_EQ(deep.deep.size(), 1u);
  EXPECT_NEAR(deep.deep.front().size.x(), 1.54, 1e-9);  // as given: what the robot must not come closer to
  EXPECT_TRUE(shrunk.deep.empty());
  EXPECT_TRUE(clear.deep.empty());
}

TEST(Planner, SampleTimesIncreaseAndMatchTheTrajectory)
{
  // Each arc-length sample carries a trajectory time (the MPC's time-indexed speed): never decreasing, the
  // planned base at the sample's position then (its departure).
  auto pl = planner();
  pl.set_route(straight_route(0.0, 4.0), {4.0, 0.0, 0.0}, 1);
  Loop loop{pl, state(0, 0, 0, pose("carry"))};
  for (int cycle = 0; cycle < 5; ++cycle) {
    const auto & out = loop.step(world_of({}));
    ASSERT_EQ(out.status, "ok") << cycle;
    ASSERT_GE(out.samples.size(), 3u);
    EXPECT_GE(out.samples.front().t, 0.0);
    EXPECT_LT(out.samples.front().t, 0.5) << "the base leaves the start early (a sample's time is its departure)";
    EXPECT_LE(out.samples.back().t, 8.0 + 1e-9);
    EXPECT_GT(out.samples.back().t, 1.0) << "the samples span the plan in time";
    for (size_t i = 1; i < out.samples.size(); ++i) {
      const auto & a = out.samples[i - 1];
      const auto & b = out.samples[i];
      EXPECT_GE(b.t, a.t) << i;
      if (b.s > a.s) EXPECT_GT(b.t, a.t) << i;
      EXPECT_LT((base_at(out, b.t) - Eigen::Vector2d(b.x, b.y)).norm(), 3e-3) << "cycle " << cycle << " sample " << i;
    }
  }
}


TEST(Planner, SampleDtAddsSamplesInTime)
{
  // With sample_dt 0.2 a sample at least every 0.2 s of plan time (the dense step 0.02 s), so an arm
  // motion or a turn without base travel has samples in time; the arc samples are still there (every sample_ds).
  auto c = test_config();
  c.sample_dt = 0.2;
  auto pl = planner(c);
  pl.set_route(straight_route(0.0, 4.0), {4.0, 0.0, 0.0}, 1);
  const auto & out = pl.plan(0.0, state(0, 0, 0, pose("carry")), Eigen::Matrix<double, 9, 1>::Zero(), world_of({}));
  ASSERT_EQ(out.status, "ok");
  ASSERT_GE(out.samples.size(), 40u);
  for (size_t i = 1; i < out.samples.size(); ++i) {
    EXPECT_LE(out.samples[i].t - out.samples[i - 1].t, 0.2 + 0.02 + 1e-9) << i;
    EXPECT_LE(out.samples[i].s - out.samples[i - 1].s, c.sample_ds + 0.02) << i;
  }
  EXPECT_NEAR(out.samples.back().t, 8.0, 1e-9);
}

TEST(Planner, SampleTimesAreWhenTheBaseLeavesTheSample)
{
  // While the planned base stays at a sample (within 1 mm of its arc), the sample's time moves on, so
  // a planned wait shows in the times (the MPC's time-indexed speed lifts nothing through it). A plan from rest dwells
  // at its start for a moment (its first sample's time > 0), and the base is at each sample's position at that sample's
  // time.
  auto pl = planner();
  pl.set_route(straight_route(0.0, 0.6), {0.6, 0.0, 0.0}, 1);
  const auto & out = pl.plan(0.0, state(0, 0, 0, pose("carry")), Eigen::Matrix<double, 9, 1>::Zero(), world_of({}));
  ASSERT_EQ(out.status, "ok");
  ASSERT_GE(out.display.size(), 2u);
  EXPECT_GT(out.samples.front().t, 0.0) << "a plan from rest dwells at its start";
  EXPECT_LT((base_at(out, out.samples.front().t) - Eigen::Vector2d(0.0, 0.0)).norm(), 2e-3);
  for (const auto & smp : out.samples)
    EXPECT_LT((base_at(out, smp.t) - Eigen::Vector2d(smp.x, smp.y)).norm(), 3e-3) << "the base is at the sample then";
}

// ---- the medium planner's seeds side by side ----
namespace
{
medium::MediumConfig parallel_config(int workers)
{
  medium::MediumConfig c = test_config();
  c.parallel_seeds = workers;
  return c;
}

// The first two cycles (a full multi-start, then the incumbent and a seed) along a route past a wall
std::vector<medium::PlanOutput> two_cycles(medium::MediumPlanner & pl)
{
  const mpc::World world = world_of({wall(1.5, 1.7, 0.45, 2.0)});
  pl.set_route(straight_route(0.0, 4.0), {4.0, 0.0, 0.0}, 1);
  Loop loop{pl, state(0, 0, 0, pose("carry"))};
  std::vector<medium::PlanOutput> out;
  out.push_back(loop.step(world));
  out.push_back(loop.step(world));
  return out;
}

void expect_same_plan(const medium::PlanOutput & a, const medium::PlanOutput & b, const std::string & what)
{
  EXPECT_EQ(a.seed, b.seed) << what;
  EXPECT_EQ(a.status, b.status) << what;
  EXPECT_EQ(a.cost, b.cost) << what;
  EXPECT_EQ(a.display, b.display) << what;
  ASSERT_EQ(a.seeds.size(), b.seeds.size()) << what;
  for (size_t i = 0; i < a.seeds.size(); ++i) {
    EXPECT_EQ(a.seeds[i].name, b.seeds[i].name) << what << " seed " << i;
    EXPECT_EQ(a.seeds[i].iterations, b.seeds[i].iterations) << what << " seed " << i;
    EXPECT_EQ(a.seeds[i].merit, b.seeds[i].merit) << what << " seed " << i;
  }
  EXPECT_EQ(a.round_lanes, b.round_lanes) << what;
}
}  // namespace

TEST(Planner, OneWorkerLeavesTheRoundTraceEmpty)
{
  auto serial = planner();
  for (const auto & out : two_cycles(serial)) {
    EXPECT_TRUE(out.round_lanes.empty());
    EXPECT_TRUE(out.round_wall_s.empty());
  }
  auto par = planner(parallel_config(4));
  for (const auto & out : two_cycles(par)) {
    ASSERT_FALSE(out.round_lanes.empty());
    EXPECT_EQ(out.round_wall_s.size(), out.round_lanes.size());
    for (const auto & round : out.round_lanes) EXPECT_EQ(round.size(), 4u);
  }
}

TEST(Planner, RepeatedParallelPlanningIsIdentical)
{
  // a full multi-start (six seeds on four workers) and the next cycle, by 20 fresh planners
  auto first = planner(parallel_config(4));
  const auto reference = two_cycles(first);
  ASSERT_GT(reference.front().seeds.size(), 4u) << "the first cycle is a full multi-start";
  for (int k = 0; k < 20; ++k) {
    auto pl = planner(parallel_config(4));
    const auto again = two_cycles(pl);
    for (size_t c = 0; c < again.size(); ++c) expect_same_plan(reference[c], again[c], "run " + std::to_string(k));
  }
}

TEST(Planner, MovedPlannerPlansInParallel)
{
  auto unmoved = planner(parallel_config(4));
  auto source = planner(parallel_config(4));
  medium::MediumPlanner moved(std::move(source));
  const auto a = two_cycles(unmoved), b = two_cycles(moved);
  for (size_t c = 0; c < a.size(); ++c) expect_same_plan(a[c], b[c], "cycle " + std::to_string(c));
}

TEST(Planner, AStaleCycleTracesItsOwnRounds)
{
  // A cycle that reuses the last plan (its incumbent cut) publishes its own rounds, not the last
  // plan's: a first cycle without a budget (lanes up to 15), then cycles at a budget of 1 until one is stale
  auto pl = planner(parallel_config(2));
  const mpc::World world = world_of({wall(1.5, 1.7, 0.45, 2.0)});
  pl.set_route(straight_route(0.0, 4.0), {4.0, 0.0, 0.0}, 1);
  Loop loop{pl, state(0, 0, 0, pose("carry"))};
  const auto first = loop.step(world);
  ASSERT_EQ(first.status, "ok");
  ASSERT_GT(*std::max_element(first.round_lanes[0].begin(), first.round_lanes[0].end()), 1);
  pl.set_iteration_budget(1);
  bool stale = false;
  for (int k = 0; k < 10 && !stale; ++k) {
    const auto & out = pl.plan(loop.now, loop.x, loop.rate, world);
    loop.now += 0.2;
    if (out.status != "stale_reused") continue;
    stale = true;
    ASSERT_FALSE(out.round_lanes.empty());
    EXPECT_EQ(out.round_wall_s.size(), out.round_lanes.size());
    for (const auto & round : out.round_lanes)
      for (const int spent : round) EXPECT_LE(spent, 1) << "a round of this cycle spends at most its budget";
  }
  EXPECT_TRUE(stale) << "no stale cycle at a budget of 1: the case tests nothing";
}

TEST(Planner, ParallelSeedsNeedTheDaqpSolver)
{
  // A config built in code skips the loader's check; the planner refuses the pairing itself
  medium::MediumConfig c = parallel_config(4);
  c.qp_backend = "osqp";
  EXPECT_THROW(planner(c), std::invalid_argument);
  c.parallel_seeds = 1;
  EXPECT_NO_THROW(planner(c));
}

TEST(Planner, TurnInPlaceKeepsYawSamples)
{
  auto pl = planner();
  const mpc::Route route = straight_route(0.0, 0.6);
  pl.set_route(route, {0.6, 0.0, M_PI / 2}, 1);
  const auto & out = pl.plan(0.0, state(0, 0, 0, pose("carry")), Eigen::Matrix<double, 9, 1>::Zero(), world_of({}));
  ASSERT_EQ(out.status, "ok");
  EXPECT_LT(std::abs(std::remainder(out.samples.back().yaw - M_PI / 2, 2 * M_PI)), 0.15) << out.samples.back().yaw;
  for (size_t i = 1; i < out.samples.size(); ++i)
    EXPECT_LE(std::abs(out.samples[i].yaw - out.samples[i - 1].yaw), 0.11) << "sample " << i;
  // The turn at the goal: several samples at about the same arc length.
  int at_goal = 0;
  for (const auto & s : out.samples) at_goal += std::abs(s.s - out.samples.back().s) < 0.02;
  EXPECT_GE(at_goal, 5);
  // No two samples are a positive sub-millimetre apart in arc length (the base's drift in the curve
  // left the turn's last samples nearly equal, which the MPC interpolated across instead of taking the run's last yaw).
  for (size_t i = 1; i < out.samples.size(); ++i) {
    const double gap = out.samples[i].s - out.samples[i - 1].s;
    EXPECT_TRUE(gap == 0.0 || gap >= 1e-3) << "samples " << i - 1 << "-" << i << " " << gap << " m apart";
  }
}

TEST(Planner, StationaryHeadingPlanKeepsAngularSamplesAndZeroRouteProgress)
{
  auto pl = planner();
  const auto route = mpc::Route::stationary(Eigen::Vector2d(1.0, -2.0), M_PI / 2);
  pl.set_route(route, {1.0, -2.0, M_PI / 2}, 17);
  const auto & out = pl.plan(0.0, state(1.0, -2.0, 0.0, pose("carry")),
    Eigen::Matrix<double, 9, 1>::Zero(), world_of({}));
  ASSERT_EQ(out.status, "ok");
  ASSERT_GE(out.samples.size(), 2u);
  EXPECT_EQ(out.route_id, 17u);
  EXPECT_DOUBLE_EQ(out.splice_s, 0.0);
  EXPECT_FALSE(out.waiting);
  EXPECT_LT(std::abs(std::remainder(out.samples.back().yaw - M_PI / 2, 2.0 * M_PI)), 0.15);
  for (const auto & sample : out.samples) {
    EXPECT_TRUE(std::isfinite(sample.x) && std::isfinite(sample.y) && std::isfinite(sample.yaw));
    EXPECT_LT(std::hypot(sample.x - 1.0, sample.y + 2.0), 0.03);
  }
  for (const auto & seed : out.seeds) EXPECT_DOUBLE_EQ(seed.progress_m, 0.0);
}

TEST(Planner, SeedsMerge)
{
  auto c = test_config();
  c.seeds = {"previous", "carry", "carry"};
  auto pl = planner(c);
  const mpc::Route route = straight_route(0.0, 10.0);
  pl.set_route(route, {10.0, 0.0, 0.0}, 1);
  const auto & out = pl.plan(0.0, state(0, 0, 0, pose("carry")), Eigen::Matrix<double, 9, 1>::Zero(), world_of({}));
  ASSERT_EQ(out.seeds.size(), 3u);  // hold, carry, carry
  EXPECT_TRUE(out.seeds[2].merged);
  EXPECT_EQ(out.homotopy, "comfort");
}

TEST(Planner, BlockedPassageNeverPlansThroughTheWall)
{
  // A wall across the route 0.9 m ahead: an ok plan stops short of it; whether the SCP finds that
  // stop within its iterations from seeds that drive on (infeasible then, the lowest-slack plan) varies with the
  // representation and the limits, so either status passes; the MPC's blocked detector owns the dead end. The
  // infeasible path itself: StartInsideAMarginPublishesInfeasible.
  auto pl = planner();
  const mpc::Route route = straight_route(0.0, 10.0);
  pl.set_route(route, {10.0, 0.0, 0.0}, 1);
  const auto world = world_of({wall(0.9, 1.1, -3.0, 3.0)});
  const auto & out = pl.plan(0.0, state(0, 0, 0, pose("carry")), Eigen::Matrix<double, 9, 1>::Zero(), world);
  ASSERT_FALSE(out.samples.empty());
  EXPECT_TRUE(out.status == "ok" || out.status == "infeasible") << out.status;
  if (out.status == "ok")
    for (const auto & s : out.samples) EXPECT_LT(s.x, 0.9) << s.s;
  EXPECT_NO_THROW(pl.plan(0.2, state(0, 0, 0, pose("carry")), Eigen::Matrix<double, 9, 1>::Zero(), world));
}

TEST(Planner, StartInsideAMarginPublishesInfeasible)
{
  // The panel already inside the wall's margin at the start (the start state is fixed): no feasible plan exists, the
  // lowest-slack one is published as infeasible, and planning goes on.
  auto pl = planner();
  const mpc::Route route = straight_route(0.0, 10.0);
  pl.set_route(route, {10.0, 0.0, 0.0}, 1);
  const auto world = world_of({wall(0.62, 0.82, -3.0, 3.0)});
  const auto & out = pl.plan(0.0, state(0, 0, 0, pose("carry")), Eigen::Matrix<double, 9, 1>::Zero(), world);
  EXPECT_EQ(out.status, "infeasible");
  EXPECT_FALSE(out.samples.empty());
  double least = 1e9;
  for (const auto & s : out.seeds) least = std::min(least, s.slack);
  EXPECT_GT(least, 0.001);
  EXPECT_NO_THROW(pl.plan(0.2, state(0, 0, 0, pose("carry")), Eigen::Matrix<double, 9, 1>::Zero(), world));
}

TEST(Planner, CapKeepsLastValidPlan)
{
  auto pl = planner();
  const mpc::Route route = straight_route(0.0, 10.0);
  pl.set_route(route, {10.0, 0.0, 0.0}, 1);
  const auto first = pl.plan(0.0, state(0, 0, 0, pose("carry")), Eigen::Matrix<double, 9, 1>::Zero(), world_of({}));
  ASSERT_EQ(first.status, "ok");
  pl.set_solve_cap_s(1e-9);
  const auto & second = pl.plan(0.2, state(0.05, 0, 0, pose("carry")), Eigen::Matrix<double, 9, 1>::Zero(), world_of({}));
  EXPECT_EQ(second.status, "stale_reused");
  EXPECT_TRUE(second.capped);
  ASSERT_EQ(second.samples.size(), first.samples.size());
  EXPECT_DOUBLE_EQ(second.samples.back().x, first.samples.back().x);
  EXPECT_GT(second.plan_id, first.plan_id);
  EXPECT_DOUBLE_EQ(second.planned_at, first.planned_at);  // the MPC ages the reused plan from its planning time
  // the display samples count from the old planning time, which a published plan does not carry; a reused plan sends
  // none
  EXPECT_FALSE(first.display.empty());
  EXPECT_TRUE(second.display.empty());
  EXPECT_DOUBLE_EQ(first.planned_at, 0.0);
}

TEST(Planner, FirstPlanCappedStillPublishes)
{
  auto pl = planner();
  const mpc::Route route = straight_route(0.0, 10.0);
  pl.set_route(route, {10.0, 0.0, 0.0}, 1);
  pl.set_solve_cap_s(1e-9);
  const auto & out = pl.plan(0.0, state(0, 0, 0, pose("carry")), Eigen::Matrix<double, 9, 1>::Zero(), world_of({}));
  EXPECT_TRUE(out.capped);
  EXPECT_EQ(out.status, "infeasible");  // nothing solved: the incumbent seed as it is
  EXPECT_FALSE(out.samples.empty());
}

TEST(Planner, RouteUpdateKeepsTheIncumbent)
{
  // The MPC announces every replan as a new route_id: the same goal keeps the published plan as the incumbent and the
  // pose seeds go on in turn (seeds_per_cycle; with 0 a full multi-start follows); a new goal starts over (every seed).
  auto pl = planner();
  const mpc::Route route = straight_route(0.0, 10.0);
  pl.set_route(route, {10.0, 0.0, 0.0}, 1);
  pl.plan(0.0, state(0, 0, 0, pose("carry")), Eigen::Matrix<double, 9, 1>::Zero(), world_of({}));
  pl.set_route(straight_route(0.0, 10.0, 0.02), {10.0, 0.0, 0.0}, 2);
  const auto & updated = pl.plan(0.2, state(0.04, 0, 0, pose("carry")), Eigen::Matrix<double, 9, 1>::Zero(), world_of({}));
  // The incumbent is a seed of this cycle (listed, possibly merged into a seed that found the same solution cheaper).
  auto seeded = [](const medium::PlanOutput & out, const std::string & name) {
    return std::any_of(out.seeds.begin(), out.seeds.end(), [&](const medium::SeedStats & s) { return s.name == name; });
  };
  EXPECT_EQ(updated.route_id, 2u);
  EXPECT_TRUE(seeded(updated, "previous"));
  EXPECT_FALSE(seeded(updated, "hold"));
  EXPECT_FALSE(updated.full_multistart);
  EXPECT_EQ(updated.seeds.size(), 2u);
  pl.set_route(straight_route(0.0, 5.0), {5.0, 0.0, 0.0}, 3);
  const auto & fresh = pl.plan(0.4, state(0.08, 0, 0, pose("carry")), Eigen::Matrix<double, 9, 1>::Zero(), world_of({}));
  EXPECT_TRUE(seeded(fresh, "hold"));
  EXPECT_FALSE(seeded(fresh, "previous"));
  EXPECT_TRUE(fresh.full_multistart);
  auto c = test_config();
  c.seeds_per_cycle = 0;
  auto periodic = planner(c);
  periodic.set_route(route, {10.0, 0.0, 0.0}, 1);
  periodic.plan(0.0, state(0, 0, 0, pose("carry")), Eigen::Matrix<double, 9, 1>::Zero(), world_of({}));
  periodic.set_route(straight_route(0.0, 10.0, 0.02), {10.0, 0.0, 0.0}, 2);
  EXPECT_TRUE(periodic.plan(0.2, state(0.04, 0, 0, pose("carry")), Eigen::Matrix<double, 9, 1>::Zero(), world_of({})).full_multistart);
}

TEST(Planner, ASameGoalRouteCarriesThePublishedPlanOn)
{
  // A replan of the same goal (the MPC announces each one with a new route_id): the published plan carries on at once
  // under the new route_id with a new plan_id and its splice on the new route, which starts where the robot is (else
  // the MPC fell back to the route until the next solve); planned_at stays, so the MPC's age limit still applies. A
  // cycle the cap cuts short then republishes that splice. A new goal, or no plan yet, carries nothing on.
  auto pl = planner();
  pl.set_route(straight_route(0.0, 10.0), {10.0, 0.0, 0.0}, 1);
  const medium::PlanOutput first = pl.plan(0.0, state(0, 0, 0, pose("carry")), Eigen::Matrix<double, 9, 1>::Zero(), world_of({}));
  ASSERT_EQ(first.status, "ok");
  ASSERT_GT(first.splice_s, 1.0);
  EXPECT_TRUE(pl.set_route(straight_route(0.5, 10.0), {10.0, 0.0, 0.0}, 2));
  const medium::PlanOutput & carried = pl.last_plan();
  EXPECT_EQ(carried.route_id, 2u);
  EXPECT_GT(carried.plan_id, first.plan_id);
  EXPECT_EQ(carried.status, first.status);
  EXPECT_DOUBLE_EQ(carried.planned_at, first.planned_at);
  ASSERT_EQ(carried.samples.size(), first.samples.size());
  EXPECT_DOUBLE_EQ(carried.samples.back().x, first.samples.back().x);
  EXPECT_NEAR(carried.splice_s, first.splice_s - 0.5, 1e-6);
  pl.set_iteration_budget(1);
  pl.set_solve_cap_s(0.0);
  const auto & stale = pl.plan(0.2, state(0.04, 0, 0, pose("carry")), Eigen::Matrix<double, 9, 1>::Zero(), world_of({}));
  ASSERT_EQ(stale.status, "stale_reused");
  EXPECT_NEAR(stale.splice_s, first.splice_s - 0.5, 1e-6);
  EXPECT_FALSE(pl.set_route(straight_route(0.0, 5.0), {5.0, 0.0, 0.0}, 3));
  auto fresh = planner();
  EXPECT_FALSE(fresh.set_route(straight_route(0.0, 10.0), {10.0, 0.0, 0.0}, 1));
  EXPECT_FALSE(fresh.set_route(straight_route(0.0, 10.0), {10.0, 0.0, 0.0}, 2));
}

TEST(Planner, PreviousSeedSurvivesTheYawWrap)
{
  // Heading west the measured yaw wraps from +pi to -pi between two cycles: the carried plan follows the measured yaw
  // instead of spinning a whole turn.
  auto pl = planner();
  const mpc::Route route = straight_route(0.0, -10.0);
  pl.set_route(route, {-10.0, 0.0, M_PI}, 1);
  pl.plan(0.0, state(0, 0, 3.12, pose("carry")), Eigen::Matrix<double, 9, 1>::Zero(), world_of({}));
  const double wrapped = 3.15 - 2 * M_PI;
  const auto & out = pl.plan(0.2, state(-0.04, 0, wrapped, pose("carry")), Eigen::Matrix<double, 9, 1>::Zero(), world_of({}));
  // the carried plan is a seed of the cycle (in either slot: a better seed it merges with takes the slot, SeedsMerge)
  const auto previous = std::find_if(out.seeds.begin(), out.seeds.end(), [](const auto & s) { return s.name == "previous"; });
  ASSERT_NE(previous, out.seeds.end());
  EXPECT_TRUE(previous->feasible);
  for (const auto & sample : out.samples) EXPECT_LT(std::abs(sample.yaw - wrapped), 0.3) << sample.yaw;
}

TEST(Planner, PredictedDecreaseCountsTheStartPenalty)
{
  // From a start inside an obstacle's margin the QP's model decrease includes the penalty the slack carries at dp = 0,
  // so it is positive and of the size of the merit's actual decrease for a small step.
  auto pl = planner();
  const auto & p = pl.problem();
  const mpc::Route route = straight_route(0.0, 10.0);
  medium::RouteTask task;
  task.route = &route;
  task.goal_s = route.length();
  // In front of the panel at the start; the robot turned 0.2 rad (with the panel's edge parallel to the wall the
  // distance has a kink in yaw, where the linearization's one-sided gradient cannot predict a step).
  const auto world = world_of({wall(0.55, 0.75, -2.0, 2.0)});
  const medium::Trajectory t =
    p.from_parameters(state(0, 0, 0.2, pose("carry")), Eigen::Matrix<double, 9, 1>::Zero(),
                      Eigen::MatrixXd::Zero(p.coordinates(), p.basis().free_parameters()));
  medium::Violations at_start;
  const double m0 = p.merit(t, task, world, 0.0, &at_start);
  ASSERT_GT(at_start.soft(), 0.001);
  const medium::MediumQp lin = p.linearize(t, task, world, 0.0, 0.01);
  const auto r = medium::make_dense_solver("daqp")->solve(lin.qp, nullptr);
  ASSERT_TRUE(r.ok) << r.status;
  const double predicted = medium::predicted_decrease(lin, r.x, at_start, p.config().weights);
  const double actual = m0 - p.merit(p.apply(t, r.x.head(lin.parameters)), task, world, 0.0);
  EXPECT_GT(predicted, 0.0);
  EXPECT_NEAR(actual / predicted, 1.0, 0.3);
}

TEST(Planner, LowBeamLowersWithinTorque)
{
  // A 1.23 m beam (bottom) across a straight route; carry's panel top is 1.32 m. The plan lowers the panel (fold_back,
  // top 1.18 m) within the torque limits and keeps the arm margin under the beam.
  auto pl = planner();
  const mpc::Route route = straight_route(0.0, 8.0);
  pl.set_route(route, {8.0, 0.0, 0.0}, 1);
  const auto world = world_of({wall(1.4, 1.6, -2.0, 2.0, 1.23, 1.43)});
  Loop loop{pl, state(0, 0, 0, pose("carry"))};
  const Joints limits = pl.problem().config().torque_limits_nm;
  mpc::CollisionConfig cc;
  const mpc::CollisionModel model(primitives(), cc);
  bool lowered = false;
  for (int cycle = 0; cycle < 120 && loop.x(0) < 2.5; ++cycle) {
    const auto & out = loop.step(world);
    lowered = lowered || out.homotopy.find("lowered") != std::string::npos;
    const Joints tau = statics()->torque(loop.x.tail<6>());
    for (int j = 1; j < 6; ++j) EXPECT_LE(std::abs(tau(j)), limits(j) * 1.001) << "cycle " << cycle << " joint " << j;
    const auto nearest = model.nearest(loop.x, world.at(0.0, 0.0));
    if (nearest) EXPECT_GE(nearest->distance, 0.045) << "cycle " << cycle << " " << out.homotopy;
  }
  EXPECT_TRUE(lowered);
  EXPECT_GT(loop.x(0), 2.5) << "did not pass the beam";
}

TEST(Planner, AngledDoorEntersAligned)
{
  // A 1.05 m door 1.2 m up a route that turns north 0.2 m ahead of the robot; carry is wider than the door. The base
  // crosses the door plane within 5 degrees of the door axis, with the margins kept.
  auto pl = planner();
  const mpc::Route route({Eigen::Vector2d(2.8, 0.0), Eigen::Vector2d(3.0, 0.0), Eigen::Vector2d(3.0, 5.0)});
  pl.set_route(route, {3.0, 5.0, M_PI / 2}, 1);
  const auto world = world_of({wall(0.5, 2.475, 1.1, 1.3), wall(3.525, 5.5, 1.1, 1.3)});
  Loop loop{pl, state(2.8, 0, 0, pose("carry"))};
  mpc::CollisionConfig cc;
  const mpc::CollisionModel model(primitives(), cc);
  double yaw_at_door = std::nan("");
  for (int cycle = 0; cycle < 80 && loop.x(1) < 2.5; ++cycle) {
    const double y_before = loop.x(1);
    const auto & out = loop.step(world);
    if (y_before < 1.2 && loop.x(1) >= 1.2) yaw_at_door = loop.x(2);
    const auto nearest = model.nearest(loop.x, world.at(0.0, 0.0));
    if (nearest) EXPECT_GE(nearest->distance, 0.045) << "cycle " << cycle << " " << out.homotopy;
  }
  ASSERT_FALSE(std::isnan(yaw_at_door)) << "never crossed the door";
  EXPECT_LT(std::abs(std::remainder(yaw_at_door - M_PI / 2, 2 * M_PI)), 5.0 * M_PI / 180.0) << yaw_at_door;
}

TEST(Planner, SymmetricGateKeepsSide)
{
  // A 1.05 m gate 1.5 m ahead with a shelf along the left of the approach at panel height: a tight
  // pose is needed, the right swing is the one the shelf leaves room for, and once chosen the side
  // does not flip over the following cycles (homotopy_switched counts side flips).
  auto pl = planner();
  const mpc::Route route = straight_route(0.0, 6.0);
  pl.set_route(route, {6.0, 0.0, 0.0}, 1);
  const auto world = world_of({wall(1.4, 1.6, 0.525, 3.0), wall(1.4, 1.6, -3.0, -0.525),
                               wall(0.3, 1.4, 0.4, 1.4, 0.75, 2.0)});
  Loop loop{pl, state(0, 0, 0, pose("carry"))};
  std::string side;
  int switches = 0;
  for (int cycle = 0; cycle < 30; ++cycle) {
    const auto & out = loop.step(world);
    switches += out.homotopy_switched;
    const std::string now = out.homotopy.rfind("left", 0) == 0 ? "left" : out.homotopy.rfind("right", 0) == 0 ? "right" : "";
    if (side.empty() && !now.empty()) side = now;
  }
  EXPECT_EQ(side, "right");
  EXPECT_EQ(switches, 0);
}
}  // namespace

namespace
{
std::vector<double> every(double dt, double horizon)
{
  std::vector<double> t;
  for (double s = 0.0; s <= horizon + 1e-9; s += dt) t.push_back(s);
  return t;
}
}  // namespace

TEST(PacedRoute, StraightRampsWithinTheLimitsAndStopsAtTheGoal)
{
  const auto & lim = limits();
  const mpc::Route route = straight_route(0.0, 2.0);
  const auto times = every(0.1, 16.0);
  const auto poses = medium::paced_route(route, 0.0, 2.0, state(0, 0, 0, pose("carry")), 0.0, 0.0, [](double) { return 0.3; }, lim, times);
  ASSERT_EQ(poses.size(), times.size());
  double v_prev = 0.0, top = 0.0;
  for (size_t k = 1; k < poses.size(); ++k) {
    const double v = (poses[k] - poses[k - 1]).head<2>().norm() / 0.1;
    EXPECT_LE(v, 0.3 + 1e-6) << k;
    EXPECT_LE(v - v_prev, lim.accel * 0.1 + 0.02) << k;   // ramps up within the acceleration (sampling slack)
    EXPECT_LE(v_prev - v, lim.decel * 0.1 + 0.02) << k;   // and down within the deceleration
    EXPECT_LE(poses[k](0), 2.0 + 1e-9) << k;              // never past the goal
    top = std::max(top, v);
    v_prev = v;
  }
  EXPECT_GT(top, 0.29);
  EXPECT_NEAR(poses.back()(0), 2.0, 1e-3);
}

TEST(PacedRoute, StationaryGoalTurnsAcrossYawWrapWithoutTranslation)
{
  const auto & lim = limits();
  const auto route = mpc::Route::stationary(Eigen::Vector2d(1.0, -2.0), -M_PI + 0.2);
  const auto times = every(0.1, 8.0);
  const auto poses = medium::paced_route(route, 0.0, 0.0, state(1, -2, M_PI - 0.2, pose("carry")),
    0.0, 0.1, [](double) { return 0.3; }, lim, times);
  ASSERT_EQ(poses.size(), times.size());
  for (size_t k = 0; k < poses.size(); ++k) {
    EXPECT_TRUE(poses[k].allFinite());
    EXPECT_TRUE(poses[k].head<2>().isApprox(Eigen::Vector2d(1.0, -2.0), 1e-12));
    if (k > 0) EXPECT_LE(std::abs(poses[k](2) - poses[k - 1](2)), lim.omega_max * 0.1 + 1e-6);
  }
  EXPECT_NEAR(std::remainder(poses.back()(2) - (-M_PI + 0.2), 2.0 * M_PI), 0.0, 0.01);
}

TEST(PacedRoute, TurnsInPlaceAtASharpCorner)
{
  // A 90 degree corner 1 m ahead: the base slows to a stop at the corner, turns within omega_max, then goes on along
  // the second leg.
  const auto & lim = limits();
  const mpc::Route route({Eigen::Vector2d(0.0, 0.0), Eigen::Vector2d(1.0, 0.0), Eigen::Vector2d(1.0, 2.0)});
  const auto times = every(0.1, 16.0);
  const auto poses = medium::paced_route(route, 0.0, route.length(), state(0, 0, 0, pose("carry")), 0.0, 0.0, [](double) { return 0.3; }, lim, times);
  double slowest_near_corner = 1e9;
  for (size_t k = 1; k < poses.size(); ++k) {
    const double v = (poses[k] - poses[k - 1]).head<2>().norm() / 0.1;
    const double w = std::abs(poses[k](2) - poses[k - 1](2)) / 0.1;
    EXPECT_LE(w, lim.omega_max + 1e-6) << k;
    if ((poses[k].head<2>() - Eigen::Vector2d(1.0, 0.0)).norm() < 0.05) slowest_near_corner = std::min(slowest_near_corner, v);
  }
  EXPECT_LT(slowest_near_corner, 0.03);
  EXPECT_NEAR(poses.back()(2), M_PI / 2, 0.05);
  EXPECT_GT(poses.back()(1), 1.0);  // well along the second leg
}

TEST(PacedRoute, WaitsUntilAlignedBeforeDriving)
{
  // Starting 1.2 rad off the route's heading: the base turns before it drives.
  const auto & lim = limits();
  const mpc::Route route = straight_route(0.0, 3.0);
  const auto times = every(0.1, 8.0);
  const auto poses = medium::paced_route(route, 0.0, 3.0, state(0, 0, 1.2, pose("carry")), 0.0, 0.0, [](double) { return 0.3; }, lim, times);
  for (size_t k = 0; k < poses.size(); ++k)
    if (std::abs(poses[k](2)) > 0.6) EXPECT_LT(poses[k](0), 0.02) << k;  // hardly any progress while far off
  EXPECT_NEAR(poses.back()(2), 0.0, 0.05);
  EXPECT_GT(poses.back()(0), 0.5);
}

TEST(PacedRoute, FollowsAReferenceThatChangesAlongTheRoute)
{
  // 0.3 m/s for the first metre, 0.1 m/s beyond (a tight passage): the base is down to the lower speed once inside.
  const auto & lim = limits();
  const mpc::Route route = straight_route(0.0, 5.0);
  const auto times = every(0.1, 16.0);
  const auto poses = medium::paced_route(route, 0.0, 5.0, state(0, 0, 0, pose("carry")), 0.0, 0.0,
                                      [](double s) { return s < 1.0 ? 0.3 : 0.1; }, lim, times);
  double top = 0.0;
  for (size_t k = 1; k < poses.size(); ++k) {
    const double v = (poses[k] - poses[k - 1]).head<2>().norm() / 0.1;
    if (poses[k - 1](0) < 0.9) top = std::max(top, v);
    if (poses[k - 1](0) > 1.3) EXPECT_LE(v, 0.1 + 1e-6) << k;
  }
  EXPECT_GT(top, 0.25);
}

TEST(Planner, PoseSeedsRotateBesideTheIncumbent)
{
  // seeds_per_cycle 1: a new route solves every seed; then each cycle the incumbent and the next pose seed in turn
  // (every pose seed once per len(seeds) - 1 cycles), with no periodic full multi-start; 0 keeps the periodic one.
  auto c = test_config();
  ASSERT_EQ(c.seeds_per_cycle, 1);
  auto pl = planner(c);
  const mpc::Route route = straight_route(0.0, 10.0);
  pl.set_route(route, {10.0, 0.0, 0.0}, 1);
  std::vector<std::string> poses;
  for (const auto & name : c.seeds)
    if (name != "previous") poses.push_back(name);
  Loop loop{pl, state(0, 0, 0, pose("carry"))};
  const auto & first = loop.step(world_of({}));
  EXPECT_TRUE(first.full_multistart);
  EXPECT_EQ(first.seeds.size(), poses.size() + 1);
  for (size_t cycle = 1; cycle <= 2 * poses.size() + 3; ++cycle) {  // past full_multistart_period_s (2 s at 0.2 s)
    const auto & out = loop.step(world_of({}));
    EXPECT_FALSE(out.full_multistart) << cycle;
    ASSERT_EQ(out.seeds.size(), 2u) << cycle;
    // (in either slot: a seed merging with a better one swaps slots, SeedsMerge)
    const std::set<std::string> names{out.seeds[0].name, out.seeds[1].name};
    EXPECT_EQ(names, (std::set<std::string>{"previous", poses[(cycle - 1) % poses.size()]})) << cycle;
  }
  c.seeds_per_cycle = 0;
  auto periodic = planner(c);
  periodic.set_route(route, {10.0, 0.0, 0.0}, 1);
  Loop old{periodic, state(0, 0, 0, pose("carry"))};
  int fulls = 0;
  for (int cycle = 0; cycle < 12; ++cycle) {
    const auto & out = old.step(world_of({}));
    fulls += out.full_multistart;
    EXPECT_EQ(out.seeds.size(), out.full_multistart ? poses.size() + 1 : 1u) << cycle;
  }
  EXPECT_EQ(fulls, 2);  // the first and the one 2 s later
}

TEST(PacedRoute, StartsFromTheMeasuredSpeedAndYawRate)
{
  // Moving at 0.24 m/s and turning at 0.3 rad/s where the reference is 0.12 m/s straight on: the speed comes down
  // within the deceleration and the turn rate within the yaw acceleration, from the measured values (the fit pins
  // them).
  const auto & lim = limits();
  const mpc::Route route = straight_route(0.0, 5.0);
  const auto times = every(0.02, 2.0);
  const auto poses = medium::paced_route(route, 0.0, 5.0, state(0, 0, 0, pose("carry")), 0.24, 0.3,
                                      [](double) { return 0.12; }, lim, times);
  const double v1 = (poses[1] - poses[0]).head<2>().norm() / 0.02;
  EXPECT_GT(v1, 0.24 - lim.decel * 0.02 - 0.005);
  EXPECT_GT(poses[1](2), 0.3 * 0.02 - 0.5 * lim.yaw_accel * 0.02 * 0.02 - 1e-4);  // still turning the measured way
  const double v_late = (poses.back() - poses[poses.size() - 2]).head<2>().norm() / 0.02;
  EXPECT_NEAR(v_late, 0.12, 0.01);
}

TEST(Planner, WristSeedsOffsetAQualifiedPose)
{
  // A seed "pose+joint:offset" is the named pose with that joint moved (seeds only, no named pose): with the
  // 6-joint mask, carry with the panel rolled (wrist_3) or pitched (wrist_1). The joint must be one the plan moves.
  auto c = test_config();
  c.arm_joints = {"shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"};
  c.seeds = {"previous", "carry+wrist_3_joint:0.5", "carry+wrist_1_joint:-0.3", "vertical_carry"};
  auto pl = planner(c);
  Joints rolled = pose("carry");
  rolled(5) += 0.5;
  EXPECT_EQ(pl.seed_pose("carry+wrist_3_joint:0.5"), rolled);
  Joints pitched = pose("carry");
  pitched(3) -= 0.3;
  EXPECT_EQ(pl.seed_pose("carry+wrist_1_joint:-0.3"), pitched);
  EXPECT_EQ(pl.seed_pose("vertical_carry"), pose("vertical_carry"));
  const mpc::Route route = straight_route(0.0, 10.0);
  pl.set_route(route, {10.0, 0.0, 0.0}, 1);
  const auto & out = pl.plan(0.0, state(0, 0, 0, pose("carry")), Eigen::Matrix<double, 9, 1>::Zero(), world_of({}));
  EXPECT_EQ(out.seeds.size(), 4u);  // hold and the three
  auto four = test_config();  // the 4-joint mask does not move wrist_3: the offset would do nothing
  four.arm_joints = {"shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_2_joint"};
  four.seeds = {"previous", "carry+wrist_3_joint:0.5"};
  EXPECT_THROW(planner(four), std::invalid_argument);
  for (const char * bad : {"carry+wrist_3_joint", "nosuch+wrist_3_joint:0.5", "carry+nosuch_joint:0.5", "carry+wrist_3_joint:x",
                           "carry+wrist_3_joint:nan", "carry+wrist_3_joint:inf"}) {  //
    c.seeds = {"previous", bad};
    EXPECT_THROW(planner(c), std::invalid_argument) << bad;
  }
}

TEST(Planner, AnInfeasibleIncumbentWidensTheCycleToEverySeed)
{
  // Pose seeds in turn: when the incumbent's solution turns infeasible (the last plan was ok) the cycle also solves
  // every other pose seed (one seed in turn could be the wrong side at a gate: SymmetricGateKeepsSide with 6 joints);
  // while it stays infeasible (a start inside a margin, a blocked route) the seeds go on in turn.
  auto c = test_config();
  auto pl = planner(c);
  std::vector<std::string> poses;
  for (const auto & name : c.seeds)
    if (name != "previous") poses.push_back(name);
  const mpc::Route route = straight_route(0.0, 10.0);
  pl.set_route(route, {10.0, 0.0, 0.0}, 1);
  pl.plan(0.0, state(0, 0, 0, pose("carry")), Eigen::Matrix<double, 9, 1>::Zero(), world_of({}));
  const auto & calm = pl.plan(0.2, state(0.02, 0, 0, pose("carry")), Eigen::Matrix<double, 9, 1>::Zero(), world_of({}));
  EXPECT_EQ(calm.seeds.size(), 2u);
  const auto blocked = world_of({wall(0.62, 0.82, -3.0, 3.0)});  // inside the panel's margin already
  const auto & out = pl.plan(0.4, state(0.04, 0, 0, pose("carry")), Eigen::Matrix<double, 9, 1>::Zero(), blocked);
  EXPECT_EQ(out.status, "infeasible");
  EXPECT_EQ(out.seeds.size(), poses.size() + 1);
  EXPECT_FALSE(out.full_multistart);  // not a full multi-start: the rotation is not reset
  const auto & still = pl.plan(0.6, state(0.04, 0, 0, pose("carry")), Eigen::Matrix<double, 9, 1>::Zero(), blocked);
  EXPECT_EQ(still.status, "infeasible");
  EXPECT_EQ(still.seeds.size(), 2u);
}

namespace
{
// DAQP, but every call after the first `fast` of a cycle stalls `stall_s` (a cap that cuts a multi-start after the
// incumbent, deterministically).
class StallingSolver : public medium::DenseQpSolver
{
public:
  StallingSolver(int fast, double stall_s) : inner_(medium::make_dense_solver("daqp")), fast_(fast), stall_s_(stall_s) {}
  medium::DenseQpResult solve(const medium::DenseQp & qp, const Eigen::VectorXd * warm) override
  {
    if (calls_++ >= fast_) std::this_thread::sleep_for(std::chrono::duration<double>(stall_s_));
    return inner_->solve(qp, warm);
  }
  void new_cycle() { calls_ = 0; }

private:
  std::unique_ptr<medium::DenseQpSolver> inner_;
  int fast_;
  double stall_s_;
  int calls_ = 0;
};
}  // namespace

TEST(Planner, ACappedFullMultiStartGoesOnInTurn)
{
  // Seeds in turn: a requested full multi-start the cap cuts after the incumbent is not retried every cycle (a
  // box that kept moving made every cycle a capped full multi-start); the next cycles take the pose
  // seeds it did not reach, from the first.
  auto c = test_config();
  std::vector<std::string> poses;
  for (const auto & name : c.seeds)
    if (name != "previous") poses.push_back(name);
  std::map<std::string, Joints> qualified;
  for (const auto & item : payload().at("poses_rad").items()) qualified[item.key()] = pose(item.key());
  auto owned = std::make_unique<StallingSolver>(1000, 0.0);
  StallingSolver * solver = owned.get();
  medium::MediumPlanner pl(problem(c), std::move(owned), qualified, primitives().back().dims);
  const mpc::Route route = straight_route(0.0, 10.0);
  pl.set_route(route, {10.0, 0.0, 0.0}, 1);
  Loop loop{pl, state(0, 0, 0, pose("carry"))};
  loop.step(world_of({}));  // the first plan, uncapped
  // the incumbent solves fast; the next call stalls past the cap
  *solver = StallingSolver(c.scp.max_iter, 0.3);
  pl.set_solve_cap_s(0.2);
  pl.request_full_multistart();
  solver->new_cycle();
  const auto & full = loop.step(world_of({}));
  ASSERT_TRUE(full.full_multistart);
  ASSERT_TRUE(full.capped);
  // the pose seeds the capped cycle completed (converged or every iteration run), in order
  size_t done = 0;
  for (const auto & name : poses) {
    const auto it = std::find_if(full.seeds.begin(), full.seeds.end(), [&](const auto & st) { return st.name == name; });
    if (it == full.seeds.end() || !(it->converged || it->iterations >= c.scp.max_iter)) break;
    ++done;
  }
  ASSERT_LT(done, poses.size());
  pl.set_solve_cap_s(5.0);
  *solver = StallingSolver(1000, 0.0);
  for (size_t k = 0; k < 2; ++k) {
    solver->new_cycle();
    const auto & next = loop.step(world_of({}));
    EXPECT_FALSE(next.full_multistart) << k;
    ASSERT_EQ(next.seeds.size(), 2u) << k;
    const std::set<std::string> names{next.seeds[0].name, next.seeds[1].name};
    EXPECT_EQ(names, (std::set<std::string>{"previous", poses[(done + k) % poses.size()]})) << k;
  }
}

namespace
{
// The published plan waits (the planner's rule): it does not move (at least `share` of min(the reach at the reference
// speed over the horizon, the route left)) and is not short for a turn in place
// (the route's heading beyond kTurnInPlaceRad of its yaw within that distance). 0.75: it slows (give-way).
bool waits(const medium::PlanOutput & out, const medium::MediumConfig & c, const mpc::Route & route, double s0,
           double share = 0.5)
{
  const double reach = c.speed_fraction * limits().v_max * c.bezier.horizon_s;
  const double ahead = share * std::min(reach, route.length() - s0);
  if (route.length() - s0 < 0.1 || out.samples.back().s >= ahead) return false;
  for (double d = 0.1; d <= ahead + 1e-9; d += 0.05)
    if (std::abs(std::remainder(route.heading_at(std::min(route.length(), s0 + d)) - out.samples.front().yaw, 2 * M_PI)) >
        medium::kTurnInPlaceRad)
      return false;
  return true;
}
}  // namespace

TEST(Planner, AMovingPlanBeatsAWaitingOne)
{
  // A hallway east, then left through a 1.05 m door (room R4's turn; carry is wider than the door): the comfort plan
  // creeps up to the door, feasible and about as cheap as a swing through it (1.7 against 1.8 at R4,
  // so the homotopy hysteresis kept the waiting plan for 60 s). No cycle publishes a plan that slows (below 0.75 of its
  // reach; at the test bed's 1.05 m door the swing was feasible 0.5 m further while the comfort plan still went 1.2 m and won,
  // and it turned infeasible before it waited) while a feasible solution of that cycle reaches 0.25 m further along the
  // route; the robot passes the door.
  auto c = test_config();
  auto pl = planner(c);
  const mpc::Route route({Eigen::Vector2d(0.0, 0.0), Eigen::Vector2d(3.0, 0.0), Eigen::Vector2d(3.0, 4.0)});
  pl.set_route(route, {3.0, 4.0, M_PI / 2}, 1);
  const auto world = world_of({wall(-1.0, 2.475, 1.2, 1.4), wall(3.525, 6.0, 1.2, 1.4), wall(-1.0, 6.0, -1.2, -1.0)});
  Loop loop{pl, state(0, 0, 0, pose("carry"))};
  int waited = 0;
  for (int cycle = 0; cycle < 150 && loop.x(1) < 2.0; ++cycle) {
    const double s0 = route.project_range(loop.x.head<2>(), 0.0, route.length()).s;
    const auto & out = loop.step(world);
    ASSERT_EQ(out.status, "ok") << cycle;
    if (!waits(out, c, route, s0, 0.75)) continue;
    ++waited;
    const auto chosen = std::find_if(out.seeds.begin(), out.seeds.end(),
                                     [&](const auto & st) { return st.name == out.seed && !st.merged; });
    ASSERT_NE(chosen, out.seeds.end()) << cycle;
    for (const auto & st : out.seeds)
      if (st.feasible && !st.merged)
        EXPECT_LT(st.progress_m, chosen->progress_m + 0.25)
          << cycle << ": waited with " << out.seed << " (" << out.homotopy << ") while " << st.name << " ("
          << st.homotopy << ") reached " << st.progress_m << " m against " << chosen->progress_m;
  }
  EXPECT_GE(loop.x(1), 2.0) << "stopped in front of the door";
  (void)waited;  // the scene waits with the selection before this rule (cycle 51: fold against vertical_carry_right)
}

TEST(Planner, AnInterruptedPoseSeedGoesOnFromItsLastIterate)
{
  // A pose seed the cap cuts short is dropped from that cycle but not thrown away: its next turn starts from its last
  // iterate (with a cap of 0.14 s on a loaded host: the incumbent took 40 ms and the swing seed stopped at 11 of 15
  // iterations every turn, never counting). A seed that finished, or one after a new goal, starts from its pose again.
  auto c = test_config();
  c.seeds = {"previous", "vertical_carry"};
  c.scp.max_iter = 4;  // nothing converges: every solve takes exactly max_iter QP calls unless the cap cuts it
  c.scp.step_tol = 1e-12;
  c.scp.merit_tol = 1e-14;
  std::map<std::string, Joints> qualified;
  for (const auto & item : payload().at("poses_rad").items()) qualified[item.key()] = pose(item.key());
  auto owned = std::make_unique<StallingSolver>(1000, 0.0);
  StallingSolver * solver = owned.get();
  medium::MediumPlanner pl(problem(c), std::move(owned), qualified, primitives().back().dims);
  pl.set_route(straight_route(0.0, 10.0), {10.0, 0.0, 0.0}, 1);
  Loop loop{pl, state(0, 0, 0, pose("carry"))};
  loop.step(world_of({}));  // the first plan, uncapped
  auto vertical = [](const medium::PlanOutput & out) {
    const auto it = std::find_if(out.seeds.begin(), out.seeds.end(), [](const auto & st) { return st.name == "vertical_carry"; });
    return it == out.seeds.end() ? nullptr : &*it;
  };
  pl.set_solve_cap_s(0.2);
  *solver = StallingSolver(c.scp.max_iter + 1, 0.3);  // the incumbent's calls and one more, then past the cap
  const auto * cut = vertical(loop.step(world_of({})));
  ASSERT_NE(cut, nullptr);
  ASSERT_FALSE(cut->converged || cut->iterations >= c.scp.max_iter) << "the cap did not cut the seed short";
  EXPECT_FALSE(cut->resumed);
  EXPECT_TRUE(cut->interrupted);  // the run log names a seed the cap cut short
  *solver = StallingSolver(1000, 0.0);  // uncapped: the seed finishes
  const auto * on = vertical(loop.step(world_of({})));
  ASSERT_NE(on, nullptr);
  EXPECT_TRUE(on->resumed);
  EXPECT_FALSE(on->interrupted);
  const auto * fresh = vertical(loop.step(world_of({})));
  ASSERT_NE(fresh, nullptr);
  EXPECT_FALSE(fresh->resumed);
  // cut short again, then a new goal: from the pose
  *solver = StallingSolver(c.scp.max_iter + 1, 0.3);
  loop.step(world_of({}));
  *solver = StallingSolver(1000, 0.0);
  pl.set_route(straight_route(0.0, 8.0), {8.0, 0.0, 0.0}, 2);
  const auto & next = loop.step(world_of({}));
  for (const auto & st : next.seeds) EXPECT_FALSE(st.resumed) << st.name;
}

TEST(Planner, AWaitingIncumbentWidensTheCycle)
{
  // A published plan that waits widens the next cycle to every pose seed, as an infeasible incumbent does
  // (at a gate a feasible comfort plan once stopped in front of it for 100 s while one seed a cycle never finished); a plan that moves keeps the seeds in turn.
  auto c = test_config();
  auto pl = planner(c);
  std::vector<std::string> poses;
  for (const auto & name : c.seeds)
    if (name != "previous") poses.push_back(name);
  const mpc::Route route = straight_route(0.0, 10.0);
  pl.set_route(route, {10.0, 0.0, 0.0}, 1);
  const auto world = world_of({wall(2.5, 2.7, -3.0, 3.0)});  // the route blocked: every plan waits in front
  Loop loop{pl, state(0, 0, 0, pose("carry"))};
  double s0 = loop.x(0);
  bool was_waiting = waits(loop.step(world), c, route, s0);
  int waiting = 0;
  for (int cycle = 1; cycle < 25; ++cycle) {
    s0 = loop.x(0);
    const auto & out = loop.step(world);
    ASSERT_FALSE(out.full_multistart) << cycle;
    std::set<std::string> names;
    for (const auto & st : out.seeds) names.insert(st.name);
    if (!was_waiting) {
      EXPECT_EQ(names.size(), 2u) << cycle;
    } else {
      ++waiting;
      EXPECT_EQ(names.size(), poses.size() + 1) << cycle;
    }
    was_waiting = waits(out, c, route, s0);
  }
  EXPECT_GT(waiting, 3);
}

TEST(Planner, OutputCarriesTheWaitingFlag)
{
  // The decision trace: PlanOutput::waiting is the planner's waiting state after the cycle (the one that widens the
  // next cycle): set once the robot waits in front of a blocked route (from about cycle 19 of 40), clear on an open
  // one.
  auto c = test_config();
  const mpc::Route route = straight_route(0.0, 10.0);
  auto run = [&](const auto & world) {
    auto pl = planner(c);
    pl.set_route(route, {10.0, 0.0, 0.0}, 1);
    Loop loop{pl, state(0, 0, 0, pose("carry"))};
    int waiting = 0;
    for (int cycle = 0; cycle < 40; ++cycle) {
      waiting += loop.step(world).waiting ? 1 : 0;
    }
    return waiting;
  };
  EXPECT_GT(run(world_of({wall(2.5, 2.7, -3.0, 3.0)})), 3);
  EXPECT_EQ(run(world_of({})), 0);
}

TEST(PacedRoute, HoldsUntilHoldThenDrives)
{
  // hold_s: the speed reference is 0 until then (a seed that reconfigures in place first), then the pace as before
  const auto & lim = limits();
  const mpc::Route route = straight_route(0.0, 5.0);
  const auto times = every(0.1, 6.0);
  const auto poses = medium::paced_route(route, 0.0, 5.0, state(0, 0, 0, pose("carry")), 0.0, 0.0,
                                      [](double) { return 0.24; }, lim, times, 2.0);
  for (size_t k = 0; k < times.size(); ++k)
    if (times[k] <= 2.0 + 1e-9) EXPECT_NEAR(poses[k](0), 0.0, 1e-9) << times[k];
  EXPECT_GT(poses.back()(0), 0.24 * 3.0);  // driving at the pace after the ramp
  const auto free = medium::paced_route(route, 0.0, 5.0, state(0, 0, 0, pose("carry")), 0.0, 0.0,
                                     [](double) { return 0.24; }, lim, times);
  EXPECT_GT(free[20](0), 0.2);  // without a hold it is under way at 2 s
}

TEST(Planner, AnIterationBudgetCutsTheCycleLikeTheCap)
{
  // set_iteration_budget: SCP iterations per cycle over every seed, instead of (beside) the wall-clock cap; a run is
  // then the same on any host (a reproducible stand-in for the cap under load).
  auto c = test_config();
  c.seeds = {"previous", "vertical_carry"};
  c.scp.max_iter = 4;
  auto run = [&](int budget) {
    auto pl = planner(c);
    pl.set_route(straight_route(0.0, 10.0), {10.0, 0.0, 0.0}, 1);
    Loop loop{pl, state(0, 0, 0, pose("carry"))};
    loop.step(world_of({}));  // the first plan, unbudgeted
    pl.set_iteration_budget(budget);
    std::vector<medium::PlanOutput> outs;
    for (int cycle = 0; cycle < 4; ++cycle) outs.push_back(loop.step(world_of({})));
    return outs;
  };
  for (const int budget : {4, 6}) {
    const auto cut = run(budget);
    for (size_t k = 0; k < cut.size(); ++k) {
      ASSERT_EQ(cut[k].seeds.size(), 2u) << budget << " " << k;
      EXPECT_TRUE(cut[k].capped) << budget << " " << k;
      EXPECT_EQ(cut[k].seeds[0].iterations + cut[k].seeds[1].iterations, budget) << budget << " " << k;
      // a pose seed the budget cut short goes on from its iterate next turn, as after the cap (by name: a merge swaps
      // slots)
      auto vertical = [](const medium::PlanOutput & out) {
        return *std::find_if(out.seeds.begin(), out.seeds.end(), [](const auto & st) { return st.name == "vertical_carry"; });
      };
      const auto seed = vertical(cut[k]);
      if (k + 1 < cut.size() && !seed.converged && seed.iterations < c.scp.max_iter)
        EXPECT_TRUE(vertical(cut[k + 1]).resumed) << budget << " " << k;
    }
    const auto again = run(budget);  // the same on every run
    for (size_t k = 0; k < cut.size(); ++k) EXPECT_EQ(cut[k].cost, again[k].cost) << budget << " " << k;
  }
  for (const auto & out : run(0)) EXPECT_FALSE(out.capped);  // 0: no budget
}

TEST(Planner, AWaitingCycleLeavesTheSeedsTheBudget)
{
  // While the published plan waits, the incumbent (on from a plan that does not get anywhere) runs at most 5 SCP
  // iterations and the pose seeds get the rest; a pose seed the budget does not reach keeps its iterate for its turn
  // (door B at a budget of 26: the incumbent took 15 every cycle, each swing seed stopped at 11, and the widened cycle
  // dropped the iterates of the seeds it never reached).
  auto c = test_config();
  auto pl = planner(c);
  const mpc::Route route = straight_route(0.0, 10.0);
  pl.set_route(route, {10.0, 0.0, 0.0}, 1);
  const auto world = world_of({wall(2.5, 2.7, -3.0, 3.0)});  // the route blocked: every plan waits in front
  Loop loop{pl, state(0, 0, 0, pose("carry"))};
  for (int cycle = 0; cycle < 25; ++cycle) loop.step(world);  // up to the wall, waiting
  pl.set_iteration_budget(12);
  std::map<std::string, int> cut;  // the pose seeds a cycle cut short
  int checked = 0;
  double last_planned = -1.0;
  for (int cycle = 0; cycle < 12; ++cycle) {
    const double s0 = loop.x(0);
    const auto & out = loop.step(world);
    ASSERT_TRUE(waits(out, c, route, s0)) << cycle;
    EXPECT_EQ(out.status, "ok") << cycle;  // the incumbent's share is a solution, not a cap-cut cycle (stale_reused)
    EXPECT_GT(out.planned_at, last_planned) << cycle;
    last_planned = out.planned_at;
    EXPECT_LE(out.seeds.front().iterations, 5) << cycle;  // the incumbent
    for (const auto & st : out.seeds) {
      if (st.name == "previous") continue;
      if (cut.count(st.name)) {
        EXPECT_TRUE(st.resumed) << cycle << " " << st.name;
        ++checked;
      }
      cut.erase(st.name);
      if (!st.converged && st.iterations < c.scp.max_iter) cut[st.name] = cycle;
    }
  }
  EXPECT_GT(checked, 0);
}

namespace
{
// No cycle of the loop publishes a plan that slows (waits at 0.75) while a feasible solution of that cycle reaches 0.25
// m further along the route: the give-way rule, and no hysteresis brings the slowing plan back.
int published_slowing_plans_beaten(medium::MediumPlanner & pl, const medium::MediumConfig & c, const mpc::Route & route,
                                   const mpc::World & world, mpc::State start, int cycles, double done_y, double done_x)
{
  Loop loop{pl, start};
  int violations = 0;
  for (int cycle = 0; cycle < cycles && loop.x(1) < done_y && loop.x(0) < done_x; ++cycle) {
    const double s0 = route.project_range(loop.x.head<2>(), 0.0, route.length()).s;
    const auto & out = loop.step(world);
    if (out.status != "ok" || !waits(out, c, route, s0, 0.75)) continue;
    const auto chosen = std::find_if(out.seeds.begin(), out.seeds.end(),
                                     [&](const auto & st) { return st.name == out.seed && !st.merged; });
    if (chosen == out.seeds.end()) continue;
    for (const auto & st : out.seeds)
      if (st.feasible && !st.merged && st.progress_m >= chosen->progress_m + 0.25) {
        ADD_FAILURE() << cycle << ": published " << out.seed << " (" << out.homotopy << ", " << chosen->progress_m
                      << " m) over " << st.name << " (" << st.homotopy << ", " << st.progress_m << " m)";
        ++violations;
        break;
      }
  }
  return violations;
}
}  // namespace

TEST(Planner, NoHysteresisBringsBackASlowingPlan)
{
  // The symmetric gate (a shelf along the left of the approach) and the angled door: no published plan slows while a
  // feasible one reaches 0.25 m further.
  auto c = test_config();
  {
    auto pl = planner(c);
    const mpc::Route route = straight_route(0.0, 6.0);
    pl.set_route(route, {6.0, 0.0, 0.0}, 1);
    const auto world = world_of({wall(1.4, 1.6, 0.525, 3.0), wall(1.4, 1.6, -3.0, -0.525),
                                 wall(0.3, 1.4, 0.4, 1.4, 0.75, 2.0)});
    EXPECT_EQ(published_slowing_plans_beaten(pl, c, route, world, state(0, 0, 0, pose("carry")), 40, 1e9, 2.5), 0);
  }
  {
    auto pl = planner(c);
    const mpc::Route route({Eigen::Vector2d(2.8, 0.0), Eigen::Vector2d(3.0, 0.0), Eigen::Vector2d(3.0, 5.0)});
    pl.set_route(route, {3.0, 5.0, M_PI / 2}, 1);
    const auto world = world_of({wall(0.5, 2.475, 1.1, 1.3), wall(3.525, 5.5, 1.1, 1.3)});
    EXPECT_EQ(published_slowing_plans_beaten(pl, c, route, world, state(2.8, 0, 0, pose("carry")), 80, 2.5, 1e9), 0);
  }
}


TEST(Planner, ASwingSideNeedsARealSwing)
{
  // At a gate beside a shelf the comfort plan's shoulder pan drifted to 0.50-0.63 rad on the approach and was
  // labelled left at the 0.5 rad threshold; the swings through the gate reach 0.98-1.39 rad. The label needs 0.8 rad.
  auto pl = planner();
  auto held = [&](double pan) {
    Joints q = pose("carry");
    q(0) = pan;
    const mpc::State x = state(0, 0, 0, q);
    return pl.homotopy_label(pl.problem().from_parameters(
      x, Eigen::Matrix<double, 9, 1>::Zero(),
      Eigen::MatrixXd::Zero(pl.problem().coordinates(), pl.problem().basis().free_parameters())));
  };
  EXPECT_EQ(held(0.63), "comfort");
  EXPECT_EQ(held(-0.63), "comfort");
  EXPECT_EQ(held(0.9), "left");
  EXPECT_EQ(held(-0.9), "right");
}

TEST(Planner, PublishedPlanCarriesItsFeasibilityForTheMpc)
{
  // Every solved plan publishes feasible_mpc, its trajectory judged at the MPC's margin
  // (feasible_for_mpc of its violations), so a plan infeasible at the medium planner's planning margin can still be
  // followed; without the extra it is the status. The tightest raised gap (0.42 m between braces raised above the
  // base), planned at 0.05 + 0.02.
  const auto world = world_of({{"brace_left", Eigen::Vector3d(0.0, 0.71, 1.475), Eigen::Vector3d(0.4, 1.0, 1.45), 0.0},
                               {"brace_right", Eigen::Vector3d(0.0, -0.71, 1.475), Eigen::Vector3d(0.4, 1.0, 1.45), 0.0}});
  for (const double extra : {0.02, 0.0}) {
    auto c = test_config();
    c.plan_extra_arm_m = extra;
    auto pl = planner(c);
    pl.set_route(straight_route(-1.0, 2.0), {2.0, 0.0, 0.0}, 1);
    Loop loop{pl, state(-1.0, 0.0, 0.0, pose("vertical_carry"))};
    int mpc_true = 0;
    for (int cycle = 0; cycle < 10; ++cycle) {
      const double now = loop.now;
      const auto & out = loop.step(world);
      ASSERT_NE(out.status, "stale_reused");
      const bool expected = medium::feasible_for_mpc(pl.problem().violations(*pl.last_trajectory(), world, now), c);
      EXPECT_EQ(out.feasible_mpc, expected) << "extra " << extra << " cycle " << cycle;
      if (extra == 0.0) EXPECT_EQ(out.feasible_mpc, out.status == "ok") << "cycle " << cycle;
      mpc_true += out.feasible_mpc;
    }
    EXPECT_GT(mpc_true, 0) << "extra " << extra;
  }
}

TEST(Planner, SeedRowsCarryThePassabilityOnlyWithTheSwitch)
{
  // In front of a passage every solved seed's posture is judged passable or blocked and its label
  // says so (+pass / +blocked), the plan carries the passage; without the switch nothing changes
  const auto world = world_of({{"brace_left", Eigen::Vector3d(0.0, 0.77, 1.475), Eigen::Vector3d(0.4, 1.0, 1.45), 0.0},
                               {"brace_right", Eigen::Vector3d(0.0, -0.77, 1.475), Eigen::Vector3d(0.4, 1.0, 1.45), 0.0}});
  for (const bool on : {true, false}) {
    auto c = test_config();
    c.passage_commitment = on;
    c.seeds_per_cycle = 0;  // every pose seed this cycle
    auto pl = planner(c);
    pl.set_route(straight_route(-2.0, 2.0), {2.0, 0.0, 0.0}, 1);
    Loop loop{pl, state(-1.5, 0.0, 0.0, pose("carry"))};
    const auto & out = loop.step(world);
    ASSERT_NE(out.status, "stale_reused");
    EXPECT_EQ(out.passage.has_value(), on);
    int pass = 0, blocked = 0;
    for (const auto & seed : out.seeds) {
      if (seed.interrupted) continue;
      const bool tagged = seed.homotopy.size() >= 5 &&
                          (seed.homotopy.find("+pass") != std::string::npos || seed.homotopy.find("+blocked") != std::string::npos);
      EXPECT_EQ(seed.passable.has_value(), on) << seed.name;
      EXPECT_EQ(tagged, on) << seed.name << " " << seed.homotopy;
      if (seed.passable) (*seed.passable ? pass : blocked) += 1;
    }
    if (on) {
      EXPECT_GT(pass, 0) << "the edge-on seeds pass the 0.54 m gap";
      EXPECT_GT(blocked, 0) << "the face-on incumbent does not";
    }
  }
}

namespace
{
// raised braces around a gap `width` wide at x = 0 (raised above the base, from 0.75 m up)
mpc::World gap_world(double width)
{
  const double half = 0.5 * width + 0.5;
  return world_of({{"brace_left", Eigen::Vector3d(0.0, half, 1.475), Eigen::Vector3d(0.4, 1.0, 1.45), 0.0},
                   {"brace_right", Eigen::Vector3d(0.0, -half, 1.475), Eigen::Vector3d(0.4, 1.0, 1.45), 0.0}});
}
}  // namespace

TEST(Planner, SameHomotopyIgnoresThePassageClass)
{
  // The hysteresis compares the label without its passage class
  EXPECT_TRUE(medium::same_homotopy("comfort", "comfort+pass"));
  EXPECT_TRUE(medium::same_homotopy("comfort+blocked", "comfort+pass"));
  EXPECT_TRUE(medium::same_homotopy("left+lowered+blocked", "left+lowered"));
  EXPECT_FALSE(medium::same_homotopy("left+pass", "right+pass"));
  EXPECT_FALSE(medium::same_homotopy("comfort", "lowered"));
  EXPECT_FALSE(medium::same_homotopy("left", "left+lowered"));
}

TEST(Planner, CommitmentEligibleDropsTheBlockedWhileAnotherIsFeasible)
{
  // Feasible and not blocked if any such; else every feasible one (a plan
  // that stops before the passage is never judged and so never blocked)
  using C = medium::CommitmentCandidate;
  const std::vector<C> mixed{{true, false}, {true, std::nullopt}, {false, true}, {true, true}};
  EXPECT_EQ(medium::commitment_eligible(mixed), (std::vector<bool>{false, true, false, true}));
  const std::vector<C> blocked{{true, false}, {true, false}, {false, std::nullopt}};
  EXPECT_EQ(medium::commitment_eligible(blocked), (std::vector<bool>{true, true, false}));
}

TEST(Planner, AShortPlanTheRuleChoseOverACheaperOneWaits)
{
  // A plan that does not move, chosen by the commitment rule over a cheaper
  // feasible blocked plan, counts as waiting (the reconfigure help starts) even where waits() exempts it as short for
  // a turn in place; without the rule's choice nothing changes
  // (waits, rule chose a costlier plan, the winner was judged, it moves)
  EXPECT_TRUE(medium::waits_under_commitment(false, true, false, false)) << "short, unjudged, the rule chose it";
  EXPECT_FALSE(medium::waits_under_commitment(false, true, false, true)) << "it moves";
  EXPECT_FALSE(medium::waits_under_commitment(false, false, false, false)) << "the cheapest anyway: waits() decides";
  EXPECT_TRUE(medium::waits_under_commitment(true, false, true, true)) << "waits() already says so";
  // A judged (passable) winner is the plan to follow, slowed by the speed schedule in the passage,
  // not a stall: it does not wait
  EXPECT_FALSE(medium::waits_under_commitment(false, true, true, false)) << "a passable winner slowed in the gap";
}

TEST(Planner, ACommittedBlockedPlanIsNotEligible)
{
  // In front of the 0.54 m gap the face-on plan that drives in is cheapest and feasible but ends
  // committed with a blocked posture; with the rule the cheapest passable (or unjudged) feasible plan wins instead
  const auto world = gap_world(0.54);
  auto c = test_config();
  c.passage_commitment = true;
  c.seeds_per_cycle = 0;
  auto pl = planner(c);
  pl.set_route(straight_route(-2.0, 2.0), {2.0, 0.0, 0.0}, 1);
  Loop loop{pl, state(-1.5, 0.0, 0.0, pose("carry"))};
  const auto & out = loop.step(world);
  ASSERT_EQ(out.status, "ok");
  const medium::SeedStats * winner = nullptr;
  double cheapest_blocked = std::numeric_limits<double>::infinity();
  for (const auto & seed : out.seeds) {
    if (seed.name == out.seed && !seed.merged) winner = &seed;
    if (seed.feasible && !seed.merged && seed.passable && !*seed.passable)
      cheapest_blocked = std::min(cheapest_blocked, seed.merit);
  }
  ASSERT_NE(winner, nullptr);
  ASSERT_TRUE(std::isfinite(cheapest_blocked)) << "a blocked feasible plan in the cycle";
  EXPECT_NE(winner->passable, std::optional<bool>(false)) << out.seed << " " << out.homotopy;
  EXPECT_GT(winner->merit, cheapest_blocked) << "the rule chose a costlier plan over the blocked one";
}

TEST(Planner, ABlockedIncumbentTriesEveryPoseSeedHoldingFirst)
{
  // An incumbent that ends committed with a blocked posture makes the next cycle try every pose
  // seed (as an infeasible incumbent does), each built holding the base first
  const auto world = gap_world(0.54);
  auto c = test_config();
  c.passage_commitment = true;
  c.seeds_per_cycle = 1;
  c.seeds = {"previous", "fold", "fold_back"};  // only blocked candidates (the folded panel is face-on)
  auto pl = planner(c);
  pl.set_route(straight_route(-2.0, 2.0), {2.0, 0.0, 0.0}, 1);
  Loop loop{pl, state(-1.5, 0.0, 0.0, pose("carry"))};
  const auto & first = loop.step(world);
  ASSERT_EQ(first.status, "ok");
  bool blocked = false;
  for (const auto & seed : first.seeds)
    if (seed.name == first.seed && seed.passable) blocked = !*seed.passable;
  ASSERT_TRUE(blocked) << "the first winner is blocked: " << first.seed << " " << first.homotopy;
  const auto & second = loop.step(world);
  std::set<std::string> tried;
  for (const auto & seed : second.seeds) tried.insert(seed.name);
  for (const std::string name : {"fold", "fold_back"})
    EXPECT_TRUE(tried.count(name)) << name << " not tried (seeds_per_cycle 1 would try one)";
  for (const auto & seed : second.seeds)
    if (seed.name != "previous") EXPECT_TRUE(seed.held) << seed.name << " built without holding the base first";
}

TEST(Planner, TheKeptPostureIsTheWinningPassablePlans)
{
  // The posture of the first published plan that passes the passage (judged passable, or crossing
  // it) is kept for that passage (passable winners near a door are rare and flicker) and handed to
  // the next cycles' lead term; none before one wins, cleared once the passage is behind
  const auto world = gap_world(0.54);
  auto c = test_config();
  c.passage_commitment = true;
  c.weights.passage_lead = 5.0;
  c.seeds_per_cycle = 0;
  auto pl = planner(c);
  pl.set_route(straight_route(-2.0, 4.0), {4.0, 0.0, 0.0}, 1);
  EXPECT_FALSE(pl.kept_passage_pose().has_value());
  Loop loop{pl, state(-1.5, 0.0, 0.0, pose("carry"))};
  const auto & first = loop.step(world);
  ASSERT_EQ(first.status, "ok");
  bool passes = false;
  for (const auto & seed : first.seeds)
    if (seed.name == first.seed && !seed.merged) passes = seed.passable != std::optional<bool>(false);
  ASSERT_TRUE(passes) << first.seed << " " << first.homotopy;
  ASSERT_TRUE(pl.kept_passage_pose().has_value());
  EXPECT_GT(std::abs((*pl.kept_passage_pose())(0)), 0.3) << "the kept posture is the edge-on (panned) one";
  // past the gap: the passage is behind and the kept posture gone (a route update for the same goal, as when the robot
  // has moved on, so the start is projected over the whole route rather than near the last cycle's)
  pl.set_route(straight_route(-2.0, 4.0), {4.0, 0.0, 0.0}, 2);
  Loop past{pl, state(2.6, 0.0, 0.0, pose("vertical_carry"))};
  past.now = loop.now;
  const auto & later = past.step(world);
  EXPECT_FALSE(later.passage.has_value());
  EXPECT_FALSE(pl.kept_passage_pose().has_value());
}

TEST(Planner, TheKeptPostureStaysOverTheCyclesOfOnePassage)
{
  // The passage's arc lengths move with the robot every cycle (the scan's grid starts behind it); the
  // posture kept for the passage stays as it was first taken while the robot approaches the same passage
  const auto world = gap_world(0.54);
  auto c = test_config();
  c.passage_commitment = true;
  c.weights.passage_lead = 5.0;
  c.seeds_per_cycle = 0;
  auto pl = planner(c);
  pl.set_route(straight_route(-2.0, 4.0), {4.0, 0.0, 0.0}, 1);
  Loop loop{pl, state(-1.5, 0.0, 0.0, pose("carry"))};
  std::optional<Joints> first;
  int with_passage = 0;
  for (int cycle = 0; cycle < 6; ++cycle) {
    const auto & out = loop.step(world);
    if (!out.passage) continue;
    ++with_passage;
    if (!first && pl.kept_passage_pose()) first = pl.kept_passage_pose();
    if (first) {
      ASSERT_TRUE(pl.kept_passage_pose().has_value()) << "cycle " << cycle;
      EXPECT_TRUE(pl.kept_passage_pose()->isApprox(*first, 1e-12)) << "cycle " << cycle << ": re-taken";
    }
  }
  ASSERT_TRUE(first.has_value());
  EXPECT_GE(with_passage, 4);
}

TEST(Planner, DeadlineCutIsReported)
{
  auto pl = planner();
  pl.set_route(straight_route(0.0, 10.0), {10.0, 0.0, 0.0}, 1);
  const auto & first = pl.plan(0.0, state(0, 0, 0, pose("carry")), Eigen::Matrix<double, 9, 1>::Zero(), world_of({}));
  EXPECT_FALSE(first.deadline_cut);
  pl.set_iteration_budget(300);
  pl.set_solve_cap_s(1e-9);
  const auto & cut = pl.plan(0.2, state(0.05, 0, 0, pose("carry")), Eigen::Matrix<double, 9, 1>::Zero(), world_of({}));
  EXPECT_TRUE(cut.deadline_cut);
  pl.set_solve_cap_s(5.0);
  pl.set_iteration_budget(1);
  const auto & budget = pl.plan(0.4, state(0.1, 0, 0, pose("carry")), Eigen::Matrix<double, 9, 1>::Zero(), world_of({}));
  EXPECT_FALSE(budget.deadline_cut) << "a budget cut is not a deadline cut";
}

TEST(Planner, AWaitingIncumbentGetsFiveIterations)
{
  // An incumbent that waits gets 5 iterations (kWaitingIncumbentIterations)
  auto run = []() {
    auto pl = planner();
    pl.set_iteration_budget(300);
    pl.set_route(straight_route(0.0, 10.0), {10.0, 0.0, 0.0}, 1);
    const auto world = world_of({wall(2.5, 2.7, -3.0, 3.0)});  // as OutputCarriesTheWaitingFlag: waits from ~cycle 19
    Loop loop{pl, state(0, 0, 0, pose("carry"))};
    bool waited = false;
    for (int k = 0; k < 40; ++k) {
      const auto & out = loop.step(world);
      if (waited) {
        const auto & inc = out.seeds.front();
        return std::make_pair(inc.iterations, inc.converged);
      }
      waited = out.waiting;
    }
    return std::make_pair(-1, false);
  };
  const auto plain = run();
  ASSERT_GE(plain.first, 0) << "the planner must wait in front of the wall";
  EXPECT_EQ(plain.first, 5);
  EXPECT_FALSE(plain.second) << "the case must leave the waiting incumbent unconverged at 5 iterations";
}

// --- at a passage only the side seed on the inside of the route's turn ---

namespace
{
// Towards the gap at x = 0 along +x after a corner at (-1.5, 0): from the north (a left turn) or the south (a right
// one)
mpc::Route corner_route(bool left, double end = 2.0)
{
  return mpc::Route({{-1.5, left ? 2.0 : -2.0}, {-1.5, 0.0}, {end, 0.0}});
}

std::set<std::string> offered(const medium::PlanOutput & out)
{
  std::set<std::string> names;
  for (const auto & seed : out.seeds) names.insert(seed.name);
  return names;
}
}  // namespace

TEST(Planner, PassageTurnIsTheRoutesSignedHeadingChangeOnTheApproach)
{
  // the heading change of the route from kPassageApproachM before the passage's start to its narrowest point, left
  // (counter-clockwise) positive, summed along the route (a turn-around is +-pi, not wrapped away)
  const medium::Passage gap{2.4, 3.9, 3.5};  // on corner_route: the corner at s = 2.0, the gap at s = 3.5
  EXPECT_NEAR(medium::passage_turn(corner_route(true), gap), M_PI / 2, 1e-6);
  EXPECT_NEAR(medium::passage_turn(corner_route(false), gap), -M_PI / 2, 1e-6);
  EXPECT_NEAR(medium::passage_turn(straight_route(-2.0, 2.0), medium::Passage{1.0, 2.5, 2.0}), 0.0, 1e-9);
  // a corner further back than the approach is not the passage's turn
  EXPECT_NEAR(medium::passage_turn(corner_route(true), medium::Passage{2.2 + medium::kPassageApproachM, 5.0, 4.5}), 0.0, 1e-9);
  // a corner beyond the narrowest point is not on the approach
  EXPECT_NEAR(medium::passage_turn(corner_route(true), medium::Passage{0.5, 2.5, 1.5}), 0.0, 1e-9);
  // three left corners (a turn-around and one more): the sum along the route, 3 pi / 2, not the end headings'
  // difference (-pi / 2, a right turn)
  const mpc::Route around({{0.0, 0.0}, {1.0, 0.0}, {1.0, 0.5}, {0.0, 0.5}, {0.0, 0.2}});
  EXPECT_NEAR(medium::passage_turn(around, medium::Passage{1.2, 2.8, 2.7}), 1.5 * M_PI, 1e-6);
  // the side: left +1, right -1, none below kPassageTurnRad
  EXPECT_EQ(medium::inside_side(0.6), 1);
  EXPECT_EQ(medium::inside_side(-0.6), -1);
  EXPECT_EQ(medium::inside_side(0.5 * medium::kPassageTurnRad), 0);
  EXPECT_EQ(medium::inside_side(-0.5 * medium::kPassageTurnRad), 0);
}

TEST(Planner, AtAPassageOnlyTheInsideSideSeedIsOffered)
{
  // In front of a passage after a left turn of the route only the left side seed (vertical_carry, pan +1.57) is
  // offered, after a right turn only the right one; both on a straight approach, without a passage and with the switch
  // off. The other pose seeds are always offered.
  const auto world = gap_world(0.54);
  struct Case
  {
    const char * what;
    bool on, gap;
    int turn;  // +1 left, -1 right, 0 straight
    bool left, right;  // offered
  };
  for (const Case k : {Case{"left turn", true, true, 1, true, false}, Case{"right turn", true, true, -1, false, true},
                       Case{"straight", true, true, 0, true, true}, Case{"left turn, no passage", true, false, 1, true, true},
                       Case{"left turn, off", false, true, 1, true, true}}) {
    auto c = test_config();
    c.passage_commitment = true;
    c.inside_side_seed = k.on;
    c.seeds_per_cycle = 0;  // every pose seed offered this cycle
    auto pl = planner(c);
    mpc::State start = state(-1.5, 0.0, 0.0, pose("carry"));
    if (k.turn == 0) {
      pl.set_route(straight_route(-2.0, 2.0), {2.0, 0.0, 0.0}, 1);
    } else {
      pl.set_route(corner_route(k.turn > 0), {2.0, 0.0, 0.0}, 1);
      start = state(-1.5, k.turn > 0 ? 0.4 : -0.4, k.turn > 0 ? -M_PI / 2 : M_PI / 2, pose("carry"));
    }
    Loop loop{pl, start};
    const auto & out = loop.step(k.gap ? world : world_of({}));
    ASSERT_NE(out.status, "stale_reused") << k.what;
    ASSERT_EQ(out.passage.has_value(), k.gap) << k.what;
    const auto names = offered(out);
    EXPECT_EQ(names.count("vertical_carry") > 0, k.left) << k.what;
    EXPECT_EQ(names.count("vertical_carry_right") > 0, k.right) << k.what;
    for (const std::string other : {"fold", "fold_back", "level_extension"}) EXPECT_TRUE(names.count(other)) << k.what << " " << other;
    EXPECT_EQ(pl.passage_inside_side(), k.on && k.gap ? k.turn : 0) << k.what;
  }
}

TEST(Planner, TheInsideSideStaysWhenARouteUpdateDropsTheTurn)
{
  // A route update for the same goal starts where the robot is (the MPC announces every replan): past the corner the
  // new route is straight, but the passage is the same one, so the side stays; it is gone with the passage
  const auto world = gap_world(0.54);
  auto c = test_config();
  c.passage_commitment = true;
  c.inside_side_seed = true;
  c.seeds_per_cycle = 0;
  auto pl = planner(c);
  pl.set_route(corner_route(true, 4.0), {4.0, 0.0, 0.0}, 1);
  Loop loop{pl, state(-1.5, 0.4, -M_PI / 2, pose("carry"))};
  loop.step(world);
  ASSERT_EQ(pl.passage_inside_side(), 1);
  pl.set_route(straight_route(-1.4, 4.0), {4.0, 0.0, 0.0}, 2);
  Loop after{pl, state(-1.4, 0.0, 0.0, pose("carry"))};
  after.now = loop.now;
  const auto & out = after.step(world);
  ASSERT_TRUE(out.passage.has_value());
  EXPECT_EQ(pl.passage_inside_side(), 1);
  const auto names = offered(out);
  EXPECT_TRUE(names.count("vertical_carry"));
  EXPECT_FALSE(names.count("vertical_carry_right"));
  // past the gap (the same goal: the planner's state is not reset): no passage, no side
  pl.set_route(straight_route(-1.4, 4.0), {4.0, 0.0, 0.0}, 3);
  Loop past{pl, state(2.6, 0.0, 0.0, pose("vertical_carry"))};
  past.now = after.now;
  const auto & later = past.step(world);
  EXPECT_FALSE(later.passage.has_value());
  EXPECT_EQ(pl.passage_inside_side(), 0);
}

TEST(Planner, TheInsideSideIsFoundAnewForTheNextPassage)
{
  // Two gaps on one route, the first after a left turn, the second after a right turn: the side kept for the first is
  // not the second's (a passage starting more than 1 m beyond the kept one's narrowest point is another passage)
  const double half = 0.5 * 0.54 + 0.5;
  const auto world = world_of({{"brace_left", Eigen::Vector3d(0.0, half, 1.475), Eigen::Vector3d(0.4, 1.0, 1.45), 0.0},
                               {"brace_right", Eigen::Vector3d(0.0, -half, 1.475), Eigen::Vector3d(0.4, 1.0, 1.45), 0.0},
                               {"brace_east", Eigen::Vector3d(3.0 + half, -1.5, 1.475), Eigen::Vector3d(1.0, 0.4, 1.45), 0.0},
                               {"brace_west", Eigen::Vector3d(3.0 - half, -1.5, 1.475), Eigen::Vector3d(1.0, 0.4, 1.45), 0.0}});
  const mpc::Route route({{-1.5, 2.0}, {-1.5, 0.0}, {3.0, 0.0}, {3.0, -3.5}});
  auto c = test_config();
  c.passage_commitment = true;
  c.inside_side_seed = true;
  c.seeds_per_cycle = 0;
  auto pl = planner(c);
  pl.set_route(route, {3.0, -3.5, -M_PI / 2}, 1);
  Loop loop{pl, state(-1.5, 0.4, -M_PI / 2, pose("carry"))};
  loop.step(world);
  ASSERT_EQ(pl.passage_inside_side(), 1);
  // between the gaps (a route update for the same goal: the start is projected over the whole route)
  pl.set_route(route, {3.0, -3.5, -M_PI / 2}, 2);
  Loop next{pl, state(2.0, 0.0, 0.0, pose("carry"))};
  next.now = loop.now;
  const auto & out = next.step(world);
  ASSERT_TRUE(out.passage.has_value());
  EXPECT_EQ(pl.passage_inside_side(), -1);
  const auto names = offered(out);
  EXPECT_FALSE(names.count("vertical_carry"));
  EXPECT_TRUE(names.count("vertical_carry_right"));
}

// --- the edge-on pose as a seed at a passage and as the lead term's fixed target ---

namespace
{
// the posture runs through room R4's door held (median), its pan to the left
Joints edge_pose()
{
  Joints q;
  q << 0.34, 0.92, -1.31, 0.92, 1.63, 0.04;
  return q;
}
}  // namespace

TEST(Planner, MirroredPoseIsTheOtherSidesPose)
{
  // the pan and the two wrist rolls negated: the named side poses are each other's mirror, and the panel of a
  // mirrored pose sits mirrored across the base's x-z plane
  EXPECT_TRUE(medium::mirrored_pose(pose("vertical_carry")).isApprox(pose("vertical_carry_right"), 1e-12));
  EXPECT_TRUE(medium::mirrored_pose(medium::mirrored_pose(edge_pose())).isApprox(edge_pose(), 1e-12));
  const Eigen::Vector3d left = mpc::link_pose(mpc::link_index("panel"), state(0.0, 0.0, 0.0, edge_pose())).translation();
  const Eigen::Vector3d right =
    mpc::link_pose(mpc::link_index("panel"), state(0.0, 0.0, 0.0, medium::mirrored_pose(edge_pose()))).translation();
  EXPECT_NEAR(left.x(), right.x(), 1e-9);
  EXPECT_NEAR(left.y(), -right.y(), 1e-9);
  EXPECT_NEAR(left.z(), right.z(), 1e-9);
  EXPECT_GT(std::abs(left.y()), 0.01) << "the pose is not its own mirror";
}

TEST(Planner, TheEdgePosesHoldWithinTheStaticTorqueLimits)
{
  const auto shipped = medium::load_medium_config(share() + "/config/medium.yaml");
  for (const Joints & q : {edge_pose(), medium::mirrored_pose(edge_pose())}) {
    const auto tau = statics()->torque(q);
    for (int j = 0; j < 6; ++j) EXPECT_LE(std::abs(tau(j)), shipped.torque_limits_nm(j)) << "joint " << j;
  }
}

TEST(Planner, AtAPassageTheInsideEdgeSeedIsOffered)
{
  // passage.edge_seed: in front of a passage the edge-on pose on the inside of the route's turn is a pose seed too
  // (edge_on: left, edge_on_right: its mirror; both on a straight approach); none without a passage or the switch
  const auto world = gap_world(0.54);
  struct Case
  {
    const char * what;
    bool on, gap;
    int turn;
    bool left, right;
  };
  for (const Case k : {Case{"left turn", true, true, 1, true, false}, Case{"right turn", true, true, -1, false, true},
                       Case{"straight", true, true, 0, true, true}, Case{"left turn, no passage", true, false, 1, false, false},
                       Case{"left turn, off", false, true, 1, false, false}}) {
    auto c = test_config();
    c.passage_commitment = true;
    c.edge_pose = edge_pose();
    c.edge_seed = k.on;
    c.seeds_per_cycle = 0;
    auto pl = planner(c);
    mpc::State start = state(-1.5, 0.0, 0.0, pose("carry"));
    if (k.turn == 0) {
      pl.set_route(straight_route(-2.0, 2.0), {2.0, 0.0, 0.0}, 1);
    } else {
      pl.set_route(corner_route(k.turn > 0), {2.0, 0.0, 0.0}, 1);
      start = state(-1.5, k.turn > 0 ? 0.4 : -0.4, k.turn > 0 ? -M_PI / 2 : M_PI / 2, pose("carry"));
    }
    Loop loop{pl, start};
    const auto & out = loop.step(k.gap ? world : world_of({}));
    ASSERT_EQ(out.passage.has_value(), k.gap) << k.what;
    const auto names = offered(out);
    EXPECT_EQ(names.count("edge_on") > 0, k.left) << k.what;
    EXPECT_EQ(names.count("edge_on_right") > 0, k.right) << k.what;
    // the side seeds are untouched without passage.inside_side_seed
    EXPECT_TRUE(names.count("vertical_carry") && names.count("vertical_carry_right")) << k.what;
  }
  EXPECT_TRUE(planner([] { auto c = test_config(); c.edge_pose = edge_pose(); return c; }()).seed_pose("edge_on").isApprox(edge_pose()));
  EXPECT_TRUE(planner([] { auto c = test_config(); c.edge_pose = edge_pose(); return c; }())
                .seed_pose("edge_on_right").isApprox(medium::mirrored_pose(edge_pose())));
  EXPECT_THROW(planner().seed_pose("edge_on"), std::invalid_argument) << "no edge pose configured";
}

TEST(Planner, TheLeadTargetIsTheInsideEdgePoseWhereItPasses)
{
  // passage.lead_edge with weights.passage_lead: the lead term's target is the edge-on pose on the inside of the
  // route's turn from the first cycle with the passage ahead, when that pose passes the passage; where it does not (a
  // low beam: the panel on edge is taller), there is no target at all (not the first passable plan's posture either)
  constexpr double kEdgeGapM = 0.9;  // the edge-on pose passes (it does not pass a 0.54 m raised gap: no target there)
  auto config = [](bool lead_edge, double weight) {
    auto c = test_config();
    c.passage_commitment = true;
    c.edge_pose = edge_pose();
    c.lead_edge = lead_edge;
    c.weights.passage_lead = weight;
    c.seeds_per_cycle = 0;
    return c;
  };
  for (const int turn : {1, -1, 0}) {
    auto pl = planner(config(true, 5.0));
    mpc::State start = state(-1.5, 0.0, 0.0, pose("carry"));
    if (turn == 0) {
      pl.set_route(straight_route(-2.0, 2.0), {2.0, 0.0, 0.0}, 1);
    } else {
      pl.set_route(corner_route(turn > 0), {2.0, 0.0, 0.0}, 1);
      start = state(-1.5, turn > 0 ? 0.4 : -0.4, turn > 0 ? -M_PI / 2 : M_PI / 2, pose("carry"));
    }
    Loop loop{pl, start};
    const auto & out = loop.step(gap_world(kEdgeGapM));
    ASSERT_TRUE(out.passage.has_value()) << turn;
    ASSERT_TRUE(pl.kept_passage_pose().has_value()) << turn;
    const Joints want = turn < 0 ? medium::mirrored_pose(edge_pose()) : edge_pose();
    EXPECT_TRUE(pl.kept_passage_pose()->isApprox(want, 1e-12)) << turn << ": " << pl.kept_passage_pose()->transpose();
    loop.step(gap_world(kEdgeGapM));
    EXPECT_TRUE(pl.kept_passage_pose()->isApprox(want, 1e-12)) << turn << " (second cycle)";
  }
  {  // the weight off: no target
    auto pl = planner(config(true, 0.0));
    pl.set_route(corner_route(true), {2.0, 0.0, 0.0}, 1);
    Loop loop{pl, state(-1.5, 0.4, -M_PI / 2, pose("carry"))};
    ASSERT_TRUE(loop.step(gap_world(kEdgeGapM)).passage.has_value());
    EXPECT_FALSE(pl.kept_passage_pose().has_value());
  }
  {  // a beam 1.23 m above the floor: the edge-on pose does not pass, so no target, for as long as the passage is ahead
    const auto beam = world_of({wall(-0.1, 0.1, -2.0, 2.0, 1.23, 2.2)});
    auto pl = planner(config(true, 5.0));
    pl.set_route(straight_route(-2.0, 4.0), {4.0, 0.0, 0.0}, 1);
    Loop loop{pl, state(-1.8, 0.0, 0.0, pose("carry"))};
    int with_passage = 0;
    for (int cycle = 0; cycle < 6; ++cycle) {
      const auto & out = loop.step(beam);
      if (!out.passage) continue;
      ++with_passage;
      EXPECT_FALSE(pl.kept_passage_pose().has_value()) << "cycle " << cycle;
    }
    EXPECT_GE(with_passage, 3);
  }
  {  // a 0.54 m raised gap: too narrow for the pose, no target
    auto pl = planner(config(true, 5.0));
    pl.set_route(straight_route(-2.0, 2.0), {2.0, 0.0, 0.0}, 1);
    Loop loop{pl, state(-1.5, 0.0, 0.0, pose("carry"))};
    ASSERT_TRUE(loop.step(gap_world(0.54)).passage.has_value());
    EXPECT_FALSE(pl.kept_passage_pose().has_value());
  }
}

// --- the seed of the last passable winner is retried while its passage is ahead ---

namespace
{
medium::MediumConfig retry_config(bool on)
{
  auto c = test_config();
  c.passage_commitment = true;
  c.retry_passable_seed = on;
  c.seeds = {"previous", "fold", "fold_back", "level_extension", "vertical_carry", "vertical_carry_right"};
  c.seeds_per_cycle = 1;  // after the first full multi-start the rotation offers fold first, then fold_back, ...
  // with nothing priced beyond the plan's end every seed relaxes to carry 2.5 m out (the retry's own reason to exist):
  // the passage clearance term keeps a side seed's posture
  c.weights.passage_clearance = 200.0;
  c.passage_clearance_m = 0.10;
  return c;
}

std::string seed_table(const medium::PlanOutput & out)
{
  std::ostringstream o;
  o << out.status << " winner " << out.seed << ":";
  for (const auto & seed : out.seeds)
    o << " [" << seed.name << " f" << seed.feasible << " p" << (seed.passable ? (*seed.passable ? "1" : "0") : "-")
      << " m" << seed.merit << " prog" << seed.progress_m << " " << seed.homotopy << "]";
  return o.str();
}

bool passable_winner(const medium::PlanOutput & out)
{
  for (const auto & seed : out.seeds)
    if (seed.name == out.seed) return out.status == "ok" && seed.passable.value_or(false);
  return false;
}
}  // namespace

TEST(Planner, TheLastPassableWinnersSeedIsRetriedWhileThePassageIsAhead)
{
  // a 0.9 m gap ahead (the carry panel does not pass it; its best pose keeps more than the 0.10 m target, so the target
  // stays at the cap by default): the first cycle's full multi-start wins passable with a pose seed; from then
  // on that seed is offered every cycle on top of the rotation (off: only the rotation's), and a "previous" winner
  // carries its plan's origin on
  const auto world = gap_world(0.9);
  auto on = planner(retry_config(true)), off = planner(retry_config(false));
  for (auto * pl : {&on, &off}) pl->set_route(straight_route(-3.0, 2.0), {2.0, 0.0, 0.0}, 1);
  Loop a{on, state(-2.5, 0.0, 0.0, pose("carry"))}, b{off, state(-2.5, 0.0, 0.0, pose("carry"))};
  const auto & first = a.step(world);
  ASSERT_TRUE(first.passage.has_value());
  ASSERT_TRUE(first.full_multistart);
  ASSERT_TRUE(passable_winner(first)) << seed_table(first) << " (the fixture needs a passable first winner)";
  ASSERT_NE(first.seed, "previous");
  std::string origin = first.seed, retried = first.seed;
  EXPECT_EQ(on.plan_origin(), origin);
  EXPECT_EQ(on.retried_seed(), retried);
  const std::string first_off = seed_table(b.step(world));
  EXPECT_EQ(off.retried_seed(), "") << "off: nothing retried";
  int previous_wins = 0;
  for (int cycle = 0; cycle < 4; ++cycle) {
    const auto & out = a.step(world);
    if (!out.passage) break;
    EXPECT_TRUE(offered(out).count(retried)) << "cycle " << cycle << ": " << retried << " retried";
    const auto & other = b.step(world);
    if (cycle == 0)
      EXPECT_EQ(offered(other), (std::set<std::string>{"previous", "fold"})) << "off: the rotation only; first " << first_off
                                                                               << "; then " << seed_table(other);
    previous_wins += out.seed == "previous";
    if (out.seed != "previous") origin = out.seed;
    if (passable_winner(out) && origin != "hold") retried = origin;
    EXPECT_EQ(on.plan_origin(), origin) << "cycle " << cycle;
    EXPECT_EQ(on.retried_seed(), retried) << "cycle " << cycle;
  }
  EXPECT_GT(previous_wins, 0) << "the fixture should see a previous winner carry the origin";
}

TEST(Planner, TheRetriedSeedIsDroppedOnceThePassageIsBehind)
{
  const auto world = gap_world(0.9);
  auto pl = planner(retry_config(true));
  pl.set_route(straight_route(-3.0, 4.0), {4.0, 0.0, 0.0}, 1);
  Loop loop{pl, state(-2.5, 0.0, 0.0, pose("carry"))};
  ASSERT_TRUE(passable_winner(loop.step(world)));
  ASSERT_NE(pl.retried_seed(), "");
  // past the gap (a route update for the same goal: the planner's state is kept): no passage, nothing retried
  pl.set_route(straight_route(-3.0, 4.0), {4.0, 0.0, 0.0}, 2);
  Loop past{pl, state(2.6, 0.0, 0.0, pose("vertical_carry"))};
  past.now = loop.now;
  const auto & out = past.step(world);
  ASSERT_FALSE(out.passage.has_value());
  EXPECT_EQ(pl.retried_seed(), "");
}

// --- the passage clearance's target per passage ---

namespace
{
// a 1.05 m door at x = 0 across a route along +x (the frames of the test bed's door B and room R4's door)
mpc::World door_world()
{
  return world_of({{"jamb_left", Eigen::Vector3d(0.0, 0.555, 1.05), Eigen::Vector3d(0.22, 0.06, 2.1), 0.0},
                   {"jamb_right", Eigen::Vector3d(0.0, -0.555, 1.05), Eigen::Vector3d(0.22, 0.06, 2.1), 0.0},
                   {"header", Eigen::Vector3d(0.0, 0.0, 2.55), Eigen::Vector3d(0.22, 1.17, 0.9), 0.0}});
}

medium::MediumConfig target_config(double weight)
{
  auto c = test_config();
  c.passage_commitment = true;
  c.weights.passage_clearance = weight;
  c.passage_clearance_m = 0.15;
  return c;
}
}  // namespace

TEST(Planner, ThePassageTargetIsTheBestPosesRoomCappedAtTheClearanceTarget)
{
  // each cycle with the term on and a passage ahead: min(passage.clearance_m, the best room over the passage of the
  // comfort pose and the pose seeds offered); a 1.05 m door leaves the upright panel 0.18 m: the cap holds; a 0.48 m
  // raised gap leaves no pose 0.15 m: the best one's room; no target with the term off
  const auto route = straight_route(-3.0, 2.0);
  for (const bool door : {true, false}) {
    const auto world = door ? door_world() : gap_world(0.48);
    auto pl = planner(target_config(200.0));
    pl.set_route(route, {2.0, 0.0, 0.0}, 1);
    Loop loop{pl, state(-2.0, 0.0, 0.0, pose("carry"))};
    const auto & out = loop.step(world);
    ASSERT_TRUE(out.passage.has_value()) << door;
    ASSERT_TRUE(out.passage_target.has_value()) << door;
    medium::RouteTask task;
    task.route = &route;
    task.goal_s = route.length();
    task.s0 = out.s0;
    task.passage = out.passage;
    double best = *pl.problem().passage_room(pose("carry"), task, world, 0.0);
    for (const auto & item : payload().at("poses_rad").items())  // every pose the planner knows
      best = std::max(best, *pl.problem().passage_room(pose(item.key()), task, world, 0.0));
    EXPECT_DOUBLE_EQ(*out.passage_target, std::min(0.15, best)) << door;
    if (door) EXPECT_DOUBLE_EQ(*out.passage_target, 0.15) << "the upright panel has 0.18 m";
    else EXPECT_LT(*out.passage_target, 0.10) << "no pose has 0.15 m in a 0.48 m gap";
  }
  auto off = planner(target_config(0.0));
  off.set_route(route, {2.0, 0.0, 0.0}, 1);
  Loop loop{off, state(-2.0, 0.0, 0.0, pose("carry"))};
  const auto & out = loop.step(door_world());
  ASSERT_TRUE(out.passage.has_value());
  EXPECT_FALSE(out.passage_target.has_value());
}

// --- no plan panned to the outside of the route's turn at a passage ---

TEST(Planner, OutsidePanIsThePanBeyondTheSideThresholdAwayFromTheTurn)
{
  // inside +1 (a left turn): a pan below -kPanSideRad is outside; inside -1: a pan above +kPanSideRad; none without a
  // turn
  EXPECT_TRUE(medium::outside_pan(-1.2, 0.1, 1));
  EXPECT_FALSE(medium::outside_pan(-0.5, 1.4, 1)) << "panned to the inside only";
  EXPECT_TRUE(medium::outside_pan(-0.1, 1.2, -1));
  EXPECT_FALSE(medium::outside_pan(-1.4, 0.5, -1));
  EXPECT_FALSE(medium::outside_pan(-1.4, 1.4, 0)) << "no turn: no outside";
  EXPECT_FALSE(medium::outside_pan(-medium::kPanSideRad + 0.01, 0.0, 1)) << "within the threshold";
}

TEST(Planner, SideEligibleDropsOutsidePlansWhileAnotherFeasibleOneIsNot)
{
  using C = medium::SideCandidate;
  EXPECT_EQ(medium::side_eligible({C{true, true}, C{true, false}, C{false, false}}), (std::vector<bool>{false, true, false}));
  EXPECT_EQ(medium::side_eligible({C{true, true}, C{false, false}}), (std::vector<bool>{true, false}))
    << "only outside plans are feasible: they stay";
  EXPECT_EQ(medium::side_eligible({C{true, false}, C{true, false}}), (std::vector<bool>{true, true}));
}

TEST(Planner, AtAPassageAfterATurnNoOutsidePlanIsPublishedWhileAnotherIsFeasible)
{
  // a left turn into a 0.9 m gap with only the right (outside) side seed beside the incumbent, the passage clearance on
  // (it keeps the side seed's posture): without the rule the right plan is published (the only passable one); with
  // passage.inside_side_rule it is not eligible while the incumbent is feasible, and its seed row says why (outside)
  const auto world = gap_world(0.9);
  auto run = [&](bool rule) {
    auto c = test_config();
    c.passage_commitment = true;
    c.weights.passage_clearance = 200.0;
    c.passage_clearance_m = 0.10;
    c.inside_side_rule = rule;
    c.seeds_per_cycle = 0;
    c.seeds = {"previous", "vertical_carry_right"};
    auto pl = planner(c);
    pl.set_route(corner_route(true), {2.0, 0.0, 0.0}, 1);
    Loop loop{pl, state(-1.5, 0.4, -M_PI / 2, pose("carry"))};
    int right = 0, flagged = 0;
    for (int cycle = 0; cycle < 6; ++cycle) {
      const auto & out = loop.step(world);
      if (out.status != "ok") continue;
      right += out.homotopy.rfind("right", 0) == 0;
      for (const auto & seed : out.seeds) flagged += seed.outside.value_or(false);
    }
    return std::pair{right, flagged};
  };
  const auto [right_off, flagged_off] = run(false);
  ASSERT_GT(right_off, 0) << "the fixture needs the outside plan to win without the rule";
  EXPECT_EQ(flagged_off, 0) << "off: no seed row carries the flag";
  const auto [right_on, flagged_on] = run(true);
  EXPECT_EQ(right_on, 0);
  EXPECT_GT(flagged_on, 0);
}

TEST(Planner, ThePassageTargetDoesNotDependOnTheSeedsOffered)
{
  // with the pose seeds off (seeds: [previous]) the target is still the best room of the
  // planner's poses (0.15 m at a 1.05 m door: the upright panel has 0.18 m), not the carry pose's own room
  auto c = target_config(200.0);
  c.seeds = {"previous"};
  auto pl = planner(c);
  const auto route = straight_route(-3.0, 2.0);
  pl.set_route(route, {2.0, 0.0, 0.0}, 1);
  Loop loop{pl, state(-2.0, 0.0, 0.0, pose("carry"))};
  const auto & out = loop.step(door_world());
  ASSERT_TRUE(out.passage.has_value());
  ASSERT_TRUE(out.passage_target.has_value());
  EXPECT_DOUBLE_EQ(*out.passage_target, 0.15);
}

// --- tilt seeds ---

namespace
{
// tilt_beam_nav's lane about the origin: 1.4 m wide along +x, a beam across it rolled 0.45 rad (its underside 0.63 m at
// the south wall, 0.97 m at the centre, 1.31 m at the north wall)
mpc::World tilted_lane_world()
{
  return world_of({{"lane_wall_south", Eigen::Vector3d(0.0, -0.8, 0.8), Eigen::Vector3d(3.0, 0.2, 1.6), 0.0},
                   {"lane_wall_north", Eigen::Vector3d(0.0, 0.8, 0.8), Eigen::Vector3d(3.0, 0.2, 1.6), 0.0},
                   {"sloped_beam", Eigen::Vector3d(0.0, 0.0, 1.081), Eigen::Vector3d(0.2, 1.78, 0.2), 0.0, 0.45, 0.0}});
}

// tilt_gap_nav's lane: the beam rolled the other way and a board leaning the same way below it on the south side
mpc::World tilted_gap_world()
{
  return world_of({{"lane_wall_south", Eigen::Vector3d(0.0, -0.8, 0.8), Eigen::Vector3d(3.0, 0.2, 1.6), 0.0},
                   {"lane_wall_north", Eigen::Vector3d(0.0, 0.8, 0.8), Eigen::Vector3d(3.0, 0.2, 1.6), 0.0},
                   {"sloped_beam", Eigen::Vector3d(0.0, 0.0, 1.081), Eigen::Vector3d(0.2, 1.78, 0.2), 0.0, -0.45, 0.0},
                   {"leaning_board", Eigen::Vector3d(0.0, -0.575, 0.7197), Eigen::Vector3d(0.4, 0.389, 0.05), 0.0, -0.45, 0.0}});
}

// The shipped tilt seeds (medium.yaml): the first rolls the panel's right side down, the second is its mirror.
std::vector<std::string> shipped_tilt_seeds()
{
  return medium::load_medium_config(share() + "/config/medium.yaml").tilt_seeds;
}

medium::MediumConfig tilt_config(std::vector<std::string> tilt_seeds)
{
  auto c = test_config();
  c.arm_joints = {"shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"};
  c.passage_commitment = true;
  c.seeds_per_cycle = 0;  // every pose seed each cycle
  c.tilt_seeds = std::move(tilt_seeds);
  return c;
}

const medium::PlanOutput & first_cycle(medium::MediumPlanner & pl, const mpc::World & world, double x = -2.0,
                                   const Joints & q = pose("carry"))
{
  pl.set_route(straight_route(-4.0, 3.0), {3.0, 0.0, 0.0}, 1);
  return pl.plan(0.0, state(x, 0.0, 0.0, q), Eigen::Matrix<double, 9, 1>::Zero(), world);
}
}  // namespace

TEST(Planner, TiltSeedsAreOfferedOnlyWhereTheirRoomBeatsTheOthers)
{
  // passage.tilt_seeds: in front of a passage a tilt seed is a pose seed only where its room through the passage
  // exceeds the comfort pose's and every other offered pose's by passage.tilt_seed_gain_m
  const auto tilts = shipped_tilt_seeds();
  ASSERT_EQ(tilts.size(), 2u);
  struct Case
  {
    const char * what;
    mpc::World world;
    bool passage, first, second;
  };
  for (const Case & k : {Case{"a beam sloping down to the right", tilted_lane_world(), true, true, false},
                         Case{"an upright 1.05 m door", door_world(), true, false, false},
                         Case{"no passage", world_of({}), false, false, false}}) {
    auto pl = planner(tilt_config(tilts));
    const auto & out = first_cycle(pl, k.world);
    ASSERT_EQ(out.passage.has_value(), k.passage) << k.what;
    const auto names = offered(out);
    EXPECT_EQ(names.count(tilts[0]) > 0, k.first) << k.what;
    EXPECT_EQ(names.count(tilts[1]) > 0, k.second) << k.what;
    EXPECT_TRUE(names.count("vertical_carry") && names.count("level_extension")) << k.what;  // the others stay
  }
  // tilt_gap_nav's lane leans the other way: the mirrored seed
  auto pl = planner(tilt_config(tilts));
  const auto names = offered(first_cycle(pl, tilted_gap_world()));
  EXPECT_FALSE(names.count(tilts[0]));
  EXPECT_TRUE(names.count(tilts[1]));
  // a gain no seed reaches: none offered
  auto c = tilt_config(tilts);
  c.tilt_seed_gain_m = 1.0;
  auto far = planner(c);
  const auto none = offered(first_cycle(far, tilted_lane_world()));
  EXPECT_FALSE(none.count(tilts[0]) || none.count(tilts[1]));
  // every offered pose counts, not the comfort pose alone: with a near twin of the first seed among the
  // pose seeds (wrist_1 0.49 for 0.5) the seed's room does not exceed the twin's by the gain, and it does not join
  auto twin = tilt_config(tilts);
  twin.seeds.push_back("level_extension+shoulder_pan_joint:0.15+shoulder_lift_joint:0.09+elbow_joint:0.2+wrist_1_joint:0.49"
                       "+wrist_2_joint:-0.13");
  auto near = planner(twin);
  const auto with_twin = offered(first_cycle(near, tilted_lane_world()));
  EXPECT_TRUE(with_twin.count(twin.seeds.back()));
  EXPECT_FALSE(with_twin.count(tilts[0]));
}

TEST(Planner, NoTiltSeedIsOfferedInsideAPassage)
{
  // in front of a passage only: with the robot in it the rest of the passage is all the rooms see, and a panel held
  // forward is already beyond the obstacle there, with more room than every pose over the base (raised gaps and R4's
  // door admitted the seeds on their last half metre)
  const auto tilts = shipped_tilt_seeds();
  ASSERT_EQ(tilts.size(), 2u);
  struct Case
  {
    const char * what;
    mpc::World world;
    Joints q;
  };
  for (const Case & k : {Case{"in the door", door_world(), pose("vertical_carry")},
                         Case{"under the sloping beam", tilted_lane_world(), pose("fold")}}) {
    auto pl = planner(tilt_config(tilts));
    const auto & out = first_cycle(pl, k.world, -0.05, k.q);
    ASSERT_TRUE(out.passage.has_value()) << k.what;
    ASSERT_LE(out.passage->s_start, 3.95 + 1e-6) << k.what << ": the robot (s 3.95) is in the passage";
    const auto names = offered(out);
    EXPECT_FALSE(names.count(tilts[0]) || names.count(tilts[1])) << k.what;
  }
}

TEST(Planner, TheTiltSeedsPassTheTiltedLanesWhereNoQualifiedPoseDoes)
{
  // what the rule compares: on each tilted lane the seed rolled its way keeps more than the MPC's margin through the
  // passage with the base on the route, the other seed, every named pose and the comfort pose less
  const auto tilts = shipped_tilt_seeds();
  ASSERT_EQ(tilts.size(), 2u);
  const mpc::Route route = straight_route(-4.0, 3.0);
  int lane = 0;
  for (const auto & world : {tilted_lane_world(), tilted_gap_world()}) {
    auto pl = planner(tilt_config(tilts));
    const auto & out = first_cycle(pl, world);
    ASSERT_TRUE(out.passage.has_value());
    medium::RouteTask task;
    task.route = &route;
    task.passage = out.passage;
    const auto room = [&](const Joints & q) { return pl.problem().passage_room(q, task, world, 0.0).value(); };
    EXPECT_GT(room(pl.seed_pose(tilts[lane])), 0.09) << lane;
    EXPECT_LT(room(pl.seed_pose(tilts[1 - lane])), 0.0) << lane;
    for (const char * name : {"carry", "fold", "fold_back", "level_extension", "vertical_carry", "vertical_carry_right"})
      EXPECT_LT(room(pose(name)), 0.05) << name << " " << lane;
    ++lane;
  }
  // at a 1.05 m door an offered pose (vertical_carry, the upright panel) has more room than either seed: none joins
  const auto world = door_world();
  auto pl = planner(tilt_config(tilts));
  const auto & out = first_cycle(pl, world);
  ASSERT_TRUE(out.passage.has_value());
  medium::RouteTask task;
  task.route = &route;
  task.passage = out.passage;
  for (const auto & name : tilts)
    EXPECT_LT(pl.problem().passage_room(pl.seed_pose(name), task, world, 0.0).value(),
              pl.problem().passage_room(pose("vertical_carry"), task, world, 0.0).value()) << name;
}

TEST(Planner, WhereNoTiltSeedIsAdmittedTheCyclesAreThoseOfAnEmptyList)
{
  // with the shipped seeds configured and none admitted (a door, no passage), every cycle's seed rows, winner and
  // passage target are those of an empty list. With the pose seeds in turn (seeds_per_cycle 1: an admitted seed
  // shifts the turn order of every later cycle) and the passage clearance on, over ten cycles driving at the door.
  const auto rows = [](const medium::PlanOutput & out) {
    std::vector<std::tuple<std::string, std::string, double, bool>> r;
    for (const auto & seed : out.seeds) r.emplace_back(seed.name, seed.homotopy, seed.merit, seed.feasible);
    return r;
  };
  const auto config = [](std::vector<std::string> tilt_seeds) {
    auto c = tilt_config(std::move(tilt_seeds));
    c.seeds_per_cycle = 1;
    c.weights.passage_clearance = 200.0;
    c.passage_clearance_m = 0.15;
    return c;
  };
  for (const auto & world : {door_world(), world_of({})}) {
    auto a = planner(config({})), b = planner(config(shipped_tilt_seeds()));
    a.set_route(straight_route(-4.0, 3.0), {3.0, 0.0, 0.0}, 1);
    b.set_route(straight_route(-4.0, 3.0), {3.0, 0.0, 0.0}, 1);
    Loop loop_a{a, state(-1.5, 0.0, 0.0, pose("carry"))}, loop_b{b, state(-1.5, 0.0, 0.0, pose("carry"))};
    for (int cycle = 0; cycle < 10; ++cycle) {
      const auto & out_a = loop_a.step(world);
      const auto & out_b = loop_b.step(world);
      ASSERT_EQ(rows(out_a), rows(out_b)) << "cycle " << cycle;
      EXPECT_EQ(out_a.passage_target, out_b.passage_target) << "cycle " << cycle;
      EXPECT_EQ(out_a.seed, out_b.seed) << "cycle " << cycle;
    }
  }
}

TEST(Planner, AnAdmittedTiltSeedSetsThePassageTargetAsEveryOfferedPoseDoes)
{
  // The passage clearance's target is the best room of the comfort pose, the planner's poses and
  // the poses offered this cycle (the edge poses count the same way). An admitted tilt seed is
  // one of them: on the tilted lane the target is its room (0.106 m) while it is admitted, and the planner's poses'
  // best (below 0.05 m) with no tilt seeds. Inside the passage no seed is admitted and the target is the empty list's.
  const auto tilts = shipped_tilt_seeds();
  ASSERT_EQ(tilts.size(), 2u);
  const auto config = [](std::vector<std::string> tilt_seeds) {
    auto c = tilt_config(std::move(tilt_seeds));
    c.weights.passage_clearance = 200.0;
    c.passage_clearance_m = 0.15;
    return c;
  };
  const mpc::Route route = straight_route(-4.0, 3.0);
  const auto world = tilted_lane_world();
  auto with = planner(config(tilts)), without = planner(config({}));
  const auto & out = first_cycle(with, world);
  const auto & out_without = first_cycle(without, world);
  ASSERT_TRUE(out.passage.has_value());
  ASSERT_TRUE(out.passage_target.has_value());
  ASSERT_TRUE(out_without.passage_target.has_value());
  medium::RouteTask task;
  task.route = &route;
  task.goal_s = route.length();
  task.s0 = out.s0;
  task.passage = out.passage;
  const double tilt_room = with.problem().passage_room(with.seed_pose(tilts[0]), task, world, 0.0).value();
  ASSERT_LT(tilt_room, 0.15) << "the fixture needs the seed's room below passage.clearance_m";
  EXPECT_DOUBLE_EQ(*out.passage_target, tilt_room);
  EXPECT_LT(*out_without.passage_target, 0.05);
  auto in_with = planner(config(tilts)), in_without = planner(config({}));
  const auto & inside = first_cycle(in_with, world, -0.05, pose("fold"));
  const auto & inside_without = first_cycle(in_without, world, -0.05, pose("fold"));
  ASSERT_TRUE(inside.passage_target.has_value());
  EXPECT_EQ(inside.passage_target, inside_without.passage_target);
}

TEST(Planner, TheShippedTiltSeedsKeepThePanelOffTheArmAndTheBase)
{
  // The medium planner's problem has no rows for the panel against the arm's links (the MPC has them:
  // wholebody_mpc.yaml collision.self_links), so a seed retuned into the arm would pass every other test here. The
  // medium planner's own best rolled posture has the panel 0.006 m inside the upper arm; the shipped seeds keep at
  // least 0.05 m.
  mpc::CollisionConfig with_self;
  with_self.self_links = {"forearm_link", "shoulder_pan_link", "upper_arm_link", "wrist_1_link"};
  const mpc::CollisionModel guarded(primitives(), with_self);
  const auto tilts = shipped_tilt_seeds();
  ASSERT_EQ(tilts.size(), 2u);
  auto pl = planner(tilt_config(tilts));
  for (const auto & name : tilts) {
    const mpc::State x = state(0.0, 0.0, 0.0, pl.seed_pose(name));
    const auto self = guarded.nearest_self(x);
    ASSERT_TRUE(self.has_value()) << name;
    EXPECT_GT(self->distance, 0.05) << name << " " << self->link;
    EXPECT_GT(guarded.panel_base_distance(x), 0.05) << name;
    EXPECT_GT(guarded.floor_distance(x), 0.05) << name;
  }
}

TEST(Planner, ATiltSeedOnAnUnplannedJointIsRefused)
{
  // the four-joint mask does not move wrist_1: a tilt seed rolling the forearm is refused when the planner is built,
  // as a seed of that form is; so is a tilt seed of an unknown pose
  auto four = tilt_config({"level_extension+wrist_1_joint:0.5"});
  four.arm_joints = {"shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint", "wrist_2_joint"};
  EXPECT_THROW(planner(four), std::invalid_argument);
  EXPECT_THROW(planner(tilt_config({"nosuch+wrist_1_joint:0.5"})), std::invalid_argument);
  EXPECT_THROW(planner(tilt_config({"level_extension+wrist_1_joint"})), std::invalid_argument);
  EXPECT_NO_THROW(planner(tilt_config({"level_extension+wrist_1_joint:0.5"})));
  four.tilt_seeds = {};
  EXPECT_NO_THROW(planner(four));
}

TEST(Planner, TheShippedTiltSeedsHoldWithinTheStaticTorqueLimits)
{
  const auto shipped = medium::load_medium_config(share() + "/config/medium.yaml");
  ASSERT_EQ(shipped.tilt_seeds.size(), 2u);
  auto pl = planner(tilt_config(shipped.tilt_seeds));
  for (const auto & name : shipped.tilt_seeds) {
    const auto tau = statics()->torque(pl.seed_pose(name));
    for (int j = 0; j < 6; ++j) EXPECT_LE(std::abs(tau(j)), shipped.torque_limits_nm(j)) << name << " joint " << j;
  }
}
