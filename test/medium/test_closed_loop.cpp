// The closed loop on the kinematic plant: the MPC at 50 Hz following the medium planner, on scripted courses.
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include "medium_support.hpp"
#include "wholebody/medium/closed_loop.hpp"
#include "wholebody/mpc/references.hpp"
#include "wholebody/mpc/build_controller.hpp"
#include "wholebody/known_map.hpp"

namespace
{
using namespace medium_test;

wb::Box wall(double x0, double x1, double y0, double y1, double z0 = 0.0, double z1 = 2.0)
{
  return {"wall", Eigen::Vector3d(0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)),
          Eigen::Vector3d(x1 - x0, y1 - y0, z1 - z0), 0.0};
}

struct Rig
{
  // The MPC's reading paired with the medium planner's samples: the trajectory index with time samples
  // (the shipped medium.yaml), the arc index without them (MediumConfig's defaults).
  explicit Rig(medium::MediumConfig config = {}) : medium_config(std::move(config))
  {
    mpc_config.medium_speed_index =
      medium_config.sample_dt > 0.0 ? mpc::MediumSpeedIndex::Trajectory : mpc::MediumSpeedIndex::Arc;
    make_planner();
  }

  mpc::MpcConfig mpc_config = mpc::load_mpc_config(share() + "/config/wholebody_mpc.yaml");
  std::unique_ptr<mpc::Controller> mpc =
    mpc::build_controller(mpc_config, limits(), medium_test::urdf(), payload(), 50.0, false);
  mpc::PostureTargets posture =
    mpc::posture_targets(payload(), mpc_config.comfort_pose, mpc_config.posture_mode, mpc_config.tight_poses);
  medium::MediumConfig medium_config;
  std::unique_ptr<medium::MediumPlanner> medium;

  void make_planner()
  {
    std::map<std::string, Joints> poses;
    for (const auto & item : payload().at("poses_rad").items()) poses[item.key()] = pose(item.key());
    medium = std::make_unique<medium::MediumPlanner>(
      problem(medium_config),
      medium::make_dense_solver(medium_config.qp_backend, medium::DenseQpOptions{medium_config.qp_tolerance}), poses,
      primitives().back().dims);
  }

  medium::ClosedLoopResult run(const mpc::Route & route, const wb::XYYaw & goal, const mpc::State & start,
                            const mpc::World & world, double timeout_s, double latency_s = 0.14,
                            double route_update_period_s = 0.0)
  {
    // deterministic: no cap and a fixed plan latency (the cap), whatever the host's load
    medium->set_solve_cap_s(10.0);
    medium::ClosedLoopOptions o;
    o.timeout_s = timeout_s;
    o.fixed_latency_s = latency_s;
    o.route_update_period_s = route_update_period_s;
    return medium::run_closed_loop(*mpc, *medium, mpc_config, posture, route, goal, start, world, primitives(), o);
  }
};

void expect_clean(const medium::ClosedLoopResult & r)
{
  EXPECT_TRUE(r.reached) << "ended " << r.end_status << " after " << r.time_s << " s at (" << r.final_state(0) << ", "
                         << r.final_state(1) << ", " << r.final_state(2) << ")";
  EXPECT_EQ(r.executed_slack_plans, 0) << "largest executed slack " << r.max_executed_slack_m;
  EXPECT_GE(r.min_clearance_m, 0.045);
  EXPECT_GT(r.following_cycles, 0.9 * r.mpc_cycles) << "fallbacks: " << r.fallback_summary();
  EXPECT_EQ(r.homotopy_switches_after_first, 0);
}
}  // namespace

TEST(ClosedLoop, AngledDoorReachesGoal)
{
  // The planner's angled 1.05 m door (Planner.AngledDoorEntersAligned): the route turns north 0.2 m ahead; carry is
  // wider than the door. The MPC follows the medium plan through it to the goal, margins kept.
  Rig rig;
  const mpc::Route route({Eigen::Vector2d(2.8, 0.0), Eigen::Vector2d(3.0, 0.0), Eigen::Vector2d(3.0, 5.0)});
  const auto r = rig.run(route, {3.0, 5.0, M_PI / 2}, state(2.8, 0.0, 0.0, pose("carry")),
                         world_of({wall(0.5, 2.475, 1.1, 1.3), wall(3.525, 5.5, 1.1, 1.3)}), 90.0);
  expect_clean(r);
}

TEST(ClosedLoop, SameGoalReplansKeepTheMediumPlan)
{
  // A route planner that replans the same goal about every 2.5 s (as near store S's door), and the MPC announces each
  // replan as a new route_id: until a plan for the new route arrived the MPC fell back to its route references with
  // stale posture state, at the angled door too. The published plan now carries on under the new route_id at once, so
  // the MPC falls back at most the one cycle the carried plan takes to arrive.
  Rig rig;
  const mpc::Route route({Eigen::Vector2d(2.8, 0.0), Eigen::Vector2d(3.0, 0.0), Eigen::Vector2d(3.0, 5.0)});
  const auto r = rig.run(route, {3.0, 5.0, M_PI / 2}, state(2.8, 0.0, 0.0, pose("carry")),
                         world_of({wall(0.5, 2.475, 1.1, 1.3), wall(3.525, 5.5, 1.1, 1.3)}), 90.0, 0.14, 1.0);
  expect_clean(r);
  ASSERT_GT(r.route_updates, 5);
  const auto it = r.fallbacks.find("route_id");
  EXPECT_LE(it == r.fallbacks.end() ? 0 : it->second, r.route_updates) << "fallbacks: " << r.fallback_summary();
}

TEST(ClosedLoop, FullHierarchyExecutesAStationaryHeadingGoal)
{
  Rig rig;
  const auto route = mpc::Route::stationary(Eigen::Vector2d(0.0, 0.0), M_PI / 2);
  const auto r = rig.run(route, {0.0, 0.0, M_PI / 2}, state(0.0, 0.0, 0.0, pose("carry")),
                         world_of({}), 12.0);
  EXPECT_TRUE(r.reached) << r.end_status;
  EXPECT_LT(r.final_state.head<2>().norm(), mpc::kGoalXyM);
  EXPECT_LT(std::abs(std::remainder(r.final_state(2) - M_PI / 2, 2.0 * M_PI)), mpc::kGoalYawRad);
  EXPECT_GT(r.medium_cycles, 0);
  EXPECT_GT(r.following_cycles, 0) << r.fallback_summary();
  EXPECT_EQ(r.executed_slack_plans, 0);
}

TEST(ClosedLoop, StationaryHeadingGoalCrossesYawWrap)
{
  Rig rig;
  const auto route = mpc::Route::stationary(Eigen::Vector2d(0.0, 0.0), -2.85);
  const auto r = rig.run(route, {0.0, 0.0, -2.85}, state(0.0, 0.0, 2.85, pose("carry")),
                         world_of({}), 10.0);
  EXPECT_TRUE(r.reached) << r.end_status;
  EXPECT_LT(r.final_state.head<2>().norm(), mpc::kGoalXyM);
  EXPECT_LT(std::abs(std::remainder(r.final_state(2) + 2.85, 2.0 * M_PI)), mpc::kGoalYawRad);
  EXPECT_GT(r.following_cycles, 0) << r.fallback_summary();
  EXPECT_EQ(r.executed_slack_plans, 0);
}

TEST(ClosedLoop, StationaryRotationBlockedByMarginsDoesNotExecuteThroughWalls)
{
  Rig rig;
  const auto route = mpc::Route::stationary(Eigen::Vector2d(0.0, 0.0), M_PI / 2);
  // The base fits initially, but the sideways pose cannot fit between both y walls with the
  // configured base margin. Low walls avoid conflating the case with arm/payload collision.
  const auto world = world_of({wall(-0.62, -0.58, -1.0, 1.0, 0.05, 0.4),
    wall(0.58, 0.62, -1.0, 1.0, 0.05, 0.4), wall(-1.0, 1.0, -0.54, -0.50, 0.05, 0.4),
    wall(-1.0, 1.0, 0.50, 0.54, 0.05, 0.4)});
  const auto r = rig.run(route, {0.0, 0.0, M_PI / 2}, state(0.0, 0.0, 0.0, pose("carry")), world, 6.0);
  EXPECT_FALSE(r.reached);
  EXPECT_GE(r.min_clearance_m, 0.045);
}

// ---- the medium planner's seeds side by side ----
namespace
{
// What a published plan is, for comparing runs: everything but timings and the round trace
struct PlanRecord
{
  std::string seed, status;
  double cost = 0.0;
  bool capped = false;
  std::vector<std::array<double, 10>> display;
  std::vector<std::array<double, 12>> samples;  // s, x, y, yaw, speed, t, q (display is empty when stale)
  std::vector<std::tuple<std::string, int, double, bool>> seeds;  // name, iterations, merit, merged
  bool operator==(const PlanRecord & o) const
  {
    return seed == o.seed && status == o.status && cost == o.cost && capped == o.capped && display == o.display &&
           samples == o.samples && seeds == o.seeds;
  }
};

struct RecordedRun
{
  medium::ClosedLoopResult result;
  std::vector<PlanRecord> plans;
  std::vector<std::vector<std::vector<int>>> lanes;  // per plan: round_lanes
  int multi_seed_cycles = 0, swapped_slot0 = 0, two_round_cycles = 0;
};

enum class Scene { AngledDoor, LowBeam, DoorB };

// The angled door or the low beam run with `parallel` workers, an iteration budget (0: none), the cap lifted, the plan
// latency fixed (deterministic)
RecordedRun recorded(Scene scene, int parallel, int budget)
{
  // door B: the shipped medium.yaml (passage commitment, the blocked incumbent) on the site scene
  medium::MediumConfig c = scene == Scene::DoorB
                          ? medium::load_medium_config(share() + "/config/medium.yaml")
                          : medium::MediumConfig{};
  c.parallel_seeds = parallel;
  Rig rig(c);
  if (scene == Scene::DoorB) {
    rig.mpc_config.medium_stale_s = 1.0 / rig.medium_config.rate_hz + rig.medium_config.solve_cap_s + 0.16;
    rig.mpc = mpc::build_controller(rig.mpc_config, limits(), medium_test::urdf(), payload(), 50.0, false);
  }
  if (budget > 0) rig.medium->set_iteration_budget(budget);
  rig.medium->set_solve_cap_s(10.0);
  RecordedRun out;
  medium::ClosedLoopOptions o;
  o.timeout_s = scene == Scene::DoorB ? 150.0 : 90.0;
  o.fixed_latency_s = scene == Scene::DoorB ? rig.medium_config.solve_cap_s : 0.14;
  o.on_plan = [&](double, const mpc::State &, const medium::PlanOutput & p) {
    PlanRecord r{p.seed, p.status, p.cost, p.capped, p.display, {}, {}};
    for (const auto & x : p.samples)
      r.samples.push_back({x.s, x.x, x.y, x.yaw, x.speed, x.t, x.q(0), x.q(1), x.q(2), x.q(3), x.q(4), x.q(5)});
    for (const auto & s : p.seeds) r.seeds.emplace_back(s.name, s.iterations, s.merit, s.merged);
    out.plans.push_back(std::move(r));
    out.lanes.push_back(p.round_lanes);
    out.multi_seed_cycles += p.seeds.size() > 2;
    out.two_round_cycles += p.round_lanes.size() == 2;
    out.swapped_slot0 += !p.seeds.empty() && p.seeds[0].name != "previous" && p.seeds[0].name != "hold";
  };
  if (scene == Scene::AngledDoor) {
    const mpc::Route route({Eigen::Vector2d(2.8, 0.0), Eigen::Vector2d(3.0, 0.0), Eigen::Vector2d(3.0, 5.0)});
    out.result = medium::run_closed_loop(*rig.mpc, *rig.medium, rig.mpc_config, rig.posture, route, {3.0, 5.0, M_PI / 2},
                                      state(2.8, 0.0, 0.0, pose("carry")),
                                      world_of({wall(0.5, 2.475, 1.1, 1.3), wall(3.525, 5.5, 1.1, 1.3)}), primitives(), o);
  } else if (scene == Scene::DoorB) {
    const auto site_boxes = wb::load_boxes(std::string(MPC_TEST_DATA) + "/site_v2.boxes.yaml");  // v2_door_105_nav adds none
    mpc::World world;
    world.set_static(site_boxes);
    const mpc::Route route({{12.000, 0.000}, {12.053, 0.003}, {12.106, 0.011}, {12.158, 0.026}, {13.550, 0.700},
                            {14.899, 1.375}, {15.140, 1.504}, {15.228, 1.560}, {15.309, 1.623}, {16.021, 2.326},
                            {16.088, 2.403}, {16.119, 2.442}, {16.146, 2.483}, {16.171, 2.525}, {16.191, 2.568},
                            {16.208, 2.613}, {16.222, 2.659}, {16.232, 2.706}, {16.239, 2.754}, {16.250, 4.300},
                            {16.250, 5.800}, {16.256, 7.346}, {16.269, 8.854}, {16.275, 9.500}});
    out.result = medium::run_closed_loop(*rig.mpc, *rig.medium, rig.mpc_config, rig.posture, route, {16.275, 9.5, M_PI / 2},
                                      state(12.0, 0.0, 0.0, pose("carry")), world, primitives(), o);
  } else {
    out.result = medium::run_closed_loop(*rig.mpc, *rig.medium, rig.mpc_config, rig.posture, straight_route(0.0, 6.0),
                                      {6.0, 0.0, 0.0}, state(0.0, 0.0, 0.0, pose("carry")),
                                      world_of({wall(2.4, 2.6, -2.0, 2.0, 1.23, 1.43)}), primitives(), o);
  }
  return out;
}

void expect_same_run(const RecordedRun & a, const RecordedRun & b, const std::string & what)
{
  EXPECT_EQ(a.result.time_s, b.result.time_s) << what;
  EXPECT_EQ(a.result.reached, b.result.reached) << what;
  EXPECT_EQ(a.result.mpc_cycles, b.result.mpc_cycles) << what;
  EXPECT_TRUE(a.result.final_state == b.result.final_state) << what;
  ASSERT_EQ(a.plans.size(), b.plans.size()) << what;
  for (size_t i = 0; i < a.plans.size(); ++i) EXPECT_TRUE(a.plans[i] == b.plans[i]) << what << ": plan " << i;
}
}  // namespace

TEST(ClosedLoop, ParallelSeedsMakeTheSamePlansAsSerialWithoutABudget)
{
  for (const Scene scene : {Scene::AngledDoor, Scene::LowBeam}) {
    const std::string what = scene == Scene::AngledDoor ? "angled door" : "low beam";
    const RecordedRun serial = recorded(scene, 1, 0), parallel = recorded(scene, 4, 0);
    expect_same_run(serial, parallel, what);
    EXPECT_GT(parallel.multi_seed_cycles, 0) << what << ": no cycle solved more than two seeds";
    EXPECT_GT(parallel.two_round_cycles, 0) << what << ": no escalation (round 2 untested)";
    for (size_t i = 0; i < parallel.lanes.size(); ++i) {
      EXPECT_FALSE(parallel.lanes[i].empty()) << what << ": plan " << i << " has no round trace";
      EXPECT_TRUE(serial.lanes[i].empty()) << what << ": the serial loop traces no rounds";
    }
    std::printf("%s: %d cycles with more than two seeds, %d with two rounds, %d with another seed in slot 0\n",
                what.c_str(), parallel.multi_seed_cycles, parallel.two_round_cycles, parallel.swapped_slot0);
  }
}

TEST(ClosedLoop, FourWorkersAtBudget30EqualSerialAtBudget120)
{
  // with 4 workers a budget of 30 cuts no seed, so the plans equal the serial loop's, whose budget of 120 is never
  // reached
  const RecordedRun serial = recorded(Scene::AngledDoor, 1, 120), parallel = recorded(Scene::AngledDoor, 4, 30);
  expect_same_run(serial, parallel, "angled door");
  int full_lane = 0;
  for (size_t i = 0; i < parallel.plans.size(); ++i) {
    EXPECT_FALSE(parallel.plans[i].capped) << "plan " << i;
    ASSERT_FALSE(parallel.lanes[i].empty()) << "plan " << i;
    // A lane that ends at exactly 30 (a full multi-start's two seeds, or round 1 then round 2)
    const auto & rounds = parallel.lanes[i];
    const int first = *std::max_element(rounds[0].begin(), rounds[0].end());
    for (const int spent : rounds[0]) full_lane += spent == 30;
    if (rounds.size() == 2)
      for (const int spent : rounds[1]) full_lane += first + spent == 30;
  }
  EXPECT_GT(full_lane, 0) << "no lane reached the budget exactly: the case is not shown to leave capped unset";
}

TEST(ClosedLoop, ShippedConfigDoorBFourWorkersAt30EqualSerialAt120)
{
  // The shipped medium.yaml (passage commitment and its blocked incumbent) at door B
  const RecordedRun serial = recorded(Scene::DoorB, 1, 120), parallel = recorded(Scene::DoorB, 4, 30);
  expect_same_run(serial, parallel, "door B");
  EXPECT_GT(parallel.two_round_cycles, 0) << "no escalation at door B";
  EXPECT_GT(parallel.swapped_slot0, 0) << "no seed merged into the incumbent's slot";
  for (const auto & plan : parallel.plans) EXPECT_FALSE(plan.capped);
  std::printf("door B: %zu plans, %d with two rounds, %d with another seed in slot 0\n", parallel.plans.size(),
              parallel.two_round_cycles, parallel.swapped_slot0);
}

TEST(ClosedLoop, TwoWorkersCutTheEscalationsSecondRoundAndSayCapped)
{
  // below the equivalence floor: a full multi-start or an escalation puts a third seed into a lane of 30 iterations;
  // the cut seed is dropped and the cycle says capped; the run goes on
  const RecordedRun r = recorded(Scene::AngledDoor, 2, 30);
  int capped = 0, capped_two_rounds = 0;
  for (size_t i = 0; i < r.plans.size(); ++i) {
    capped += r.plans[i].capped;
    ASSERT_FALSE(r.lanes[i].empty()) << "plan " << i;
    const auto & rounds = r.lanes[i];
    for (const auto & round : rounds)
      for (const int spent : round) EXPECT_LE(spent, 30) << "plan " << i;
    if (rounds.size() == 2) {
      // Round 2 starts every lane where round 1's longest lane ended
      const int first = *std::max_element(rounds[0].begin(), rounds[0].end());
      for (const int spent : rounds[1]) EXPECT_LE(first + spent, 30) << "plan " << i;
      capped_two_rounds += r.plans[i].capped;
    }
  }
  EXPECT_GT(capped, 0);
  EXPECT_GT(capped_two_rounds, 0) << "no escalation cut short: round 2's lanes untested";
  EXPECT_GT(r.plans.size(), 10u);
}

TEST(ClosedLoop, LowBeamReachesGoal)
{
  // A 1.23 m beam across a straight route (carry's panel top 1.32 m): the plan lowers the panel under it within the
  // torque limits; the MPC follows to the goal.
  Rig rig;
  const mpc::Route route = straight_route(0.0, 6.0);
  const auto r = rig.run(route, {6.0, 0.0, 0.0}, state(0.0, 0.0, 0.0, pose("carry")),
                         world_of({wall(2.4, 2.6, -2.0, 2.0, 1.23, 1.43)}), 90.0);
  expect_clean(r);
  EXPECT_LE(r.max_torque_ratio, 1.0 + 1e-3);
}

TEST(ClosedLoop, SideTrackerCountsFlipsThroughSidelessLabels)
{
  // The planner's homotopy_switched compares a plan with the last one only, so right -> lowered -> left
  // was no switch; the tracker keeps the last plan that had a side.
  medium::SideTracker sides;
  for (const char * h : {"comfort", "right", "right+lowered", "lowered", "comfort", "left", "left", "right"})
    sides.observe(h);
  EXPECT_EQ(sides.first, "right");
  EXPECT_EQ(sides.switches, 2);  // right -> (lowered, comfort) -> left, left -> right
  EXPECT_EQ(sides.sequence, (std::vector<std::string>{"right", "left", "right"}));
}

TEST(ClosedLoop, DoorBWithTheBudgetOfASlowHost)
{
  // v2_door_105_nav on the test bed's site and a recorded route, with the shipped
  // medium.yaml (the 2.5 Hz profile), the cycles cut at 30 SCP iterations (a slow host's compute)
  // and the plans' latency at the cap, the MPC's plan-age limit as the planner derives it: the same on any host. With
  // 5 Hz on such a host the robot stopped in front of door B (or in it).
  Rig rig(medium::load_medium_config(share() + "/config/medium.yaml"));
  rig.mpc_config.medium_stale_s = 1.0 / rig.medium_config.rate_hz + rig.medium_config.solve_cap_s + 0.16;
  rig.mpc = mpc::build_controller(rig.mpc_config, limits(), medium_test::urdf(), payload(), 50.0, false);
  const auto scene_boxes = wb::load_boxes(std::string(MPC_TEST_DATA) + "/site_v2.boxes.yaml");  // v2_door_105_nav adds none
  mpc::World world;
  world.set_static(scene_boxes);
  const mpc::Route route({{12.000, 0.000}, {12.053, 0.003}, {12.106, 0.011}, {12.158, 0.026}, {13.550, 0.700},
                          {14.899, 1.375}, {15.140, 1.504}, {15.228, 1.560}, {15.309, 1.623}, {16.021, 2.326},
                          {16.088, 2.403}, {16.119, 2.442}, {16.146, 2.483}, {16.171, 2.525}, {16.191, 2.568},
                          {16.208, 2.613}, {16.222, 2.659}, {16.232, 2.706}, {16.239, 2.754}, {16.250, 4.300},
                          {16.250, 5.800}, {16.256, 7.346}, {16.269, 8.854}, {16.275, 9.500}});
  rig.medium->set_iteration_budget(30);
  const auto r = rig.run(route, {16.275, 9.5, M_PI / 2}, state(12.0, 0.0, 0.0, pose("carry")), world, 150.0,
                         rig.medium_config.solve_cap_s);
  expect_clean(r);
}


TEST(ClosedLoop, StepperMatchesTheLoop)
{
  // The loop one MPC cycle at a time (as a simulator drives it): the same run,
  // bit for bit, as run_closed_loop
  const mpc::Route route({Eigen::Vector2d(2.8, 0.0), Eigen::Vector2d(3.0, 0.0), Eigen::Vector2d(3.0, 5.0)});
  const wb::XYYaw goal{3.0, 5.0, M_PI / 2};
  const mpc::State start = state(2.8, 0.0, 0.0, pose("carry"));
  const mpc::World world = world_of({wall(0.5, 2.475, 1.1, 1.3), wall(3.525, 5.5, 1.1, 1.3)});
  Rig a;
  const auto whole = a.run(route, goal, start, world, 90.0);
  Rig b;
  b.medium->set_solve_cap_s(10.0);
  medium::ClosedLoopOptions o;
  o.timeout_s = 90.0;
  o.fixed_latency_s = 0.14;
  mpc::KinematicClosedLoop plant(start, b.medium->problem().limits().breakaway);
  medium::ClosedLoopStepper stepper(*b.mpc, *b.medium, b.mpc_config, b.posture, route, goal, plant, world, primitives(), o);
  int cycles = 0;
  while (stepper.step()) {
    ++cycles;
    EXPECT_FALSE(stepper.done());
  }
  EXPECT_TRUE(stepper.done());
  EXPECT_FALSE(stepper.step());  // ended: no more cycles
  const auto & r = stepper.result();
  EXPECT_EQ(r.reached, whole.reached);
  EXPECT_EQ(r.end_status, whole.end_status);
  EXPECT_EQ(r.time_s, whole.time_s);
  EXPECT_EQ(r.mpc_cycles, whole.mpc_cycles);
  EXPECT_EQ(r.following_cycles, whole.following_cycles);
  EXPECT_EQ(r.final_state, whole.final_state);
  EXPECT_EQ(r.min_clearance_m, whole.min_clearance_m);
  EXPECT_EQ(cycles + 1, whole.mpc_cycles);  // the last cycle ends the run
}

TEST(ClosedLoop, StepperReportsTheCommandThePlantReceived)
{
  // last_command() is the command handed to the plant in the cycle just stepped (zero before
  // the first): the control the MPC requested, whatever the plant then makes of it
  struct Recording : mpc::KinematicClosedLoop
  {
    using mpc::KinematicClosedLoop::KinematicClosedLoop;
    std::vector<mpc::Control> received;
    void step(const mpc::Control & command, const mpc::CycleOutput & cycle, double t, double dt) override
    {
      received.push_back(command);
      mpc::KinematicClosedLoop::step(command, cycle, t, dt);
    }
  };
  const mpc::Route route({Eigen::Vector2d(2.8, 0.0), Eigen::Vector2d(3.0, 0.0), Eigen::Vector2d(3.0, 5.0)});
  const mpc::State start = state(2.8, 0.0, 0.0, pose("carry"));
  const mpc::World world = world_of({wall(0.5, 2.475, 1.1, 1.3), wall(3.525, 5.5, 1.1, 1.3)});
  Rig rig;
  rig.medium->set_solve_cap_s(10.0);
  medium::ClosedLoopOptions o;
  o.timeout_s = 90.0;
  o.fixed_latency_s = 0.14;
  Recording plant(start, rig.medium->problem().limits().breakaway);
  medium::ClosedLoopStepper stepper(*rig.mpc, *rig.medium, rig.mpc_config, rig.posture, route, {3.0, 5.0, M_PI / 2}, plant, world,
                                 primitives(), o);
  EXPECT_EQ(stepper.last_command(), mpc::Control::Zero());
  int moving = 0;
  for (int k = 0; k < 100 && stepper.step(); ++k) {
    ASSERT_EQ(plant.received.size(), static_cast<size_t>(k + 1));
    EXPECT_EQ(stepper.last_command(), plant.received.back()) << "cycle " << k;
    moving += plant.received.back().head<2>().norm() > 0.01;
  }
  EXPECT_GT(moving, 10);
}

// ---- the reserved boxes reach the medium planner's planning world only ----
namespace
{
mpc::ObstacleBox reserved_box(const std::string & name, double x0, double x1, double y0, double y1)
{
  mpc::ObstacleBox b{name, Eigen::Isometry3d::Identity(), Eigen::Vector3d(x1 - x0, y1 - y0, 1.8)};
  b.pose.translation() = Eigen::Vector3d(0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.9);
  return b;
}
}  // namespace

TEST(ClosedLoop, MediumPlannerKeepsOutOfAReservedBoxTheMpcDoesNotKnow)
{
  // a standing worker's box across the route, given to the medium planner alone: the robot holds short of it (the
  // medium planner's plans stop there and the MPC follows them), though the MPC's world is empty. Without the inputs it
  // drives through. Mutant: the plan made in the stepper's own world
  const mpc::Route route = straight_route(0.0, 8.0);
  const mpc::State start = state(0.0, 0.0, 0.0, pose("carry"));
  Rig rig(medium::load_medium_config(share() + "/config/medium.yaml"));  // the shipped pairing: plans read by time
  rig.medium->set_solve_cap_s(10.0);
  medium::ClosedLoopOptions o;
  o.timeout_s = 120.0;
  o.fixed_latency_s = 0.14;
  mpc::KinematicClosedLoop plant(start, rig.medium->problem().limits().breakaway);
  medium::ClosedLoopStepper stepper(*rig.mpc, *rig.medium, rig.mpc_config, rig.posture, route, {8.0, 0.0, 0.0}, plant, mpc::World{},
                                 primitives(), o);
  medium::WorkerPlanInputs inputs;
  inputs.reserved = {reserved_box("reserve/w/stop", 3.0, 4.2, -4.0, 4.0)};  // no way round within the medium planner's reach
  inputs.grown_m = 0.35;
  stepper.set_worker_inputs(inputs);
  for (int k = 0; k < 1500 && stepper.step(); ++k) {  // 30 s
  }
  EXPECT_GT(plant.state()(0), 1.5);   // it drove up to the box
  EXPECT_LT(plant.state()(0), 2.55);  // and held with its front (0.45 m) short of x 3.0
  // it does not creep on while it waits (a box shrunk to wherever the robot is, every cycle,
  // let it gain millimetres each plan)
  const double x_waiting = plant.state()(0);
  for (int k = 0; k < 3000 && stepper.step(); ++k) {  // 60 s more
  }
  EXPECT_LT(plant.state()(0) - x_waiting, 0.15);  // it may close the last centimetres to the medium planner's margin, no more
  // ... and it stands at the medium planner's margin of the box (0.12 m for the base), within 3 cm (the stepper holds 2
  // cm before the plan's end, and the base brakes from a crawl)
  EXPECT_LE(rig.medium->problem().margin_violation(plant.state(), inputs.reserved.front(), stepper.time()), 0.03);
  EXPECT_TRUE(stepper.world().movers_at(0.0, stepper.time()).empty());  // the MPC's world never had it
  stepper.set_worker_inputs(std::nullopt);  // the worker left
  for (int k = 0; k < 1000 && stepper.step(); ++k) {
  }
  EXPECT_GT(plant.state()(0), 5.0);
}

TEST(ClosedLoop, ReservationTheRobotIsInIsDroppedAndThePlanStops)
{
  // A walking worker's strip appears over the driving robot (too late to stop short): no plan turns
  // infeasible because of it, and the robot stops as soon as it can and stays; when the strip is gone it drives on.
  // Mutants: the strip kept in the medium planner's world (every plan infeasible); no hold (the MPC follows the medium
  // planner's plans on through the worker's path)
  const mpc::Route route = straight_route(0.0, 8.0);
  const mpc::State start = state(0.0, 0.0, 0.0, pose("carry"));
  Rig rig(medium::load_medium_config(share() + "/config/medium.yaml"));  // the shipped pairing: plans read by time
  rig.medium->set_solve_cap_s(10.0);
  medium::ClosedLoopOptions o;
  o.timeout_s = 120.0;
  o.fixed_latency_s = 0.14;
  mpc::KinematicClosedLoop plant(start, rig.medium->problem().limits().breakaway);
  medium::ClosedLoopStepper stepper(*rig.mpc, *rig.medium, rig.mpc_config, rig.posture, route, {8.0, 0.0, 0.0}, plant, mpc::World{},
                                 primitives(), o);
  for (int k = 0; k < 200; ++k) ASSERT_TRUE(stepper.step());  // 4 s: driving
  const double x_told = plant.state()(0);
  ASSERT_GT(x_told, 0.5);
  const long infeasible_before = stepper.result().medium_infeasible;
  medium::WorkerPlanInputs inputs;
  inputs.reserved = {reserved_box("reserve/w/ahead", x_told - 0.6, x_told + 0.6, -3.0, 3.0)};
  inputs.grown_m = 0.35;
  stepper.set_worker_inputs(inputs);
  for (int k = 0; k < 250; ++k) ASSERT_TRUE(stepper.step());  // 5 s
  const double x_stopped = plant.state()(0);
  EXPECT_LT(x_stopped - x_told, 0.3);  // braked at the envelope's limits
  EXPECT_EQ(stepper.result().medium_infeasible, infeasible_before);
  EXPECT_GT(stepper.worker_hold_cycles(), 200);
  EXPECT_EQ(stepper.last_command().head<2>().norm(), 0.0);
  for (int k = 0; k < 100; ++k) ASSERT_TRUE(stepper.step());  // 2 s more: it stays
  EXPECT_NEAR(plant.state()(0), x_stopped, 0.02);
  stepper.set_worker_inputs(std::nullopt);
  for (int k = 0; k < 400 && stepper.step(); ++k) {
  }
  EXPECT_GT(plant.state()(0), x_stopped + 0.5);
}

TEST(ClosedLoop, DeepInAWorkersClearanceOnlyComingCloserIsRefused)
{
  // a worker stopped 0.1 m in front of the robot (deep inside its clearance): the robot does
  // not come closer. The same worker level with its side, or behind it: the robot drives on, since one robot
  // length straight on takes it away from the worker. Mutant: every command refused while deep (held for good beside
  // a standing worker, and no re-route could release it)
  const mpc::Route route = straight_route(0.0, 8.0);
  const mpc::State start = state(0.0, 0.0, 0.0, pose("carry"));
  const auto drive = [&](const mpc::ObstacleBox & box, int cycles) {
    Rig rig(medium::load_medium_config(share() + "/config/medium.yaml"));
    rig.medium->set_solve_cap_s(10.0);
    medium::ClosedLoopOptions o;
    o.timeout_s = 120.0;
    o.fixed_latency_s = 0.14;
    mpc::KinematicClosedLoop plant(start, rig.medium->problem().limits().breakaway);
    medium::ClosedLoopStepper stepper(*rig.mpc, *rig.medium, rig.mpc_config, rig.posture, route, {8.0, 0.0, 0.0}, plant, mpc::World{},
                                   primitives(), o);
    EXPECT_GT(rig.medium->problem().margin_violation(start, box, 0.0), 0.05) << box.name;  // deep from the start
    medium::WorkerPlanInputs inputs;
    inputs.reserved = {box};
    inputs.grown_m = 0.35;
    stepper.set_worker_inputs(inputs);
    for (int k = 0; k < cycles && stepper.step(); ++k) {
    }
    return plant.state()(0);
  };
  EXPECT_LT(drive(reserved_box("reserve/front/stop", 0.48, 1.68, -0.6, 0.6), 500), 0.05);   // in front: it stays
  // a worker who walked across and stopped beside the robot's front, the whole robot still
  // to slide past it at arm's length. Sliding along does not come closer, but it is passing a worker who stopped for
  // the robot: refused. Mutant: only commands that come closer refused (in closed loop some runs then touched the
  // worker)
  EXPECT_LT(drive(reserved_box("reserve/front_side/stop", 0.2, 1.4, 0.56, 1.76), 500), 0.05);
  // a worker 0.1 m beside the panel (its clearance 0.25 m into the panel's side), its centre
  // 0.2 m ahead of the robot's: a robot length straight on is less deep at its end (the overlap left along the track
  // is then the smaller one), but the robot has slid past the worker at arm's length by then: refused. Mutant:
  // "less deep at the end" as leaving
  EXPECT_LT(drive(reserved_box("reserve/half_ahead/stop", -0.4, 0.8, 0.35, 1.55), 500), 0.05);
  EXPECT_GT(drive(reserved_box("reserve/beside/stop", -0.59, 0.61, 0.56, 1.76), 600), 1.0);  // level with its side
  EXPECT_GT(drive(reserved_box("reserve/behind/stop", -1.68, -0.48, -0.6, 0.6), 600), 1.0);  // behind it
}

TEST(ClosedLoop, DeepInAWorkersClearanceOnlyATurnThatComesNoCloserPasses)
{
  // the "comes closer" rule on its own (a turn on the spot is no driving forward). A worker stopped
  // at the robot's front left corner: the panel's corner is 0.12 m inside its clearance from the front and 0.15 m from
  // the side. A turn to the right pushes that corner forward, deeper in: refused, the robot keeps its heading. A turn
  // to the left pulls it back out: it passes, for as long as no other part of the robot comes closer (how a re-route
  // away from a worker can start). A worker straight in front is met by a front corner in a turn either way: both
  // refused. Mutant: no "closer" check (every turn goes through)
  const mpc::State start = state(0.0, 0.0, 0.0, pose("carry"));
  const auto turn = [&](const mpc::ObstacleBox & box, double goal_yaw) {
    Rig rig(medium::load_medium_config(share() + "/config/medium.yaml"));
    rig.medium->set_solve_cap_s(10.0);
    medium::ClosedLoopOptions o;
    o.timeout_s = 60.0;
    o.fixed_latency_s = 0.14;
    mpc::KinematicClosedLoop plant(start, rig.medium->problem().limits().breakaway);
    medium::ClosedLoopStepper stepper(*rig.mpc, *rig.medium, rig.mpc_config, rig.posture, mpc::Route::stationary(Eigen::Vector2d(0.0, 0.0), goal_yaw),
                                   {0.0, 0.0, goal_yaw}, plant, mpc::World{}, primitives(), o);
    EXPECT_GT(rig.medium->problem().margin_violation(start, box, 0.0), medium::kDeepToleranceM) << box.name;
    medium::WorkerPlanInputs inputs;
    inputs.reserved = {box};
    inputs.grown_m = 0.35;
    stepper.set_worker_inputs(inputs);
    for (int k = 0; k < 750 && stepper.step(); ++k) {  // 15 s
    }
    return plant.state()(2);
  };
  const mpc::ObstacleBox corner = reserved_box("reserve/front_left/stop", 0.40, 1.6, 0.45, 1.65);
  EXPECT_LT(std::abs(turn(corner, -M_PI / 2)), 0.05);
  EXPECT_GT(turn(corner, M_PI / 2), 0.3);
  const mpc::ObstacleBox front = reserved_box("reserve/front/stop", 0.48, 1.68, -0.6, 0.6);
  EXPECT_LT(std::abs(turn(front, M_PI / 2)), 0.05);
  EXPECT_LT(std::abs(turn(front, -M_PI / 2)), 0.05);
}

TEST(ClosedLoop, ADeepBoxThatFlickersStillHolds)
{
  // the worker's box reported for three cycles in twenty-five (a detection that comes and goes):
  // the refusal is kept for half a second after the box was last deep, so the robot does not start at full command
  // in the gaps. Mutant: judged on this cycle's boxes alone (it creeps on, a cycle at a time)
  const mpc::Route route = straight_route(0.0, 8.0);
  const mpc::State start = state(0.0, 0.0, 0.0, pose("carry"));
  Rig rig(medium::load_medium_config(share() + "/config/medium.yaml"));
  rig.medium->set_solve_cap_s(10.0);
  medium::ClosedLoopOptions o;
  o.timeout_s = 120.0;
  o.fixed_latency_s = 0.14;
  mpc::KinematicClosedLoop plant(start, rig.medium->problem().limits().breakaway);
  medium::ClosedLoopStepper stepper(*rig.mpc, *rig.medium, rig.mpc_config, rig.posture, route, {8.0, 0.0, 0.0}, plant, mpc::World{},
                                 primitives(), o);
  medium::WorkerPlanInputs with, without;
  with.reserved = {reserved_box("reserve/front/stop", 0.48, 1.68, -0.6, 0.6)};
  with.grown_m = without.grown_m = 0.35;
  for (int k = 0; k < 500; ++k) {  // 10 s: reported for 3 cycles, missing for 0.44 s, again and again
    stepper.set_worker_inputs(k % 25 < 3 ? with : without);
    ASSERT_TRUE(stepper.step());
  }
  EXPECT_LT(plant.state()(0), 0.05);
}

TEST(ClosedLoop, AWorkerHoldsArmStopKnowsTheWorkersBox)
{
  // the hold's arm stop is checked against the world the plant is given (safe_arm_hold; the
  // realistic arm path reads the same world). During a hold for a worker that world carries the worker's box, so
  // the stopping arm does not swing the panel into a worker only the medium planner knows; the MPC's world never keeps
  // it. Mutant: the hold sent with the stepper's own world
  struct Watching : mpc::KinematicClosedLoop
  {
    using mpc::KinematicClosedLoop::KinematicClosedLoop;
    const mpc::World * world = nullptr;
    int held = 0, held_with_box = 0;
    void update_world(mpc::World & w, double) override { world = &w; }
    void step(const mpc::Control & command, const mpc::CycleOutput & cycle, double t, double dt) override
    {
      if (cycle.status == mpc::CycleStatus::Blocked && world != nullptr) {
        ++held;
        const auto movers = world->movers_at(0.0, t);
        held_with_box += std::any_of(movers.begin(), movers.end(), [](const mpc::ObstacleBox & b) { return b.name == "reserve/front/stop"; });
      }
      mpc::KinematicClosedLoop::step(command, cycle, t, dt);
    }
  };
  const mpc::Route route = straight_route(0.0, 8.0);
  const mpc::State start = state(0.0, 0.0, 0.0, pose("carry"));
  Rig rig(medium::load_medium_config(share() + "/config/medium.yaml"));
  rig.medium->set_solve_cap_s(10.0);
  medium::ClosedLoopOptions o;
  o.timeout_s = 120.0;
  o.fixed_latency_s = 0.14;
  Watching plant(start, rig.medium->problem().limits().breakaway);
  medium::ClosedLoopStepper stepper(*rig.mpc, *rig.medium, rig.mpc_config, rig.posture, route, {8.0, 0.0, 0.0}, plant, mpc::World{},
                                 primitives(), o);
  medium::WorkerPlanInputs inputs;
  inputs.reserved = {reserved_box("reserve/front/stop", 0.48, 1.68, -0.6, 0.6)};
  inputs.grown_m = 0.35;
  stepper.set_worker_inputs(inputs);
  for (int k = 0; k < 150; ++k) ASSERT_TRUE(stepper.step());
  EXPECT_GT(plant.held, 100);
  EXPECT_EQ(plant.held_with_box, plant.held);
  EXPECT_TRUE(stepper.world().movers_at(0.0, stepper.time()).empty());  // the MPC's world: without it again
}

TEST(ClosedLoop, ASameGoalRouteChangeKeepsThePlanEndHold)
{
  // The robot stands at the end of a plan that stops at a worker's box. A same-goal
  // route change (a re-plan of the route, as the worker's own block asks for) carries that plan on under a NEW plan
  // id: the stop went with the old id, and until the next medium plan arrived the MPC drove on from the plan's end at
  // cruise (its reading of a plan's end), towards the worker. The carried plan keeps its stop: the hold has no gap.
  const mpc::Route route = straight_route(0.0, 8.0);
  const mpc::State start = state(0.0, 0.0, 0.0, pose("carry"));
  Rig rig(medium::load_medium_config(share() + "/config/medium.yaml"));
  rig.medium->set_solve_cap_s(10.0);
  medium::ClosedLoopOptions o;
  o.timeout_s = 120.0;
  o.fixed_latency_s = 0.14;
  mpc::KinematicClosedLoop plant(start, rig.medium->problem().limits().breakaway);
  medium::ClosedLoopStepper stepper(*rig.mpc, *rig.medium, rig.mpc_config, rig.posture, route, {8.0, 0.0, 0.0}, plant, mpc::World{},
                                 primitives(), o);
  medium::WorkerPlanInputs inputs;
  inputs.reserved = {reserved_box("reserve/w/stop", 3.0, 4.2, -4.0, 4.0)};
  inputs.grown_m = 0.35;
  stepper.set_worker_inputs(inputs);
  for (int k = 0; k < 3000 && stepper.step(); ++k) {  // 60 s: it stands at the box (the last centimetres at a crawl)
  }
  ASSERT_TRUE(stepper.last_worker_hold());
  const double x_held = plant.state()(0);
  uint64_t route_id = 1;
  for (int round = 0; round < 3; ++round) {  // at three phases of the medium period
    for (int k = 0; k < 7 * round; ++k) ASSERT_TRUE(stepper.step());
    stepper.adopt_route(straight_route(0.0, 8.0), {8.0, 0.0, 0.0}, ++route_id, false);
    for (int k = 0; k < 40; ++k) {  // 0.8 s: past the carried plan's delivery and the next medium plan's
      ASSERT_TRUE(stepper.step());
      EXPECT_TRUE(stepper.last_worker_hold()) << "round " << round << ", cycle " << k;
    }
  }
  EXPECT_LT(plant.state()(0) - x_held, 1e-4);
}

TEST(ClosedLoop, ALatchedDeepBoxStaysInTheArmStopsWorld)
{
  // While a worker's box that flickers is still counted as deep, the hold's arm stop
  // is checked in a world that has the worker (its own box), also in the cycles the box is not reported. Before: only
  // this cycle's boxes went into that world.
  struct Watching : mpc::KinematicClosedLoop
  {
    using mpc::KinematicClosedLoop::KinematicClosedLoop;
    const mpc::World * world = nullptr;
    int held = 0, held_with_box = 0;
    void update_world(mpc::World & w, double) override { world = &w; }
    void step(const mpc::Control & command, const mpc::CycleOutput & cycle, double t, double dt) override
    {
      if (cycle.status == mpc::CycleStatus::Blocked && world != nullptr) {
        ++held;
        const auto movers = world->movers_at(0.0, t);
        held_with_box += std::any_of(movers.begin(), movers.end(), [](const mpc::ObstacleBox & b) { return b.name == "reserve/front/stop"; });
      }
      mpc::KinematicClosedLoop::step(command, cycle, t, dt);
    }
  };
  const mpc::Route route = straight_route(0.0, 8.0);
  const mpc::State start = state(0.0, 0.0, 0.0, pose("carry"));
  Rig rig(medium::load_medium_config(share() + "/config/medium.yaml"));
  rig.medium->set_solve_cap_s(10.0);
  medium::ClosedLoopOptions o;
  o.timeout_s = 120.0;
  o.fixed_latency_s = 0.14;
  Watching plant(start, rig.medium->problem().limits().breakaway);
  medium::ClosedLoopStepper stepper(*rig.mpc, *rig.medium, rig.mpc_config, rig.posture, route, {8.0, 0.0, 0.0}, plant, mpc::World{},
                                 primitives(), o);
  medium::WorkerPlanInputs with, without;
  with.reserved = {reserved_box("reserve/front/stop", 0.48, 1.68, -0.6, 0.6)};
  with.grown_m = without.grown_m = 0.35;
  for (int k = 0; k < 250; ++k) {  // reported for 3 cycles in 25
    stepper.set_worker_inputs(k % 25 < 3 ? with : without);
    ASSERT_TRUE(stepper.step());
  }
  EXPECT_GT(plant.held, 200);
  EXPECT_EQ(plant.held_with_box, plant.held);
}

TEST(ClosedLoop, AWorkerHoldIsDecidedBeforeTheCommandGuard)
{
  // A command that is refused for a worker is never sent, so the command guard (the
  // stop check) is not asked about it (its refusal of such a command was counted, and asked for a re-plan); the hold
  // is shown to the hold observer instead, as a hold of the goal manager is.
  const mpc::Route route = straight_route(0.0, 8.0);
  const mpc::State start = state(0.0, 0.0, 0.0, pose("carry"));
  Rig rig(medium::load_medium_config(share() + "/config/medium.yaml"));
  rig.medium->set_solve_cap_s(10.0);
  int guarded = 0, observed = 0;
  medium::ClosedLoopOptions o;
  o.timeout_s = 120.0;
  o.fixed_latency_s = 0.14;
  o.command_guard = [&guarded](double, const mpc::State &, const mpc::CycleOutput &) {
    ++guarded;
    return true;
  };
  o.hold_observer = [&observed](double, const mpc::State &) { ++observed; };
  mpc::KinematicClosedLoop plant(start, rig.medium->problem().limits().breakaway);
  medium::ClosedLoopStepper stepper(*rig.mpc, *rig.medium, rig.mpc_config, rig.posture, route, {8.0, 0.0, 0.0}, plant, mpc::World{},
                                 primitives(), o);
  for (int k = 0; k < 20; ++k) ASSERT_TRUE(stepper.step());
  EXPECT_EQ(guarded, 20);  // without a worker: every command through the guard
  EXPECT_EQ(observed, 0);
  medium::WorkerPlanInputs inputs;
  inputs.reserved = {reserved_box("reserve/front/stop", plant.state()(0) + 0.48, plant.state()(0) + 1.68, -0.6, 0.6)};
  inputs.grown_m = 0.35;
  stepper.set_worker_inputs(inputs);
  for (int k = 0; k < 100; ++k) ASSERT_TRUE(stepper.step());
  ASSERT_EQ(stepper.worker_hold_cycles(), 100);  // deep in front of it: every command refused
  EXPECT_EQ(guarded, 20);
  EXPECT_EQ(observed, 100);
}

TEST(ClosedLoop, ABackOffDrivesStraightBackWithTheArmHeld)
{
  // The back-off: from rest, straight back at the given speed: no turn, no sideways motion, the arm
  // where it was; and it takes the robot out of the box of a worker who stopped 0.03 m in front of it. Mutants: the
  // plain hold (no motion); a speed with the wrong sign (deeper into the box)
  Rig rig(medium::load_medium_config(share() + "/config/medium.yaml"));
  const mpc::State start = state(0.0, 0.0, 0.0, pose("carry"));
  medium::ClosedLoopOptions o;
  o.timeout_s = 120.0;
  mpc::KinematicClosedLoop plant(start, rig.medium->problem().limits().breakaway);
  medium::ClosedLoopStepper stepper(*rig.mpc, *rig.medium, rig.mpc_config, rig.posture, straight_route(0.0, 8.0), {8.0, 0.0, 0.0},
                                 plant, mpc::World{}, primitives(), o);
  medium::WorkerPlanInputs inputs;
  inputs.reserved = {reserved_box("reserve/front/stop", 0.48, 1.68, -0.6, 0.6)};
  inputs.grown_m = 0.35;
  stepper.set_worker_inputs(inputs);
  const double depth0 = rig.medium->problem().margin_violation(start, inputs.reserved.front(), 0.0);
  ASSERT_GT(depth0, 0.05);
  double depth = depth0;
  for (int k = 0; k < 100; ++k) {  // 2 s
    ASSERT_TRUE(stepper.step_backing_off(0.15));
    EXPECT_TRUE(stepper.backing_off()) << k;
    EXPECT_EQ(stepper.backoff_refusal(), "") << k;
    const double now = rig.medium->problem().margin_violation(plant.state(), inputs.reserved.front(), stepper.time());
    EXPECT_LE(now, depth + 1e-9) << k;  // never deeper
    depth = now;
    EXPECT_LE(std::abs(stepper.last_command()(0)), 0.15 + 1e-9) << k;
    EXPECT_EQ(stepper.last_command()(1), 0.0) << k;
  }
  EXPECT_LT(plant.state()(0), -0.2);
  EXPECT_GT(plant.state()(0), -0.3 - 1e-6);  // 2 s at 0.15 m/s at most
  EXPECT_NEAR(plant.state()(1), 0.0, 1e-9);
  EXPECT_NEAR(plant.state()(2), 0.0, 1e-9);
  EXPECT_LT((plant.state().tail<6>() - start.tail<6>()).cwiseAbs().maxCoeff(), 1e-9);
  EXPECT_NEAR(stepper.last_command()(0), -0.15, 1e-9);
  EXPECT_EQ(rig.mpc->last_command(), stepper.last_command());  // the MPC's history has what was sent
  // a plain hold after it brakes the base to rest
  for (int k = 0; k < 50; ++k) ASSERT_TRUE(stepper.step_holding());
  EXPECT_FALSE(stepper.backing_off());
  EXPECT_EQ(stepper.last_command().head<2>().norm(), 0.0);
}

TEST(ClosedLoop, ABackOffStopsShortOfWhatIsBehindTheRobot)
{
  // backing towards a wall behind the robot: it stops with room left, and never touches. Mutant: no check of the
  // world behind (it backs into the wall)
  Rig rig(medium::load_medium_config(share() + "/config/medium.yaml"));
  const mpc::CollisionModel collision(primitives(), rig.mpc_config.collision);
  const mpc::State start = state(0.0, 0.0, 0.0, pose("carry"));
  const mpc::World world = world_of({wb::Box{"wall", Eigen::Vector3d(-1.0, 0.0, 1.0), Eigen::Vector3d(0.2, 4.0, 2.0), 0.0}});
  const double room = collision.clearance_with_joints({start}, start.tail<6>(), 0.1, 0.0, world);
  ASSERT_GT(room, 0.2) << "the fixture needs room to back into";
  ASSERT_LT(room, 0.6);
  medium::ClosedLoopOptions o;
  o.timeout_s = 120.0;
  mpc::KinematicClosedLoop plant(start, rig.medium->problem().limits().breakaway);
  medium::ClosedLoopStepper stepper(*rig.mpc, *rig.medium, rig.mpc_config, rig.posture, straight_route(0.0, 8.0), {8.0, 0.0, 0.0},
                                 plant, world, primitives(), o);
  stepper.set_worker_inputs(medium::WorkerPlanInputs{});
  double worst = room;
  for (int k = 0; k < 400; ++k) {  // 8 s: more than the room at 0.15 m/s
    ASSERT_TRUE(stepper.step_backing_off(0.15));
    worst = std::min(worst, collision.clearance_with_joints({plant.state()}, plant.state().tail<6>(), 0.1, 0.0, world));
  }
  EXPECT_LT(plant.state()(0), -0.05);  // it used the room there was
  EXPECT_GT(worst, 0.05);              // and kept the MPC's margin from the wall
  EXPECT_FALSE(stepper.backing_off());
  EXPECT_EQ(stepper.backoff_refusal().rfind("obstacle: wall (", 0), 0u) << stepper.backoff_refusal();  // the MPC: on record, with the robot's link
  EXPECT_EQ(stepper.last_command().head<2>().norm(), 0.0);
}

TEST(ClosedLoop, ABackOffDoesNotEnterAWalkingWorkersPath)
{
  // a walking worker's strip behind the robot: the back-off stops short of it (the medium planner's margins). Mutant:
  // only the box the robot is in looked at
  Rig rig(medium::load_medium_config(share() + "/config/medium.yaml"));
  const mpc::State start = state(0.0, 0.0, 0.0, pose("carry"));
  medium::ClosedLoopOptions o;
  o.timeout_s = 120.0;
  mpc::KinematicClosedLoop plant(start, rig.medium->problem().limits().breakaway);
  medium::ClosedLoopStepper stepper(*rig.mpc, *rig.medium, rig.mpc_config, rig.posture, straight_route(0.0, 8.0), {8.0, 0.0, 0.0},
                                 plant, mpc::World{}, primitives(), o);
  medium::WorkerPlanInputs inputs;
  inputs.reserved = {reserved_box("reserve/front/stop", 0.48, 1.68, -0.6, 0.6), reserved_box("reserve/w2/ahead", -2.0, -0.9, -4.0, 4.0)};
  inputs.grown_m = 0.35;
  stepper.set_worker_inputs(inputs);
  ASSERT_LE(rig.medium->problem().margin_violation(start, inputs.reserved[1], 0.0), 0.0);  // clear of the strip at the start
  for (int k = 0; k < 400; ++k) ASSERT_TRUE(stepper.step_backing_off(0.15));
  EXPECT_LT(plant.state()(0), -0.05);
  EXPECT_LE(rig.medium->problem().margin_violation(plant.state(), inputs.reserved[1], stepper.time()), 0.01);
  EXPECT_FALSE(stepper.backing_off());
  EXPECT_EQ(stepper.backoff_refusal().rfind("worker: reserve/w2/ahead (", 0), 0u) << stepper.backoff_refusal();
}

TEST(ClosedLoop, ABackOffIsNotMadeInAWalkingWorkersPath)
{
  // In a walking worker's path the robot stops as soon as it can, and backing
  // is no stopping: a second worker walks towards the robot from behind, their strip over the robot. Inside a strip
  // the distance to it is the shortest way out, sideways, which backing along the strip does not change: the
  // distance rule lets the back-off through. The path itself refuses it, and the swing with it. Mutant: the distance
  // rule alone (the robot backs towards the walker)
  Rig rig(medium::load_medium_config(share() + "/config/medium.yaml"));
  const mpc::State start = state(0.0, 0.0, 0.0, pose("carry"));
  medium::ClosedLoopOptions o;
  o.timeout_s = 120.0;
  mpc::KinematicClosedLoop plant(start, rig.medium->problem().limits().breakaway);
  medium::ClosedLoopStepper stepper(*rig.mpc, *rig.medium, rig.mpc_config, rig.posture, straight_route(0.0, 8.0), {8.0, 0.0, 0.0},
                                 plant, mpc::World{}, primitives(), o);
  medium::WorkerPlanInputs inputs;
  inputs.reserved = {reserved_box("reserve/front/stop", 0.48, 1.68, -0.6, 0.6), reserved_box("reserve/w2/ahead", -4.0, 1.0, -0.6, 0.6)};
  inputs.grown_m = 0.35;
  stepper.set_worker_inputs(inputs);
  ASSERT_GT(rig.medium->problem().margin_violation(start, inputs.reserved[1], 0.0), 0.0);  // in the walker's path
  for (int k = 0; k < 100; ++k) ASSERT_TRUE(stepper.step_backing_off(0.15, 0.2, 0.3));
  EXPECT_FALSE(stepper.backing_off());
  EXPECT_EQ(stepper.backoff_refusal(), "worker path: reserve/w2/ahead");
  EXPECT_LT((plant.state() - start).cwiseAbs().maxCoeff(), 1e-9);
}

TEST(ClosedLoop, AWalkingWorkersPathOverTheRobotEndsTheBackOff)
{
  // The robot is backing when a worker's strip comes over it. The base is braked and the
  // back-off ends refused, the base at rest within the braking distance
  Rig rig(medium::load_medium_config(share() + "/config/medium.yaml"));
  const mpc::State start = state(0.0, 0.0, 0.0, pose("carry"));
  medium::ClosedLoopOptions o;
  o.timeout_s = 120.0;
  mpc::KinematicClosedLoop plant(start, rig.medium->problem().limits().breakaway);
  medium::ClosedLoopStepper stepper(*rig.mpc, *rig.medium, rig.mpc_config, rig.posture, straight_route(0.0, 8.0), {8.0, 0.0, 0.0},
                                 plant, mpc::World{}, primitives(), o);
  medium::WorkerPlanInputs inputs;
  inputs.reserved = {reserved_box("reserve/front/stop", 0.48, 1.68, -0.6, 0.6)};
  inputs.grown_m = 0.35;
  stepper.set_worker_inputs(inputs);
  for (int k = 0; k < 50; ++k) {
    ASSERT_TRUE(stepper.step_backing_off(0.15, 0.2, 0.3));
    ASSERT_TRUE(stepper.backing_off()) << k << " " << stepper.backoff_refusal();
  }
  const double x_then = plant.state()(0);
  ASSERT_LT(x_then, -0.05);
  ASSERT_LT(stepper.last_command()(0), -0.1);  // backing
  inputs.reserved.push_back(reserved_box("reserve/w2/ahead", -4.0, 1.0, -0.6, 0.6));
  stepper.set_worker_inputs(inputs);
  for (int k = 0; k < 50; ++k) ASSERT_TRUE(stepper.step_backing_off(0.15, 0.2, 0.3));
  EXPECT_FALSE(stepper.backing_off());
  EXPECT_EQ(stepper.backoff_refusal(), "worker path: reserve/w2/ahead");
  EXPECT_EQ(stepper.last_command().head<2>().norm(), 0.0);
  EXPECT_GT(plant.state()(0), x_then - 0.05);  // no farther than the braking from 0.15 m/s
}

TEST(ClosedLoop, ABackOffAwayFromAWorkerIsNotRefusedForASidewaysDrift)
{
  // From a closed-loop run: the robot stands in a stood worker's stop box, the worker
  // ahead to the left, the robot's heading 0.05 rad to the right of straight. Backing straight takes every part of
  // the robot away from the worker, but 4 mm per 7.5 cm towards the worker's side: by the box's shortest way out
  // (sideways) the robot is "deeper". What counts is the distance to the worker's own box
  Rig rig(medium::load_medium_config(share() + "/config/medium.yaml"));
  Eigen::Matrix<double, 6, 1> q;
  q << -0.420722, 1.275521, -1.453403, -0.254600, 1.050539, 0.292888;  // the arm as the run held it
  const mpc::State start = state(0.0, 0.0, -0.048624, q);
  medium::ClosedLoopOptions o;
  o.timeout_s = 120.0;
  mpc::KinematicClosedLoop plant(start, rig.medium->problem().limits().breakaway);
  medium::ClosedLoopStepper stepper(*rig.mpc, *rig.medium, rig.mpc_config, rig.posture, straight_route(0.0, 8.0), {8.0, 0.0, 0.0},
                                 plant, mpc::World{}, primitives(), o);
  medium::WorkerPlanInputs inputs;
  inputs.reserved = {reserved_box("reserve/stood/1/stop", 0.2101, 1.4101, -0.0155, 1.1845)};  // a 0.5 m worker, grown by 0.35
  inputs.grown_m = 0.35;
  stepper.set_worker_inputs(inputs);
  ASSERT_GT(rig.medium->problem().margin_violation(start, inputs.reserved[0], 0.0), 0.2);  // well inside the box
  for (int k = 0; k < 100; ++k) {
    ASSERT_TRUE(stepper.step_backing_off(0.15));
    EXPECT_TRUE(stepper.backing_off()) << k << " " << stepper.backoff_refusal();
  }
  EXPECT_LT(plant.state()(0), -0.2);
}

TEST(ClosedLoop, ABackOffComesNoNearerToTheWorkerAsTheRobotKnowsThem)
{
  // From a closed-loop run: the lidar marks a cell just outside the worker's own box at the panel's
  // height, and the arm holds the panel swung to that side. Backing straight is away from the worker's own box the
  // whole time, but the panel passes the cell before it clears it. The robot cannot know the cell is empty: the
  // worker is their box and what stands in their reserved box, and the robot comes no nearer to that than it stood.
  // Here the robot stands 0.35 m further back than the run's, and the reading is small: the panel would pass it at
  // more than 0.10 m, nearer than the robot stands. Mutant: only the worker's own box and what is then closer than
  // 0.10 m count (the panel is backed past the reading)
  Rig rig(medium::load_medium_config(share() + "/config/medium.yaml"));
  const mpc::CollisionModel collision(primitives(), rig.mpc_config.collision);
  Eigen::Matrix<double, 6, 1> q;
  q << -0.508605, 1.28522, -1.42792, -0.303066, 1.08473, 0.292254;  // the arm as the run held it
  const double yaw = 0.0348608, back = 0.35;
  const mpc::State start = state(-back * std::cos(yaw), -back * std::sin(yaw), yaw, q);
  // the worker 0.87 m ahead of where the run's robot stood, 0.58 m to the left, 0.5 m wide; the reading where the
  // run's cell was for a robot 0.35 m further on
  mpc::ObstacleBox own{"own", Eigen::Isometry3d::Identity(), Eigen::Vector3d(0.5, 0.5, 1.8)};
  own.pose.translation() = Eigen::Vector3d(0.8685, 0.5807, 0.9);
  mpc::ObstacleBox cell{"perceived/1", Eigen::Isometry3d::Identity(), Eigen::Vector3d(0.02, 0.02, 0.02)};
  cell.pose.translation() = Eigen::Vector3d(0.6685 - back * std::cos(yaw), 0.2867 - back * std::sin(yaw), 0.95);
  const mpc::World world = world_of({wb::Box{"perceived/1", cell.pose.translation(), cell.size, 0.0}});
  const auto to = [&](const mpc::State & x) {
    const auto n = collision.nearest_each(x, {own, cell});
    return std::pair<double, double>{std::min(n[0].distance, n[1].distance), n[1].distance};
  };
  const double stood = to(start).first;
  double nearest_cell = to(start).second;
  for (double d = 0.0; d <= 0.4; d += 0.01) {
    mpc::State x = start;
    x(0) -= d * std::cos(yaw);
    x(1) -= d * std::sin(yaw);
    nearest_cell = std::min(nearest_cell, to(x).second);
  }
  ASSERT_GT(nearest_cell, 0.10) << "the fixture: the 0.10 m rule alone does not stop this";
  ASSERT_LT(nearest_cell, stood - 0.02) << "the fixture: backed past the reading, the panel is nearer than the robot stands";
  medium::ClosedLoopOptions o;
  o.timeout_s = 120.0;
  mpc::KinematicClosedLoop plant(start, rig.medium->problem().limits().breakaway);
  medium::ClosedLoopStepper stepper(*rig.mpc, *rig.medium, rig.mpc_config, rig.posture, straight_route(0.0, 8.0), {8.0, 0.0, 0.0},
                                 plant, world, primitives(), o);
  medium::WorkerPlanInputs inputs;
  inputs.reserved = {reserved_box("reserve/stood/1/stop", 0.8685 - 0.6, 0.8685 + 0.6, 0.5807 - 0.6, 0.5807 + 0.6)};
  inputs.grown_m = 0.35;
  stepper.set_worker_inputs(inputs);
  for (int k = 0; k < 200; ++k) {  // 4 s: 0.6 m at 0.15 m/s
    ASSERT_TRUE(stepper.step_backing_off(0.15));
    EXPECT_GT(to(plant.state()).first, stood - 0.005) << k;  // never nearer to the worker than it stood
  }
  EXPECT_GT(plant.state()(0), start(0) - 0.15);  // it stopped before the panel was nearer to the reading
  EXPECT_FALSE(stepper.backing_off());
  EXPECT_EQ(stepper.backoff_refusal(), "worker: reserve/stood/1/stop (panel)");
}

namespace
{
// The swing's fixture, from a closed-loop run: the robot as it stood,
// the arm as the run held it (the panel askew beside the worker), the worker's own box 0.84 m ahead and 0.59 m to
// the left, and the lidar's cell just outside it at the panel's height. Backing straight takes the panel from 0.10 m
// to 0.06 m from the cell: the straight back-off is refused before the robot moves.
struct SwingFixture
{
  double yaw = 0.0288853;
  mpc::State start;
  mpc::ObstacleBox own{"own", Eigen::Isometry3d::Identity(), Eigen::Vector3d(0.5, 0.5, 1.8)};
  mpc::ObstacleBox cell{"perceived/1", Eigen::Isometry3d::Identity(), Eigen::Vector3d(0.1, 0.1, 0.1)};
  medium::WorkerPlanInputs inputs;
  SwingFixture()
  {
    Eigen::Matrix<double, 6, 1> q;
    q << -0.496034, 1.28066, -1.43959, -0.319336, 1.07883, 0.292718;
    start = state(0.0, 0.0, yaw, q);
    own.pose.translation() = Eigen::Vector3d(0.8403, 0.5932, 0.9);
    cell.pose.translation() = Eigen::Vector3d(0.6403, 0.2872, 1.05);
    inputs.reserved = {reserved_box("reserve/stood/1/stop", 0.8403 - 0.6, 0.8403 + 0.6, 0.5932 - 0.6, 0.5932 + 0.6)};
    inputs.grown_m = 0.35;
  }
  mpc::World world() const { return world_of({wb::Box{cell.name, cell.pose.translation(), cell.size, 0.0}}); }
  // the robot's distance to the worker as it knows them: their own box and the cell, the least over its parts
  double to_worker(const mpc::CollisionModel & collision, const mpc::State & x) const
  {
    const auto n = collision.nearest_each(x, {own, cell});
    return std::min(n[0].distance, n[1].distance);
  }
};
}  // namespace

namespace
{
// A kinematic plant that keeps the cycle it was last stepped with (the realistic plant's arm follows the cycle's
// streamed plan, not the command's joint velocities)
class CycleKeepingPlant : public mpc::KinematicClosedLoop
{
public:
  using mpc::KinematicClosedLoop::KinematicClosedLoop;
  void step(const mpc::Control & command, const mpc::CycleOutput & cycle, double t, double dt) override
  {
    last_cycle = cycle;
    mpc::KinematicClosedLoop::step(command, cycle, t, dt);
  }
  mpc::CycleOutput last_cycle;
};
}  // namespace

TEST(ClosedLoop, WithoutTheSwingThePanelInTheWayRefusesTheBackOff)
{
  // the fixture is the case: the straight back-off alone is refused before the robot moves
  Rig rig(medium::load_medium_config(share() + "/config/medium.yaml"));
  const SwingFixture f;
  medium::ClosedLoopOptions o;
  o.timeout_s = 120.0;
  mpc::KinematicClosedLoop plant(f.start, rig.medium->problem().limits().breakaway);
  medium::ClosedLoopStepper stepper(*rig.mpc, *rig.medium, rig.mpc_config, rig.posture, straight_route(0.0, 8.0), {8.0, 0.0, 0.0},
                                 plant, f.world(), primitives(), o);
  stepper.set_worker_inputs(f.inputs);
  for (int k = 0; k < 50; ++k) ASSERT_TRUE(stepper.step_backing_off(0.15));
  EXPECT_FALSE(stepper.backing_off());
  EXPECT_EQ(stepper.backoff_refusal().rfind("worker: reserve/stood/1/stop (panel)", 0), 0u) << stepper.backoff_refusal();
  EXPECT_LT((plant.state() - f.start).cwiseAbs().maxCoeff(), 1e-9);
}

TEST(ClosedLoop, APanelInTheWayOfTheBackOffIsSwungAwayFirst)
{
  // the arm's first joint turns the panel away, then the base backs. The base stands while the arm swings and
  // the arm stands while the base backs; only the first joint moves; the robot is never nearer to the worker as it
  // knows them than it stood; the swing keeps to 0.3 rad. Mutants: no swing (the test above), the swing to the
  // other side (nearer at once), base and arm moved together
  Rig rig(medium::load_medium_config(share() + "/config/medium.yaml"));
  const mpc::CollisionModel collision(primitives(), rig.mpc_config.collision);
  const SwingFixture f;
  medium::ClosedLoopOptions o;
  o.timeout_s = 120.0;
  CycleKeepingPlant plant(f.start, rig.medium->problem().limits().breakaway);
  medium::ClosedLoopStepper stepper(*rig.mpc, *rig.medium, rig.mpc_config, rig.posture, straight_route(0.0, 8.0), {8.0, 0.0, 0.0},
                                 plant, f.world(), primitives(), o);
  stepper.set_worker_inputs(f.inputs);
  const double d0 = f.to_worker(collision, f.start);
  int streamed = 0;
  for (int k = 0; k < 350; ++k) {  // 7 s: the swing, then 0.6 m and more at 0.15 m/s
    ASSERT_TRUE(stepper.step_backing_off(0.15, 0.2, 0.3));
    ASSERT_TRUE(stepper.backing_off()) << k << " " << stepper.backoff_refusal();
    const mpc::Control & u = stepper.last_command();
    EXPECT_FALSE(u(0) != 0.0 && u(2) != 0.0) << k << ": base and arm moved together";
    EXPECT_EQ(u(1), 0.0) << k;
    EXPECT_EQ(u.tail<5>().norm(), 0.0) << k;  // only the first joint
    EXPECT_LE(std::abs(u(2)), 0.2 + 1e-9) << k;
    // the swing goes to the arm as a short plan to stream (the realistic plant's arm follows nothing else): from
    // the joints now, at the command's rate, no farther than half the 0.1 rad the checks looked at (the stream adds
    // a braking tail); every other tick is a plain hold or the back-off, with nothing to stream
    const mpc::CycleOutput & cycle = plant.last_cycle;
    if (u(2) == 0.0) EXPECT_FALSE(cycle.stream_arm_plan) << k;
    if (cycle.stream_arm_plan) {
      ++streamed;
      EXPECT_EQ(cycle.status, mpc::CycleStatus::Holding) << k;
      ASSERT_EQ(cycle.plan.x.size(), cycle.plan.u.size() + 1) << k;
      const double span = cycle.plan.x.back()(3) - cycle.plan.x.front()(3);
      EXPECT_NEAR(span, u(2) * rig.mpc_config.dt * static_cast<double>(cycle.plan.u.size()), 1e-9) << k;
      EXPECT_LE(std::abs(span), 0.05 + 1e-9) << k;
      EXPECT_GT(std::abs(span), 0.0) << k;
      for (const mpc::Control & stage : cycle.plan.u) EXPECT_EQ(stage(2), u(2)) << k;
      EXPECT_LT((cycle.plan.x.back().head<3>() - cycle.plan.x.front().head<3>()).norm(), 1e-12) << k;  // the base stands
    }
    EXPECT_GT(f.to_worker(collision, plant.state()), d0 - 0.005) << k;  // never nearer than it stood
  }
  EXPECT_GT(streamed, 5);
  const double swung = std::abs(plant.state()(3) - f.start(3));
  EXPECT_GT(swung, 0.03);
  EXPECT_LE(swung, 0.3 + 1e-6);
  EXPECT_NEAR(stepper.backoff_swung(), swung, 1e-6);
  EXPECT_LT(plant.state()(3), f.start(3));  // away from the worker on the left: the side the probe found
  EXPECT_LT(plant.state()(0), -0.6);        // and the base backed off
  EXPECT_LT((plant.state().tail<5>() - f.start.tail<5>()).cwiseAbs().maxCoeff(), 1e-9);
  EXPECT_GT(f.to_worker(collision, plant.state()), d0 + 0.15);
}

TEST(ClosedLoop, TheSwingKeepsToItsLimitAndEndsAtRest)
{
  // a limit too small for this case (0.02 rad): the arm swings that far, is stopped, and the back-off ends
  // refused with the arm at rest and the base where it stood
  Rig rig(medium::load_medium_config(share() + "/config/medium.yaml"));
  const SwingFixture f;
  medium::ClosedLoopOptions o;
  o.timeout_s = 120.0;
  mpc::KinematicClosedLoop plant(f.start, rig.medium->problem().limits().breakaway);
  medium::ClosedLoopStepper stepper(*rig.mpc, *rig.medium, rig.mpc_config, rig.posture, straight_route(0.0, 8.0), {8.0, 0.0, 0.0},
                                 plant, f.world(), primitives(), o);
  stepper.set_worker_inputs(f.inputs);
  int alive = 0;
  for (int k = 0; k < 200; ++k) {
    ASSERT_TRUE(stepper.step_backing_off(0.15, 0.2, 0.02));
    if (!stepper.backing_off()) break;
    ++alive;
  }
  EXPECT_GT(alive, 2);
  EXPECT_LT(alive, 100);
  EXPECT_FALSE(stepper.backing_off());
  EXPECT_NE(stepper.backoff_refusal().find("no swing: limit"), std::string::npos) << stepper.backoff_refusal();
  EXPECT_EQ(stepper.last_command().norm(), 0.0);  // refused only once the arm is at rest
  const double swung = std::abs(plant.state()(3) - f.start(3));
  EXPECT_GT(swung, 0.005);
  EXPECT_LE(swung, 0.02 + 1e-6);
  EXPECT_NEAR(plant.state()(0), 0.0, 1e-9);
}

TEST(ClosedLoop, ASwingTowardsAnotherWorkerIsNotMade)
{
  // a second worker on the side the panel would swing to: the swing would take the panel nearer to them, so it
  // is not made and the back-off ends refused, nothing moved. Mutant: the swing unchecked
  Rig rig(medium::load_medium_config(share() + "/config/medium.yaml"));
  const mpc::CollisionModel collision(primitives(), rig.mpc_config.collision);
  SwingFixture f;
  mpc::ObstacleBox second{"second", Eigen::Isometry3d::Identity(), Eigen::Vector3d(0.5, 0.5, 1.8)};
  second.pose.translation() = Eigen::Vector3d(0.95, -0.62, 0.9);
  f.inputs.reserved.push_back(reserved_box("reserve/stood/2/stop", 0.95 - 0.6, 0.95 + 0.6, -0.62 - 0.6, -0.62 + 0.6));
  mpc::State swung = f.start;
  swung(3) -= 0.1;
  const double d_now = collision.nearest_each(f.start, {second}).front().distance;
  const double d_swung = collision.nearest_each(swung, {second}).front().distance;
  ASSERT_GT(d_swung, 0.02) << "the fixture: no contact with the second worker";
  ASSERT_LT(d_swung, 0.40) << "the fixture: the second worker is within reach";
  ASSERT_LT(d_swung, d_now - 0.01) << "the fixture: the swing nears the second worker";
  medium::ClosedLoopOptions o;
  o.timeout_s = 120.0;
  mpc::KinematicClosedLoop plant(f.start, rig.medium->problem().limits().breakaway);
  medium::ClosedLoopStepper stepper(*rig.mpc, *rig.medium, rig.mpc_config, rig.posture, straight_route(0.0, 8.0), {8.0, 0.0, 0.0},
                                 plant, f.world(), primitives(), o);
  stepper.set_worker_inputs(f.inputs);
  for (int k = 0; k < 100; ++k) ASSERT_TRUE(stepper.step_backing_off(0.15, 0.2, 0.3));
  EXPECT_FALSE(stepper.backing_off());
  EXPECT_NE(stepper.backoff_refusal().find("no swing: worker: reserve/stood/2/stop"), std::string::npos) << stepper.backoff_refusal();
  EXPECT_LT((plant.state() - f.start).cwiseAbs().maxCoeff(), 1e-9);
}

TEST(ClosedLoop, TheStopCheckIsAskedAboutTheSwing)
{
  // the swing's command goes to the stop check as every command does; refused there, no swing
  Rig rig(medium::load_medium_config(share() + "/config/medium.yaml"));
  const SwingFixture f;
  medium::ClosedLoopOptions o;
  o.timeout_s = 120.0;
  int asked_swing = 0;
  o.command_guard = [&](double, const mpc::State &, const mpc::CycleOutput & out) {
    if (out.command(2) != 0.0) ++asked_swing;
    return out.command(2) == 0.0;
  };
  mpc::KinematicClosedLoop plant(f.start, rig.medium->problem().limits().breakaway);
  medium::ClosedLoopStepper stepper(*rig.mpc, *rig.medium, rig.mpc_config, rig.posture, straight_route(0.0, 8.0), {8.0, 0.0, 0.0},
                                 plant, f.world(), primitives(), o);
  stepper.set_worker_inputs(f.inputs);
  for (int k = 0; k < 50; ++k) ASSERT_TRUE(stepper.step_backing_off(0.15, 0.2, 0.3));
  EXPECT_GT(asked_swing, 0);
  EXPECT_FALSE(stepper.backing_off());
  EXPECT_NE(stepper.backoff_refusal().find("no swing: stop_check"), std::string::npos) << stepper.backoff_refusal();
  EXPECT_LT((plant.state() - f.start).cwiseAbs().maxCoeff(), 1e-9);
}

namespace
{
// A plant whose arm goes as the realistic plant's: it follows what the arm command path
// sends, never the command's joint velocities. A hold marked to stream its plan: the first joint at the plan's rate.
// The first plain hold after it: the path's braking hold, a constant deceleration over mpc::kArmHoldMinS (0.5 s; the
// travel a quarter of the rate, in rad). The state's joints are that reference, previous_arm_velocity() its velocity.
class StreamedArmPlant : public mpc::KinematicClosedLoop
{
public:
  using mpc::KinematicClosedLoop::KinematicClosedLoop;
  void step(const mpc::Control & command, const mpc::CycleOutput & cycle, double t, double dt) override
  {
    const double before = v_;
    double travel = 0.0;
    if (cycle.stream_arm_plan && !cycle.plan.u.empty()) {
      v_ = cycle.plan.u.front()(2);
      stop_left_s_ = 0.0;
      travel = v_ * dt;
    } else if (v_ != 0.0) {
      if (!(stop_left_s_ > 0.0)) {  // the braking hold, sent once
        stop_left_s_ = mpc::kArmHoldMinS;
        decel_ = v_ / mpc::kArmHoldMinS;
      }
      const double step_s = std::min(dt, stop_left_s_);
      travel = v_ * step_s - 0.5 * decel_ * step_s * step_s;
      stop_left_s_ -= step_s;
      v_ = stop_left_s_ > 1e-12 ? v_ - decel_ * step_s : 0.0;
    }
    arm_moved = before != 0.0 || v_ != 0.0;
    mpc::Control executed = command;
    executed.tail<6>().setZero();
    executed(2) = travel / dt;
    mpc::KinematicClosedLoop::step(executed, cycle, t, dt);
  }
  std::optional<Eigen::Matrix<double, 6, 1>> previous_arm_velocity() const override
  {
    Eigen::Matrix<double, 6, 1> v = Eigen::Matrix<double, 6, 1>::Zero();
    v(0) = v_;
    return v;
  }
  bool arm_moved = false;  // in the last step

private:
  double v_ = 0.0, stop_left_s_ = 0.0, decel_ = 0.0;
};
}  // namespace

TEST(ClosedLoop, TheBaseBacksOnlyOnceTheStreamedArmIsAtRest)
{
  // "The arm stands while the base backs" on the arm the realistic plant has. Its braking hold after the
  // swing lasts 0.5 s; the stepper's own ramp to zero lasted 0.33 s, and the base backed for the rest. Rest is what the
  // plant's arm does, and the swing on record is the joint's travel. Mutant: rest judged on the stepper's own command
  Rig rig(medium::load_medium_config(share() + "/config/medium.yaml"));
  const mpc::CollisionModel collision(primitives(), rig.mpc_config.collision);
  const SwingFixture f;
  medium::ClosedLoopOptions o;
  o.timeout_s = 120.0;
  StreamedArmPlant plant(f.start, rig.medium->problem().limits().breakaway);
  medium::ClosedLoopStepper stepper(*rig.mpc, *rig.medium, rig.mpc_config, rig.posture, straight_route(0.0, 8.0), {8.0, 0.0, 0.0},
                                 plant, f.world(), primitives(), o);
  stepper.set_worker_inputs(f.inputs);
  const double d0 = f.to_worker(collision, f.start);
  for (int k = 0; k < 400; ++k) {
    ASSERT_TRUE(stepper.step_backing_off(0.15, 0.2, 0.3));
    ASSERT_TRUE(stepper.backing_off()) << k << " " << stepper.backoff_refusal();
    EXPECT_FALSE(stepper.last_command()(0) != 0.0 && plant.arm_moved) << k << ": the base backed while the arm moved";
    EXPECT_GT(f.to_worker(collision, plant.state()), d0 - 0.005) << k;
  }
  const double swung = std::abs(plant.state()(3) - f.start(3));
  EXPECT_GT(swung, 0.03);
  EXPECT_LE(swung, 0.3 + 1e-6);
  EXPECT_NEAR(stepper.backoff_swung(), swung, 1e-6);  // the swing on record is the joint's
  EXPECT_LT(plant.state()(0), -0.6);
}

TEST(ClosedLoop, TheSwingsLimitCountsTheStreamedArmsStop)
{
  // The limit (here 0.03 rad, less than this case needs) holds for the joint, the arm's braking hold after the
  // swing included (a quarter of the rate in rad, more than the stepper's own ramp took), and the back-off ends
  // refused only with that arm at rest
  Rig rig(medium::load_medium_config(share() + "/config/medium.yaml"));
  const SwingFixture f;
  medium::ClosedLoopOptions o;
  o.timeout_s = 120.0;
  StreamedArmPlant plant(f.start, rig.medium->problem().limits().breakaway);
  medium::ClosedLoopStepper stepper(*rig.mpc, *rig.medium, rig.mpc_config, rig.posture, straight_route(0.0, 8.0), {8.0, 0.0, 0.0},
                                 plant, f.world(), primitives(), o);
  stepper.set_worker_inputs(f.inputs);
  int alive = 0;
  for (int k = 0; k < 300; ++k) {
    ASSERT_TRUE(stepper.step_backing_off(0.15, 0.2, 0.03));
    if (!stepper.backing_off()) break;
    ++alive;
  }
  EXPECT_GT(alive, 10);
  ASSERT_FALSE(stepper.backing_off());
  EXPECT_FALSE(plant.arm_moved);  // refused only once the arm is at rest
  EXPECT_NE(stepper.backoff_refusal().find("no swing: limit"), std::string::npos) << stepper.backoff_refusal();
  const double swung = std::abs(plant.state()(3) - f.start(3));
  EXPECT_GT(swung, 0.02);  // and the limit is used: the stop's travel is counted, not guessed generously
  EXPECT_LE(swung, 0.03 + 1e-6);
  EXPECT_NEAR(stepper.backoff_swung(), swung, 1e-6);
  EXPECT_NEAR(plant.state()(0), 0.0, 1e-9);
}

TEST(ClosedLoop, ABackOffTheStopCheckRefusesMidwayEndsAtRest)
{
  // "refused" is said with the base at rest. The stop check refuses the backward command after a
  // second of backing: the base is braked first (the hold), then the back-off ends
  Rig rig(medium::load_medium_config(share() + "/config/medium.yaml"));
  const mpc::State start = state(0.0, 0.0, 0.0, pose("carry"));
  medium::ClosedLoopOptions o;
  o.timeout_s = 120.0;
  int asked = 0;
  o.command_guard = [&](double, const mpc::State &, const mpc::CycleOutput & out) { return ++asked <= 50 || out.command(0) >= 0.0; };
  mpc::KinematicClosedLoop plant(start, rig.medium->problem().limits().breakaway);
  medium::ClosedLoopStepper stepper(*rig.mpc, *rig.medium, rig.mpc_config, rig.posture, straight_route(0.0, 8.0), {8.0, 0.0, 0.0},
                                 plant, mpc::World{}, primitives(), o);
  stepper.set_worker_inputs(medium::WorkerPlanInputs{});
  int alive = 0;
  for (int k = 0; k < 200; ++k) {
    ASSERT_TRUE(stepper.step_backing_off(0.15));
    if (!stepper.backing_off()) break;
    ++alive;
  }
  EXPECT_GT(alive, 50);  // the ticks the base took to stop are the back-off's
  ASSERT_FALSE(stepper.backing_off());
  EXPECT_EQ(stepper.backoff_refusal(), "stop_check");
  EXPECT_EQ(stepper.last_command().head<2>().norm(), 0.0);
  EXPECT_EQ(plant.executed().head<2>().norm(), 0.0);
  EXPECT_LT(plant.state()(0), -0.05);
}

TEST(ClosedLoop, ABackOffFromAMovingBaseBrakesFirst)
{
  // A base still moving forward when the back-off begins is braked first (the hold's braking), then backed; it
  // was the back-off's end ("moving": refused, and reported "blocked")
  Rig rig(medium::load_medium_config(share() + "/config/medium.yaml"));
  const mpc::State start = state(0.0, 0.0, 0.0, pose("carry"));
  medium::ClosedLoopOptions o;
  o.timeout_s = 120.0;
  o.initial_command(0) = 0.2;
  mpc::KinematicClosedLoop plant(start, rig.medium->problem().limits().breakaway);
  medium::ClosedLoopStepper stepper(*rig.mpc, *rig.medium, rig.mpc_config, rig.posture, straight_route(0.0, 8.0), {8.0, 0.0, 0.0},
                                 plant, mpc::World{}, primitives(), o);
  stepper.set_worker_inputs(medium::WorkerPlanInputs{});
  double v = 0.2;
  for (int k = 0; k < 100; ++k) {
    ASSERT_TRUE(stepper.step_backing_off(0.15));
    ASSERT_TRUE(stepper.backing_off()) << k << " " << stepper.backoff_refusal();
    EXPECT_LE(stepper.last_command()(0), v + 1e-12) << k;  // braked, then backed: never faster forward
    v = stepper.last_command()(0);
  }
  EXPECT_NEAR(stepper.last_command()(0), -0.15, 1e-9);
  EXPECT_LT(plant.state()(0), -0.05);
}

TEST(ClosedLoop, ASwingThatPassesSomethingOnItsWayIsNotMade)
{
  // the checks look at the whole of the command's 0.5 s, not at its end alone. A reading beside the
  // worker's reserved box, 0.073 m from the panel: at the end of the swing's first 0.1 rad the panel is as far from it
  // as now, halfway there it is at 0.060 m. No nearer to anything then closer than 0.10 m: the swing is not made.
  // Mutant: the end of the look alone (the panel is swung past the reading)
  Rig rig(medium::load_medium_config(share() + "/config/medium.yaml"));
  const mpc::CollisionModel collision(primitives(), rig.mpc_config.collision);
  SwingFixture f;
  // a worker 0.3 m deep: the reading stands 0.013 m outside their reserved box
  f.inputs.reserved = {reserved_box("reserve/stood/1/stop", 0.8403 - 0.6, 0.8403 + 0.6, 0.5932 - 0.5, 0.5932 + 0.5)};
  mpc::ObstacleBox reading{"perceived/2", Eigen::Isometry3d::Identity(), Eigen::Vector3d(0.02, 0.02, 0.02)};
  reading.pose.translation() = Eigen::Vector3d(1.00, 0.08, 1.05);
  const auto to_reading = [&](const mpc::State & x) { return collision.nearest_each(x, {reading}).front().distance; };
  mpc::State half = f.start, whole = f.start;
  half(3) -= 0.05;
  whole(3) -= 0.1;
  const double d0 = to_reading(f.start);
  ASSERT_LT(d0, 0.10);
  ASSERT_GT(to_reading(whole), d0 - 0.0005) << "the fixture: at the look's end the panel is no nearer";
  ASSERT_LT(to_reading(half), d0 - 0.01) << "the fixture: on the way it is";
  const mpc::World world = world_of({wb::Box{f.cell.name, f.cell.pose.translation(), f.cell.size, 0.0},
                                     wb::Box{reading.name, reading.pose.translation(), reading.size, 0.0}});
  medium::ClosedLoopOptions o;
  o.timeout_s = 120.0;
  mpc::KinematicClosedLoop plant(f.start, rig.medium->problem().limits().breakaway);
  medium::ClosedLoopStepper stepper(*rig.mpc, *rig.medium, rig.mpc_config, rig.posture, straight_route(0.0, 8.0), {8.0, 0.0, 0.0},
                                 plant, world, primitives(), o);
  stepper.set_worker_inputs(f.inputs);
  double nearest = d0;
  for (int k = 0; k < 100; ++k) {
    ASSERT_TRUE(stepper.step_backing_off(0.15, 0.2, 0.3));
    nearest = std::min(nearest, to_reading(plant.state()));
  }
  EXPECT_GT(nearest, d0 - 0.002);
  EXPECT_FALSE(stepper.backing_off());
  EXPECT_NE(stepper.backoff_refusal().find("no swing: obstacle: perceived/2 (panel)"), std::string::npos) << stepper.backoff_refusal();
  EXPECT_LT((plant.state() - f.start).cwiseAbs().maxCoeff(), 1e-9);
}

namespace
{
// A plant whose base does not answer a backward command (something unseen behind it, wheels that slip)
class StuckBasePlant : public mpc::KinematicClosedLoop
{
public:
  using mpc::KinematicClosedLoop::KinematicClosedLoop;
  void step(const mpc::Control & command, const mpc::CycleOutput & cycle, double t, double dt) override
  {
    mpc::Control stuck = command;
    stuck(0) = std::max(0.0, command(0));
    mpc::KinematicClosedLoop::step(stuck, cycle, t, dt);
  }
};
}  // namespace

TEST(ClosedLoop, ABackOffThatMakesNoWayEnds)
{
  // the base is commanded back and does not move. After 1 s without a centimetre of way the
  // back-off ends ("stalled"); before, it went on to the goal's deadline. A back-off that moves is not ended by it
  Rig rig(medium::load_medium_config(share() + "/config/medium.yaml"));
  const mpc::State start = state(0.0, 0.0, 0.0, pose("carry"));
  medium::ClosedLoopOptions o;
  o.timeout_s = 120.0;
  StuckBasePlant plant(start, rig.medium->problem().limits().breakaway);
  medium::ClosedLoopStepper stepper(*rig.mpc, *rig.medium, rig.mpc_config, rig.posture, straight_route(0.0, 8.0), {8.0, 0.0, 0.0},
                                 plant, mpc::World{}, primitives(), o);
  stepper.set_worker_inputs(medium::WorkerPlanInputs{});
  int alive = 0;
  for (int k = 0; k < 400; ++k) {
    ASSERT_TRUE(stepper.step_backing_off(0.15));
    if (!stepper.backing_off()) break;
    ++alive;
  }
  EXPECT_GE(alive, 50);   // 1 s of trying
  EXPECT_LT(alive, 100);  // and the braking of the command
  ASSERT_FALSE(stepper.backing_off());
  EXPECT_EQ(stepper.backoff_refusal(), "stalled");
  EXPECT_EQ(stepper.last_command().head<2>().norm(), 0.0);
}

TEST(ClosedLoop, ABackOffKeepsToTheEnvelopesSpeed)
{
  // a configured back-off speed above the envelope's is the envelope's
  Rig rig(medium::load_medium_config(share() + "/config/medium.yaml"));
  const double v_max = rig.medium->problem().limits().v_max;
  const mpc::State start = state(0.0, 0.0, 0.0, pose("carry"));
  medium::ClosedLoopOptions o;
  o.timeout_s = 120.0;
  mpc::KinematicClosedLoop plant(start, rig.medium->problem().limits().breakaway);
  medium::ClosedLoopStepper stepper(*rig.mpc, *rig.medium, rig.mpc_config, rig.posture, straight_route(0.0, 8.0), {8.0, 0.0, 0.0},
                                 plant, mpc::World{}, primitives(), o);
  stepper.set_worker_inputs(medium::WorkerPlanInputs{});
  for (int k = 0; k < 500; ++k) {
    ASSERT_TRUE(stepper.step_backing_off(5.0 * v_max));
    ASSERT_TRUE(stepper.backing_off()) << k;
    EXPECT_GE(stepper.last_command()(0), -v_max - 1e-9) << k;
  }
  EXPECT_NEAR(stepper.last_command()(0), -v_max, 1e-9);
}

TEST(ClosedLoop, ABackOffDoesNotLeaveMediumPlansToCatchUp)
{
  // the medium planner's schedule stands still while the robot backs off; a back-off of 2 s was
  // followed by a medium plan on every tick until the schedule caught up (5 at 2.5 Hz). One plan, at once
  Rig rig(medium::load_medium_config(share() + "/config/medium.yaml"));
  rig.medium->set_solve_cap_s(10.0);
  const mpc::State start = state(0.0, 0.0, 0.0, pose("carry"));
  medium::ClosedLoopOptions o;
  o.timeout_s = 120.0;
  o.fixed_latency_s = 0.14;
  mpc::KinematicClosedLoop plant(start, rig.medium->problem().limits().breakaway);
  medium::ClosedLoopStepper stepper(*rig.mpc, *rig.medium, rig.mpc_config, rig.posture, straight_route(0.0, 8.0), {8.0, 0.0, 0.0},
                                 plant, mpc::World{}, primitives(), o);
  stepper.set_worker_inputs(medium::WorkerPlanInputs{});
  ASSERT_TRUE(stepper.step());
  ASSERT_EQ(stepper.result().medium_cycles, 1);
  for (int k = 0; k < 100; ++k) ASSERT_TRUE(stepper.step_backing_off(0.15));  // 2 s
  ASSERT_EQ(stepper.result().medium_cycles, 1);
  for (int k = 0; k < 5; ++k) ASSERT_TRUE(stepper.step());  // 0.1 s: less than a medium period
  EXPECT_EQ(stepper.result().medium_cycles, 2);
}

TEST(ClosedLoop, ABackOffTheGuardRefusesIsAHold)
{
  // the stop check is asked about the back-off's command as about every command; its refusal sends the hold
  Rig rig(medium::load_medium_config(share() + "/config/medium.yaml"));
  const mpc::State start = state(0.0, 0.0, 0.0, pose("carry"));
  medium::ClosedLoopOptions o;
  o.timeout_s = 120.0;
  int asked = 0;
  double asked_v = 0.0;
  o.command_guard = [&](double, const mpc::State &, const mpc::CycleOutput & out) {
    ++asked;
    asked_v = out.command(0);
    return false;
  };
  mpc::KinematicClosedLoop plant(start, rig.medium->problem().limits().breakaway);
  medium::ClosedLoopStepper stepper(*rig.mpc, *rig.medium, rig.mpc_config, rig.posture, straight_route(0.0, 8.0), {8.0, 0.0, 0.0},
                                 plant, mpc::World{}, primitives(), o);
  stepper.set_worker_inputs(medium::WorkerPlanInputs{});
  for (int k = 0; k < 50; ++k) ASSERT_TRUE(stepper.step_backing_off(0.15));
  EXPECT_EQ(asked, 50);
  EXPECT_LT(asked_v, 0.0);  // it was asked about the backward command
  EXPECT_FALSE(stepper.backing_off());
  EXPECT_EQ(stepper.backoff_refusal(), "stop_check");
  EXPECT_NEAR(plant.state()(0), 0.0, 1e-9);
}

TEST(ClosedLoop, StepperContinuesFromItsStartTime)
{
  // a mission's next goal starts at the plant's clock (its commands are stamped with it): the cycles run from
  // start_time_s and the timeout counts from there
  const mpc::Route route({Eigen::Vector2d(2.8, 0.0), Eigen::Vector2d(3.0, 0.0), Eigen::Vector2d(3.0, 5.0)});
  const mpc::State start = state(2.8, 0.0, 0.0, pose("carry"));
  const mpc::World world = world_of({wall(0.5, 2.475, 1.1, 1.3), wall(3.525, 5.5, 1.1, 1.3)});
  Rig rig;
  rig.medium->set_solve_cap_s(10.0);
  medium::ClosedLoopOptions o;
  o.timeout_s = 90.0;
  o.fixed_latency_s = 0.14;
  o.start_time_s = 40.0;
  mpc::KinematicClosedLoop plant(start, rig.medium->problem().limits().breakaway);
  medium::ClosedLoopStepper stepper(*rig.mpc, *rig.medium, rig.mpc_config, rig.posture, route, {3.0, 5.0, M_PI / 2}, plant, world,
                                 primitives(), o);
  EXPECT_DOUBLE_EQ(stepper.time(), 40.0);
  while (stepper.step()) {
  }
  EXPECT_TRUE(stepper.result().reached) << stepper.result().end_status;
  EXPECT_GT(stepper.result().time_s, 40.0);
  EXPECT_LT(stepper.result().time_s, 40.0 + 90.0);
}

namespace
{
// Records every command and cycle status the plant received, for the hold tests.
struct Recording : mpc::KinematicClosedLoop
{
  using mpc::KinematicClosedLoop::KinematicClosedLoop;
  std::vector<mpc::Control> received;
  std::vector<mpc::CycleStatus> statuses;
  void step(const mpc::Control & command, const mpc::CycleOutput & cycle, double t, double dt) override
  {
    received.push_back(command);
    statuses.push_back(cycle.status);
    mpc::KinematicClosedLoop::step(command, cycle, t, dt);
  }
};

medium::ClosedLoopOptions deterministic(double timeout_s)
{
  medium::ClosedLoopOptions o;
  o.timeout_s = timeout_s;
  o.fixed_latency_s = 0.14;
  return o;
}

const mpc::Route & straight_route()
{
  static const mpc::Route route({Eigen::Vector2d(2.8, 0.0), Eigen::Vector2d(3.0, 0.0), Eigen::Vector2d(3.0, 5.0)});
  return route;
}

const mpc::World & straight_world()
{
  static const mpc::World world = world_of({wall(0.5, 2.475, 1.1, 1.3), wall(3.525, 5.5, 1.1, 1.3)});
  return world;
}
}  // namespace

TEST(ClosedLoop, HoldingAfterCompletionAdvancesTimeWithoutSolving)
{
  // After a goal ends the executor keeps the plant clock running with solver-free holding ticks; the
  // goal's result stays as it ended
  Rig rig;
  rig.medium->set_solve_cap_s(10.0);
  Recording plant(state(0.0, 0.0, 0.0, pose("carry")), rig.medium->problem().limits().breakaway);
  medium::ClosedLoopStepper stepper(*rig.mpc, *rig.medium, rig.mpc_config, rig.posture,
                                 mpc::Route::stationary(Eigen::Vector2d(0.0, 0.0), M_PI / 2), {0.0, 0.0, M_PI / 2},
                                 plant, world_of({}), primitives(), deterministic(12.0));
  while (stepper.step()) {
  }
  ASSERT_TRUE(stepper.result().reached) << stepper.result().end_status;
  const medium::ClosedLoopResult ended = stepper.result();
  const long solved = stepper.mpc_cycles_stepped();
  const double t0 = stepper.time();
  for (int k = 0; k < 50; ++k) EXPECT_TRUE(stepper.step_holding());
  EXPECT_NEAR(stepper.time(), t0 + 50 * 0.02, 1e-9);
  EXPECT_EQ(stepper.mpc_cycles_stepped(), solved);  // no QP
  EXPECT_EQ(stepper.result().mpc_cycles, ended.mpc_cycles);
  EXPECT_EQ(stepper.result().time_s, ended.time_s);
  EXPECT_TRUE(stepper.done());
  EXPECT_EQ(stepper.last_status(), mpc::CycleStatus::Holding);
  EXPECT_EQ(plant.statuses.back(), mpc::CycleStatus::Holding);
  EXPECT_LT(plant.received.back().norm(), 1e-9);  // braked to rest, the arm's hold finished
  EXPECT_FALSE(stepper.step());                    // still ended for step()
}

TEST(ClosedLoop, NewGoalAfterIdleGetsItsOwnTimeout)
{
  // A completes, the executor idles past A's timeout, B arrives and still gets its own full interval on the one
  // continuing clock; B's result counts only B's cycles
  Rig rig;
  rig.medium->set_solve_cap_s(10.0);
  mpc::KinematicClosedLoop plant(state(0.0, 0.0, 0.0, pose("carry")), rig.medium->problem().limits().breakaway);
  medium::ClosedLoopStepper stepper(*rig.mpc, *rig.medium, rig.mpc_config, rig.posture,
                                 mpc::Route::stationary(Eigen::Vector2d(0.0, 0.0), 0.0), {0.0, 0.0, 0.0}, plant,
                                 world_of({}), primitives(), deterministic(8.0));
  while (stepper.step()) {
  }
  ASSERT_TRUE(stepper.result().reached) << stepper.result().end_status;
  while (stepper.time() < 10.0) stepper.step_holding();
  const double adopted_at = stepper.time();
  stepper.adopt_route(mpc::Route::stationary(Eigen::Vector2d(0.0, 0.0), M_PI / 2), {0.0, 0.0, M_PI / 2}, 7, true);
  EXPECT_FALSE(stepper.done());
  EXPECT_EQ(stepper.route_id(), 7u);
  int cycles = 0;
  while (stepper.step()) ++cycles;
  EXPECT_TRUE(stepper.result().reached) << stepper.result().end_status << " at " << stepper.result().time_s;
  EXPECT_FALSE(stepper.timed_out());
  EXPECT_GT(stepper.result().time_s, adopted_at);
  EXPECT_EQ(stepper.result().mpc_cycles, cycles + 1);  // the cycle that ends it is counted
  EXPECT_LT(std::abs(std::remainder(stepper.result().final_state(2) - M_PI / 2, 2.0 * M_PI)), mpc::kGoalYawRad);
}

TEST(ClosedLoop, AbsoluteDeadlineCountsTimeSpentPlanning)
{
  // a finite deadline from the goal manager (accepted at, plus the timeout) includes the time the search took
  Rig rig;
  rig.medium->set_solve_cap_s(10.0);
  mpc::KinematicClosedLoop plant(state(2.8, 0.0, 0.0, pose("carry")), rig.medium->problem().limits().breakaway);
  medium::ClosedLoopStepper stepper(*rig.mpc, *rig.medium, rig.mpc_config, rig.posture,
                                 mpc::Route::stationary(Eigen::Vector2d(2.8, 0.0), 0.0), {2.8, 0.0, 0.0}, plant,
                                 straight_world(), primitives(), deterministic(90.0));
  for (int k = 0; k < 25; ++k) stepper.step_holding();
  stepper.adopt_route(straight_route(), {3.0, 5.0, M_PI / 2}, 2, true, stepper.time() + 0.3);
  int cycles = 0;
  while (stepper.step()) ++cycles;
  EXPECT_TRUE(stepper.timed_out());
  EXPECT_FALSE(stepper.result().reached);
  EXPECT_LE(cycles, 16);
}

TEST(ClosedLoop, HoldBrakesFromTheLastSentCommandAndRearmsTheSameGoal)
{
  // the hold starts from the command the plant last received: the base at the envelope's braking limits, the arm's
  // velocities to zero; a same-goal route afterwards continues the goal (its cycles and deadline kept)
  Rig rig;
  rig.medium->set_solve_cap_s(10.0);
  Recording plant(state(2.8, 0.0, 0.0, pose("carry")), rig.medium->problem().limits().breakaway);
  medium::ClosedLoopStepper stepper(*rig.mpc, *rig.medium, rig.mpc_config, rig.posture, straight_route(), {3.0, 5.0, M_PI / 2},
                                 plant, straight_world(), primitives(), deterministic(90.0));
  for (int k = 0; k < 150; ++k) ASSERT_TRUE(stepper.step());
  const mpc::Control moving = plant.received.back();
  ASSERT_GT(moving.head<2>().norm(), 0.05);
  const int cycles = stepper.result().mpc_cycles;
  const auto & l = rig.medium->problem().limits();
  mpc::Control previous = moving;
  for (int k = 0; k < 150; ++k) {
    stepper.step_holding();
    const mpc::Control & sent = plant.received.back();
    EXPECT_EQ(plant.statuses.back(), mpc::CycleStatus::Holding);
    EXPECT_LE(std::abs(sent(0)), std::abs(previous(0)) + 1e-12) << "tick " << k;
    if (sent(0) != 0.0)  // below the dead band the brake ends at zero
      EXPECT_GE(std::abs(sent(0)), std::abs(previous(0)) - l.decel * 0.02 - 1e-9) << "tick " << k;
    EXPECT_LE(std::abs(sent(1)), std::abs(previous(1)) + 1e-12) << "tick " << k;
    for (int j = 2; j < 8; ++j) EXPECT_LE(std::abs(sent(j)), std::abs(moving(j)) + 1e-12) << "tick " << k;
    EXPECT_EQ(stepper.last_command(), sent);
    EXPECT_EQ(rig.mpc->last_command(), sent);  // the MPC's history has the command actually sent
    previous = sent;
  }
  EXPECT_LT(plant.received.back().norm(), 1e-9);
  EXPECT_EQ(stepper.result().mpc_cycles, cycles);
  EXPECT_THROW(stepper.adopt_route(straight_route(), {3.0, 5.0, M_PI / 2}, 1, false, std::nan("")), std::invalid_argument);
  // the rest of the route from the robot, as a route planner's replan (the stepper's route update)
  const double s_robot = straight_route().project_range(plant.state().head<2>(), 0.0, straight_route().length()).s;
  std::vector<Eigen::Vector2d> points{plant.state().head<2>()};
  double s = 0.0;
  for (size_t i = 0; i < straight_route().points().size(); ++i) {
    if (i > 0) s += (straight_route().points()[i] - straight_route().points()[i - 1]).norm();
    if (s > s_robot + 0.05) points.push_back(straight_route().points()[i]);
  }
  stepper.adopt_route(mpc::Route(points), {3.0, 5.0, M_PI / 2}, 2, false);
  while (stepper.step()) {
  }
  EXPECT_TRUE(stepper.result().reached) << stepper.result().end_status;
  EXPECT_GT(stepper.result().mpc_cycles, cycles);
  EXPECT_EQ(stepper.result().route_updates, 1);
}

TEST(ClosedLoop, CommandGuardReplacesTheProposedOutputWithAHold)
{
  // the command-boundary hook: a refusal or an exception sends the controlled hold (status Blocked, never the plan
  // the MPC proposed) and the MPC's command history records what was sent
  Rig rig;
  rig.medium->set_solve_cap_s(10.0);
  int calls = 0;
  medium::ClosedLoopOptions o = deterministic(90.0);
  o.command_guard = [&calls](double, const mpc::State &, const mpc::CycleOutput &) {
    ++calls;
    if (calls == 160) throw std::runtime_error("guard check failed");
    return calls < 150;
  };
  Recording plant(state(2.8, 0.0, 0.0, pose("carry")), rig.medium->problem().limits().breakaway);
  medium::ClosedLoopStepper stepper(*rig.mpc, *rig.medium, rig.mpc_config, rig.posture, straight_route(), {3.0, 5.0, M_PI / 2},
                                 plant, straight_world(), primitives(), o);
  for (int k = 0; k < 220; ++k) ASSERT_TRUE(stepper.step()) << k;
  ASSERT_EQ(plant.statuses.size(), 220u);
  for (size_t k = 0; k < 149; ++k) EXPECT_NE(plant.statuses[k], mpc::CycleStatus::Blocked) << k;
  for (size_t k = 149; k < 220; ++k) {
    EXPECT_EQ(plant.statuses[k], mpc::CycleStatus::Blocked) << k;
    EXPECT_LE(std::abs(plant.received[k](0)), std::abs(plant.received[k - 1](0)) + 1e-12) << k;
  }
  EXPECT_LT(plant.received.back().head<2>().norm(), 1e-9);
  EXPECT_EQ(rig.mpc->last_command(), plant.received.back());
  EXPECT_EQ(stepper.last_status(), mpc::CycleStatus::Blocked);
  EXPECT_EQ(stepper.result().end_status, mpc::to_string(plant.statuses.back()));  // the sent status
}

TEST(ClosedLoop, AGuardRefusalReportsTheSentStatusAndNoExecutedSlack)
{
  // Execution evidence describes what was sent. Refused Ok proposals with slack beside a crate
  // 0.02 m from the base are neither executed slacked plans nor the result's end status.
  Rig rig;
  rig.medium->set_solve_cap_s(10.0);
  const mpc::State initial = state(0.0, 0.0, 0.0, rig.posture.comfort);
  mpc::CollisionModel collision(primitives(), rig.mpc_config.collision);
  auto crate_at = [](double y) {
    return world_of({wb::Box{"crate", Eigen::Vector3d(0.5, y, 0.25), Eigen::Vector3d(0.6, 0.2, 0.5), 0.0}});
  };
  const double extent = 0.9 - collision.nearest(initial, crate_at(-1.0).at(0.0, 0.0))->distance;
  const mpc::World world = crate_at(-(extent + 0.02 + 0.1));
  medium::ClosedLoopOptions o = deterministic(3.0);
  o.medium = false;
  int refused_slacked = 0;
  o.command_guard = [&](double, const mpc::State &, const mpc::CycleOutput & out) {
    if (out.status == mpc::CycleStatus::Ok && out.max_slack > 1e-3) ++refused_slacked;
    return false;
  };
  Recording plant(initial, rig.medium->problem().limits().breakaway);
  medium::ClosedLoopStepper stepper(*rig.mpc, *rig.medium, rig.mpc_config, rig.posture,
                                 mpc::Route({Eigen::Vector2d(0.0, 0.0), Eigen::Vector2d(5.0, 0.0)}), {5.0, 0.0, 0.0},
                                 plant, world, primitives(), o);
  for (int k = 0; k < 10; ++k) ASSERT_TRUE(stepper.step());
  ASSERT_GT(refused_slacked, 0);
  EXPECT_EQ(stepper.result().executed_slack_plans, 0);
  EXPECT_EQ(stepper.result().max_executed_slack_m, 0.0);
  EXPECT_EQ(stepper.result().end_status, "blocked");
  EXPECT_EQ(plant.statuses.back(), mpc::CycleStatus::Blocked);
}

TEST(ClosedLoop, ASnapshotMaterializesTheLiveSummariesWithoutEndingTheGoal)
{
  // A goal superseded or expired while running is archived from snapshot(), which carries the side
  // and followed-infeasible summaries that finish() would materialize; result() keeps them only after finish()
  Rig rig;
  rig.medium->set_solve_cap_s(10.0);
  const mpc::Route route({Eigen::Vector2d(2.8, 0.0), Eigen::Vector2d(3.0, 0.0), Eigen::Vector2d(3.0, 5.0)});
  medium::ClosedLoopOptions o = deterministic(90.0);
  mpc::KinematicClosedLoop plant(state(2.8, 0.0, 0.0, pose("carry")), rig.medium->problem().limits().breakaway);
  medium::ClosedLoopStepper stepper(*rig.mpc, *rig.medium, rig.mpc_config, rig.posture, route, {3.0, 5.0, M_PI / 2}, plant,
                                 world_of({wall(0.5, 2.475, 1.1, 1.3), wall(3.525, 5.5, 1.1, 1.3)}), primitives(), o);
  std::vector<medium::ClosedLoopResult> snapshots;
  while (stepper.step()) snapshots.push_back(stepper.snapshot());
  const auto & final = stepper.result();
  ASSERT_TRUE(final.reached);
  ASSERT_FALSE(final.side_sequence.empty()) << "the fixture needs a side choice";
  const auto & late = snapshots[snapshots.size() * 9 / 10];
  EXPECT_FALSE(late.side_sequence.empty());
  EXPECT_EQ(late.first_side, final.first_side);
  ASSERT_LE(late.side_sequence.size(), final.side_sequence.size());
  for (std::size_t i = 0; i < late.side_sequence.size(); ++i) EXPECT_EQ(late.side_sequence[i], final.side_sequence[i]);
  EXPECT_LE(late.homotopy_switches_after_first, final.homotopy_switches_after_first);
  EXPECT_EQ(stepper.snapshot().side_sequence, final.side_sequence);  // after finish(): the finished result
}

TEST(ClosedLoop, HoldTicksRecordTheStreamedArmReferenceInTheDelayHistory)
{
  // A plant streaming its own arm reference (here a constant 0.05 rad/s) reports it through
  // previous_arm_velocity(); every interval the MPC's delay history records during the solver-free hold carries it, not
  // the executor's nominal ramp
  struct Streaming : Recording
  {
    using Recording::Recording;
    std::optional<Eigen::Matrix<double, 6, 1>> previous_arm_velocity() const override
    {
      return Eigen::Matrix<double, 6, 1>::Constant(0.05);
    }
  };
  Rig rig;
  rig.medium->set_solve_cap_s(10.0);
  Streaming plant(state(2.8, 0.0, 0.0, pose("carry")), rig.medium->problem().limits().breakaway);
  medium::ClosedLoopStepper stepper(*rig.mpc, *rig.medium, rig.mpc_config, rig.posture, straight_route(), {3.0, 5.0, M_PI / 2},
                                 plant, straight_world(), primitives(), deterministic(90.0));
  for (int k = 0; k < 60; ++k) ASSERT_TRUE(stepper.step());
  const double hold_start = stepper.time();
  for (int k = 0; k < 15; ++k) ASSERT_TRUE(stepper.step_holding());
  int checked = 0;
  for (const auto & sent : rig.mpc->sent_history()) {
    if (sent.t < hold_start - 1e-9) continue;
    EXPECT_TRUE(sent.u.tail<6>().isApprox(Eigen::Matrix<double, 6, 1>::Constant(0.05))) << "interval at " << sent.t;
    ++checked;
  }
  EXPECT_GE(checked, 10);  // the history keeps only its delay window
}

TEST(ClosedLoop, TheHoldsArmStopIsCheckedAgainstTheObstacles)
{
  // The arm panning at 0.5 rad/s with a box 0.10 m beside the panel. The nominal constant-deceleration
  // stop drove the ideal plant 7 mm into the box; the hold now executes safe_arm_hold's stop (here a faster one) and
  // keeps the clearance it reports
  Rig rig;
  const mpc::CollisionModel collision(primitives(), rig.mpc_config.collision);
  const mpc::State start = state(0.0, 0.0, 0.0, pose("carry"));
  auto box = [](double y) {
    return world_of({wb::Box{"box", Eigen::Vector3d(0.0, y, 1.3), Eigen::Vector3d(2.0, 0.2, 0.6), 0.0}});
  };
  const double at = collision.clearance_with_joints({start}, start.tail<6>(), 0.1, 0.0, box(1.0));
  const mpc::World world = box(1.0 - (at - 0.10));
  mpc::Control previous = mpc::Control::Zero();
  previous(2) = 0.5;
  const auto checked = mpc::safe_arm_hold(collision, world, 10.1, start, previous.tail<6>(),
                                          rig.medium->problem().limits());
  ASSERT_GT(checked.decel_factor, 1.0) << "the fixture needs a stop the obstacle makes faster";
  mpc::KinematicClosedLoop plant(start, rig.medium->problem().limits().breakaway);
  medium::ClosedLoopOptions o;
  o.start_time_s = 10.1;
  o.initial_command = previous;
  medium::ClosedLoopStepper stepper(*rig.mpc, *rig.medium, rig.mpc_config, rig.posture, straight_route(0.0, 2.0),
                                 {2.0, 0.0, 0.0}, plant, world, primitives(), o);
  double worst = std::numeric_limits<double>::infinity();
  for (int k = 0; k < 60; ++k) {
    ASSERT_TRUE(stepper.step_holding());
    worst = std::min(worst, collision.clearance_with_joints({plant.state()}, plant.state().tail<6>(), 0.1, 0.0, world));
  }
  EXPECT_GT(worst, 0.0);
  EXPECT_GE(worst, checked.clearance_m - 0.01);  // the executed stop is the checked one, up to the 20 ms discretization
  EXPECT_LT(plant.executed().tail<6>().cwiseAbs().maxCoeff(), 1e-9);  // and it ended at rest
}

TEST(ClosedLoop, TheEmergencyHoldExecutesItsCheckedStop)
{
  // A forward wall and a small box at the panel's corner make safe_arm_hold choose the emergency
  // Hermite, which pans forward and returns to the start. Sampling its derivative per tick went 1.9 mm into the corner
  // box; the interval velocities of the checked profile keep its clearance and end where it ends.
  Rig rig;
  const mpc::CollisionModel collision(primitives(), rig.mpc_config.collision);
  const mpc::State initial = state(0.0, 0.0, 0.0, pose("carry"));
  const auto panel = mpc::link_pose(mpc::link_index("panel"), initial);
  const auto dims = primitives().back().dims;
  Eigen::Vector3d lo = Eigen::Vector3d::Constant(std::numeric_limits<double>::infinity()), hi = -lo;
  for (int a : {-1, 1})
    for (int b : {-1, 1})
      for (int c : {-1, 1}) {
        const Eigen::Vector3d q = panel * Eigen::Vector3d(a * dims.x(), b * dims.y(), c * dims.z());
        lo = lo.cwiseMin(q);
        hi = hi.cwiseMax(q);
      }
  auto wall = [](double y) {
    return world_of({wb::Box{"forward", Eigen::Vector3d(0.0, y, 1.3), Eigen::Vector3d(2.0, 0.2, 0.6), 0.0}});
  };
  const double distance = collision.clearance_with_joints({initial}, initial.tail<6>(), 0.1, 0.0, wall(1.0));
  mpc::Control previous = mpc::Control::Zero();
  previous(2) = 0.5;
  int emergencies = 0;
  for (double forward : {0.002, 0.004, 0.006, 0.008, 0.01, 0.015, 0.02, 0.03}) {
    for (double gap : {0.0005, 0.001, 0.0015, 0.002}) {
      const mpc::World world = world_of({
        wb::Box{"forward", Eigen::Vector3d(0.0, 1.0 - (distance - forward), 1.3), Eigen::Vector3d(2.0, 0.2, 0.6), 0.0},
        wb::Box{"corner", Eigen::Vector3d(hi.x() + 0.01 + gap, hi.y() - 0.02, 0.5 * (lo.z() + hi.z())),
                 Eigen::Vector3d(0.02, 0.04, 0.2), 0.0}});
      const auto checked = mpc::safe_arm_hold(collision, world, 10.1, initial, previous.tail<6>(),
                                              rig.medium->problem().limits());
      if (std::isfinite(checked.decel_factor) || checked.clearance_m < 0.0) continue;
      ++emergencies;
      Rig fresh;  // a new MPC per case: its command history is monotonic in time
      mpc::State preceding = initial;  // arrive at the fixture's state under the preceding command
      preceding(3) -= previous(2) * 0.02;
      mpc::KinematicClosedLoop plant(preceding, rig.medium->problem().limits().breakaway);
      mpc::CycleOutput moving;
      moving.status = mpc::CycleStatus::Ok;
      moving.command = previous;
      plant.step(previous, moving, 10.08, 0.02);
      medium::ClosedLoopOptions o;
      o.start_time_s = 10.1;
      o.initial_command = previous;
      medium::ClosedLoopStepper stepper(*fresh.mpc, *fresh.medium, fresh.mpc_config, fresh.posture, straight_route(0.0, 2.0),
                                     {2.0, 0.0, 0.0}, plant, world, primitives(), o);
      double worst = std::numeric_limits<double>::infinity();
      for (int k = 0; k < 10; ++k) {
        ASSERT_TRUE(stepper.step_holding());
        worst = std::min(worst, collision.clearance_with_joints({plant.state()}, plant.state().tail<6>(), 0.1, 0.0, world));
      }
      EXPECT_GE(worst, 0.0) << "forward " << forward << " gap " << gap;
      EXPECT_NEAR(plant.state()(3), initial(3), 1e-9) << "the Hermite returns to its start";
    }
  }
  ASSERT_GT(emergencies, 0) << "the fixture needs an emergency stop";
}

TEST(ClosedLoop, StepperSaysItTimedOut)
{
  const mpc::Route route({Eigen::Vector2d(2.8, 0.0), Eigen::Vector2d(3.0, 0.0), Eigen::Vector2d(3.0, 5.0)});
  Rig rig;
  rig.medium->set_solve_cap_s(10.0);
  medium::ClosedLoopOptions o;
  o.timeout_s = 0.5;
  o.fixed_latency_s = 0.14;
  mpc::KinematicClosedLoop plant(state(2.8, 0.0, 0.0, pose("carry")), rig.medium->problem().limits().breakaway);
  medium::ClosedLoopStepper stepper(*rig.mpc, *rig.medium, rig.mpc_config, rig.posture, route, {3.0, 5.0, M_PI / 2}, plant,
                                 world_of({}), primitives(), o);
  while (stepper.step()) {
  }
  EXPECT_TRUE(stepper.timed_out());
  EXPECT_FALSE(stepper.result().reached);
}
