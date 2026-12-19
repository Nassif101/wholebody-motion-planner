// The planner on the test bed's plant: each destination's route planned by the lattice planner, one executor holding
// the robot while idle, while planning or after a goal ended, and the goal manager deciding every goal's outcome.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <functional>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include <site_testbed/paths.hpp>
#include <site_testbed/plant.hpp>
#include <site_testbed/scenario.hpp>

#include "wholebody/json.hpp"
#include "wholebody/mpc/formulation.hpp"
#include "wholebody/paths.hpp"
#include "wholebody/planner/routing_inputs.hpp"
#include "wholebody/routing/footprint.hpp"
#include "wholebody/routing/search.hpp"
#include "wholebody/testbed/planner_controller.hpp"

namespace tb = site_testbed;
namespace wb = wholebody;
namespace wt = wholebody::testbed;
using wb::planner::GoalAction;
using wb::planner::GoalEventKind;
using wb::planner::GoalState;

namespace
{
constexpr double kTickS = 0.02;

std::string read(const std::string & path)
{
  std::ifstream in(path);
  std::stringstream text;
  text << in.rdbuf();
  return text.str();
}

// The planner over the plant of a scenario, driven cycle by cycle: the start perturbed by the seed, every goal with a
// 60 s timeout.
struct OnThePlant
{
  OnThePlant(const std::string & name, tb::PlantMode mode, wb::PlannerConfig config = wt::testbed_config(),
             std::optional<tb::Pose2> start = std::nullopt, uint64_t seed = 1, bool all_known = false)
  : scenario(tb::ScenarioCatalog().get(name)), profile(tb::load_profile(tb::data_dir() + "/robot/profile.yaml"))
  {
    if (all_known)
      for (auto & o : scenario.obstacles) o.known = true;
    begin = tb::perturbed_start(start ? *start : scenario.start, seed);
    plant = std::make_unique<tb::Plant>(profile, tb::site_model_path(scenario), mode);
    plant->reset(tb::to_setup(scenario), begin, tb::start_joints(scenario, profile), seed);
    sim = std::make_unique<tb::SimRobot>(*plant, nullptr);
    robot = std::make_unique<wt::SimRobotAdapter>(*sim);
    config.goal_timeout_s = 60.0;
    planner = std::make_unique<wb::Planner>(config, wt::known_map(scenario), *robot);
  }
  wb::routing::Pose2 ahead(double distance, double lateral = 0.0) const
  {
    const double c = std::cos(begin.yaw), s = std::sin(begin.yaw);
    return {begin.x + distance * c - lateral * s, begin.y + distance * s + lateral * c, begin.yaw};
  }
  void step()
  {
    planner->step();
    for (auto & e : planner->take_goal_events()) events.push_back(std::move(e));
  }
  // steps until `done` holds or the clock passes `limit_s`; whether it held
  bool until(double limit_s, const std::function<bool()> & done)
  {
    while (planner->time() < limit_s) {
      if (done()) return true;
      step();
    }
    return done();
  }
  GoalState state() const { return planner->goal() ? planner->goal()->state : GoalState::Canceled; }
  std::function<bool()> in(GoalState s) const
  {
    return [this, s] { return state() == s; };
  }
  long count(GoalEventKind kind) const
  {
    return std::count_if(events.begin(), events.end(), [&](const auto & e) { return e.kind == kind; });
  }
  std::string journal() const
  {
    std::string out;
    for (const auto & e : events) out += std::to_string(static_cast<int>(e.kind)) + ":" + e.reason + " ";
    return out;
  }
  double distance_to(const wb::routing::Pose2 & p) const
  {
    return std::hypot(robot->state()(0) - p.x, robot->state()(1) - p.y);
  }
  // the route planner's footprint check on the planner's map
  wb::routing::FootprintChecker checker() const
  {
    const auto inputs = wb::planner::load_routing_inputs(wb::share_dir() + "/config/routing.yaml",
                                                         read(wb::share_dir() + "/robot/mobile_manipulator.urdf"),
                                                         wb::Json::parse(read(wb::share_dir() + "/robot/payload.json")),
                                                         wt::known_map(scenario));
    return wb::routing::FootprintChecker(inputs.grid, inputs.footprint);
  }

  tb::Scenario scenario;
  tb::RobotProfile profile;
  tb::Pose2 begin;
  std::unique_ptr<tb::Plant> plant;
  std::unique_ptr<tb::SimRobot> sim;
  std::unique_ptr<wt::SimRobotAdapter> robot;
  std::unique_ptr<wb::Planner> planner;
  std::vector<wb::planner::GoalEvent> events;
};

wb::PlannerConfig mpc_alone()
{
  wb::PlannerConfig c = wt::testbed_config();
  c.medium = false;
  return c;
}
}  // namespace

TEST(GeneratedRoutes, MpcAloneReachesAGeneratedGoal)
{
  OnThePlant s("v2_open_yard_nav", tb::PlantMode::Ideal, mpc_alone());
  const auto target = s.ahead(2.0);
  ASSERT_EQ(s.planner->submit_goal(target).action, GoalAction::Accepted);
  ASSERT_TRUE(s.until(60.0, s.in(GoalState::Reached))) << s.journal();
  EXPECT_LT(s.distance_to(target), 0.15 + 1e-6);
  EXPECT_EQ(s.count(GoalEventKind::RouteAccepted), 1);
  EXPECT_EQ(s.planner->counts().medium_plans, 0) << "no medium planner";
  EXPECT_GT(s.planner->counts().mpc_cycles, 50);
}

TEST(GeneratedRoutes, MpcAloneTakesAReplacementWhileDriving)
{
  // a replacement while moving: its route is adopted at speed (no medium planner to start over)
  OnThePlant s("v2_open_yard_nav", tb::PlantMode::Ideal, mpc_alone());
  const auto a = s.ahead(3.0), b = s.ahead(1.5, 0.5);
  ASSERT_EQ(s.planner->submit_goal(a).action, GoalAction::Accepted);
  ASSERT_TRUE(s.until(10.0, s.in(GoalState::Tracking))) << s.journal();
  for (int k = 0; k < 75; ++k) s.step();
  ASSERT_EQ(s.state(), GoalState::Tracking);
  ASSERT_EQ(s.planner->submit_goal(b).action, GoalAction::Accepted);
  ASSERT_TRUE(s.until(80.0, s.in(GoalState::Reached))) << s.journal();
  EXPECT_LT(s.distance_to(b), 0.15 + 1e-6);
  EXPECT_EQ(s.count(GoalEventKind::Superseded), 1);
  EXPECT_EQ(s.count(GoalEventKind::Reached), 1);
}

namespace
{
// A goal 3 m behind the robot, facing back along the way it drives: the route starts with a turn in place. Returns how
// far the base had moved when it had turned a quarter turn.
double turn_first(OnThePlant & s)
{
  auto target = s.ahead(-3.0);
  target.yaw = std::remainder(target.yaw + M_PI, 2.0 * M_PI);
  EXPECT_EQ(s.planner->submit_goal(target).action, GoalAction::Accepted);
  double moved_at_quarter = -1.0;
  const bool reached = s.until(60.0, [&] {
    const auto & x = s.robot->state();
    if (moved_at_quarter < 0.0 && std::abs(std::remainder(x(2) - s.begin.yaw, 2.0 * M_PI)) > M_PI / 2)
      moved_at_quarter = std::hypot(x(0) - s.begin.x, x(1) - s.begin.y);
    return s.state() == GoalState::Reached;
  });
  EXPECT_TRUE(reached) << s.journal();
  EXPECT_LT(s.distance_to(target), 0.15 + 1e-6);
  EXPECT_LT(std::abs(std::remainder(s.robot->state()(2) - target.yaw, 2.0 * M_PI)), 0.2);
  return moved_at_quarter;
}
}  // namespace

TEST(GeneratedRoutes, MpcAloneTurnsInPlaceForAGoalBehindIt)
{
  OnThePlant s("v2_open_yard_nav", tb::PlantMode::Ideal, mpc_alone());
  const double moved = turn_first(s);
  EXPECT_GE(moved, 0.0);
  EXPECT_LT(moved, 0.15) << "the turn comes first, in place";
}

TEST(GeneratedRoutes, AGoalBehindTheRobotTurnsInPlaceFirst)
{
  // the medium planner's plan cannot start with a turn on the spot: the route's turn leg runs first, then its drive leg
  OnThePlant s("v2_open_yard_nav", tb::PlantMode::Ideal);
  const double moved = turn_first(s);
  EXPECT_GE(moved, 0.0);
  EXPECT_LT(moved, 0.15);
}

TEST(GeneratedRoutes, TheTurnToDriveHandoffKeepsTheCommand)
{
  // when the turn leg ends and the drive leg starts, the yaw command changes by at most the envelope's yaw
  // deceleration per cycle (1.0 rad/s^2)
  OnThePlant s("v2_open_yard_nav", tb::PlantMode::Ideal);
  auto target = s.ahead(-3.0);
  target.yaw = std::remainder(target.yaw + M_PI, 2.0 * M_PI);
  ASSERT_EQ(s.planner->submit_goal(target).action, GoalAction::Accepted);
  std::vector<double> omega;
  int handoff = -1;
  bool turning = false;
  for (int k = 0; k < 3000 && (handoff < 0 || static_cast<int>(omega.size()) < handoff + 3); ++k) {
    const double before = s.robot->time();
    s.step();
    if (s.robot->time() > before) omega.push_back(s.sim->last_command().omega);
    const wb::mpc::Route * route = s.planner->route();
    if (route && route->is_stationary()) turning = true;
    if (turning && handoff < 0 && route && !route->is_stationary()) handoff = static_cast<int>(omega.size());
  }
  ASSERT_GE(handoff, 1) << "no turn leg and drive leg";
  for (int i = std::max(1, handoff - 1); i < std::min<int>(omega.size(), handoff + 3); ++i)
    EXPECT_LE(std::abs(omega[i] - omega[i - 1]), 1.0 * kTickS + 1e-6) << "cycle " << i << ", the handoff at " << handoff;
}

TEST(GeneratedRoutes, MpcAloneHoldsOnCancel)
{
  OnThePlant s("v2_open_yard_nav", tb::PlantMode::Ideal, mpc_alone());
  ASSERT_EQ(s.planner->submit_goal(s.ahead(3.0)).action, GoalAction::Accepted);
  ASSERT_TRUE(s.until(10.0, s.in(GoalState::Tracking))) << s.journal();
  for (int k = 0; k < 25; ++k) s.step();
  EXPECT_EQ(s.planner->cancel_goal().action, GoalAction::Applied);
  for (int k = 0; k < 100; ++k) {
    s.step();
    ASSERT_EQ(s.planner->last_cycle().status, wb::mpc::CycleStatus::Holding) << "cycle " << k << " after the cancel";
  }
  EXPECT_LT(std::abs(s.plant->true_state().v), 0.01) << "at rest two seconds after the cancel";
  EXPECT_EQ(s.count(GoalEventKind::Canceled), 1);
}

TEST(GeneratedRoutes, CancelHoldsTheRobot)
{
  OnThePlant s("v2_open_yard_nav", tb::PlantMode::Ideal);
  ASSERT_EQ(s.planner->submit_goal(s.ahead(3.0)).action, GoalAction::Accepted);
  ASSERT_TRUE(s.until(10.0, s.in(GoalState::Tracking))) << s.journal();
  for (int k = 0; k < 25; ++k) s.step();
  EXPECT_EQ(s.planner->cancel_goal().action, GoalAction::Applied);
  ASSERT_TRUE(s.planner->goal());
  EXPECT_EQ(s.planner->goal()->state, GoalState::Canceled);
  EXPECT_EQ(s.planner->cancel_goal().action, GoalAction::Rejected) << "nothing left to cancel";
  const double canceled_at = s.planner->time();
  for (int k = 0; k < 10; ++k) {
    s.step();
    ASSERT_EQ(s.planner->last_cycle().status, wb::mpc::CycleStatus::Holding) << "cycle " << k << " after the cancel";
  }
  EXPECT_NEAR(s.planner->time(), canceled_at + 10 * kTickS, 1e-6) << "the clock goes on while the robot holds";
  EXPECT_EQ(s.planner->route(), nullptr);
  EXPECT_EQ(s.events.back().kind, GoalEventKind::Canceled);
}

TEST(GeneratedRoutes, RealisticPlantHoldsBaseAndArmWhileAReplacementIsPlanned)
{
  // a replacement while moving sends the executor's hold: the base and the arm come to rest during planning instead of
  // finishing the old plan's stream; the replacement then executes
  wb::PlannerConfig c = wt::testbed_config();
  c.search_budget.expansions = 1;  // a slow search on purpose: the hold lasts long enough to observe rest
  OnThePlant s("v2_open_yard_nav", tb::PlantMode::Realistic, c, std::nullopt, 2);
  ASSERT_EQ(s.planner->submit_goal(s.ahead(3.0)).action, GoalAction::Accepted);
  ASSERT_TRUE(s.until(10.0, s.in(GoalState::Tracking))) << s.journal();
  for (int k = 0; k < 100; ++k) s.step();
  ASSERT_GT(std::abs(s.plant->true_state().v), 0.05);
  // behind the robot: the search needs a turn-around, so with one Smac iteration per cycle it spans many cycles
  ASSERT_EQ(s.planner->submit_goal(s.ahead(-4.0)).action, GoalAction::Accepted);
  double speed = 0.0, arm = 0.0;
  int held = 0;
  while (s.planner->time() < 40.0) {
    s.step();
    if (s.state() != GoalState::Planning) break;
    if (++held < 50) continue;  // the braking time
    speed = std::max(speed, std::abs(s.plant->true_state().v));
    arm = std::max(arm, s.plant->true_state().qd.cwiseAbs().maxCoeff());
  }
  ASSERT_GT(held, 80) << "the replacement's search was too short to observe the hold";
  EXPECT_LT(speed, 0.01);
  EXPECT_LT(arm, 0.01);
  ASSERT_TRUE(s.until(90.0, s.in(GoalState::Reached))) << s.journal();
}

TEST(GeneratedRoutes, AReplacementWhileMovingSupersedesTheOldGoal)
{
  OnThePlant s("v2_open_yard_nav", tb::PlantMode::Ideal);
  const auto a = s.ahead(3.0), b = s.ahead(1.5, 0.5);
  ASSERT_EQ(s.planner->submit_goal(a).action, GoalAction::Accepted);
  ASSERT_TRUE(s.until(10.0, s.in(GoalState::Tracking))) << s.journal();
  const auto first = s.planner->goal()->search_token.goal;
  for (int k = 0; k < 75; ++k) s.step();
  ASSERT_EQ(s.state(), GoalState::Tracking);
  ASSERT_EQ(s.planner->submit_goal(b).action, GoalAction::Accepted);
  EXPECT_NE(s.planner->goal()->search_token.goal, first);
  ASSERT_TRUE(s.until(80.0, s.in(GoalState::Reached))) << s.journal();
  EXPECT_LT(s.distance_to(b), 0.15 + 1e-6);
  EXPECT_EQ(s.count(GoalEventKind::Superseded), 1);
  EXPECT_EQ(s.count(GoalEventKind::Reached), 1);
}

TEST(GeneratedRoutes, AGoalAfterCompletionAndIdleGetsItsOwnInterval)
{
  wb::PlannerConfig c = wt::testbed_config();
  OnThePlant s("v2_open_yard_nav", tb::PlantMode::Ideal, c);
  ASSERT_EQ(s.planner->submit_goal(s.ahead(1.5)).action, GoalAction::Accepted);
  ASSERT_TRUE(s.until(60.0, s.in(GoalState::Reached)));
  // idle past the first goal's deadline: the executor holds, nothing times out
  const double first_deadline = s.planner->goal()->deadline;
  s.until(first_deadline + 5.0, [] { return false; });
  EXPECT_EQ(s.state(), GoalState::Reached);
  ASSERT_EQ(s.planner->submit_goal(s.ahead(3.0, 0.4)).action, GoalAction::Accepted);
  const double accepted = s.planner->goal()->accepted_at;
  EXPECT_GE(accepted, first_deadline + 5.0 - 1e-9);
  ASSERT_TRUE(s.until(accepted + 60.0, [&] {
    const auto st = s.state();
    return st != GoalState::Planning && st != GoalState::Tracking;
  }));
  EXPECT_EQ(s.state(), GoalState::Reached) << s.journal();
  EXPECT_EQ(s.count(GoalEventKind::TimedOut), 0);
}

TEST(GeneratedRoutes, AnInvalidReplacementLeavesTheCurrentGoalIntact)
{
  OnThePlant s("v2_open_yard_nav", tb::PlantMode::Ideal);
  ASSERT_EQ(s.planner->submit_goal(s.ahead(2.0)).action, GoalAction::Accepted);
  ASSERT_TRUE(s.until(10.0, s.in(GoalState::Tracking))) << s.journal();
  const auto goal = s.planner->goal()->search_token.goal;
  EXPECT_EQ(s.planner->submit_goal({1.0e4, 1.0e4, 0.0}).action, GoalAction::Rejected);
  EXPECT_EQ(s.planner->goal()->search_token.goal, goal);
  EXPECT_EQ(s.state(), GoalState::Tracking);
  ASSERT_TRUE(s.until(60.0, s.in(GoalState::Reached))) << s.journal();
  EXPECT_EQ(s.count(GoalEventKind::Rejected), 1);
}

TEST(GeneratedRoutes, ARobotAtRestBesideAnObstacleAdoptsItsRouteWithoutReplanning)
{
  // The robot at rest 15.5 cm beside the pallet (on the map here), a goal 3 m straight ahead. The plan's first pose is
  // within rounding of the robot's (32-bit map coordinates); the connector between them is checked as it is driven,
  // straight: a turn in place towards a point that close has an arbitrary heading, and beside the pallet most turns
  // are blocked.
  OnThePlant s("v2_unknown_pallet_nav", tb::PlantMode::Ideal, wt::testbed_config(), tb::Pose2{0.0, -4.58, 0.0}, 1, true);
  const auto checker = s.checker();
  const wb::routing::Pose2 here{s.begin.x, s.begin.y, s.begin.yaw};
  ASSERT_TRUE(checker.pose_clear(here));
  // the fixture: a quarter turn in place here is blocked (else the test shows nothing)
  auto turn = checker.motion({here, {here.x, here.y, here.yaw - M_PI / 2}});
  auto status = wb::routing::CheckStatus::Pending;
  while (status == wb::routing::CheckStatus::Pending) {
    std::size_t budget = 1u << 20;
    status = turn.advance(budget);
  }
  ASSERT_EQ(status, wb::routing::CheckStatus::Blocked);
  ASSERT_EQ(s.planner->submit_goal(s.ahead(3.0)).action, GoalAction::Accepted);
  while (s.planner->time() < 2.0) s.step();
  EXPECT_LE(s.count(GoalEventKind::ReplanRequested), 1) << s.journal();
  EXPECT_EQ(s.count(GoalEventKind::RouteAccepted), 1) << s.journal();
  EXPECT_EQ(s.state(), GoalState::Tracking);
}

TEST(GeneratedRoutes, AConnectorBlockedFromARobotAtRestFailsTheGoalAfterThreeReplans)
{
  // The robot at rest at 0.2 rad with its padded footprint's right rear corner in a cell of the pallet. The search
  // starts from the lattice heading 0, where the footprint is clear, and finds a route; the connector from the robot's
  // own pose is blocked at its first sample. A re-plan from the same pose on the same map ends the same way: after
  // three the goal fails.
  OnThePlant s("v2_unknown_pallet_nav", tb::PlantMode::Ideal, wt::testbed_config(), tb::Pose2{0.0, -4.64, 0.2}, 1, true);
  const auto checker = s.checker();
  ASSERT_FALSE(checker.pose_clear({s.begin.x, s.begin.y, s.begin.yaw})) << "the footprint is clear: nothing is tested";
  ASSERT_TRUE(checker.pose_clear({s.begin.x, s.begin.y, 0.0}));
  ASSERT_EQ(s.planner->submit_goal({s.begin.x + 3.0, s.begin.y, 0.0}).action, GoalAction::Accepted);
  while (s.planner->time() < 2.0 && s.state() != GoalState::Failed) s.step();
  ASSERT_EQ(s.state(), GoalState::Failed) << s.journal();
  EXPECT_EQ(s.count(GoalEventKind::ReplanRequested), 3);
  EXPECT_EQ(s.count(GoalEventKind::RouteAccepted), 0);
  ASSERT_EQ(s.events.back().kind, GoalEventKind::Failed);
  EXPECT_EQ(s.events.back().reason.rfind("connector_blocked", 0), 0u) << s.events.back().reason;
}

TEST(GeneratedRoutes, AnotherGoalStartsTheBlockedConnectorsCountAgain)
{
  // the fixture above: after two re-plans of the first goal a second replaces it, from the same pose; it gets its own
  // three re-plans before it fails
  OnThePlant s("v2_unknown_pallet_nav", tb::PlantMode::Ideal, wt::testbed_config(), tb::Pose2{0.0, -4.64, 0.2}, 1, true);
  ASSERT_EQ(s.planner->submit_goal({s.begin.x + 3.0, s.begin.y, 0.0}).action, GoalAction::Accepted);
  while (s.planner->time() < 2.0 && s.count(GoalEventKind::ReplanRequested) < 2) s.step();
  ASSERT_EQ(s.count(GoalEventKind::ReplanRequested), 2);
  ASSERT_EQ(s.state(), GoalState::Planning);
  ASSERT_EQ(s.planner->submit_goal({s.begin.x + 3.5, s.begin.y, 0.0}).action, GoalAction::Accepted);
  while (s.planner->time() < 2.0 && s.state() != GoalState::Failed) s.step();
  ASSERT_EQ(s.state(), GoalState::Failed) << s.journal();
  EXPECT_EQ(s.count(GoalEventKind::ReplanRequested), 5);
}

TEST(GeneratedRoutes, EveryScenarioDestinationHasARoute)
{
  // the lattice planner on each scenario's known map, from its start to its first goal, with the default work budget
  const std::string urdf = read(wb::share_dir() + "/robot/mobile_manipulator.urdf");
  const auto payload = wb::Json::parse(read(wb::share_dir() + "/robot/payload.json"));
  const tb::ScenarioCatalog catalog;
  for (const std::string & name : catalog.names()) {
    const tb::Scenario scenario = catalog.get(name);
    const auto inputs = wb::planner::load_routing_inputs(wb::share_dir() + "/config/routing.yaml", urdf, payload,
                                                         wt::known_map(scenario));
    wb::routing::SearchConfiguration configuration;
    configuration.lattice = inputs.lattice;
    configuration.costmap = inputs.costmap;
    wb::routing::smac::Footprint costmap_footprint;
    for (const auto & p : inputs.costmap_footprint) costmap_footprint.push_back({p.x, p.y});
    auto planner = std::make_shared<wb::routing::RoutePlanner>(inputs.grid, costmap_footprint, inputs.footprint,
                                                               configuration);
    const tb::Pose2 & a = scenario.start, & g = scenario.goals.front();
    wb::routing::Search search(planner, {{a.x, a.y, a.yaw}, {g.x, g.y, g.yaw}, {}});
    while (search.result().status == wb::routing::SearchStatus::Pending) search.advance();
    const auto & r = search.result();
    EXPECT_EQ(r.status, wb::routing::SearchStatus::Found) << name << ": " << r.reason;
    if (r.status == wb::routing::SearchStatus::Found)
      EXPECT_LE(std::hypot(r.resolved_goal.x - g.x, r.resolved_goal.y - g.y), 0.20 + 0.025 + 1e-6) << name;
  }
}

TEST(GeneratedRoutes, IdealPlantFollowsTheKinematicRobot)
{
  // The planner's commands on the kinematic robot, sent open loop to the ideal plant: the same motion (the plant's
  // ideal mode integrates the commands as the kinematic robot does; its static friction switched on here, as the
  // kinematic robot has it).
  const tb::Scenario scenario = tb::ScenarioCatalog().get("v2_open_yard_nav");
  tb::RobotProfile profile = tb::load_profile(tb::data_dir() + "/robot/profile.yaml");
  profile.ideal_breakaway = true;
  const tb::Pose2 start = tb::perturbed_start(scenario.start, 1);
  wb::mpc::State x0;
  x0 << start.x, start.y, start.yaw, tb::start_joints(scenario, profile);
  const wb::mpc::Limits limits = wb::mpc::load_limits(wb::share_dir() + "/config/operating_envelope.yaml",
                                                      read(wb::share_dir() + "/robot/mobile_manipulator.urdf"));
  wb::KinematicRobot kinematic(x0, limits.breakaway);
  std::vector<wb::RobotCommand> commands;
  struct Recording : wb::Robot
  {
    wb::Robot & robot;
    std::vector<wb::RobotCommand> & commands;
    Recording(wb::Robot & r, std::vector<wb::RobotCommand> & c) : robot(r), commands(c) {}
    double time() const override { return robot.time(); }
    const wb::mpc::State & state() const override { return robot.state(); }
    const wb::mpc::Control & executed() const override { return robot.executed(); }
    bool at_rest() const override { return robot.at_rest(); }
    void step(const wb::RobotCommand & c, double dt) override
    {
      commands.push_back(c);
      robot.step(c, dt);
    }
  } recording(kinematic, commands);
  wb::Planner planner(wt::testbed_config(), wt::known_map(scenario), recording);
  const tb::Pose2 & g = scenario.goals.front();
  ASSERT_EQ(planner.submit_goal({g.x, g.y, g.yaw}).action, GoalAction::Accepted);
  while (planner.time() < 8.0) planner.step();
  ASSERT_GT(commands.size(), 300u);

  tb::Plant plant(profile, tb::site_model_path(scenario), tb::PlantMode::Ideal);
  plant.reset(tb::to_setup(scenario), start, tb::start_joints(scenario, profile), 1);
  tb::SimRobot sim(plant, nullptr);
  wt::SimRobotAdapter ideal(sim);
  wb::KinematicRobot replay(x0, limits.breakaway);
  double base = 0.0, joints = 0.0;
  int rest = 0, executed = 0;
  for (const auto & c : commands) {
    ideal.step(c, kTickS);
    replay.step(c, kTickS);
    base = std::max(base, (ideal.state().head<3>() - replay.state().head<3>()).cwiseAbs().maxCoeff());
    joints = std::max(joints, (ideal.state().tail<6>() - replay.state().tail<6>()).cwiseAbs().maxCoeff());
    rest += ideal.at_rest() != replay.at_rest();
    executed += (ideal.executed() - replay.executed()).cwiseAbs().maxCoeff() > 1e-9;
  }
  EXPECT_GT((replay.state().head<2>() - x0.head<2>()).norm(), 1.0) << "the robot drove";
  EXPECT_LE(base, 1e-6);
  EXPECT_LE(joints, 1e-9);
  EXPECT_EQ(rest, 0);
  EXPECT_EQ(executed, 0);
}

TEST(SimRobotAdapter, ARealisticArmGetsTheTrajectoryInEffect)
{
  // the realistic plant's arm follows trajectories: a new one goes out as it is, a cycle without one resends the one in
  // effect, and no joint velocities go with it
  const tb::Scenario scenario = tb::ScenarioCatalog().get("v2_open_yard_nav");
  const tb::RobotProfile profile = tb::load_profile(tb::data_dir() + "/robot/profile.yaml");
  tb::Plant plant(profile, tb::site_model_path(scenario), tb::PlantMode::Realistic);
  plant.reset(tb::to_setup(scenario), scenario.start, tb::start_joints(scenario, profile), 1);
  tb::SimRobot sim(plant, nullptr);
  wt::SimRobotAdapter robot(sim);
  ASSERT_TRUE(robot.follows_arm_trajectories());
  const wb::Vec6 q = robot.state().tail<6>();
  wb::RobotCommand c;
  c.v = 0.1;
  c.omega = -0.05;
  c.arm_velocity = wb::Vec6::Constant(0.3);  // ignored by an arm that follows trajectories
  c.arm_trajectory = wb::ArmTrajectory{0.0, {{0.0, q, wb::Vec6::Zero()}, {0.5, q, wb::Vec6::Zero()}}};
  robot.step(c, kTickS);
  const tb::PlantCommand & sent = sim.last_command();
  EXPECT_EQ(sent.v, 0.1);
  EXPECT_EQ(sent.omega, -0.05);
  EXPECT_EQ(sent.stamp, 0.0) << "stamped with the robot's clock when sent";
  EXPECT_FALSE(sent.arm.joint_velocity);
  EXPECT_EQ(sent.arm.start_time, 0.0);
  ASSERT_EQ(sent.arm.points.size(), 2u);
  EXPECT_EQ(sent.arm.points[1].t, 0.5);
  EXPECT_EQ(sent.arm.points[1].q, q);
  c.arm_trajectory.reset();
  robot.step(c, kTickS);
  EXPECT_EQ(sim.last_command().arm.points.size(), 2u) << "the trajectory in effect, resent";
  EXPECT_EQ(sim.last_command().stamp, kTickS);
}

TEST(KnownMap, IsTheSiteTheKnownObstaclesAndTheSiteMap)
{
  const tb::Scenario scenario = tb::ScenarioCatalog().get("tilt_fixture_nav");  // two known boxes, one unknown
  const wb::KnownMap map = wt::known_map(scenario);
  const auto site = tb::load_site_boxes(scenario);
  ASSERT_EQ(map.boxes.size(), site.size() + 2);
  EXPECT_EQ(map.boxes.front().name, site.front().name);
  EXPECT_EQ(map.boxes.back().name, "yawed_pallet");
  EXPECT_TRUE(std::filesystem::equivalent(map.route_map, tb::data_dir() + "/sites/construction_site_v2/map.yaml"))
    << map.route_map;
  EXPECT_EQ(map.route_map_boxes, site.size()) << "the map holds the site's boxes; the scenario's are rasterized into it";
}
