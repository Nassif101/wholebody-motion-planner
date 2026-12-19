// The planner on a kinematic robot in small box maps: goals reached, routed around a box, refused or failed, canceled
// and replaced, held when the robot reports a state that is not finite, held by the stop check, routed around a box
// that only a synthetic lidar shows, and around or behind workers (columns the size of a person) that it shows.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>

#include "wholebody/medium/planner.hpp"
#include "wholebody/medium/problem.hpp"
#include "wholebody/paths.hpp"
#include "wholebody/planner.hpp"
#include "wholebody/planner/routing_inputs.hpp"
#include "wholebody/planner/setup.hpp"

#include "planner_support.hpp"
#include "scan_support.hpp"

namespace wb = wholebody;
using wb::planner::GoalAction;
using wb::planner::GoalEventKind;

using namespace planner_support;

TEST(Planner, ReachesAGoalAcrossAnOpenMap)
{
  auto robot = robot_at(0.0, 0.0, 0.0);
  wb::Planner planner({}, map_of(yard()), robot);
  ASSERT_EQ(planner.submit_goal({5.0, 0.0, 0.0}).action, GoalAction::Accepted);
  Events events;
  ASSERT_TRUE(events.run(planner, 60.0)) << "still active at 60 s";
  ASSERT_NE(events.last(GoalEventKind::Reached), nullptr);
  EXPECT_NE(events.last(GoalEventKind::RouteAccepted), nullptr);
  EXPECT_LT(distance_to(robot, 5.0, 0.0), 0.15);
  EXPECT_EQ(planner.route(), nullptr) << "no route is tracked after the goal";
  EXPECT_GT(planner.counts().medium_plans, 0);
  EXPECT_GT(planner.counts().following_cycles, 0) << "the MPC followed the medium planner's plans";
}

TEST(Planner, ShowsItsMediumPlanAndTheRoutesPoses)
{
  auto robot = robot_at(0.0, 0.0, 0.0);
  wb::Planner planner({}, map_of(yard()), robot);
  EXPECT_EQ(planner.medium_plan(), nullptr);
  EXPECT_TRUE(planner.route_poses().empty());
  ASSERT_EQ(planner.submit_goal({5.0, 0.0, 0.0}).action, GoalAction::Accepted);
  EXPECT_EQ(planner.medium_plan(), nullptr);
  while (planner.time() < 4.0) ASSERT_TRUE(planner.step());
  ASSERT_FALSE(planner.route_poses().empty());
  EXPECT_LT(std::hypot(planner.route_poses().front().x, planner.route_poses().front().y), 0.05) << "from the robot";
  EXPECT_LT(std::hypot(planner.route_poses().back().x - 5.0, planner.route_poses().back().y), 0.15);
  const wb::medium::PlanOutput * plan = planner.medium_plan();
  ASSERT_NE(plan, nullptr);
  ASSERT_GT(plan->display.size(), 20u);
  EXPECT_NEAR(plan->display[1][0] - plan->display[0][0], 0.1, 1e-9);
  EXPECT_LT(distance_to(robot, plan->display[0][1], plan->display[0][2]), 0.5) << "from about where the robot is";
  EXPECT_LT(planner.time() - plan->planned_at, 1.0) << "a recent one";
  planner.cancel_goal();
  EXPECT_EQ(planner.medium_plan(), nullptr);
  EXPECT_TRUE(planner.route_poses().empty());
  ASSERT_EQ(planner.submit_goal({1.0, 2.0, 0.0}).action, GoalAction::Accepted);
  EXPECT_EQ(planner.medium_plan(), nullptr) << "nothing of the goal before";
  const double x = robot.state()(0), y = robot.state()(1);
  while (planner.route_poses().empty() && planner.time() < 60.0) ASSERT_TRUE(planner.step());
  ASSERT_FALSE(planner.route_poses().empty());
  EXPECT_LT(std::hypot(planner.route_poses().front().x - x, planner.route_poses().front().y - y), 0.3) << "a new route";
  EXPECT_LT(std::hypot(planner.route_poses().back().x - 1.0, planner.route_poses().back().y - 2.0), 0.15);
  Events events;
  ASSERT_TRUE(events.run(planner, 90.0));
  EXPECT_NE(events.last(GoalEventKind::Reached), nullptr);
  EXPECT_EQ(planner.medium_plan(), nullptr);
  EXPECT_TRUE(planner.route_poses().empty());
}

TEST(Planner, ShowsTheRoutesPosesWithoutPerceptionToo)
{
  auto robot = robot_at(0.0, 0.0, 0.0);
  wb::PlannerConfig config;
  config.perception = false;
  wb::Planner planner(config, map_of(yard()), robot);
  ASSERT_EQ(planner.submit_goal({5.0, 0.0, 0.0}).action, GoalAction::Accepted);
  while (planner.time() < 3.0) ASSERT_TRUE(planner.step());
  EXPECT_FALSE(planner.route_poses().empty());
}

TEST(Planner, RoutesAroundABox)
{
  auto boxes = yard();
  boxes.push_back({"crate", {2.5, 0.0, 0.25}, {1.0, 1.2, 0.5}});
  auto robot = robot_at(0.0, 0.0, 0.0);
  wb::Planner planner({}, map_of(boxes), robot);
  ASSERT_EQ(planner.submit_goal({5.0, 0.0, 0.0}).action, GoalAction::Accepted);
  double widest = 0.0;  // the route's largest |y| near the crate
  Events events;
  while (planner.time() < 60.0) {
    const bool active = planner.step();
    events.take(planner);
    if (const wb::mpc::Route * route = planner.route())
      for (const auto & p : route->points())
        if (std::abs(p.x() - 2.5) < 0.5) widest = std::max(widest, std::abs(p.y()));
    if (!active) break;
  }
  ASSERT_NE(events.last(GoalEventKind::Reached), nullptr);
  EXPECT_GT(widest, 0.6) << "the route must pass beside the crate";
  EXPECT_LT(distance_to(robot, 5.0, 0.0), 0.15);
}

TEST(Planner, UnreachableGoalFailsAndHolds)
{
  // a closed 2 m pen around the goal: the destination is free, no route reaches it
  auto boxes = yard();
  boxes.push_back(wall("pen_n", 5.0, 1.0, 2.1, 0.1));
  boxes.push_back(wall("pen_s", 5.0, -1.0, 2.1, 0.1));
  boxes.push_back(wall("pen_w", 4.0, 0.0, 0.1, 2.0));
  boxes.push_back(wall("pen_e", 6.0, 0.0, 0.1, 2.0));
  auto robot = robot_at(0.0, 0.0, 0.0);
  wb::Planner planner({}, map_of(boxes), robot);
  ASSERT_EQ(planner.submit_goal({5.0, 0.0, 0.0}).action, GoalAction::Accepted);
  Events events;
  ASSERT_TRUE(events.run(planner, 60.0));
  const auto * failed = events.last(GoalEventKind::Failed);
  ASSERT_NE(failed, nullptr);
  EXPECT_EQ(failed->reason.rfind("no_path", 0), 0u) << failed->reason;
  EXPECT_EQ(events.last(GoalEventKind::RouteAccepted), nullptr);
  EXPECT_LT(distance_to(robot, 0.0, 0.0), 0.01) << "the robot holds while there is no route";
  // a destination the robot cannot stand on is refused at once
  EXPECT_EQ(planner.submit_goal({5.0, 1.0, 0.0}).action, GoalAction::Rejected);
}

TEST(Planner, CancelThenNewGoalPlansFromHere)
{
  auto robot = robot_at(0.0, 0.0, 0.0);
  wb::Planner planner({}, map_of(yard()), robot);
  ASSERT_EQ(planner.submit_goal({5.0, 0.0, 0.0}).action, GoalAction::Accepted);
  Events events;
  while (robot.state()(0) < 1.0 && planner.time() < 30.0) {
    planner.step();
    events.take(planner);
  }
  ASSERT_GE(robot.state()(0), 1.0) << "did not set off";
  ASSERT_EQ(planner.cancel_goal().action, GoalAction::Applied);
  events.take(planner);
  ASSERT_NE(events.last(GoalEventKind::Canceled), nullptr);
  EXPECT_EQ(events.last(GoalEventKind::Canceled)->reason, "client");
  for (int i = 0; i < 150; ++i) planner.step();  // the robot brakes and holds
  EXPECT_TRUE(robot.at_rest());

  ASSERT_EQ(planner.submit_goal({1.0, 2.0, M_PI / 2.0}).action, GoalAction::Accepted);
  bool adopted = false;
  while (!adopted && planner.time() < 60.0) {
    const wb::mpc::State before = robot.state();
    planner.step();
    if (const wb::mpc::Route * route = planner.route()) {
      adopted = true;
      EXPECT_LT((route->points().front() - before.head<2>()).norm(), 1e-9) << "the route starts where the robot is";
    }
  }
  ASSERT_TRUE(adopted);
  ASSERT_TRUE(events.run(planner, 90.0));
  ASSERT_NE(events.last(GoalEventKind::Reached), nullptr);
  EXPECT_LT(distance_to(robot, 1.0, 2.0), 0.15);
}

namespace
{
// A kinematic robot whose report can be made not finite, keeping the last command it got.
class FaultyRobot : public wb::Robot
{
public:
  explicit FaultyRobot(wb::KinematicRobot robot) : robot_(std::move(robot)) {}
  double time() const override { return nan_clock ? kNaN : robot_.time(); }
  const wb::mpc::State & state() const override
  {
    if (glitches_ > 0) {
      --glitches_;
      return nan_;
    }
    return faulty ? nan_ : robot_.state();
  }
  const wb::mpc::Control & executed() const override { return robot_.executed(); }
  bool at_rest() const override { return robot_.at_rest(); }
  void step(const wb::RobotCommand & command, double dt) override
  {
    ++steps;
    last = command;
    commands_finite = commands_finite && std::isfinite(command.v) && std::isfinite(command.omega) &&
                      command.arm_velocity.allFinite();
    robot_.step(command, dt);
    if (glitch_after_step) {  // the first report read after this step is not finite, the next ones are
      glitch_after_step = false;
      glitches_ = 1;
    }
  }
  bool faulty = false, nan_clock = false, glitch_after_step = false;
  bool commands_finite = true;
  long steps = 0;
  wb::RobotCommand last;

private:
  static constexpr double kNaN = std::numeric_limits<double>::quiet_NaN();
  wb::KinematicRobot robot_;
  wb::mpc::State nan_ = wb::mpc::State::Constant(kNaN);
  mutable int glitches_ = 0;
};

// Steps until the robot is `x_m` along, then checks a fault's hold: the goal fails as not finite, the robot gets a zero
// command, no route is tracked.
void expect_held_after(FaultyRobot & robot, wb::Planner & planner, Events & events, const std::function<void()> & fault)
{
  ASSERT_EQ(planner.submit_goal({5.0, 0.0, 0.0}).action, GoalAction::Accepted);
  const double from = robot.state()(0);
  while (robot.state()(0) < from + 0.5 && planner.time() < 60.0) {
    planner.step();
    events.take(planner);
  }
  ASSERT_GE(robot.state()(0), from + 0.5) << "did not set off";
  fault();
  events.take(planner);
  const auto * failed = events.last(GoalEventKind::Failed);
  ASSERT_NE(failed, nullptr);
  EXPECT_NE(failed->reason.find("not finite"), std::string::npos) << failed->reason;
  EXPECT_EQ(robot.last.v, 0.0);
  EXPECT_EQ(robot.last.omega, 0.0);
  EXPECT_EQ(robot.last.arm_velocity, wb::Vec6::Zero());
  EXPECT_FALSE(robot.last.arm_trajectory);
  EXPECT_EQ(planner.route(), nullptr);
  EXPECT_TRUE(robot.commands_finite);
}
}  // namespace

TEST(Planner, HoldsOnANonFiniteState)
{
  FaultyRobot robot(robot_at(0.0, 0.0, 0.0));
  wb::Planner planner({}, map_of(yard()), robot);
  Events events;
  expect_held_after(robot, planner, events, [&] {
    robot.faulty = true;
    for (int i = 0; i < 5; ++i) EXPECT_FALSE(planner.step());
  });
  robot.faulty = false;
  // a clock that is not finite is held the same way
  expect_held_after(robot, planner, events, [&] {
    robot.nan_clock = true;
    for (int i = 0; i < 5; ++i) EXPECT_FALSE(planner.step());
  });
  robot.nan_clock = false;

  // once the report is finite again, a new goal is planned and reached
  ASSERT_EQ(planner.submit_goal({5.0, 0.0, 0.0}).action, GoalAction::Accepted);
  ASSERT_TRUE(events.run(planner, 90.0));
  ASSERT_NE(events.last(GoalEventKind::Reached), nullptr);
  EXPECT_LT(distance_to(robot, 5.0, 0.0), 0.15);
}

TEST(Planner, HoldsWhenTheReportTurnsNotFiniteInAStep)
{
  // the report the robot link keeps after a step is not finite, the robot's next one is: the cycle must not run on it
  FaultyRobot robot(robot_at(0.0, 0.0, 0.0));
  wb::Planner planner({}, map_of(yard()), robot);
  Events events;
  expect_held_after(robot, planner, events, [&] {
    robot.glitch_after_step = true;
    planner.step();  // the step whose report is not finite
    EXPECT_FALSE(planner.step());
  });
  ASSERT_EQ(planner.submit_goal({4.0, 0.0, 0.0}).action, GoalAction::Accepted);
  ASSERT_TRUE(events.run(planner, 90.0));
  ASSERT_NE(events.last(GoalEventKind::Reached), nullptr);
  EXPECT_TRUE(robot.commands_finite);
}

TEST(Planner, EveryStepSendsOneCommand)
{
  // no cycle goes without a command: neither the one the turn leg ends (the drive leg's first) nor the one the goal
  // ends
  // (the executor's hold); a goal straight ahead, and one behind that starts with a turn in place
  for (const wb::routing::Pose2 goal : {wb::routing::Pose2{6.0, 0.0, 0.0}, wb::routing::Pose2{1.0, 0.0, M_PI}}) {
    FaultyRobot robot(robot_at(4.0, 0.0, 0.0));
    wb::Planner planner({}, map_of(yard()), robot);
    ASSERT_EQ(planner.submit_goal(goal).action, GoalAction::Accepted);
    bool active = true, turned = false, drove = false;
    long calls = 0;
    while (active && planner.time() < 60.0) {
      const long before = robot.steps;
      active = planner.step();
      ++calls;
      ASSERT_EQ(robot.steps, before + 1) << "call " << calls << " to (" << goal.x << ", " << goal.y << ")";
      if (const wb::mpc::Route * route = planner.route()) {
        if (turned && !drove && !route->is_stationary())  // the turn leg handed over: its call drove, it did not hold
          EXPECT_NE(planner.last_cycle().status, wb::mpc::CycleStatus::Holding) << "call " << calls;
        (route->is_stationary() ? turned : drove) = true;
      }
    }
    ASSERT_FALSE(active) << "the goal did not end";
    ASSERT_TRUE(planner.goal());
    EXPECT_EQ(planner.goal()->state, wb::planner::GoalState::Reached);
    EXPECT_EQ(planner.last_cycle().status, wb::mpc::CycleStatus::Holding) << "the goal's last cycle holds";
    EXPECT_TRUE(drove);
    EXPECT_EQ(turned, goal.x < 4.0) << "a turn leg first only for the goal behind";
  }
}

TEST(Planner, MpcAloneReachesTheGoal)
{
  auto robot = robot_at(0.0, 0.0, 0.0);
  wb::PlannerConfig config;
  config.medium = false;
  wb::Planner planner(config, map_of(yard()), robot);
  ASSERT_EQ(planner.submit_goal({4.0, 1.0, 0.0}).action, GoalAction::Accepted);
  Events events;
  ASSERT_TRUE(events.run(planner, 60.0));
  ASSERT_NE(events.last(GoalEventKind::Reached), nullptr);
  EXPECT_LT(distance_to(robot, 4.0, 1.0), 0.15);
  EXPECT_EQ(planner.counts().medium_plans, 0) << "no medium planner";
  EXPECT_EQ(planner.counts().following_cycles, 0);
  EXPECT_GT(planner.counts().mpc_cycles, 100);
}

TEST(PlannerConfig, RejectsAMissingFile)
{
  auto robot = robot_at(0.0, 0.0, 0.0);
  const auto message = [&](const wb::PlannerConfig & config) -> std::string {
    try {
      wb::Planner planner(config, map_of(yard()), robot);
    } catch (const std::exception & e) {
      return e.what();
    }
    return "";
  };
  wb::PlannerConfig mpc;
  mpc.mpc_config = "/no/such/dir/wholebody_mpc.yaml";
  EXPECT_NE(message(mpc).find(mpc.mpc_config), std::string::npos) << message(mpc);
  wb::PlannerConfig routing;
  routing.routing_config = "/no/such/dir/routing.yaml";
  EXPECT_NE(message(routing).find(routing.routing_config), std::string::npos) << message(routing);
  wb::PlannerConfig tracking;
  tracking.tracking_model = "/no/such/dir/tracking_model.yaml";
  EXPECT_NE(message(tracking).find(tracking.tracking_model), std::string::npos) << message(tracking);
  wb::PlannerConfig medium;
  medium.medium_config = "/no/such/dir/medium.yaml";
  EXPECT_NE(message(medium).find(medium.medium_config), std::string::npos) << message(medium);
  wb::PlannerConfig robot_dir;
  robot_dir.robot_dir = "/no/such/dir/robot";
  EXPECT_NE(message(robot_dir).find(robot_dir.robot_dir), std::string::npos) << message(robot_dir);
  wb::PlannerConfig envelope;
  envelope.envelope = "/no/such/dir/operating_envelope.yaml";
  EXPECT_NE(message(envelope).find(envelope.envelope), std::string::npos) << message(envelope);
}

TEST(PlannerConfig, DerivesTheMediumPlanAge)
{
  // the MPC's limit on a medium plan's age: the medium planner's period, its solve cap and 0.16 s
  for (const char * name : {"medium.yaml", "medium_5hz.yaml"}) {
    wb::PlannerConfig config;
    config.medium_config = wb::share_dir() + "/config/" + name;
    const auto m = wb::medium::load_medium_config(config.medium_config);
    EXPECT_DOUBLE_EQ(wb::planner_mpc_config(config).medium_stale_s, 1.0 / m.rate_hz + m.solve_cap_s + 0.16) << name;
  }
  EXPECT_NEAR(wb::planner_mpc_config({}).medium_stale_s, 0.84, 1e-12);
}

TEST(PlannerConfig, AppliesTheTrackingModelAndItsCorrection)
{
  const auto shipped = wb::mpc::load_mpc_config(wb::share_dir() + "/config/wholebody_mpc.yaml");
  EXPECT_EQ(wb::planner_mpc_config({}).tracking_model, shipped.tracking_model);
  EXPECT_EQ(wb::planner_mpc_config({}).tracking_adaptation, shipped.tracking_adaptation);

  wb::PlannerConfig c;
  c.tracking_model = wb::share_dir() + "/config/tracking_model.yaml";
  c.turn_gain_correction = true;  // the turn gain alone
  auto m = wb::planner_mpc_config(c);
  EXPECT_EQ(m.tracking_model, c.tracking_model);
  EXPECT_TRUE(m.tracking_adaptation);
  EXPECT_FALSE(m.tracking_adapt_sideslip);
  c.turn_gain_correction = false;
  EXPECT_FALSE(wb::planner_mpc_config(c).tracking_adaptation);

  c.tracking_model = "none";  // the unicycle, without a correction
  c.turn_gain_correction.reset();
  m = wb::planner_mpc_config(c);
  EXPECT_TRUE(m.tracking_model.empty());
  EXPECT_FALSE(m.tracking_adaptation);
  c.turn_gain_correction = true;
  EXPECT_THROW(wb::planner_mpc_config(c), std::invalid_argument);
}

TEST(Planner, StopCheckIsTransparentOnAnOpenMap)
{
  // Where nothing comes near the robot the stop check refuses no command: with it and without it the planner sends the
  // same commands, cycle for cycle
  const auto run = [](bool stop_check) {
    auto robot = robot_at(0.0, 0.0, 0.0);
    wb::PlannerConfig config;
    config.stop_check = stop_check;
    wb::Planner planner(config, map_of(yard()), robot);
    EXPECT_EQ(planner.submit_goal({5.0, 0.0, 0.0}).action, GoalAction::Accepted);
    std::vector<wb::mpc::Control> commands;
    while (planner.time() < 60.0 && planner.step()) commands.push_back(planner.last_cycle().command);
    EXPECT_LT(distance_to(robot, 5.0, 0.0), 0.15);
    EXPECT_EQ(planner.counts().stop_holds, 0);
    return commands;
  };
  const auto with = run(true), without = run(false);
  ASSERT_GT(with.size(), 100u);
  ASSERT_EQ(with.size(), without.size());
  for (std::size_t k = 0; k < with.size(); ++k) ASSERT_EQ(with[k], without[k]) << "cycle " << k;
}

namespace
{
scan_support::LidarRobot lidar_robot_at(double x, double y, double yaw, scan_support::LidarRobot::Scene scene)
{
  return scan_support::LidarRobot(carry_at(x, y, yaw), setup().limits().breakaway, setup().urdf(), std::move(scene));
}
// The distance from the base's centre to the box's footprint (0 inside it).
double base_distance(const wb::Robot & robot, const wb::Box & box)
{
  const double dx = std::max(0.0, std::abs(robot.state()(0) - box.center.x()) - 0.5 * box.size.x());
  const double dy = std::max(0.0, std::abs(robot.state()(1) - box.center.y()) - 0.5 * box.size.y());
  return std::hypot(dx, dy);
}
// The base hull's outline in the base frame.
const wb::routing::Polygon & hull()
{
  static const wb::routing::Polygon outline =
    wb::planner::load_routing_inputs(wb::share_dir() + "/config/routing.yaml", setup().urdf(), setup().payload(),
                                     map_of(yard())).footprint;
  return outline;
}
// The base hull's reach from its centre: ahead, and to its nearer side.
struct Reach
{
  double front = 0.0, side = 0.0;
};
Reach hull_reach()
{
  double front = 0.0, left = 0.0, right = 0.0;
  for (const auto & p : hull()) {
    front = std::max(front, p.x);
    left = std::max(left, p.y);
    right = std::max(right, -p.y);
  }
  return {front, std::min(left, right)};
}
// The distance on the ground from the base hull's outline to the box's footprint (the box taken as axis-aligned); 0:
// the outline touches or crosses it.
double hull_distance(const wb::Robot & robot, const wb::Box & box)
{
  const auto & x = robot.state();
  const double c = std::cos(x(2)), s = std::sin(x(2));
  double nearest = INFINITY;
  for (std::size_t i = 0; i < hull().size(); ++i) {
    const auto & a = hull()[i];
    const auto & b = hull()[(i + 1) % hull().size()];
    const int steps = std::max(1, static_cast<int>(std::ceil(std::hypot(b.x - a.x, b.y - a.y) / 0.01)));
    for (int k = 0; k < steps; ++k) {
      const double px = a.x + (b.x - a.x) * k / steps, py = a.y + (b.y - a.y) * k / steps;
      const double dx = std::max(0.0, std::abs(x(0) + c * px - s * py - box.center.x()) - 0.5 * box.size.x());
      const double dy = std::max(0.0, std::abs(x(1) + s * px + c * py - box.center.y()) - 0.5 * box.size.y());
      nearest = std::min(nearest, std::hypot(dx, dy));
    }
  }
  return nearest;
}
}  // namespace

TEST(Planner, WithoutScansPlansOnTheMapAlone)
{
  // A robot without a lidar hands over no scan: the planner plans on the known map alone, and with perception on it
  // sends the same commands as with it off, cycle for cycle
  const auto run = [](bool perception) {
    auto boxes = yard();
    boxes.push_back({"crate", {2.5, 0.0, 0.25}, {1.0, 1.2, 0.5}});
    auto robot = robot_at(0.0, 0.0, 0.0);
    wb::PlannerConfig config;
    config.perception = perception;
    wb::Planner planner(config, map_of(boxes), robot);
    EXPECT_EQ(planner.submit_goal({5.0, 0.0, 0.0}).action, GoalAction::Accepted);
    std::vector<wb::mpc::Control> commands;
    while (planner.time() < 60.0 && planner.step()) commands.push_back(planner.last_cycle().command);
    EXPECT_LT(distance_to(robot, 5.0, 0.0), 0.15);
    EXPECT_EQ(planner.counts().scans, 0);
    EXPECT_EQ(planner.counts().perceived_boxes, 0);
    return commands;
  };
  const auto with = run(true), without = run(false);
  ASSERT_GT(with.size(), 100u);
  ASSERT_EQ(with.size(), without.size());
  for (std::size_t k = 0; k < with.size(); ++k) ASSERT_EQ(with[k], without[k]) << "cycle " << k;
}

TEST(Planner, WithPerceptionOffTakesTheScansAndLeavesThemOut)
{
  // With perception off the planner still takes the robot's scans every cycle, so that a robot that queues them does
  // not pile them up, and plans as if there were none
  const wb::Box crate{"crate", {3.0, 2.0, 0.25}, {1.0, 1.0, 0.5}};
  auto robot = lidar_robot_at(0.0, 0.0, 0.0, [&](double, const wb::mpc::State &) {
    auto seen = yard();
    seen.push_back(crate);
    return seen;
  });
  wb::PlannerConfig config;
  config.perception = false;
  wb::Planner planner(config, map_of(yard()), robot);
  ASSERT_EQ(planner.submit_goal({2.0, 0.0, 0.0}).action, GoalAction::Accepted);
  std::size_t most_queued = 0;
  Events events;
  while (planner.time() < 40.0) {
    const bool active = planner.step();
    events.take(planner);
    most_queued = std::max(most_queued, robot.queued());
    if (!active) break;
  }
  ASSERT_NE(events.last(GoalEventKind::Reached), nullptr);
  EXPECT_EQ(most_queued, 0u);
  EXPECT_EQ(planner.counts().scans, 0);
  EXPECT_EQ(planner.counts().perceived_boxes, 0);
}

TEST(Planner, RoutesAroundAPerceivedBox)
{
  // A crate that is not on the map stands in the way; the lidar sees it. The first route runs through it; once the
  // crate is perceived the planner plans around it, and the robot never touches it
  const wb::Box crate{"crate", {3.0, 0.0, 0.25}, {1.0, 1.2, 0.5}};
  auto robot = lidar_robot_at(0.0, 0.0, 0.0, [&](double, const wb::mpc::State &) {
    auto seen = yard();
    seen.push_back(crate);
    return seen;
  });
  wb::Planner planner({}, map_of(yard()), robot);
  ASSERT_EQ(planner.submit_goal({6.0, 0.0, 0.0}).action, GoalAction::Accepted);
  double nearest = INFINITY, widest = 0.0;
  long boxes = 0;
  bool through = false;
  Events events;
  while (planner.time() < 90.0) {
    const bool active = planner.step();
    events.take(planner);
    nearest = std::min(nearest, hull_distance(robot, crate));
    boxes = std::max(boxes, planner.counts().perceived_boxes);
    if (const wb::mpc::Route * route = planner.route())
      for (const auto & p : route->points()) {
        if (std::abs(p.x() - 3.0) < 0.5) widest = std::max(widest, std::abs(p.y()));
        through = through || (std::abs(p.x() - 3.0) < 0.5 && std::abs(p.y()) < 0.6);
      }
    if (!active) break;
  }
  ASSERT_NE(events.last(GoalEventKind::Reached), nullptr);
  EXPECT_LT(distance_to(robot, 6.0, 0.0), 0.15);
  EXPECT_GT(planner.counts().scans, 50);
  EXPECT_GT(boxes, 0) << "the crate reached the planners as perceived boxes";
  EXPECT_EQ(planner.counts().worker_cycles, 0) << "a crate is no worker";
  EXPECT_TRUE(through) << "the first route ran through the crate";
  EXPECT_NE(events.last(GoalEventKind::ReplanRequested), nullptr);
  EXPECT_GT(widest, 0.6) << "the route must pass beside the crate";
  EXPECT_GT(nearest, 0.0) << "the base never touches the crate";
}

TEST(Planner, FindsARouteFromBesideAPerceivedBox)
{
  // A stack that is not on the map stands 4 cm beside the robot; by the time the goal comes, the lidar has put it into
  // the route map, where its cells reach under the robot's padded hull. The search still starts and gives a route: the
  // route map leaves out what is under the robot. (Whether the robot then drives off is the MPC's matter, with its own
  // margins.)
  const wb::Box stack{"stack", {0.0, hull_reach().side + 0.04 + 0.3, 0.5}, {0.8, 0.6, 1.0}};
  auto robot = lidar_robot_at(0.0, 0.0, 0.0, [&](double, const wb::mpc::State &) {
    auto seen = yard();
    seen.push_back(stack);
    return seen;
  });
  wb::Planner planner({}, map_of(yard()), robot);
  while (planner.time() < 4.0) planner.step();
  ASSERT_GT(planner.counts().perceived_boxes, 0);
  ASSERT_EQ(planner.submit_goal({4.0, 0.0, 0.0}).action, GoalAction::Accepted);
  Events events;
  events.run(planner, 6.0);
  const auto * failed = events.last(GoalEventKind::Failed);
  ASSERT_EQ(failed, nullptr) << failed->reason;
  EXPECT_NE(events.last(GoalEventKind::RouteAccepted), nullptr);
}

namespace
{
// A lidar that hands its scans over two at a time and spoils some of them: `spoil` changes a scan and says whether
// it did.
class GlitchyLidarRobot : public scan_support::LidarRobot
{
public:
  using Spoil = std::function<bool(wb::routing::LidarObservation &)>;
  GlitchyLidarRobot(scan_support::LidarRobot::Scene scene, Spoil spoil)
  : LidarRobot(carry_at(0.0, 0.0, 0.0), setup().limits().breakaway, setup().urdf(), std::move(scene)),
    spoil_(std::move(spoil))
  {
  }
  std::vector<wb::routing::LidarObservation> take_scans() override
  {
    if (queued() < 2) return {};
    auto scans = scan_support::LidarRobot::take_scans();
    for (auto & scan : scans) {
      ++taken;
      bad += spoil_(scan);
    }
    return scans;
  }
  long taken = 0, bad = 0;

private:
  Spoil spoil_;
};

// Runs to the goal behind a crate that only the lidar shows: reached, every scan that was not spoiled accepted, and
// the crate never touched.
void expect_around_the_crate(GlitchyLidarRobot & robot, wb::Planner & planner, const wb::Box & crate)
{
  ASSERT_EQ(planner.submit_goal({6.0, 0.0, 0.0}).action, GoalAction::Accepted);
  Events events;
  double nearest = INFINITY;
  while (planner.time() < 90.0) {
    bool active = false;
    ASSERT_NO_THROW(active = planner.step());
    events.take(planner);
    nearest = std::min(nearest, hull_distance(robot, crate));
    if (!active) break;
  }
  ASSERT_NE(events.last(GoalEventKind::Reached), nullptr);
  EXPECT_EQ(planner.counts().scans, robot.taken - robot.bad);
  EXPECT_GT(nearest, 0.0) << "the base never touches the crate";
}
}  // namespace

TEST(Planner, DropsAScanThatIsNotValidAndGoesOn)
{
  // A scan the perception refuses (here every seventh: a sensor pose that is not finite) is dropped, whether it comes
  // first or second of the two handed over; the planner goes on with the others and still goes around the crate they
  // show
  const wb::Box crate{"crate", {3.0, 0.0, 0.25}, {1.0, 1.2, 0.5}};
  GlitchyLidarRobot robot(
    [&](double, const wb::mpc::State &) {
      auto seen = yard();
      seen.push_back(crate);
      return seen;
    },
    [](wb::routing::LidarObservation & scan) {
      if (scan.scan % 7 != 0) return false;
      scan.batches[0].sensor.x = std::numeric_limits<double>::quiet_NaN();
      return true;
    });
  wb::Planner planner({}, map_of(yard()), robot);
  expect_around_the_crate(robot, planner, crate);
  EXPECT_GT(robot.bad, 5);
}

TEST(Planner, DropsAScanStampedAheadOfTheRobotsClock)
{
  // One scan carries times far ahead of the robot's clock (another clock, another unit). It is dropped; had it gone
  // into the perception, every later scan would end before it and be refused
  const wb::Box crate{"crate", {3.0, 0.0, 0.25}, {1.0, 1.2, 0.5}};
  GlitchyLidarRobot robot(
    [&](double, const wb::mpc::State &) {
      auto seen = yard();
      seen.push_back(crate);
      return seen;
    },
    [](wb::routing::LidarObservation & scan) {
      if (scan.scan != 4) return false;
      for (double * t : {&scan.t_start, &scan.t_end, &scan.t_received, &scan.batches[0].t}) *t += 1000.0;
      return true;
    });
  wb::Planner planner({}, map_of(yard()), robot);
  expect_around_the_crate(robot, planner, crate);
  EXPECT_EQ(robot.bad, 1);
  EXPECT_GT(planner.counts().scans, 50);
}

namespace
{
// A robot that drives straight on at 0.3 m/s whatever it is commanded, until told to obey.
class RunawayRobot : public wb::Robot
{
public:
  explicit RunawayRobot(wb::KinematicRobot robot) : robot_(std::move(robot)) {}
  double time() const override { return robot_.time(); }
  const wb::mpc::State & state() const override { return robot_.state(); }
  const wb::mpc::Control & executed() const override { return robot_.executed(); }
  bool at_rest() const override { return robot_.at_rest(); }
  void step(const wb::RobotCommand & command, double dt) override
  {
    wb::RobotCommand sent = command;
    if (!obeys) {
      sent.v = drive;
      sent.omega = 0.0;
    }
    robot_.step(sent, dt);
  }
  bool obeys = false;
  double drive = 0.3;  // the speed it drives at while it does not obey

private:
  wb::KinematicRobot robot_;
};
}  // namespace

TEST(Planner, StopCheckHoldsARobotThatDrivesOnTowardsABox)
{
  // The robot ignores its commands and drives straight at a crate that its route goes around. The stop check turns
  // the first command after which the robot could no longer come to rest clear of the crate into a hold; from that
  // cycle on the robot obeys, and it comes to rest before the crate
  auto boxes = yard();
  const wb::Box crate{"crate", {3.5, 0.0, 0.25}, {1.0, 1.2, 0.5}};
  boxes.push_back(crate);
  const double front = hull_reach().front;
  RunawayRobot robot(robot_at(0.0, 0.0, 0.0));
  wb::Planner planner({}, map_of(boxes), robot);
  ASSERT_EQ(planner.submit_goal({6.0, 0.0, 0.0}).action, GoalAction::Accepted);
  double first_hold_s = INFINITY, nearest = INFINITY;
  while (planner.time() < 20.0 && planner.time() < first_hold_s + 5.0) {
    planner.step();
    nearest = std::min(nearest, base_distance(robot, crate));
    if (!robot.obeys && planner.counts().stop_holds > 0) {
      robot.obeys = true;
      first_hold_s = planner.time();
    }
  }
  ASSERT_TRUE(std::isfinite(first_hold_s)) << "the stop check never held";
  EXPECT_GT(nearest, front + 0.02) << "the base stays clear of the crate";
  EXPECT_LT(nearest, front + 0.5) << "the hold came when the room was needed, not earlier";

  // the holds are counted since the planner was made: a new goal and its route do not start the count again. The
  // robot first backs away from the crate by itself, to where a route can start
  robot.obeys = false;
  robot.drive = -0.3;
  for (int k = 0; k < 150; ++k) planner.step();
  robot.obeys = true;
  planner.take_goal_events();
  long held = planner.counts().stop_holds;
  ASSERT_GT(held, 0);
  ASSERT_EQ(planner.submit_goal({0.5, 1.5, 0.0}).action, GoalAction::Accepted);
  Events events;
  const double limit_s = planner.time() + 60.0;
  while (planner.time() < limit_s) {
    const bool active = planner.step();
    events.take(planner);
    ASSERT_GE(planner.counts().stop_holds, held) << "at " << planner.time() << " s";
    held = planner.counts().stop_holds;
    if (!active) break;
  }
  EXPECT_NE(events.last(GoalEventKind::RouteAccepted), nullptr);
}

namespace
{
// A worker for the synthetic lidar: a column the size of a person.
wb::Box worker_at(double x, double y)
{
  return {"worker", {x, y, 0.9}, {0.5, 0.5, 1.8}};
}
const wb::medium::WorkerConfig & workers()
{
  return setup().config().workers;
}
// The yard with a wall across it at x = 3 that leaves a 2.6 m gap at the lane and, with `second_gap`, a 1.2 m gap
// along the north wall. A worker standing in the middle of the wide gap leaves room to pass beside its body, but not
// beside its box grown by the workers' clearance.
std::vector<wb::Box> walled_yard(bool second_gap)
{
  auto boxes = yard();
  boxes.push_back(wall("across south", 3.0, -2.15, 0.2, 1.7));
  if (second_gap) boxes.push_back(wall("across middle", 3.0, 1.525, 0.2, 0.45));
  else boxes.push_back(wall("across north", 3.0, 2.15, 0.2, 1.7));
  return boxes;
}
}  // namespace

TEST(Planner, ShowsTheWorkerWhereItIsNow)
{
  // A worker walks across the lane at 0.8 m/s: what the planner shows lies on it. A robot that lost its clock has no
  // "now" for a walking worker: none is shown
  struct LosesItsClock : scan_support::LidarRobot
  {
    using LidarRobot::LidarRobot;
    double time() const override { return lost ? NAN : LidarRobot::time(); }
    bool lost = false;
  };
  const auto worker = [](double t) { return worker_at(3.0, -2.4 + 0.8 * t); };
  LosesItsClock robot(carry_at(0.0, 0.0, 0.0), setup().limits().breakaway, setup().urdf(), [&](double t, const wb::mpc::State &) {
    auto seen = yard();
    seen.push_back(worker(t));
    return seen;
  });
  wb::Planner planner({}, map_of(yard()), robot);
  EXPECT_TRUE(planner.perceived().workers.empty());
  ASSERT_EQ(planner.submit_goal({6.0, 0.0, 0.0}).action, GoalAction::Accepted);
  while (planner.time() < 4.0) planner.step();
  const auto workers = planner.perceived().workers;
  ASSERT_EQ(workers.size(), 1u);
  EXPECT_LT((workers[0].center - worker(planner.time()).center).head<2>().norm(), 0.2);
  EXPECT_NEAR(workers[0].size.z(), 1.8, 0.3);
  robot.lost = true;
  EXPECT_TRUE(planner.perceived().workers.empty());
}

TEST(Planner, WaitsForAWorkerCrossingTheLane)
{
  // A worker stands beside the lane, then walks across it at 0.8 m/s, 3 m ahead of where the robot started and just
  // when the robot would get there. The lidar tracks the worker; the planners keep its path clear by the workers'
  // clearance, so the robot lets it pass and then drives on to the goal
  const double start_s = 5.5;
  const auto worker = [&](double t) { return worker_at(3.0, std::clamp(-2.4 + 0.8 * (t - start_s), -2.4, 2.4)); };
  auto robot = lidar_robot_at(0.0, 0.0, 0.0, [&](double t, const wb::mpc::State &) {
    auto seen = yard();
    seen.push_back(worker(t));
    return seen;
  });
  wb::Planner planner({}, map_of(yard()), robot);
  ASSERT_EQ(planner.submit_goal({6.0, 0.0, 0.0}).action, GoalAction::Accepted);
  Events events;
  double clearance = INFINITY, stood_s = 0.0, still_since = NAN;  // stood_s: the longest standstill of the crossing
  while (planner.time() < 90.0) {
    const bool active = planner.step();
    events.take(planner);
    clearance = std::min(clearance, hull_distance(robot, worker(planner.time())));
    const bool crossing = planner.time() > start_s && planner.time() < start_s + 6.0;
    if (!crossing || std::abs(robot.executed()(0)) >= 0.01) still_since = NAN;
    else if (std::isnan(still_since)) still_since = planner.time();
    else stood_s = std::max(stood_s, planner.time() - still_since);
    if (!active) break;
  }
  ASSERT_NE(events.last(GoalEventKind::Reached), nullptr);
  EXPECT_GT(planner.counts().worker_cycles, 0);
  EXPECT_GE(clearance, workers().clearance_m) << "the base keeps the workers' clearance";
  EXPECT_GE(stood_s, 1.0) << "the robot stands and waits while the worker crosses";
  EXPECT_EQ(planner.counts().backoffs, 0);
  EXPECT_EQ(events.last(GoalEventKind::Blocked), nullptr);
}

TEST(Planner, BacksOffFromAWorkerWalkingIn)
{
  // A worker walks down the lane at the robot and stops 0.3 m before its nose. The robot holds while the worker
  // comes; where it then stands it has no room to turn beside the worker. After the wait it backs straight off, by no
  // more than the back-off's length, plans again from there and passes the worker
  const double start_s = 4.0, front = hull_reach().front;
  double at = 4.2, since = start_s;  // the worker's x, and the time it was last moved
  bool standing = false;
  auto robot = lidar_robot_at(0.0, 0.0, 0.0, [&](double t, const wb::mpc::State & x) {
    if (!standing && t > since) {
      at -= 0.8 * (t - since);
      since = t;
      standing = at - 0.25 - (x(0) + front) <= 0.3;
    }
    auto seen = yard();
    seen.push_back(worker_at(at, 0.0));
    return seen;
  });
  wb::PlannerConfig config;
  config.stall_s = 2.0;  // shorter than the hold for the worker: held by a worker is not stalled
  wb::Planner planner(config, map_of(yard()), robot);
  ASSERT_EQ(planner.submit_goal({6.0, 0.0, 0.0}).action, GoalAction::Accepted);
  Events events;
  double clearance = INFINITY, farthest = 0.0, retreat = 0.0, ended_s = INFINITY;
  while (planner.time() < 120.0) {
    const bool active = planner.step();
    events.take(planner);
    clearance = std::min(clearance, hull_distance(robot, worker_at(at, 0.0)));
    // up to a second after the first back-off ends (the braking is part of it): how far the base came and went back
    if (!std::isfinite(ended_s) && planner.counts().backoffs > 0) ended_s = planner.time();
    if (planner.time() <= ended_s + 1.0) {
      farthest = std::max(farthest, robot.state()(0));
      retreat = std::max(retreat, farthest - robot.state()(0));
    }
    if (!active) break;
  }
  EXPECT_GT(planner.counts().worker_cycles, 0);
  ASSERT_GT(planner.counts().backoffs, 0);
  EXPECT_GT(retreat, 0.05);
  EXPECT_LE(retreat, workers().backoff_m + 0.02);
  EXPECT_GT(clearance, 0.0) << "the base never touches the worker";
  EXPECT_NE(events.last(GoalEventKind::Reached), nullptr);
  EXPECT_EQ(events.last(GoalEventKind::Blocked), nullptr) << "the back-off took the place of the report";
}

TEST(Planner, ACancelEndsTheBackOff)
{
  // The same worker, and the goal is canceled while the robot backs off: the back-off ends with the goal. The robot
  // brakes where it is; the next goal starts with a fresh wait and is reached
  const double start_s = 4.0, front = hull_reach().front;
  double at = 4.2, since = start_s;
  bool standing = false;
  auto robot = lidar_robot_at(0.0, 0.0, 0.0, [&](double t, const wb::mpc::State & x) {
    if (!standing && t > since) {
      at -= 0.8 * (t - since);
      since = t;
      standing = at - 0.25 - (x(0) + front) <= 0.3;
    }
    auto seen = yard();
    seen.push_back(worker_at(at, 0.0));
    return seen;
  });
  wb::Planner planner({}, map_of(yard()), robot);
  ASSERT_EQ(planner.submit_goal({6.0, 0.0, 0.0}).action, GoalAction::Accepted);
  Events events;
  double farthest = 0.0;
  while (planner.time() < 60.0 && !(farthest - robot.state()(0) > 0.1)) {  // until it has backed 0.1 m off
    ASSERT_TRUE(planner.step());
    farthest = std::max(farthest, robot.state()(0));
  }
  ASSERT_GT(farthest - robot.state()(0), 0.1);
  ASSERT_EQ(planner.counts().backoffs, 0) << "the back-off is still under way";
  const double canceled_x = robot.state()(0), canceled_s = planner.time();
  ASSERT_EQ(planner.cancel_goal().action, GoalAction::Applied);
  double lowest = canceled_x;
  while (planner.time() < canceled_s + 3.0) {
    planner.step();
    lowest = std::min(lowest, robot.state()(0));
  }
  EXPECT_GT(lowest, canceled_x - 0.05) << "the robot brakes; it does not back on without a goal";
  EXPECT_NEAR(robot.executed()(0), 0.0, 1e-6);
  EXPECT_EQ(planner.counts().backoffs, 1) << "a back-off that moved the robot is counted when its goal ends";

  ASSERT_EQ(planner.submit_goal({6.0, 0.0, 0.0}).action, GoalAction::Accepted);
  EXPECT_TRUE(events.run(planner, canceled_s + 3.0 + 90.0));
  EXPECT_NE(events.last(GoalEventKind::Reached), nullptr);
  EXPECT_EQ(events.last(GoalEventKind::Failed), nullptr);
}

TEST(Planner, RoutesAroundAStandingWorker)
{
  // A worker stands on the lane. Its box, grown by the workers' clearance, is a block in the route map: the route
  // passes beside it, and the base keeps the clearance all the way
  const wb::Box worker = worker_at(3.0, 0.0);
  auto robot = lidar_robot_at(0.0, 0.0, 0.0, [&](double, const wb::mpc::State &) {
    auto seen = yard();
    seen.push_back(worker);
    return seen;
  });
  wb::Planner planner({}, map_of(yard()), robot);
  ASSERT_EQ(planner.submit_goal({6.0, 0.0, 0.0}).action, GoalAction::Accepted);
  Events events;
  double clearance = INFINITY, beside = INFINITY;
  while (planner.time() < 90.0) {
    const bool active = planner.step();
    events.take(planner);
    clearance = std::min(clearance, hull_distance(robot, worker));
    // where the route passes the worker: the last route tracked before the base is there
    if (const wb::mpc::Route * route = planner.route(); route && robot.state()(0) < 3.0) {
      double here = INFINITY;
      for (const auto & p : route->points())
        if (std::abs(p.x() - 3.0) < 0.25) here = std::min(here, std::abs(p.y()));
      if (std::isfinite(here)) beside = here;
    }
    if (!active) break;
  }
  ASSERT_NE(events.last(GoalEventKind::Reached), nullptr);
  ASSERT_TRUE(std::isfinite(beside));
  EXPECT_GT(beside, 0.25 + workers().clearance_m + hull_reach().side) << "the route passes outside the worker's block";
  EXPECT_GE(clearance, workers().clearance_m);
  EXPECT_EQ(planner.counts().backoffs, 0);
}

TEST(Planner, TakesTheLongWayRoundAWorkerOnlyAfterTheWait)
{
  // A worker stands in the gap the route goes through; the only other way is through the far gap, much longer than
  // what was left of the route. The robot does not take it at once: the worker may walk on. After the workers' wait
  // it does, and reaches the goal
  const wb::Box worker = worker_at(3.0, 0.0);
  auto robot = lidar_robot_at(0.0, 0.0, 0.0, [&](double, const wb::mpc::State &) {
    auto seen = walled_yard(true);
    seen.push_back(worker);
    return seen;
  });
  wb::Planner planner({}, map_of(walled_yard(true)), robot);
  ASSERT_EQ(planner.submit_goal({5.0, 0.0, 0.0}).action, GoalAction::Accepted);
  Events events;
  // through_y: where the base crossed the wall's line; long_way_s: when the tracked route first led through the far gap
  double clearance = INFINITY, through_y = NAN, long_way_s = INFINITY;
  while (planner.time() < 110.0) {
    const bool active = planner.step();
    events.take(planner);
    clearance = std::min(clearance, hull_distance(robot, worker));
    if (std::isnan(through_y) && robot.state()(0) > 3.0) through_y = robot.state()(1);
    if (const wb::mpc::Route * route = planner.route(); route && !std::isfinite(long_way_s))
      for (const auto & p : route->points())
        if (std::abs(p.x() - 3.0) < 0.25 && p.y() > 1.75) long_way_s = planner.time();
    if (!active) break;
  }
  EXPECT_GT(through_y, 1.75) << "the robot went through the far gap";
  // the long way is the route accepted last before one led through the far gap; the wait runs from the worker's
  // block, the last thing to have the route planned again before it
  ASSERT_TRUE(std::isfinite(long_way_s));
  const auto * long_way = events.last(GoalEventKind::RouteAccepted, long_way_s);
  ASSERT_NE(long_way, nullptr);
  const auto * block = events.last(GoalEventKind::ReplanRequested, long_way->applied_at);
  ASSERT_NE(block, nullptr);
  EXPECT_GE(long_way->applied_at - block->applied_at, workers().wait_s - 1e-6);
  EXPECT_LT(long_way->applied_at - block->applied_at, workers().wait_s + 2.0);
  EXPECT_NE(events.last(GoalEventKind::Reached), nullptr);
  EXPECT_EQ(events.last(GoalEventKind::Failed), nullptr);
  EXPECT_GE(clearance, workers().clearance_m);
}

TEST(Planner, ReportsBlockedAndGoesOnWhenTheWorkerLeaves)
{
  // A worker stands in the only gap. No route is left, yet the goal does not fail: after the workers' wait the
  // planner reports "blocked" and keeps the goal. When the worker walks on, the route is found again and the robot
  // reaches the goal
  const double leaves_s = 30.0;
  const auto worker = [&](double t) { return worker_at(std::clamp(3.0 + 0.8 * (t - leaves_s), 3.0, 6.4), 0.0); };
  auto robot = lidar_robot_at(0.0, 0.0, 0.0, [&](double t, const wb::mpc::State &) {
    auto seen = walled_yard(false);
    seen.push_back(worker(t));
    return seen;
  });
  wb::Planner planner({}, map_of(walled_yard(false)), robot);
  ASSERT_EQ(planner.submit_goal({5.5, -2.0, 0.0}).action, GoalAction::Accepted);
  Events events;
  double clearance = INFINITY, through_s = INFINITY;
  while (planner.time() < 110.0) {
    const bool active = planner.step();
    events.take(planner);
    clearance = std::min(clearance, hull_distance(robot, worker(planner.time())));
    if (!std::isfinite(through_s) && robot.state()(0) > 3.0) through_s = planner.time();
    if (!active) break;
  }
  const auto * failed = events.last(GoalEventKind::Failed);
  ASSERT_EQ(failed, nullptr) << failed->reason;
  // the wait runs from the worker's block, the last thing to have the route planned again before the report
  const auto * blocked = events.next(GoalEventKind::Blocked);
  ASSERT_NE(blocked, nullptr);
  const auto * block = events.last(GoalEventKind::ReplanRequested, blocked->applied_at);
  ASSERT_NE(block, nullptr);
  EXPECT_GE(blocked->applied_at - block->applied_at, workers().wait_s - 1e-6);
  EXPECT_LT(blocked->applied_at - block->applied_at, workers().wait_s + 2.0);
  EXPECT_LT(blocked->applied_at, leaves_s);
  EXPECT_EQ(events.next(GoalEventKind::Blocked, blocked), nullptr) << "one report per wait";
  const auto * again = events.next(GoalEventKind::RouteAccepted, blocked);
  ASSERT_NE(again, nullptr);
  EXPECT_GT(again->applied_at, leaves_s) << "a route is found again once the worker has left";
  EXPECT_GT(through_s, leaves_s) << "the robot went through the gap only after the worker had left it";
  EXPECT_NE(events.last(GoalEventKind::Reached), nullptr);
  EXPECT_GE(clearance, workers().clearance_m);
  EXPECT_EQ(planner.counts().backoffs, 0);
}
