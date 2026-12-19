// The planner in real time, on a kinematic robot that keeps the wall clock: the medium planner and the perception run
// on their own threads, a goal is reached, a crate only the lidar shows is gone around, and a planner that is
// destroyed, or whose goal is canceled, while a plan is being made stops the work and holds.
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <memory>
#include <thread>

#include "wholebody/medium/closed_loop.hpp"
#include "wholebody/planner.hpp"

#include "planner_support.hpp"
#include "scan_support.hpp"

namespace wb = wholebody;
using wb::planner::GoalAction;
using wb::planner::GoalEventKind;
using namespace planner_support;

namespace
{
// A kinematic robot with the synthetic lidar whose steps keep the wall clock: a step ends at the next 20 ms of wall
// time, or at once when the planner's cycle took longer. now() is the time of the last step, from any thread.
class PacedRobot : public scan_support::LidarRobot
{
public:
  PacedRobot(double x, double y, double yaw, scan_support::LidarRobot::Scene scene)
  : LidarRobot(carry_at(x, y, yaw), setup().limits().breakaway, setup().urdf(), std::move(scene)), now_(time())
  {
  }
  double now() const override { return now_.load(std::memory_order_acquire); }
  void step(const wb::RobotCommand & command, double dt) override
  {
    using Clock = std::chrono::steady_clock;
    const auto period = std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(dt));
    const auto wall = Clock::now();
    next_ = started_ && next_ + period > wall ? next_ + period : wall;  // a late cycle: no catching up
    started_ = true;
    if (paced) std::this_thread::sleep_until(next_);
    LidarRobot::step(command, dt);
    now_.store(time(), std::memory_order_release);
  }
  bool paced = true;

private:
  std::atomic<double> now_;
  std::chrono::steady_clock::time_point next_;
  bool started_ = false;
};

scan_support::LidarRobot::Scene sees(std::vector<wb::Box> boxes)
{
  return [boxes = std::move(boxes)](double, const wb::mpc::State &) { return boxes; };
}

wb::PlannerConfig realtime()
{
  wb::PlannerConfig c;
  c.realtime = true;
  return c;
}

// Steps until the medium planner's thread has just been given a plan to make (in the step that returned last).
bool step_until_planning(wb::Planner & planner, double limit_s)
{
  while (planner.time() < limit_s) {
    const long before = planner.realtime_counts()->requests;
    planner.step();
    if (planner.realtime_counts()->requests > before) return true;
  }
  return false;
}
}  // namespace

TEST(PlannerConfig, RealtimeNeedsAnIterationBudget)
{
  // without a budget a plan ends at the solve cap's wall time: there is no delay a real-time run could assume
  PacedRobot robot(0.0, 0.0, 0.0, sees(yard()));
  wb::PlannerConfig c = realtime();
  c.iteration_budget = 0;
  EXPECT_THROW(wb::Planner(c, map_of(yard()), robot), std::invalid_argument);
  c.medium = false;  // the MPC alone makes no plans
  EXPECT_NO_THROW(wb::Planner(c, map_of(yard()), robot));
}

TEST(PlannerRealtime, LockstepHasNoRealtimeCounts)
{
  PacedRobot robot(0.0, 0.0, 0.0, sees(yard()));
  wb::Planner planner({}, map_of(yard()), robot);
  EXPECT_EQ(planner.realtime_counts(), nullptr);
  EXPECT_EQ(planner.counts().scan_backlog, 0);
}

TEST(PlannerRealtime, ReachesTheGoal)
{
  PacedRobot robot(0.0, 0.0, 0.0, sees(yard()));
  wb::Planner planner(realtime(), map_of(yard()), robot);
  ASSERT_NE(planner.realtime_counts(), nullptr);
  ASSERT_EQ(planner.submit_goal({2.5, 0.5, 0.0}).action, GoalAction::Accepted);
  const auto wall0 = std::chrono::steady_clock::now();
  Events events;
  ASSERT_TRUE(events.run(planner, 60.0)) << "still active at 60 s";
  const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
  ASSERT_NE(events.last(GoalEventKind::Reached), nullptr);
  EXPECT_LT(distance_to(robot, 2.5, 0.5), 0.15);
  EXPECT_GE(wall_s, 0.95 * planner.time()) << "the robot kept the wall clock";
  const auto counts = planner.realtime_counts();
  const wb::medium::RealtimeCounts & rt = *counts;
  EXPECT_GT(rt.requests, 5) << "the medium planner made its plans on its own thread";
  EXPECT_GT(rt.deliveries, 0);
  // every plan asked for ended as a result or was stopped (the goal's end stops one that is being made)
  EXPECT_EQ(rt.requests, static_cast<long>(rt.latency_s.size()) + rt.stopped);
  EXPECT_GT(planner.counts().following_cycles, 0) << "the MPC followed the plans";
  EXPECT_GT(planner.counts().scans, 10);
  EXPECT_GE(planner.counts().scan_backlog, 1) << "the scans went through the perception's thread";
  EXPECT_EQ(planner.counts().perceived_boxes, 0) << "the yard's walls are known";
}

TEST(PlannerRealtime, RoutesAroundAPerceivedBox)
{
  // as in lockstep: the first route runs through a crate the map lacks; perceived, it is planned around
  const wb::Box crate{"crate", {3.0, 0.0, 0.25}, {1.0, 1.2, 0.5}};
  auto seen = yard();
  seen.push_back(crate);
  PacedRobot robot(0.0, 0.0, 0.0, sees(seen));
  wb::Planner planner(realtime(), map_of(yard()), robot);
  ASSERT_EQ(planner.submit_goal({6.0, 0.0, 0.0}).action, GoalAction::Accepted);
  double nearest = INFINITY;
  long boxes = 0;
  Events events;
  while (planner.time() < 90.0) {
    const bool active = planner.step();
    events.take(planner);
    const double dx = std::max(0.0, std::abs(robot.state()(0) - crate.center.x()) - 0.5 * crate.size.x());
    const double dy = std::max(0.0, std::abs(robot.state()(1) - crate.center.y()) - 0.5 * crate.size.y());
    nearest = std::min(nearest, std::hypot(dx, dy));
    boxes = std::max(boxes, planner.counts().perceived_boxes);
    if (!active) break;
  }
  ASSERT_NE(events.last(GoalEventKind::Reached), nullptr);
  EXPECT_GT(boxes, 0) << "the crate reached the planners as perceived boxes";
  EXPECT_NE(events.last(GoalEventKind::ReplanRequested), nullptr);
  EXPECT_GT(nearest, 0.2) << "the base's centre stays clear of the crate";
  EXPECT_GE(planner.counts().scan_backlog, 1);
}

TEST(PlannerRealtime, AnInvalidScanIsDroppedAndThePerceptionGoesOn)
{
  // on its own thread the perception would stop for good at a scan it refuses: the planner drops such a scan before
  // (here every seventh: a sensor pose that is not finite; one stamped far ahead of the robot's clock; and one that
  // ends before the scan before it)
  class Glitchy : public PacedRobot
  {
  public:
    using PacedRobot::PacedRobot;
    std::vector<wb::routing::LidarObservation> take_scans() override
    {
      auto scans = PacedRobot::take_scans();
      for (auto & scan : scans) {
        ++taken;
        if (scan.scan % 7 == 0) {
          scan.batches[0].sensor.x = std::numeric_limits<double>::quiet_NaN();
          ++bad;
        } else if (scan.scan == 4) {
          for (double * t : {&scan.t_start, &scan.t_end, &scan.t_received, &scan.batches[0].t}) *t += 1000.0;
          ++bad;
        } else if (scan.scan == 11) {
          for (double * t : {&scan.t_start, &scan.t_end, &scan.t_received, &scan.batches[0].t}) *t -= 0.5;
          ++bad;
        }
      }
      return scans;
    }
    long taken = 0, bad = 0;
  };
  const wb::Box crate{"crate", {3.0, 2.0, 0.25}, {1.0, 1.0, 0.5}};
  auto seen = yard();
  seen.push_back(crate);
  Glitchy robot(0.0, 0.0, 0.0, sees(seen));
  wb::Planner planner(realtime(), map_of(yard()), robot);
  long boxes = 0;
  for (int k = 0; k < 200; ++k) {  // 4 s
    ASSERT_NO_THROW(planner.step()) << "cycle " << k;
    boxes = std::max(boxes, planner.counts().perceived_boxes);
  }
  EXPECT_GT(robot.bad, 5);
  EXPECT_EQ(planner.counts().scans, robot.taken - robot.bad);
  EXPECT_GT(boxes, 0) << "the crate beside the robot is perceived from the scans that are valid";
}

TEST(PlannerRealtime, DestroyedMidPlanJoins)
{
  // the planner ends while the medium planner makes a plan on its thread (and scans stream to the perception's): the
  // threads are stopped and joined
  PacedRobot robot(0.0, 0.0, 0.0, sees(yard()));
  robot.paced = false;  // a step returns as soon as the plan is asked for
  std::chrono::steady_clock::time_point t0;
  std::shared_ptr<const wb::medium::RealtimeCounts> counts;
  {
    wb::PlannerConfig c = realtime();
    c.iteration_budget = 120;  // a plan that outlasts a cycle
    wb::Planner planner(c, map_of(yard()), robot);
    ASSERT_EQ(planner.submit_goal({5.0, 0.0, 0.0}).action, GoalAction::Accepted);
    ASSERT_TRUE(step_until_planning(planner, 5.0)) << "a plan must be under way when the planner ends";
    counts = planner.realtime_counts();
    ASSERT_EQ(counts->stopped, 0);
    t0 = std::chrono::steady_clock::now();
  }
  EXPECT_LT(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), 1.0);
  EXPECT_EQ(counts->stopped, 1) << "the planner's end stopped the plan that was being made";
}

TEST(PlannerRealtime, CancelMidPlanHolds)
{
  PacedRobot robot(0.0, 0.0, 0.0, sees(yard()));
  robot.paced = false;  // until the cancel: a step returns as soon as the plan is asked for
  wb::Planner planner(realtime(), map_of(yard()), robot);
  ASSERT_EQ(planner.submit_goal({5.0, 0.0, 0.0}).action, GoalAction::Accepted);
  ASSERT_TRUE(step_until_planning(planner, 5.0));
  robot.paced = true;
  const auto counts = planner.realtime_counts();
  const wb::medium::RealtimeCounts & rt = *counts;
  const long requests = rt.requests;
  ASSERT_EQ(rt.stopped, 0);
  ASSERT_EQ(planner.cancel_goal().action, GoalAction::Applied);
  EXPECT_EQ(rt.stopped, 1) << "the cancel stopped the plan that was being made";
  Events events;
  for (int k = 0; k < 100; ++k) {  // 2 s: the robot brakes and holds
    EXPECT_FALSE(planner.step());
    events.take(planner);
  }
  EXPECT_NE(events.last(GoalEventKind::Canceled), nullptr);
  EXPECT_TRUE(robot.at_rest());
  EXPECT_EQ(rt.requests, requests) << "no plan is asked for without a goal";
  // the thread is there for the next goal
  ASSERT_EQ(planner.submit_goal({2.0, 0.0, 0.0}).action, GoalAction::Accepted);
  ASSERT_TRUE(events.run(planner, planner.time() + 60.0));
  EXPECT_NE(events.last(GoalEventKind::Reached), nullptr);
  EXPECT_GT(rt.requests, requests);
  EXPECT_GT(rt.deliveries, 0);
}
