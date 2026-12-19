// The worker policy's logic, without the simulated robot: who stands still, who is in the way, the blocks, the 10 s
// wait, "blocked", and resuming.
#include <gtest/gtest.h>

#include <cmath>

#include "wholebody/planner/worker_policy.hpp"

namespace planner = wholebody::planner;
namespace medium = wholebody::medium;
using Eigen::Vector2d;

namespace
{
// A straight route along +x from the robot at the origin, 12 m.
const std::vector<Vector2d> kRoute = {Vector2d(0.0, 0.0), Vector2d(12.0, 0.0)};

medium::Worker worker(const std::string & name, double x, double y, double vx = 0.0, double vy = 0.0, bool standing = false)
{
  return {name, Vector2d(x, y), Vector2d(0.25, 0.25), Vector2d(vx, vy), 1.8, standing};
}
planner::PolicyOutput step(planner::WorkerPolicy & policy, double t, std::vector<medium::Worker> workers, const std::vector<Vector2d> & route = kRoute)
{
  return policy.update({t, std::move(workers), route});
}
// A worker standing at (x, y) from t0: the policy's outputs every 0.1 s up to t1 (inclusive); the last one.
planner::PolicyOutput stand(planner::WorkerPolicy & policy, double t0, double t1, double x = 3.0, double y = 0.0, const std::string & name = "w")
{
  planner::PolicyOutput out;
  for (int k = 0; t0 + 0.1 * k <= t1 + 1e-9; ++k) out = step(policy, t0 + 0.1 * k, {worker(name, x, y)});
  return out;
}
}  // namespace

TEST(RouteBand, FlatAtTheRobotRoundedBeyond)
{
  const Vector2d half(0.65, 0.65);
  EXPECT_TRUE(planner::meets_route_band(kRoute, Vector2d(3.0, 0.0), half, 0.385, 6.0));
  EXPECT_TRUE(planner::meets_route_band(kRoute, Vector2d(3.0, 1.0), half, 0.385, 6.0));    // its edge 0.35 m from the line
  EXPECT_FALSE(planner::meets_route_band(kRoute, Vector2d(3.0, 1.1), half, 0.385, 6.0));   // 0.45 m: outside the band
  EXPECT_FALSE(planner::meets_route_band(kRoute, Vector2d(-1.0, 0.0), half, 0.385, 6.0));  // behind the robot
  EXPECT_FALSE(planner::meets_route_band(kRoute, Vector2d(7.0, 0.0), half, 0.385, 6.0));   // beyond the reach (6.35 m)
  EXPECT_TRUE(planner::meets_route_band(kRoute, Vector2d(6.5, 0.0), half, 0.385, 6.0));
  // round a corner: the band follows the route, and is rounded at the corner
  const std::vector<Vector2d> corner = {Vector2d(0.0, 0.0), Vector2d(2.0, 0.0), Vector2d(2.0, 4.0)};
  EXPECT_TRUE(planner::meets_route_band(corner, Vector2d(2.0, 3.0), half, 0.385, 6.0));
  EXPECT_FALSE(planner::meets_route_band(corner, Vector2d(4.0, 0.0), half, 0.385, 6.0));  // straight on, off the route
  EXPECT_TRUE(planner::meets_route_band(corner, Vector2d(2.9, -0.9), half, 0.385, 6.0));  // at the corner's outside: 0.35 m
  EXPECT_FALSE(planner::meets_route_band({}, Vector2d(0.0, 0.0), half, 0.385, 6.0));      // no route
}

TEST(WorkerPolicy, StillAfterTwoSeconds)
{
  planner::WorkerPolicy policy{medium::WorkerConfig{}};
  for (int k = 0; k <= 19; ++k) EXPECT_TRUE(step(policy, 0.1 * k, {worker("w", 3.0, 0.0, 0.1, 0.0)}).still.empty()) << k;
  EXPECT_EQ(step(policy, 2.0, {worker("w", 3.0, 0.0, 0.1, 0.0)}).still.count("w"), 1u);
  // a worker who slows only for a moment is not standing: the two seconds start again
  planner::WorkerPolicy other{medium::WorkerConfig{}};
  for (int k = 0; k <= 15; ++k) step(other, 0.1 * k, {worker("w", 3.0, 0.0, 0.1, 0.0)});
  step(other, 1.6, {worker("w", 3.0, 0.0, 0.8, 0.0)});
  for (int k = 17; k <= 35; ++k) EXPECT_TRUE(step(other, 0.1 * k, {worker("w", 3.0, 0.0, 0.1, 0.0)}).still.empty()) << k;
  EXPECT_FALSE(step(other, 3.7, {worker("w", 3.0, 0.0, 0.1, 0.0)}).still.empty());
}

TEST(WorkerPolicy, StillWorkerAheadBlocks)
{
  planner::WorkerPolicy policy{medium::WorkerConfig{}};
  int changes = 0;
  planner::PolicyOutput out;
  for (int k = 0; k <= 40; ++k) {
    out = step(policy, 0.1 * k, {worker("w", 3.0, 0.0)});
    changes += out.blocks_changed;
    if (k < 20) EXPECT_TRUE(out.blocks.empty());
  }
  ASSERT_EQ(out.blocks.size(), 1u);
  EXPECT_EQ(out.blocks.front().worker, "w");
  EXPECT_LT((out.blocks.front().center - Vector2d(3.0, 0.0)).norm(), 1e-12);
  EXPECT_LT((out.blocks.front().half - Vector2d(0.65, 0.65)).norm(), 1e-12);  // 0.25 + 0.4
  EXPECT_EQ(changes, 1);
  EXPECT_TRUE(policy.blocked());
}

TEST(WorkerPolicy, AWorkerFoundStandingBlocksAtOnce)
{
  // perception watched it stand for its own confirmation time
  planner::WorkerPolicy policy{medium::WorkerConfig{}};
  const auto out = step(policy, 5.0, {worker("stood/1", 3.0, 0.0, 0.0, 0.0, true)});
  EXPECT_EQ(out.still.count("stood/1"), 1u);
  ASSERT_EQ(out.blocks.size(), 1u);
  EXPECT_TRUE(out.blocks_changed);
}

TEST(WorkerPolicy, WorkerBesideOrBehindDoesNotBlock)
{
  planner::WorkerPolicy policy{medium::WorkerConfig{}};
  planner::PolicyOutput out;
  for (int k = 0; k <= 40; ++k) out = step(policy, 0.1 * k, {worker("beside", 3.0, 1.1), worker("behind", -1.0, 0.0)});
  EXPECT_TRUE(out.blocks.empty());
  EXPECT_FALSE(policy.blocked());
  EXPECT_EQ(out.still.count("beside"), 1u);  // the medium planner still keeps its distance and slows
  EXPECT_EQ(out.still.count("behind"), 1u);
  // a walking worker in the lane is the medium planner's matter (people first), never a route block
  planner::WorkerPolicy walking{medium::WorkerConfig{}};
  for (int k = 0; k <= 40; ++k) out = step(walking, 0.1 * k, {worker("w", 3.0, 0.5 - 0.08 * k, 0.0, -0.8)});
  EXPECT_TRUE(out.blocks.empty());
  EXPECT_TRUE(out.still.empty());
}

TEST(WorkerPolicy, JitterDoesNotFlickerTheBlock)
{
  // a track's speed flickering around the thresholds (0.1 / 0.25 m/s every 0.1 s, its position within a centimetre):
  // the block stays, and nothing asks for a re-plan after the first. Mutant: no hysteresis
  planner::WorkerPolicy policy{medium::WorkerConfig{}};
  ASSERT_EQ(stand(policy, 0.0, 2.5).blocks.size(), 1u);
  for (int k = 1; k <= 50; ++k) {
    const double speed = k % 2 ? 0.25 : 0.1, sign = (k / 2) % 2 ? 1.0 : -1.0;
    const auto out = step(policy, 2.5 + 0.1 * k, {worker("w", 3.0 + 0.01 * sign, 0.0, sign * speed, 0.0)});
    EXPECT_EQ(out.blocks.size(), 1u) << k;
    EXPECT_FALSE(out.blocks_changed) << k;
    EXPECT_EQ(out.still.count("w"), 1u) << k;
  }
}

TEST(WorkerPolicy, WalkingAgainLiftsTheBlock)
{
  planner::WorkerPolicy policy{medium::WorkerConfig{}};
  ASSERT_EQ(stand(policy, 0.0, 3.0).blocks.size(), 1u);
  planner::PolicyOutput out;
  for (int k = 1; k <= 4; ++k) {  // 0.4 m/s: 0.16 m so far, under walk_m; 0.3 s of it, under walk_s
    out = step(policy, 3.0 + 0.1 * k, {worker("w", 3.0, -0.04 * k, 0.0, -0.4)});
    EXPECT_EQ(out.blocks.size(), 1u) << k;
  }
  step(policy, 3.5, {worker("w", 3.0, -0.20, 0.0, -0.4)});
  out = step(policy, 3.6, {worker("w", 3.0, -0.24, 0.0, -0.4)});  // 0.5 s above walk_speed_mps
  EXPECT_TRUE(out.blocks.empty());
  EXPECT_TRUE(out.blocks_changed);
  EXPECT_TRUE(out.still.empty());
  EXPECT_FALSE(policy.blocked());
  // ... or it shuffled walk_m away without ever being fast
  planner::WorkerPolicy slow{medium::WorkerConfig{}};
  ASSERT_EQ(stand(slow, 0.0, 3.0).blocks.size(), 1u);
  EXPECT_EQ(step(slow, 3.1, {worker("w", 3.0, -0.29, 0.0, -0.1)}).blocks.size(), 1u);
  out = step(slow, 3.2, {worker("w", 3.0, -0.31, 0.0, -0.1)});
  EXPECT_TRUE(out.blocks.empty());
  EXPECT_TRUE(out.blocks_changed);
}

TEST(WorkerPolicy, VanishedWorkerLiftsTheBlock)
{
  // A blocking worker absent from the input (a track ended, a standing detection withdrawn): the block
  // lifts at once. Mutant: the block kept for a worker no longer reported
  planner::WorkerPolicy policy{medium::WorkerConfig{}};
  ASSERT_EQ(stand(policy, 0.0, 3.0).blocks.size(), 1u);
  const auto out = step(policy, 3.1, {});
  EXPECT_TRUE(out.blocks.empty());
  EXPECT_TRUE(out.blocks_changed);
  EXPECT_FALSE(policy.blocked());
  // back again, it has to stand its two seconds anew
  EXPECT_TRUE(step(policy, 3.2, {worker("w", 3.0, 0.0)}).blocks.empty());
}

TEST(WorkerPolicy, ABlockStaysWhileTheWorkerStandsWhateverTheRoute)
{
  // the robot took another way: the worker no longer meets the route, but the block stays in the map while the worker
  // stands there, or the next re-plan would choose the blocked way again
  planner::WorkerPolicy policy{medium::WorkerConfig{}};
  ASSERT_EQ(stand(policy, 0.0, 3.0).blocks.size(), 1u);
  const std::vector<Vector2d> detour = {Vector2d(0.0, 0.0), Vector2d(0.0, 8.0)};
  const auto out = step(policy, 3.1, {worker("w", 3.0, 0.0)}, detour);
  EXPECT_EQ(out.blocks.size(), 1u);
  EXPECT_FALSE(out.blocks_changed);
}

TEST(WorkerPolicy, ShortDetourAdoptedAtOnce)
{
  planner::WorkerPolicy policy{medium::WorkerConfig{}};
  EXPECT_TRUE(policy.may_adopt(40.0, 8.0, 0.0));  // not blocked: any route
  stand(policy, 0.0, 2.0);                        // the block begins at 2.0 s
  ASSERT_TRUE(policy.blocked());
  EXPECT_TRUE(policy.may_adopt(9.5, 8.0, 2.0));   // 1.5 m and 19 % longer
  EXPECT_TRUE(policy.may_adopt(10.0, 8.0, 2.0));  // exactly 25 %
  EXPECT_FALSE(policy.may_adopt(10.1, 8.0, 2.0));
  EXPECT_FALSE(policy.may_adopt(35.1, 30.0, 2.0));  // 17 % but more than 5 m longer
  EXPECT_TRUE(policy.may_adopt(35.0, 30.0, 2.0));
}

TEST(WorkerPolicy, LongDetourWaitsForTheWait)
{
  planner::WorkerPolicy policy{medium::WorkerConfig{}};
  stand(policy, 0.0, 2.0);
  EXPECT_FALSE(policy.may_adopt(40.0, 8.0, 2.0 + 9.9));
  EXPECT_TRUE(policy.may_adopt(40.0, 8.0, 2.0 + 10.0));
}

TEST(WorkerPolicy, BlockedOnceAfterTheWait)
{
  planner::WorkerPolicy policy{medium::WorkerConfig{}};
  stand(policy, 0.0, 2.0);
  policy.no_route(3.0);
  int events = 0;
  for (int k = 21; k <= 300; ++k) {
    const auto out = step(policy, 0.1 * k, {worker("w", 3.0, 0.0)});
    if (out.blocked_event) {
      ++events;
      EXPECT_NEAR(0.1 * k, 12.0, 1e-6);  // the block began at 2.0 s
    }
  }
  EXPECT_EQ(events, 1);
  // a search that finds a route never reports "blocked"
  planner::WorkerPolicy found{medium::WorkerConfig{}};
  for (int k = 0; k <= 300; ++k) EXPECT_FALSE(step(found, 0.1 * k, {worker("w", 3.0, 0.0)}).blocked_event);
  // a search that fails only after the wait reports at once
  planner::WorkerPolicy late{medium::WorkerConfig{}};
  stand(late, 0.0, 14.0);
  late.no_route(14.0);
  EXPECT_TRUE(step(late, 14.1, {worker("w", 3.0, 0.0)}).blocked_event);
  EXPECT_FALSE(step(late, 14.2, {worker("w", 3.0, 0.0)}).blocked_event);
}

TEST(WorkerPolicy, TwoWorkersBlockUntilBothLeave)
{
  // one block each; the way is clear only when every block has lifted; the wait counts from the first block and
  // "blocked" comes once
  planner::WorkerPolicy policy{medium::WorkerConfig{}};
  planner::PolicyOutput out;
  for (int k = 0; k <= 30; ++k) out = step(policy, 0.1 * k, {worker("a", 3.0, 0.0), worker("b", 5.0, 0.2)});
  ASSERT_EQ(out.blocks.size(), 2u);
  EXPECT_EQ(out.blocks[0].worker, "a");
  EXPECT_EQ(out.blocks[1].worker, "b");
  policy.no_route(3.0);
  out = step(policy, 3.1, {worker("b", 5.0, 0.2)});  // a left
  EXPECT_EQ(out.blocks.size(), 1u);
  EXPECT_TRUE(out.blocks_changed);
  EXPECT_TRUE(policy.blocked());
  EXPECT_FALSE(policy.may_adopt(40.0, 8.0, 11.9));  // still counted from 2.0 s
  EXPECT_TRUE(policy.may_adopt(40.0, 8.0, 12.0));
  out = step(policy, 3.2, {});  // b left too
  EXPECT_TRUE(out.blocks.empty());
  EXPECT_TRUE(out.blocks_changed);
  EXPECT_FALSE(policy.blocked());
  EXPECT_TRUE(policy.may_adopt(40.0, 8.0, 3.2));
}

TEST(WorkerPolicy, NewGoalRestartsTheTimers)
{
  // a new goal while blocked: the blocks are made anew for the new route and the wait starts again;
  // who stands still is remembered
  planner::WorkerPolicy policy{medium::WorkerConfig{}};
  stand(policy, 0.0, 10.0);  // blocked since 2.0 s
  policy.no_route(5.0);
  policy.new_goal();
  EXPECT_FALSE(policy.blocked());
  auto out = step(policy, 10.1, {worker("w", 3.0, 0.0)});
  EXPECT_EQ(out.still.count("w"), 1u);  // no second two seconds
  ASSERT_EQ(out.blocks.size(), 1u);
  EXPECT_FALSE(out.blocks_changed);  // the map already has this block
  EXPECT_FALSE(policy.may_adopt(40.0, 8.0, 12.5));  // 10 s from the first block would have passed
  EXPECT_FALSE(policy.may_adopt(40.0, 8.0, 20.0));
  EXPECT_TRUE(policy.may_adopt(40.0, 8.0, 20.1));
  for (int k = 102; k <= 300; ++k) EXPECT_FALSE(step(policy, 0.1 * k, {worker("w", 3.0, 0.0)}).blocked_event);  // no_route was the old goal's
  policy.reset();
  EXPECT_TRUE(step(policy, 30.1, {worker("w", 3.0, 0.0)}).still.empty());  // everything forgotten
}

// ---- Blocks and episodes over a goal ----

TEST(RouteBand, DegenerateRoutes)
{
  const Vector2d half(0.65, 0.65);
  EXPECT_FALSE(planner::meets_route_band({Vector2d(0.0, 0.0)}, Vector2d(0.0, 0.0), half, 0.385, 6.0));  // one point: no way ahead
  const std::vector<Vector2d> doubled = {Vector2d(0.0, 0.0), Vector2d(0.0, 0.0), Vector2d(4.0, 0.0), Vector2d(4.0, 0.0)};
  EXPECT_TRUE(planner::meets_route_band(doubled, Vector2d(3.0, 0.0), half, 0.385, 6.0));
  EXPECT_FALSE(planner::meets_route_band(doubled, Vector2d(3.0, 1.1), half, 0.385, 6.0));
  EXPECT_TRUE(planner::meets_route_band(kRoute, Vector2d(0.2, 0.0), half, 0.385, 6.0));  // a box over the route's start
}

TEST(WorkerPolicy, ALaterWorkerGetsItsOwnWait)
{
  // the robot passed beside worker A, who keeps standing (its block stays in the map); a worker B who stands in
  // the new way later gets the whole wait. Mutant: the wait counted from the goal's first block
  planner::WorkerPolicy policy{medium::WorkerConfig{}};
  ASSERT_TRUE(stand(policy, 0.0, 3.0, 3.0, 0.0, "a").blocks.size() == 1u);
  EXPECT_TRUE(policy.blocked());
  const std::vector<Vector2d> beside = {Vector2d(0.0, -1.5), Vector2d(12.0, -1.5)};  // the pass-beside route
  planner::PolicyOutput out;
  for (int k = 31; k <= 400; ++k) out = step(policy, 0.1 * k, {worker("a", 3.0, 0.0)}, beside);
  EXPECT_EQ(out.blocks.size(), 1u);  // still in the map
  EXPECT_FALSE(policy.blocked());    // but not in the robot's way
  EXPECT_TRUE(policy.may_adopt(40.0, 8.0, 40.0));
  for (int k = 401; k <= 421; ++k) out = step(policy, 0.1 * k, {worker("a", 3.0, 0.0), worker("b", 5.0, -1.5)}, beside);
  ASSERT_EQ(out.blocks.size(), 2u);  // b still from 40.1 s: blocks at 42.1 s
  EXPECT_TRUE(policy.blocked());
  policy.no_route(42.2);
  EXPECT_FALSE(policy.may_adopt(40.0, 8.0, 42.2));
  EXPECT_FALSE(policy.may_adopt(40.0, 8.0, 52.0));
  EXPECT_TRUE(policy.may_adopt(40.0, 8.0, 52.1));
  int events = 0;
  for (int k = 422; k <= 600; ++k) {
    const auto o = step(policy, 0.1 * k, {worker("a", 3.0, 0.0), worker("b", 5.0, -1.5)}, beside);
    if (o.blocked_event) {
      ++events;
      EXPECT_NEAR(0.1 * k, 52.1, 1e-6);
    }
  }
  EXPECT_EQ(events, 1);
}

TEST(WorkerPolicy, NewGoalDropsABlockTheNewRouteDoesNotMeet)
{
  // no block outlives the goal it was made for. After a new goal whose route does not meet the worker, the block is
  // gone and the planner is told (it rebuilds its layer). Mutant: blocks_changed judged against an emptied memory ({}
  // == {}: the stale block stays in the planner's map)
  planner::WorkerPolicy policy{medium::WorkerConfig{}};
  ASSERT_EQ(stand(policy, 0.0, 5.0).blocks.size(), 1u);
  policy.new_goal();
  const std::vector<Vector2d> away = {Vector2d(0.0, 0.0), Vector2d(0.0, -8.0)};
  auto out = step(policy, 5.1, {worker("w", 3.0, 0.0)}, away);
  EXPECT_TRUE(out.blocks.empty());
  EXPECT_TRUE(out.blocks_changed);
  EXPECT_FALSE(step(policy, 5.2, {worker("w", 3.0, 0.0)}, away).blocks_changed);
  // the same worker in the new goal's way: the block is the one the map already has
  planner::WorkerPolicy same{medium::WorkerConfig{}};
  ASSERT_EQ(stand(same, 0.0, 5.0).blocks.size(), 1u);
  same.new_goal();
  out = step(same, 5.1, {worker("w", 3.0, 0.0)});
  EXPECT_EQ(out.blocks.size(), 1u);
  EXPECT_FALSE(out.blocks_changed);
}

TEST(WorkerPolicy, RouteFoundWithdrawsNoRoute)
{
  // A search that failed, then one that found a route (the map changed elsewhere, a retry): no "blocked" while the
  // robot drives the route it found. Mutant: no_route kept
  planner::WorkerPolicy policy{medium::WorkerConfig{}};
  stand(policy, 0.0, 2.0);
  policy.no_route(3.0);
  policy.route_found();
  for (int k = 21; k <= 300; ++k) EXPECT_FALSE(step(policy, 0.1 * k, {worker("w", 3.0, 0.0)}).blocked_event) << k;
}

TEST(WorkerPolicy, AShortGapDoesNotRestartTheWait)
{
  // the standing detection drops out for half a second and comes back under another name: one wait, one "blocked".
  // A gap longer than still_s is a new episode. Mutant: any empty cycle ends the episode
  planner::WorkerPolicy policy{medium::WorkerConfig{}};
  int events = 0;
  double at = 0.0;
  for (int k = 0; k <= 300; ++k) {
    const double t = 0.1 * k;
    std::vector<medium::Worker> workers;
    if (t < 6.0 - 1e-9) workers.push_back(worker("stood/1", 3.0, 0.0, 0.0, 0.0, true));
    else if (t > 6.5 - 1e-9) workers.push_back(worker("stood/2", 3.0, 0.0, 0.0, 0.0, true));
    const auto out = step(policy, t, workers);
    if (k == 5 || std::abs(t - 7.0) < 1e-9) policy.no_route(t);  // each search on a changed map fails again
    if (out.blocked_event) {
      ++events;
      at = t;
    }
  }
  EXPECT_EQ(events, 1);
  EXPECT_NEAR(at, 10.0, 1e-6);  // from the first block at 0 s
  planner::WorkerPolicy apart{medium::WorkerConfig{}};
  stand(apart, 0.0, 5.0);       // blocked from 2.0 s
  for (int k = 51; k <= 80; ++k) step(apart, 0.1 * k, {});  // gone for 3 s
  stand(apart, 8.1, 10.1);      // blocks again at 10.1 s
  EXPECT_FALSE(apart.may_adopt(40.0, 8.0, 20.0));
  EXPECT_TRUE(apart.may_adopt(40.0, 8.0, 20.1));
}

TEST(WorkerPolicy, AWorkerBesideTheRobotDoesNotBlockItsOwnPlace)
{
  // a worker who stops beside the robot (or beside its rear) is not ahead: no block over the robot's own place.
  // One standing beside the lane ahead of the robot blocks. Mutant: the band's flat start alone
  planner::WorkerPolicy policy{medium::WorkerConfig{}};
  planner::PolicyOutput out;
  for (int k = 0; k <= 30; ++k) out = step(policy, 0.1 * k, {worker("beside", 0.0, 0.9), worker("rear", -0.3, -0.9)});
  EXPECT_TRUE(out.blocks.empty());
  EXPECT_EQ(out.still.size(), 2u);
  planner::WorkerPolicy ahead{medium::WorkerConfig{}};
  for (int k = 0; k <= 30; ++k) out = step(ahead, 0.1 * k, {worker("ahead", 0.9, 0.9)});
  EXPECT_EQ(out.blocks.size(), 1u);
}

TEST(WorkerPolicy, TimeGoingBackStartsAnew)
{
  // a new run on the same policy without reset(): nothing of the old run's timers is left pointing ahead
  planner::WorkerPolicy policy{medium::WorkerConfig{}};
  ASSERT_EQ(stand(policy, 20.0, 25.0).blocks.size(), 1u);
  auto out = step(policy, 1.0, {worker("w", 3.0, 0.0)});
  EXPECT_TRUE(out.still.empty());
  EXPECT_FALSE(policy.blocked());
  EXPECT_EQ(stand(policy, 1.1, 3.0).blocks.size(), 1u);  // its two seconds counted from 1.0 s
}

// ---- Workers as the lidar perception reports them ----

TEST(WorkerPolicy, AStandingDetectionThatWalksIsNotStillAgainAtOnce)
{
  // perception keeps exporting a worker it knew standing at the place it is seen while it steps off (until its
  // track is born). Found standing, it is still at once; once it has walked, it is still again only after standing
  // still_s in one place, not at the next report. Mutant: "found standing" always still at once (a block made and
  // lifted every 0.3 m of the walk, each one a map rebuild and a re-plan)
  planner::WorkerPolicy policy{medium::WorkerConfig{}};
  auto out = step(policy, 0.0, {worker("stood/1", 3.0, 1.5, 0.0, 0.0, true)}, kRoute);
  EXPECT_EQ(out.still.count("stood/1"), 1u);  // beside the lane (its clearance 0.85 m from the line): no block yet
  EXPECT_TRUE(out.blocks.empty());
  int changes = 0;
  for (int k = 1; k <= 12; ++k) {  // walks onto the lane at 1 m/s, reported every 0.1 s
    out = step(policy, 0.1 * k, {worker("stood/1", 3.0, 1.5 - 0.1 * k, 0.0, 0.0, true)}, kRoute);
    changes += out.blocks_changed;
    EXPECT_TRUE(out.blocks.empty()) << k;
    if (k >= 4) EXPECT_TRUE(out.still.empty()) << k;  // more than walk_m from where it stood: walking
  }
  EXPECT_EQ(changes, 0);
  // it stops at the lane's edge at (3.0, 0.3): still, and a block, two seconds later
  for (int k = 13; k <= 31; ++k) EXPECT_TRUE(step(policy, 0.1 * k, {worker("stood/1", 3.0, 0.3, 0.0, 0.0, true)}, kRoute).blocks.empty()) << k;
  out = step(policy, 3.2, {worker("stood/1", 3.0, 0.3, 0.0, 0.0, true)}, kRoute);
  EXPECT_EQ(out.blocks.size(), 1u);
  EXPECT_TRUE(out.blocks_changed);
  // a detection seen for the first time (a record perception has just confirmed) is still at once
  planner::WorkerPolicy fresh{medium::WorkerConfig{}};
  EXPECT_EQ(step(fresh, 5.0, {worker("stood/7", 3.0, 0.0, 0.0, 0.0, true)}, kRoute).blocks.size(), 1u);
}

// ---- the worker leaves while the robot is on the long way round ----
TEST(WorkerPolicy, TheWorkersOfALongWayRoundWalkingOnAsksToPlanAgain)
{
  // two workers block the way; the long way is taken for both. One walking on changes nothing (the way is clear only
  // when every one of them has left); the other walking on asks for a new plan, once, when it is clear of the place
  // it stood (its box with the clearance: 0.65 m)
  planner::WorkerPolicy policy{medium::WorkerConfig{}};
  planner::PolicyOutput out;
  for (int k = 0; k <= 30; ++k) out = step(policy, 0.1 * k, {worker("a", 3.0, 0.0), worker("b", 5.0, 0.2)});
  ASSERT_EQ(out.blocks.size(), 2u);
  EXPECT_FALSE(out.resume);
  policy.detour_taken();
  const std::vector<Vector2d> away{{0.0, 0.0}, {0.0, -4.0}, {0.0, -8.0}};  // the long way: neither worker on it
  out = step(policy, 13.0, {worker("a", 3.0, 0.0), worker("b", 5.0, 0.2)}, away);
  EXPECT_EQ(out.blocks.size(), 2u);  // they still stand: the blocks stay
  EXPECT_FALSE(out.resume);
  out = step(policy, 13.1, {worker("a", 3.0, 1.0, 0.0, 1.0), worker("b", 5.0, 0.2)}, away);  // a has walked on
  EXPECT_EQ(out.blocks.size(), 1u);
  EXPECT_FALSE(out.resume);
  out = step(policy, 13.2, {worker("a", 3.0, 1.1, 0.0, 1.0), worker("b", 5.0, 0.7, 0.0, 1.0)}, away);  // b sets off:
  EXPECT_TRUE(out.blocks.empty());                                                                    // its block lifts,
  EXPECT_FALSE(out.resume);                                                                           // it is still there
  out = step(policy, 13.3, {worker("a", 3.0, 1.2, 0.0, 1.0), worker("b", 5.0, 0.9, 0.0, 1.0)}, away);  // clear of its place
  EXPECT_TRUE(out.resume);
  out = step(policy, 13.4, {worker("a", 3.0, 1.3, 0.0, 1.0), worker("b", 5.0, 1.0, 0.0, 1.0)}, away);
  EXPECT_FALSE(out.resume);  // once
}

TEST(WorkerPolicy, ADetoursWorkerWhoOnlyShiftsAsksForNothing)
{
  // with the lidar's perception: the robot turns away, the standing worker is half hidden by the wall's corner and its
  // box shifts 0.3 to 0.5 m as its visible part shrinks. Its block lifts and comes back (it "walked", it stands again),
  // but it never left the place: no new plan (the robot would turn back to the short way, again and again). Mutant: a
  // detour's block that lifts because its worker moved asks for a plan
  const std::vector<Vector2d> away{{0.0, 0.0}, {0.0, -4.0}, {0.0, -8.0}};
  planner::WorkerPolicy policy{medium::WorkerConfig{}};
  stand(policy, 0.0, 5.0);
  policy.detour_taken();
  bool lifted = false;
  for (int k = 1; k <= 60; ++k) {  // 0.5 m aside in one step, then standing there
    const auto out = step(policy, 5.0 + 0.1 * k, {worker("w", 3.0, 0.5)}, away);
    lifted = lifted || out.blocks.empty();
    EXPECT_FALSE(out.resume) << k;
  }
  EXPECT_TRUE(lifted);
}

TEST(WorkerPolicy, ADetoursWorkerOutOfSightAsksForNothing)
{
  // with the lidar's perception: on the long way the robot turns away and the standing worker leaves the lidar's view;
  // perception reports it no more. Its block lifts (no block without a worker behind it), but nobody saw it leave: no
  // new plan (the robot would turn back to the short way and meet the worker again, time after time, until a search
  // from the middle of a turn fails the goal). Nor when one of two walked on and the other went out of sight. Mutant:
  // any lifted block of the long way asks for a plan
  const std::vector<Vector2d> away{{0.0, 0.0}, {0.0, -4.0}, {0.0, -8.0}};
  {
    planner::WorkerPolicy policy{medium::WorkerConfig{}};
    stand(policy, 0.0, 5.0);
    policy.detour_taken();
    auto out = step(policy, 5.1, {}, away);
    EXPECT_TRUE(out.blocks.empty());
    EXPECT_TRUE(out.blocks_changed);
    EXPECT_FALSE(out.resume);
    for (int k = 2; k <= 40; ++k) EXPECT_FALSE(step(policy, 5.0 + 0.1 * k, {}, away).resume) << k;
  }
  {
    planner::WorkerPolicy policy{medium::WorkerConfig{}};
    planner::PolicyOutput out;
    for (int k = 0; k <= 30; ++k) out = step(policy, 0.1 * k, {worker("a", 3.0, 0.0), worker("b", 5.0, 0.2)});
    ASSERT_EQ(out.blocks.size(), 2u);
    policy.detour_taken();
    out = step(policy, 13.0, {worker("a", 3.0, 1.0, 0.0, 1.0), worker("b", 5.0, 0.2)}, away);  // a has walked on
    EXPECT_FALSE(out.resume);
    out = step(policy, 13.1, {worker("a", 3.0, 1.1, 0.0, 1.0)}, away);  // b is reported no more
    EXPECT_TRUE(out.blocks.empty());
    EXPECT_FALSE(out.resume);
    for (int k = 2; k <= 40; ++k) EXPECT_FALSE(step(policy, 13.0 + 0.1 * k, {}, away).resume) << k;
  }
}

TEST(WorkerPolicy, ABlockLiftingWithoutALongWayAsksForNothing)
{
  // no long way was taken (the robot waits, or passed beside): a block that lifts is the planner's map change alone.
  // Nor after a new goal: the long way was the old goal's
  planner::WorkerPolicy policy{medium::WorkerConfig{}};
  stand(policy, 0.0, 5.0);
  auto out = step(policy, 5.1, {});
  EXPECT_TRUE(out.blocks_changed);
  EXPECT_FALSE(out.resume);
  stand(policy, 6.0, 11.0);
  policy.detour_taken();
  policy.new_goal();
  out = step(policy, 11.1, {worker("w", 3.0, 1.0, 0.0, 1.0)});  // seen clear of its place: the old goal's long way
  EXPECT_FALSE(out.resume);
}

TEST(WorkerPolicy, ALongWayIsTakenForTheWorkersInTheWayNotForOnePassedBefore)
{
  // worker a was passed beside earlier on this goal and still stands (its block stays in the map, behind the robot);
  // worker b then blocks the way and the long way is taken. When b walks on, the short way may be open: a new plan,
  // although a still stands. Mutant: the long way recorded for worker a too (no plan follows)
  planner::WorkerPolicy policy{medium::WorkerConfig{}};
  planner::PolicyOutput out;
  for (int k = 0; k <= 30; ++k) out = step(policy, 0.1 * k, {worker("a", 3.0, 0.0)});
  ASSERT_EQ(out.blocks.size(), 1u);
  const std::vector<Vector2d> beyond{{4.5, 1.2}, {7.0, 1.2}, {7.0, 0.0}, {12.0, 0.0}};  // past a, back to the line
  for (int k = 0; k <= 30; ++k) out = step(policy, 4.0 + 0.1 * k, {worker("a", 3.0, 0.0), worker("b", 9.0, 0.0)}, beyond);
  ASSERT_EQ(out.blocks.size(), 2u);  // a's block stays while it stands; b blocks the way now
  policy.detour_taken();
  const std::vector<Vector2d> away{{4.5, 1.2}, {4.5, 5.0}, {4.5, 9.0}};
  out = step(policy, 8.0, {worker("a", 3.0, 0.0), worker("b", 9.0, 0.0)}, away);
  EXPECT_FALSE(out.resume);
  out = step(policy, 8.1, {worker("a", 3.0, 0.0), worker("b", 9.0, 1.0, 0.0, 1.0)}, away);  // b walks clear of its place
  EXPECT_TRUE(out.resume);
}

// ---- one "blocked" report per wait, whichever of the two asks for it ----
TEST(BlockedReport, AHoldThatLastsTheWaitIsReportedOnce)
{
  planner::BlockedReport r(10.0, 2.0);
  int reports = 0;
  double first = -1.0;
  for (int k = 0; k <= 1500; ++k) {  // 30 s held
    const double t = 0.02 * k;
    if (r.update(t, true, true, false)) {
      ++reports;
      if (first < 0.0) first = t;
    }
  }
  EXPECT_EQ(reports, 1);
  EXPECT_NEAR(first, 10.0, 0.021);
}

TEST(BlockedReport, AHoldThatFlickersStillCountsAsOne)
{
  // a hold given up for a cycle now and then (the robot closing the last centimetres) must not restart the 10 s
  // every time (no report would ever come). Gaps up to the grace are part of the hold
  planner::BlockedReport r(10.0, 2.0);
  int reports = 0;
  double first = -1.0;
  for (int k = 0; k <= 1500; ++k) {
    const double t = 0.02 * k;
    const bool held = k % 50 != 0;  // one cycle in fifty not held
    if (r.update(t, held, held, false)) {
      ++reports;
      if (first < 0.0) first = t;
    }
  }
  EXPECT_EQ(reports, 1);
  EXPECT_LT(first, 10.1);
}

TEST(BlockedReport, ThePolicysReportAndTheHoldsAreOne)
{
  // the policy reports at 4 s (no route for the wait); the hold's own 10 s end at 10 s in the same wait: one report
  planner::BlockedReport r(10.0, 2.0);
  int reports = 0;
  for (int k = 0; k <= 1000; ++k) reports += r.update(0.02 * k, true, true, k == 200);
  EXPECT_EQ(reports, 1);
  // the hold first, then the policy's: one as well
  planner::BlockedReport q(10.0, 2.0);
  reports = 0;
  for (int k = 0; k <= 1000; ++k) reports += q.update(0.02 * k, true, true, k == 700);
  EXPECT_EQ(reports, 1);
}

TEST(BlockedReport, ANewWaitIsReportedAgain)
{
  planner::BlockedReport r(10.0, 2.0);
  int reports = 0;
  for (int k = 0; k <= 600; ++k) reports += r.update(0.02 * k, true, true, false);        // 12 s held: reported
  for (int k = 601; k <= 800; ++k) reports += r.update(0.02 * k, false, false, false);    // 4 s free (over the grace)
  EXPECT_EQ(reports, 1);
  for (int k = 801; k <= 1400; ++k) reports += r.update(0.02 * k, true, true, false);     // held again for 12 s
  EXPECT_EQ(reports, 2);
  r.reset();
  for (int k = 1401; k <= 1500; ++k) reports += r.update(0.02 * k, true, true, false);    // 2 s after a reset: nothing yet
  EXPECT_EQ(reports, 2);
}

TEST(TurnRoom, IsTheRoomBetweenTheFootprintsTurningCircleAndABox)
{
  // a robot that is to go round a worker's block must be able to turn where it stands: the circle its footprint sweeps
  // in a turn on the spot (its farthest corner) against the block's box. Negative: the circle reaches into the box
  const std::vector<Eigen::Vector2d> rect = {{-0.46, -0.385}, {0.46, -0.385}, {0.46, 0.385}, {-0.46, 0.385}};
  const double reach = std::hypot(0.46, 0.385);
  const Eigen::Vector2d half(0.2, 0.3);
  using wholebody::planner::turn_room;
  EXPECT_NEAR(turn_room(rect, {0.0, 0.0}, {1.5, 0.0}, half), 1.5 - 0.2 - reach, 1e-12);    // the box ahead
  EXPECT_NEAR(turn_room(rect, {0.0, 0.0}, {0.0, -1.5}, half), 1.5 - 0.3 - reach, 1e-12);   // beside
  EXPECT_NEAR(turn_room(rect, {2.0, 3.0}, {3.5, 3.0}, half), 1.5 - 0.2 - reach, 1e-12);    // the robot elsewhere
  EXPECT_NEAR(turn_room(rect, {0.0, 0.0}, {1.2, 1.3}, half), std::hypot(1.0, 1.0) - reach, 1e-12);  // off a corner
  // a worker who stepped in front of the robot, at the standstill: the front face 0.1 m from the box, its corner circle
  // 0.04 m into it
  EXPECT_NEAR(turn_room(rect, {0.0, 0.0}, {0.46 + 0.1 + 0.2, 0.0}, half), 0.46 + 0.1 - reach, 1e-12);
  EXPECT_NEAR(turn_room(rect, {0.0, 0.0}, {0.1, 0.0}, half), -reach, 1e-12);  // the centre inside the box
  // a footprint that is not centred turns about the robot's origin: its farthest corner counts
  EXPECT_NEAR(turn_room({{-0.2, -0.3}, {0.9, -0.3}, {0.9, 0.3}, {-0.2, 0.3}}, {0.0, 0.0}, {2.0, 0.0}, half),
              2.0 - 0.2 - std::hypot(0.9, 0.3), 1e-12);
  EXPECT_TRUE(std::isinf(turn_room({}, {0.0, 0.0}, {1.0, 0.0}, half)));
}
