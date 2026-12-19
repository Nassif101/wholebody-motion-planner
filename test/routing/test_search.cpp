// The route search: the Smac Lattice port behind the Search interface, with typed outcomes, resumable slices and the
// swept validation pass.
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "wholebody/routing/search.hpp"

namespace mr = wholebody::routing;

namespace
{
const mr::Polygon kFootprint{{0.30, 0.25}, {0.30, -0.25}, {-0.30, -0.25}, {-0.30, 0.25}};

// A walled room of `w` x `h` metres at 5 cm; `walls` are extra occupied boxes (x0, y0, x1, y1) in metres.
std::shared_ptr<const mr::GridSnapshot> room(double w, double h, const std::vector<std::array<double, 4>> & walls = {},
                                             std::uint64_t revision = 1)
{
  const int cw = static_cast<int>(std::lround(w / 0.05)), ch = static_cast<int>(std::lround(h / 0.05));
  std::vector<mr::Cell> cells(static_cast<std::size_t>(cw) * ch, mr::Cell::Free);
  for (int y = 0; y < ch; ++y)
    for (int x = 0; x < cw; ++x) {
      const double px = (x + 0.5) * 0.05, py = (y + 0.5) * 0.05;
      bool blocked = x < 2 || y < 2 || x >= cw - 2 || y >= ch - 2;
      for (const auto & b : walls) blocked = blocked || (px >= b[0] && px <= b[2] && py >= b[1] && py <= b[3]);
      if (blocked) cells[static_cast<std::size_t>(y) * cw + x] = mr::Cell::Occupied;
    }
  return std::make_shared<const mr::GridSnapshot>(cw, ch, 0.05, mr::Point2{0.0, 0.0}, std::move(cells),
                                                  std::vector<mr::Cell>{}, mr::InflationParameters{}, revision);
}

mr::SearchConfiguration configuration()
{
  mr::SearchConfiguration c;
  c.lattice.lattice_filepath = std::string(ROUTING_PRIMITIVES);
  return c;
}

std::shared_ptr<mr::RoutePlanner> planner(std::shared_ptr<const mr::GridSnapshot> grid,
                                          mr::SearchConfiguration c = configuration(),
                                          mr::Polygon validation = kFootprint)
{
  mr::smac::Footprint f;
  for (const auto & p : kFootprint) f.push_back({p.x, p.y});
  return std::make_shared<mr::RoutePlanner>(std::move(grid), f, std::move(validation), std::move(c));
}

mr::SearchResult run(mr::Search & search, mr::WorkBudget budget = {256, 524288})
{
  for (int i = 0; i < 1000000 && search.result().status == mr::SearchStatus::Pending; ++i) search.advance(budget);
  return search.result();
}

mr::SearchRequest request(mr::Pose2 start, mr::Pose2 goal) { return {start, goal, {}}; }

// Passage approach: a wall at y 2.9 to 3.1 m with a 1.05 m door from x 3.45 to 4.5 m, its axis x = 3.975.
const double kNorth = mr::kPi / 2.0;
std::shared_ptr<const mr::GridSnapshot> door_room(std::vector<std::array<double, 4>> more = {})
{
  more.push_back({0.0, 2.9, 3.45, 3.1});
  more.push_back({4.5, 2.9, 8.0, 3.1});
  return room(8.0, 6.0, more);
}
const mr::GivenPassage kDoor{{3.975, 2.9}, {3.975, 3.1}, 1.05};

mr::SearchConfiguration approach_on()
{
  auto c = configuration();
  c.approach.enabled = true;
  c.approach.run_out_steps_m = {0.25, 0.0};
  c.approach.given_passages = {kDoor};
  return c;
}

mr::SearchResult plan(std::shared_ptr<const mr::GridSnapshot> grid, mr::SearchConfiguration c, mr::Pose2 start,
                      mr::Pose2 goal, mr::WorkBudget budget = {256, 524288})
{
  mr::Search search(planner(std::move(grid), std::move(c)), request(start, goal));
  return run(search, budget);
}

void expect_same_poses(const std::vector<mr::Pose2> & got, const std::vector<mr::Pose2> & want, const std::string & label)
{
  ASSERT_EQ(got.size(), want.size()) << label;
  for (std::size_t i = 0; i < want.size(); ++i) {
    EXPECT_EQ(got[i].x, want[i].x) << label << " " << i;
    EXPECT_EQ(got[i].y, want[i].y) << label << " " << i;
    EXPECT_EQ(got[i].yaw, want[i].yaw) << label << " " << i;
  }
}

// The index of the pose on the route, or -1.
int index_of(const std::vector<mr::Pose2> & route, const mr::Pose2 & pose)
{
  for (std::size_t i = 0; i < route.size(); ++i)
    if (std::hypot(route[i].x - pose.x, route[i].y - pose.y) <= 1e-4 &&
        std::abs(mr::wrap_angle(route[i].yaw - pose.yaw)) <= 1e-4)
      return static_cast<int>(i);
  return -1;
}

// The route holds both poses and is straight between them.
void expect_straight(const mr::SearchResult & r, const mr::Pose2 & from, const mr::Pose2 & to)
{
  const int a = index_of(r.poses, from), b = index_of(r.poses, to);
  ASSERT_GE(a, 0) << r.reason;
  ASSERT_GT(b, a) << r.reason;
  EXPECT_TRUE(mr::straight_between({r.poses.begin() + a, r.poses.begin() + b + 1}, from, to));
}

// An unchanged first pass: the poses of the search with the switch off, and no passage applied.
void expect_first_pass(const mr::SearchResult & on, const mr::SearchResult & off, const std::string & reason)
{
  ASSERT_EQ(off.status, mr::SearchStatus::Found) << off.reason;
  ASSERT_EQ(on.status, mr::SearchStatus::Found) << on.reason;
  expect_same_poses(on.poses, off.poses, reason);
  EXPECT_EQ(on.length_m, off.length_m);
  EXPECT_EQ(on.smoothed, off.smoothed);
  EXPECT_EQ(on.resolved_goal.x, off.resolved_goal.x);
  EXPECT_EQ(on.resolved_goal.yaw, off.resolved_goal.yaw);
  ASSERT_FALSE(on.passages.empty());
  for (const auto & p : on.passages) {
    EXPECT_FALSE(p.applied);
    EXPECT_FALSE(p.exit_pose);
    EXPECT_EQ(p.run_in_m, 0.0);
    EXPECT_EQ(p.run_out_m, 0.0);
    EXPECT_EQ(p.reason, reason);
  }
}
}  // namespace

TEST(Search, OpenRouteIsFoundValidatedAndEndsWithinTheTolerance)
{
  auto p = planner(room(6.0, 4.0));
  mr::Search search(p, request({1.0, 1.0, 0.0}, {4.5, 2.5, 0.0}));
  const auto r = run(search);
  ASSERT_EQ(r.status, mr::SearchStatus::Found) << r.reason;
  EXPECT_EQ(r.kind, mr::PathKind::Translating);
  ASSERT_GE(r.poses.size(), 3u);
  EXPECT_NEAR(r.poses.front().x, 1.0, 1e-6);
  EXPECT_NEAR(r.poses.front().y, 1.0, 1e-6);
  EXPECT_LE(std::hypot(r.resolved_goal.x - 4.5, r.resolved_goal.y - 2.5), 0.20 + 0.05);
  EXPECT_DOUBLE_EQ(r.requested_goal.x, 4.5);
  EXPECT_GT(r.statistics.expansions, 0u);
  EXPECT_GT(r.statistics.cell_tests, 0u);  // the validation pass ran
  EXPECT_GT(r.length_m, 3.0);
}

TEST(Search, SlicingDoesNotChangeTheResult)
{
  const auto grid = room(8.0, 6.0, {{3.0, 0.0, 3.4, 4.2}, {5.2, 1.8, 5.6, 6.0}});
  std::vector<mr::Pose2> reference;
  for (const std::size_t slice : {1000000ul, 1ul, 7ul, 256ul}) {
    auto p = planner(grid);
    mr::Search search(p, request({1.0, 1.0, 1.5}, {7.0, 1.0, -1.5}));
    const auto r = run(search, {slice, slice == 1 ? 5000ul : 524288ul});
    ASSERT_EQ(r.status, mr::SearchStatus::Found) << slice << ": " << r.reason;
    if (reference.empty()) { reference = r.poses; continue; }
    ASSERT_EQ(r.poses.size(), reference.size()) << slice;
    for (std::size_t i = 0; i < reference.size(); ++i) {
      EXPECT_EQ(r.poses[i].x, reference[i].x);
      EXPECT_EQ(r.poses[i].y, reference[i].y);
      EXPECT_EQ(r.poses[i].yaw, reference[i].yaw);
    }
  }
}

TEST(Search, OutcomesAreDistinct)
{
  const auto grid = room(6.0, 4.0, {{3.0, 0.0, 3.3, 4.0}});  // a full-height wall: the right half is unreachable
  auto p = planner(grid);
  const auto status = [&](mr::Pose2 s, mr::Pose2 g) { mr::Search search(p, request(s, g)); return run(search); };
  EXPECT_EQ(status({-1.0, 1.0, 0.0}, {2.0, 2.0, 0.0}).status, mr::SearchStatus::InvalidStart);
  EXPECT_EQ(status({1.0, 1.0, 0.0}, {9.0, 2.0, 0.0}).status, mr::SearchStatus::InvalidGoal);
  EXPECT_EQ(status({3.15, 2.0, 0.0}, {1.0, 1.0, 0.0}).status, mr::SearchStatus::InvalidStart);  // start in the wall
  EXPECT_EQ(status({1.0, 1.0, 0.0}, {4.5, 2.0, 0.0}).status, mr::SearchStatus::NoPath);
  auto c = configuration();
  c.lattice.max_iterations = 20;
  auto limited = planner(room(8.0, 6.0), c);
  mr::Search search(limited, request({1.0, 1.0, 0.0}, {7.0, 5.0, 3.0}));
  EXPECT_EQ(run(search).status, mr::SearchStatus::BudgetExhausted);
  EXPECT_EQ(search.result().statistics.expansions, 20u);
}

TEST(Search, SameCellGoalIsAStationaryRoute)
{
  auto p = planner(room(6.0, 4.0));
  mr::Search search(p, request({2.0, 2.0, 0.0}, {2.01, 2.01, 3.0}));
  const auto r = run(search);
  ASSERT_EQ(r.status, mr::SearchStatus::Found) << r.reason;
  EXPECT_EQ(r.kind, mr::PathKind::Stationary);
  ASSERT_EQ(r.poses.size(), 1u);
  EXPECT_NEAR(r.poses.front().x, 2.0, 1e-9);
  EXPECT_NEAR(std::remainder(r.poses.front().yaw - 3.0, 2 * M_PI), 0.0, 1e-9);
}

TEST(Search, ZeroWorkIsPendingAndCancellationAndRevisionsAreLatched)
{
  auto p = planner(room(6.0, 4.0));
  mr::Search pending(p, request({1.0, 1.0, 0.0}, {4.5, 2.5, 0.0}));
  EXPECT_EQ(pending.advance({0, 100}).status, mr::SearchStatus::Pending);
  pending.cancel();
  EXPECT_EQ(pending.result().status, mr::SearchStatus::Canceled);
  EXPECT_EQ(pending.advance().status, mr::SearchStatus::Canceled);

  mr::Search stale(p, request({1.0, 1.0, 0.0}, {4.5, 2.5, 0.0}));
  auto changed = stale.result().revisions;
  ++changed.goal;
  EXPECT_EQ(stale.advance({}, {}, changed).status, mr::SearchStatus::Stale);

  mr::Search mismatch(p, {{1.0, 1.0, 0.0}, {4.5, 2.5, 0.0}, {0, 0, 0, 99, 0, 0}});
  EXPECT_EQ(mismatch.result().status, mr::SearchStatus::Stale);
}

TEST(Search, ARouteFailingTheSweptValidationIsRejected)
{
  // The validation footprint is far larger than the planner's, so the route through the 1.4 m gap fails it.
  const mr::Polygon wide{{0.9, 0.9}, {0.9, -0.9}, {-0.9, -0.9}, {-0.9, 0.9}};
  auto p = planner(room(8.0, 6.0, {{3.8, 0.0, 4.2, 2.3}, {3.8, 3.7, 4.2, 6.0}}), configuration(), wide);
  mr::Search search(p, request({1.5, 3.0, 0.0}, {6.5, 3.0, 0.0}));
  const auto r = run(search);
  EXPECT_EQ(r.status, mr::SearchStatus::Rejected) << r.reason;
}

TEST(Search, ARefusalBesideTheStartIsPlannedAgainWithoutLosingTheStart)
{
  // Smac tests the start's first motions at its cell's centre and
  // its collision checker's bins, the swept validation at the plan's own poses. The robot at 0.3 rad on a cell
  // corner, an axis-aligned 0.4 m box beside its left side, 0.25 m back: its nearest corner lies 1 cm inside the line
  // of the robot's left side, and its cells on the 5 cm map are 0.2 mm clear of the footprint. The first plan is
  // refused near the start; the re-plan raised the blocking cell's free neighbours to lethal, some of them cells Smac
  // tests the start's first motions on, and it ended start_occupied. The marks that leave the start no valid first
  // motion are not made: the re-plan finds a route. Mutant: every mark made (Rejected, "the re-plan ended:
  // start_occupied")
  const double yaw = 0.3, c = std::cos(yaw), s = std::sin(yaw), along = -0.25, lateral = 0.25 + 0.04 + 0.2;
  const mr::Pose2 start{3.0, 3.0, yaw};
  const double bx = start.x + c * along - s * lateral, by = start.y + s * along + c * lateral;
  const auto grid = room(6.0, 6.0, {{bx - 0.2, by - 0.2, bx + 0.2, by + 0.2}});
  const double heading = -mr::kPi / 8.0;
  const mr::Pose2 goal{start.x + 2.0 * std::cos(heading), start.y + 2.0 * std::sin(heading), heading};
  const auto r = plan(grid, configuration(), start, goal);
  ASSERT_EQ(r.status, mr::SearchStatus::Found) << r.reason;
  // the case still tests the exemption: a refusal, and marks left out for the start
  EXPECT_GE(r.statistics.refusal_retries, 1u);
  EXPECT_GE(r.statistics.start_marks_spared, 1u);
}

TEST(Search, RejectsMalformedConfiguration)
{
  auto c = configuration();
  c.lattice.lattice_filepath.clear();
  EXPECT_THROW(planner(room(6.0, 4.0), c), std::invalid_argument);
  c = configuration();
  c.max_point_step_m = 0.0;
  EXPECT_THROW(planner(room(6.0, 4.0), c), std::invalid_argument);
  c = configuration();
  c.approach.run_in_m = -1.0;
  EXPECT_THROW(planner(room(6.0, 4.0), c), std::invalid_argument);
  EXPECT_THROW(mr::Search(nullptr, request({1, 1, 0}, {2, 2, 0})), std::invalid_argument);
}

TEST(SearchApproach, OffIsUnchanged)
{
  auto given = configuration();
  given.approach.given_passages = {kDoor};
  const auto without = plan(door_room(), configuration(), {1.0, 1.0, 0.0}, {3.975, 5.0, kNorth});
  const auto with = plan(door_room(), given, {1.0, 1.0, 0.0}, {3.975, 5.0, kNorth});
  ASSERT_EQ(without.status, mr::SearchStatus::Found) << without.reason;
  expect_same_poses(with.poses, without.poses, "off");
  EXPECT_EQ(with.reason, without.reason);
  EXPECT_TRUE(with.passages.empty());
  EXPECT_EQ(with.statistics.legs, 0u);
  EXPECT_EQ(with.statistics.first_pass_expansions, with.statistics.expansions);
  EXPECT_EQ(with.statistics.first_pass_cell_tests, with.statistics.cell_tests);
}

TEST(SearchApproach, ARouteThatCrossesNoPassageIsUnchanged)
{
  const auto off = plan(door_room(), configuration(), {1.0, 1.0, 0.0}, {6.5, 1.5, 0.0});
  const auto on = plan(door_room(), approach_on(), {1.0, 1.0, 0.0}, {6.5, 1.5, 0.0});
  ASSERT_EQ(off.status, mr::SearchStatus::Found) << off.reason;
  expect_same_poses(on.poses, off.poses, "no passage");
  EXPECT_EQ(on.reason, off.reason);
  EXPECT_TRUE(on.passages.empty());
  EXPECT_EQ(on.statistics.expansions, off.statistics.expansions);
  EXPECT_EQ(on.statistics.legs, 0u);
  // a search that finds no route, and one in place
  EXPECT_EQ(plan(door_room(), approach_on(), {1.0, 1.0, 0.0}, {4.0, 3.0, 0.0}).status,
            plan(door_room(), configuration(), {1.0, 1.0, 0.0}, {4.0, 3.0, 0.0}).status);
  const auto still = plan(door_room(), approach_on(), {1.0, 1.0, 0.0}, {1.0, 1.0, 1.0});
  EXPECT_EQ(still.status, mr::SearchStatus::Found);
  EXPECT_TRUE(still.passages.empty());
}

TEST(SearchApproach, AppliedThroughTheDoor)
{
  for (const mr::Pose2 start : {mr::Pose2{1.0, 1.5, 0.0}, mr::Pose2{7.0, 1.5, mr::kPi}, mr::Pose2{3.975, 0.8, kNorth}}) {
    SCOPED_TRACE(start.x);
    const auto off = plan(door_room(), configuration(), start, {3.975, 5.0, kNorth});
    const auto on = plan(door_room(), approach_on(), start, {3.975, 5.0, kNorth});
    ASSERT_EQ(off.status, mr::SearchStatus::Found) << off.reason;
    ASSERT_EQ(on.status, mr::SearchStatus::Found) << on.reason;
    ASSERT_EQ(on.passages.size(), 1u);
    EXPECT_TRUE(on.passages[0].applied) << on.passages[0].reason;
    EXPECT_TRUE(on.passages[0].exit_pose) << on.passages[0].reason;
    EXPECT_EQ(on.passages[0].run_in_m, 0.65);
    EXPECT_EQ(on.passages[0].run_out_m, 0.5);
    EXPECT_NEAR(on.passages[0].passage.yaw, kNorth, 1e-9);
    expect_straight(on, {3.975, 2.25, kNorth}, {3.975, 3.6, kNorth});
    EXPECT_FALSE(mr::turns_in_place(on.poses, true, true));
    EXPECT_NEAR(on.poses.front().x, start.x, 1e-6);
    EXPECT_NEAR(on.length_m, mr::length_m(on.poses), 1e-9);
    EXPECT_LE(on.length_m, off.length_m + 1.0);
    EXPECT_EQ(on.resolved_goal.x, on.poses.back().x);
    EXPECT_LE(std::hypot(on.resolved_goal.x - 3.975, on.resolved_goal.y - 5.0), 0.20 + 0.05);
    EXPECT_EQ(on.statistics.legs, 3u);
    EXPECT_EQ(on.statistics.first_pass_expansions, off.statistics.expansions);
    EXPECT_EQ(on.statistics.first_pass_cell_tests, off.statistics.cell_tests);
    EXPECT_GT(on.statistics.expansions, on.statistics.first_pass_expansions);
    EXPECT_GT(on.statistics.cell_tests, on.statistics.first_pass_cell_tests);
    EXPECT_EQ(on.reason, "approach applied at 1 of 1 passages");
    EXPECT_TRUE(on.smoothed);  // no leg is its plan's raw fallback (the straight ones Smac leaves unsmoothed)
    // no joint pose is repeated
    for (std::size_t i = 1; i < on.poses.size(); ++i)
      EXPECT_FALSE(std::hypot(on.poses[i].x - on.poses[i - 1].x, on.poses[i].y - on.poses[i - 1].y) < 1e-9 &&
                   on.poses[i].yaw == on.poses[i - 1].yaw) << i;
  }
}

TEST(SearchApproach, BothDirectionsAreApplied)
{
  const auto r = plan(door_room(), approach_on(), {3.975, 5.0, -kNorth}, {1.0, 1.5, mr::kPi});
  ASSERT_EQ(r.status, mr::SearchStatus::Found) << r.reason;
  ASSERT_EQ(r.passages.size(), 1u);
  EXPECT_TRUE(r.passages[0].applied) << r.passages[0].reason;
  EXPECT_NEAR(r.passages[0].passage.yaw, -kNorth, 1e-9);
  EXPECT_TRUE(r.passages[0].exit_pose) << r.passages[0].reason;
  expect_straight(r, {3.975, 3.75, -kNorth}, {3.975, 2.9 - r.passages[0].run_out_m, -kNorth});
}

TEST(SearchApproach, AGoalNearTheDoorTakesANearerExitPoseOrNone)
{
  // the far side at 3.1 m: exit poses 0.5, 0.25 and 0 m past it, 0.1 m before the goal at least
  for (const auto & [y, run_out] : std::vector<std::pair<double, double>>{{3.75, 0.5}, {3.6, 0.25}, {3.3, 0.0}, {3.15, -1.0}}) {
    SCOPED_TRACE(y);
    const auto r = plan(door_room(), approach_on(), {1.0, 1.5, 0.0}, {3.975, y, kNorth});
    ASSERT_EQ(r.status, mr::SearchStatus::Found) << r.reason;
    ASSERT_EQ(r.passages.size(), 1u);
    EXPECT_TRUE(r.passages[0].applied) << r.passages[0].reason;
    EXPECT_EQ(r.passages[0].exit_pose, run_out >= 0.0) << r.passages[0].reason;
    EXPECT_EQ(r.passages[0].run_out_m, std::max(run_out, 0.0));
    EXPECT_EQ(r.passages[0].run_in_m, 0.65);
    for (const auto & p : r.poses) EXPECT_LE(p.y, y + 1e-6);
    EXPECT_FALSE(mr::turns_in_place(r.poses, true, true));
    const int a = index_of(r.poses, {3.975, 2.25, kNorth});
    ASSERT_GE(a, 0);
    EXPECT_TRUE(mr::straight_up_to({r.poses.begin() + a, r.poses.end()}, {3.975, 2.25, kNorth}, {3.975, 3.1, kNorth}));
  }
}

TEST(SearchApproach, ATightSpaceBehindTheDoorTakesANearerExitPose)
{
  // a corridor 1.4 m deep behind the door: 0.5 m past it there is no room for an arc, nearer there is
  const auto grid = door_room({{0.0, 4.5, 8.0, 4.7}});
  for (const mr::Pose2 goal : {mr::Pose2{1.0, 3.8, mr::kPi}, mr::Pose2{7.0, 3.8, 0.0}}) {
    SCOPED_TRACE(goal.x);
    const auto r = plan(grid, approach_on(), {3.975, 0.8, kNorth}, goal);
    ASSERT_EQ(r.status, mr::SearchStatus::Found) << r.reason;
    ASSERT_EQ(r.passages.size(), 1u);
    EXPECT_TRUE(r.passages[0].applied) << r.passages[0].reason;
    EXPECT_TRUE(r.passages[0].exit_pose) << r.passages[0].reason;
    EXPECT_LT(r.passages[0].run_out_m, 0.5);
    expect_straight(r, {3.975, 2.25, kNorth}, {3.975, 3.1 + r.passages[0].run_out_m, kNorth});
    EXPECT_FALSE(mr::turns_in_place(r.poses, true, true));
    // each leg is searched once: the way to the approach pose, and two per exit pose tried
    EXPECT_EQ(r.statistics.legs, r.passages[0].run_out_m == 0.25 ? 5u : 7u);
  }
}

TEST(SearchApproach, StartInsideTheRunInKeepsTheFirstPass)
{
  const mr::Pose2 start{3.6, 2.4, 0.8};  // 0.5 m before the entry, beside the axis, not along it
  expect_first_pass(plan(door_room(), approach_on(), start, {3.975, 5.0, kNorth}),
                    plan(door_room(), configuration(), start, {3.975, 5.0, kNorth}), "start inside the run-in");
}

TEST(SearchApproach, AStartOnTheAxisInsideTheRunInKeepsTheExitPose)
{
  for (const double y : {2.4, 2.95}) {  // before the entry, and in the door before its middle
    SCOPED_TRACE(y);
    const auto r = plan(door_room(), approach_on(), {3.975, y, kNorth}, {1.5, 5.0, mr::kPi});
    ASSERT_EQ(r.status, mr::SearchStatus::Found) << r.reason;
    ASSERT_EQ(r.passages.size(), 1u);
    EXPECT_TRUE(r.passages[0].applied) << r.passages[0].reason;
    EXPECT_TRUE(r.passages[0].exit_pose);
    EXPECT_EQ(r.passages[0].run_in_m, 0.0);
    EXPECT_EQ(r.passages[0].reason, "start inside the run-in");
    expect_straight(r, {3.975, y, kNorth}, {3.975, 3.6, kNorth});
  }
}

TEST(SearchApproach, AStartBesideTheRunInIsNotInsideIt)
{
  // level with the run-in but 3 m beside the door: a start in the corridor
  const auto r = plan(door_room(), approach_on(), {1.0, 2.4, 0.0}, {3.975, 5.0, kNorth});
  ASSERT_EQ(r.status, mr::SearchStatus::Found) << r.reason;
  ASSERT_EQ(r.passages.size(), 1u);
  EXPECT_TRUE(r.passages[0].applied) << r.passages[0].reason;
  EXPECT_GT(r.passages[0].run_in_m, 0.0);
}

TEST(SearchApproach, ABlockedPoseFallsBackToAShorterRunIn)
{
  // a box over the 0.65 m pose's right rear corner only (its footprint: x 3.725 to 4.225, y 1.95 to 2.55)
  const auto grid = door_room({{4.21, 1.6, 4.60, 1.96}});
  const mr::FootprintChecker checker(grid, kFootprint);
  ASSERT_FALSE(checker.pose_clear({3.975, 2.25, kNorth}));
  ASSERT_TRUE(checker.pose_clear({3.975, 2.45, kNorth}));
  const auto r = plan(grid, approach_on(), {1.0, 1.5, 0.0}, {3.975, 5.0, kNorth});
  ASSERT_EQ(r.status, mr::SearchStatus::Found) << r.reason;
  ASSERT_EQ(r.passages.size(), 1u);
  EXPECT_TRUE(r.passages[0].applied) << r.passages[0].reason;
  EXPECT_TRUE(r.passages[0].run_in_m == 0.55 || r.passages[0].run_in_m == 0.45) << r.passages[0].run_in_m;
  EXPECT_EQ(r.passages[0].reason, "pose blocked");
  expect_straight(r, {3.975, 2.9 - r.passages[0].run_in_m, kNorth}, {3.975, 3.6, kNorth});
}

TEST(SearchApproach, ABlockedExitPoseTakesANearerOneOrNone)
{
  // a box over the exit pose 2.0 m past the door (y = 5.1); the goal is beyond, beside the axis
  const auto grid = room(8.0, 8.0, {{0.0, 2.9, 3.45, 3.1}, {4.5, 2.9, 8.0, 3.1}, {4.15, 5.0, 4.6, 5.3}});
  const mr::FootprintChecker checker(grid, kFootprint);
  ASSERT_FALSE(checker.pose_clear({3.975, 5.1, kNorth}));
  auto c = approach_on();
  c.approach.run_out_m = 2.0;
  const auto nearer = plan(grid, c, {1.0, 1.5, 0.0}, {3.4, 7.0, kNorth});
  ASSERT_EQ(nearer.passages.size(), 1u) << nearer.reason;
  EXPECT_TRUE(nearer.passages[0].applied);
  EXPECT_EQ(nearer.passages[0].run_out_m, 0.25);
  EXPECT_EQ(nearer.passages[0].reason, "pose blocked");
  expect_straight(nearer, {3.975, 2.25, kNorth}, {3.975, 3.35, kNorth});
  c.approach.run_out_steps_m.clear();
  const auto none = plan(grid, c, {1.0, 1.5, 0.0}, {3.4, 7.0, kNorth});
  ASSERT_EQ(none.passages.size(), 1u) << none.reason;
  EXPECT_TRUE(none.passages[0].applied) << none.passages[0].reason;
  EXPECT_FALSE(none.passages[0].exit_pose);
  EXPECT_EQ(none.passages[0].run_in_m, 0.65);
  EXPECT_EQ(none.passages[0].reason, "pose blocked");
  const int a = index_of(none.poses, {3.975, 2.25, kNorth});
  ASSERT_GE(a, 0);
  EXPECT_TRUE(mr::straight_up_to({none.poses.begin() + a, none.poses.end()}, {3.975, 2.25, kNorth}, {3.975, 3.1, kNorth}));
}

TEST(SearchApproach, ATurnAtTheExitPoseIsNotLeftInTheRoute)
{
  // goals beside the door, level with the exit pose or just past it
  for (const mr::Pose2 goal : {mr::Pose2{1.5, 3.8, mr::kPi}, mr::Pose2{6.5, 3.8, 0.0}, mr::Pose2{3.0, 3.9, -kNorth}}) {
    SCOPED_TRACE(goal.x);
    const auto r = plan(door_room(), approach_on(), {1.0, 1.5, 0.0}, goal);
    ASSERT_EQ(r.status, mr::SearchStatus::Found) << r.reason;
    ASSERT_EQ(r.passages.size(), 1u);
    if (r.passages[0].applied) EXPECT_FALSE(mr::turns_in_place(r.poses, true, true)) << r.passages[0].reason;
    else EXPECT_EQ(r.passages[0].reason, "detour");
  }
}

TEST(SearchApproach, EveryApproachPoseBlockedKeepsTheFirstPass)
{
  auto c = approach_on();
  c.approach.run_in_m = 2.8;  // y = 0.1: every approach pose meets the room's wall
  c.approach.run_in_steps_m = {2.75, 2.7};
  expect_first_pass(plan(door_room(), c, {7.0, 1.5, mr::kPi}, {3.975, 5.0, kNorth}),
                    plan(door_room(), configuration(), {7.0, 1.5, mr::kPi}, {3.975, 5.0, kNorth}), "pose blocked");
}

TEST(SearchApproach, ALegOverItsCapKeepsTheFirstPass)
{
  auto c = approach_on();
  c.approach.leg_iterations = 1;
  const mr::Pose2 start{1.0, 1.5, 0.0}, goal{3.975, 5.0, kNorth};
  const auto off = plan(door_room(), configuration(), start, goal);
  expect_first_pass(plan(door_room(), c, start, goal), off, "leg over its cap");
  // the cap is exact: the leg's work, and so the result, does not depend on how it is cut into calls
  const auto applied = plan(door_room(), approach_on(), start, goal);
  ASSERT_TRUE(applied.passages.at(0).applied);
  for (const int cap : {2, 5, 20}) {
    SCOPED_TRACE(cap);
    c.approach.leg_iterations = cap;
    const auto reference = plan(door_room(), c, start, goal, {1000000, 524288});
    for (const std::size_t slice : {1ul, 7ul, 256ul}) {
      const auto r = plan(door_room(), c, start, goal, {slice, slice == 1 ? 5000ul : 524288ul});
      expect_same_poses(r.poses, reference.poses, std::to_string(slice));
      EXPECT_EQ(r.statistics.expansions, reference.statistics.expansions) << slice;
      EXPECT_EQ(r.statistics.cell_tests, reference.statistics.cell_tests) << slice;
      EXPECT_EQ(r.statistics.legs, reference.statistics.legs) << slice;
      EXPECT_EQ(r.passages.at(0).reason, reference.passages.at(0).reason) << slice;
    }
  }
}

TEST(SearchApproach, ADetourKeepsTheFirstPass)
{
  auto c = approach_on();
  c.approach.detour_m = 0.0;
  const mr::Pose2 start{1.0, 2.4, 0.0}, goal{3.975, 5.0, kNorth};
  const auto off = plan(door_room(), configuration(), start, goal);
  const auto free = plan(door_room(), approach_on(), start, goal);
  ASSERT_GT(free.length_m, off.length_m) << "the case needs a longer joined route";
  expect_first_pass(plan(door_room(), c, start, goal), off, "detour");
}

TEST(SearchApproach, MoreThanMaxPassagesKeepsTheFirstPass)
{
  auto c = approach_on();
  c.approach.max_passages = 1;
  c.approach.given_passages.push_back({{3.975, 4.3}, {3.975, 4.5}, 1.0});  // a second gate on the way, in the open
  const mr::Pose2 start{1.0, 1.5, 0.0}, goal{3.975, 5.4, kNorth};
  const auto on = plan(door_room(), c, start, goal);
  ASSERT_EQ(on.passages.size(), 2u);
  expect_first_pass(on, plan(door_room(), configuration(), start, goal), "more than max_passages");
  EXPECT_EQ(on.statistics.legs, 0u);
}

TEST(SearchApproach, TwoDoorsInARowMoveOrDropTheFirstExitPose)
{
  // 0.8 m between the walls: room for the second approach pose (0.65 m) and an exit pose at the first far side only
  const auto grid = room(8.0, 8.0, {{0.0, 2.9, 3.45, 3.1}, {4.5, 2.9, 8.0, 3.1}, {0.0, 3.9, 3.45, 4.1}, {4.5, 3.9, 8.0, 4.1}});
  auto c = approach_on();
  c.approach.given_passages = {{{3.975, 3.9}, {3.975, 4.1}, 1.05}, kDoor};
  for (const bool steps : {true, false}) {
    SCOPED_TRACE(steps);
    if (!steps) c.approach.run_out_steps_m.clear();
    const auto r = plan(grid, c, {1.0, 1.5, 0.0}, {3.975, 6.5, kNorth});
    ASSERT_EQ(r.status, mr::SearchStatus::Found) << r.reason;
    ASSERT_EQ(r.passages.size(), 2u);
    EXPECT_NEAR(r.passages[0].passage.entry.y, 2.9, 1e-9);
    for (const auto & p : r.passages) EXPECT_TRUE(p.applied) << p.reason;
    EXPECT_EQ(r.passages[0].exit_pose, steps);
    EXPECT_EQ(r.passages[0].run_out_m, 0.0);
    EXPECT_EQ(r.passages[1].run_out_m, 0.5) << r.passages[1].reason;
    EXPECT_FALSE(mr::turns_in_place(r.poses, true, true));
    expect_straight(r, {3.975, 2.25, kNorth}, {3.975, 4.6, kNorth});
  }
}

TEST(SearchApproach, SlicingDoesNotChangeTheLegs)
{
  const mr::Pose2 start{1.0, 1.5, 0.0}, goal{1.5, 5.0, mr::kPi};
  const auto reference = plan(door_room(), approach_on(), start, goal, {1000000, 524288});
  ASSERT_EQ(reference.status, mr::SearchStatus::Found) << reference.reason;
  ASSERT_TRUE(reference.passages.at(0).applied) << reference.passages.at(0).reason;
  for (const std::size_t slice : {1ul, 7ul, 256ul}) {
    const auto r = plan(door_room(), approach_on(), start, goal, {slice, slice == 1 ? 5000ul : 524288ul});
    expect_same_poses(r.poses, reference.poses, std::to_string(slice));
    EXPECT_EQ(r.reason, reference.reason);
    EXPECT_EQ(r.statistics.expansions, reference.statistics.expansions);
    EXPECT_EQ(r.statistics.cell_tests, reference.statistics.cell_tests);
    EXPECT_EQ(r.passages.at(0).exit_pose, reference.passages.at(0).exit_pose);
    EXPECT_EQ(r.passages.at(0).run_in_m, reference.passages.at(0).run_in_m);
  }
}

TEST(SearchApproach, CancelAndStaleBetweenLegs)
{
  for (const bool stale : {false, true}) {
    SCOPED_TRACE(stale);
    auto req = request({1.0, 1.5, 0.0}, {3.975, 5.0, kNorth});
    mr::Search search(planner(door_room(), approach_on()), req);
    for (int i = 0; i < 100000 && search.result().statistics.legs < 1; ++i) search.advance({4, 2000});
    ASSERT_EQ(search.result().status, mr::SearchStatus::Pending);
    ASSERT_GE(search.result().statistics.legs, 1u);
    EXPECT_TRUE(search.result().poses.empty());
    if (stale) {
      mr::Revisions other = search.result().revisions;
      ++other.epoch;
      search.advance({4, 2000}, {}, other);
      EXPECT_EQ(search.result().status, mr::SearchStatus::Stale);
    } else {
      search.advance({4, 2000}, [] { return true; });
      EXPECT_EQ(search.result().status, mr::SearchStatus::Canceled);
    }
    EXPECT_TRUE(search.result().poses.empty());
    EXPECT_TRUE(search.result().passages.empty());
  }
}

TEST(SearchApproach, TheSamePlannerServesTheNextSearch)
{
  // the port and the planner keep nothing of the legs: the same request again, and one without a passage
  auto p = planner(door_room(), approach_on());
  mr::Search first(p, request({1.0, 1.5, 0.0}, {3.975, 5.0, kNorth}));
  const auto a = run(first);
  mr::Search again(p, request({1.0, 1.5, 0.0}, {3.975, 5.0, kNorth}));  // the same goal at once: the heuristic is kept
  const auto d = run(again);
  expect_same_poses(d.poses, a.poses, "at once");
  EXPECT_EQ(d.statistics.expansions, a.statistics.expansions);
  mr::Search second(p, request({1.0, 1.0, 0.0}, {6.5, 1.5, 0.0}));
  const auto b = run(second);
  mr::Search third(p, request({1.0, 1.5, 0.0}, {3.975, 5.0, kNorth}));
  const auto c = run(third);
  expect_same_poses(c.poses, a.poses, "again");
  EXPECT_EQ(c.statistics.expansions, a.statistics.expansions);
  const auto fresh = plan(door_room(), configuration(), {1.0, 1.0, 0.0}, {6.5, 1.5, 0.0});
  expect_same_poses(b.poses, fresh.poses, "without a passage");
}

TEST(SearchApproach, EveryCallDoesWorkWithinItsBudget)
{
  // the statistics follow the legs and the sweeps while they run: no call reports more than its budget, and every call
  // reports work or a decision
  const mr::WorkBudget budget{3, 700};
  mr::Search search(planner(door_room(), approach_on()), request({1.0, 1.5, 0.0}, {3.975, 5.0, kNorth}));
  mr::SearchStatistics before;
  int idle = 0;
  while (search.result().status == mr::SearchStatus::Pending) {
    const auto & s = search.advance(budget).statistics;
    ASSERT_LE(s.expansions, before.expansions + budget.expansions);
    ASSERT_LE(s.cell_tests, before.cell_tests + budget.cell_tests);
    ASSERT_GE(s.expansions, before.expansions);
    idle = s.expansions == before.expansions && s.cell_tests == before.cell_tests ? idle + 1 : 0;
    ASSERT_LE(idle, 2);
    before = s;
  }
  EXPECT_EQ(before.legs, 3u);
  EXPECT_TRUE(search.result().passages.at(0).applied);
}

TEST(SearchApproach, ARefusedFirstPassIsNotPlannedAgain)
{
  // the validation footprint is wider than the door: Smac's route through it is refused, its poses kept
  const mr::Polygon wide{{0.3, 0.6}, {0.3, -0.6}, {-0.3, -0.6}, {-0.3, 0.6}};
  const auto req = request({1.0, 1.5, 0.0}, {3.975, 5.0, kNorth});
  mr::Search on(planner(door_room(), approach_on(), wide), req), off(planner(door_room(), configuration(), wide), req);
  const auto a = run(on), b = run(off);
  EXPECT_EQ(b.status, mr::SearchStatus::Rejected) << b.reason;
  ASSERT_FALSE(mr::crossed_passages(b.poses, {kDoor}).empty());
  EXPECT_EQ(a.status, b.status);
  EXPECT_EQ(a.reason, b.reason);
  EXPECT_TRUE(a.passages.empty());
  EXPECT_EQ(a.statistics.legs, 0u);
}

TEST(SearchApproach, CancelDuringTheWork)
{
  // the cancel callback is asked inside the validation checks and sweeps: whenever it says so, the search is canceled
  const auto req = request({1.0, 1.5, 0.0}, {3.975, 5.0, kNorth});
  int calls = 0;
  {
    mr::Search search(planner(door_room(), approach_on()), req);
    ASSERT_EQ(search.advance({1000000, 100000000}, [&] { ++calls; return false; }).status, mr::SearchStatus::Found);
  }
  ASSERT_GT(calls, 10);
  for (const int at : {2, calls / 4, calls / 2, 3 * calls / 4, calls}) {
    SCOPED_TRACE(std::to_string(at) + " of " + std::to_string(calls));
    mr::Search search(planner(door_room(), approach_on()), req);
    int n = 0;
    const auto & r = search.advance({1000000, 100000000}, [&] { return ++n >= at; });
    EXPECT_EQ(r.status, mr::SearchStatus::Canceled);
    EXPECT_TRUE(r.poses.empty());
    EXPECT_TRUE(r.passages.empty());
  }
}

TEST(SearchApproach, ALegThatEndsInBeginAddsNoStaleCounts)
{
  // the start shares a cell with the first approach pose and is not inside the run-in: Smac answers without a search,
  // and its counters are still the first pass's
  auto c = approach_on();
  c.approach.given_passages = {{{3.975, 2.92}, {3.975, 3.1}, 1.05}};  // the approach pose at y = 2.27
  const mr::Pose2 start{3.975, 2.26, kNorth}, goal{1.0, 5.0, mr::kPi};
  const auto on = plan(door_room(), c, start, goal);
  ASSERT_EQ(on.status, mr::SearchStatus::Found) << on.reason;
  ASSERT_EQ(on.passages.size(), 1u);
  EXPECT_TRUE(on.passages[0].applied) << on.passages[0].reason;
  EXPECT_EQ(on.passages[0].run_in_m, 0.55);
  EXPECT_EQ(on.passages[0].reason, "leg ends beside its pose");
  EXPECT_EQ(on.statistics.legs, 4u);  // the one in `begin`, then three
  // the same legs without the one in `begin`
  c.approach.run_in_m = 0.55;
  c.approach.run_in_steps_m = {0.45};
  const auto direct = plan(door_room(), c, start, goal);
  ASSERT_EQ(direct.statistics.legs, 3u);
  expect_same_poses(on.poses, direct.poses, "direct");
  EXPECT_EQ(on.statistics.expansions, direct.statistics.expansions);
  EXPECT_EQ(on.statistics.generated, direct.statistics.generated);
  EXPECT_EQ(on.statistics.peak_queue, direct.statistics.peak_queue);
}

namespace
{
// A request whose first leg is refused by the validation and planned again: the validation footprint is wider than the
// planner's, and a box stands beside the way to the approach pose.
struct Retried
{
  std::shared_ptr<const mr::GridSnapshot> grid;
  mr::Polygon wide{{0.34, 0.29}, {0.34, -0.29}, {-0.34, -0.29}, {-0.34, 0.29}};
  mr::Pose2 start, goal{3.975, 5.0, kNorth};
};
// Work of the first leg, and the re-plans in it.
std::pair<std::size_t, std::size_t> first_leg_work(const Retried & c, mr::SearchConfiguration config)
{
  mr::Search search(planner(c.grid, std::move(config), c.wide), request(c.start, c.goal));
  mr::SearchStatistics at_first;
  bool first_pass_done = false;
  std::size_t before = 0;
  while (search.result().status == mr::SearchStatus::Pending && search.result().statistics.legs < 1) {
    const auto & s = search.advance({1, 100000}).statistics;
    if (first_pass_done) EXPECT_GE(s.expansions, before);  // a re-plan's work adds to the leg's
    before = s.expansions;
    if (!first_pass_done && s.expansions > s.first_pass_expansions) first_pass_done = true;
    if (!first_pass_done) at_first = s;
  }
  const auto & s = search.result().statistics;
  return {s.expansions - s.first_pass_expansions, s.refusal_retries - at_first.refusal_retries};
}
}  // namespace

TEST(SearchApproach, ALegsCapCountsItsReplans)
{
  // with this box the first leg is refused once and planned again
  Retried c;
  c.grid = door_room({{1.75, 1.45, 1.85, 1.55}});
  c.start = {1.0, 1.5, 0.0};
  const auto [work, retries] = first_leg_work(c, approach_on());
  ASSERT_EQ(retries, 1u);
  const auto with_cap = [&](std::size_t cap) {
    auto config = approach_on();
    config.approach.leg_iterations = static_cast<int>(cap);
    mr::Search search(planner(c.grid, config, c.wide), request(c.start, c.goal));
    return run(search);
  };
  const auto enough = with_cap(work), short_by_one = with_cap(work - 1);
  ASSERT_EQ(enough.passages.size(), 1u) << enough.reason;
  EXPECT_TRUE(enough.passages[0].applied);
  EXPECT_EQ(enough.passages[0].run_in_m, 0.65);
  EXPECT_EQ(enough.passages[0].reason, "");
  ASSERT_EQ(short_by_one.passages.size(), 1u);
  EXPECT_NE(short_by_one.passages[0].run_in_m, 0.65);
  EXPECT_EQ(short_by_one.passages[0].reason, "leg over its cap");
}

TEST(SearchApproach, OneLegsSetUpPerDefaultTick)
{
  // a search's set-up costs wall time that no iteration counts, so a default tick starts one leg
  mr::Search search(planner(door_room(), approach_on()), request({1.0, 1.5, 0.0}, {3.975, 5.0, kNorth}));
  std::size_t legs = 0;
  int calls = 0;
  while (search.result().status == mr::SearchStatus::Pending) {
    const auto now = search.advance({4096, 100000000}).statistics.legs;
    EXPECT_LE(now, legs + 1);
    legs = now;
    ++calls;
  }
  EXPECT_EQ(legs, 3u);
  EXPECT_LE(calls, 5);  // the first pass and a first leg's set-up, then one call per leg
  // the cost is the budget's alone: the same statistics as in one call
  mr::Search at_once(planner(door_room(), approach_on()), request({1.0, 1.5, 0.0}, {3.975, 5.0, kNorth}));
  EXPECT_EQ(at_once.advance({1000000, 100000000}).status, mr::SearchStatus::Found);
  EXPECT_EQ(search.result().statistics.expansions, at_once.result().statistics.expansions);
  EXPECT_EQ(search.result().statistics.cell_tests, at_once.result().statistics.cell_tests);
}

TEST(SearchApproach, TheJoinedRouteKeepsThePoseLimit)
{
  const mr::Pose2 start{3.0, 2.0, 0.0}, goal{3.975, 5.0, kNorth};
  const auto off = plan(door_room(), configuration(), start, goal), on = plan(door_room(), approach_on(), start, goal);
  ASSERT_GT(on.poses.size(), off.poses.size());
  auto c = approach_on();
  c.max_path_poses = on.poses.size();
  EXPECT_TRUE(plan(door_room(), c, start, goal).passages.at(0).applied);
  c.max_path_poses = on.poses.size() - 1;
  expect_first_pass(plan(door_room(), c, start, goal), off, "the route exceeds the pose limit");
}

TEST(SearchApproach, TheFirstPassCountsItsReplans)
{
  // a first pass refused once and planned again: its share and the total count both searches
  Retried c;
  c.grid = door_room({{1.8, 1.65, 1.9, 1.75}});
  c.start = {1.0, 1.5, 0.0};
  mr::Search off(planner(c.grid, configuration(), c.wide), request(c.start, c.goal));
  mr::Search on(planner(c.grid, approach_on(), c.wide), request(c.start, c.goal));
  const auto o = run(off), r = run(on);
  ASSERT_EQ(o.status, mr::SearchStatus::Found) << o.reason;
  ASSERT_EQ(o.statistics.refusal_retries, 1u);
  ASSERT_TRUE(r.passages.at(0).applied) << r.passages.at(0).reason;
  EXPECT_GT(r.statistics.first_pass_expansions, o.statistics.expansions);  // off: the last search's, as ever
  EXPECT_GE(r.statistics.expansions, r.statistics.first_pass_expansions + r.statistics.legs);
}

TEST(SearchApproach, NoMoreTurnsInPlaceThanTheFirstPass)
{
  // facing west below the door, lining up with the approach pose takes a turn in place inside the route,
  // which the first pass does without
  auto c = approach_on();
  c.approach.detour_m = 99.0;
  const mr::Pose2 start{3.975, 1.6, mr::kPi}, goal{3.975, 5.0, kNorth};
  const auto off = plan(door_room(), configuration(), start, goal);
  EXPECT_TRUE(mr::turn_places(off.poses, true, true).empty());
  expect_first_pass(plan(door_room(), c, start, goal), off, "more turns in place than the first pass");
}
