// The route map's cells under a robot that perceives: the cells the robot stands on, those its search starts through,
// and a route's start part through them.
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <vector>

#include <Eigen/Geometry>

#include "wholebody/planner/route_map.hpp"

namespace wb = wholebody;
namespace mr = wholebody::routing;

namespace
{
// whether the convex footprint at `pose` (x, y, yaw) touches the axis-aligned rectangle [lo, hi] (separating axes)
bool footprint_touches(const std::vector<Eigen::Vector2d> & footprint, const Eigen::Vector3d & pose, const Eigen::Vector2d & lo,
                       const Eigen::Vector2d & hi)
{
  std::vector<Eigen::Vector2d> world;
  const Eigen::Rotation2Dd turn(pose.z());
  for (const auto & p : footprint) world.push_back(pose.head<2>() + turn * p);
  const std::vector<Eigen::Vector2d> box = {lo, Eigen::Vector2d(hi.x(), lo.y()), hi, Eigen::Vector2d(lo.x(), hi.y())};
  const auto separated = [&](const Eigen::Vector2d & axis) {
    double a0 = 1e300, a1 = -1e300, b0 = 1e300, b1 = -1e300;
    for (const auto & p : world) { a0 = std::min(a0, axis.dot(p)); a1 = std::max(a1, axis.dot(p)); }
    for (const auto & p : box) { b0 = std::min(b0, axis.dot(p)); b1 = std::max(b1, axis.dot(p)); }
    return a1 < b0 || b1 < a0;
  };
  if (separated(Eigen::Vector2d::UnitX()) || separated(Eigen::Vector2d::UnitY())) return false;
  for (std::size_t i = 0; i < world.size(); ++i) {
    const Eigen::Vector2d edge = world[(i + 1) % world.size()] - world[i];
    if (separated(Eigen::Vector2d(-edge.y(), edge.x()))) return false;
  }
  return true;
}
}  // namespace


TEST(RouteIndex, MovesForwardWithinTheWindowOnly)
{
  // A dead end: 3 m east, then back west on a line 5 cm beside the way out (poses every 5 cm).
  std::vector<mr::Pose2> route;
  for (int i = 0; i <= 60; ++i) route.push_back({0.05 * i, 0.0, 0.0});
  for (int i = 60; i >= 0; --i) route.push_back({0.05 * i, 0.05, M_PI});
  // the robot 1 m along the way out and 4 cm to its left: the way back passes closer (1 cm) than the way out (4 cm)
  const mr::Pose2 here{1.0, 0.04, 0.0};
  // Mutant: the nearest pose of the whole route (index 101, on the way back), which drops the 4 m to the dead end and
  // back from the check
  EXPECT_EQ(wb::planner::route_index_ahead(route, 18, here, 0.25), 20u);
  // never back. Mutant: the search from the route's start
  EXPECT_EQ(wb::planner::route_index_ahead(route, 30, here, 0.25), 30u);
  // the window is route length from `from`: 5 poses ahead at 0.24 m (the fifth is the first one beyond it; not 0.25 m,
  // which the five steps of 0.05 m sum to exactly, so that rounding decided). Mutant: no window
  EXPECT_EQ(wb::planner::route_index_ahead(route, 10, here, 0.24), 15u);
  // sparse poses: the next one is looked at whatever the window. Mutant: the window tested before the first step
  EXPECT_EQ(wb::planner::route_index_ahead({{0.0, 0.0, 0.0}, {1.0, 0.0, 0.0}, {2.0, 0.0, 0.0}}, 0, {1.1, 0.0, 0.0}, 0.25), 1u);
  // the ends
  EXPECT_EQ(wb::planner::route_index_ahead(route, 500, here, 0.25), route.size() - 1);
  EXPECT_EQ(wb::planner::route_index_ahead({}, 0, here, 0.25), 0u);
}

TEST(FootprintCells, AreTheCellsThePolygonTouchesAtThePose)
{
  // the cells cleared under the robot. 80 x 80 cells of 5 cm from (-2, -2); the base's rectangle.
  const int n = 80;
  const double r = 0.05;
  const auto grid = std::make_shared<const mr::GridSnapshot>(n, n, r, mr::Point2{-2.0, -2.0},
                                                             std::vector<mr::Cell>(static_cast<std::size_t>(n) * n, mr::Cell::Free));
  const std::vector<Eigen::Vector2d> rectangle = {{-0.46, -0.385}, {0.46, -0.385}, {0.46, 0.385}, {-0.46, 0.385}};
  mr::Polygon polygon;
  for (const auto & p : rectangle) polygon.push_back({p.x(), p.y()});
  const mr::FootprintChecker checker(grid, polygon);
  const mr::Pose2 pose{0.313, -0.207, 0.61};
  std::vector<std::size_t> expected;
  for (int y = 0; y < n; ++y)
    for (int x = 0; x < n; ++x) {
      const Eigen::Vector2d lo(-2.0 + x * r, -2.0 + y * r);
      if (footprint_touches(rectangle, {pose.x, pose.y, pose.yaw}, lo, lo + Eigen::Vector2d(r, r)))
        expected.push_back(static_cast<std::size_t>(y) * n + x);
    }
  ASSERT_GT(expected.size(), 283u);  // more cells than the rectangle's area alone
  // Mutants: the polygon at the centre of the robot's cell instead of at the pose (2.5 cm off); the yaw dropped
  EXPECT_EQ(wb::planner::footprint_cells(*grid, checker, pose), expected);
  EXPECT_TRUE(wb::planner::footprint_cells(*grid, checker, {50.0, 0.0, 0.0}).empty());  // off the map
}

TEST(FootprintCells, OfATurnInPlaceAreBothEndsAndTheSweepBetween)
{
  // the cells cleared for a search's start. The grid and the rectangle of the test above; the robot at 0.2 rad turns to
  // the heading 0 (the sampling step 1.25 cm).
  const int n = 80;
  const double r = 0.05, step = 0.0125;
  const auto grid = std::make_shared<const mr::GridSnapshot>(n, n, r, mr::Point2{-2.0, -2.0},
                                                             std::vector<mr::Cell>(static_cast<std::size_t>(n) * n, mr::Cell::Free));
  const std::vector<Eigen::Vector2d> rectangle = {{-0.46, -0.385}, {0.46, -0.385}, {0.46, 0.385}, {-0.46, 0.385}};
  mr::Polygon polygon;
  for (const auto & p : rectangle) polygon.push_back({p.x(), p.y()});
  const mr::FootprintChecker checker(grid, polygon);
  // the cells the rectangle, grown by `grow` along each axis, touches at some heading of the turn from `from` by `turn`
  const auto swept = [&](const mr::Pose2 & at, double turn, int samples, double grow) {
    std::vector<std::size_t> cells;
    for (int y = 0; y < n; ++y)
      for (int x = 0; x < n; ++x) {
        const Eigen::Vector2d lo(-2.0 + x * r - grow, -2.0 + y * r - grow);
        bool touched = false;
        for (int k = 0; k <= samples && !touched; ++k)
          touched = footprint_touches(rectangle, {at.x, at.y, at.yaw + turn * k / samples}, lo, lo + Eigen::Vector2d::Constant(r + 2.0 * grow));
        if (touched) cells.push_back(static_cast<std::size_t>(y) * n + x);
      }
    return cells;
  };
  const auto includes = [](const std::vector<std::size_t> & all, const std::vector<std::size_t> & part) {
    return std::includes(all.begin(), all.end(), part.begin(), part.end());
  };
  const mr::Pose2 pose{0.313, -0.207, 0.2};
  const auto cells = wb::planner::footprint_cells(*grid, checker, pose, {0.0}, step);
  ASSERT_TRUE(std::is_sorted(cells.begin(), cells.end()));
  ASSERT_EQ(std::adjacent_find(cells.begin(), cells.end()), cells.end());
  // Mutants: the cells at the robot's yaw alone, or at the heading alone (each end has more than 10 cells that the
  // other has not)
  const auto ends = swept(pose, -0.2, 1, 0.0);
  ASSERT_GT(ends.size(), swept(pose, 0.0, 1, 0.0).size() + 10);
  ASSERT_GT(ends.size(), swept({pose.x, pose.y, 0.0}, 0.0, 1, 0.0).size() + 10);
  EXPECT_TRUE(includes(cells, swept(pose, -0.2, 400, 0.0)));
  // and no cell that the turn, grown by the sampling step, does not reach. Mutant: the long way round (6.08 rad)
  EXPECT_TRUE(includes(swept(pose, -0.2, 400, step + 1e-9), cells));
  // the short way across +-pi as well: from 3.1 rad to -3.1 rad is 0.083 rad
  const mr::Pose2 west{pose.x, pose.y, 3.1};
  const auto across = wb::planner::footprint_cells(*grid, checker, west, {-3.1}, step);
  EXPECT_TRUE(includes(across, swept(west, 2.0 * M_PI - 6.2, 200, 0.0)));
  EXPECT_TRUE(includes(swept(west, 2.0 * M_PI - 6.2, 200, step + 1e-9), across));
  // a turn of nothing is the pose's own cells
  EXPECT_EQ(wb::planner::footprint_cells(*grid, checker, pose, {pose.yaw}, step), wb::planner::footprint_cells(*grid, checker, pose));
  EXPECT_EQ(wb::planner::footprint_cells(*grid, checker, pose, {}, step), wb::planner::footprint_cells(*grid, checker, pose));
  // on through a second heading (0.2 rad to 0, then to -0.1 rad). Mutant: the first heading only
  const auto further = wb::planner::footprint_cells(*grid, checker, pose, {0.0, -0.1}, step);
  ASSERT_GT(swept(pose, -0.3, 600, 0.0).size(), swept(pose, -0.2, 400, 0.0).size() + 5);
  EXPECT_TRUE(includes(further, swept(pose, -0.3, 600, 0.0)));
  EXPECT_TRUE(includes(swept(pose, -0.3, 600, step + 1e-9), further));
}

TEST(RouteStartPart, EndsAtTheFirstMotionClearOfTheSearchsCells)
{
  // how far along its route a robot keeps the cells its search cleared. 200 x 80 cells of 5 cm from (-2, -2); the
  // base's rectangle. The robot at 0.2 rad; its search's cells are those of its turn to the heading 0. The route: that
  // turn, then east at the heading 0, a pose every 5 cm for 3 m.
  const int w = 200, h = 80;
  const double r = 0.05, step = 0.0125;
  const std::vector<mr::Cell> open(static_cast<std::size_t>(w) * h, mr::Cell::Free);
  const auto grid = std::make_shared<const mr::GridSnapshot>(w, h, r, mr::Point2{-2.0, -2.0}, open);
  mr::Polygon polygon{{-0.46, -0.385}, {0.46, -0.385}, {0.46, 0.385}, {-0.46, 0.385}};
  const mr::FootprintChecker checker(grid, polygon);
  const mr::Pose2 start{0.313, -0.207, 0.2};
  const auto cells = wb::planner::footprint_cells(*grid, checker, start, {0.0}, step);
  std::vector<mr::Pose2> route{start};
  for (int i = 0; i <= 60; ++i) route.push_back({start.x + 0.05 * i, start.y, 0.0});
  const std::size_t part = wb::planner::route_start_part(*grid, checker, route, cells, step);
  // the oracle: the swept validation's own check of one motion on a map whose only obstacles are those cells
  auto marked = open;
  for (const std::size_t index : cells) marked[index] = mr::Cell::Occupied;
  const mr::FootprintChecker oracle(std::make_shared<const mr::GridSnapshot>(w, h, r, mr::Point2{-2.0, -2.0}, marked), polygon);
  const auto touches = [&](const mr::Pose2 & a, const mr::Pose2 & b) {
    auto check = oracle.motion({a, b}, step);
    auto status = mr::CheckStatus::Pending;
    while (status == mr::CheckStatus::Pending) {
      std::size_t budget = 1u << 20;
      status = check.advance(budget);
    }
    return status == mr::CheckStatus::Blocked;
  };
  // every motion before the part's end touches the cells and the one from its end does not: the robot has driven its
  // own length (0.92 m), the turn's reach ahead of it (8 cm) and the cells' rounding. Mutants: no start part (0); the
  // whole route (62)
  ASSERT_LT(part + 1, route.size());
  for (std::size_t i = 0; i < part; ++i) EXPECT_TRUE(touches(route[i], route[i + 1])) << i;
  EXPECT_FALSE(touches(route[part], route[part + 1]));
  EXPECT_GT(route[part].x - start.x, 0.92);
  EXPECT_LT(route[part].x - start.x, 1.15);
  // a route that comes back through the cells (on to 3 m, then backwards on the same line): the part ends at the first
  // motion clear of them. What the route does there later is checked on the map as it is. Mutant: the part up to the
  // last motion that touches the cells (the whole route here)
  auto back = route;
  for (int i = 59; i >= 0; --i) back.push_back({start.x + 0.05 * i, start.y, 0.0});
  ASSERT_TRUE(touches(back[back.size() - 2], back.back()));
  EXPECT_EQ(wb::planner::route_start_part(*grid, checker, back, cells, step), part);
  // the sweep between two poses counts: from 1.3 m west of the cells to 1.7 m east of them in one motion. Mutant: the
  // poses alone (0)
  const std::vector<mr::Pose2> across{{start.x - 1.3, start.y, 0.0}, {start.x + 1.7, start.y, 0.0}, {start.x + 2.0, start.y, 0.0}};
  ASSERT_FALSE(touches(across[0], across[0]));
  ASSERT_FALSE(touches(across[1], across[1]));
  EXPECT_EQ(wb::planner::route_start_part(*grid, checker, across, cells, step), 1u);
  // a route that never leaves the cells is its start part to the end; without cells there is none
  EXPECT_EQ(wb::planner::route_start_part(*grid, checker, {start, {start.x, start.y, 0.0}}, cells, step), 2u);
  EXPECT_EQ(wb::planner::route_start_part(*grid, checker, route, {}, step), 0u);
}

TEST(KeptSearchCells, AreTheBandsOccupiedCellsAndARingAroundThemInTheBand)
{
  // The cells kept, and the obstacle that grows by a voxel. A grid 10 cells wide; the band is the block x 0-3, y 2-4
  // and the cell (9, 1), the last of the row before (0, 2)'s
  const int w = 10;
  const auto at = [&](int x, int y) { return static_cast<std::size_t>(y * w + x); };
  std::vector<std::size_t> band{at(9, 1)};
  for (int y = 2; y <= 4; ++y)
    for (int x = 0; x <= 3; ++x) band.push_back(at(x, y));
  std::sort(band.begin(), band.end());
  // Mutants: the Occupied cells only (no ring); the ring outside the band; the whole band
  EXPECT_EQ(wb::planner::kept_search_cells(band, {at(3, 2)}, w, 1), (std::vector<std::size_t>{at(2, 2), at(3, 2), at(2, 3), at(3, 3)}));
  // Mutant: the ring by index (x - 1 of a row's first cell is the row before's last: (9, 1))
  const std::vector<std::size_t> row_start{at(0, 2), at(1, 2), at(0, 3), at(1, 3)};
  EXPECT_EQ(wb::planner::kept_search_cells(band, {at(0, 2)}, w, 1), row_start);
  std::vector<std::size_t> both{at(0, 2), at(1, 2), at(2, 2), at(3, 2), at(0, 3), at(1, 3), at(2, 3), at(3, 3)};
  EXPECT_EQ(wb::planner::kept_search_cells(band, {at(0, 2), at(3, 2)}, w, 1), both);
  EXPECT_TRUE(wb::planner::kept_search_cells(band, {}, w, 1).empty());  // nothing cleared, nothing kept
  // the row's last cell: x + 1 is the next row's first (0, 2), in the band. Mutant: the ring by index
  EXPECT_EQ(wb::planner::kept_search_cells(band, {at(9, 1)}, w, 1), (std::vector<std::size_t>{at(9, 1)}));
  // a voxel of two cells: the ring is two cells. Mutant: the ring fixed at one cell
  std::vector<std::size_t> two{at(0, 2), at(1, 2), at(2, 2), at(0, 3), at(1, 3), at(2, 3), at(0, 4), at(1, 4), at(2, 4)};
  EXPECT_EQ(wb::planner::kept_search_cells(band, {at(0, 2)}, w, 2), two);
}

TEST(KeptSearchCells, TheRingIsAVoxelInMapCellsRoundedUp)
{
  // Mutants: a fixed ring of 1; rounding down; no tolerance (0.14 over 0.02 is 7.000000000000001 in floating point: 8
  // without it)
  EXPECT_EQ(wb::planner::voxel_ring_cells(0.05, 0.05), 1);
  EXPECT_EQ(wb::planner::voxel_ring_cells(0.1, 0.05), 2);
  EXPECT_EQ(wb::planner::voxel_ring_cells(0.06, 0.05), 2);
  EXPECT_EQ(wb::planner::voxel_ring_cells(0.03, 0.05), 1);
  EXPECT_EQ(wb::planner::voxel_ring_cells(0.15, 0.05), 3);
  EXPECT_EQ(wb::planner::voxel_ring_cells(0.14, 0.02), 7);
  EXPECT_THROW(wb::planner::voxel_ring_cells(0.0, 0.05), std::invalid_argument);
}

TEST(StartHeading, IsTheLatticeHeadingTheSmacPortStartsFrom)
{
  // the 16 headings of the lattice (0, atan(1/2), pi/4, atan(2) in each quarter: not evenly spaced)
  mr::smac::LatticeMetadata lattice;
  for (int quarter = 0; quarter < 4; ++quarter)
    for (const double a : {0.0, std::atan(0.5), M_PI / 4.0, std::atan(2.0)})
      lattice.heading_angles.push_back(static_cast<float>(quarter * M_PI / 2.0 + a));
  // Mutants: the robot's yaw itself; 16 even bins of 22.5 degrees (0.25 rad would go to 0.39, 0.62 rad to pi/4)
  EXPECT_NEAR(wb::planner::lattice_start_heading(lattice, 0.2), 0.0, 1e-6);
  EXPECT_NEAR(wb::planner::lattice_start_heading(lattice, -0.2), 0.0, 1e-6);
  EXPECT_NEAR(wb::planner::lattice_start_heading(lattice, 0.25), std::atan(0.5), 1e-6);
  EXPECT_NEAR(wb::planner::lattice_start_heading(lattice, 0.62), std::atan(0.5), 1e-6);  // the two are equally near at 0.6245
  EXPECT_NEAR(wb::planner::lattice_start_heading(lattice, 0.63), M_PI / 4.0, 1e-6);
  // around the turn, and the result as a pose's yaw. Mutant: the headings compared without wrapping (6.2 rad would go
  // to the last heading, 5.82)
  EXPECT_NEAR(wb::planner::lattice_start_heading(lattice, 6.2), 0.0, 1e-6);
  EXPECT_NEAR(wb::planner::lattice_start_heading(lattice, -1.0), -std::atan(2.0), 1e-6);
  EXPECT_NEAR(std::abs(wb::planner::lattice_start_heading(lattice, -3.0)), M_PI, 1e-6);
}

TEST(StartHeading, IsTestedAtTheCollisionCheckersTruncatedBin)
{
  // the Smac port's collision checker has the footprint at 72 headings of 5 degrees and tests a pose at the one whose
  // index is the pose's heading over 5 degrees, truncated
  mr::smac::LatticeMetadata lattice;
  for (int quarter = 0; quarter < 4; ++quarter)
    for (const double a : {0.0, std::atan(0.5), M_PI / 4.0, std::atan(2.0)})
      lattice.heading_angles.push_back(static_cast<float>(quarter * M_PI / 2.0 + a));
  const double degree = M_PI / 180.0;
  // Mutant: the lattice heading itself (26.57 and 63.43 degrees are tested at 25 and 60)
  EXPECT_NEAR(wb::planner::lattice_test_heading(lattice, 0.2), 0.0, 1e-5);
  EXPECT_NEAR(wb::planner::lattice_test_heading(lattice, 0.5), 25.0 * degree, 1e-5);
  EXPECT_NEAR(wb::planner::lattice_test_heading(lattice, 1.2), 60.0 * degree, 1e-5);
  EXPECT_NEAR(wb::planner::lattice_test_heading(lattice, -1.0), 295.0 * degree, 1e-5);  // 296.57 degrees
  // Mutant: the index truncated in double precision. The port passes it as a float: float(5 pi / 4) over 5 degrees is
  // 44.9999992, which a float rounds to 45, so 225 and 315 degrees are tested as they are (not at 220 and 310)
  EXPECT_NEAR(wb::planner::lattice_test_heading(lattice, 3.98), 225.0 * degree, 1e-5);
  EXPECT_NEAR(wb::planner::lattice_test_heading(lattice, 5.6), 315.0 * degree, 1e-5);
}

TEST(SearchStartCells, ReachTheHeadingSmacTestsAtTheRobotsPlaceAndAtItsCellsCentre)
{
  // the cells cleared for a search's start. The grid and the rectangle of the FootprintCells tests; the robot at 1.2
  // rad (68.8 degrees): the search starts from the lattice heading 63.43 degrees, which Smac tests at 60, with the
  // footprint at the centre of the robot's cell (1.2 cm east, 1.8 cm south of the robot here).
  const int n = 80;
  const double r = 0.05, step = 0.0125;
  const auto grid = std::make_shared<const mr::GridSnapshot>(n, n, r, mr::Point2{-2.0, -2.0},
                                                             std::vector<mr::Cell>(static_cast<std::size_t>(n) * n, mr::Cell::Free));
  const std::vector<Eigen::Vector2d> rectangle = {{-0.46, -0.385}, {0.46, -0.385}, {0.46, 0.385}, {-0.46, 0.385}};
  mr::Polygon polygon;
  for (const auto & p : rectangle) polygon.push_back({p.x(), p.y()});
  const mr::FootprintChecker checker(grid, polygon);
  mr::smac::LatticeMetadata lattice;
  for (int quarter = 0; quarter < 4; ++quarter)
    for (const double a : {0.0, std::atan(0.5), M_PI / 4.0, std::atan(2.0)})
      lattice.heading_angles.push_back(static_cast<float>(quarter * M_PI / 2.0 + a));
  // the cells the rectangle, grown by `grow` along each axis, touches at some heading of the turn from `from` by `turn`
  const auto swept = [&](const mr::Pose2 & at, double turn, int samples, double grow) {
    std::vector<std::size_t> cells;
    for (int y = 0; y < n; ++y)
      for (int x = 0; x < n; ++x) {
        const Eigen::Vector2d lo(-2.0 + x * r - grow, -2.0 + y * r - grow);
        bool touched = false;
        for (int k = 0; k <= samples && !touched; ++k)
          touched = footprint_touches(rectangle, {at.x, at.y, at.yaw + turn * k / samples}, lo, lo + Eigen::Vector2d::Constant(r + 2.0 * grow));
        if (touched) cells.push_back(static_cast<std::size_t>(y) * n + x);
      }
    return cells;
  };
  const auto includes = [](const std::vector<std::size_t> & all, const std::vector<std::size_t> & part) {
    return std::includes(all.begin(), all.end(), part.begin(), part.end());
  };
  const auto both = [](const std::vector<std::size_t> & a, const std::vector<std::size_t> & b) {
    std::vector<std::size_t> out;
    std::set_union(a.begin(), a.end(), b.begin(), b.end(), std::back_inserter(out));
    return out;
  };
  const mr::Pose2 pose{0.313, -0.207, 1.2};
  const mr::Point2 centre{0.325, -0.225};
  const mr::Pose2 centred{centre.x, centre.y, pose.yaw};
  const double start = std::atan(2.0), tested = M_PI / 3.0;
  const auto cells = wb::planner::search_start_cells(*grid, checker, lattice, pose, centre, step);
  ASSERT_TRUE(std::is_sorted(cells.begin(), cells.end()));
  ASSERT_EQ(std::adjacent_find(cells.begin(), cells.end()), cells.end());
  // the whole turn, from the robot's yaw to the tested heading, at both places
  const auto here = swept(pose, tested - pose.yaw, 400, 0.0), there = swept(centred, tested - pose.yaw, 400, 0.0);
  // Mutant: the turn ending at the lattice heading, at both places (the guard: that misses cells of the tested one)
  ASSERT_FALSE(includes(both(wb::planner::footprint_cells(*grid, checker, pose, {start}, step),
                             wb::planner::footprint_cells(*grid, checker, centred, {start}, step)), both(here, there)))
    << "the tested heading adds no cell: nothing is tested";
  // Mutant: the turn at the robot's place only (the guard: that misses cells of the one at the cell's centre)
  ASSERT_FALSE(includes(wb::planner::footprint_cells(*grid, checker, pose, {start, tested}, step), there))
    << "the cell's centre adds no cell: nothing is tested";
  EXPECT_TRUE(includes(cells, here));
  EXPECT_TRUE(includes(cells, there));
  // and nothing but those two turns, grown by the sampling step
  EXPECT_TRUE(includes(both(swept(pose, tested - pose.yaw, 400, step + 1e-9), swept(centred, tested - pose.yaw, 400, step + 1e-9)), cells));
}
