// The route search on the test bed's site map (the routing tests' copy, test/data/routing/site_map.yaml) with the
// planner's routing inputs: a dead-end turn-around the swept validation accepts, refused hallway routes planned again
// around the refusing spot, the search's exact work where nothing is refused, and a re-plan that ends where the first
// attempt ended.
#include <gtest/gtest.h>

#include <cmath>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "wholebody/json.hpp"
#include "wholebody/paths.hpp"
#include "wholebody/planner/routing_inputs.hpp"
#include "wholebody/routing/footprint.hpp"
#include "wholebody/routing/search.hpp"

namespace wb = wholebody;
namespace mr = wholebody::routing;

namespace
{
std::string read(const std::string & path)
{
  std::ifstream in(path);
  std::stringstream text;
  text << in.rdbuf();
  return text.str();
}

wb::planner::RoutingInputs site_inputs()
{
  wb::KnownMap map;
  map.route_map = std::string(ROUTING_TEST_DATA) + "/site_map.yaml";
  return wb::planner::load_routing_inputs(wb::share_dir() + "/config/routing.yaml",
                                          read(wb::share_dir() + "/robot/mobile_manipulator.urdf"),
                                          wb::Json::parse(read(wb::share_dir() + "/robot/payload.json")), map);
}

struct Planned
{
  mr::SearchResult result;
  std::shared_ptr<mr::RoutePlanner> planner;
};
// One search to completion; `grid` and `validation` replace the site map and the validation footprint when given.
Planned plan(const mr::Pose2 & start, const mr::Pose2 & goal, int retries = -1,
             std::shared_ptr<const mr::GridSnapshot> grid = nullptr, double validation_scale = 1.0)
{
  const auto inputs = site_inputs();
  mr::SearchConfiguration configuration;
  configuration.lattice = inputs.lattice;
  configuration.costmap = inputs.costmap;
  if (retries >= 0) configuration.refusal_retries = retries;
  mr::smac::Footprint costmap_footprint;
  for (const auto & p : inputs.costmap_footprint) costmap_footprint.push_back({p.x, p.y});
  mr::Polygon validation = inputs.footprint;
  for (auto & p : validation) {
    p.x *= validation_scale;
    p.y *= validation_scale;
  }
  auto planner = std::make_shared<mr::RoutePlanner>(grid ? grid : inputs.grid, costmap_footprint, validation, configuration);
  mr::Search search(planner, {start, goal, {}});
  while (search.result().status == mr::SearchStatus::Pending) search.advance({});
  return {search.result(), planner};
}

// The start of room R4's route at the spine, and the same moved by a seed's perturbation
const mr::Pose2 kR4Start{5.275, -0.5, 1.570796};
mr::Pose2 r4_start(double dx, double dy, double dyaw) { return {kR4Start.x + dx, kR4Start.y + dy, kR4Start.yaw + dyaw}; }
}  // namespace

TEST(SiteRoutes, TheStoreRoomTurnAroundIsAccepted)
{
  // From a seed's start: a conservative sweep check with both paddings blocked two segments of the dead-end
  // turn-around although the padded footprint stays 8.6 mm clear of the wall cells; with the geometric padding only the
  // route is accepted.
  const auto p = plan({12.000571096711832, -9.233377091438666e-05, 0.00018850046942180685}, {13.575, 9.025, 0.0});
  EXPECT_EQ(p.result.status, mr::SearchStatus::Found) << p.result.reason;
  EXPECT_EQ(p.result.statistics.expansions, 128423u);  // the search of the framework it was taken from
}

TEST(SiteRoutes, HallwayRefusalsAreReplanned)
{
  // two seeds' starts whose routes the swept validation refuses: planned again around the refusing spot and validated
  for (const auto & [start, goal] : std::vector<std::pair<mr::Pose2, mr::Pose2>>{
         {r4_start(-0.0006685737747910866, 0.0005468517123068786, -0.000243949601464698), {3.5, 12.65, 0.0}},
         {r4_start(0.0005710965798577461, -9.23405109605665e-05, 0.00018850125934238206), {11.5, 12.65, -3.141593}}}) {
    const auto p = plan(start, goal);
    ASSERT_EQ(p.result.status, mr::SearchStatus::Found) << p.result.reason;
    EXPECT_GT(p.result.statistics.refusal_retries, 0u);
    // the accepted route passes the unchanged validation on its own
    const mr::FootprintChecker checker(p.planner->validation_grid, p.planner->validation_footprint);
    auto check = checker.motion(p.result.poses, p.planner->configuration.max_point_step_m);
    std::size_t budget = std::size_t{1} << 34;
    EXPECT_EQ(check.advance(budget), mr::CheckStatus::Clear);
  }
}

TEST(SiteRoutes, NoRetryWithoutARefusalAndNoneWhenOff)
{
  const auto exact = plan(kR4Start, {3.5, 12.65, 0.0});
  ASSERT_EQ(exact.result.status, mr::SearchStatus::Found);
  EXPECT_EQ(exact.result.statistics.refusal_retries, 0u);
  EXPECT_EQ(exact.result.statistics.expansions, 196661u);  // the search of the framework it was taken from
  const auto off = plan(r4_start(-0.0006685737747910866, 0.0005468517123068786, -0.000243949601464698),
                        {3.5, 12.65, 0.0}, 0);
  EXPECT_EQ(off.result.status, mr::SearchStatus::Rejected);
  EXPECT_EQ(off.result.reason, "the smoothed and the raw plan failed the swept validation");
}

namespace
{
// A 12 m square with a wall at y 6 and a 2 m gap at x 6
std::shared_ptr<const mr::GridSnapshot> wall_map()
{
  const int n = 240;
  const double r = 0.05;
  std::vector<mr::Cell> known(n * n, mr::Cell::Free);
  for (int y = 0; y < n; ++y)
    for (int x = 0; x < n; ++x) {
      const double wx = (x + 0.5) * r, wy = (y + 0.5) * r;
      const bool border = x == 0 || y == 0 || x == n - 1 || y == n - 1;
      const bool wall = wy >= 6.0 && wy < 6.2 && !(std::abs(wx - 6.0) < 1.0);
      if (border || wall) known[y * n + x] = mr::Cell::Occupied;
    }
  return std::make_shared<const mr::GridSnapshot>(n, n, r, mr::Point2{0.0, 0.0}, known);
}
}  // namespace

TEST(SiteRoutes, AReplanMustEndWhereTheFirstAttemptEnded)
{
  // The marks around a refused spot can make the goal pose invalid for Smac, which then returns its best node within
  // the goal tolerance: a re-plan must end where the first attempt ended (the validation footprint scaled 1.1, the goal
  // 0.47 m from the wall). A re-plan that marks no new cell stops the retries.
  const auto first = plan({3.0, 3.0, M_PI / 2}, {3.0, 5.53, 0.0}, 0, wall_map(), 1.1).result;
  const auto retried = plan({3.0, 3.0, M_PI / 2}, {3.0, 5.53, 0.0}, 3, wall_map(), 1.1).result;
  ASSERT_EQ(first.status, mr::SearchStatus::Rejected) << first.reason;
  ASSERT_FALSE(first.poses.empty());
  if (retried.status == mr::SearchStatus::Found) {
    EXPECT_NEAR(retried.poses.back().x, first.poses.back().x, 1e-9);
    EXPECT_NEAR(retried.poses.back().y, first.poses.back().y, 1e-9);
  } else {
    EXPECT_EQ(retried.status, mr::SearchStatus::Rejected);
    EXPECT_NE(retried.reason.find("re-planned"), std::string::npos) << retried.reason;
    EXPECT_LE(retried.statistics.refusal_retries, 3u);
  }
}
