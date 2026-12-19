// The perception pipeline.
#include <gtest/gtest.h>

#include <limits>

#include "wholebody/perception/perception.hpp"
#include "support.hpp"

using namespace perception_test;
namespace wb = wholebody;
using Eigen::Vector3d;

namespace
{
const mr::Pose2 kBase{0.0, 0.0, 0.0};
const wb::Box kWall{"wall", Vector3d(4.0, 3.0, 1.0), Vector3d(2.0, 0.2, 2.0), 0.0};

Eigen::Isometry3d sensor()
{
  Eigen::Isometry3d t = Eigen::Isometry3d::Identity();
  t.translation() = Vector3d(0.3, 0.0, 0.9);
  return t;
}
std::shared_ptr<const mr::GridSnapshot> grid()
{
  return std::make_shared<const mr::GridSnapshot>(400, 400, 0.05, mr::Point2{-10.0, -10.0},
                                                  std::vector<mr::Cell>(400 * 400, mr::Cell::Free));
}
mp::Perception pipeline(std::shared_ptr<const mr::GridSnapshot> route_grid = grid())
{
  return mp::Perception(mp::PerceptionConfig{}, self_filter(), mp::MapSubtraction({kWall}, 0.06), std::move(route_grid));
}
// The faces of an unknown pallet 0.6 x 0.6 x 0.5 m standing 3 m ahead, as points.
std::vector<Vector3d> pallet()
{
  std::vector<Vector3d> points;
  for (double v = -0.275; v <= 0.28; v += 0.05)
    for (double z = 0.075; z <= 0.5; z += 0.05) points.emplace_back(3.02, v, z);
  return points;
}
mr::LidarObservation at(double t, const std::vector<Vector3d> & map_points, std::uint64_t scan)
{
  auto o = observation({{t, sensor(), kBase, pose("carry"), map_points}});
  o.scan = scan;
  o.t_start = t - 0.1;
  o.t_end = o.t_received = t;
  o.batches[0].t = t;
  return o;
}
std::vector<mp::PerceptionUpdate> run(mp::Perception & p, const std::vector<Vector3d> & points, double t0, double t1)
{
  std::vector<mp::PerceptionUpdate> updates;
  for (int k = 0; t0 + 0.1 * k <= t1 + 1e-9; ++k) updates.push_back(p.update(at(t0 + 0.1 * k, points, k + 1)));
  return updates;
}
}  // namespace

TEST(Perception, AnUnknownObstacleBecomesBoxesAfterConfirmation)
{
  auto p = pipeline();
  const auto updates = run(p, pallet(), 0.1, 2.5);
  EXPECT_TRUE(updates[10].boxes.empty());  // 1.1 s: still confirming
  const auto & last = updates.back();
  EXPECT_DOUBLE_EQ(last.t_scan_end, 2.5);
  ASSERT_FALSE(last.boxes.empty());
  EXPECT_LE(last.boxes.size(), 2u);
  for (const auto & point : pallet())
    EXPECT_TRUE(std::any_of(last.boxes.begin(), last.boxes.end(), [&](const mp::PerceivedBox & b) {
      return (point.array() >= b.box.lo.array()).all() && (point.array() <= b.box.hi.array()).all();
    }));
  EXPECT_EQ(last.unexplained, pallet().size());
  EXPECT_TRUE(last.tracks.empty());
}

TEST(Perception, KnownAndSelfPointsNeverBecomeBoxes)
{
  auto p = pipeline();
  std::vector<Vector3d> points;
  for (double x = 3.1; x <= 4.9; x += 0.1)
    for (double z = 0.2; z <= 1.8; z += 0.2) points.emplace_back(x, 2.9 + 0.01, z);  // the known wall's face, 1 cm off
  const std::size_t wall_points = points.size();
  const Eigen::Isometry3d panel = panel_in_map(kBase, pose("carry"));
  for (double u = -0.5; u <= 0.5; u += 0.1) points.push_back(panel * Vector3d(u, 0.0, 0.02));  // the carried panel
  const std::size_t panel_points = points.size() - wall_points;
  for (double x = 1.0; x <= 5.0; x += 0.5) points.emplace_back(x, -1.0, 0.01);  // the ground
  const auto updates = run(p, points, 0.1, 3.0);
  for (const auto & u : updates) EXPECT_TRUE(u.boxes.empty());
  EXPECT_EQ(updates.back().self_removed, panel_points);
  EXPECT_EQ(updates.back().known_removed, points.size() - panel_points);
  EXPECT_EQ(updates.back().unexplained, 0u);
  EXPECT_TRUE(p.layer().occupied().empty());
}

TEST(Perception, UpdateIsDeterministic)
{
  auto a = pipeline(), b = pipeline();
  auto points = pallet();
  points.emplace_back(-2.02, 1.02, 0.42);
  const auto ua = run(a, points, 0.1, 3.0), ub = run(b, points, 0.1, 3.0);
  ASSERT_EQ(ua.size(), ub.size());
  ASSERT_FALSE(ua.back().boxes.empty());
  for (size_t i = 0; i < ua.size(); ++i) {
    ASSERT_EQ(ua[i].boxes.size(), ub[i].boxes.size());
    for (size_t k = 0; k < ua[i].boxes.size(); ++k) {
      EXPECT_EQ(ua[i].boxes[k].name, ub[i].boxes[k].name);
      EXPECT_EQ((ua[i].boxes[k].box.lo - ub[i].boxes[k].box.lo).norm(), 0.0);
      EXPECT_EQ((ua[i].boxes[k].box.hi - ub[i].boxes[k].box.hi).norm(), 0.0);
    }
    EXPECT_EQ(ua[i].route.has_value(), ub[i].route.has_value());
    if (ua[i].route) EXPECT_EQ(*ua[i].route, *ub[i].route);
    EXPECT_EQ(ua[i].unexplained, ub[i].unexplained);
    EXPECT_GE(ua[i].compute_s, 0.0);
  }
}

TEST(Perception, RouteCellsAtMostEveryRoutePeriodAndOnlyOnChange)
{
  auto p = pipeline();
  const auto updates = run(p, pallet(), 0.1, 6.0);
  double last = -1.0;
  int routes = 0;
  for (const auto & u : updates) {
    if (!u.route) continue;
    ++routes;
    if (last >= 0.0) EXPECT_GE(u.t_scan_end - last, 0.5 - 1e-9);
    last = u.t_scan_end;
    EXPECT_GT(std::count(u.route->begin(), u.route->end(), mr::Cell::Occupied), 0);
  }
  EXPECT_GE(routes, 1);
  EXPECT_LE(routes, 2);  // the pallet's voxels confirm within a scan or two of each other, then nothing changes
}

TEST(Perception, WithoutARouteGridThereIsNoRouteLayer)
{
  auto p = pipeline(nullptr);
  const auto updates = run(p, pallet(), 0.1, 3.0);
  for (const auto & u : updates) EXPECT_FALSE(u.route.has_value());
  EXPECT_FALSE(updates.back().boxes.empty());  // the boxes do not need it
}

TEST(Perception, RefusesAnObservationThatDoesNotEndLater)
{
  auto p = pipeline();
  p.update(at(1.0, pallet(), 1));
  EXPECT_THROW(p.update(at(1.0, pallet(), 2)), std::invalid_argument);
  EXPECT_THROW(p.update(at(0.5, pallet(), 3)), std::invalid_argument);
  p.reset();
  p.update(at(0.5, pallet(), 1));  // a reset pipeline starts its clock again
  EXPECT_TRUE(p.layer().occupied().empty());
}

namespace
{
void expect_same_boxes(const mp::PerceptionUpdate & a, const mp::PerceptionUpdate & b)
{
  ASSERT_EQ(a.boxes.size(), b.boxes.size());
  for (std::size_t i = 0; i < a.boxes.size(); ++i) {
    EXPECT_EQ(a.boxes[i].name, b.boxes[i].name);
    EXPECT_EQ(a.boxes[i].box.lo, b.boxes[i].box.lo);
    EXPECT_EQ(a.boxes[i].box.hi, b.boxes[i].box.hi);
  }
}
}  // namespace

TEST(Perception, SkipsPointsThatAreNotFiniteOrFarOffTheMap)
{
  // A lidar driver may hand over a point that is not a number (no echo, a saturated one), or one absurdly far away.
  // Such a point is no return: the same scans with such points added give the same result
  auto clean = pipeline(), dirty = pipeline();
  const auto expected = run(clean, pallet(), 0.1, 2.5);
  ASSERT_FALSE(expected.back().boxes.empty());
  const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
  for (int k = 0; k < static_cast<int>(expected.size()); ++k) {
    auto o = at(0.1 + 0.1 * k, pallet(), k + 1);
    o.points.push_back({nan, 0.0f, 0.5f});
    o.points.push_back({2.0f, inf, 0.5f});
    o.points.push_back({2.0f, 0.0f, -inf});
    o.points.push_back({3.0e38f, 0.0f, 0.5f});
    o.points.push_back({2.0f, -1.0e12f, 0.5f});
    o.points.push_back({2.0f, 0.0f, 2.0e4f});
    o.batches[0].points += 6;
    o.rays += 6;
    const auto update = dirty.update(o);
    EXPECT_EQ(update.unexplained, expected[k].unexplained) << k;
    expect_same_boxes(update, expected[k]);
  }
}

TEST(Perception, EmptyScanChangesNothing)
{
  // A scan without a return (the lidar looks into the open, or a driver hands over an empty message) is no error and
  // leaves what was perceived as it is: without batches, and with one batch of no points
  auto p = pipeline();
  const auto before = run(p, pallet(), 0.1, 2.5).back();
  ASSERT_FALSE(before.boxes.empty());
  mr::LidarObservation none;
  none.scan = 100;
  none.t_start = 2.5;
  none.t_end = none.t_received = 2.6;
  const auto after = p.update(none);
  EXPECT_EQ(after.unexplained, 0u);
  expect_same_boxes(after, before);
  auto batch = at(2.7, {}, 101);
  expect_same_boxes(p.update(batch), before);
  // nor do more of them than the scans that clear a voxel seen through: no ray, nothing seen free
  for (int k = 0; k < 2 * mp::PerceptionConfig{}.clear_scans; ++k) {
    const auto update = p.update(at(2.8 + 0.1 * k, {}, 102 + k));
    EXPECT_EQ(update.unexplained, 0u);
    expect_same_boxes(update, before);
  }
}

TEST(Perception, RefusesAnObservationThatIsNotValidAndGoesOn)
{
  // A time, a sensor pose or a joint that is not finite, or a sensor far off the map, is the caller's error: the
  // observation is refused whole, and the pipeline is as it was (the next valid observation is taken)
  auto p = pipeline();
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const auto good = at(0.1, pallet(), 1);
  auto end = good;
  end.t_end = end.t_received = nan;  // on the first observation too
  EXPECT_THROW(p.update(end), std::invalid_argument);
  auto pose = good;
  pose.batches[0].sensor.x = nan;
  EXPECT_THROW(p.update(pose), std::invalid_argument);
  auto joint = good;
  joint.batches[0].robot.q[2] = nan;
  EXPECT_THROW(p.update(joint), std::invalid_argument);
  auto far = good;
  far.batches[0].sensor.y = 2.0 * mp::kMaxCoordinateM;
  EXPECT_THROW(p.update(far), std::invalid_argument);

  auto reference = pipeline();
  const auto expected = run(reference, pallet(), 0.1, 2.5);
  const auto got = run(p, pallet(), 0.1, 2.5);
  ASSERT_EQ(got.size(), expected.size());
  EXPECT_EQ(got.back().unexplained, expected.back().unexplained);
  expect_same_boxes(got.back(), expected.back());
}
