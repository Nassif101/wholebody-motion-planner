// The self-filter.
#include <gtest/gtest.h>

#include "support.hpp"

using namespace perception_test;
using Eigen::Vector3d;

namespace
{
const mr::Pose2 kBase{1.0, 2.0, 0.7};

// A sensor pose that is neither at the origin nor axis-aligned, so the frames matter.
Eigen::Isometry3d a_sensor()
{
  Eigen::Isometry3d t = Eigen::Isometry3d::Identity();
  t.translation() = Vector3d(1.2, 2.1, 0.9);
  t.linear() = (Eigen::AngleAxisd(0.4, Vector3d::UnitZ()) * Eigen::AngleAxisd(-0.2, Vector3d::UnitY())).toRotationMatrix();
  return t;
}

// Points on both large faces of the panel (1.2 x 1.2 x 0.04 m), in the map frame.
std::vector<Vector3d> panel_face_points(const mr::Pose2 & base, const std::array<double, 6> & q)
{
  const Eigen::Isometry3d panel = panel_in_map(base, q);
  std::vector<Vector3d> points;
  for (double u = -0.55; u <= 0.56; u += 0.11)
    for (double v = -0.55; v <= 0.56; v += 0.11)
      for (double w : {-0.02, 0.02}) points.push_back(panel * Vector3d(u, v, w));
  return points;
}
}  // namespace

TEST(ToMapPoints, AppliesEachBatchsSensorPose)
{
  const Vector3d a(3.0, -1.0, 0.5), b(-2.0, 4.0, 1.5);
  Eigen::Isometry3d other = a_sensor();
  other.translation() += Vector3d(0.3, 0.0, 0.0);
  const auto o = observation({{0.00, a_sensor(), kBase, pose("carry"), {a}}, {0.05, other, kBase, pose("carry"), {b, a}}});
  const mp::ScanPoints points = mp::to_map_points(o);
  ASSERT_EQ(points.size(), 3u);
  EXPECT_LT((points.points[0] - a).norm(), 1e-5);  // float points
  EXPECT_LT((points.points[1] - b).norm(), 1e-5);
  EXPECT_LT((points.points[2] - a).norm(), 1e-5);
  EXPECT_LT((points.origins[0] - a_sensor().translation()).norm(), 1e-12);
  EXPECT_LT((points.origins[2] - other.translation()).norm(), 1e-12);
  EXPECT_DOUBLE_EQ(points.t[0], 0.00);
  EXPECT_DOUBLE_EQ(points.t[1], 0.05);
  EXPECT_EQ(points.batch[0], 0u);
  EXPECT_EQ(points.batch[2], 1u);
}

TEST(ErasePoints, KeepsTheAlignment)
{
  const auto o = observation({{0.0, a_sensor(), kBase, pose("carry"), {Vector3d(1, 0, 0), Vector3d(2, 0, 0), Vector3d(3, 0, 0)}}});
  mp::ScanPoints points = mp::to_map_points(o);
  EXPECT_EQ(mp::erase_points(points, {false, true, false}), 1u);
  ASSERT_EQ(points.size(), 2u);
  EXPECT_NEAR(points.points[1].x(), 3.0, 1e-5);
  EXPECT_EQ(points.origins.size(), 2u);
  EXPECT_EQ(points.t.size(), 2u);
  EXPECT_EQ(points.batch.size(), 2u);
}

TEST(SelfFilter, DropsPointsOnThePanel)
{
  const auto on_panel = panel_face_points(kBase, pose("carry"));
  const auto o = observation({{0.0, a_sensor(), kBase, pose("carry"), on_panel}});
  mp::ScanPoints points = mp::to_map_points(o);
  EXPECT_EQ(self_filter().apply(o, points), on_panel.size());
  EXPECT_EQ(points.size(), 0u);
}

TEST(SelfFilter, KeepsAnObstacleInFrontOfThePanel)
{
  const Eigen::Isometry3d panel = panel_in_map(kBase, pose("carry"));
  // 0.10 m off the panel's face along its normal, beyond its edge by 0.10 m in the plane: clear of the arm too
  const std::vector<Vector3d> near = {panel * Vector3d(0.70, 0.0, 0.0), panel * Vector3d(0.0, 0.70, 0.0),
                                      panel * Vector3d(0.70, 0.70, 0.12)};
  const auto o = observation({{0.0, a_sensor(), kBase, pose("carry"), near}});
  mp::ScanPoints points = mp::to_map_points(o);
  EXPECT_EQ(self_filter().apply(o, points), 0u);
  EXPECT_EQ(points.size(), near.size());
}

TEST(SelfFilter, TheToleranceGrowsThePrimitives)
{
  const Eigen::Isometry3d panel = panel_in_map(kBase, pose("carry"));
  const std::vector<Vector3d> just_outside = {panel * Vector3d(0.62, 0.0, 0.0)};  // 0.02 m beyond the 0.60 m half width
  const auto o = observation({{0.0, a_sensor(), kBase, pose("carry"), just_outside}});
  mp::ScanPoints with_tolerance = mp::to_map_points(o), without = mp::to_map_points(o);
  EXPECT_EQ(self_filter(0.03).apply(o, with_tolerance), 1u);
  EXPECT_EQ(self_filter(0.01).apply(o, without), 0u);
}

TEST(SelfFilter, DropsPointsOnTheBaseAndTheArm)
{
  // the centre of every primitive at the carry pose is inside the robot
  const auto primitives = mg::load_primitives(urdf_text(), wholebody::mpc::payload_from_json(payload_json()));
  std::vector<Vector3d> centres;
  for (const auto & primitive : primitives)
    centres.push_back(base_pose(kBase) * kinematics()->link_pose(primitive.link, joint_map(pose("carry"))) *
                      primitive.pose.translation());
  const auto o = observation({{0.0, a_sensor(), kBase, pose("carry"), centres}});
  mp::ScanPoints points = mp::to_map_points(o);
  EXPECT_EQ(self_filter().apply(o, points), centres.size());
}

TEST(SelfFilter, UsesEachBatchsConfiguration)
{
  // the arm pans by 1.2 rad between two batches of one scan (a real Mid-360 sweeps: motion distortion); the panel
  // stands on edge (vertical_carry), so the pan carries it away (a level panel would turn nearly onto itself)
  const std::array<double, 6> q0 = pose("vertical_carry");
  std::array<double, 6> q1 = q0;
  q1[0] += 1.2;
  const auto panel0 = panel_face_points(kBase, q0), panel1 = panel_face_points(kBase, q1);
  // each batch measured its own panel
  const auto own = observation({{0.00, a_sensor(), kBase, q0, panel0}, {0.05, a_sensor(), kBase, q1, panel1}});
  mp::ScanPoints points = mp::to_map_points(own);
  EXPECT_EQ(self_filter().apply(own, points), panel0.size() + panel1.size());
  // the other batch's panel pose explains only the points near the pan axis: a filter that posed every batch at one
  // configuration (the last, say) would remove all of batch 0's points here and none in `own`'s first batch
  const auto crossed = observation({{0.00, a_sensor(), kBase, q0, panel1}, {0.05, a_sensor(), kBase, q1, panel0}});
  mp::ScanPoints crossed_points = mp::to_map_points(crossed);
  const std::size_t removed = self_filter().apply(crossed, crossed_points);
  EXPECT_LT(removed, (panel0.size() + panel1.size()) / 2);
  EXPECT_GT(crossed_points.size(), 0u);
}

TEST(SelfFilter, RefusesABatchIndexOutsideTheObservation)
{
  const auto o = observation({{0.0, a_sensor(), kBase, pose("carry"), {Vector3d(5, 5, 1)}}});
  mp::ScanPoints points = mp::to_map_points(o);
  points.batch[0] = 7;
  EXPECT_THROW(self_filter().apply(o, points), std::invalid_argument);
}
