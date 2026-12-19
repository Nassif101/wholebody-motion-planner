// The conversions between ROS messages and the planner's types, on messages a robot may send: joints in another order,
// clouds with other layouts, values that are missing or not finite.
#include <gtest/gtest.h>

#include <cmath>
#include <cstring>
#include <limits>

#include "wholebody_ros/conversions.hpp"

namespace wr = wholebody::ros;
using sensor_msgs::msg::PointField;

namespace
{
const float kNan = std::numeric_limits<float>::quiet_NaN();
const wr::ArmJointNames kArm = {"pan", "lift", "elbow", "wrist_1", "wrist_2", "wrist_3"};

// A little-endian cloud of float32 fields in the memory order `fields`; each point gives x, y, z.
sensor_msgs::msg::PointCloud2 cloud(const std::vector<std::string> & fields,
                                    const std::vector<std::array<float, 3>> & points)
{
  sensor_msgs::msg::PointCloud2 c;
  c.height = 1;
  c.width = static_cast<uint32_t>(points.size());
  c.point_step = static_cast<uint32_t>(4 * fields.size());
  c.row_step = c.point_step * c.width;
  c.data.resize(c.row_step);
  for (std::size_t f = 0; f < fields.size(); ++f) {
    PointField field;
    field.name = fields[f];
    field.offset = static_cast<uint32_t>(4 * f);
    field.datatype = PointField::FLOAT32;
    field.count = 1;
    c.fields.push_back(field);
    for (std::size_t i = 0; i < points.size(); ++i) {
      const float value = fields[f] == "x" ? points[i][0] : fields[f] == "y" ? points[i][1]
                          : fields[f] == "z" ? points[i][2] : 0.0F;
      std::memcpy(&c.data[i * c.point_step + 4 * f], &value, 4);
    }
  }
  return c;
}

wholebody::routing::SensorPose sensor() { return {1.0, 2.0, 0.5, 1.0, 0.0, 0.0, 0.0}; }
wholebody::routing::RobotConfiguration robot() { return {{1.0, 2.0, 0.3}, {0, 1, 2, 3, 4, 5}}; }

sensor_msgs::msg::JointState joints(const std::vector<std::string> & names, const std::vector<double> & position,
                                    const std::vector<double> & velocity)
{
  sensor_msgs::msg::JointState m;
  m.name = names;
  m.position = position;
  m.velocity = velocity;
  return m;
}
}  // namespace

TEST(Conversions, StampsKeepTheirNanoseconds)
{
  const auto stamp = wr::to_stamp(12.34);
  EXPECT_EQ(stamp.sec, 12);
  EXPECT_EQ(stamp.nanosec, 340000000u);
  EXPECT_DOUBLE_EQ(wr::seconds(stamp), 12.34);
  EXPECT_EQ(wr::to_stamp(0.9999999999).sec, 1) << "rounded to a whole second, not to 1e9 ns";
  EXPECT_EQ(wr::to_stamp(0.9999999999).nanosec, 0u);
  EXPECT_EQ(wr::seconds(wr::to_stamp(-1.0)), 0.0);
}

TEST(Conversions, ArmJointsAreReadByName)
{
  // the wheels first, then the arm joints from the wrist up
  const auto m = joints({"wheel_1", "wheel_2", "wrist_3", "wrist_2", "wrist_1", "elbow", "lift", "pan"},
                        {90, 91, 5, 4, 3, 2, 1, 0}, {9, 9, 0.5, 0.4, 0.3, 0.2, 0.1, 0.0});
  wholebody::Vec6 q, qd;
  ASSERT_TRUE(wr::arm_joints(m, kArm, q, qd));
  for (int i = 0; i < 6; ++i) {
    EXPECT_EQ(q(i), i);
    EXPECT_DOUBLE_EQ(qd(i), 0.1 * i);
  }
}

TEST(Conversions, AMessageWithoutEveryArmJointIsNotTaken)
{
  wholebody::Vec6 q = wholebody::Vec6::Constant(7.0), qd = wholebody::Vec6::Constant(8.0);
  const std::vector<std::string> all(kArm.begin(), kArm.end());
  EXPECT_FALSE(wr::arm_joints(joints({all.begin(), all.end() - 1}, {0, 1, 2, 3, 4}, {}), kArm, q, qd));
  EXPECT_FALSE(wr::arm_joints(joints(all, {0, 1, 2, 3, 4}, {}), kArm, q, qd)) << "a name without a position";
  EXPECT_FALSE(wr::arm_joints(joints(all, {0, 1, NAN, 3, 4, 5}, {}), kArm, q, qd));
  EXPECT_TRUE((q.array() == 7.0).all() && (qd.array() == 8.0).all()) << "left as they were";
  ASSERT_TRUE(wr::arm_joints(joints(all, {0, 1, 2, 3, 4, 5}, {1, NAN}), kArm, q, qd));
  EXPECT_EQ(qd(0), 1.0);
  EXPECT_TRUE((qd.tail<5>().array() == 0.0).all()) << "missing or not finite: at rest";
}

TEST(Conversions, PosesAreReadInThePlane)
{
  geometry_msgs::msg::Pose pose;
  pose.position.x = 1.0;
  pose.position.y = -2.0;
  pose.position.z = 9.0;
  pose.orientation.z = std::sin(0.4);
  pose.orientation.w = std::cos(0.4);
  const wholebody::XYYaw p = wr::planar(pose);
  EXPECT_DOUBLE_EQ(p[0], 1.0);
  EXPECT_DOUBLE_EQ(p[1], -2.0);
  EXPECT_NEAR(p[2], 0.8, 1e-12);
  // a frame at (1, 2) turned left: 1 m ahead in it is 1 m up in the outer one
  const wholebody::XYYaw q = wr::compose({1.0, 2.0, M_PI / 2}, {1.0, 0.0, 0.25});
  EXPECT_NEAR(q[0], 1.0, 1e-12);
  EXPECT_NEAR(q[1], 3.0, 1e-12);
  EXPECT_NEAR(q[2], M_PI / 2 + 0.25, 1e-12);
  EXPECT_NEAR(wr::compose({0, 0, 3.0}, {0, 0, 1.0})[2], 4.0 - 2 * M_PI, 1e-12) << "the heading stays in (-pi, pi]";
}

TEST(Conversions, ACloudInAnotherFieldOrderIsReadByName)
{
  const auto c = cloud({"y", "z", "x", "intensity"}, {{1, 2, 3}, {0, 0, 0}, {kNan, 1, 1}, {4, 5, 6}});
  const auto scan = wr::to_observation(c, sensor(), robot(), 7.5);
  ASSERT_TRUE(scan);
  EXPECT_EQ(scan->rays, 4) << "returns and rays without one";
  ASSERT_EQ(scan->points.size(), 2u);
  EXPECT_EQ(scan->points[0], (std::array<float, 3>{1, 2, 3}));
  EXPECT_EQ(scan->points[1], (std::array<float, 3>{4, 5, 6}));
  EXPECT_EQ(scan->t_start, 7.5);
  EXPECT_EQ(scan->t_end, 7.5);
  ASSERT_EQ(scan->batches.size(), 1u);
  EXPECT_EQ(scan->batches[0].t, 7.5);
  EXPECT_EQ(scan->batches[0].first_point, 0u);
  EXPECT_EQ(scan->batches[0].points, 2u);
  EXPECT_EQ(scan->batches[0].sensor.z, 0.5);
  EXPECT_EQ(scan->batches[0].robot.q[5], 5.0);
  EXPECT_NO_THROW(wholebody::routing::validate(*scan));
}

TEST(Conversions, AnOrganizedCloudIsReadWithItsRowPadding)
{
  // two rows of one point, each row 4 bytes longer than its point
  auto c = cloud({"x", "y", "z"}, {{1, 2, 3}, {4, 5, 6}});
  std::vector<uint8_t> padded(2 * 16, 0);
  std::memcpy(&padded[0], &c.data[0], 12);
  std::memcpy(&padded[16], &c.data[12], 12);
  c.data = padded;
  c.height = 2;
  c.width = 1;
  c.row_step = 16;
  const auto scan = wr::to_observation(c, sensor(), robot(), 1.0);
  ASSERT_TRUE(scan);
  ASSERT_EQ(scan->points.size(), 2u);
  EXPECT_EQ(scan->points[1], (std::array<float, 3>{4, 5, 6}));
}

TEST(Conversions, AnEmptyCloudIsAScanWithoutReturns)
{
  const auto scan = wr::to_observation(cloud({"x", "y", "z"}, {}), sensor(), robot(), 1.0);
  ASSERT_TRUE(scan);
  EXPECT_EQ(scan->rays, 0);
  EXPECT_NO_THROW(wholebody::routing::validate(*scan));
}

TEST(Conversions, AMalformedCloudIsRefusedNotRead)
{
  const auto good = cloud({"x", "y", "z"}, {{1, 2, 3}, {4, 5, 6}});
  ASSERT_TRUE(wr::to_observation(good, sensor(), robot(), 1.0));
  const auto refused = [](const sensor_msgs::msg::PointCloud2 & c) {
    return !wr::to_observation(c, sensor(), robot(), 1.0).has_value();
  };
  EXPECT_TRUE(refused(cloud({"x", "y", "intensity"}, {{1, 2, 3}}))) << "no z";
  auto c = good;
  c.fields[0].datatype = PointField::FLOAT64;
  EXPECT_TRUE(refused(c)) << "a float64 x";
  c = good;
  c.is_bigendian = true;
  EXPECT_TRUE(refused(c));
  c = good;
  c.data.pop_back();
  EXPECT_TRUE(refused(c)) << "one byte short";
  c = good;
  c.width = 0xFFFFFFFF;
  c.height = 0xFFFFFFFF;
  EXPECT_TRUE(refused(c)) << "a size that overflows";
  c = good;
  c.fields[2].offset = 10;
  EXPECT_TRUE(refused(c)) << "z reaches over the point's end";
  c = good;
  c.fields[2].offset = 0xFFFFFFFE;
  EXPECT_TRUE(refused(c)) << "an offset that overflows";
  c = good;
  c.height = 2;
  c.width = 1;
  c.row_step = 8;
  EXPECT_TRUE(refused(c)) << "rows shorter than their points";
  c = good;
  c.row_step = 0;
  EXPECT_FALSE(refused(c)) << "a single row may leave its step unset";
}

TEST(Conversions, AnArmTrajectoryKeepsItsTimes)
{
  wholebody::ArmTrajectory trajectory;
  trajectory.start_time = 2.5;
  wholebody::Vec6 q, v;
  q << 1, 2, 3, 4, 5, 6;
  v << 0.1, 0.2, 0.3, 0.4, 0.5, 0.6;
  trajectory.points.push_back({0.05, q, v});
  trajectory.points.push_back({1.25, 2 * q, wholebody::Vec6::Zero()});
  const auto m = wr::to_joint_trajectory(trajectory, kArm, 100.0);
  EXPECT_DOUBLE_EQ(wr::seconds(m.header.stamp), 102.5);
  EXPECT_EQ(m.joint_names, std::vector<std::string>(kArm.begin(), kArm.end()));
  ASSERT_EQ(m.points.size(), 2u);
  EXPECT_EQ(m.points[0].time_from_start.nanosec, 50000000u);
  EXPECT_EQ(m.points[1].time_from_start.sec, 1);
  EXPECT_EQ(m.points[1].time_from_start.nanosec, 250000000u);
  EXPECT_EQ(m.points[0].positions, (std::vector<double>{1, 2, 3, 4, 5, 6}));
  EXPECT_EQ(m.points[0].velocities, (std::vector<double>{0.1, 0.2, 0.3, 0.4, 0.5, 0.6}));
}

TEST(Conversions, APathHasItsPosesInTheFrame)
{
  const auto path = wr::to_path({{0, 0, 0}, {1, 2, M_PI / 2}}, "map", wr::to_stamp(3.0));
  EXPECT_EQ(path.header.frame_id, "map");
  ASSERT_EQ(path.poses.size(), 2u);
  EXPECT_EQ(path.poses[1].header.frame_id, "map");
  EXPECT_EQ(path.poses[1].pose.position.y, 2.0);
  EXPECT_NEAR(wr::planar(path.poses[1].pose)[2], M_PI / 2, 1e-12);
  EXPECT_TRUE(wr::to_path({}, "map", wr::to_stamp(0.0)).poses.empty());
}

TEST(Conversions, ThePayloadMovesWithItsLink)
{
  const auto m = wr::to_marker(hull_footprint::Payload{"tool0", {1.2, 1.0, 0.04}, {0.0, 0.1, 0.035}});
  EXPECT_EQ(m.header.frame_id, "tool0");
  EXPECT_TRUE(m.frame_locked);
  EXPECT_EQ(m.scale.y, 1.0);
  EXPECT_EQ(m.pose.position.y, 0.1);
  EXPECT_EQ(m.pose.orientation.w, 1.0);
}

TEST(Conversions, MarkersStartByDeletingTheLastOnes)
{
  using visualization_msgs::msg::Marker;
  wholebody::PerceivedWorld world;
  world.boxes.push_back({"box", {1, 2, 0.5}, {1.2, 0.8, 1.0}});
  world.workers.push_back({"track", {3, 4, 0.9}, {0.5, 0.5, 1.8}});
  const auto markers = wr::to_markers(world, "map", wr::to_stamp(1.0)).markers;
  ASSERT_EQ(markers.size(), 3u);
  EXPECT_EQ(markers[0].action, Marker::DELETEALL);
  EXPECT_EQ(markers[1].ns, "boxes");
  EXPECT_EQ(markers[1].type, Marker::CUBE);
  EXPECT_EQ(markers[1].scale.x, 1.2);
  EXPECT_EQ(markers[1].pose.position.z, 0.5);
  EXPECT_GT(markers[1].color.a, 0.0F);
  EXPECT_EQ(markers[2].ns, "workers");
  EXPECT_EQ(markers[2].header.frame_id, "map");
  EXPECT_EQ(wr::to_markers({}, "map", wr::to_stamp(1.0)).markers.size(), 1u) << "nothing perceived: the old ones go";
}
