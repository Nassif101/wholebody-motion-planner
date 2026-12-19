#include "wholebody_ros/conversions.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#include <sensor_msgs/msg/point_field.hpp>

namespace wholebody::ros
{
namespace
{
constexpr std::int64_t kNano = 1000000000;

// A time or a duration message from seconds.
template<typename Message>
Message from_seconds(double seconds)
{
  const auto ns = static_cast<std::int64_t>(std::llround(std::max(0.0, seconds) * 1e9));
  Message m;
  m.sec = static_cast<std::int32_t>(ns / kNano);
  m.nanosec = static_cast<std::uint32_t>(ns % kNano);
  return m;
}

double heading(const geometry_msgs::msg::Quaternion & q)
{
  return std::atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z));
}

visualization_msgs::msg::Marker cube(const Box & box, const std::string & ns, int id)
{
  visualization_msgs::msg::Marker m;
  m.ns = ns;
  m.id = id;
  m.type = visualization_msgs::msg::Marker::CUBE;
  m.action = visualization_msgs::msg::Marker::ADD;
  m.pose.position.x = box.center.x();
  m.pose.position.y = box.center.y();
  m.pose.position.z = box.center.z();
  m.pose.orientation.z = std::sin(box.yaw / 2.0);
  m.pose.orientation.w = std::cos(box.yaw / 2.0);
  m.scale.x = box.size.x();
  m.scale.y = box.size.y();
  m.scale.z = box.size.z();
  // neither the test bed's orange for obstacles on the map nor its red for those off it
  m.color.r = 1.0F;
  m.color.g = ns == "workers" ? 0.1F : 0.9F;
  m.color.b = ns == "workers" ? 0.9F : 0.1F;
  m.color.a = 0.6F;
  return m;
}
}  // namespace

double seconds(const builtin_interfaces::msg::Time & stamp) { return stamp.sec + stamp.nanosec * 1e-9; }

builtin_interfaces::msg::Time to_stamp(double seconds)
{
  return from_seconds<builtin_interfaces::msg::Time>(seconds);
}

XYYaw planar(const geometry_msgs::msg::Pose & pose) { return {pose.position.x, pose.position.y, heading(pose.orientation)}; }

XYYaw planar(const geometry_msgs::msg::Transform & transform)
{
  return {transform.translation.x, transform.translation.y, heading(transform.rotation)};
}

XYYaw compose(const XYYaw & a_from_b, const XYYaw & pose)
{
  const double c = std::cos(a_from_b[2]), s = std::sin(a_from_b[2]);
  return {a_from_b[0] + c * pose[0] - s * pose[1], a_from_b[1] + s * pose[0] + c * pose[1],
          std::remainder(a_from_b[2] + pose[2], 2.0 * M_PI)};
}

bool arm_joints(const sensor_msgs::msg::JointState & message, const ArmJointNames & names, Vec6 & q, Vec6 & qd)
{
  Vec6 position, velocity;
  for (std::size_t i = 0; i < names.size(); ++i) {
    const auto found = std::find(message.name.begin(), message.name.end(), names[i]);
    const auto k = static_cast<std::size_t>(found - message.name.begin());
    if (found == message.name.end() || k >= message.position.size() || !std::isfinite(message.position[k])) return false;
    const auto row = static_cast<Eigen::Index>(i);
    position(row) = message.position[k];
    velocity(row) = k < message.velocity.size() && std::isfinite(message.velocity[k]) ? message.velocity[k] : 0.0;
  }
  q = position;
  qd = velocity;
  return true;
}

std::optional<routing::LidarObservation> to_observation(const sensor_msgs::msg::PointCloud2 & cloud,
                                                        const routing::SensorPose & sensor,
                                                        const routing::RobotConfiguration & robot, double t)
{
  if (cloud.is_bigendian) return std::nullopt;
  std::array<std::optional<std::uint64_t>, 3> offset;
  for (const auto & field : cloud.fields) {
    if (field.datatype != sensor_msgs::msg::PointField::FLOAT32) continue;
    if (field.name == "x") offset[0] = field.offset;
    if (field.name == "y") offset[1] = field.offset;
    if (field.name == "z") offset[2] = field.offset;
  }
  for (const auto & o : offset)
    if (!o || *o + sizeof(float) > cloud.point_step) return std::nullopt;
  // in 64 bits; with the bound on the points no sum below overflows
  const std::uint64_t row = static_cast<std::uint64_t>(cloud.width) * cloud.point_step;
  const std::uint64_t points = static_cast<std::uint64_t>(cloud.width) * cloud.height;
  if (points > static_cast<std::uint64_t>(std::numeric_limits<int>::max())) return std::nullopt;
  // one row may leave its row_step unset
  const std::uint64_t step = cloud.height > 1 ? cloud.row_step : row;
  if (points > 0 && (step < row || cloud.data.size() < (cloud.height - 1) * step + row)) return std::nullopt;

  routing::LidarObservation scan;
  scan.t_start = scan.t_end = scan.t_received = t;
  scan.rays = static_cast<int>(points);
  scan.points.reserve(points);
  for (std::uint64_t i = 0; i < points; ++i) {
    const std::uint8_t * at = cloud.data.data() + (i / cloud.width) * step + (i % cloud.width) * cloud.point_step;
    std::array<float, 3> p;
    for (std::size_t k = 0; k < 3; ++k) std::memcpy(&p[k], at + *offset[k], sizeof(float));
    if (!std::isfinite(p[0]) || !std::isfinite(p[1]) || !std::isfinite(p[2])) continue;
    if (p[0] == 0.0F && p[1] == 0.0F && p[2] == 0.0F) continue;
    scan.points.push_back(p);
  }
  scan.batches.push_back({t, 0, scan.points.size(), sensor, robot});
  return scan;
}

trajectory_msgs::msg::JointTrajectory to_joint_trajectory(const ArmTrajectory & trajectory,
                                                          const ArmJointNames & names, double clock_offset)
{
  trajectory_msgs::msg::JointTrajectory m;
  m.header.stamp = to_stamp(trajectory.start_time + clock_offset);
  m.joint_names.assign(names.begin(), names.end());
  for (const auto & p : trajectory.points) {
    trajectory_msgs::msg::JointTrajectoryPoint point;
    point.positions.assign(p.q.data(), p.q.data() + p.q.size());
    point.velocities.assign(p.v.data(), p.v.data() + p.v.size());
    point.time_from_start = from_seconds<builtin_interfaces::msg::Duration>(p.t);
    m.points.push_back(point);
  }
  return m;
}

nav_msgs::msg::Path to_path(const std::vector<XYYaw> & poses, const std::string & frame,
                            const builtin_interfaces::msg::Time & stamp)
{
  nav_msgs::msg::Path path;
  path.header.frame_id = frame;
  path.header.stamp = stamp;
  for (const XYYaw & p : poses) {
    geometry_msgs::msg::PoseStamped pose;
    pose.header = path.header;
    pose.pose.position.x = p[0];
    pose.pose.position.y = p[1];
    pose.pose.orientation.z = std::sin(p[2] / 2.0);
    pose.pose.orientation.w = std::cos(p[2] / 2.0);
    path.poses.push_back(pose);
  }
  return path;
}

visualization_msgs::msg::MarkerArray to_markers(const PerceivedWorld & world, const std::string & frame,
                                                const builtin_interfaces::msg::Time & stamp)
{
  visualization_msgs::msg::MarkerArray array;
  array.markers.emplace_back();
  array.markers.back().action = visualization_msgs::msg::Marker::DELETEALL;
  int id = 0;
  for (const Box & box : world.boxes) array.markers.push_back(cube(box, "boxes", id++));
  for (const Box & box : world.workers) array.markers.push_back(cube(box, "workers", id++));
  for (auto & marker : array.markers) {
    marker.header.frame_id = frame;
    marker.header.stamp = stamp;
  }
  return array;
}

visualization_msgs::msg::Marker to_marker(const hull_footprint::Payload & payload)
{
  visualization_msgs::msg::Marker m = cube({"payload", payload.center, payload.size}, "payload", 0);
  m.header.frame_id = payload.link;
  m.frame_locked = true;
  m.color.r = 0.85F;
  m.color.g = 0.72F;
  m.color.b = 0.5F;
  m.color.a = 1.0F;
  return m;
}
}  // namespace wholebody::ros
