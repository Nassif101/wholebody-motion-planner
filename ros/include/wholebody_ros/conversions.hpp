#pragma once
// Between ROS messages and the planner's types. Plain functions: no node, no topics.
#include <array>
#include <optional>
#include <string>
#include <vector>

#include <builtin_interfaces/msg/duration.hpp>
#include <builtin_interfaces/msg/time.hpp>
#include <geometry_msgs/msg/pose.hpp>
#include <geometry_msgs/msg/transform.hpp>
#include <nav_msgs/msg/path.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <trajectory_msgs/msg/joint_trajectory.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include "hull_footprint/robot_model.hpp"
#include "wholebody/planner.hpp"
#include "wholebody/robot.hpp"
#include "wholebody/routing/observation.hpp"

namespace wholebody::ros
{
using ArmJointNames = std::array<std::string, 6>;  // in the planner's order: shoulder pan ... wrist 3

double seconds(const builtin_interfaces::msg::Time & stamp);
builtin_interfaces::msg::Time to_stamp(double seconds);  // 0 for a negative time

XYYaw planar(const geometry_msgs::msg::Pose & pose);  // x, y and the heading of its x axis
XYYaw planar(const geometry_msgs::msg::Transform & transform);
// A pose given in frame b, in frame a: `a_from_b` is b's pose in a.
XYYaw compose(const XYYaw & a_from_b, const XYYaw & pose);

// The six arm joints of `message`, found by name. False, and q and qd left as they were, when a joint or its position
// is missing or a position is not finite. A velocity that is missing or not finite is 0.
bool arm_joints(const sensor_msgs::msg::JointState & message, const ArmJointNames & names, Vec6 & q, Vec6 & qd);

// A cloud as one scan measured at the instant `t` (the robot's clock) from `sensor`, with the robot in `robot`. Its
// points keep their order; a point at the origin (a ray without a return) or not finite is left out and counted in
// `rays` alone. nullopt for a cloud that cannot be read: without float32 fields x, y and z inside its point step,
// big-endian, or with less data than its header says.
std::optional<routing::LidarObservation> to_observation(const sensor_msgs::msg::PointCloud2 & cloud,
                                                        const routing::SensorPose & sensor,
                                                        const routing::RobotConfiguration & robot, double t);

// The trajectory for the arm's controller, stamped with its start time plus `clock_offset` (the ROS time at which the
// robot's clock read 0).
trajectory_msgs::msg::JointTrajectory to_joint_trajectory(const ArmTrajectory & trajectory,
                                                          const ArmJointNames & names, double clock_offset);

nav_msgs::msg::Path to_path(const std::vector<XYYaw> & poses, const std::string & frame,
                            const builtin_interfaces::msg::Time & stamp);

// One marker that deletes the last ones, then a cube per perceived box (yellow, namespace "boxes") and per worker
// (magenta, "workers").
visualization_msgs::msg::MarkerArray to_markers(const PerceivedWorld & world, const std::string & frame,
                                                const builtin_interfaces::msg::Time & stamp);

// The carried payload as a box in the frame of the link it is fixed to, which it moves with.
visualization_msgs::msg::Marker to_marker(const hull_footprint::Payload & payload);
}  // namespace wholebody::ros
