#pragma once
// Test helpers: the robot's model from the repository's URDF and payload, and synthetic observations.
#include <array>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include <Eigen/Geometry>

#include "hull_footprint/projection.hpp"
#include "hull_footprint/robot_model.hpp"
#include "wholebody/json.hpp"
#include "wholebody/mpc/payload.hpp"
#include "wholebody/paths.hpp"
#include "wholebody/perception/self_filter.hpp"
#include "wholebody/perception/types.hpp"

namespace perception_test
{
namespace mg = hull_footprint;
namespace mr = wholebody::routing;
namespace mp = wholebody::perception;

inline std::string read_file(const std::string & path)
{
  std::ifstream in(path);
  std::stringstream s;
  s << in.rdbuf();
  return s.str();
}
inline const wholebody::Json & payload_json()
{
  static const auto json = wholebody::Json::parse(read_file(wholebody::share_dir() + "/robot/payload.json"));
  return json;
}
inline const std::string & urdf_text()
{
  static const std::string text = read_file(wholebody::share_dir() + "/robot/mobile_manipulator.urdf");
  return text;
}
inline const std::array<std::string, 6> kJoints = {"shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
                                                   "wrist_1_joint",      "wrist_2_joint",       "wrist_3_joint"};
inline std::array<double, 6> pose(const std::string & name)
{
  std::array<double, 6> q{};
  const auto & values = payload_json().at("poses_rad").at(name);
  for (int i = 0; i < 6; ++i) q[i] = values.at(i).get<double>();
  return q;
}
inline std::shared_ptr<const mg::FootprintProjector> kinematics()
{
  static const auto projector = std::make_shared<const mg::FootprintProjector>(urdf_text(), wholebody::mpc::payload_from_json(payload_json()));
  return projector;
}
inline mp::SelfFilter self_filter(double tolerance_m = 0.03)
{
  return mp::SelfFilter(mg::load_primitives(urdf_text(), wholebody::mpc::payload_from_json(payload_json())), kinematics(), kJoints, tolerance_m);
}
inline mg::JointMap joint_map(const std::array<double, 6> & q)
{
  mg::JointMap joints;
  for (int i = 0; i < 6; ++i) joints[kJoints[i]] = q[i];
  return joints;
}
inline Eigen::Isometry3d base_pose(const mr::Pose2 & base)
{
  Eigen::Isometry3d t = Eigen::Isometry3d::Identity();
  t.translation() = Eigen::Vector3d(base.x, base.y, 0.0);
  t.linear() = Eigen::AngleAxisd(base.yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
  return t;
}
// The panel's pose in the map frame for a base pose and arm configuration.
inline Eigen::Isometry3d panel_in_map(const mr::Pose2 & base, const std::array<double, 6> & q)
{
  return base_pose(base) * kinematics()->payload_pose(joint_map(q)).value();
}

// One batch of an observation under construction: its time, sensor pose, robot configuration and its points given in
// the MAP frame (the builder turns them into the sensor frame, as a lidar would have measured them).
struct BatchSpec
{
  double t = 0.0;
  Eigen::Isometry3d sensor = Eigen::Isometry3d::Identity();  // sensor -> map
  mr::Pose2 base;
  std::array<double, 6> q{};
  std::vector<Eigen::Vector3d> map_points;
};
inline mr::LidarObservation observation(const std::vector<BatchSpec> & batches)
{
  mr::LidarObservation o;
  o.scan = 1;
  o.t_start = batches.front().t;
  o.t_end = batches.back().t;
  o.t_received = o.t_end;
  for (const auto & spec : batches) {
    mr::ObservationBatch batch;
    batch.t = spec.t;
    batch.first_point = o.points.size();
    batch.points = spec.map_points.size();
    const Eigen::Quaterniond rotation(spec.sensor.linear());
    batch.sensor = {spec.sensor.translation().x(), spec.sensor.translation().y(), spec.sensor.translation().z(),
                    rotation.w(), rotation.x(), rotation.y(), rotation.z()};
    batch.robot.base = spec.base;
    batch.robot.q = spec.q;
    for (const auto & p : spec.map_points) {
      const Eigen::Vector3d local = spec.sensor.inverse() * p;
      o.points.push_back({static_cast<float>(local.x()), static_cast<float>(local.y()), static_cast<float>(local.z())});
    }
    o.rays += static_cast<int>(spec.map_points.size());
    o.batches.push_back(batch);
  }
  return o;
}
}  // namespace perception_test
