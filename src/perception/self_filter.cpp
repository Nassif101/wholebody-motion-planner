#include "wholebody/perception/self_filter.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <Eigen/Geometry>

namespace wholebody::perception
{
namespace mg = hull_footprint;
namespace mr = wholebody::routing;

SelfFilter::SelfFilter(std::vector<mg::Primitive> primitives, std::shared_ptr<const mg::FootprintProjector> kinematics,
                       std::array<std::string, 6> joint_names, double tolerance_m)
: primitives_(std::move(primitives)), kinematics_(std::move(kinematics)), joint_names_(std::move(joint_names)),
  tolerance_(tolerance_m)
{
  if (!kinematics_) throw std::invalid_argument("SelfFilter: no kinematics");
  if (!std::isfinite(tolerance_) || tolerance_ < 0.0) throw std::invalid_argument("SelfFilter: tolerance >= 0");
  for (const mg::Primitive & primitive : primitives_) {
    auto link = std::find(links_.begin(), links_.end(), primitive.link);
    if (link == links_.end()) link = links_.insert(links_.end(), primitive.link);
    link_of_.push_back(static_cast<std::size_t>(link - links_.begin()));
    const double radius = primitive.shape == mg::Shape::Box ? primitive.dims.norm()
                                                            : std::hypot(primitive.dims.x(), primitive.dims.y());
    radius_.push_back(radius + tolerance_);
  }
}

namespace
{
bool same(const mr::RobotConfiguration & a, const mr::RobotConfiguration & b)
{
  return a.base.x == b.base.x && a.base.y == b.base.y && a.base.yaw == b.base.yaw && a.q == b.q;
}

// The primitives of one configuration: map -> primitive transforms, their centres in the map frame and a sphere around
// the whole robot (points outside it are kept without a primitive test).
struct Posed
{
  std::vector<Eigen::Isometry3d> map_to_primitive;
  std::vector<Eigen::Vector3d> centre;
  Eigen::Vector3d robot_centre = Eigen::Vector3d::Zero();
  double robot_radius = 0.0;
};
}  // namespace

std::size_t SelfFilter::apply(const mr::LidarObservation & observation, ScanPoints & points) const
{
  std::vector<Posed> posed(observation.batches.size());
  std::vector<bool> ready(observation.batches.size(), false);
  const auto pose_batch = [&](std::size_t b) {
    const mr::RobotConfiguration & robot = observation.batches[b].robot;
    // consecutive batches of a robot at rest (or an instant scan's one batch) share the pose
    if (b > 0 && ready[b - 1] && same(robot, observation.batches[b - 1].robot)) {
      posed[b] = posed[b - 1];
      ready[b] = true;
      return;
    }
    Eigen::Isometry3d map_to_base = Eigen::Isometry3d::Identity();
    map_to_base.translation() = Eigen::Vector3d(robot.base.x, robot.base.y, 0.0);
    map_to_base.linear() = Eigen::AngleAxisd(robot.base.yaw, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    mg::JointMap joints;
    for (std::size_t i = 0; i < joint_names_.size(); ++i) joints[joint_names_[i]] = robot.q[i];
    std::vector<Eigen::Isometry3d> link_in_map;
    link_in_map.reserve(links_.size());
    for (const std::string & link : links_) link_in_map.push_back(map_to_base * kinematics_->link_pose(link, joints));
    Posed & out = posed[b];
    out.robot_centre = map_to_base.translation();
    for (std::size_t i = 0; i < primitives_.size(); ++i) {
      const Eigen::Isometry3d primitive_in_map = link_in_map[link_of_[i]] * primitives_[i].pose;
      out.map_to_primitive.push_back(primitive_in_map.inverse());
      out.centre.push_back(primitive_in_map.translation());
      out.robot_radius = std::max(out.robot_radius, (primitive_in_map.translation() - out.robot_centre).norm() + radius_[i]);
    }
    ready[b] = true;
  };

  std::vector<bool> remove(points.size(), false);
  for (std::size_t i = 0; i < points.size(); ++i) {
    const std::size_t b = points.batch[i];
    if (b >= observation.batches.size()) throw std::invalid_argument("SelfFilter: a point's batch is outside the observation");
    if (!ready[b]) pose_batch(b);
    const Posed & robot = posed[b];
    const Eigen::Vector3d & p = points.points[i];
    if ((p - robot.robot_centre).squaredNorm() > robot.robot_radius * robot.robot_radius) continue;
    for (std::size_t k = 0; k < primitives_.size(); ++k) {
      if ((p - robot.centre[k]).squaredNorm() > radius_[k] * radius_[k]) continue;
      const Eigen::Vector3d local = robot.map_to_primitive[k] * p;
      const Eigen::Vector3d & dims = primitives_[k].dims;
      const bool inside = primitives_[k].shape == mg::Shape::Box
        ? std::abs(local.x()) <= dims.x() + tolerance_ && std::abs(local.y()) <= dims.y() + tolerance_ &&
            std::abs(local.z()) <= dims.z() + tolerance_
        : std::hypot(local.x(), local.y()) <= dims.x() + tolerance_ && std::abs(local.z()) <= dims.y() + tolerance_;
      if (inside) {
        remove[i] = true;
        break;
      }
    }
  }
  return erase_points(points, remove);
}
}  // namespace wholebody::perception
