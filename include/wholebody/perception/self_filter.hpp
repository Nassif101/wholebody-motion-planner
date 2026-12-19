#pragma once
// The self-filter: the robot's and the carried panel's own lidar returns are removed geometrically, from the collision
// primitives posed at each acquisition batch's measured configuration (the base pose and the joint encoders at that
// batch's time). No simulator hit classes.
#include <array>
#include <memory>
#include <string>
#include <vector>

#include "hull_footprint/projection.hpp"
#include "hull_footprint/robot_model.hpp"
#include "wholebody/perception/types.hpp"

namespace wholebody::perception
{
class SelfFilter
{
public:
  // `primitives`: hull_footprint::load_primitives (the payload box included when carried); `kinematics`: the same URDF
  // and payload; `joint_names`: the arm joints in RobotConfiguration::q's order.
  SelfFilter(std::vector<hull_footprint::Primitive> primitives,
             std::shared_ptr<const hull_footprint::FootprintProjector> kinematics,
             std::array<std::string, 6> joint_names, double tolerance_m);
  // Removes the points inside any primitive, grown by the tolerance, posed at the point's batch configuration
  // (`points.batch` indexes `observation.batches`); returns the count removed. std::invalid_argument when a point's
  // batch index is outside the observation.
  std::size_t apply(const wholebody::routing::LidarObservation & observation, ScanPoints & points) const;

private:
  std::vector<hull_footprint::Primitive> primitives_;
  std::shared_ptr<const hull_footprint::FootprintProjector> kinematics_;
  std::array<std::string, 6> joint_names_;
  double tolerance_;
  std::vector<std::string> links_;        // the primitives' distinct links
  std::vector<std::size_t> link_of_;      // per primitive: its link's index in links_
  std::vector<double> radius_;            // per primitive: its bounding sphere's radius, the tolerance included
};
}  // namespace wholebody::perception
