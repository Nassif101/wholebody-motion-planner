#pragma once
// The robot's known map: the boxes the planners plan against, in the map frame. A known map and an accurate pose are
// required inputs; what is not on the map comes from the lidar perception.
#include <array>
#include <string>
#include <vector>

#include <Eigen/Core>

namespace wholebody
{
using XYYaw = std::array<double, 3>;  // a planar pose: x, y (m), yaw (rad)
using Vec6 = Eigen::Matrix<double, 6, 1>;

// Box in the map frame: centre, full size along its own axes, and the orientation of those axes as fixed-axis
// roll, pitch, yaw (rad): R = Rz(yaw) Ry(pitch) Rx(roll), the box turned about its centre. Site boxes are usually
// upright (roll = pitch = 0); a sloping beam or a leaning gap is not.
struct Box
{
  std::string name;
  Eigen::Vector3d center;
  Eigen::Vector3d size;
  double yaw = 0.0;
  double roll = 0.0, pitch = 0.0;
};
// Whether the box leaves the upright (roll or pitch set). Upright boxes keep the planners' yaw-only arithmetic.
bool tilted(const Box & box);
// The box's axes in the map frame. Upright: exactly AngleAxisd(yaw, UnitZ); tilted: Rz(yaw) Ry(pitch) Rx(roll).
Eigen::Matrix3d rotation(const Box & box);
// The box's axis-aligned half size in the map frame: |R| size / 2.
Eigen::Vector3d half_extent(const Box & box);
// The boxes of a boxes file: frame_id map, then boxes {name, center [x, y, z], size [x, y, z], yaw, roll, pitch}, the
// angles optional (0).
std::vector<Box> load_boxes(const std::string & yaml_path);

struct KnownMap
{
  std::vector<Box> boxes;  // everything on the robot's map: the route planner's grid, the medium planner's and MPC's world
  // A map YAML (trinary PGM, 0.05 m) for the route planner that already holds the first `route_map_boxes` boxes; the
  // others are rasterized into it. Empty: every box rasterized into a grid over the boxes' extent plus 2 m (a goal
  // beyond it is outside the map).
  std::string route_map;
  std::size_t route_map_boxes = 0;
};
}  // namespace wholebody
