#pragma once
// Map subtraction: a return within a tolerance of the known world (the known boxes and the ground) is explained by the
// map and removed; what remains is what the map does not contain. The known world stays the truth the planners plan
// against: a known box that really stands up to the tolerance away from its mapped place is not seen as displaced.
#include <cstdint>
#include <vector>

#include "wholebody/known_map.hpp"
#include "wholebody/perception/types.hpp"

namespace wholebody::perception
{
class MapSubtraction
{
public:
  MapSubtraction(std::vector<wholebody::Box> known, double tolerance_m, double ground_z = 0.0);
  // The distance to the nearest known box (0 inside one) or to the ground plane, whichever is smaller.
  double distance(const Eigen::Vector3d & p) const;
  // Removes the points with distance <= tolerance; returns the count removed.
  std::size_t apply(ScanPoints & points) const;

private:
  struct Known
  {
    Eigen::Vector3d center, half;
    double cos_yaw, sin_yaw;
    // a tilted box (roll or pitch set): its axes in the map frame, used instead of the yaw
    bool tilted = false;
    Eigen::Matrix3d rotation = Eigen::Matrix3d::Identity();
  };
  bool explained(const Eigen::Vector3d & p) const;
  double box_distance(const Known & box, const Eigen::Vector3d & p) const;
  std::vector<Known> boxes_;
  double tolerance_, ground_z_;
  // a uniform grid over x, y: per cell the boxes whose footprint, grown by the tolerance, touches it
  double cell_m_ = 0.5;
  double x0_ = 0.0, y0_ = 0.0;
  int nx_ = 0, ny_ = 0;
  std::vector<std::vector<std::uint32_t>> cells_;
};
}  // namespace wholebody::perception
