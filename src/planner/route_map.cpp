#include "wholebody/planner/route_map.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <stdexcept>

#include "wholebody/routing/smac/collision_checker.hpp"
#include "wholebody/routing/smac/smoother.hpp"

namespace wholebody::planner
{
std::size_t route_index_ahead(const std::vector<routing::Pose2> & route, std::size_t from, const routing::Pose2 & here,
                              double window_m)
{
  if (route.empty()) return 0;
  const auto distance = [&](std::size_t i) { return std::hypot(route[i].x - here.x, route[i].y - here.y); };
  std::size_t best = std::min(from, route.size() - 1);
  double best_d = distance(best), length = 0.0;
  for (std::size_t i = best + 1; i < route.size() && length < window_m; ++i) {
    length += std::hypot(route[i].x - route[i - 1].x, route[i].y - route[i - 1].y);
    const double d = distance(i);
    if (d < best_d) {  // a tie keeps the earlier pose: more of the route stays in the check
      best_d = d;
      best = i;
    }
  }
  return best;
}

namespace
{
// a swept mask's cells for a motion that starts in the cell `start`: row-major indices, those off the map left out
std::vector<std::size_t> mask_cells(const routing::GridSnapshot & grid, const routing::SweptMask & mask,
                                    routing::CellIndex start)
{
  std::vector<std::size_t> cells;
  cells.reserve(mask.offsets.size());
  for (const auto & offset : mask.offsets) {  // sorted by (y, x): ascending indices
    const int x = start.x + offset.x, y = start.y + offset.y;
    if (grid.contains(x, y)) cells.push_back(static_cast<std::size_t>(y) * grid.width() + x);
  }
  return cells;
}
}  // namespace

std::vector<std::size_t> footprint_cells(const routing::GridSnapshot & grid, const routing::FootprintChecker & footprint,
                                         const routing::Pose2 & pose)
{
  const auto start = grid.world_to_cell({pose.x, pose.y});
  if (!start) return {};
  // the checker's own enumeration of a pose's cells, relative to the cell the robot's origin is in
  const auto centre = grid.cell_center(start->x, start->y);
  return mask_cells(grid, footprint.swept_mask({{pose.x - centre.x, pose.y - centre.y, pose.yaw}}), *start);
}

std::vector<std::size_t> footprint_cells(const routing::GridSnapshot & grid, const routing::FootprintChecker & footprint,
                                         const routing::Pose2 & pose, const std::vector<double> & turn,
                                         double max_point_step_m)
{
  const auto start = grid.world_to_cell({pose.x, pose.y});
  if (!start) return {};
  // the checker's own sweep of a motion with these poses: turns in place, each the short way (its interpolation)
  const auto centre = grid.cell_center(start->x, start->y);
  std::vector<routing::Pose2> poses{{pose.x - centre.x, pose.y - centre.y, pose.yaw}};
  for (const double heading : turn) poses.push_back({poses.front().x, poses.front().y, heading});
  return mask_cells(grid, footprint.swept_mask(std::move(poses), max_point_step_m), *start);
}

namespace
{
namespace smac = routing::smac;
// SmacPlannerLattice's collision checker keeps the footprint at this many headings (planner.cpp, the constructor's
// collision_checker_(nullptr, 72u); the planner does not give its checker out, so the count is repeated here)
constexpr unsigned int kSmacCollisionHeadings = 72;

// SmacPlannerLattice::begin: the start pose's yaw goes through a quaternion, then to the motion table's nearest
// heading (its float angle). The table here is the port's own, with the planner's lattice.
float start_bin_angle(const smac::LatticeMetadata & lattice, double yaw)
{
  smac::LatticeMotionTable table;
  table.lattice_metadata = lattice;
  return table.getAngleFromBin(table.getClosestAngularBin(smac::getYaw(smac::orientationAroundZAxis(yaw))));
}
}  // namespace

double lattice_start_heading(const routing::smac::LatticeMetadata & lattice, double yaw)
{
  // finish_plan gives the plan's first pose the start heading through a quaternion again
  return smac::getYaw(smac::quaternion_from_euler_roll(start_bin_angle(lattice, yaw)));
}

double lattice_test_heading(const routing::smac::LatticeMetadata & lattice, double yaw)
{
  // NodeLattice::isNodeValid divides a pose's heading by the checker's bin size in double precision;
  // GridCollisionChecker::inCollision takes the quotient as a float and indexes its oriented footprints with it
  // (truncated). The float matters: float(5 pi / 4) over 5 degrees is 44.9999992, which rounds to 45.
  const smac::GridCollisionChecker checker(nullptr, kSmacCollisionHeadings);
  const std::vector<float> & angles = checker.getPrecomputedAngles();
  const double bin_size = 2.0 * M_PI / angles.size();
  const float angle_bin = std::fmod(start_bin_angle(lattice, yaw), 2.0 * M_PI) / bin_size;
  return angles.at(static_cast<std::size_t>(angle_bin));
}

std::vector<std::size_t> search_start_cells(const routing::GridSnapshot & grid,
                                            const routing::FootprintChecker & footprint,
                                            const routing::smac::LatticeMetadata & lattice, const routing::Pose2 & pose,
                                            const routing::Point2 & cell_centre, double max_point_step_m)
{
  const std::vector<double> turn{lattice_start_heading(lattice, pose.yaw), lattice_test_heading(lattice, pose.yaw)};
  const auto here = footprint_cells(grid, footprint, pose, turn, max_point_step_m);
  const routing::Pose2 at_centre{cell_centre.x, cell_centre.y, pose.yaw};
  const auto centred = footprint_cells(grid, footprint, at_centre, turn, max_point_step_m);
  std::vector<std::size_t> cells;
  std::set_union(here.begin(), here.end(), centred.begin(), centred.end(), std::back_inserter(cells));
  return cells;
}

std::vector<std::size_t> kept_search_cells(const std::vector<std::size_t> & band, const std::vector<std::size_t> & occupied,
                                           int width, int ring)
{
  std::vector<std::size_t> near;
  for (const std::size_t index : occupied) {
    const long x = static_cast<long>(index % static_cast<std::size_t>(width));
    const long y = static_cast<long>(index / static_cast<std::size_t>(width));
    for (long dy = -ring; dy <= ring; ++dy)
      for (long dx = -ring; dx <= ring; ++dx)
        if (x + dx >= 0 && x + dx < width && y + dy >= 0) near.push_back(static_cast<std::size_t>((y + dy) * width + x + dx));
  }
  std::sort(near.begin(), near.end());
  near.erase(std::unique(near.begin(), near.end()), near.end());
  std::vector<std::size_t> kept;
  std::set_intersection(band.begin(), band.end(), near.begin(), near.end(), std::back_inserter(kept));
  return kept;
}

int voxel_ring_cells(double voxel_m, double resolution)
{
  if (!(voxel_m > 0.0) || !(resolution > 0.0)) throw std::invalid_argument("voxel_ring_cells: a voxel and a resolution > 0");
  return static_cast<int>(std::ceil(voxel_m / resolution - 1e-9));
}

std::size_t route_start_part(const routing::GridSnapshot & grid, const routing::FootprintChecker & footprint,
                             const std::vector<routing::Pose2> & route, const std::vector<std::size_t> & cells,
                             double max_point_step_m)
{
  if (cells.empty()) return 0;
  for (std::size_t i = 0; i + 1 < route.size(); ++i) {
    // the checker's own sweep of this motion (a check of the route from pose i sweeps these and the later motions')
    std::vector<std::size_t> swept;
    if (const auto start = grid.world_to_cell({route[i].x, route[i].y})) {
      const auto centre = grid.cell_center(start->x, start->y);
      swept = mask_cells(grid, footprint.swept_mask({{route[i].x - centre.x, route[i].y - centre.y, route[i].yaw},
        {route[i + 1].x - centre.x, route[i + 1].y - centre.y, route[i + 1].yaw}}, max_point_step_m), *start);
    }
    bool touches = false;  // both ascending
    auto b = cells.begin();
    for (auto a = swept.cbegin(); a != swept.cend() && b != cells.end() && !touches;) {
      if (*a < *b) ++a;
      else if (*b < *a) ++b;
      else touches = true;
    }
    if (!touches) return i;
  }
  return route.size();
}

}  // namespace wholebody::planner
