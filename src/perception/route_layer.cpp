#include "wholebody/perception/route_layer.hpp"

#include <algorithm>
#include <cmath>

namespace wholebody::perception
{
namespace mr = wholebody::routing;

std::vector<mr::Cell> route_cells(const VoxelLayer & layer, const mr::GridSnapshot & grid)
{
  const int width = grid.width(), height = grid.height();
  std::vector<mr::Cell> cells(static_cast<std::size_t>(width) * static_cast<std::size_t>(height), mr::Cell::Free);
  const double voxel = layer.voxel_m(), resolution = grid.resolution();
  const mr::Point2 origin = grid.origin();
  constexpr double kEdge = 1e-6;  // a voxel edge on a cell edge belongs to one side, whatever the rounding
  for (const Eigen::Vector3i & v : layer.occupied()) {
    const double z_lo = v.z() * voxel, z_hi = z_lo + voxel;
    if (!(z_lo < kRouteBandHiM - 1e-9 && z_hi > kRouteBandLoM + 1e-9)) continue;
    const int x0 = static_cast<int>(std::floor((v.x() * voxel - origin.x) / resolution + kEdge));
    const int x1 = static_cast<int>(std::floor(((v.x() + 1) * voxel - origin.x) / resolution - kEdge));
    const int y0 = static_cast<int>(std::floor((v.y() * voxel - origin.y) / resolution + kEdge));
    const int y1 = static_cast<int>(std::floor(((v.y() + 1) * voxel - origin.y) / resolution - kEdge));
    for (int y = std::max(y0, 0); y <= std::min(y1, height - 1); ++y)
      for (int x = std::max(x0, 0); x <= std::min(x1, width - 1); ++x)
        cells[static_cast<std::size_t>(y) * static_cast<std::size_t>(width) + static_cast<std::size_t>(x)] = mr::Cell::Occupied;
  }
  return cells;
}
}  // namespace wholebody::perception
