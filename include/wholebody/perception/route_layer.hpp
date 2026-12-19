#pragma once
// The route planner's observed layer from the persistent voxels: a grid cell is Occupied when a confirmed voxel over it
// reaches into the base band, 0.02 to 0.60 m (the band of the known boxes' rasterization in the planner's routing
// inputs); every other cell is Free (unobserved space stays plannable, as Nav2 treats unknown).
#include <vector>

#include "wholebody/perception/voxel_layer.hpp"
#include "wholebody/routing/grid.hpp"

namespace wholebody::perception
{
inline constexpr double kRouteBandLoM = 0.02, kRouteBandHiM = 0.60;
// width x height cells, row-major as GridSnapshot's layers. Voxels outside the grid are ignored.
std::vector<wholebody::routing::Cell> route_cells(const VoxelLayer & layer,
                                                         const wholebody::routing::GridSnapshot & grid);
}  // namespace wholebody::perception
