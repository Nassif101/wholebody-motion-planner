// The route planner's observed layer.
#include <gtest/gtest.h>

#include "wholebody/perception/route_layer.hpp"

namespace mp = wholebody::perception;
namespace mr = wholebody::routing;
using Eigen::Vector3d;

namespace
{
// A 5 x 5 m free grid of 5 cm cells with its origin at (-2.5, -2.5).
mr::GridSnapshot grid()
{
  return mr::GridSnapshot(100, 100, 0.05, {-2.5, -2.5}, std::vector<mr::Cell>(100 * 100, mr::Cell::Free));
}
void confirm(mp::VoxelLayer & layer, const std::vector<Vector3d> & points)
{
  mp::ScanPoints s;
  for (const auto & p : points) {
    s.points.push_back(p);
    s.origins.push_back(Vector3d(0.0, 0.0, 1.0));
    s.t.push_back(0.0);
    s.batch.push_back(0);
  }
  for (int k = 0; k <= 20; ++k) layer.integrate(s, s, 0.1 * k);
}
mr::Cell cell_at(const mr::GridSnapshot & g, const std::vector<mr::Cell> & cells, double x, double y)
{
  const auto index = g.world_to_cell({x, y});
  EXPECT_TRUE(index.has_value());
  return cells[static_cast<size_t>(index->y) * 100 + static_cast<size_t>(index->x)];
}
}  // namespace

TEST(RouteLayer, AVoxelInTheBaseBandBlocksItsCell)
{
  mp::VoxelLayer layer{mp::PerceptionConfig{}};
  confirm(layer, {Vector3d(1.02, 0.52, 0.32)});
  const auto g = grid();
  const auto cells = mp::route_cells(layer, g);
  ASSERT_EQ(cells.size(), 100u * 100u);
  EXPECT_EQ(cell_at(g, cells, 1.02, 0.52), mr::Cell::Occupied);
  EXPECT_EQ(cell_at(g, cells, 1.30, 0.52), mr::Cell::Free);
  EXPECT_EQ(std::count(cells.begin(), cells.end(), mr::Cell::Occupied), 1);
}

TEST(RouteLayer, OnlyTheBaseBandBlocks)
{
  mp::VoxelLayer layer{mp::PerceptionConfig{}};
  // an overhead beam at 1.25 m and a voxel just above the band (0.60-0.65 m) leave the cells free; 0.55-0.60 blocks
  confirm(layer, {Vector3d(1.02, 0.52, 1.27), Vector3d(0.52, 0.52, 0.62), Vector3d(-1.02, 0.52, 0.57)});
  const auto g = grid();
  const auto cells = mp::route_cells(layer, g);
  EXPECT_EQ(cell_at(g, cells, 1.02, 0.52), mr::Cell::Free);
  EXPECT_EQ(cell_at(g, cells, 0.52, 0.52), mr::Cell::Free);
  EXPECT_EQ(cell_at(g, cells, -1.02, 0.52), mr::Cell::Occupied);
}

TEST(RouteLayer, PointsOutsideTheMapAreIgnored)
{
  mp::VoxelLayer layer{mp::PerceptionConfig{}};
  confirm(layer, {Vector3d(4.02, 0.02, 0.32), Vector3d(0.02, -5.02, 0.32), Vector3d(2.52, 2.52, 0.32)});
  const auto g = grid();
  const auto cells = mp::route_cells(layer, g);
  ASSERT_EQ(cells.size(), 100u * 100u);
  EXPECT_EQ(std::count(cells.begin(), cells.end(), mr::Cell::Occupied), 0);
}

TEST(RouteLayer, AVoxelOffTheGridsLatticeBlocksEveryCellItTouches)
{
  // the voxel lattice starts at the map frame's origin, the grid at its own: a voxel can straddle cells
  mp::VoxelLayer layer{mp::PerceptionConfig{}};
  confirm(layer, {Vector3d(1.02, 0.52, 0.32)});
  const mr::GridSnapshot shifted(100, 100, 0.05, {-2.52, -2.53}, std::vector<mr::Cell>(100 * 100, mr::Cell::Free));
  const auto cells = mp::route_cells(layer, shifted);
  EXPECT_EQ(std::count(cells.begin(), cells.end(), mr::Cell::Occupied), 4);
}
