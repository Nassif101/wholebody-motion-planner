#pragma once
// The export of the persistent layer to the planners: the confirmed voxels merged into a small number of axis-aligned
// boxes that together cover every confirmed voxel. Over the cap the voxels are merged on a coarser grid (a superset):
// occupied space is never dropped.
#include <map>
#include <vector>

#include "wholebody/perception/voxel_layer.hpp"

namespace wholebody::perception
{
// Boxes covering every voxel of `voxels` (indices of a grid of pitch voxel_m; a voxel spans [i, i + 1) * voxel_m). At
// most max_boxes boxes: exact (the boxes' volume is the voxels') when that many suffice; otherwise the places with the
// most boxes are covered on a 2, 4, 8 ... times coarser grid, tile by tile (1.6 m tiles at 5 cm), so clutter in one
// place does not coarsen a face elsewhere; at the limit the whole set on coarser grids and its bounding box. Always a
// superset of the voxels. Deterministic: sorted by (lo.x, lo.y, lo.z).
std::vector<Aabb> merge_boxes(std::vector<Eigen::Vector3i> voxels, double voxel_m, int max_boxes);

// The voxels plus every gap of at most `max_gap` voxels between two of them along x, y or z (one pass per axis, z
// first): sorted, unique. A superset inside the voxels' own extent along each line.
std::vector<Eigen::Vector3i> fill_gaps(std::vector<Eigen::Vector3i> voxels, int max_gap);

class BoxExport
{
public:
  explicit BoxExport(const PerceptionConfig & config);
  // The layer's confirmed voxels as named boxes. A box keeps its name from the previous update when it is the same box
  // or the one it overlaps most (a box that grew or shrank); a new box gets the next id.
  std::vector<PerceivedBox> update(const VoxelLayer & layer);
  void reset();

private:
  PerceptionConfig config_;
  std::vector<PerceivedBox> previous_;
  std::uint64_t next_id_ = 1;
};
}  // namespace wholebody::perception
