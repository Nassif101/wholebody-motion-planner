#include "wholebody/perception/box_export.hpp"

#include <algorithm>
#include <map>
#include <utility>
#include <stdexcept>
#include <string>
#include <tuple>

namespace wholebody::perception
{
namespace
{
using Index = Eigen::Vector3i;

auto xyz(const Index & v) { return std::make_tuple(v.x(), v.y(), v.z()); }

int floor_div(int a, int b) { return a >= 0 ? a / b : -((-a + b - 1) / b); }

// A box of grid cells: [lo, hi] inclusive.
struct Cells
{
  Index lo, hi;
};

// Exact cover of sorted, unique grid cells: runs along z, merged along y where the z extent agrees, then along x where
// the y and z extents agree.
std::vector<Cells> merge_exact(const std::vector<Index> & cells)
{
  std::vector<Cells> runs;  // along z, per (x, y)
  for (const Index & c : cells) {
    if (!runs.empty() && runs.back().lo.x() == c.x() && runs.back().lo.y() == c.y() && runs.back().hi.z() + 1 == c.z())
      runs.back().hi.z() = c.z();
    else
      runs.push_back({c, c});
  }
  std::sort(runs.begin(), runs.end(), [](const Cells & a, const Cells & b) {
    return std::make_tuple(a.lo.x(), a.lo.z(), a.hi.z(), a.lo.y()) < std::make_tuple(b.lo.x(), b.lo.z(), b.hi.z(), b.lo.y());
  });
  std::vector<Cells> slabs;  // merged along y, per x
  for (const Cells & r : runs) {
    if (!slabs.empty() && slabs.back().lo.x() == r.lo.x() && slabs.back().lo.z() == r.lo.z() &&
        slabs.back().hi.z() == r.hi.z() && slabs.back().hi.y() + 1 == r.lo.y())
      slabs.back().hi.y() = r.hi.y();
    else
      slabs.push_back(r);
  }
  std::sort(slabs.begin(), slabs.end(), [](const Cells & a, const Cells & b) {
    return std::make_tuple(a.lo.y(), a.hi.y(), a.lo.z(), a.hi.z(), a.lo.x()) <
           std::make_tuple(b.lo.y(), b.hi.y(), b.lo.z(), b.hi.z(), b.lo.x());
  });
  std::vector<Cells> boxes;  // merged along x
  for (const Cells & s : slabs) {
    if (!boxes.empty() && boxes.back().lo.y() == s.lo.y() && boxes.back().hi.y() == s.hi.y() &&
        boxes.back().lo.z() == s.lo.z() && boxes.back().hi.z() == s.hi.z() && boxes.back().hi.x() + 1 == s.lo.x())
      boxes.back().hi.x() = s.hi.x();
    else
      boxes.push_back(s);
  }
  return boxes;
}

double overlap(const Aabb & a, const Aabb & b)
{
  const Eigen::Vector3d extent = (a.hi.cwiseMin(b.hi) - a.lo.cwiseMax(b.lo)).cwiseMax(0.0);
  return extent.prod();
}
}  // namespace

std::vector<Aabb> merge_boxes(std::vector<Index> voxels, double voxel_m, int max_boxes)
{
  if (max_boxes < 1) throw std::invalid_argument("merge_boxes: max_boxes >= 1");
  if (!(voxel_m > 0.0)) throw std::invalid_argument("merge_boxes: voxel_m > 0");
  if (voxels.empty()) return {};
  const auto less = [](const Index & a, const Index & b) { return xyz(a) < xyz(b); };
  const auto same = [](const Index & a, const Index & b) { return xyz(a) == xyz(b); };
  // the cells of a `factor` times coarser grid that hold a voxel (a superset of the voxels), merged
  const auto coarse = [&](const std::vector<Index> & of, int factor) {
    std::vector<Index> cells;
    cells.reserve(of.size());
    for (const Index & v : of) cells.emplace_back(floor_div(v.x(), factor), floor_div(v.y(), factor), floor_div(v.z(), factor));
    std::sort(cells.begin(), cells.end(), less);
    cells.erase(std::unique(cells.begin(), cells.end(), same), cells.end());
    return merge_exact(cells);
  };
  std::vector<Aabb> out;
  const auto add = [&](const std::vector<Cells> & merged, int factor) {
    const double pitch = voxel_m * factor;
    for (const Cells & c : merged) out.push_back({c.lo.cast<double>() * pitch, (c.hi + Index::Ones()).cast<double>() * pitch});
  };
  const auto sorted = [&]() {
    std::sort(out.begin(), out.end(), [](const Aabb & a, const Aabb & b) {
      return std::make_tuple(a.lo.x(), a.lo.y(), a.lo.z(), a.hi.x(), a.hi.y(), a.hi.z()) <
             std::make_tuple(b.lo.x(), b.lo.y(), b.lo.z(), b.hi.x(), b.hi.y(), b.hi.z());
    });
    return out;
  };

  // 1. exact, when that fits the cap
  const std::vector<Cells> exact = coarse(voxels, 1);
  if (static_cast<int>(exact.size()) <= max_boxes) {
    add(exact, 1);
    return sorted();
  }

  // 2. over the cap: coarsen where the boxes are, tile by tile (kTile voxels in x and y, aligned with every coarse grid
  // up to that factor), the tile with the most boxes first; a clean face elsewhere keeps its exact extent
  constexpr int kTile = 32;
  struct Tile
  {
    std::vector<Index> voxels;
    int factor = 1;
    std::vector<Cells> boxes;
  };
  std::map<std::pair<int, int>, Tile> tiles;
  for (const Index & v : voxels) tiles[{floor_div(v.x(), kTile), floor_div(v.y(), kTile)}].voxels.push_back(v);
  std::size_t total = 0;
  for (auto & [where, tile] : tiles) {
    tile.boxes = coarse(tile.voxels, 1);
    total += tile.boxes.size();
  }
  while (static_cast<int>(total) > max_boxes) {
    Tile * most = nullptr;
    for (auto & [where, tile] : tiles)
      if (tile.factor < kTile && tile.boxes.size() > 1 && (!most || tile.boxes.size() > most->boxes.size())) most = &tile;
    if (!most) break;  // every tile is one box or as coarse as a tile
    total -= most->boxes.size();
    most->factor *= 2;
    most->boxes = coarse(most->voxels, most->factor);
    total += most->boxes.size();
  }
  if (static_cast<int>(total) <= max_boxes) {
    // the tiles left exact are merged together again (a face across a tile edge is one box), the others as they are.
    // The greedy merge of the joined tiles is usually fewer boxes than the tiles' own, not always: where it is more,
    // the tiles' own boxes stay (their count is what the cap was met with).
    std::vector<Index> untouched;
    std::size_t untouched_boxes = 0;
    for (const auto & [where, tile] : tiles) {
      if (tile.factor != 1) continue;
      untouched.insert(untouched.end(), tile.voxels.begin(), tile.voxels.end());
      untouched_boxes += tile.boxes.size();
    }
    const std::vector<Cells> joined = untouched.empty() ? std::vector<Cells>{} : coarse(untouched, 1);
    const bool join = joined.size() <= untouched_boxes;
    if (join) add(joined, 1);
    for (const auto & [where, tile] : tiles)
      if (tile.factor != 1 || !join) add(tile.boxes, tile.factor);
    return sorted();
  }

  // 3. still over it (more tiles than boxes allowed): the whole set on coarser grids, at the limit its bounding box
  for (int factor = 2 * kTile; factor <= 4096; factor *= 2) {
    const std::vector<Cells> merged = coarse(voxels, factor);
    if (static_cast<int>(merged.size()) > max_boxes) continue;
    add(merged, factor);
    return sorted();
  }
  Index lo = voxels.front(), hi = voxels.front();
  for (const Index & v : voxels) {
    lo = lo.cwiseMin(v);
    hi = hi.cwiseMax(v);
  }
  out.push_back({lo.cast<double>() * voxel_m, (hi + Index::Ones()).cast<double>() * voxel_m});
  return out;
}

std::vector<Index> fill_gaps(std::vector<Index> voxels, int max_gap)
{
  const auto less = [](const Index & a, const Index & b) { return xyz(a) < xyz(b); };
  const auto same = [](const Index & a, const Index & b) { return xyz(a) == xyz(b); };
  std::sort(voxels.begin(), voxels.end(), less);
  voxels.erase(std::unique(voxels.begin(), voxels.end(), same), voxels.end());
  if (max_gap < 1) return voxels;
  // along each axis in turn (z, y, x): voxels on one line of that axis, in order; a short gap between two is filled
  for (const int axis : {2, 1, 0}) {
    const int u = (axis + 1) % 3, w = (axis + 2) % 3;
    std::sort(voxels.begin(), voxels.end(), [&](const Index & a, const Index & b) {
      return std::make_tuple(a(u), a(w), a(axis)) < std::make_tuple(b(u), b(w), b(axis));
    });
    std::vector<Index> added;
    for (std::size_t i = 1; i < voxels.size(); ++i) {
      const Index & a = voxels[i - 1], & b = voxels[i];
      if (a(u) != b(u) || a(w) != b(w)) continue;
      const int gap = b(axis) - a(axis) - 1;
      if (gap < 1 || gap > max_gap) continue;
      for (int k = 1; k <= gap; ++k) {
        Index v = a;
        v(axis) += k;
        added.push_back(v);
      }
    }
    voxels.insert(voxels.end(), added.begin(), added.end());
  }
  std::sort(voxels.begin(), voxels.end(), less);
  voxels.erase(std::unique(voxels.begin(), voxels.end(), same), voxels.end());
  return voxels;
}

BoxExport::BoxExport(const PerceptionConfig & config) : config_(config) {}

void BoxExport::reset()
{
  previous_.clear();
  next_id_ = 1;
}

std::vector<PerceivedBox> BoxExport::update(const VoxelLayer & layer)
{
  const std::vector<Aabb> boxes = merge_boxes(fill_gaps(layer.occupied(), config_.fill_gap_voxels), layer.voxel_m(), config_.max_boxes);
  // a box takes the name of the previous box it overlaps most, the largest overlaps first; each name once
  struct Match
  {
    double volume;
    std::size_t box, previous;
  };
  std::vector<Match> matches;
  for (std::size_t i = 0; i < boxes.size(); ++i)
    for (std::size_t j = 0; j < previous_.size(); ++j) {
      const double volume = overlap(boxes[i], previous_[j].box);
      if (volume > 0.0) matches.push_back({volume, i, j});
    }
  std::sort(matches.begin(), matches.end(), [](const Match & a, const Match & b) {
    return std::make_tuple(-a.volume, a.box, a.previous) < std::make_tuple(-b.volume, b.box, b.previous);
  });
  std::vector<std::string> names(boxes.size());
  std::vector<bool> taken(previous_.size(), false);
  for (const Match & m : matches) {
    if (!names[m.box].empty() || taken[m.previous]) continue;
    names[m.box] = previous_[m.previous].name;
    taken[m.previous] = true;
  }
  std::vector<PerceivedBox> out;
  out.reserve(boxes.size());
  for (std::size_t i = 0; i < boxes.size(); ++i) {
    if (names[i].empty()) names[i] = "perceived/" + std::to_string(next_id_++);
    out.push_back({names[i], boxes[i]});
  }
  previous_ = out;
  return out;
}
}  // namespace wholebody::perception
