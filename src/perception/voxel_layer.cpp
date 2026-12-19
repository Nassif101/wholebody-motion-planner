#include "wholebody/perception/voxel_layer.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <tuple>

namespace wholebody::perception
{
namespace
{
// Voxel indices are packed 21 bits a coordinate (offset by 2^20): +-52 km at 5 cm.
constexpr std::int64_t kOffset = 1 << 20;
constexpr std::uint64_t kMask = (1u << 21) - 1;
constexpr int kBlock = 8;  // a block is 8 x 8 x 8 voxels

Eigen::Vector3i block_of(const Eigen::Vector3i & v)
{
  const auto down = [](int a) { return a >= 0 ? a / kBlock : -((-a + kBlock - 1) / kBlock); };
  return {down(v.x()), down(v.y()), down(v.z())};
}

// The cells of a grid of pitch `cell` that the segment a -> b passes through, in order (Amanatides and Woo); `visit`
// gets each cell's index and returns false to stop.
template <class Visit>
void traverse(const Eigen::Vector3d & a, const Eigen::Vector3d & b, double cell, Visit visit)
{
  Eigen::Vector3i index, step, last;
  Eigen::Vector3d t_max, t_delta;
  const Eigen::Vector3d d = b - a;
  for (int i = 0; i < 3; ++i) {
    index(i) = static_cast<int>(std::floor(a(i) / cell));
    last(i) = static_cast<int>(std::floor(b(i) / cell));
    if (d(i) > 0.0) {
      step(i) = 1;
      t_max(i) = ((index(i) + 1) * cell - a(i)) / d(i);
      t_delta(i) = cell / d(i);
    } else if (d(i) < 0.0) {
      step(i) = -1;
      t_max(i) = (index(i) * cell - a(i)) / d(i);
      t_delta(i) = -cell / d(i);
    } else {
      step(i) = 0;
      t_max(i) = t_delta(i) = std::numeric_limits<double>::infinity();
    }
  }
  // the number of cell boundaries crossed bounds the walk whatever the rounding at the end point
  int remaining = std::abs(last.x() - index.x()) + std::abs(last.y() - index.y()) + std::abs(last.z() - index.z());
  for (;;) {
    if (!visit(index)) return;
    if (remaining-- <= 0) return;
    const int axis = t_max.x() <= t_max.y() ? (t_max.x() <= t_max.z() ? 0 : 2) : (t_max.y() <= t_max.z() ? 1 : 2);
    index(axis) += step(axis);
    t_max(axis) += t_delta(axis);
  }
}
}  // namespace

VoxelLayer::VoxelLayer(const PerceptionConfig & config) : config_(config)
{
  if (!(config_.voxel_m > 0.0) || !(config_.range_m > 0.0) || !(config_.z_max_m > config_.z_min_m) ||
      !(config_.confirm_s >= 0.0) || !(config_.gap_s >= 0.0) || !(config_.decay_s > 0.0) || config_.clear_scans < 1 || config_.confirm_hits < 1 || !(config_.clear_s >= 0.0) ||
      !(config_.hit_share > 0.0 && config_.hit_share <= 1.0) || !(config_.clear_margin_m >= 0.0))
    throw std::invalid_argument("VoxelLayer: invalid configuration");
}

std::uint64_t VoxelLayer::key(const Eigen::Vector3i & v)
{
  return ((static_cast<std::uint64_t>(v.x() + kOffset) & kMask) << 42) |
         ((static_cast<std::uint64_t>(v.y() + kOffset) & kMask) << 21) | (static_cast<std::uint64_t>(v.z() + kOffset) & kMask);
}

Eigen::Vector3i VoxelLayer::unkey(std::uint64_t k)
{
  return {static_cast<int>(static_cast<std::int64_t>((k >> 42) & kMask) - kOffset),
          static_cast<int>(static_cast<std::int64_t>((k >> 21) & kMask) - kOffset),
          static_cast<int>(static_cast<std::int64_t>(k & kMask) - kOffset)};
}

Eigen::Vector3i VoxelLayer::voxel_of(const Eigen::Vector3d & point) const
{
  return {static_cast<int>(std::floor(point.x() / config_.voxel_m)), static_cast<int>(std::floor(point.y() / config_.voxel_m)),
          static_cast<int>(std::floor(point.z() / config_.voxel_m))};
}

VoxelState VoxelLayer::state(const Eigen::Vector3i & voxel) const
{
  const auto it = cells_.find(key(voxel));
  return it == cells_.end() ? VoxelState::Unobserved : it->second.state;
}

std::vector<Eigen::Vector3i> VoxelLayer::occupied() const
{
  std::vector<Eigen::Vector3i> voxels;
  for (const auto & [k, cell] : cells_)
    if (cell.state == VoxelState::Occupied) voxels.push_back(unkey(k));
  std::sort(voxels.begin(), voxels.end(), [](const Eigen::Vector3i & a, const Eigen::Vector3i & b) {
    return std::make_tuple(a.x(), a.y(), a.z()) < std::make_tuple(b.x(), b.y(), b.z());
  });
  return voxels;
}

void VoxelLayer::clear()
{
  cells_.clear();
  blocks_.clear();
  any_ = false;
  last_t_ = 0.0;
  ++revision_;
}

// A ray reached `voxel` in the scan at t: through it (before the clearing margin), or within the margin of its end.
void VoxelLayer::seen(const Eigen::Vector3i & voxel, double t, bool through)
{
  const auto it = cells_.find(key(voxel));
  if (it == cells_.end()) return;
  Cell & cell = it->second;
  cell.in_scan(t);
  ++(through ? cell.through : cell.behind);
}

void VoxelLayer::credit(const ScanPoints & points, double since, double last, int hits)
{
  if (!(last >= since)) throw std::invalid_argument("VoxelLayer::credit: the last hit before the streak's start");
  if (hits < 1) return;
  const double range2 = config_.range_m * config_.range_m;
  for (std::size_t i = 0; i < points.size(); ++i) {
    const Eigen::Vector3d & p = points.points[i];
    if (p.z() < config_.z_min_m || p.z() > config_.z_max_m) continue;
    if ((p - points.origins[i]).squaredNorm() > range2) continue;
    const Eigen::Vector3i voxel = voxel_of(p);
    Cell & cell = cells_[key(voxel)];
    blocks_.insert(key(block_of(voxel)));
    if (cell.state == VoxelState::Occupied) continue;
    if (cell.state == VoxelState::Candidate && cell.first_hit <= since && cell.hits >= hits) continue;  // longer already
    // a streak these returns began after the credited detections (the tracker waits two missed scans) continues them
    const bool newer = cell.state == VoxelState::Candidate && cell.first_hit > last;
    cell.hits = newer ? hits + cell.hits : hits;
    cell.last_hit = newer ? cell.last_hit : last;
    cell.state = VoxelState::Candidate;
    cell.first_hit = since;
    cell.ever_hit = true;
    cell.misses = 0;
    cell.unhit_s = 0.0;
  }
}

void VoxelLayer::release(const Eigen::Vector3d & lo, const Eigen::Vector3d & hi, double began, double since)
{
  bool erased = false, changed = false;
  for (auto it = cells_.begin(); it != cells_.end();) {
    const Cell & cell = it->second;
    const Eigen::Vector3d center = (unkey(it->first).cast<double>().array() + 0.5) * config_.voxel_m;
    if ((cell.state == VoxelState::Candidate || cell.state == VoxelState::Occupied) && cell.first_hit >= began - 1e-9 &&
        cell.last_hit <= since + 1e-9 && (center.array() >= lo.array()).all() && (center.array() <= hi.array()).all()) {
      changed |= cell.state == VoxelState::Occupied;
      erased = true;
      it = cells_.erase(it);
      continue;
    }
    ++it;
  }
  if (changed) ++revision_;
  if (!erased) return;
  blocks_.clear();
  for (const auto & [k, cell] : cells_) blocks_.insert(key(block_of(unkey(k))));
}

void VoxelLayer::integrate(const ScanPoints & clearing, const ScanPoints & occupied, double t)
{
  if (any_ && t < last_t_) throw std::invalid_argument("VoxelLayer: a scan earlier than the last one");
  const double scan_s = any_ ? t - last_t_ : 0.0;  // the scan time this scan stands for
  any_ = true;
  last_t_ = t;
  const double range2 = config_.range_m * config_.range_m;

  // 1. the unexplained returns, per voxel
  for (std::size_t i = 0; i < occupied.size(); ++i) {
    const Eigen::Vector3d & p = occupied.points[i];
    if (p.z() < config_.z_min_m || p.z() > config_.z_max_m) continue;
    if ((p - occupied.origins[i]).squaredNorm() > range2) continue;
    const Eigen::Vector3i voxel = voxel_of(p);
    Cell & cell = cells_[key(voxel)];
    cell.in_scan(t);
    ++cell.returns;
    blocks_.insert(key(block_of(voxel)));
  }

  // 2. the rays, per stored voxel: through it (up to the margin before the ray's end), or in the margin up to the end.
  // Blocks first; voxels only inside blocks that hold a stored voxel.
  if (!blocks_.empty()) {
    const double block_m = kBlock * config_.voxel_m;
    for (std::size_t i = 0; i < clearing.size(); ++i) {
      const Eigen::Vector3d & origin = clearing.origins[i];
      Eigen::Vector3d ray = clearing.points[i] - origin;
      const double length = ray.norm();
      const double reach = std::min(length, config_.range_m);
      if (!(reach > 0.0)) continue;
      ray /= length;
      const double through_to = std::min(length - config_.clear_margin_m, config_.range_m);
      const Eigen::Vector3d end = origin + ray * reach;
      traverse(origin, end, block_m, [&](const Eigen::Vector3i & block) {
        if (!blocks_.count(key(block))) return true;
        // the part of the ray inside this block (slab test), walked voxel by voxel in its two parts
        double t0 = 0.0, t1 = reach;
        for (int a = 0; a < 3; ++a) {
          const double lo = block(a) * block_m, hi = lo + block_m;
          if (ray(a) == 0.0) {
            if (origin(a) < lo || origin(a) >= hi) return true;
            continue;
          }
          double ta = (lo - origin(a)) / ray(a), tb = (hi - origin(a)) / ray(a);
          if (ta > tb) std::swap(ta, tb);
          t0 = std::max(t0, ta);
          t1 = std::min(t1, tb);
        }
        if (t1 <= t0) return true;
        const Eigen::Vector3i this_block = block;
        const auto walk = [&](double from, double to, bool through) {
          if (!(to > from)) return;
          traverse(origin + ray * from, origin + ray * to, config_.voxel_m, [&](const Eigen::Vector3i & voxel) {
            if (block_of(voxel) == this_block) seen(voxel, t, through);
            return true;
          });
        };
        walk(t0, std::min(t1, through_to), true);
        walk(std::max(t0, through_to), t1, false);
        return true;
      });
    }
  }

  // 3. each stored voxel's state from this scan's evidence
  bool changed = false;
  for (auto it = cells_.begin(); it != cells_.end();) {
    Cell & cell = it->second;
    const bool in_view = cell.scanned && cell.scan == t;
    // a return's own ray ends in its voxel: it is not a ray "ending behind" it
    const int behind = in_view ? std::max(cell.behind - cell.returns, 0) : 0;
    const bool hit = in_view && cell.returns > 0 &&
                     cell.returns >= config_.hit_share * (cell.returns + cell.through + behind);
    if (hit) {
      if (cell.state == VoxelState::Unobserved || cell.state == VoxelState::Free ||
          (cell.state == VoxelState::Candidate && t - cell.last_hit > config_.gap_s)) {
        cell.state = VoxelState::Candidate;  // a new streak
        cell.first_hit = t;
        cell.hits = 1;
      } else if (!cell.ever_hit || cell.last_hit != t) {
        ++cell.hits;  // once a scan
      }
      cell.ever_hit = true;
      cell.last_hit = t;
      cell.misses = 0;
      cell.unhit_s = 0.0;
      if (cell.state == VoxelState::Candidate && cell.hits >= config_.confirm_hits && t - cell.first_hit >= config_.confirm_s) {
        cell.state = VoxelState::Occupied;
        changed = true;
      }
    } else if (in_view && (cell.state == VoxelState::Candidate || cell.state == VoxelState::Occupied)) {
      if (cell.through > 0 && (!cell.ever_missed || cell.last_miss != t)) {
        ++cell.misses;  // once a scan
        cell.ever_missed = true;
        cell.last_miss = t;
        cell.unhit_s += scan_s;
      } else if (cell.through == 0) {
        cell.unhit_s += scan_s;  // in view (a ray ended just behind it), not hit
      }
      if (cell.misses >= config_.clear_scans && t - cell.last_hit >= config_.clear_s) {
        changed |= cell.state == VoxelState::Occupied;
        cell.state = VoxelState::Free;
        cell.freed = t;
      } else if (cell.state == VoxelState::Occupied && cell.unhit_s > config_.decay_s) {
        it = cells_.erase(it);  // forgotten: unobserved again
        changed = true;
        continue;
      }
    }
    const bool drop = cell.state == VoxelState::Unobserved ||  // returns that were no hit
                      (cell.state == VoxelState::Candidate && t - cell.last_hit > config_.gap_s) ||
                      (cell.state == VoxelState::Free && t - cell.freed > config_.decay_s);
    it = drop ? cells_.erase(it) : std::next(it);
  }
  if (changed) ++revision_;
  blocks_.clear();
  for (const auto & [k, cell] : cells_) blocks_.insert(key(block_of(unkey(k))));
}
}  // namespace wholebody::perception
