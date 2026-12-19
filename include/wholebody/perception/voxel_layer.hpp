#pragma once
// The persistent observed layer: voxels of the map frame that the lidar's unexplained returns keep hitting become
// occupied. Per scan and voxel the layer counts the returns in it, the rays through it and the rays ending just behind
// it:
// - a scan HITS the voxel when its returns there are at least hit_share of those rays;
// - confirm_hits hit scans without a gap above gap_s, spanning confirm_s, make it occupied;
// - it is cleared (free) when rays went through it in clear_scans scans since its last hit and that hit is clear_s old;
// - it is forgotten after decay_s of scan time in view without a hit;
// - a voxel no ray reaches is left as it is: never cleared, never forgotten, never reported free.
#include <cstdint>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "wholebody/perception/types.hpp"

namespace wholebody::perception
{
// Unobserved: no evidence (the default, and an occupied voxel forgotten after decay_s in view); Free: an occupied or
// candidate voxel that rays went through (its record is dropped decay_s later); Candidate: hit, not yet confirmed;
// Occupied: confirmed.
enum class VoxelState : std::uint8_t { Unobserved, Free, Candidate, Occupied };

class VoxelLayer
{
public:
  explicit VoxelLayer(const PerceptionConfig & config);
  // One scan at time t. `occupied`: the unexplained returns (their end voxels are hit); `clearing`: every return whose
  // ray is known to have crossed free space up to its end (the scan's points after the self-filter; the unexplained
  // returns are among them). Only points within [z_min_m, z_max_m] and range_m of their origin count as returns; rays
  // count up to range_m. std::invalid_argument when t is earlier than the last scan's.
  void integrate(const ScanPoints & clearing, const ScanPoints & occupied, double t);
  VoxelState state(const Eigen::Vector3i & voxel) const;
  Eigen::Vector3i voxel_of(const Eigen::Vector3d & point) const;
  // The confirmed voxels, sorted by (x, y, z).
  std::vector<Eigen::Vector3i> occupied() const;
  // Increments whenever the set of confirmed voxels changes.
  std::uint64_t revision() const { return revision_; }
  double voxel_m() const { return config_.voxel_m; }
  std::size_t stored() const { return cells_.size(); }  // the voxels the layer keeps a record of
  // A tracker candidate that turned out static keeps the confirmation it accumulated: the voxels of `points` (returns
  // as integrate() counts them) that are not occupied become candidates whose streak began at `since` with `hits` hit
  // scans, the last at `last` (a longer streak a voxel already has is kept; one begun after `last` is joined to them).
  // Call it before the scan's integrate(), which then counts this scan's hit. std::invalid_argument when last is before
  // since.
  void credit(const ScanPoints & points, double since, double last, int hits);
  // A worker that walked off takes the voxels its standing confirmed along: the candidate and occupied voxels whose
  // centre lies within [lo, hi], whose streak began at or after `began` (what was there before the worker is not its)
  // and whose last hit was no later than `since` (a voxel hit later still holds something) are forgotten.
  void release(const Eigen::Vector3d & lo, const Eigen::Vector3d & hi, double began, double since);
  void clear();

private:
  struct Cell
  {
    VoxelState state = VoxelState::Unobserved;
    double first_hit = 0.0, last_hit = 0.0;  // the confirming streak's start; the last scan that hit it
    int hits = 0;                            // hit scans within the streak
    int misses = 0;                          // scans with a ray through it since the last hit scan
    double last_miss = 0.0;                  // the last such scan (once a scan)
    double unhit_s = 0.0;                    // scan time in view without a hit since the last hit scan
    double freed = 0.0;                      // when it was cleared
    bool ever_hit = false, ever_missed = false;
    // this scan's evidence
    double scan = 0.0;
    bool scanned = false;
    int returns = 0, through = 0, behind = 0;
    void in_scan(double t)
    {
      if (scanned && scan == t) return;
      scanned = true;
      scan = t;
      returns = through = behind = 0;
    }
  };
  static std::uint64_t key(const Eigen::Vector3i & v);
  static Eigen::Vector3i unkey(std::uint64_t k);
  void seen(const Eigen::Vector3i & voxel, double t, bool through);
  PerceptionConfig config_;
  std::unordered_map<std::uint64_t, Cell> cells_;  // candidate, occupied and cleared voxels only
  std::unordered_set<std::uint64_t> blocks_;       // coarse blocks holding a stored voxel
  double last_t_ = 0.0;
  bool any_ = false;
  std::uint64_t revision_ = 0;
};
}  // namespace wholebody::perception
