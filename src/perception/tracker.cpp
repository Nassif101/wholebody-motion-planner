#include "wholebody/perception/tracker.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <tuple>
#include <unordered_map>

namespace wholebody::perception
{
namespace
{
int find(std::vector<int> & parent, int i)
{
  while (parent[i] != i) i = parent[i] = parent[parent[i]];
  return i;
}

// How far a coasting track's velocity carries it in `tau` seconds since its last detection, in seconds of full
// velocity: followed for `full`, then fading linearly to zero at `end`, held from there.
double coasted(double tau, double full, double end)
{
  if (tau <= full) return tau;
  const double fade = end - full, s = std::min(tau, end) - full;
  return full + s - s * s / (2.0 * fade);
}

// The velocity's share at `tau` seconds since the last detection.
double coast_share(double tau, double full, double end)
{
  if (tau <= full) return 1.0;
  return std::max(0.0, 1.0 - (tau - full) / (end - full));
}

bool overlaps(const Eigen::Vector3d & ca, const Eigen::Vector3d & sa, const Eigen::Vector3d & cb, const Eigen::Vector3d & sb)
{
  return std::abs(ca.x() - cb.x()) * 2.0 < sa.x() + sb.x() && std::abs(ca.y() - cb.y()) * 2.0 < sa.y() + sb.y();
}

// The margin around a shape's square within which its returns count as its own (a voxel and the noise).
constexpr double kCreditMarginM = 0.1;
// A new candidate whose detection lies within track_gate_m of where a worker was last seen stepping off its spot, at
// most kWalkedOffS before, is taken for that worker (its first detection off the spot comes the scan after the last on
// it). Stepping off: the detections overlapping the spot have left its centre by more than kStepOffM.
constexpr double kWalkedOffS = 0.5;
constexpr double kStepOffM = 0.1;
// The occupant stepping off shows its first offset below kFirstOffM (0.8 m/s for 0.1 s past kStepOffM); someone
// passing by enters the record's square at its edge, 0.3-0.5 m out.
constexpr double kFirstOffM = 0.2;
// A track's space is seen free by rays through its core, kFreeCoreM about the footprint's centre across. A worker
// 0.5 m across standing within 0.2 m of where the track has it fills the core, so every such ray would end on it; the
// box's edge, past the worker by the estimate's error, does not count.
constexpr double kFreeCoreM = 0.05;

// The line o + s (p - o) within the box [lo, hi]: s in [enter, exit] (empty when enter >= exit).
std::pair<double, double> crossing(const Eigen::Vector3d & o, const Eigen::Vector3d & p, const Eigen::Vector3d & lo,
                                   const Eigen::Vector3d & hi)
{
  double enter = -std::numeric_limits<double>::infinity(), exit = std::numeric_limits<double>::infinity();
  const Eigen::Vector3d ray = p - o;
  for (int a = 0; a < 3; ++a) {
    if (ray(a) == 0.0) {
      if (o(a) < lo(a) || o(a) > hi(a)) return {1.0, 0.0};  // parallel to the slab and outside it
      continue;
    }
    double ta = (lo(a) - o(a)) / ray(a), tb = (hi(a) - o(a)) / ray(a);
    if (ta > tb) std::swap(ta, tb);
    enter = std::max(enter, ta);
    exit = std::min(exit, tb);
  }
  return {enter, exit};
}
}  // namespace

Tracker::Tracker(const PerceptionConfig & config) : config_(config)
{
  const PerceptionConfig & c = config_;
  if (!(c.track_z_max_m > c.track_z_min_m) || !(c.track_link_m > 0.0) || !(c.worker_max_extent_m > 0.0) ||
      !(c.worker_min_height_m >= 0.0) || !(c.worker_footprint_m > 0.0) || !(c.worker_height_m > 0.0) ||
      !(c.track_gate_m > 0.0) || c.track_birth_scans < 2 || !(c.track_min_speed_mps > 0.0) ||
      !(c.track_velocity_window_s > 0.0) || !(c.track_fit_rms_m > 0.0) ||
      !(c.track_edge_share >= 0.0 && c.track_edge_share <= 1.0) || c.track_still_scans < 1 || !(c.track_still_speed_mps >= 0.0) ||
      !(c.track_coast_full_s >= 0.0) || !(c.track_coast_s > c.track_coast_full_s) ||
      !(c.track_candidate_lost_s >= 0.0) || !(c.confirm_s >= 0.0) || c.track_free_rays < 1 || !(c.track_forget_s > 0.0) ||
      c.track_free_scans < 1 || !(c.worker_near_floor_m >= 0.0) ||
      !(c.lidar_fov_down_deg >= 0.0) || !(c.lidar_fov_up_deg >= 0.0) || !(c.worker_near_share >= 0.0 && c.worker_near_share <= 1.0))
    throw std::invalid_argument("Tracker: the tracker's settings are out of range");
}

void Tracker::reset()
{
  objects_.clear();
  statics_.clear();
  next_id_ = next_static_id_ = 1;
  last_t_ = 0.0;
  any_ = false;
}

std::vector<Tracker::Detection> Tracker::detect(const ScanPoints & unexplained) const
{
  const PerceptionConfig & c = config_;
  // The returns in the band, clustered in the horizontal plane: they are binned into kCellM cells, and two cells are
  // linked when their centres are within track_link_m (single linkage over the cells, through a grid of track_link_m
  // buckets; a dense face holds thousands of returns but a few hundred cells: linking the returns themselves cost up to
  // 20 ms a scan in simulation). Deterministic: cells, clusters and members in the order of their first return.
  constexpr double kCellM = 0.05;
  struct PairHash
  {
    std::size_t operator()(const std::pair<long, long> & k) const { return std::hash<long>()(k.first * 73856093L ^ k.second); }
  };
  const auto bin = [](double v, double size) { return static_cast<long>(std::floor(v / size)); };
  std::vector<std::vector<std::size_t>> cells;  // the returns of each occupied cell
  std::vector<Eigen::Vector2d> centres;
  std::unordered_map<std::pair<long, long>, std::size_t, PairHash> cell_index;
  for (std::size_t i = 0; i < unexplained.size(); ++i) {
    const Eigen::Vector3d & p = unexplained.points[i];
    if (p.z() < c.track_z_min_m || p.z() > c.track_z_max_m) continue;
    const std::pair<long, long> key{bin(p.x(), kCellM), bin(p.y(), kCellM)};
    const auto [it, fresh] = cell_index.try_emplace(key, cells.size());
    if (fresh) {
      cells.emplace_back();
      centres.emplace_back((key.first + 0.5) * kCellM, (key.second + 0.5) * kCellM);
    }
    cells[it->second].push_back(i);
  }
  std::unordered_map<std::pair<long, long>, std::vector<int>, PairHash> buckets;  // track_link_m buckets of cells
  for (int k = 0; k < static_cast<int>(cells.size()); ++k)
    buckets[{bin(centres[k].x(), c.track_link_m), bin(centres[k].y(), c.track_link_m)}].push_back(k);
  std::vector<int> parent(cells.size());
  std::iota(parent.begin(), parent.end(), 0);
  const double link2 = c.track_link_m * c.track_link_m;
  for (int k = 0; k < static_cast<int>(cells.size()); ++k) {
    const long bx = bin(centres[k].x(), c.track_link_m), by = bin(centres[k].y(), c.track_link_m);
    for (long dx = -1; dx <= 1; ++dx)
      for (long dy = -1; dy <= 1; ++dy) {
        const auto it = buckets.find({bx + dx, by + dy});
        if (it == buckets.end()) continue;
        for (const int o : it->second) {
          if (o <= k || (centres[o] - centres[k]).squaredNorm() > link2) continue;
          const int ra = find(parent, k), rb = find(parent, o);
          if (ra != rb) parent[std::max(ra, rb)] = std::min(ra, rb);  // the root is the cluster's first cell
        }
      }
  }
  std::vector<std::vector<std::size_t>> clusters;
  std::unordered_map<int, std::size_t> index;
  for (int k = 0; k < static_cast<int>(cells.size()); ++k) {
    const auto [it, fresh] = index.try_emplace(find(parent, k), clusters.size());
    if (fresh) clusters.emplace_back();
    auto & members = clusters[it->second];
    members.insert(members.end(), cells[k].begin(), cells[k].end());
  }
  for (auto & members : clusters) std::sort(members.begin(), members.end());

  std::vector<Detection> out;
  for (const auto & members : clusters) {
    Eigen::Vector3d lo = Eigen::Vector3d::Constant(std::numeric_limits<double>::infinity()), hi = -lo;
    Eigen::Vector2d centroid = Eigen::Vector2d::Zero();
    Eigen::Vector3d sensor = Eigen::Vector3d::Zero();
    for (const std::size_t i : members) {
      lo = lo.cwiseMin(unexplained.points[i]);
      hi = hi.cwiseMax(unexplained.points[i]);
      centroid += unexplained.points[i].head<2>();
      sensor += unexplained.origins[i];
    }
    centroid /= static_cast<double>(members.size());
    sensor /= static_cast<double>(members.size());
    const Eigen::Vector2d origin = sensor.head<2>();
    const Eigen::Vector2d extent = (hi - lo).head<2>();
    // the least height a worker's cluster shows here: worker_min_height_m, or near the sensor a share of what its view
    // shows of a worker at the cluster's range
    double range = std::numeric_limits<double>::infinity();
    for (const std::size_t i : members) range = std::min(range, (unexplained.points[i].head<2>() - origin).norm());
    constexpr double kDeg = M_PI / 180.0;
    const double shown = std::max(0.0, std::min(c.worker_height_m, sensor.z() + range * std::tan(c.lidar_fov_up_deg * kDeg)) -
                                         std::max(c.track_z_min_m, sensor.z() - range * std::tan(c.lidar_fov_down_deg * kDeg)));
    const double least = std::min(c.worker_min_height_m, std::max(c.worker_near_floor_m, c.worker_near_share * shown));
    if (extent.maxCoeff() > c.worker_max_extent_m || hi.z() - lo.z() < least) continue;
    // The worker's footprint, an axis-aligned square as the planners' movers are (the face seen pushed back along the
    // sensor's ray, so a face switch injects no velocity), axis by axis: where the sensor lies outside the returns'
    // extent, the nearest returns are the near face and the centre lies half the side beyond them; where it lies within
    // (it sees one face, from inside the worker's slab), the centre is the middle of the face's extent. Exact for an
    // axis-aligned square seen whole, with one face in view or two.
    const double half = 0.5 * c.worker_footprint_m;
    Eigen::Vector2d center;
    for (int a = 0; a < 2; ++a) {
      if (origin(a) < lo(a)) center(a) = lo(a) + half;
      else if (origin(a) > hi(a)) center(a) = hi(a) - half;
      else center(a) = 0.5 * (lo(a) + hi(a));
    }
    // the silhouette's edges across the sensor's ray (the birth's edge rule)
    Eigen::Vector2d ray = centroid - origin;
    ray = ray.norm() > 1e-9 ? Eigen::Vector2d(ray.normalized()) : Eigen::Vector2d::UnitX();
    const Eigen::Vector2d normal(-ray.y(), ray.x());
    double left = std::numeric_limits<double>::infinity(), right = -left;
    Eigen::Vector2d left_point = Eigen::Vector2d::Zero(), right_point = Eigen::Vector2d::Zero();
    // the returns' mean time (a scan's batches span its period), as offsets from the first return's (exact when they
    // share one)
    const double t0 = unexplained.t[members.front()];
    double when = 0.0;
    for (const std::size_t i : members) {
      const double across = (unexplained.points[i].head<2>() - origin).dot(normal);
      if (across < left) left = across, left_point = unexplained.points[i].head<2>();
      if (across > right) right = across, right_point = unexplained.points[i].head<2>();
      when += unexplained.t[i] - t0;
    }
    const double height = std::max(c.worker_height_m, hi.z());
    Detection d;
    d.t = t0 + when / static_cast<double>(members.size());
    d.top = hi.z();
    d.center = Eigen::Vector3d(center.x(), center.y(), 0.5 * height);
    d.size = Eigen::Vector3d(c.worker_footprint_m, c.worker_footprint_m, height);
    // the box handed out covers every return as well (a cluster up to 0.8 m across stuck out of the square); for a
    // worker it is the square
    const Eigen::Vector2d box_lo = (center - Eigen::Vector2d::Constant(half)).cwiseMin(lo.head<2>());
    const Eigen::Vector2d box_hi = (center + Eigen::Vector2d::Constant(half)).cwiseMax(hi.head<2>());
    d.box_offset = Eigen::Vector3d(0.5 * (box_lo + box_hi).x() - center.x(), 0.5 * (box_lo + box_hi).y() - center.y(), 0.0);
    d.box_size = Eigen::Vector3d(box_hi.x() - box_lo.x(), box_hi.y() - box_lo.y(), height);
    d.left = left_point;
    d.right = right_point;
    d.points = members;
    out.push_back(std::move(d));
  }
  return out;
}

Eigen::Vector3d Tracker::predicted(const Object & object, double t) const
{
  const double tau = t - object.last_seen;
  if (!object.confirmed) return object.center + object.velocity * tau;
  return object.center + object.velocity * coasted(tau, config_.track_coast_full_s, config_.track_coast_s);
}

template <class Part>
Tracker::Fit Tracker::fit(const std::vector<Sample> & h, Part part)
{
  Fit out;
  if (h.size() < 2 || h.back().t - h.front().t < 1e-6) return out;
  double tm = 0.0;
  Eigen::Vector2d pm = Eigen::Vector2d::Zero();
  for (const Sample & s : h) {
    tm += s.t;
    pm += part(s);
  }
  tm /= static_cast<double>(h.size());
  pm /= static_cast<double>(h.size());
  double stt = 0.0;
  Eigen::Vector2d stp = Eigen::Vector2d::Zero();
  for (const Sample & s : h) {
    stt += (s.t - tm) * (s.t - tm);
    stp += (s.t - tm) * (part(s) - pm);
  }
  out.velocity = stp / stt;
  double residual = 0.0;
  for (const Sample & s : h) residual += (part(s) - (pm + out.velocity * (s.t - tm))).squaredNorm();
  out.rms = std::sqrt(residual / static_cast<double>(h.size()));
  return out;
}

bool Tracker::seen_free(const Object & object, double t, const ScanPoints & unexplained, const ScanPoints & clearing) const
{
  const PerceptionConfig & c = config_;
  // the track's box where it is now (as handed out), from the ground to its top
  const Eigen::Vector3d foot = predicted(object, t);
  const Eigen::Vector3d center = foot + object.box_offset;
  const Eigen::Vector3d lo = center - 0.5 * object.box_size, hi = center + 0.5 * object.box_size;
  // A return inside the box is something there (the worker, not a detection in this scan)
  for (const Eigen::Vector3d & p : unexplained.points)
    if (p.z() >= c.track_z_min_m && p.z() <= c.track_z_max_m && (p.array() >= lo.array()).all() && (p.array() <= hi.array()).all())
      return false;
  // rays through the core (the band's floor to the box's top), ending beyond the whole box by the clearing margin; a
  // ray may start inside the box (a box come to rest on the robot)
  const Eigen::Vector3d core_lo(foot.x() - kFreeCoreM, foot.y() - kFreeCoreM, std::max(lo.z(), c.track_z_min_m));
  // its top: the highest return the object showed (the box runs to a worker's height, above a shorter object, where
  // rays pass over it)
  const Eigen::Vector3d core_hi(foot.x() + kFreeCoreM, foot.y() + kFreeCoreM, std::min(hi.z(), std::max(object.top, core_lo.z())));
  int through = 0;
  for (std::size_t i = 0; i < clearing.size(); ++i) {
    const Eigen::Vector3d & o = clearing.origins[i];
    const Eigen::Vector3d & p = clearing.points[i];
    if (((o.array() < core_lo.array()) && (p.array() < core_lo.array())).any() ||
        ((o.array() > core_hi.array()) && (p.array() > core_hi.array())).any())
      continue;  // both on one side of the core
    const double length = (p - o).norm();
    if (!(length > c.clear_margin_m)) continue;
    const auto [enter, exit] = crossing(o, p, core_lo, core_hi);
    if (!(std::min(exit, 1.0) > std::max(enter, 0.0))) continue;
    const double box_exit = crossing(o, p, lo, hi).second;
    if (box_exit * length < length - c.clear_margin_m && ++through >= c.track_free_rays) return true;
  }
  return false;
}

bool Tracker::shadowed(const Eigen::Vector3d & lo, const Eigen::Vector3d & hi, const Eigen::Vector3d & sensor, double t) const
{
  const double z = 0.5 * (lo.z() + hi.z());
  const std::vector<Eigen::Vector3d> samples{{0.5 * (lo.x() + hi.x()), 0.5 * (lo.y() + hi.y()), z}, {lo.x(), lo.y(), z},
                                             {lo.x(), hi.y(), z}, {hi.x(), lo.y(), z}, {hi.x(), hi.y(), z}};
  for (const Object & object : objects_) {
    if (!object.confirmed) continue;
    const Eigen::Vector3d center = predicted(object, t) + object.box_offset;
    const Eigen::Vector3d box_lo = center - 0.5 * object.box_size, box_hi = center + 0.5 * object.box_size;
    for (const Eigen::Vector3d & sample : samples) {
      const auto [enter, exit] = crossing(sensor, sample, box_lo, box_hi);
      if (std::min(exit, 1.0) > std::max(enter, 0.0)) return true;
    }
  }
  return false;
}

TrackerResult Tracker::update(const ScanPoints & unexplained, double t, const VoxelLayer * layer, const ScanPoints * clearing)
{
  if (any_ && !(t > last_t_)) throw std::invalid_argument("Tracker: a scan that does not end after the previous one");
  any_ = true;
  last_t_ = t;
  const PerceptionConfig & c = config_;
  TrackerResult result;
  result.static_points.assign(unexplained.size(), true);
  std::vector<Detection> detections = detect(unexplained);
  std::vector<bool> used(detections.size(), false);

  // A confirmed track's nearest detection within its gate is the track's; a static record's overlap does not take it (a
  // worker brushing past a post would coast), confirmed voxels still do (below)
  std::vector<bool> claimed(detections.size(), false);
  {
    std::vector<std::tuple<double, std::size_t, std::size_t>> near;  // (distance, object, detection)
    for (std::size_t o = 0; o < objects_.size(); ++o) {
      if (!objects_[o].confirmed) continue;
      for (std::size_t d = 0; d < detections.size(); ++d) {
        const double distance = (detections[d].center.head<2>() - predicted(objects_[o], detections[d].t).head<2>()).norm();
        if (distance <= c.track_gate_m) near.emplace_back(distance, o, d);
      }
    }
    std::sort(near.begin(), near.end());
    std::vector<bool> taken(objects_.size(), false);
    for (const auto & [distance, o, d] : near) {
      if (taken[o] || claimed[d]) continue;
      taken[o] = claimed[d] = true;
    }
  }

  // detections over a static record, or mostly on voxels the layer has confirmed (a static shape the layer knows is
  // neither a candidate nor a track's), are static evidence
  for (std::size_t d = 0; d < detections.size(); ++d) {
    if (!claimed[d])
      for (Static & s : statics_)
        if (overlaps(detections[d].center, detections[d].size, s.center, s.size)) {
          // Its occupant on the spot, or (the farthest this scan) moving off it; the first offset seen after the
          // occupant was last on the spot
          const Eigen::Vector2d at = detections[d].center.head<2>(), spot = s.center.head<2>();
          const double off = (at - spot).norm();
          if (s.last_seen != t || off > (s.last_at - spot).norm()) s.last_at = at;
          if (off <= kStepOffM) {
            s.held = t;
            s.first_off = std::numeric_limits<double>::infinity();
          } else if (!std::isfinite(s.first_off)) {
            s.first_off = off;
          }
          s.last_seen = t;
          used[d] = true;
        }
    if (used[d] || layer == nullptr) continue;
    std::size_t confirmed = 0;
    for (const std::size_t i : detections[d].points)
      confirmed += layer->state(layer->voxel_of(unexplained.points[i])) == VoxelState::Occupied;
    used[d] = 2 * confirmed >= detections[d].points.size();
  }

  // association: nearest predicted centre (at the detection's time) within the gate, greedy (by distance, then object,
  // then detection)
  std::vector<std::tuple<double, std::size_t, std::size_t>> pairs;  // (distance, object, detection)
  for (std::size_t o = 0; o < objects_.size(); ++o)
    for (std::size_t d = 0; d < detections.size(); ++d) {
      if (used[d]) continue;
      const double distance = (detections[d].center.head<2>() - predicted(objects_[o], detections[d].t).head<2>()).norm();
      if (distance <= c.track_gate_m) pairs.emplace_back(distance, o, d);
    }
  std::sort(pairs.begin(), pairs.end());
  std::vector<bool> associated(objects_.size(), false);
  std::vector<bool> remove(objects_.size(), false);
  for (const auto & [distance, o, d] : pairs) {
    if (associated[o] || used[d]) continue;
    associated[o] = used[d] = true;
    Object & object = objects_[o];
    const Detection & detection = detections[d];
    const double previous = object.last_seen;
    object.center = detection.center;
    object.size = detection.size;
    object.box_offset = detection.box_offset;
    object.box_size = detection.box_size;
    object.last_seen = detection.t;
    object.missed = 0;
    object.free_scans = 0;
    object.top = std::max(object.top, detection.top);
    ++object.scans;
    object.history.push_back({detection.t, detection.center, detection.left, detection.right});
    while (object.history.size() > 2 && detection.t - object.history.front().t > c.track_velocity_window_s + 1e-9)
      object.history.erase(object.history.begin());
    const Fit body = fit(object.history, [](const Sample & s) { return Eigen::Vector2d(s.center.head<2>()); });
    const Fit left = fit(object.history, [](const Sample & s) { return s.left; });
    const Fit right = fit(object.history, [](const Sample & s) { return s.right; });
    const Eigen::Vector3d fitted(body.velocity.x(), body.velocity.y(), 0.0);
    // a body's silhouette edges move with it; a static shape revealed piece by piece keeps its far edge still
    const double speed = body.velocity.norm();
    const Eigen::Vector2d along = speed > 0.0 ? Eigen::Vector2d(body.velocity / speed) : Eigen::Vector2d::Zero();
    const bool edges_move = std::min(left.velocity.dot(along), right.velocity.dot(along)) >= c.track_edge_share * speed;
    object.still_scans = fitted.norm() < c.track_still_speed_mps ? object.still_scans + 1 : 0;
    object.velocity = object.still_scans >= c.track_still_scans ? Eigen::Vector3d::Zero() : fitted;
    // birth: as many samples within the fit's window as detections asked for
    if (!object.confirmed && static_cast<int>(object.history.size()) >= c.track_birth_scans &&
        speed >= c.track_min_speed_mps && body.rms <= c.track_fit_rms_m && edges_move) {
      object.confirmed = true;
      // Born of a worker that stepped off a spot: the spot goes back to the layer (below)
      object.release_pending = object.from != 0;
    }
    if (!object.confirmed && detection.t - object.first_seen >= c.confirm_s - 1e-9) {
      // it did not move: static evidence from now on, with the confirmation its detections accumulated
      StaticCredit credit;
      credit.since = object.first_seen;
      credit.last = previous;
      credit.hits = object.scans - 1;
      for (const std::size_t i : detection.points) {
        credit.points.points.push_back(unexplained.points[i]);
        credit.points.origins.push_back(unexplained.origins[i]);
        credit.points.t.push_back(unexplained.t[i]);
        credit.points.batch.push_back(unexplained.batch[i]);
      }
      result.turned_static.push_back(std::move(credit));
      // the spot: its footprint square and its returns' box, grown by the margin; in z its returns' extent grown by the
      // margin (not the column above or below the worker)
      const Eigen::Vector2d square = 0.5 * detection.size.head<2>(), box = 0.5 * detection.box_size.head<2>();
      const Eigen::Vector2d box_center = (detection.center + detection.box_offset).head<2>();
      double z_lo = std::numeric_limits<double>::infinity(), z_hi = -z_lo;
      for (const std::size_t i : detection.points) {
        z_lo = std::min(z_lo, unexplained.points[i].z());
        z_hi = std::max(z_hi, unexplained.points[i].z());
      }
      Static stood;
      stood.center = detection.center;
      stood.size = detection.size;
      stood.last_seen = stood.held = t;
      stood.last_at = detection.center.head<2>();
      stood.id = next_static_id_++;
      stood.stood = true;
      stood.began = object.first_seen;
      stood.lo << (detection.center.head<2>() - square).cwiseMin(box_center - box), z_lo;
      stood.hi << (detection.center.head<2>() + square).cwiseMax(box_center + box), z_hi;
      stood.lo -= Eigen::Vector3d::Constant(kCreditMarginM);
      stood.hi += Eigen::Vector3d::Constant(kCreditMarginM);
      statics_.push_back(stood);
      remove[o] = true;
      continue;
    }
    for (const std::size_t i : detection.points) result.static_points[i] = false;
  }

  // A candidate missed in two scans running whose returns are still there, no longer a worker-sized cluster (seen up
  // close, partly), is static evidence as well: the static returns within its square grown by kCreditMarginM get the
  // confirmation its detections accumulated (else they would restart it, confirm_s late: a static box ahead of the
  // robot was struck so). Two scans, its own square and not the returns of this scan's new detections (a walking
  // candidate missed once, or beside a new one, is not turned static).
  std::vector<bool> fresh(unexplained.size(), false);  // the returns of the detections that become new candidates
  for (std::size_t d = 0; d < detections.size(); ++d)
    if (!used[d])
      for (const std::size_t i : detections[d].points) fresh[i] = true;
  for (std::size_t o = 0; o < objects_.size(); ++o) {
    if (associated[o] || remove[o] || objects_[o].confirmed) continue;
    Object & object = objects_[o];
    if (++object.missed < 2) continue;
    const Eigen::Vector2d half = 0.5 * object.size.head<2>() + Eigen::Vector2d::Constant(kCreditMarginM);
    StaticCredit credit;
    for (std::size_t i = 0; i < unexplained.size(); ++i) {
      if (!result.static_points[i] || fresh[i]) continue;
      if (((unexplained.points[i].head<2>() - object.center.head<2>()).cwiseAbs().array() > half.array()).any()) continue;
      credit.points.points.push_back(unexplained.points[i]);
      credit.points.origins.push_back(unexplained.origins[i]);
      credit.points.t.push_back(unexplained.t[i]);
      credit.points.batch.push_back(unexplained.batch[i]);
    }
    if (credit.points.size() == 0) continue;
    credit.since = object.first_seen;
    credit.last = object.last_seen;
    credit.hits = object.scans;
    Static lost;
    lost.center = object.center;
    lost.size = object.size;
    lost.last_seen = t;
    lost.id = next_static_id_++;
    // A candidate born of a standing worker's record is that worker, stepped aside and now seen only partly. Its record
    // is a standing worker's too (exported, and a spot to hand back when it walks off); else the worker was an ordinary
    // obstacle once its first record was forgotten
    const auto origin = std::find_if(statics_.begin(), statics_.end(), [&](const Static & s) { return s.id == object.from; });
    if (object.from != 0 && origin != statics_.end() && origin->stood) {
      lost.stood = true;
      lost.began = object.first_seen;
      lost.held = t;
      lost.last_at = object.center.head<2>();
      double z_lo = std::numeric_limits<double>::infinity(), z_hi = -z_lo;
      for (const Eigen::Vector3d & point : credit.points.points) {
        z_lo = std::min(z_lo, point.z());
        z_hi = std::max(z_hi, point.z());
      }
      // its height is the worker's as it was known standing, not this partial view's (else, seen whole again and
      // walking off, it would hand back only the part below the partial view's top)
      lost.size = lost.size.cwiseMax(origin->size);
      lost.lo << object.center.head<2>() - half, std::min(z_lo - kCreditMarginM, origin->lo.z());
      lost.hi << object.center.head<2>() + half, std::max(z_hi + kCreditMarginM, origin->hi.z());
    }
    result.turned_static.push_back(std::move(credit));
    statics_.push_back(lost);
    remove[o] = true;
  }

  // objects without a detection: candidates are dropped; tracks coast and end when their space is seen free (a stopped
  // worker the robot waits beside, with no detection up close, keeps its full box until then), else when forgotten out
  // of view
  for (std::size_t o = 0; o < objects_.size(); ++o) {
    if (associated[o] || remove[o]) continue;
    const Object & object = objects_[o];
    if (object.confirmed) {  // seen free in track_free_scans scans running
      if (clearing != nullptr && seen_free(object, t, unexplained, *clearing)) ++objects_[o].free_scans;
      else objects_[o].free_scans = 0;
    }
    const bool gone = object.confirmed
                        ? t - object.last_seen > c.track_forget_s || objects_[o].free_scans >= c.track_free_scans
                        : t - object.last_seen > c.track_candidate_lost_s;
    if (gone) {
      if (object.confirmed) result.ended.push_back("track/" + std::to_string(object.id));
      remove[o] = true;
    }
  }
  std::vector<Object> kept;
  for (std::size_t o = 0; o < objects_.size(); ++o)
    if (!remove[o]) {
      objects_[o].seen = associated[o];
      kept.push_back(std::move(objects_[o]));
    }
  objects_ = std::move(kept);

  // A track born of a worker that stepped off a spot hands the spot back once nothing has been seen on it since and no
  // track stands between the sensor and it (a shape there could be hidden). It hands it back a single time.
  Eigen::Vector3d sensor = Eigen::Vector3d::Zero();
  const ScanPoints & rays = clearing != nullptr && clearing->size() > 0 ? *clearing : unexplained;
  for (const Eigen::Vector3d & o : rays.origins) sensor += o;
  for (Object & object : objects_) {
    if (!object.release_pending || rays.size() == 0) continue;
    const auto spot = std::find_if(statics_.begin(), statics_.end(), [&](const Static & s) { return s.id == object.from; });
    if (spot != statics_.end() && spot->last_seen > object.from_since + 1e-9) {  // something on it again: it keeps it
      object.from = 0;
      object.release_pending = false;
      continue;
    }
    if (shadowed(object.from_lo, object.from_hi, sensor / static_cast<double>(rays.size()), t)) continue;
    result.walked_off.push_back({object.from_lo, object.from_hi, object.from_began, object.from_since});
    if (spot != statics_.end()) statics_.erase(spot);
    const int id = object.from;
    for (Object & other : objects_)
      if (other.from == id) {
        other.from = 0;
        other.release_pending = false;
      }
  }

  // new candidates, their returns held out
  for (std::size_t d = 0; d < detections.size(); ++d) {
    if (used[d]) continue;
    Object object;
    object.id = next_id_++;
    object.center = detections[d].center;
    object.size = detections[d].size;
    object.box_offset = detections[d].box_offset;
    object.box_size = detections[d].box_size;
    object.first_seen = object.last_seen = detections[d].t;
    object.top = detections[d].top;
    object.scans = 1;
    object.seen = true;
    object.history.push_back({detections[d].t, detections[d].center, detections[d].left, detections[d].right});
    // Where a worker was just seen stepping off its spot (its occupant last seen off the spot's centre; a shape
    // appearing beside a spot still held is no one stepping off it)
    double nearest = std::numeric_limits<double>::infinity();
    for (const Static & s : statics_) {
      const double distance = (detections[d].center.head<2>() - s.last_at).norm();
      if (!s.stood || t - s.last_seen > kWalkedOffS + 1e-9 || s.held >= s.last_seen - 1e-9 || s.first_off > kFirstOffM)
        continue;
      if (distance > c.track_gate_m || distance >= nearest) continue;
      nearest = distance;
      object.from = s.id;
      object.from_since = s.last_seen;
      object.from_began = s.began;
      object.from_lo = s.lo;
      object.from_hi = s.hi;
    }
    objects_.push_back(std::move(object));
    for (const std::size_t i : detections[d].points) result.static_points[i] = false;
  }
  // a record is forgotten unseen for track_coast_s, unless a candidate or track still refers to it (the release's check
  // that nothing is on the spot again needs the record)
  statics_.erase(std::remove_if(statics_.begin(), statics_.end(),
                                [&](const Static & s) {
                                  const bool referred = std::any_of(objects_.begin(), objects_.end(),
                                                                    [&](const Object & o) { return o.from == s.id; });
                                  return t - s.last_seen > c.track_coast_s && !referred;
                                }),
                 statics_.end());

  // who stands now, and where. A stood record seen within track_coast_s (hidden for a moment, it is still standing: no
  // flicker for the worker policy), at the place its occupant was last seen on it (a step sideways, a partial first
  // view). One whose occupant has stepped off it and is not yet a track (a candidate born of it: the track's birth
  // takes about a second, and a worker who stops again never gets one) is exported where that candidate is now, so the
  // planners do not lose a worker they knew of. Once the track is born it speaks for the worker.
  for (const Static & s : statics_) {
    if (!s.stood) continue;
    // of the objects born of it: a confirmed track speaks for the worker; else the candidate seen last (not the first
    // listed, which may be a stale one about to be dropped)
    const Object * stepped = nullptr;
    bool tracked = false;
    for (const Object & o : objects_) {
      if (o.from != s.id) continue;
      tracked = tracked || o.confirmed;
      if (!stepped || o.last_seen > stepped->last_seen) stepped = &o;
    }
    if (tracked) continue;
    Eigen::Vector3d center = s.center;
    if (stepped != nullptr) {
      center.head<2>() = stepped->center.head<2>();
    } else {
      if (t - s.last_seen > c.track_coast_s + 1e-9) continue;
      center.head<2>() = s.last_at;
    }
    result.standing.push_back({"stood/" + std::to_string(s.id), center, s.size, s.began});
  }

  // the tracks at the scan's end (from their detections' own times), each box covering its returns
  for (const Object & object : objects_) {
    if (!object.confirmed) continue;
    const double tau = t - object.last_seen;
    Track track;
    track.name = "track/" + std::to_string(object.id);
    track.center = predicted(object, t) + object.box_offset;
    track.size = object.box_size;
    track.velocity = object.velocity * coast_share(tau, c.track_coast_full_s, c.track_coast_s);
    track.stamp = t;
    track.coasting = !object.seen;
    result.tracks.push_back(std::move(track));
  }
  return result;
}
}  // namespace wholebody::perception
