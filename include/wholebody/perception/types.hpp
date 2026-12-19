#pragma once
// The perception pipeline's plain types. Everything is in the map frame and on the robot's clock.
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <Eigen/Core>

#include "wholebody/routing/grid.hpp"
#include "wholebody/routing/observation.hpp"

namespace wholebody::perception
{
// The values were chosen and checked on ensembles of runs with a simulated Livox Mid-360.
struct PerceptionConfig
{
  double voxel_m = 0.05;
  double z_min_m = 0.05, z_max_m = 2.2;  // the height band integrated: above the ground's noise, to the panel's top + 0.3 m
  double range_m = 6.0;                  // from the sensor: the medium planner's view (8 s at 0.8 of v_max) plus braking and room
  // The robot's and the panel's primitives grown by this: 5 sigma of the range noise. On the simulated lidar's scans
  // (581 000 robot and panel returns) 2.8 % survive at 0.03 m, 0.02 % at 0.06 m, none from 0.08 m on,
  // and the filter takes nothing from the rest of the world up to 0.12 m.
  double self_tolerance_m = 0.10;
  double map_tolerance_m = 0.06;         // 3 sigma of the lidar's 0.02 m range noise
  double confirm_s = 2.0, gap_s = 1.0, decay_s = 10.0;  // the persistence (decay_s: in view, see below)
  // A voxel is confirmed when this many scans hit it within its streak (and the streak spans confirm_s): the range
  // noise is an unbounded Gaussian, so a rare return more than map_tolerance_m off a known wall recurs in a voxel.
  int confirm_hits = 5;
  double latency_s = 0.1;                // the delay from a scan's end to its results reaching the planners
  double route_period_s = 0.5;           // the route layer at 2 Hz
  int max_boxes = 64;
  // Before the confirmed voxels are merged into boxes, gaps of at most this many voxels between two of them along an
  // axis are filled: range noise leaves a surface ragged (one obstacle needed 24 to 416 exact boxes on the simulated
  // lidar's scans, 6 to 118 with gaps of two filled), and the filling stays inside the obstacle's own extent.
  int fill_gap_voxels = 2;
  // A scan hits a voxel when its unexplained returns there are at least this share of the rays that reached the voxel
  // (returns in it, rays through it, rays ending within clear_margin_m behind it). Close to a known wall a voxel in
  // front of it sees dozens of the wall's rays a scan and, rarely, one stray return: that is not a hit. A thin pole
  // with a third of the rays ending on it is.
  double hit_share = 0.1;
  // An occupied voxel is cleared when rays passed through it in this many scans since a scan last hit it AND that hit
  // is at least clear_s old: at range a surface voxel gets less than one return a scan while rays pass through its
  // empty part every scan (a beam's lowest voxel holds a few centimetres of beam).
  int clear_scans = 3;
  double clear_s = 1.0;
  // A ray clears up to this far short of its end: the surface it ended on scatters over 5 sigma of the range noise, so
  // a ray ending just behind a voxel is not evidence that the voxel is free. Such a ray still shows the voxel was in
  // view: decay_s counts the scan time a voxel was in view (rays through it or ending within this margin behind it)
  // without a hit. A voxel no ray reaches (the robot looks away, the blind zone, the panel's shadow, returns the
  // self-filter took) is neither cleared nor forgotten.
  double clear_margin_m = 0.10;

  // The tracker. The unexplained returns between these heights are clustered in the horizontal plane over 5 cm cells,
  // linked when the cells' centres are closer than track_link_m. A cluster at most worker_max_extent_m across and at
  // least worker_min_height_m tall is a worker detection: a worker_footprint_m square at least worker_height_m tall,
  // its near face at the nearest return (one visible face pushed back along the sensor's ray, so a face switch injects
  // no velocity). Any other cluster, and every return outside the band, is static evidence for the voxel layer.
  double track_z_min_m = 0.05, track_z_max_m = 2.2;  // the layer's band (no worker's return enters it)
  double track_link_m = 0.30;
  double worker_max_extent_m = 0.8, worker_min_height_m = 0.8;
  // The near field: close to the sensor a worker shows less than its height (the lidar's view spans lidar_fov_down_deg
  // below to lidar_fov_up_deg above its horizon: the Livox Mid-360's); there the least height asked is
  // worker_near_share of what the view shows of a worker_height_m worker at the cluster's range, if that is below
  // worker_min_height_m (half a metre from the sensor the view shows about 0.6 m of a worker, so a stopped worker the
  // robot waits beside stayed no detection and its track ended).
  double lidar_fov_down_deg = 7.0, lidar_fov_up_deg = 52.0;
  double worker_near_share = 0.8;
  // ... but never below worker_near_floor_m (under the sensor the view shows nothing, and a low shape beside the robot
  // became a worker candidate, held out of the layer)
  double worker_near_floor_m = 0.35;
  double worker_footprint_m = 0.5, worker_height_m = 1.8;
  // A detection belongs to the object whose predicted centre is nearest, within track_gate_m (greedy, nearest first).
  double track_gate_m = 0.6;
  // A candidate becomes a track after track_birth_scans detections moving at least track_min_speed_mps (the velocity a
  // least-squares fit over the last track_velocity_window_s) with their centres within track_fit_rms_m (RMS) of the
  // fitted line and both edges of its silhouette moving along with it, each at least track_edge_share of its speed; one
  // that has not after confirm_s is static evidence, crediting the voxel layer with its scans (it keeps its accumulated
  // confirmation), and so are later detections overlapping it. In simulation, static shapes the passing robot revealed
  // piece by piece looked like slow walkers: clusters whose centres jumped for 3-4 scans (fit RMS 0.04-0.10 m, a fitted
  // 0.4-1.5 m/s; hence five detections and the fit), and a shelf's corner revealed smoothly (0.24 m/s, RMS 0.01 m)
  // whose far edge stood still (its slower edge 0.0-0.29 of the speed; the workers' 0.77-1.1).
  int track_birth_scans = 5;
  double track_fit_rms_m = 0.03;
  double track_edge_share = 0.5;
  double track_min_speed_mps = 0.2;
  double track_velocity_window_s = 0.5;
  // The dead band: a track's velocity is zero after track_still_scans detections fitted below track_still_speed_mps.
  int track_still_scans = 3;
  double track_still_speed_mps = 0.1;
  // Without detections a track coasts: its velocity followed for track_coast_full_s, then fading linearly to zero at
  // track_coast_s, where its box comes to rest. It ends when its space is seen free (not on a timer): in
  // track_free_scans scans running, at least track_free_rays rays pass through its box's core (to the highest return it
  // showed) and end beyond the box by clear_margin_m, and no return lies inside it; else after track_forget_s without a
  // detection (out of view). A candidate unseen for track_candidate_lost_s is dropped (as long as the layer keeps a
  // streak, gap_s, so a static shape hidden for a moment keeps the confirmation its scans accumulated); a static record
  // unseen for track_coast_s is forgotten.
  double track_coast_full_s = 0.5, track_coast_s = 1.5;
  int track_free_rays = 5, track_free_scans = 2;
  double track_forget_s = 10.0;
  double track_candidate_lost_s = 1.0;
};

// A scan's returns in the map frame, index-aligned: the point, the sensor's position when it was measured, its batch's
// time and its batch's index in the observation it came from. Filters remove points and keep the alignment.
struct ScanPoints
{
  std::vector<Eigen::Vector3d> points, origins;
  std::vector<double> t;
  std::vector<std::uint32_t> batch;
  std::size_t size() const { return points.size(); }
};

// The pipeline works within this distance of the map's origin on every axis (its grids index cells of centimetres
// with integers).
inline constexpr double kMaxCoordinateM = 1.0e4;

// Every point of the observation with its batch's sensor pose (wholebody::routing::to_map). A point that is not finite
// (a lidar driver's "no return"), or farther than kMaxCoordinateM from the map's origin on an axis, is left out.
ScanPoints to_map_points(const wholebody::routing::LidarObservation & observation);

// An axis-aligned box in the map frame.
struct Aabb
{
  Eigen::Vector3d lo, hi;
};

// A perceived static obstacle as the planners get it: a box of confirmed voxels, named "perceived/<id>". The name stays
// with the box while its voxels persist (the MPC keeps state per obstacle pair).
struct PerceivedBox
{
  std::string name;
  Aabb box;
};

// A tracked moving object, named "track/<id>": its box's centre, full size and velocity at `stamp`.
struct Track
{
  std::string name;
  Eigen::Vector3d center = Eigen::Vector3d::Zero(), size = Eigen::Vector3d::Zero(), velocity = Eigen::Vector3d::Zero();
  double stamp = 0.0;
  bool coasting = false;  // no detection in the last scan
};

// A worker-sized detection that stood still for confirm_s, where it is seen now: on the spot, moved over a little, or
// stepped off and not yet a track. (Its obstacle is the perceived box its returns make; this says "a person is here" to
// the worker policy.)
struct StandingDetection
{
  std::string name;              // "stood/<id>", stable while it stands
  Eigen::Vector3d center, size;  // the worker's footprint square and height; the box's centre (z: half the height)
  double since = 0.0;            // its first detection there (s)
};

// What one observation produced. `route` is set at most every route_period_s, when the confirmed voxels changed.
struct PerceptionUpdate
{
  double t_scan_end = 0.0;
  std::vector<PerceivedBox> boxes;
  std::vector<Track> tracks;               // confirmed tracks, coasting included
  std::vector<std::string> ended_tracks;  // tracks the tracker removed with this observation
  std::vector<StandingDetection> standing;  // the workers found standing, by name
  std::optional<std::vector<wholebody::routing::Cell>> route;
  std::size_t self_removed = 0, known_removed = 0, unexplained = 0;
  std::size_t tracked = 0;  // unexplained returns held out of the voxel layer (tracks' and candidates')
  std::size_t released = 0;  // spots handed back to the layer by workers that walked off
  double compute_s = 0.0;  // update()'s wall time, for timing only: it never feeds a result
};

// Removes the points flagged in `remove` (one flag per point) and returns how many; the alignment is kept.
std::size_t erase_points(ScanPoints & points, const std::vector<bool> & remove);
}  // namespace wholebody::perception
