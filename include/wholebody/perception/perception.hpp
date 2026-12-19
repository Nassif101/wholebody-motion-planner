#pragma once
// The perception pipeline per lidar observation: map-frame points, the self-filter, map subtraction, the tracker
// (worker tracks; their returns and the candidates' stay out of the layer), the persistent voxel layer and its exports.
// Deterministic: its outputs depend only on the observations given (compute_s aside).
#include <memory>

#include "wholebody/perception/box_export.hpp"
#include "wholebody/perception/map_subtraction.hpp"
#include "wholebody/perception/route_layer.hpp"
#include "wholebody/perception/self_filter.hpp"
#include "wholebody/perception/tracker.hpp"
#include "wholebody/perception/voxel_layer.hpp"

namespace wholebody::perception
{
class Perception
{
public:
  // `route_grid`: the route planner's grid for the route layer; null: no route layer (runs without generated routes).
  Perception(PerceptionConfig config, SelfFilter self, MapSubtraction known,
             std::shared_ptr<const wholebody::routing::GridSnapshot> route_grid);
  // std::invalid_argument for an observation that routing::validate refuses, one with a sensor farther than
  // kMaxCoordinateM from the map's origin, or one that does not end after the previous one. A refused observation
  // changes nothing.
  PerceptionUpdate update(const wholebody::routing::LidarObservation & observation);
  // What update() refuses whatever came before: std::invalid_argument for an observation that routing::validate
  // refuses or one with a sensor farther than kMaxCoordinateM from the map's origin.
  static void check(const wholebody::routing::LidarObservation & observation);
  const VoxelLayer & layer() const { return layer_; }
  const PerceptionConfig & config() const { return config_; }
  void reset();

private:
  PerceptionConfig config_;
  SelfFilter self_;
  MapSubtraction known_;
  std::shared_ptr<const wholebody::routing::GridSnapshot> route_grid_;
  Tracker tracker_;
  VoxelLayer layer_;
  BoxExport export_;
  std::vector<PerceivedBox> boxes_;
  std::uint64_t boxes_revision_ = 0, route_revision_ = 0;
  double last_route_t_ = 0.0, last_t_ = 0.0;
  bool any_ = false, any_route_ = false;
};
}  // namespace wholebody::perception
