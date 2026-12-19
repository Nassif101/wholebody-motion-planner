#include "wholebody/perception/perception.hpp"

#include <chrono>
#include <cmath>
#include <stdexcept>

namespace wholebody::perception
{
Perception::Perception(PerceptionConfig config, SelfFilter self, MapSubtraction known,
                       std::shared_ptr<const wholebody::routing::GridSnapshot> route_grid)
: config_(config), self_(std::move(self)), known_(std::move(known)), route_grid_(std::move(route_grid)), tracker_(config),
  layer_(config),
  export_(config)
{
}

void Perception::reset()
{
  tracker_.reset();
  layer_.clear();
  export_.reset();
  boxes_.clear();
  boxes_revision_ = route_revision_ = layer_.revision();
  last_route_t_ = last_t_ = 0.0;
  any_ = any_route_ = false;
}

void Perception::check(const wholebody::routing::LidarObservation & observation)
{
  wholebody::routing::validate(observation);
  for (const auto & batch : observation.batches)
    if (std::abs(batch.sensor.x) > kMaxCoordinateM || std::abs(batch.sensor.y) > kMaxCoordinateM ||
        std::abs(batch.sensor.z) > kMaxCoordinateM)
      throw std::invalid_argument("Perception: a sensor farther than kMaxCoordinateM from the map's origin");
}

PerceptionUpdate Perception::update(const wholebody::routing::LidarObservation & observation)
{
  const auto start = std::chrono::steady_clock::now();
  check(observation);
  if (any_ && !(observation.t_end > last_t_))
    throw std::invalid_argument("Perception: an observation that does not end after the previous one");
  any_ = true;
  last_t_ = observation.t_end;
  PerceptionUpdate update;
  update.t_scan_end = observation.t_end;

  ScanPoints points = to_map_points(observation);
  update.self_removed = self_.apply(observation, points);
  const ScanPoints clearing = points;  // every return that is not the robot's own crossed free space up to its end
  update.known_removed = known_.apply(points);
  update.unexplained = points.size();
  // the tracker's returns (tracks' and candidates') leave the layer's hits, their rays stay in `clearing`; a candidate
  // that turned out static keeps the confirmation it accumulated
  TrackerResult tracked = tracker_.update(points, observation.t_end, &layer_, &clearing);
  for (const StaticCredit & credit : tracked.turned_static) layer_.credit(credit.points, credit.since, credit.last, credit.hits);
  // a worker that stood still and walked off takes its spot's voxels along (nothing may see through it)
  for (const WalkedOff & spot : tracked.walked_off) layer_.release(spot.lo, spot.hi, spot.began, spot.since);
  update.released = tracked.walked_off.size();
  std::vector<bool> held(points.size());
  for (std::size_t i = 0; i < held.size(); ++i) held[i] = !tracked.static_points[i];
  update.tracked = erase_points(points, held);
  update.tracks = std::move(tracked.tracks);
  update.ended_tracks = std::move(tracked.ended);
  update.standing = std::move(tracked.standing);
  layer_.integrate(clearing, points, observation.t_end);

  if (layer_.revision() != boxes_revision_) {
    boxes_ = export_.update(layer_);
    boxes_revision_ = layer_.revision();
  }
  update.boxes = boxes_;
  if (route_grid_ && layer_.revision() != route_revision_ &&
      (!any_route_ || observation.t_end - last_route_t_ >= config_.route_period_s - 1e-9)) {
    update.route = route_cells(layer_, *route_grid_);
    route_revision_ = layer_.revision();
    last_route_t_ = observation.t_end;
    any_route_ = true;
  }
  update.compute_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
  return update;
}
}  // namespace wholebody::perception
