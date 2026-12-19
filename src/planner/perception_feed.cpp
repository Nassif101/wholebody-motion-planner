#include "wholebody/planner/perception_feed.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace wholebody::planner
{
PerceptionFeed::PerceptionFeed(double latency_s, medium::DeliveryRule rule) : latency_(latency_s), rule_(rule)
{
  if (!std::isfinite(latency_) || latency_ < 0.0) throw std::invalid_argument("PerceptionFeed: latency >= 0");
}

void PerceptionFeed::push(perception::PerceptionUpdate update, double ready_at)
{
  if (any_pushed_ && !(update.t_scan_end > last_pushed_))
    throw std::invalid_argument("PerceptionFeed: an update that does not end after the last one");
  // a ready time that never comes would hold every later update behind it
  if (std::isnan(ready_at) || ready_at == std::numeric_limits<double>::infinity())
    throw std::invalid_argument("PerceptionFeed: a ready time is finite (or -inf: ready before anyone asks)");
  any_pushed_ = true;
  last_pushed_ = update.t_scan_end;
  if (ready_at > update.t_scan_end + latency_ + 1e-9) ++misses_;
  pending_.push_back({std::move(update), ready_at});
}

void PerceptionFeed::apply(mpc::World & world, double t)
{
  // 1e-9: a scan end and a latency that sum to the cycle's time in decimal must not miss it by rounding. An update
  // made on a perception thread waits for its ready time too (AssumedDelay), or for that alone (Ready); one pushed
  // without a ready time is due by the latency alone
  const auto due = [&] {
    const double ready = pending_.front().ready_at;
    if (rule_ == medium::DeliveryRule::Ready && std::isfinite(ready)) return ready <= t + 1e-9;
    return pending_.front().update.t_scan_end + latency_ <= t + 1e-9 && ready <= t + 1e-9;
  };
  while (!pending_.empty() && due()) {
    perception::PerceptionUpdate & update = pending_.front().update;
    for (const perception::Track & old : tracks_) {
      const bool kept = std::any_of(update.tracks.begin(), update.tracks.end(),
                                    [&](const perception::Track & track) { return track.name == old.name; });
      if (!kept) ended_.push_back(old.name);
    }
    boxes_ = std::move(update.boxes);
    tracks_ = std::move(update.tracks);
    standing_ = std::move(update.standing);
    if (update.route) route_ = std::move(update.route);
    applied_scan_end_ = update.t_scan_end;
    ++applied_;
    pending_.pop_front();
  }
  std::vector<mpc::ObstacleBox> boxes;
  boxes.reserve(boxes_.size());
  for (const perception::PerceivedBox & box : boxes_) {
    Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
    pose.translation() = (box.box.lo + box.box.hi) / 2.0;
    boxes.push_back({box.name, pose, box.box.hi - box.box.lo});
  }
  world.set_perceived(std::move(boxes));
  for (const std::string & name : ended_) world.remove_mover(name);
  ended_.clear();
  for (const perception::Track & track : tracks_) world.update_track(track.name, track.center, 0.0, track.size, track.velocity, track.stamp);
  std::vector<mpc::StandingWorker> standing;  // annotations for the worker policy, never obstacles
  standing.reserve(standing_.size());
  for (const perception::StandingDetection & s : standing_) standing.push_back({s.name, s.center, s.size, s.since});
  world.set_standing_workers(std::move(standing));
}

std::optional<std::vector<routing::Cell>> PerceptionFeed::take_route()
{
  auto route = std::move(route_);
  route_.reset();
  return route;
}

void PerceptionFeed::reset()
{
  pending_.clear();
  misses_ = 0;
  boxes_.clear();
  tracks_.clear();
  standing_.clear();
  ended_.clear();
  route_.reset();
  last_pushed_ = 0.0;
  applied_scan_end_ = -1.0;
  any_pushed_ = false;
  applied_ = 0;
}
}  // namespace wholebody::planner
