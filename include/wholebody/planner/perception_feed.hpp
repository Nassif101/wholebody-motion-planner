#pragma once
// What the perception produced, handed to the planners after its latency. The planner pushes each scan's
// PerceptionUpdate; every control cycle the latest update that is due (t_scan_end + latency <= t; with the perception
// on a thread of its own, by the delivery rule with its ready time) is applied to the planners' world: its perceived
// boxes replace the world's perceived set, its tracks become movers with their own velocity, its standing workers the
// world's annotations. The route layer of a due update waits for the planner (take_route), which owns the route
// planner.
#include <cstdint>
#include <deque>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "wholebody/medium/delivery_rule.hpp"
#include "wholebody/mpc/world.hpp"
#include "wholebody/perception/types.hpp"
#include "wholebody/routing/grid.hpp"

namespace wholebody::planner
{
class PerceptionFeed
{
public:
  // std::invalid_argument for a negative or non-finite latency. `rule` says when an update made on a perception thread
  // takes effect (its ready time, push's `ready_at`): AssumedDelay, at the later of its scan's end plus the latency and
  // its ready time (later than the latency: a miss); Ready, at its ready time.
  explicit PerceptionFeed(double latency_s,
                          medium::DeliveryRule rule = medium::DeliveryRule::AssumedDelay);
  // In scan order: std::invalid_argument for an update that does not end after the last one pushed. `ready_at`: when it
  // was ready (the robot's clock); -inf, the default: before anyone asks (a perception run inline).
  void push(perception::PerceptionUpdate update,
            double ready_at = -std::numeric_limits<double>::infinity());
  // Updates pushed ready later than their scan's end plus the latency.
  long misses() const { return misses_; }
  // Every control cycle. Updates that became due take effect (the latest wins); then the current boxes and tracks are
  // written to `world` whether or not anything changed: each goal's executor starts from a world without them.
  void apply(mpc::World & world, double t);
  // The route layer of the latest update that became due since the last call, once.
  std::optional<std::vector<routing::Cell>> take_route();
  // What the planners have now, and when its scan ended (nothing applied yet: empty, -1).
  const std::vector<perception::PerceivedBox> & boxes() const { return boxes_; }
  const std::vector<perception::Track> & tracks() const { return tracks_; }
  const std::vector<perception::StandingDetection> & standing() const { return standing_; }
  double applied_scan_end() const { return applied_scan_end_; }
  std::uint64_t applied() const { return applied_; }  // updates that took effect
  void reset();

private:
  double latency_;
  medium::DeliveryRule rule_;
  struct Pending
  {
    perception::PerceptionUpdate update;
    double ready_at;  // push's
  };
  std::deque<Pending> pending_;
  long misses_ = 0;
  std::vector<perception::PerceivedBox> boxes_;
  std::vector<perception::Track> tracks_;
  std::vector<perception::StandingDetection> standing_;
  std::vector<std::string> ended_;  // tracks of the previous applied update that the current one no longer has
  std::optional<std::vector<routing::Cell>> route_;
  double last_pushed_ = 0.0, applied_scan_end_ = -1.0;
  bool any_pushed_ = false;
  std::uint64_t applied_ = 0;
};
}  // namespace wholebody::planner
