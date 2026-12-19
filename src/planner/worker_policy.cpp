#include "wholebody/planner/worker_policy.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace wholebody::planner
{
namespace
{
constexpr double kEps = 1e-9;

// The distance from point p to the axis-aligned box (0 inside).
double point_box_distance(const Eigen::Vector2d & p, const Eigen::Vector2d & center, const Eigen::Vector2d & half)
{
  return ((p - center).cwiseAbs() - half).cwiseMax(0.0).norm();
}

// Separating axes for the axis-aligned box against the rectangle around segment a-b (flat ends, half-width w).
bool box_meets_segment_band(const Eigen::Vector2d & a, const Eigen::Vector2d & b, double w, const Eigen::Vector2d & center,
                            const Eigen::Vector2d & half)
{
  const Eigen::Vector2d d = b - a;
  const double length = d.norm();
  if (length < kEps) return false;
  const Eigen::Vector2d u = d / length, n(-u.y(), u.x());
  const Eigen::Vector2d mid = 0.5 * (a + b), offset = center - mid;
  const Eigen::Vector2d band_half(0.5 * length, w);
  // the band's axes: the box's extent along an axis is |axis . ex| hx + |axis . ey| hy
  if (std::abs(offset.dot(u)) > band_half.x() + std::abs(u.x()) * half.x() + std::abs(u.y()) * half.y()) return false;
  if (std::abs(offset.dot(n)) > band_half.y() + std::abs(n.x()) * half.x() + std::abs(n.y()) * half.y()) return false;
  // the box's axes: the band's extent along x is |ux| L/2 + |nx| w
  if (std::abs(offset.x()) > half.x() + std::abs(u.x()) * band_half.x() + std::abs(n.x()) * band_half.y()) return false;
  if (std::abs(offset.y()) > half.y() + std::abs(u.y()) * band_half.x() + std::abs(n.y()) * band_half.y()) return false;
  return true;
}
}  // namespace

bool meets_route_band(const std::vector<Eigen::Vector2d> & route, const Eigen::Vector2d & center, const Eigen::Vector2d & half,
                      double band_half_m, double reach_m)
{
  double along = 0.0;
  for (std::size_t i = 0; i + 1 < route.size() && along < reach_m; ++i) {
    const Eigen::Vector2d a = route[i];
    Eigen::Vector2d b = route[i + 1];
    const double length = (b - a).norm();
    if (length < kEps) continue;
    const bool cut = along + length > reach_m;  // the reach ends inside this piece: flat there too
    if (cut) b = a + (b - a) * ((reach_m - along) / length);
    if (box_meets_segment_band(a, b, band_half_m, center, half)) return true;
    if (!cut && point_box_distance(b, center, half) <= band_half_m) return true;  // rounded at the route's own points
    along += length;
  }
  return false;
}

WorkerPolicy::WorkerPolicy(wholebody::medium::WorkerConfig config) : config_(config) {}

namespace
{
// The worker stands ahead of the robot: past the flat end of the band at the route's first point (one beside the robot
// or beside its rear is not in its way ahead, and its block would cover the robot's own place).
bool ahead_of_start(const std::vector<Eigen::Vector2d> & route, const Eigen::Vector2d & spot)
{
  for (std::size_t i = 0; i + 1 < route.size(); ++i) {
    const Eigen::Vector2d d = route[i + 1] - route[i];
    if (d.norm() > kEps) return (spot - route.front()).dot(d) > 0.0;
  }
  return false;
}
}  // namespace

PolicyOutput WorkerPolicy::update(const PolicyInput & in)
{
  const auto & c = config_;
  if (in.t < last_t_ - kEps) reset();  // the clock went back (a new run without reset()): nothing of the old one holds
  last_t_ = in.t;
  PolicyOutput out;
  std::set<std::string> present;
  bool active = false;
  for (const wholebody::medium::Worker & w : in.workers) {
    present.insert(w.name);
    State & s = workers_[w.name];
    const double speed = w.velocity.norm();
    if (!s.still) {
      if (w.detected_standing && !s.walked_before) {
        s.still = true;  // perception already watched it stand for its own confirmation time
      } else if (w.detected_standing) {
        // it has walked since (perception goes on reporting a worker it knew standing at the place it is seen, with
        // no velocity, until its track is born): standing again once it has kept to one place for still_s
        constexpr double kStandM = 0.05;
        if ((w.center - s.anchor).norm() > kStandM) {
          s.anchor = w.center;
          s.anchor_t = in.t;
        }
        s.still = in.t - s.anchor_t >= c.still_s - kEps;
      } else if (speed < c.still_speed_mps) {
        if (s.slow_since < 0.0) s.slow_since = in.t;
        s.still = in.t - s.slow_since >= c.still_s - kEps;
      } else {
        s.slow_since = -1.0;
      }
      if (s.still) {
        s.spot = w.center;
        s.half = w.half;
        s.fast_since = -1.0;
      }
    } else {
      if (speed > c.walk_speed_mps) {
        if (s.fast_since < 0.0) s.fast_since = in.t;
      } else {
        s.fast_since = -1.0;
      }
      const bool walked = (w.center - s.spot).norm() > c.walk_m;
      const bool walking = s.fast_since >= 0.0 && in.t - s.fast_since >= c.walk_s - kEps;
      if (walked || walking) {  // walking again: no longer standing, its block lifts
        s = State{};
        s.walked_before = true;
        s.anchor = w.center;
        s.anchor_t = in.t;
      }
    }
    if (!s.still) continue;
    out.still.insert(w.name);
    // in the way now: ahead of the robot, its box with the clearance meeting the route's band. Once in the way it
    // blocks (a block in the map) for as long as it stands, whatever route the robot takes meanwhile.
    const bool meets = ahead_of_start(in.route_ahead, s.spot) &&
                       meets_route_band(in.route_ahead, s.spot, s.half + Eigen::Vector2d::Constant(c.clearance_m), c.band_half_m, c.reach_m);
    s.blocking = s.blocking || meets;
    s.in_way = meets;
    active = active || meets;
  }
  // a worker absent from the input (a track ended, a standing detection withdrawn, a mover gone stale) is forgotten:
  // its block lifts at once (no block without a worker behind it)
  for (auto it = workers_.begin(); it != workers_.end();) it = present.count(it->first) ? std::next(it) : workers_.erase(it);

  std::set<std::string> names;
  for (const auto & [name, s] : workers_) {
    if (!s.blocking) continue;
    names.insert(name);
    out.blocks.push_back({name, s.spot, s.half + Eigen::Vector2d::Constant(c.clearance_m)});
  }
  out.blocks_changed = names != last_blocks_;
  // The robot is on a long way round because of these blocks; when the last of their workers is seen clear of the place
  // it stood (outside its block's box), the short way may be open again: the planner plans again from where the robot
  // is. Not for less: a worker half hidden once the robot has turned away shifts by its visible part (its block lifts
  // and comes back), and one that is reported no more (out of the lidar's view) was not seen to leave: then the long
  // way is kept, for good
  if (!detour_blocks_.empty()) {
    bool unseen = false;
    for (auto it = detour_blocks_.begin(); it != detour_blocks_.end();) {
      const auto w = std::find_if(in.workers.begin(), in.workers.end(),
                                  [&](const wholebody::medium::Worker & worker) { return worker.name == it->first; });
      if (w == in.workers.end()) {
        unseen = true;
        break;
      }
      const bool clear = ((w->center - it->second.center).cwiseAbs().array() > it->second.half.array()).any();
      it = clear && !names.count(it->first) ? detour_blocks_.erase(it) : std::next(it);
    }
    if (unseen) detour_blocks_.clear();
    else out.resume = detour_blocks_.empty();
  }
  last_blocks_ = std::move(names);
  if (out.blocks_changed) no_route_ = false;  // the planner searches again on the changed map
  // The blocked episode: from the first cycle a block is in the robot's way to the first gap longer than still_s
  // without one (a detection that drops out for a moment and comes back does not restart the wait). A block the
  // robot's route no longer meets (it passed beside, it took another way) is not part of it.
  active_ = active;
  if (active) {
    if (blocked_since_ < 0.0) blocked_since_ = in.t;
    last_active_ = in.t;
  } else if (blocked_since_ >= 0.0 && in.t - last_active_ > c.still_s + kEps) {
    blocked_since_ = -1.0;
    event_sent_ = no_route_ = false;
  }
  if (active_ && no_route_ && !event_sent_ && in.t - blocked_since_ >= c.wait_s - kEps) {
    out.blocked_event = true;
    event_sent_ = true;
  }
  return out;
}

bool WorkerPolicy::may_adopt(double route_length_m, double blocked_remainder_m, double t) const
{
  if (!active_) return true;
  const bool much_longer = route_length_m > blocked_remainder_m * (1.0 + config_.detour_ratio) + kEps ||
                           route_length_m > blocked_remainder_m + config_.detour_m + kEps;
  return !much_longer || t - blocked_since_ >= config_.wait_s - kEps;
}

void WorkerPolicy::no_route(double) { no_route_ = active_; }

void WorkerPolicy::route_found() { no_route_ = false; }

void WorkerPolicy::detour_taken()
{
  detour_blocks_.clear();
  // the workers in the way now, not one passed beside earlier on this goal that still stands
  for (const auto & [name, s] : workers_)
    if (s.blocking && s.in_way) detour_blocks_[name] = {name, s.spot, s.half + Eigen::Vector2d::Constant(config_.clearance_m)};
}

void WorkerPolicy::new_goal()
{
  // the blocks are made anew for the new goal's route on the next update; last_blocks_ stays, so that update reports
  // a block the new route no longer meets as a change (the planner's worker layer drops it)
  for (auto & [name, s] : workers_) s.blocking = false;
  detour_blocks_.clear();
  active_ = false;
  blocked_since_ = last_active_ = -1.0;
  no_route_ = event_sent_ = false;
}

void WorkerPolicy::reset()
{
  workers_.clear();
  last_blocks_.clear();
  last_t_ = -std::numeric_limits<double>::infinity();
  new_goal();
}

double turn_room(const std::vector<Eigen::Vector2d> & footprint, const Eigen::Vector2d & position,
                 const Eigen::Vector2d & center, const Eigen::Vector2d & half)
{
  if (footprint.empty()) return std::numeric_limits<double>::infinity();
  double reach = 0.0;
  for (const Eigen::Vector2d & p : footprint) reach = std::max(reach, p.norm());
  const Eigen::Vector2d outside = ((position - center).cwiseAbs() - half).cwiseMax(0.0);  // from the box to the centre
  return outside.norm() - reach;
}

bool BlockedReport::update(double t, bool held, bool waiting, bool policy_event)
{
  constexpr double kEps = 1e-9;
  if (held) {
    if (hold_since_ < 0.0) hold_since_ = t;
    hold_last_ = t;
  } else if (hold_since_ >= 0.0 && t - hold_last_ > grace_s_ + kEps) {
    hold_since_ = -1.0;
  }
  if (waiting) waiting_last_ = t;
  else if (reported_ && t - waiting_last_ > grace_s_ + kEps) reported_ = false;  // that wait is over
  const bool due = policy_event || (held && t - hold_since_ >= wait_s_ - kEps);
  if (!due || reported_) return false;
  reported_ = true;
  waiting_last_ = t;
  return true;
}
}  // namespace wholebody::planner
