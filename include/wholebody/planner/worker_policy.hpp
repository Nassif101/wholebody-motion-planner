#pragma once
// The worker policy: pure logic on the planner's view of the workers, once per control cycle:
// - who is standing still (slower than still_speed_mps for still_s, or found standing by perception: at once when
//   first reported, after it has walked only once it has stayed in one place for still_s), with hysteresis:
//   a standing worker walks again only above walk_speed_mps for walk_s or walk_m from where it stood, so a speed that
//   flickers does not make the block come and go;
// - which standing workers are in the way: ahead of the robot, the worker's box grown by clearance_m meeting the
//   route ahead's band (band_half_m) within reach_m. Such a worker blocks the route (a RouteBlock for the route map)
//   for as long as it stands there, whatever route the robot takes meanwhile;
// - the timers: a blocked episode runs while a block is in the way of the route the robot is on (a gap up to
//   still_s does not end it). During it a route that is not much longer than the blocked remainder may be adopted at
//   once, a long way round only wait_s after the episode began; a search that finds nothing makes one "blocked" event
//   at wait_s. A block the robot has passed beside or gone around stays in the map but is no part of an episode: a
//   worker who blocks the way later gets the whole wait. The goal is never failed here.
// What the planner does with it: on blocks_changed it rebuilds its worker layer, drops any route it was
// holding back, and searches again; after each search it calls no_route() or route_found(); on a new goal new_goal().
// PolicyOutput::resume and detour_taken() serve a caller that knows where every worker is; the Planner, whose workers
// are what the lidar sees, does not follow them.
// Deterministic: the result depends only on the inputs given, in order.
#include <limits>
#include <map>
#include <set>
#include <string>
#include <vector>

#include <Eigen/Core>

#include "wholebody/medium/workers.hpp"

namespace wholebody::planner
{
// A standing worker in the way: its box where it came to stand, grown by clearance_m (centre and half extents).
struct RouteBlock
{
  std::string worker;
  Eigen::Vector2d center, half;
};

struct PolicyInput
{
  double t = 0.0;
  std::vector<wholebody::medium::Worker> workers;
  std::vector<Eigen::Vector2d> route_ahead;  // from the robot, along the tracked route (empty: no route)
};

struct PolicyOutput
{
  std::vector<RouteBlock> blocks;  // every standing worker that came into the way, while it stands (by name)
  std::set<std::string> still;     // the standing workers, in the way or not (the medium planner: stop boxes and slow zones)
  bool blocks_changed = false;     // the planner rebuilds the worker layer and re-plans
  bool blocked_event = false;      // once per blocked episode: wait_s passed and the search found no route
  bool resume = false;             // the workers a long way round was taken for have all left (detour_taken)
};

// True when the axis-aligned box (centre, half extents) meets the band of half-width `band_half_m` around `route`
// within `reach_m` along it. The band ends flat at the route's first point (a box wholly behind the robot is not ahead)
// and where the reach cuts it; it is rounded at the route's other points.
bool meets_route_band(const std::vector<Eigen::Vector2d> & route, const Eigen::Vector2d & center, const Eigen::Vector2d & half,
                      double band_half_m, double reach_m);

// The room between the circle the robot's footprint (a polygon in the robot's frame) sweeps in a turn on the spot at
// `position` and the axis-aligned box (centre, half extents). Negative: the circle reaches into the box. +infinity
// without a footprint.
double turn_room(const std::vector<Eigen::Vector2d> & footprint, const Eigen::Vector2d & position,
                 const Eigen::Vector2d & center, const Eigen::Vector2d & half);

class WorkerPolicy
{
public:
  explicit WorkerPolicy(wholebody::medium::WorkerConfig config);
  PolicyOutput update(const PolicyInput & in);
  // A route found while blocked: adoptable at once if it is not longer than the blocked remainder (what is left of
  // the blocked route from where the robot is now, to the goal) by more than detour_ratio or detour_m, else only from
  // wait_s after the episode began. Not blocked: always.
  bool may_adopt(double route_length_m, double blocked_remainder_m, double t) const;
  void no_route(double t);  // the search found nothing: "blocked" at wait_s (cleared when the blocks change)
  void route_found();       // a later search found a route: no "blocked" for it
  // The planner took a long way round because of the blocks there are now. PolicyOutput::resume is set in the update
  // in which the last of their workers is seen clear of the place it stood (it left: the short way may be open
  // again). A worker that only shifts, or is reported no more (out of the lidar's view), has not been seen to leave.
  void detour_taken();
  void new_goal();          // blocks, timers and episodes restart; the stillness history stays
  void reset();             // everything clears
  // A standing worker is in the way of the route the robot is on, as of the last update.
  bool blocked() const { return active_; }

private:
  struct State
  {
    bool still = false, blocking = false;
    bool in_way = false;  // in the way of the route ahead at the last update (blocking: at any update since it stood)
    double slow_since = -1.0, fast_since = -1.0;  // -1: not running
    Eigen::Vector2d spot = Eigen::Vector2d::Zero();  // where it came to stand
    Eigen::Vector2d half = Eigen::Vector2d::Zero();
    // a worker perception found standing that has walked since: where it was last seen to have moved, and when; still
    // again once it has stayed within kStandM of that place for still_s
    bool walked_before = false;
    Eigen::Vector2d anchor = Eigen::Vector2d::Zero();
    double anchor_t = 0.0;
  };
  wholebody::medium::WorkerConfig config_;
  std::map<std::string, State> workers_;
  std::set<std::string> last_blocks_;
  std::map<std::string, RouteBlock> detour_blocks_;  // the blocks a long way round was taken for (empty: none)
  double blocked_since_ = -1.0;  // the blocked episode's start (-1: none)
  double last_active_ = -1.0;    // the last update with a block in the way
  double last_t_ = -std::numeric_limits<double>::infinity();
  bool active_ = false, no_route_ = false, event_sent_ = false;
};

// The one "blocked" report per wait. Two things ask for one: the policy (no route for wait_s while a worker blocks the
// way) and a hold for a worker in the stepper that has lasted wait_s (a route still tracked: the search has nothing to
// say). A hold, or a wait, interrupted for no longer than grace_s is one and the same: a hold given up for a cycle does
// not restart the count, and no second report follows the first.
class BlockedReport
{
public:
  BlockedReport(double wait_s, double grace_s) : wait_s_(wait_s), grace_s_(grace_s) {}
  // Each cycle. held: the stepper held for a worker; waiting: that, or the policy has a worker in the way;
  // policy_event: the policy's own report came this cycle. True: report "blocked" now.
  bool update(double t, bool held, bool waiting, bool policy_event);
  void reset() { *this = BlockedReport(wait_s_, grace_s_); }

private:
  double wait_s_, grace_s_;
  double hold_since_ = -1.0, hold_last_ = -1.0, waiting_last_ = -1.0;  // -1: none
  bool reported_ = false;
};
}  // namespace wholebody::planner
