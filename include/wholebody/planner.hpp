#pragma once
// The planner: destinations in, one command per cycle out. Each step runs this cycle's share of the route search,
// then one MPC cycle along the adopted route (with the medium-horizon planner's plans), or a hold while there is no
// route to follow (or one step of a back-off from a worker).
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "wholebody/known_map.hpp"
#include "wholebody/medium/delivery_rule.hpp"
#include "wholebody/mpc/controller.hpp"
#include "wholebody/mpc/route.hpp"
#include "wholebody/planner/goal_manager.hpp"
#include "wholebody/robot.hpp"
#include "wholebody/routing/types.hpp"

namespace wholebody
{
namespace medium
{
struct RealtimeCounts;  // wholebody/medium/closed_loop.hpp
struct PlanOutput;      // wholebody/medium/planner.hpp
}

struct PlannerConfig
{
  // The configuration files, the robot's directory and its operating envelope (speeds, accelerations, the base's static
  // friction, the commands' delay, joint bounds); empty: the installed ones (share_dir()).
  std::string mpc_config, medium_config, routing_config, robot_dir, envelope;
  std::string tracking_model;  // empty: the MPC config's; "none": the unicycle; else a tracking model file
  // The tracking model's online correction: unset: the MPC config's; true: the turn gain alone (the model's sideslip
  // kept); false: off. The unicycle ("none") takes none.
  std::optional<bool> turn_gain_correction;
  bool medium = true;          // false: the MPC alone, along the route
  // The medium planner's SCP iterations per plan: > 0 makes its plans reproducible (its latency is then the
  // configured solve cap); 0: plans end at the solve cap's wall time.
  int iteration_budget = 30;
  double goal_timeout_s = 120.0;  // a goal fails as timed out this long after it was accepted
  // A goal fails as stalled after this long without progress while it tracks a route (0: off). A robot held for a
  // worker, or with a standing worker in its way, is not stalled; one that has stopped short of a walking worker's
  // path is, so set it longer than such a wait.
  double stall_s = 0.0;
  routing::WorkBudget search_budget;  // the route search's work per cycle (the robot holds while it searches)
  // The stop check in front of every command: a command after which the robot, its arm and the panel could not come
  // to rest clear of the world is replaced by a hold. When the check keeps refusing for a second because of a box on
  // the route planner's map heights, the planner requests one re-plan for that episode of refusals.
  bool stop_check = true;
  // The lidar perception: the robot's scans (Robot::take_scans) become boxes and tracks for the MPC and the medium
  // planner and occupied cells for the route planner, and a route that a perceived obstacle blocks is planned again.
  // false: the known map alone; the scans are taken and left out.
  // The people the lidar tracks or finds standing are workers. With the medium config's workers.policy the planners
  // keep workers.clearance_m from them: a walking worker's path stays clear, a standing worker in the way is a block
  // in the route map. While it blocks the way, the goal does not fail for want of a route; a much longer way round is
  // taken only after workers.wait_s, and with no way at all the planner reports GoalEventKind::Blocked then and keeps
  // the goal. When the wait ends with the robot inside the block and no room to turn there, it first backs straight
  // off (up to workers.backoff_m; 0: never) and plans again; "blocked" follows if there is still no route. A hold for
  // a worker that lasts workers.wait_s while a route is tracked is reported "blocked" too. The worker's body is in
  // the perceived route map as well: where it alone closes the only way, the goal can still fail for want of a route
  // in the moment the worker leaves (the block is lifted before the body's cells are cleared).
  bool perception = true;
  // Real time: for a robot whose clock runs on while the planner works (a robot, or a simulator paced by the wall
  // clock). The medium planner and the perception then run on threads of their own, so that a cycle does not wait for
  // them, and `delivery` says when what they make takes effect: AssumedDelay, not before the delay a lockstep run
  // assumes (a plan: the medium config's solve cap after it was asked for; a perception update: the perception's
  // latency after its scan's end), and later when it was ready later; Ready, as soon as it is ready. The robot must
  // give its running clock (Robot::now, safe from any thread: the default is not) and the cycles a late step skipped
  // (Robot::cycles_advanced), and it must outlive the planner. Without real time, a robot whose clock runs on waits
  // for every plan inside step(). Needs iteration_budget > 0 with the medium planner (std::invalid_argument). A run
  // in real time depends on the host's speed and does not repeat exactly. Without `realtime`, `delivery` has no
  // effect.
  bool realtime = false;
  medium::DeliveryRule delivery = medium::DeliveryRule::AssumedDelay;
};

// The MPC configuration a planner made with `config` runs: the file's, with the tracking model and correction `config`
// asks for, and the limit on a medium plan's age (medium_stale_s) derived from the medium planner's period and solve
// cap (the period, the cap and 0.16 s). Throws as the Planner's constructor does.
mpc::MpcConfig planner_mpc_config(const PlannerConfig & config);

struct PlannerCounts
{
  // The executor's, for the goal it runs now or ran last:
  long mpc_cycles = 0;        // MPC cycles
  long following_cycles = 0;  // of them, those that followed a medium plan
  long medium_plans = 0;      // the medium planner's plans
  // The stop check's, since the planner was made:
  long stop_holds = 0;        // commands the stop check turned into holds
  // The perception's, since the planner was made:
  long scans = 0;             // lidar scans taken in (one that is not valid is dropped and not counted)
  long perceived_boxes = 0;   // perceived boxes in the planners' world now
  // The worker policy's, since the planner was made (0 without the medium config's workers.policy):
  long worker_cycles = 0;     // cycles with a worker (a perceived track or a standing detection) in the planners' world
  long backoffs = 0;          // back-offs from a standing worker that moved the robot
  // The perception's thread in real time, since the planner was made (0 in lockstep):
  long scan_backlog = 0;      // the most scans that waited for it or were worked on at once
  long late_updates = 0;      // updates ready later than the perception's latency after their scan's end
};

// What the lidar perception has put into the planners' world, to show it: upright boxes in the map frame.
struct PerceivedWorld
{
  std::vector<Box> boxes;    // the static ones, a worker found standing among them
  std::vector<Box> workers;  // the workers, tracked (where they are now) or found standing
};

class Planner
{
public:
  // Throws std::exception on a bad configuration (a missing file, an unknown key, a bad value), naming the file. The
  // robot's report must be finite when the planner is made, and its clock must start at or after 0 and never run
  // backwards.
  Planner(const PlannerConfig & config, KnownMap map, Robot & robot);
  // In real time it stops its threads and waits for them: for one iteration of the plan being made and for the scan
  // being worked on.
  ~Planner();
  Planner(const Planner &) = delete;
  Planner & operator=(const Planner &) = delete;

  // A new destination, replacing the current one; it is rejected if the robot cannot stand there on the map.
  planner::GoalAcknowledgement submit_goal(const routing::Pose2 & goal);
  // Cancels the current goal (reason "client"); the robot then holds.
  planner::GoalAcknowledgement cancel_goal();
  // One cycle: the route search's work, then an MPC cycle, a hold or a back-off step. A robot whose reported state is
  // not finite is held (a zero command) and its goal fails. False: no goal is active. In real time an error on the
  // perception's thread ends the perception: step() throws it, before it commands the robot, at every call from then
  // on. A call that throws may have sent no command: stop the robot.
  bool step();
  double time() const;  // the robot's clock
  const std::optional<planner::GoalRecord> & goal() const;
  // The goal events since the last call (accepted, route accepted, reached, failed, ...), in order.
  std::vector<planner::GoalEvent> take_goal_events();
  const mpc::Route * route() const;             // the route being tracked; null while none is
  // To show what is planned, on step()'s thread. The poses of the route being tracked as it was planned, from where the
  // robot was then to the destination; empty while none is.
  const std::vector<routing::Pose2> & route_poses() const;
  // The medium planner's last plan for the current goal; null before its first. One that is used again (status
  // stale_reused) keeps its planned_at and has no display samples. Valid until the next call that steps the planner or
  // changes its goal.
  const medium::PlanOutput * medium_plan() const;
  // The MPC's last cycle (the holds for a report that is not finite send a zero command without one).
  const mpc::CycleOutput & last_cycle() const;
  PlannerCounts counts() const;
  PerceivedWorld perceived() const;  // now; empty without perception. Call it on step()'s thread
  // In real time: what it cost the medium planner since the planner was made (plans asked for, stopped and late, the
  // cycles a late step skipped, each plan's latency and when it took effect). Null in lockstep. step() and the goal
  // calls write it: read it between them, on their thread. Shared: it stays readable after the planner is gone, with
  // the plan its end stopped counted.
  std::shared_ptr<const medium::RealtimeCounts> realtime_counts() const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace wholebody
