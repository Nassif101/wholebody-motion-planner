#pragma once
// The stop check's record over a goal. A cycle is flagged when its command is refused or the check finds an incident
// on it (an intrusion at the present state, or no stopping room; also on a command it allows and on a cycle the planner
// holds anyway). An episode is a run of flagged cycles, ended by kGapS without one, whether or not a check ran in
// between.
#include <string>

#include "wholebody/mpc/stop_check.hpp"
#include "wholebody/mpc/world.hpp"

namespace wholebody::planner
{
// Whether `obstacle` is a static box of `world` whose height reaches into the route band (the heights the route
// planner's map holds obstacles from, perception::kRouteBandLoM to kRouteBandHiM): a re-plan can route around it. A
// mover, an overhead box, the floor and the robot itself are not.
bool blocks_the_route_band(const mpc::World & world, const std::string & obstacle);

struct StopCheckRecord
{
  static constexpr double kGapS = 0.5;     // the MPC retries: refused and allowed cycles alternate at a door
  static constexpr double kReplanS = 1.0;  // a refused cycle this long into its episode may re-plan
  long checks = 0, holds = 0, episodes = 0, replans = 0, errors = 0;  // holds: the refused commands
  long incident_cycles = 0;    // the checked cycles with an incident (refused, allowed or held)
  long incident_episodes = 0;  // the episodes with at least one incident
  // the checks that compared a command with the hold against movers, and those it let pass
  long mover_comparisons = 0, mover_passes = 0;
  bool in_episode = false, incident_in_episode = false, replan_done = false, replan_pending = false;
  double episode_start = 0.0, last_flagged = 0.0;
  // One check's verdict at `t`; `refused`: its command was held for it. True when the cycle starts an episode or makes
  // one an incident.
  bool note(double t, const mpc::StopCheckResult & r, bool refused);
  // For a refused cycle at `t`: true (and replan_pending) once an episode, when it has lasted kReplanS and its
  // obstacle is a static box reaching into the route band (`blocks`).
  bool replan(double t, bool blocks);
};
}  // namespace wholebody::planner
