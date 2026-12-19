#include "wholebody/planner/stop_check_record.hpp"

#include "wholebody/perception/route_layer.hpp"

namespace wholebody::planner
{
bool blocks_the_route_band(const mpc::World & world, const std::string & obstacle)
{
  for (std::size_t i = 0; i < world.statics().size(); ++i)
    if (world.statics()[i].name == obstacle)
      return world.static_bounds()[i].lo.z() < perception::kRouteBandHiM &&
             world.static_bounds()[i].hi.z() > perception::kRouteBandLoM;
  return false;
}

bool StopCheckRecord::note(double t, const mpc::StopCheckResult & r, bool refused)
{
  ++checks;
  if (in_episode && t - last_flagged >= kGapS - 1e-9) in_episode = false;  // also after a gap without checks
  mover_comparisons += r.mover_compared;
  mover_passes += r.mover_passed;
  if (!refused && !r.incident) return false;
  last_flagged = t;
  holds += refused;
  incident_cycles += r.incident;
  if (!in_episode) {
    in_episode = true;
    ++episodes;
    episode_start = t;
    replan_done = false;
    incident_in_episode = r.incident;
    incident_episodes += r.incident;
    return true;
  }
  if (r.incident && !incident_in_episode) {  // the episode becomes an incident
    incident_in_episode = true;
    ++incident_episodes;
    return true;
  }
  return false;
}

bool StopCheckRecord::replan(double t, bool blocks)
{
  if (replan_done || !in_episode || t - episode_start < kReplanS - 1e-9 || !blocks) return false;
  replan_done = true;
  replan_pending = true;
  return true;
}
}  // namespace wholebody::planner
