// The stop check's record over a goal: refusal episodes, incidents, and the one re-plan an episode may request.
#include <algorithm>
#include <vector>

#include <gtest/gtest.h>

#include "wholebody/planner/stop_check_record.hpp"

namespace wb = wholebody;
namespace mpc = wholebody::mpc;
using wb::planner::StopCheckRecord;

namespace
{
mpc::StopCheckResult verdict(bool ok, bool incident)
{
  mpc::StopCheckResult r;
  r.ok = ok;
  r.incident = incident;
  r.reason = incident ? (ok ? "intrusion" : "no_stopping_room") : (ok ? "" : "would_collide");
  return r;
}
}  // namespace

TEST(RouteBand, AStaticBoxReachingIntoItIsOneAReplanCanAvoid)
{
  // A re-plan is requested only for a static box reaching into the route band (0.02-0.60 m); not for an overhead box (a
  // beam the arm passes under), a mover or a track, the floor or the robot itself. Mutants: any static box; any
  // obstacle at all
  mpc::World world;
  world.set_static({wb::Box{"low", Eigen::Vector3d(2.0, 0.0, 0.25), Eigen::Vector3d(0.5, 0.5, 0.5), 0.0},
                    wb::Box{"beam", Eigen::Vector3d(2.0, 2.0, 1.75), Eigen::Vector3d(4.0, 0.3, 0.3), 0.0},
                    wb::Box{"tall", Eigen::Vector3d(-2.0, 0.0, 1.0), Eigen::Vector3d(0.5, 0.5, 2.0), 0.0}});
  EXPECT_TRUE(wb::planner::blocks_the_route_band(world, "low"));
  EXPECT_TRUE(wb::planner::blocks_the_route_band(world, "tall"));
  EXPECT_FALSE(wb::planner::blocks_the_route_band(world, "beam"));  // 1.6-1.9 m: overhead
  EXPECT_FALSE(wb::planner::blocks_the_route_band(world, "worker"));  // not a static box
  EXPECT_FALSE(wb::planner::blocks_the_route_band(world, "floor"));
  EXPECT_FALSE(wb::planner::blocks_the_route_band(world, "self"));
}

TEST(StopCheckRecord, AnIncidentOnAnAllowedCycleIsRecorded)
{
  // An intrusion at the present state is an incident also when the command passes (one that retreats) or when the
  // planner holds anyway; neither is a hold of the check. Mutant: the record skips allowed cycles
  StopCheckRecord record;
  EXPECT_FALSE(record.note(1.0, verdict(true, false), false));
  EXPECT_TRUE(record.note(1.02, verdict(true, true), false));
  EXPECT_EQ(record.episodes, 1);
  EXPECT_EQ(record.incident_episodes, 1);
  EXPECT_EQ(record.incident_cycles, 1);
  EXPECT_EQ(record.holds, 0);
  EXPECT_FALSE(record.note(1.04, verdict(false, true), true));  // the same episode, now refused
  EXPECT_EQ(record.holds, 1);
  EXPECT_EQ(record.incident_cycles, 2);
}

TEST(StopCheckRecord, AGapWithoutChecksEndsAnEpisode)
{
  // An episode ends 0.5 s after its last flagged cycle whether or not a check ran in between (none runs while the
  // robot's report is not finite); a refusal after the gap starts a new episode, whose re-plan waits its own 1 s.
  // Mutant: an episode ended only by an unflagged check
  StopCheckRecord record;
  EXPECT_TRUE(record.note(1.0, verdict(false, false), true));
  EXPECT_FALSE(record.note(1.4, verdict(false, false), true));  // within the gap: the same episode
  EXPECT_TRUE(record.note(3.0, verdict(false, false), true));   // no check between 1.4 and 3.0: a new one
  EXPECT_EQ(record.episodes, 2);
  EXPECT_FALSE(record.replan(3.0, true));
  EXPECT_TRUE(record.replan(4.0, true));
}

TEST(StopCheckRecord, OneReplanAnEpisodeAfterASecondForABoxInTheBand)
{
  // A refused cycle requests the episode's one re-plan once the episode has lasted 1 s, and only for a static box
  // reaching into the route band: with such a box from the start at 1 s (cycle 50), with one from cycle 60 on at
  // cycle 60. Mutants: a re-plan at every refused cycle; one before 1 s; one for any obstacle
  for (const int in_band_from : {0, 60}) {
    StopCheckRecord record;
    std::vector<int> requests;
    for (int k = 0; k <= 75; ++k) {
      const double t = 2.0 + 0.02 * k;
      record.note(t, verdict(false, false), true);
      if (record.replan(t, k >= in_band_from)) requests.push_back(k);
    }
    EXPECT_EQ(requests, std::vector<int>{std::max(50, in_band_from)}) << in_band_from;
    EXPECT_TRUE(record.replan_pending);
  }
}
