// The MPC's medium-layer references: the medium plan as the MPC's route and its arc-length lookups, and the
// per-cycle fallback to the original behaviour.
#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <vector>

#include "wholebody/mpc/medium_reference.hpp"

namespace
{
using namespace wholebody::mpc;
using Eigen::Vector2d;
using Joints = Eigen::Matrix<double, 6, 1>;

Joints joints(double v) { return Joints::Constant(v); }

// Samples every 0.1 m along +x from the origin to `length`, with yaw, speed and q rising linearly with s.
std::vector<MediumSample> straight(double length)
{
  std::vector<MediumSample> out;
  for (int i = 0; i * 0.1 <= length + 1e-9; ++i) {
    const double s = 0.1 * i;
    out.push_back({s, s, 0.0, 0.1 * s, 0.2 + 0.1 * s, joints(s)});
  }
  return out;
}

TEST(MediumReference, RouteSplicesTheRouteRemainder)
{
  // The plan's 1 m along +x, then the Nav2 route's remainder from its arc length 1.0 (the corner, then 3 m north).
  const Route nav2({Vector2d(0.0, 0.0), Vector2d(1.0, 0.0), Vector2d(1.0, 3.0)});
  const MediumReference ref(straight(1.0), nav2, 1.0, joints(0.0));
  EXPECT_NEAR(ref.route().length(), 4.0, 1e-9);
  EXPECT_NEAR(ref.goal_s(), 4.0, 1e-9);
  EXPECT_TRUE(ref.route().at(2.0).isApprox(Vector2d(1.0, 1.0), 1e-9));
  // a plan ending off the Nav2 route joins it at the splice point
  std::vector<MediumSample> off = straight(1.0);
  off.back().y = 0.1;
  const MediumReference joined(off, nav2, 1.0, joints(0.0));
  EXPECT_TRUE(joined.route().at(joined.samples_length()).isApprox(Vector2d(1.0, 0.1), 1e-9));
  EXPECT_NEAR(joined.route().length(), joined.samples_length() + 0.1 + 3.0, 1e-9);
}

TEST(MediumReference, SpliceWithNoRemainder)
{
  const Route nav2({Vector2d(0.0, 0.0), Vector2d(1.0, 0.0)});
  const MediumReference ref(straight(1.0), nav2, 1.0, joints(0.0));
  EXPECT_NEAR(ref.route().length(), 1.0, 1e-9);
  EXPECT_NEAR(ref.goal_s(), 1.0, 1e-9);
  EXPECT_THROW(MediumReference({straight(1.0).front()}, nav2, 0.0, joints(0.0)), std::invalid_argument);
}

TEST(MediumReference, LookupsByArcLength)
{
  const Route nav2({Vector2d(0.0, 0.0), Vector2d(1.0, 0.0), Vector2d(1.0, 3.0)});
  const MediumReference ref(straight(1.0), nav2, 1.0, joints(-1.0));
  EXPECT_NEAR(ref.yaw_at(0.55), 0.055, 1e-9);
  EXPECT_NEAR(ref.speed_at(0.55), 0.255, 1e-9);
  EXPECT_TRUE(ref.posture_at(0.55).isApprox(joints(0.55), 1e-9));
  // beyond the samples: the route's tangent, the MPC's own speed (infinity: no cap), the comfort pose
  EXPECT_NEAR(ref.yaw_at(2.0), M_PI / 2, 1e-9);
  EXPECT_TRUE(std::isinf(ref.speed_at(2.0)));
  EXPECT_TRUE(ref.posture_at(2.0).isApprox(joints(-1.0), 1e-12));
  // at equal s (a turn on the spot) a lookup takes the last sample
  std::vector<MediumSample> turn = straight(0.5);
  turn.push_back({0.5, 0.5, 0.0, 0.8, 0.0, joints(2.0)});
  const MediumReference spot(turn, nav2, 0.5, joints(0.0));
  EXPECT_NEAR(spot.yaw_at(0.5), 0.8, 1e-12);
  EXPECT_TRUE(spot.posture_at(0.5).isApprox(joints(2.0), 1e-12));
}

TEST(MediumReference, InPlaceTurnKeepsGoalHeading)
{
  // A plan ending at the goal with a turn on the spot to the goal heading: the route ends there (the goal), and its
  // last yaw is the turned one, so the MPC's goal-heading term near the goal sees no other target.
  const Route nav2({Vector2d(0.0, 0.0), Vector2d(1.0, 0.0)});
  std::vector<MediumSample> turn = straight(1.0);
  for (const double yaw : {0.4, 0.8, 1.2}) turn.push_back({1.0, 1.0, 0.0, yaw, 0.0, joints(0.0)});
  const MediumReference ref(turn, nav2, 1.0, joints(0.0));
  EXPECT_NEAR(ref.goal_s(), 1.0, 1e-9);
  EXPECT_NEAR(ref.yaw_at(1.0), 1.2, 1e-12);
  EXPECT_NEAR(ref.yaw_at(5.0), 1.2, 1e-12);  // beyond the goal: still the last sample (no remainder to follow)
}

TEST(MediumReference, ExplicitStationarySourceAcceptsYawAndPostureSamplesWithoutAnXYSpan)
{
  const Route stationary = Route::stationary(Vector2d(2.0, -1.0), -3.0);
  const std::vector<MediumSample> samples{
    {0.0, 2.0, -1.0, 2.8, 0.0, joints(0.0)},
    {0.0, 2.0, -1.0, 3.0, 0.0, joints(0.1)},
    {0.0, 2.0, -1.0, 2.0 * M_PI - 3.0, 0.0, joints(0.2)}};
  const MediumReference ref(samples, stationary, 0.0, joints(-1.0));
  EXPECT_TRUE(ref.route().is_stationary());
  EXPECT_DOUBLE_EQ(ref.route().length(), 0.0);
  EXPECT_DOUBLE_EQ(ref.samples_length(), 0.0);
  EXPECT_DOUBLE_EQ(ref.goal_s(), 0.0);
  EXPECT_TRUE(ref.route().at(0.0).isApprox(Vector2d(2.0, -1.0)));
  for (const double s : {-1.0, 0.0, 1.0}) {
    EXPECT_NEAR(std::remainder(ref.yaw_at(s) + 3.0, 2.0 * M_PI), 0.0, 1e-12);
    EXPECT_DOUBLE_EQ(ref.speed_at(s), 0.0);
    EXPECT_TRUE(ref.posture_at(s).isApprox(joints(0.2)));
  }
  EXPECT_DOUBLE_EQ(ref.start_hint(Vector2d(2.0, -1.0)), 0.0);
  const Route ordinary({Vector2d(2.0, -1.0), Vector2d(3.0, -1.0)});
  EXPECT_THROW(MediumReference(samples, ordinary, ordinary.length(), joints(0.0)), std::invalid_argument);
  auto inconsistent = samples;
  inconsistent[1].speed = 0.1;
  EXPECT_THROW(MediumReference(inconsistent, stationary, 0.0, joints(0.0)), std::invalid_argument);
}

TEST(MediumReference, StartHintIsTheNearestSampleWithinTheFirstMetre)
{
  const Route nav2({Vector2d(0.0, 0.0), Vector2d(3.0, 0.0)});
  const MediumReference ref(straight(3.0), nav2, 3.0, joints(0.0));
  EXPECT_NEAR(ref.start_hint(Vector2d(0.41, 0.05)), 0.4, 1e-9);
  EXPECT_NEAR(ref.start_hint(Vector2d(2.5, 0.0)), 1.0, 1e-9);  // only the first metre
}

TEST(MediumFallback, EachReason)
{
  MpcConfig c{};
  c.medium_stale_s = 0.5;
  c.medium_max_offset_m = 0.3;
  const double none = std::numeric_limits<double>::quiet_NaN();
  EXPECT_EQ(medium_fallback(0.1, 7, 7, 0.05, c), MediumFallback::None);
  EXPECT_EQ(medium_fallback(none, 7, 7, 0.05, c), MediumFallback::NoPlan);
  EXPECT_EQ(medium_fallback(0.51, 7, 7, 0.05, c), MediumFallback::Stale);
  EXPECT_EQ(medium_fallback(0.1, 6, 7, 0.05, c), MediumFallback::RouteId);
  EXPECT_EQ(medium_fallback(0.1, 7, 7, 0.31, c), MediumFallback::Offset);
  EXPECT_STREQ(to_string(MediumFallback::None), "");
  EXPECT_STREQ(to_string(MediumFallback::NoPlan), "no_plan");
  EXPECT_STREQ(to_string(MediumFallback::Stale), "stale");
  EXPECT_STREQ(to_string(MediumFallback::RouteId), "route_id");
  EXPECT_STREQ(to_string(MediumFallback::Offset), "offset");
}
}  // namespace

TEST(MediumReference, RejectsNonFiniteSamples)
{
  // A NaN would reach the MPC's QP and fail it until the plan went stale; the caller counts the plan as rejected
  // instead.
  const Route nav2({Vector2d(0.0, 0.0), Vector2d(1.0, 0.0)});
  for (int field = 0; field < 5; ++field) {
    std::vector<MediumSample> bad = straight(1.0);
    const double nan = std::numeric_limits<double>::quiet_NaN();
    if (field == 0) bad[3].x = nan;
    if (field == 1) bad[3].y = nan;
    if (field == 2) bad[3].yaw = nan;
    if (field == 3) bad[3].speed = nan;
    if (field == 4) bad[3].q(2) = nan;
    EXPECT_THROW(MediumReference(bad, nav2, 1.0, joints(0.0)), std::invalid_argument) << field;
  }
}

// ---- the plan's sample times and the time-indexed speed lift ----

namespace
{
// Three samples every 0.1 m along +x, speeds 0, 0.1, 0.2 m/s, at plan times 0, 2.0 and 3.0 s.
std::vector<MediumSample> timed()
{
  const double t[] = {0.0, 2.0, 3.0};
  std::vector<MediumSample> out;
  for (int i = 0; i < 3; ++i) {
    MediumSample m{0.1 * i, 0.1 * i, 0.0, 0.0, 0.1 * i, joints(0.0)};
    m.t = t[i];
    out.push_back(m);
  }
  return out;
}
}  // namespace

TEST(MediumReference, SpeedAtTimeInterpolatesBetweenSamples)
{
  const Route nav2({Vector2d(0.0, 0.0), Vector2d(0.2, 0.0)});
  const MediumReference ref(timed(), nav2, 0.2, joints(0.0), MediumSpeedIndex::Time);
  EXPECT_NEAR(ref.speed_at_time(1.0), 0.05, 1e-9);
  EXPECT_NEAR(ref.speed_at_time(2.5), 0.15, 1e-9);
  EXPECT_NEAR(ref.speed_at_time(0.0), 0.0, 1e-9);
}

TEST(MediumReference, SpeedAtTimeBeyondTheSamplesTakesTheLast)
{
  // a plan older than its samples (a long stale_reused run): the last sample's speed, no extrapolation.
  const Route nav2({Vector2d(0.0, 0.0), Vector2d(0.2, 0.0), Vector2d(3.0, 0.0)});
  const MediumReference ref(timed(), nav2, 0.2, joints(0.0), MediumSpeedIndex::Time);
  EXPECT_NEAR(ref.speed_at_time(50.0), 0.2, 1e-9);
  EXPECT_NEAR(ref.speed_at_time(-1.0), 0.0, 1e-9);
}

TEST(MediumReference, ArcIndexAcceptsSamplesWithoutTimes)
{
  // a publisher without sample times (all t 0) is fine under the arc index.
  const Route nav2({Vector2d(0.0, 0.0), Vector2d(1.0, 0.0)});
  EXPECT_NO_THROW(MediumReference(straight(1.0), nav2, 1.0, joints(0.0), MediumSpeedIndex::Arc));
  EXPECT_NO_THROW(MediumReference(straight(1.0), nav2, 1.0, joints(0.0)));
}

TEST(MediumReference, TimeIndexRejectsDecreasingTimes)
{
  const Route nav2({Vector2d(0.0, 0.0), Vector2d(1.0, 0.0)});
  EXPECT_THROW(MediumReference(straight(1.0), nav2, 1.0, joints(0.0), MediumSpeedIndex::Time), std::invalid_argument)
    << "all times 0 over a moving plan";
  auto bad = timed();
  bad[2].t = 1.0;  // before the second sample's 2.0
  const Route short_nav2({Vector2d(0.0, 0.0), Vector2d(0.2, 0.0)});
  EXPECT_THROW(MediumReference(bad, short_nav2, 0.2, joints(0.0), MediumSpeedIndex::Time), std::invalid_argument);
  auto equal = timed();
  equal[2].t = equal[1].t;  // equal times are allowed (not decreasing)
  EXPECT_NO_THROW(MediumReference(equal, short_nav2, 0.2, joints(0.0), MediumSpeedIndex::Time));
}

TEST(MediumReference, TimeIndexRejectsANonFiniteFirstTime)
{
  // A NaN first time would silently turn every time lookup into the arc speed.
  const Route nav2({Vector2d(0.0, 0.0), Vector2d(0.2, 0.0)});
  auto bad = timed();
  bad[0].t = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(MediumReference(bad, nav2, 0.2, joints(0.0), MediumSpeedIndex::Time), std::invalid_argument);
  EXPECT_NO_THROW(MediumReference(bad, nav2, 0.2, joints(0.0), MediumSpeedIndex::Arc)) << "Arc ignores the times";
}

TEST(MediumProgressSpeed, TimeIndexLiftsAStartFromRestToTheBreakaway)
{
  // A plan from rest: at its first sample the arc speed is 0; 2.5 s into the plan its speed is 0.15 m/s. The lift is
  // at most the breakaway (0.02 m/s here); the arc index keeps the arc speed.
  const Route nav2({Vector2d(0.0, 0.0), Vector2d(0.2, 0.0)});
  const MediumReference ref(timed(), nav2, 0.2, joints(0.0), MediumSpeedIndex::Time);
  EXPECT_NEAR(medium_progress_speed(ref, 0.0, 2.5, MediumSpeedIndex::Time, 0.02), 0.02, 1e-12);
  EXPECT_NEAR(medium_progress_speed(ref, 0.0, 2.5, MediumSpeedIndex::Arc, 0.02), 0.0, 1e-12);
  // Early in the plan its speed (0.01 at t 0.2) is below the breakaway,
  // which moves nothing; the lift is the breakaway itself
  EXPECT_NEAR(medium_progress_speed(ref, 0.0, 0.2, MediumSpeedIndex::Time, 0.02), 0.02, 1e-12);
}

TEST(MediumProgressSpeed, TimeIndexLiftsTheFirstStageOfAFreshPlan)
{
  // A plan from rest at its own start (stage 0, age 0, the robot where the plan starts): the plan is ahead of
  // the robot within the 0.5 s look-ahead (0.025 m), so the MPC's first control gets the breakaway, not the plan's ~0.
  const Route nav2({Vector2d(0.0, 0.0), Vector2d(0.2, 0.0)});
  const MediumReference ref(timed(), nav2, 0.2, joints(0.0), MediumSpeedIndex::Time);
  EXPECT_NEAR(medium_progress_speed(ref, 0.0, 0.0, MediumSpeedIndex::Time, 0.02), 0.02, 1e-12);
  EXPECT_NEAR(medium_progress_speed(ref, 0.03, 0.0, MediumSpeedIndex::Time, 0.02), 0.03, 1e-9)
    << "ahead of the plan's 0.5 s position: the arc speed";
}

TEST(MediumProgressSpeed, TimeIndexNeverExceedsTheArcSpeedAboveTheBreakaway)
{
  // A robot behind a cruising plan (the plan's clock 2.5 s, 0.15 m/s; the robot at s 0.15, arc speed 0.15) or ahead of
  // it (clock 0.2 s, 0.01 m/s): the arc speed, never the time speed, above the breakaway.
  const Route nav2({Vector2d(0.0, 0.0), Vector2d(0.2, 0.0)});
  const MediumReference ref(timed(), nav2, 0.2, joints(0.0), MediumSpeedIndex::Time);
  EXPECT_NEAR(medium_progress_speed(ref, 0.05, 2.5, MediumSpeedIndex::Time, 0.02), 0.05, 1e-9);
  EXPECT_NEAR(medium_progress_speed(ref, 0.15, 0.2, MediumSpeedIndex::Time, 0.02), 0.15, 1e-9);
}

TEST(MediumReference, ArcAtTimeInterpolatesTheSampleArc)
{
  // Where the plan is at plan time tau (the samples' arc, linear in t), the end's beyond the samples.
  const Route nav2({Vector2d(0.0, 0.0), Vector2d(0.2, 0.0)});
  const MediumReference ref(timed(), nav2, 0.2, joints(0.0), MediumSpeedIndex::Time);
  EXPECT_NEAR(ref.arc_at_time(1.0), 0.05, 1e-9);
  EXPECT_NEAR(ref.arc_at_time(2.5), 0.15, 1e-9);
  EXPECT_NEAR(ref.arc_at_time(-1.0), 0.0, 1e-12);
  EXPECT_NEAR(ref.arc_at_time(50.0), 0.2, 1e-12);
  const MediumReference turn(std::vector<MediumSample>{{0.0, 0.0, 0.0, 0.0, 0.0, joints(0.0)},
                                                       {0.0, 0.0, 0.0, 0.5, 0.0, joints(0.0)}},
                             Route::stationary(Vector2d(0.0, 0.0), 0.0), 0.0, joints(0.0), MediumSpeedIndex::Time);
  EXPECT_EQ(turn.arc_at_time(1.0), 0.0);
}

TEST(MediumProgressSpeed, TimeIndexDoesNotLiftWhereThePlanHasStopped)
{
  // A plan holding short of a gap, 0.03 m/s at its start, at rest 0.02 m on, its last
  // sample at the horizon. The robot already at the stop 2 s in: the time speed (0.0225, interpolated across the hold)
  // is no lift there, since the robot is not behind where the plan is at that time.
  const Route nav2({Vector2d(0.0, 0.0), Vector2d(0.02, 0.0)});
  std::vector<MediumSample> stop{{0.0, 0.0, 0.0, 0.0, 0.03, joints(0.0)}, {0.02, 0.02, 0.0, 0.0, 0.0, joints(0.0)}};
  stop[1].t = 8.0;
  const MediumReference ref(stop, nav2, 0.02, joints(0.0), MediumSpeedIndex::Time);
  EXPECT_EQ(medium_progress_speed(ref, 0.02, 2.0, MediumSpeedIndex::Time, 0.0375), 0.0);
  // ahead of the plan's position at that time (0.005 m at 2 s): the arc speed, no lift
  EXPECT_NEAR(medium_progress_speed(ref, 0.01, 2.0, MediumSpeedIndex::Time, 0.0375), 0.015, 1e-9);
}

TEST(MediumProgressSpeed, TimeIndexDoesNotLiftAPlannedWait)
{
  // The plan holds the base at its start for 3 s (the arm folds), the first sample's
  // time the departure (the planner's), then moves. Before the departure: no lift; after it, behind the plan: lifted.
  const Route nav2({Vector2d(0.0, 0.0), Vector2d(0.1, 0.0)});
  std::vector<MediumSample> wait{{0.0, 0.0, 0.0, 0.0, 0.0, joints(0.0)}, {0.1, 0.1, 0.0, 0.0, 0.1, joints(0.0)}};
  wait[0].t = 3.0;
  wait[1].t = 4.5;
  const MediumReference ref(wait, nav2, 0.1, joints(0.0), MediumSpeedIndex::Time);
  EXPECT_EQ(medium_progress_speed(ref, 0.0, 1.0, MediumSpeedIndex::Time, 0.0375), 0.0);
  EXPECT_NEAR(medium_progress_speed(ref, 0.0, 4.0, MediumSpeedIndex::Time, 0.0375), 0.0375, 1e-12);
}

TEST(MediumProgressSpeed, TimeIndexDoesNotLiftAnInPlaceTurn)
{
  // an in-place plan (every sample at one position, translational speed 0) stays at 0. A guard: the
  // constructor already rejects nonzero speeds on an in-place plan, so it holds without the branch.
  const Route stationary = Route::stationary(Vector2d(0.0, 0.0), 0.0);
  std::vector<MediumSample> turn;
  for (int i = 0; i < 5; ++i) {
    MediumSample m{0.0, 0.0, 0.0, 0.2 * i, 0.0, joints(0.0)};
    m.t = 0.5 * i;
    turn.push_back(m);
  }
  const MediumReference ref(turn, stationary, 0.0, joints(0.0), MediumSpeedIndex::Time);
  EXPECT_EQ(medium_progress_speed(ref, 0.0, 1.0, MediumSpeedIndex::Time, 0.02), 0.0);
}

// ---- the MPC follows the medium planner's plan by time (medium_speed_index: trajectory) ----

namespace
{
// A turn on the spot then a drive: yaw 0 -> 0.6 over 4 s within 5 mm (samples every 0.1 rad), the pan 0.7 -> -0.2
// with it, then 0.3 m along the turned heading at 0.1 m/s.
std::vector<MediumSample> turn_then_drive()
{
  std::vector<MediumSample> out;
  for (int i = 0; i <= 6; ++i) {
    MediumSample m{0.001 * i, 0.001 * i, 0.0, 0.1 * i, 0.0, joints(0.7 - 0.15 * i)};
    m.t = (4.0 / 6.0) * i;
    out.push_back(m);
  }
  for (int i = 1; i <= 3; ++i) {
    MediumSample m{0.006 + 0.1 * i, 0.006 + 0.1 * i * std::cos(0.6), 0.1 * i * std::sin(0.6), 0.6, 0.1, joints(-0.2)};
    m.t = 4.0 + i;
    out.push_back(m);
  }
  return out;
}
}  // namespace

TEST(MediumReference, YawAtTimeTakesTheShortestTurn)
{
  // across +-pi the shorter way, as yaw_at does in s
  std::vector<MediumSample> wrap{{0.0, 0.0, 0.0, 3.0, 0.1, joints(0.0)}, {0.1, 0.1, 0.0, -3.0, 0.1, joints(0.0)}};
  wrap[1].t = 1.0;
  const Route nav2({Vector2d(0.0, 0.0), Vector2d(0.1, 0.0)});
  const MediumReference ref(wrap, nav2, 0.1, joints(0.0), MediumSpeedIndex::Trajectory);
  EXPECT_NEAR(std::abs(std::remainder(ref.yaw_at_time(0.5), 2.0 * M_PI)), M_PI, 1e-9);
  EXPECT_NEAR(ref.yaw_at_time(-1.0), 3.0, 1e-12);
  EXPECT_NEAR(ref.yaw_at_time(9.0), -3.0, 1e-12);
}

TEST(MediumReference, YawAndPostureAtTimeFollowATurnOnTheSpot)
{
  // by arc the whole turn lies within 6 mm; by time it takes its 4 s
  const auto samples = turn_then_drive();
  const Route nav2({Vector2d(0.0, 0.0), Vector2d(2.0, 0.0)});
  const MediumReference ref(samples, nav2, 2.0, joints(0.0), MediumSpeedIndex::Trajectory);
  EXPECT_NEAR(ref.yaw_at_time(2.0), 0.3, 1e-9);
  EXPECT_NEAR(ref.posture_at_time(2.0)(0), 0.25, 1e-9);
  EXPECT_NEAR(ref.yaw_at(0.006), 0.6, 1e-9) << "the arc reading: the turn's end after 6 mm";
  EXPECT_NEAR(ref.posture_at_time(50.0)(0), -0.2, 1e-12);
}

TEST(MediumProgressSpeed, TrajectoryIndexReadsThePlansSpeedAtThatTime)
{
  // the plan's own speed at plan time tau wherever the robot is: 0 through the turn, 0.1 m/s on the drive
  const Route nav2({Vector2d(0.0, 0.0), Vector2d(2.0, 0.0)});
  const MediumReference ref(turn_then_drive(), nav2, 2.0, joints(0.0), MediumSpeedIndex::Trajectory);
  EXPECT_EQ(medium_progress_speed(ref, 0.2, 2.0, MediumSpeedIndex::Trajectory, 0.0375), 0.0);
  EXPECT_NEAR(medium_progress_speed(ref, 0.0, 5.5, MediumSpeedIndex::Trajectory, 0.0375), 0.1, 1e-9);
}

