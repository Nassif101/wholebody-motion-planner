// The whole-body stop check.
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <string>

#include "wholebody/mpc/controller.hpp"
#include "wholebody/mpc/stop_check.hpp"
#include "test_support.hpp"

using namespace mpc_test;
namespace wb = wholebody;
using Eigen::Vector3d;

namespace
{
Joints joints(const std::string & name)
{
  Joints q;
  const auto & values = payload().at("poses_rad").at(name);
  for (int i = 0; i < 6; ++i) q(i) = values.at(i).get<double>();
  return q;
}
CollisionModel model() { return CollisionModel(primitives(), CollisionConfig{}); }
StopCheckConfig bounds()
{
  StopCheckConfig c;
  c.delay_s = 0.05;
  c.base_decel = 0.5;
  c.yaw_decel = 1.0;
  c.arm_decel.setConstant(2.0);
  c.margin_m = 0.01;
  c.step_s = 0.02;
  return c;
}
const State kStart = state(0.0, 0.0, 0.0, joints("carry"));

// The robot's foremost reach along +x at kStart: where a wall's near face would touch it.
double front()
{
  static const double reach = [] {
    const World far = world_of({wb::Box{"probe", Vector3d(10.5, 0.0, 1.25), Vector3d(1.0, 6.0, 2.5), 0.0}});
    return 10.0 - model().nearest(kStart, far.at(0.0, 0.0))->distance;
  }();
  return reach;
}
// A wall across the robot's path with its near face `gap` ahead of the robot's front.
World wall_ahead(double gap)
{
  return world_of({wb::Box{"wall", Vector3d(front() + gap + 0.5, 0.0, 1.25), Vector3d(1.0, 6.0, 2.5), 0.0}});
}
Control drive(double v)
{
  Control u = Control::Zero();
  u(0) = v;
  return u;
}
// The base's identified map (config/tracking_model.yaml): a slope of 0.025 at zero, 0.98 beyond the 0.0225 rad/s scale
TrackingModel identified_map()
{
  TrackingModel m;
  m.turn_delta_inf = -0.0183124;
  m.turn_delta_zero = -0.974567;
  m.turn_scale = 0.0225;
  m.sideslip = -0.0225645;
  m.turn_offset = 0.0102769;
  m.turn_offset_com = -2.14624;
  return m;
}
// The distance the base travels from speed v under `bounds()`: the delay at v, then braking.
double travel(double v) { return v * 0.05 + v * v / (2.0 * 0.5); }
}  // namespace

TEST(StopCheck, FreeSweepPasses)
{
  const StopCheck check(model(), bounds());
  const auto result = check.check(kStart, drive(0.5), Control::Zero(), World{}, 0.0);
  EXPECT_TRUE(result.ok);
  EXPECT_FALSE(result.incident);
  EXPECT_TRUE(result.reason.empty());
  // nothing in the world: the closest things are the floor under the panel or the robot's own links, well clear
  EXPECT_TRUE(result.obstacle == "floor" || result.obstacle.rfind("self/", 0) == 0) << result.obstacle;
  EXPECT_GT(result.min_distance_m, 0.05);
  EXPECT_NEAR(result.stop_time_s, 0.05 + 0.5 / 0.5, 0.021);  // the delay, then 0.5 m/s at 0.5 m/s^2
}

TEST(StopCheck, AWallBeyondTheStoppingDistancePasses)
{
  const StopCheck check(model(), bounds());
  const auto result = check.check(kStart, drive(0.5), Control::Zero(), wall_ahead(travel(0.5) + 0.05), 0.0);
  EXPECT_TRUE(result.ok) << result.reason;
  EXPECT_NEAR(result.min_distance_m, 0.05, 0.012);  // what is left when it has stopped (the step's travel at most)
  EXPECT_EQ(result.obstacle, "wall");
}

TEST(StopCheck, BrakingIntoABoxFails)
{
  const StopCheck check(model(), bounds());
  const auto result = check.check(kStart, drive(0.5), Control::Zero(), wall_ahead(travel(0.5) - 0.05), 0.0);
  EXPECT_FALSE(result.ok);
  EXPECT_EQ(result.reason, "would_collide");
  EXPECT_FALSE(result.incident);  // the robot is at rest: not sending the command is enough
  EXPECT_EQ(result.obstacle, "wall");
  EXPECT_FALSE(result.link.empty());
  EXPECT_LT(result.min_distance_m, 0.01);
}

TEST(StopCheck, NoStoppingRoomIsAnIncident)
{
  const StopCheck check(model(), bounds());
  // already at 0.5 m/s with the wall inside the stopping distance: even braking now does not keep the margin
  const auto result = check.check(kStart, drive(0.5), drive(0.5), wall_ahead(travel(0.5) - 0.05), 0.0);
  EXPECT_FALSE(result.ok);
  EXPECT_TRUE(result.incident);
  EXPECT_EQ(result.reason, "no_stopping_room");
  // the executed speed counts although the command asks for less
  const auto slower = check.check(kStart, drive(0.1), drive(0.5), wall_ahead(travel(0.5) - 0.05), 0.0);
  EXPECT_FALSE(slower.ok);
  EXPECT_TRUE(slower.incident);
}

TEST(StopCheck, AgainstAWorkerACommandNoWorseThanHoldingPasses)
{
  // A worker walking at 0.5 m/s into the standing robot, 0.2 m in front of it, enters the margin whatever the robot
  // does (over a stop of 0.65 s it walks 0.33 m). Backing away at 0.3 m/s brings it into the margin and into contact
  // later than holding does, over the same window (each robot at rest after its stop while the worker walks on): it
  // passes. Driving at the worker brings both sooner: refused. Mutant: the comparison left out (backing away refused).
  // PredictsTracksOverTheSweep has the deep case (a signed distance stops ordering two sweeps that both overlap the
  // worker)
  const Vector3d size(0.5, 0.5, 1.8);
  const double x0 = front() + 0.2 + 0.25;
  World walking;
  walking.update_mover("worker", Eigen::Vector2d(x0 + 0.05, 0.0), size, -0.1);
  walking.update_mover("worker", Eigen::Vector2d(x0, 0.0), size, 0.0);
  const StopCheck check(model(), bounds());
  const auto back = check.check(kStart, drive(-0.3), Control::Zero(), walking, 0.0);
  EXPECT_TRUE(back.ok) << back.reason;
  EXPECT_EQ(back.obstacle, "worker");
  EXPECT_LT(back.min_distance_m, 0.01) << "the worker still enters the margin: the comparison let it pass";
  const auto forward = check.check(kStart, drive(0.3), Control::Zero(), walking, 0.0);
  EXPECT_FALSE(forward.ok);
  EXPECT_EQ(forward.obstacle, "worker");
  // a worker standing 8 cm in front: backing away keeps the margin, driving at it enters the margin and comes closer
  // than holding (8 cm): refused
  World standing;
  standing.update_mover("worker", Eigen::Vector2d(front() + 0.08 + 0.25, 0.0), size, 0.0);
  EXPECT_TRUE(check.check(kStart, drive(-0.3), Control::Zero(), standing, 0.0).ok);
  EXPECT_FALSE(check.check(kStart, drive(0.3), Control::Zero(), standing, 0.0).ok);
}

TEST(StopCheck, AgainstAWorkerInsideTheMarginACommandMustNotGoDeeper)
{
  // A worker already inside the margin is entered at once by every sweep, so the entry times alone would let any
  // command pass. Standing 1 cm into the robot's front: driving at it (0.3 m/s, 10 cm deeper) is refused, backing away
  // passes. Standing 4 mm inside the margin: a creep (0.04 m/s, 3.6 mm closer, short of contact) is refused. Walking in
  // at 0.2 m/s from 5 mm inside: backing away passes (no closer than holding), driving at it does not. Mutant: the
  // entries alone, each refusal passes
  const Vector3d size(0.5, 0.5, 1.8);
  const StopCheck check(model(), bounds());
  const auto standing = [&](double gap) {
    World w;
    w.update_mover("worker", Eigen::Vector2d(front() + gap + 0.25, 0.0), size, 0.0);
    return w;
  };
  const World touching = standing(-0.01), close = standing(0.006);
  const auto into = check.check(kStart, drive(0.3), Control::Zero(), touching, 0.0);
  EXPECT_FALSE(into.ok);
  EXPECT_TRUE(into.mover_compared);
  EXPECT_FALSE(into.mover_passed);
  EXPECT_TRUE(check.check(kStart, drive(-0.3), Control::Zero(), touching, 0.0).ok);
  EXPECT_FALSE(check.check(kStart, drive(0.04), Control::Zero(), close, 0.0).ok) << "a creep towards a standing worker";
  World walking;
  walking.update_mover("worker", Eigen::Vector2d(front() + 0.005 + 0.25 + 0.02, 0.0), size, -0.1);
  walking.update_mover("worker", Eigen::Vector2d(front() + 0.005 + 0.25, 0.0), size, 0.0);
  const auto back = check.check(kStart, drive(-0.3), Control::Zero(), walking, 0.0);
  EXPECT_TRUE(back.ok) << back.reason;
  EXPECT_TRUE(back.mover_passed) << "the comparison let it pass";
  EXPECT_FALSE(check.check(kStart, drive(0.3), Control::Zero(), walking, 0.0).ok);
}

TEST(StopCheck, TheHoldActsAfterTheTransportDelayAlone)
{
  // A refused command's hold is sent in the cycle that refuses it and acts after the transport delay (hold_delay_s,
  // 0.03 s), not after the command's delay (0.05 s, which adds the control period until the next check). At 0.5 m/s the
  // two stops end 1 cm apart: a wall that leaves the command's sweep 5 mm inside the margin leaves the hold's 5 mm
  // outside it. Mutant: the room swept with delay_s ("no_stopping_room")
  const StopCheck check(model(), bounds());
  const World wall = wall_ahead(travel(0.5) + 0.005);
  const auto result = check.check(kStart, drive(0.5), drive(0.5), wall, 0.0);
  EXPECT_FALSE(result.ok);
  EXPECT_EQ(result.reason, "would_collide");
  EXPECT_FALSE(result.incident);
  EXPECT_GE(result.room_sweeps, 1) << "the hold is swept although it is the start itself";
  // the planner's hold and hold_path take the same delay: 0.5 m/s for 0.03 s, then braking
  EXPECT_TRUE(check.hold(kStart, drive(0.5), wall, 0.0).ok);
  EXPECT_NEAR(hold_path(bounds(), kStart, drive(0.5)).back()(0), 0.5 * 0.03 + 0.5 * 0.5 / (2.0 * 0.5), 1e-6);
}

TEST(StopCheck, PanelSweepIntoABeamFails)
{
  const StopCheck check(model(), bounds());
  // a beam 0.03 m above the highest point of the robot (the carried panel), the base at rest
  const World high = world_of({wb::Box{"probe", Vector3d(0.0, 0.0, 6.0), Vector3d(8.0, 8.0, 2.0), 0.0}});
  const auto top = model().nearest(kStart, high.at(0.0, 0.0));
  ASSERT_TRUE(top.has_value());
  const double top_z = 5.0 - top->distance;
  const World beam = world_of({wb::Box{"beam", Vector3d(0.0, 0.0, top_z + 0.03 + 0.1), Vector3d(8.0, 8.0, 0.2), 0.0}});
  // the shoulder lift turns the rigid panel about the shoulder: one of its edges rises whichever way it turns
  Control turn = Control::Zero();
  turn(3) = 0.5;
  const auto still = check.check(kStart, Control::Zero(), Control::Zero(), beam, 0.0);
  EXPECT_TRUE(still.ok);
  EXPECT_NEAR(still.min_distance_m, 0.03, 1e-6);
  const auto moving = check.check(kStart, turn, Control::Zero(), beam, 0.0);
  EXPECT_FALSE(moving.ok);
  EXPECT_EQ(moving.reason, "would_collide");
  EXPECT_EQ(moving.obstacle, "beam");
  EXPECT_EQ(moving.link, top->link);  // the arm's sweep, not the base's: the base never moved
  // the same turn under a beam half a metre up is free
  const World far = world_of({wb::Box{"beam", Vector3d(0.0, 0.0, top_z + 0.5 + 0.1), Vector3d(8.0, 8.0, 0.2), 0.0}});
  EXPECT_TRUE(check.check(kStart, turn, Control::Zero(), far, 0.0).ok);
  // an arm already turning that fast has no room left: braking now still reaches the beam
  const auto late = check.check(kStart, Control::Zero(), turn, beam, 0.0);
  EXPECT_FALSE(late.ok);
  EXPECT_TRUE(late.incident);
  EXPECT_EQ(late.reason, "no_stopping_room");
}

TEST(StopCheck, TheArmsBrakingTravelCounts)
{
  // the panel's rise while the shoulder lift stops from 0.5 rad/s (the MPC's hold: over 0.5 s, 0.125 rad) comes on top
  // of its rise during the delay (0.05 s, 0.025 rad)
  const World high = world_of({wb::Box{"probe", Vector3d(0.0, 0.0, 6.0), Vector3d(8.0, 8.0, 2.0), 0.0}});
  const double top_z = 5.0 - model().nearest(kStart, high.at(0.0, 0.0))->distance;
  const auto beam_at = [&](double above) {
    return world_of({wb::Box{"beam", Vector3d(0.0, 0.0, top_z + above + 0.1), Vector3d(8.0, 8.0, 0.2), 0.0}});
  };
  Control turn = Control::Zero();
  turn(3) = 0.5;
  StopCheckConfig instant = bounds();
  instant.arm_decel.setConstant(1e6);  // an arm that stops at once: the delay's rise alone
  instant.arm_hold_min_s = 0.0;
  const double rise_delay = 0.5 - StopCheck(model(), instant).check(kStart, turn, Control::Zero(), beam_at(0.5), 0.0).min_distance_m;
  const double rise_full = 0.5 - StopCheck(model(), bounds()).check(kStart, turn, Control::Zero(), beam_at(0.5), 0.0).min_distance_m;
  EXPECT_GT(rise_delay, 0.005);
  EXPECT_GT(rise_full, 2.0 * rise_delay);  // 0.15 rad against 0.025 rad
  // a beam between the two: free for the arm that stops at once, not for the real one
  const World between = beam_at((rise_delay + rise_full) / 2.0 + 0.01);
  EXPECT_TRUE(StopCheck(model(), instant).check(kStart, turn, Control::Zero(), between, 0.0).ok);
  EXPECT_FALSE(StopCheck(model(), bounds()).check(kStart, turn, Control::Zero(), between, 0.0).ok);
}

TEST(StopCheck, TheArmStopsAsTheHoldDoes)
{
  // The MPC's hold (safe_arm_hold) stops all joints together along a parabola over T = max(kArmHoldMinS = 0.5 s, the
  // largest |v_j| / qdd_max_j): a joint at 0.1 rad/s travels 0.025 rad, not the 0.0025 rad of braking at its own limit.
  // The check's arm sweep is that stop (measured on the simulated robot: 0.027-0.033 rad from 0.10-0.12 rad/s, the
  // delay included).
  const StopCheck check(model(), bounds());  // arm_decel 2 rad/s^2, arm_hold_min_s 0.5
  EXPECT_DOUBLE_EQ(StopCheckConfig{}.arm_hold_min_s, kArmHoldMinS);
  Control slow = Control::Zero();
  slow(3) = 0.1;
  EXPECT_NEAR(check.check(kStart, slow, Control::Zero(), World{}, 0.0).stop_time_s, 0.05 + 0.5, 0.021);
  Control fast = Control::Zero();
  fast(3) = 0.1;
  fast(5) = -1.5;  // 1.5 / 2 = 0.75 s: longer than the minimum, for every joint
  EXPECT_NEAR(check.check(kStart, fast, Control::Zero(), World{}, 0.0).stop_time_s, 0.05 + 0.75, 0.021);
  // the travel: the panel's rise under a far beam from the slow turn alone is that of 0.005 + 0.025 rad
  const World high = world_of({wb::Box{"probe", Vector3d(0.0, 0.0, 6.0), Vector3d(8.0, 8.0, 2.0), 0.0}});
  const double top_z = 5.0 - model().nearest(kStart, high.at(0.0, 0.0))->distance;
  const World beam = world_of({wb::Box{"beam", Vector3d(0.0, 0.0, top_z + 0.5 + 0.1), Vector3d(8.0, 8.0, 0.2), 0.0}});
  const double rise = 0.5 - check.check(kStart, slow, Control::Zero(), beam, 0.0).min_distance_m;
  State turned = kStart;
  turned(4) += 0.030;  // the shoulder lift 0.030 rad on
  const double expected = 0.5 - model().nearest(turned, beam.at(0.0, 0.0))->distance;
  EXPECT_NEAR(rise, expected, 0.002);
  EXPECT_GT(rise, 0.005);
}

TEST(StopCheck, PresentIntrusionIsAnIncident)
{
  const StopCheck check(model(), bounds());
  const World inside = wall_ahead(-0.02);
  const auto forward = check.check(kStart, drive(0.2), Control::Zero(), inside, 0.0);
  EXPECT_FALSE(forward.ok);
  EXPECT_TRUE(forward.incident);
  EXPECT_EQ(forward.reason, "intrusion");
  // standing still does not make it worse: the command passes, the incident is still recorded
  const auto still = check.check(kStart, Control::Zero(), Control::Zero(), inside, 0.0);
  EXPECT_TRUE(still.ok);
  EXPECT_TRUE(still.incident);
  EXPECT_EQ(still.reason, "intrusion");
}

TEST(StopCheck, ACommandThatRetreatsFromACloseObstaclePasses)
{
  const StopCheck check(model(), bounds());
  const World close = wall_ahead(0.005);  // inside the 0.01 m margin
  EXPECT_FALSE(check.check(kStart, drive(0.2), Control::Zero(), close, 0.0).ok);
  const auto back = check.check(kStart, drive(-0.2), Control::Zero(), close, 0.0);
  EXPECT_TRUE(back.ok) << back.reason;
  EXPECT_FALSE(back.incident);
}

TEST(StopCheck, PredictsTracksOverTheSweep)
{
  const StopCheck check(model(), bounds());
  const Vector3d size(0.5, 0.5, 1.8);
  const double clear = front() + travel(0.5) + 0.25;  // a standing worker's near face here would pass
  {
    World world;
    world.update_track("track/1", Vector3d(clear + 0.25, 0.0, 0.9), 0.0, size, Vector3d::Zero(), 0.0);
    EXPECT_TRUE(check.check(kStart, drive(0.5), Control::Zero(), world, 0.0).ok);
  }
  {
    World world;  // the same worker walking towards the robot at 1 m/s
    world.update_track("track/1", Vector3d(clear + 0.25, 0.0, 0.9), 0.0, size, Vector3d(-1.0, 0.0, 0.0), 0.0);
    const auto result = check.check(kStart, drive(0.5), Control::Zero(), world, 0.0);
    EXPECT_FALSE(result.ok);
    EXPECT_EQ(result.obstacle, "track/1");
  }
  {
    World world;  // a worker inside the stopping distance, walking away faster than the robot follows
    world.update_track("track/1", Vector3d(front() + travel(0.5) - 0.05 + 0.25, 0.0, 0.9), 0.0, size, Vector3d(1.0, 0.0, 0.0), 0.0);
    EXPECT_TRUE(check.check(kStart, drive(0.5), Control::Zero(), world, 0.0).ok);
  }
}

TEST(StopCheck, PerceivedBoxesCount)
{
  const StopCheck check(model(), bounds());
  World world;
  Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
  pose.translation() = Vector3d(front() + travel(0.5) - 0.05 + 0.5, 0.0, 1.25);  // as tall as the wall: the panel leads
  world.set_perceived({ObstacleBox{"perceived/1", pose, Vector3d(1.0, 1.0, 2.5)}});
  const auto result = check.check(kStart, drive(0.5), Control::Zero(), world, 0.0);
  EXPECT_FALSE(result.ok);
  EXPECT_EQ(result.obstacle, "perceived/1");
}

TEST(StopCheck, ConfigFromTheProfile)
{
  // the delay is the CONTROL period (0.02 s; MpcConfig::dt is the MPC's 0.1 s stage) plus the command's transport delay
  const StopCheckConfig bounds = stop_check_config(config(), limits(), 0.02, 0.03);
  EXPECT_NEAR(bounds.delay_s, 0.05, 1e-12);
  EXPECT_DOUBLE_EQ(bounds.base_decel, limits().decel);
  EXPECT_DOUBLE_EQ(bounds.yaw_decel, limits().yaw_decel);
  EXPECT_EQ((bounds.arm_decel - limits().qdd_max).norm(), 0.0);
  EXPECT_EQ(bounds.tracking.map_parameters(), config().tracking.map_parameters());  // the MPC's own base model
  EXPECT_THROW(stop_check_config(config(), limits(), 0.0, 0.03), std::invalid_argument);
  StopCheckConfig no_decel;
  no_decel.base_decel = 0.0;
  EXPECT_THROW(StopCheck(model(), no_decel), std::invalid_argument);
  // the hold acts after the transport delay alone, never after the command's delay
  EXPECT_NEAR(bounds.hold_delay_s, 0.03, 1e-12);
  StopCheckConfig late_hold;
  late_hold.hold_delay_s = late_hold.delay_s + 0.01;
  EXPECT_THROW(StopCheck(model(), late_hold), std::invalid_argument);
  // values that are not finite are refused (a NaN or an infinite delay, margin or decel passes the >= 0 tests and would
  // reach the sweeps). Mutant caught: the finiteness checks removed
  for (double StopCheckConfig::*field : {&StopCheckConfig::delay_s, &StopCheckConfig::margin_m, &StopCheckConfig::base_decel,
                                          &StopCheckConfig::retreat_m, &StopCheckConfig::reach_m}) {
    StopCheckConfig c = bounds;
    c.*field = std::numeric_limits<double>::infinity();
    EXPECT_THROW(StopCheck(model(), c), std::invalid_argument);
    c.*field = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(StopCheck(model(), c), std::invalid_argument);
  }
}

// --- Obstacles inside the margin, opposing commands, the base's map ---

TEST(StopCheck, EachObstacleIsJudgedOnItsOwnDistance)
{
  // something already inside the margin (a worker's track brushing the base) must not let a command drive another part
  // into another obstacle "because the closest distance did not get worse"
  const StopCheck check(model(), bounds());
  const Vector3d size(0.5, 0.5, 1.8);
  // behind the robot, 5 mm from its rear: inside the 0.01 m margin, and the robot drives away from it
  World rear_only;
  const World probe = world_of({wb::Box{"probe", Vector3d(-10.5, 0.0, 1.25), Vector3d(1.0, 6.0, 2.5), 0.0}});
  const double rear = 10.0 - model().nearest(kStart, probe.at(0.0, 0.0))->distance;
  const Vector3d behind(-rear - 0.005 - 0.25, 0.0, 0.9);
  rear_only.update_track("track/behind", behind, 0.0, size, Vector3d::Zero(), 0.0);
  EXPECT_TRUE(check.check(kStart, drive(0.5), Control::Zero(), rear_only, 0.0).ok);  // a retreat from it
  // the same, with a wall inside the stopping distance ahead
  World both = wall_ahead(travel(0.5) - 0.05);
  both.update_track("track/behind", behind, 0.0, size, Vector3d::Zero(), 0.0);
  const auto result = check.check(kStart, drive(0.5), Control::Zero(), both, 0.0);
  EXPECT_FALSE(result.ok);
  EXPECT_EQ(result.obstacle, "wall");
  EXPECT_EQ(result.reason, "would_collide");
}

TEST(StopCheck, SlidingAlongAnObstacleInsideTheMarginIsRefused)
{
  // inside the margin only standing still or a motion that ends farther away passes
  const StopCheck check(model(), bounds());
  // a wall along the robot's left side, 5 mm from it: driving forward keeps the distance and is refused
  const World probe = world_of({wb::Box{"probe", Vector3d(0.0, 10.5, 1.25), Vector3d(12.0, 1.0, 2.5), 0.0}});
  const double left = 10.0 - model().nearest(kStart, probe.at(0.0, 0.0))->distance;
  const World beside = world_of({wb::Box{"side", Vector3d(0.0, left + 0.005 + 0.5, 1.25), Vector3d(12.0, 1.0, 2.5), 0.0}});
  EXPECT_FALSE(check.check(kStart, drive(0.3), Control::Zero(), beside, 0.0).ok);
  EXPECT_TRUE(check.check(kStart, Control::Zero(), Control::Zero(), beside, 0.0).ok);  // standing still
  // 5 cm away (outside the margin) the same drive passes
  const World clear = world_of({wb::Box{"side", Vector3d(0.0, left + 0.05 + 0.5, 1.25), Vector3d(12.0, 1.0, 2.5), 0.0}});
  EXPECT_TRUE(check.check(kStart, drive(0.3), Control::Zero(), clear, 0.0).ok);
}

TEST(StopCheck, FailsClosedOnValuesThatAreNotNumbers)
{
  const StopCheck check(model(), bounds());
  Control bad = drive(0.2);
  bad(4) = std::numeric_limits<double>::quiet_NaN();
  for (const auto & result : {check.check(kStart, bad, Control::Zero(), World{}, 0.0),
                              check.check(kStart, drive(0.2), bad, World{}, 0.0)}) {
    EXPECT_FALSE(result.ok);
    EXPECT_EQ(result.reason, "invalid");
  }
  State lost = kStart;
  lost(1) = std::numeric_limits<double>::infinity();
  EXPECT_FALSE(check.check(lost, drive(0.2), Control::Zero(), World{}, 0.0).ok);
}

TEST(StopCheck, OppositeSignsSweepTheMotionTheRobotHas)
{
  // commanded to back up while still rolling forward at 0.5 m/s into a wall inside the stopping distance: the forward
  // motion is what must stop
  const StopCheck check(model(), bounds());
  const auto result = check.check(kStart, drive(-0.5), drive(0.5), wall_ahead(travel(0.5) - 0.05), 0.0);
  EXPECT_FALSE(result.ok);
  EXPECT_EQ(result.obstacle, "wall");
}

TEST(StopCheck, ACommandOpposingTheMotionIsSweptToo)
{
  // Creeping forward at 0.02 m/s, commanded back at 0.3 m/s towards a wall behind the robot inside the reverse stopping
  // distance. Sweeping only the motion the robot has (forward) passes it; the command must be swept too. Mutant caught:
  // the opposing axis takes the executed velocity alone.
  const StopCheck check(model(), bounds());
  const World probe = world_of({wb::Box{"probe", Vector3d(-10.5, 0.0, 1.25), Vector3d(1.0, 6.0, 2.5), 0.0}});
  const double rear = 10.0 - model().nearest(kStart, probe.at(0.0, 0.0))->distance;  // the robot's rearmost reach
  const World behind = world_of({wb::Box{"wall", Vector3d(-(rear + travel(0.3) - 0.04) - 0.5, 0.0, 1.25),
                                          Vector3d(1.0, 6.0, 2.5), 0.0}});
  const auto result = check.check(kStart, drive(-0.3), drive(0.02), behind, 0.0);
  EXPECT_FALSE(result.ok);
  EXPECT_EQ(result.obstacle, "wall");
  EXPECT_EQ(result.reason, "would_collide");  // refusing it is enough: the forward creep stops clear
  // with the wall out of reach the same command passes, and so does the creep alone
  const World far = world_of({wb::Box{"wall", Vector3d(-(rear + travel(0.3) + 0.05) - 0.5, 0.0, 1.25),
                                       Vector3d(1.0, 6.0, 2.5), 0.0}});
  EXPECT_TRUE(check.check(kStart, drive(-0.3), drive(0.02), far, 0.0).ok);
  EXPECT_TRUE(check.check(kStart, drive(0.02), drive(0.02), behind, 0.0).ok);
}

TEST(StopCheck, ACommandIsSweptThroughTheMapItIsGiven)
{
  // The MPC adapts its turn gain online, and a gain adapted upwards turns a commanded start faster than the reset map
  // sweeps it; the planner gives the check the MPC's model of each cycle (set_tracking). A spin in place commanded at
  // 0.35 rad/s past a post the standing robot clears by 5.5 cm: through the identity map the panel's corner keeps about
  // 1.6 cm, through a gain of 1.3 it enters the margin. Mutant: set_tracking ignored
  const World probe = world_of({wb::Box{"probe", Vector3d(0.0, 10.5, 1.25), Vector3d(12.0, 1.0, 2.5), 0.0}});
  const double left = 10.0 - model().nearest(kStart, probe.at(0.0, 0.0))->distance;
  const World post =
    world_of({wb::Box{"post", Vector3d(front() - 0.1, left + 0.055 + 0.1, 1.25), Vector3d(0.2, 0.2, 2.5), 0.0}});
  Control spin = Control::Zero();
  spin(1) = 0.35;
  StopCheck check(model(), bounds());
  const auto reset = check.check(kStart, spin, Control::Zero(), post, 0.0);
  EXPECT_TRUE(reset.ok) << reset.reason;
  EXPECT_EQ(reset.obstacle, "post");
  TrackingModel faster;
  faster.turn_delta_inf = 0.3;
  faster.turn_delta_zero = 0.3;
  check.set_tracking(faster);
  EXPECT_EQ(check.config().tracking.turn_delta_inf, 0.3);
  const auto adapted = check.check(kStart, spin, Control::Zero(), post, 0.0);
  EXPECT_FALSE(adapted.ok);
  EXPECT_EQ(adapted.obstacle, "post");
  EXPECT_LT(adapted.min_distance_m, reset.min_distance_m - 0.005);
  // a map that does not rise is refused, and the check keeps the one it has
  TrackingModel falling;
  falling.turn_delta_inf = -1.0;
  EXPECT_THROW(check.set_tracking(falling), std::invalid_argument);
  EXPECT_EQ(check.config().tracking.turn_delta_inf, 0.3);
  // a NaN delta passes std::min's test (min(1, NaN) is 1), and a turn scale <= 0 divides the map by zero. Mutant
  // caught: finiteness and the scale unchecked
  TrackingModel nan_delta;
  nan_delta.turn_delta_inf = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(check.set_tracking(nan_delta), std::invalid_argument);
  EXPECT_THROW(turn_command(nan_delta, 0.5), std::invalid_argument);
  TrackingModel flat_scale;
  flat_scale.turn_delta_inf = 0.3;
  flat_scale.turn_scale = 0.0;
  EXPECT_THROW(check.set_tracking(flat_scale), std::invalid_argument);
  EXPECT_EQ(check.config().tracking.turn_delta_inf, 0.3);
}

TEST(StopCheck, TheYawBrakesAtItsOwnLimit)
{
  // a turn in place at 1 rad/s stops in the delay plus 1 / yaw_decel
  const StopCheck check(model(), bounds());  // yaw_decel 1.0, base_decel 0.5
  Control turn = Control::Zero();
  turn(1) = 1.0;
  EXPECT_NEAR(check.check(kStart, turn, Control::Zero(), World{}, 0.0).stop_time_s, 0.05 + 1.0, 0.021);
  // and its sweep carries the panel's corner round: a post the standing robot clears by 0.05 m is reached
  const World probe = world_of({wb::Box{"probe", Vector3d(0.0, 10.5, 1.25), Vector3d(12.0, 1.0, 2.5), 0.0}});
  const double left = 10.0 - model().nearest(kStart, probe.at(0.0, 0.0))->distance;
  const World post = world_of({wb::Box{"post", Vector3d(front() - 0.1, left + 0.05 + 0.1, 1.25), Vector3d(0.2, 0.2, 2.5), 0.0}});
  EXPECT_TRUE(check.check(kStart, Control::Zero(), Control::Zero(), post, 0.0).ok);
  const auto turning = check.check(kStart, turn, Control::Zero(), post, 0.0);
  Control other = turn;
  other(1) = -1.0;
  const auto away = check.check(kStart, other, Control::Zero(), post, 0.0);
  EXPECT_NE(turning.ok, away.ok);  // one way swings the corner into the post, the other away from it
  EXPECT_EQ((turning.ok ? away : turning).obstacle, "post");
}

TEST(StopCheck, AnExecutedTurnIsTheRobotsMotionNotACommand)
{
  // The sweep runs the base through the MPC's tracking map, which takes a command to the motion it gives; a measured
  // (executed) velocity is that motion already. With the identified map, 0.235 rad/s pushed through it again would turn
  // at 0.209, and the yaw sweep would fall 6.6 mrad short of the braking it stands for. The sweep starts from the
  // command that gives the measured rate
  StopCheckConfig c = bounds();  // delay 0.05 s, yaw_decel 1.0
  c.step_s = 0.005;
  c.tracking = identified_map();
  const StopCheck check(model(), c);
  Control executed = Control::Zero();
  executed(1) = 0.235;
  const auto path = hold_path(c, kStart, executed);
  ASSERT_GE(path.size(), 2u);
  // the first step turns at the measured rate. Mutant: the map applied to the executed rate (0.209)
  EXPECT_NEAR(path[1](2) - path[0](2), 0.235 * 0.005, 1e-7);
  // and the sweep turns at least as far as that rate braked at the limit after the hold's delay (0.03 s)
  EXPECT_GE(path.back()(2) - path.front()(2), 0.235 * c.hold_delay_s + 0.235 * 0.235 / (2.0 * 1.0) - 1e-4);
  // check() sweeps it so: its stop time is the delay and the braking of the command (0.261 rad/s at 1 rad/s^2)
  EXPECT_NEAR(check.check(kStart, Control::Zero(), executed, World{}, 0.0).stop_time_s, 0.05 + turn_command(c.tracking, 0.235), 0.006);
  // a command larger than the motion is still a command (the map's own turn)
  Control command = Control::Zero();
  command(1) = 0.5;
  EXPECT_NEAR(check.check(kStart, command, executed, World{}, 0.0).stop_time_s, 0.05 + 0.5, 0.006);
}

TEST(StopCheck, TheSweepsStartInCommandSpace)
{
  // Under the identified map a command turns slower than its value, so a measured rate compared with a command directly
  // would let a command between the two win (the MPC eases a turn by at most 0.016 rad/s a cycle: every easing cycle of
  // a steady turn) and be swept at the motion it gives, below the robot's own
  StopCheckConfig c = bounds();
  c.step_s = 0.005;
  c.tracking = identified_map();
  const double back = turn_command(c.tracking, 0.235);  // 0.261 rad/s gives 0.235
  Control command = Control::Zero(), executed = Control::Zero();
  command(1) = 0.24;
  executed(1) = 0.235;
  // Mutant: the measured rate itself compared (the command's 0.24 wins and turns at 0.214)
  const auto easing = sweep_starts(c, command, executed);
  EXPECT_NEAR(easing.start(1), back, 1e-12);
  EXPECT_FALSE(easing.opposes);
  const StopCheck check(model(), c);
  EXPECT_NEAR(check.check(kStart, command, executed, World{}, 0.0).stop_time_s, 0.05 + back, 0.006);
  // mixed: the base's speed from the command, its turn from the motion
  Control mixed_command = command, mixed_executed = executed;
  mixed_command(0) = 0.2;
  mixed_command(1) = 0.1;
  mixed_executed(0) = 0.1;
  const auto mixed = sweep_starts(c, mixed_command, mixed_executed);
  EXPECT_EQ(mixed.start(0), 0.2);
  EXPECT_NEAR(mixed.start(1), back, 1e-12);
  // opposing: the motion first, then the command as it is. Mutant: the opposing command taken back as motion (-0.3275)
  Control opposing_command = mixed_command;
  opposing_command(1) = -0.3;
  const auto opposing = sweep_starts(c, opposing_command, mixed_executed);
  EXPECT_TRUE(opposing.opposes);
  EXPECT_NEAR(opposing.start(1), back, 1e-12);
  EXPECT_EQ(opposing.reversed(1), -0.3);
  EXPECT_EQ(opposing.reversed(0), 0.2);
  // the unicycle: the plain values
  const auto plain = sweep_starts(bounds(), command, executed);
  EXPECT_EQ(plain.start(1), 0.24);
}

TEST(StopCheck, ATurnIsAlsoSweptAsIfItStoppedAtOnce)
{
  // The simulated robot stops its turn much sooner than the check's yaw braking, for the distance it drives, so its
  // stop runs straighter than the swept turn. The check also sweeps the turn stopped at once (the straight
  // continuation). A post 5.5 cm ahead of the panel's left front (the carry pose's foremost part, 0.52 m ahead): at 0.2
  // m/s the straight continuation comes 5 mm from it, a left turn at 0.6 rad/s swings the panel back and keeps about
  // 2.3 cm. The stops between are left out here (between_sweeps 0: the 1/4 one comes within the margin too and would
  // refuse the turn alone), so the straight continuation decides
  const World probe = world_of({wb::Box{"probe", Vector3d(10.5, 1.575, 1.25), Vector3d(1.0, 2.85, 2.5), 0.0}});
  const double left_front = 10.0 - model().nearest(kStart, probe.at(0.0, 0.0))->distance;  // of the robot left of 0.15 m
  const World post = world_of({wb::Box{"post", Vector3d(left_front + 0.055 + 0.1, 0.25, 1.25), Vector3d(0.2, 0.2, 2.5), 0.0}});
  StopCheckConfig two = bounds();
  two.between_sweeps = 0;
  const StopCheck check(model(), two);
  Control straight = Control::Zero(), turn = Control::Zero();
  straight(0) = turn(0) = 0.2;
  turn(1) = 0.6;
  EXPECT_FALSE(check.check(kStart, straight, Control::Zero(), post, 0.0).ok);
  // Mutant: the swept turn alone
  const auto turning = check.check(kStart, turn, Control::Zero(), post, 0.0);
  EXPECT_FALSE(turning.ok);
  EXPECT_EQ(turning.obstacle, "post");
  // a right turn swings the panel's left front into the post as well
  turn(1) = -0.6;
  EXPECT_FALSE(check.check(kStart, turn, Control::Zero(), post, 0.0).ok);
  turn(1) = 0.6;
  // The opposing command's straight continuation: creeping back (the executed motion) while commanded forward into a
  // left turn; the reversed sweep is the command, and its straight continuation reaches the post. Mutant: the reversed
  // sweep without its straight continuation
  Control creeping = Control::Zero();
  creeping(0) = -0.05;
  EXPECT_FALSE(check.check(kStart, turn, creeping, post, 0.0).ok);
  // the hold's straight continuation: the robot already turning so, the hold cannot keep clear either (an incident).
  // Mutant: the room sweep without its straight continuation ("would_collide")
  const auto held = check.check(kStart, turn, turn, post, 0.0);
  EXPECT_FALSE(held.ok);
  EXPECT_EQ(held.reason, "no_stopping_room");
}

TEST(StopCheck, NearAnObstacleTheStopsBetweenAreSweptToo)
{
  // A stop between the full turn and the turn stopped at once can lie outside both; on the simulated robot its stops
  // left the two by up to 8 mm. Near an obstacle the check sweeps three stops between (the turn's motion scaled to 1/4,
  // 1/2, 3/4). A 4 cm post at (0.56, 0.68), beside the panel's left end: at 0.3 m/s turning left at 0.6 rad/s, both of
  // the two keep 3.4 cm from it, a stop between reaches 7 mm into it. Mutant: the two only
  StopCheckConfig two = bounds();
  two.between_sweeps = 0;
  const World post = world_of({wb::Box{"post", Vector3d(0.56, 0.68, 1.25), Vector3d(0.04, 0.04, 2.5), 0.0}});
  Control turn = Control::Zero();
  turn(0) = 0.3;
  turn(1) = 0.6;
  const auto with_two = StopCheck(model(), two).check(kStart, turn, Control::Zero(), post, 0.0);
  EXPECT_TRUE(with_two.ok);
  EXPECT_NEAR(with_two.min_distance_m, 0.034, 0.002);
  const auto with_five = StopCheck(model(), bounds()).check(kStart, turn, Control::Zero(), post, 0.0);
  EXPECT_FALSE(with_five.ok);
  EXPECT_EQ(with_five.obstacle, "post");
  EXPECT_LT(with_five.min_distance_m, 0.0);
  // how many are swept. Far from every obstacle: the two. Mutant: the stops between always swept
  const StopCheck five(model(), bounds());
  // (within the check's reach, about 1 m from the swept panel: beyond the 0.18 m trigger. Mutant: the stops between
  // swept whenever an obstacle is in reach)
  const World far = world_of({wb::Box{"post", Vector3d(1.5, 0.68, 1.25), Vector3d(0.04, 0.04, 2.5), 0.0}});
  EXPECT_EQ(five.check(kStart, turn, Control::Zero(), far, 0.0).sweeps, 2);
  // with no obstacle at all: the robot's own clearance and the floor's do not call the stops between (a turn does not
  // bring them nearer). The panel level and extended, 0.41 m over the floor, and a fast turn (0.55 rad swept: a trigger
  // of about 0.45 m). Mutant: the trigger taking every pair's distance (the floor's)
  Control fast = turn;
  fast(1) = 1.0;
  EXPECT_EQ(five.check(state(0.0, 0.0, 0.0, joints("level_extension")), fast, Control::Zero(), World{}, 0.0).sweeps, 2);
  // the same for the robot itself, on a model with the MPC's self links (wholebody_mpc.yaml): the panel at carry within
  // 0.18 m of its own arm. Mutant: the trigger taking the robot's own clearance
  CollisionConfig with_self;
  with_self.self_links = {"forearm_link", "shoulder_pan_link", "upper_arm_link", "wrist_1_link"};
  const CollisionModel own(primitives(), with_self);
  const auto self = own.nearest_self(kStart);
  ASSERT_TRUE(self.has_value());
  ASSERT_LT(self->distance, 0.01 + 1.6 * 0.21 / 2.0) << "the robot's own clearance would not call them: nothing is tested";
  EXPECT_EQ(StopCheck(own, bounds()).check(kStart, turn, Control::Zero(), World{}, 0.0).sweeps, 2);
  // a post the turn passes within the trigger and clears: all five, each passing. Mutant: the trigger left out
  const World near = world_of({wb::Box{"post", Vector3d(0.56, 0.80, 1.25), Vector3d(0.04, 0.04, 2.5), 0.0}});
  const auto passing = five.check(kStart, turn, Control::Zero(), near, 0.0);
  EXPECT_TRUE(passing.ok);
  EXPECT_EQ(passing.sweeps, 5);
  // between_sweeps sets how many: one between gives three. Mutant: the count fixed at three between
  StopCheckConfig three = bounds();
  three.between_sweeps = 1;
  EXPECT_EQ(StopCheck(model(), three).check(kStart, turn, Control::Zero(), near, 0.0).sweeps, 3);
  // the hold's room, when the command is refused, is swept as a start is. Already turning so beside the post: the hold
  // is the start itself but acts after the transport delay alone, so it is swept on its own: all five, and a stop
  // between leaves no room. Mutant: the room's two sweeps only ("would_collide")
  const auto turning = five.check(kStart, turn, turn, post, 0.0);
  EXPECT_EQ(turning.reason, "no_stopping_room");
  EXPECT_EQ(turning.room_sweeps, 5);
  // at rest: the hold stands, one sweep, and has room
  const auto from_rest = five.check(kStart, turn, Control::Zero(), post, 0.0);
  EXPECT_EQ(from_rest.reason, "would_collide");
  EXPECT_EQ(from_rest.room_sweeps, 1);
  // a turn in place: the turn and standing still, two
  Control spin = Control::Zero();
  spin(1) = 0.6;
  EXPECT_EQ(five.check(kStart, spin, Control::Zero(), far, 0.0).sweeps, 2);
  // a start that does not turn: one
  EXPECT_EQ(five.check(kStart, Control::Zero(), Control::Zero(), far, 0.0).sweeps, 1);
}

TEST(StopCheck, TheForwardSpeedIsTakenBackAtTheStartsTurn)
{
  // with speed_turn the map scales a speed command by the yaw rate the base turns at, so an executed speed is taken
  // back at the turn the sweep starts with, also when that turn is the command's
  StopCheckConfig c = bounds();
  c.tracking.speed_turn = 0.5;
  Control command = Control::Zero(), executed = Control::Zero();
  executed(0) = 0.3;
  executed(1) = 0.2;
  command(1) = 0.25;  // the command's turn wins
  const auto starts = sweep_starts(c, command, executed);
  EXPECT_EQ(starts.start(1), 0.25);
  // forward speed = v (1 - speed_turn sabs(yaw rate)), sabs(x) = sqrt(x^2 + 1e-4) - 0.01: the measured 0.3 at 0.25
  // rad/s
  const double scale = 1.0 - 0.5 * (std::sqrt(0.25 * 0.25 + 1e-4) - 0.01);
  // Mutant: taken back at the executed turn (0.2 rad/s: 0.3315, which drives at 0.2917 < 0.3)
  EXPECT_NEAR(starts.start(0), 0.3 / scale, 1e-12);
  // the hold takes both back at the executed turn
  const auto path = hold_path(c, kStart, executed);
  ASSERT_GE(path.size(), 2u);
  const double step = std::hypot(path[1](0) - path[0](0), path[1](1) - path[0](1));
  EXPECT_NEAR(step / 0.02, 0.3, 1e-3);  // the first step (0.02 s) at the measured speed
}

TEST(StopCheck, TheForwardSpeedIsTakenBackAtTheStartsTurnUnderThePlantsMap)
{
  // the map's turn and its speed_turn together; the speed is taken back at the motion of the start's turn command, the
  // map applied once. Mutant: the turn map applied twice (the command's rate taken as motion and mapped again)
  StopCheckConfig c = bounds();
  c.tracking = identified_map();
  c.tracking.speed_turn = 0.5;
  Control command = Control::Zero(), executed = Control::Zero();
  executed(0) = 0.3;
  executed(1) = 0.2;
  command(1) = 0.25;  // the command's turn wins (0.2 rad/s is about 0.226 as a command)
  const auto starts = sweep_starts(c, command, executed);
  ASSERT_EQ(starts.start(1), 0.25);
  const double yaw = turn_rate(c.tracking, 0.25);  // the motion the command gives
  const double scale = 1.0 - 0.5 * (std::sqrt(yaw * yaw + 1e-4) - 0.01);
  EXPECT_NEAR(starts.start(0), 0.3 / scale, 1e-12);
}

TEST(StopCheck, RefusesAMapThatDoesNotRise)
{
  // the check takes executed velocities back through the map's inverse
  StopCheckConfig c = bounds();
  c.tracking.turn_delta_zero = -1.5;  // a slope of -0.5 at zero
  EXPECT_THROW(StopCheck(model(), c), std::invalid_argument);
}

TEST(StopCheck, ThePrefilterReachesAsFarAsTheSweepTravels)
{
  // an obstacle beyond the reach from where the robot stands, inside it from where it would stop
  StopCheckConfig c = bounds();
  c.reach_m = front() + 0.05;
  const StopCheck check(model(), c);
  const auto result = check.check(kStart, drive(0.5), Control::Zero(), wall_ahead(travel(0.5) - 0.05), 0.0);
  EXPECT_FALSE(result.ok);
  EXPECT_EQ(result.obstacle, "wall");
}

TEST(StopCheck, TheSweepIsSampledFinelyWhateverTheStep)
{
  // no more than max_sample_travel_m between samples; a coarse step_s must not step over a thin obstacle. A rod 2 cm
  // thick across the path at the panel's height, 0.10 m ahead: the sweep goes 0.275 m, through it and past.
  StopCheckConfig coarse = bounds();
  coarse.step_s = 0.5;
  const World rod = world_of({wb::Box{"rod", Vector3d(front() + 0.10 + 0.01, 0.0, 1.25), Vector3d(0.02, 6.0, 2.5), 0.0}});
  for (const StopCheckConfig & c : {bounds(), coarse, StopCheckConfig{}}) {
    const auto result = StopCheck(model(), c).check(kStart, drive(0.5), Control::Zero(), rod, 0.0);
    EXPECT_FALSE(result.ok) << c.step_s;
    EXPECT_LT(result.min_distance_m, 0.0) << c.step_s;  // a sample inside it, not one before and one after
  }
}

TEST(StopCheck, ThePanelDrivenIntoTheBaseIsRefused)
{
  // The MPC keeps the panel off its own base (a self row), and so does the stop check. One arm joint bent until the
  // panel is 1.2-2.5 cm above the base (the floor farther than 5 cm), then driven on: refused against "self/base";
  // driven back: allowed. Mutant caught: the panel-base pair not swept
  const CollisionModel m = model();
  const StopCheck check(m, bounds());
  bool found = false;
  for (int j = 4; j <= 8 && !found; ++j)  // the state's q1..q5
    for (const double sign : {1.0, -1.0}) {
      State at = kStart;
      double previous = m.panel_base_distance(at);
      for (int k = 0; k < 400 && previous >= 0.025; ++k) {
        State trial = at;
        trial(j) += sign * 0.005;
        const double d = m.panel_base_distance(trial);
        if (!(d < previous)) break;  // this way the panel moves off the base
        at = trial;
        previous = d;
      }
      if (!(previous > 0.012 && previous < 0.025) || !(m.floor_distance(at) > 0.05)) continue;
      Control toward = Control::Zero(), back = Control::Zero();
      toward(j - 1) = sign * 0.5;  // the control's joint rate for the state's joint
      back(j - 1) = -sign * 0.5;
      const auto refused = check.check(at, toward, Control::Zero(), World{}, 0.0);
      EXPECT_FALSE(refused.ok) << "joint " << j - 3;
      EXPECT_EQ(refused.obstacle, "self/base") << "joint " << j - 3;
      EXPECT_TRUE(check.check(at, back, Control::Zero(), World{}, 0.0).ok) << "joint " << j - 3;
      found = true;
      break;
    }
  ASSERT_TRUE(found) << "no single arm joint brings the panel within 2.5 cm of the base";
}

TEST(StopCheck, TheFloorAndTheRobotItselfAreObstaclesToo)
{
  // the arm's braking sweep can put the panel into the floor (here; the base: ThePanelDrivenIntoTheBaseIsRefused)
  const StopCheck check(model(), bounds());
  // lower the panel towards the ground until the collision model's floor distance is 0.02 m
  State low = kStart;
  double step = 0.4;
  for (int i = 0; i < 60; ++i) {  // bisect the shoulder lift for a 0.02 m floor distance
    State trial = low;
    trial(4) += step;
    if (model().floor_distance(trial) > 0.02) low = trial;
    else step /= 2.0;
  }
  ASSERT_LT(model().floor_distance(low), 0.03);
  ASSERT_GT(model().floor_distance(low), 0.0);
  Control down = Control::Zero();
  down(3) = 0.5;  // the direction the bisection lowered it in
  const auto result = check.check(low, down, Control::Zero(), World{}, 0.0);
  EXPECT_FALSE(result.ok);
  EXPECT_EQ(result.obstacle, "floor");
  Control up = Control::Zero();
  up(3) = -0.5;
  EXPECT_TRUE(check.check(low, up, Control::Zero(), World{}, 0.0).ok);
}

TEST(StopCheck, NearestEachGivesEveryObstaclesOwnDistance)
{
  const auto obstacles = wall_ahead(0.30).at(0.0, 0.0);
  std::vector<ObstacleBox> two = obstacles;
  Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
  pose.translation() = Vector3d(front() + 1.0 + 0.5, 0.0, 1.25);
  two.push_back({"far", pose, Vector3d(1.0, 6.0, 2.5)});
  const auto each = model().nearest_each(kStart, two);
  ASSERT_EQ(each.size(), 2u);
  EXPECT_EQ(each[0].obstacle, "wall");
  EXPECT_NEAR(each[0].distance, 0.30, 1e-6);
  EXPECT_EQ(each[1].obstacle, "far");
  EXPECT_NEAR(each[1].distance, 1.0, 1e-6);
  EXPECT_NEAR(model().nearest(kStart, two)->distance, 0.30, 1e-6);  // the smallest of them is nearest()'s
  EXPECT_TRUE(model().nearest_each(kStart, {}).empty());
}

TEST(StopCheck, AHoldIsCheckedForItsRoom)
{
  // hold() is the room check() gives a refused command, for a cycle that holds anyway (the goal manager's): clear at
  // rest in the open; braking from 0.5 m/s towards a wall inside its stopping distance, no stopping room, as check()'s
  // own room says; inside a wall, an intrusion
  const StopCheck check(model(), bounds());
  EXPECT_TRUE(check.hold(kStart, Control::Zero(), World{}, 0.0).ok);
  const World short_room = wall_ahead(travel(0.5) - 0.05);
  const auto held = check.hold(kStart, drive(0.5), short_room, 0.0);
  EXPECT_FALSE(held.ok);
  EXPECT_TRUE(held.incident);
  EXPECT_EQ(held.reason, "no_stopping_room");
  EXPECT_EQ(held.obstacle, "wall");
  EXPECT_EQ(check.check(kStart, drive(0.5), drive(0.5), short_room, 0.0).reason, "no_stopping_room");
  const auto inside = check.hold(kStart, Control::Zero(), wall_ahead(-0.02), 0.0);
  EXPECT_TRUE(inside.incident);
  EXPECT_EQ(inside.reason, "intrusion");
}

TEST(StopCheck, NearestEachMeasuresOnlyBelowItsThreshold)
{
  // The check's cost with perceived boxes: an obstacle whose lower bound is above exact_below is not measured: its
  // entry holds the bound (no larger than its distance), an empty link and exact false; one below it is measured as
  // without the threshold. A penetrating obstacle's bound is negative, never the bounding boxes' unsigned 0. Mutants:
  // the bound taken as the unsigned gap whatever the overlap (a primitive's max(gap, separating axes), or the whole
  // robot's box)
  std::vector<ObstacleBox> two = wall_ahead(0.30).at(0.0, 0.0);
  Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
  pose.translation() = Vector3d(front() + 1.0 + 0.5, 0.0, 1.25);
  two.push_back({"far", pose, Vector3d(1.0, 6.0, 2.5)});
  const auto all = model().nearest_each(kStart, two);
  const auto some = model().nearest_each(kStart, two, 0.5);
  ASSERT_EQ(some.size(), 2u);
  EXPECT_TRUE(some[0].exact);
  EXPECT_EQ(some[0].distance, all[0].distance);
  EXPECT_EQ(some[0].link, all[0].link);
  EXPECT_FALSE(some[1].exact);
  EXPECT_EQ(some[1].obstacle, "far");
  EXPECT_TRUE(some[1].link.empty());
  EXPECT_GT(some[1].distance, 0.5);
  EXPECT_LE(some[1].distance, all[1].distance + 1e-12);
  for (const auto & pair : model().nearest_each(kStart, two, 0.2)) EXPECT_FALSE(pair.exact) << pair.obstacle;
  const auto inside = model().nearest_each(kStart, wall_ahead(-0.05).at(0.0, 0.0), -0.04);
  ASSERT_EQ(inside.size(), 1u);
  EXPECT_TRUE(inside[0].exact);
  EXPECT_LT(inside[0].distance, -0.04);
}

namespace
{
// Random cases for the cull: `boxes` boxes in the 5 x 5 m around the robot (those it is inside of now left out: an
// intrusion settles the check at once; those within the margin kept) and two walking tracks; postures about the two
// carries, commands with a turn of `turn_min` to 0.8 rad/s (either way) and executed velocities (some the command, some
// opposing). Each case is checked culled and with every obstacle measured at every sample; the results must agree field
// for field.
struct CullCounts
{
  int refused = 0, clear = 0, between = 0, incidents = 0, inside_margin = 0;
  double culled_ms = 0.0, every_ms = 0.0;
};
CullCounts compare_cull(const CollisionModel & collision, unsigned seed, int boxes_per_case, double turn_min)
{
  std::mt19937 rng(seed);
  const auto uniform = [&](double lo, double hi) { return std::uniform_real_distribution<double>(lo, hi)(rng); };
  StopCheckConfig culled = stop_check_config(config(), limits(), 0.02, 0.03), every = culled;
  every.cull = false;
  const StopCheck fast(collision, culled), reference(collision, every);
  CullCounts counts;
  const auto timed = [&](const StopCheck & check, const State & x, const Control & u, const Control & e, const World & w,
                         double & ms) {
    const auto t0 = std::chrono::steady_clock::now();
    const StopCheckResult r = check.check(x, u, e, w, 0.0);
    ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return r;
  };
  for (int n = 0; n < 200; ++n) {
    Joints q = joints(n % 2 ? "carry" : "vertical_carry");
    for (int j = 0; j < 6; ++j) q(j) += uniform(-0.2, 0.2);
    const State x = state(0.0, 0.0, uniform(-M_PI, M_PI), q);
    std::vector<wb::Box> boxes;
    for (int b = 0; b < boxes_per_case; ++b)
      boxes.push_back(wb::Box{"box" + std::to_string(b), Vector3d(uniform(-2.5, 2.5), uniform(-2.5, 2.5), uniform(0.1, 2.0)),
                               Vector3d(uniform(0.05, 0.6), uniform(0.05, 0.6), uniform(0.05, 0.6)), uniform(-M_PI, M_PI)});
    const auto now = collision.nearest_each(x, world_of(boxes).at(0.0, 0.0));
    std::vector<wb::Box> kept;
    for (std::size_t b = 0; b < boxes.size(); ++b) {
      if (now[b].distance <= 0.0) continue;
      counts.inside_margin += now[b].distance < culled.margin_m;
      kept.push_back(boxes[b]);
    }
    World world = world_of(kept);
    for (int k = 1; k <= 2; ++k)
      world.update_track("track/" + std::to_string(k), Vector3d(uniform(-2.5, 2.5), uniform(-2.5, 2.5), 0.9), 0.0,
                         Vector3d(0.5, 0.5, 1.8), Vector3d(uniform(-1.0, 1.0), uniform(-1.0, 1.0), 0.0), 0.0);
    Control u, e = Control::Zero();
    u << uniform(-0.3, 0.6), std::copysign(uniform(turn_min, 0.8), uniform(-1.0, 1.0)), uniform(-0.5, 0.5),
      uniform(-0.5, 0.5), uniform(-0.5, 0.5), uniform(-0.5, 0.5), uniform(-0.5, 0.5), uniform(-0.5, 0.5);
    if (n % 3 == 1) e = u;
    if (n % 3 == 2) e << -0.5 * u(0), uniform(-0.8, 0.8), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0;
    const StopCheckResult a = timed(fast, x, u, e, world, counts.culled_ms), b = timed(reference, x, u, e, world, counts.every_ms);
    EXPECT_EQ(a.ok, b.ok) << n;
    EXPECT_EQ(a.incident, b.incident) << n;
    EXPECT_EQ(a.reason, b.reason) << n;
    EXPECT_EQ(a.link, b.link) << n;
    EXPECT_EQ(a.obstacle, b.obstacle) << n;
    // (the distance to rounding: bit-equal on aarch64, a few cases differ in the last digits on x86-64)
    EXPECT_NEAR(a.min_distance_m, b.min_distance_m, 1e-12) << n;
    EXPECT_EQ(a.stop_time_s, b.stop_time_s) << n;
    EXPECT_EQ(a.sweeps, b.sweeps) << n;
    EXPECT_EQ(a.room_sweeps, b.room_sweeps) << n;
    EXPECT_EQ(a.mover_compared, b.mover_compared) << n;
    EXPECT_EQ(a.mover_passed, b.mover_passed) << n;
    counts.refused += !b.ok;
    counts.clear += b.ok;
    counts.between += b.sweeps > 2;
    counts.incidents += b.incident;
  }
  std::printf("200 cases, %d boxes each: %d refused (%d incidents), %d clear, %d with stops between, %d boxes inside the "
              "margin; ms culled %.0f, every obstacle %.0f\n", boxes_per_case, counts.refused, counts.incidents, counts.clear,
              counts.between, counts.inside_margin, counts.culled_ms, counts.every_ms);
  return counts;
}
}  // namespace

TEST(StopCheck, TheCullLeavesEveryResultAsItIs)
{
  // The check's cost with perceived boxes: measuring an obstacle only where its distance can change the result gives
  // the check's result field for field as measuring every obstacle at every sample (StopCheckConfig::cull false). Two
  // sets of random cases (compare_cull). Among 60 boxes, many near: mutant caught, the threshold without the smallest
  // distance measured so far (a clear sweep's closest pair changes)
  const CullCounts dense = compare_cull(model(), 7, 60, 0.0);
  EXPECT_GT(dense.refused, 20);
  EXPECT_GT(dense.clear, 20);
  EXPECT_GT(dense.between, 20);
  EXPECT_GT(dense.inside_margin, 5);
  // With the MPC's four self links (the panel about 0.16 m from its own arm, measured at every sample) among 10 boxes,
  // turning fast: the between-sweeps trigger (about 0.27 m at 0.8 rad/s) then lies above the smallest distance
  // measured, so a box beyond it now that the sweep brings within it is measured by the trigger's part of the threshold
  // alone. Mutants caught: the threshold without the trigger; the turn stopped at once judged by its own (zero) turn,
  // not its full's. Not pinned: the threshold's retreat term (a box inside the margin must retreat by retreat_m); it
  // decides only where a lower bound falls within retreat_m (1 mm) above the margin, which no random case reaches
  CollisionConfig with_self;
  with_self.self_links = {"forearm_link", "shoulder_pan_link", "upper_arm_link", "wrist_1_link"};
  const CullCounts sparse = compare_cull(CollisionModel(primitives(), with_self), 11, 10, 0.5);
  EXPECT_GT(sparse.refused, 20);
  EXPECT_GT(sparse.clear, 20);
  EXPECT_GT(sparse.between, 20);
}

TEST(StopCheck, TheCullLeavesTheComparisonWithMoversAsItIs)
{
  // Against movers the result reads the movers' entry times and last distances, so a mover is measured at every sample.
  // A static box just outside the margin holds the cull's threshold low (a culled mover's lower bound would be noted as
  // its last value and its entry interpolated across the skipped span); three families: workers walking at the robot
  // from 0.3-1.2 m; the hold backing away from a worker 1-2 cm ahead while the command drives at it; a worker inside
  // the margin while the command turns. The check's result, the comparison's included, is the same as measuring
  // everything. A guard, not a mutant catcher: about 20,000 such comparisons found no case that culling movers flipped
  // (the robot's bounding volumes leave a mover near it unculled)
  std::mt19937 rng(21);
  const auto uniform = [&](double lo, double hi) { return std::uniform_real_distribution<double>(lo, hi)(rng); };
  StopCheckConfig culled = stop_check_config(config(), limits(), 0.02, 0.03), every = culled;
  every.cull = false;
  const CollisionModel collision = model();
  const StopCheck fast(collision, culled), reference(collision, every);
  int compared = 0, passed = 0, cases = 0;
  for (int n = 0; n < 1600 && cases < 600; ++n) {
    const State x = state(0.0, 0.0, uniform(-M_PI, M_PI), joints(n % 2 ? "carry" : "vertical_carry"));
    // a box beside the robot, just outside the margin
    const double a = uniform(-M_PI, M_PI);
    wb::Box near{"near", Vector3d(std::cos(a), std::sin(a), 0.0) * (front() + 0.15), Vector3d(0.2, 0.2, 1.0),
                  uniform(-M_PI, M_PI)};
    const double d = collision.nearest_each(x, world_of({near}).at(0.0, 0.0))[0].distance;
    if (!(d > culled.margin_m) || d > 0.1) continue;
    ++cases;
    World world = world_of({near});
    Control u, e = Control::Zero();
    u << uniform(-0.3, 0.6), uniform(-0.8, 0.8), uniform(-0.5, 0.5), uniform(-0.5, 0.5), uniform(-0.5, 0.5),
      uniform(-0.5, 0.5), uniform(-0.5, 0.5), uniform(-0.5, 0.5);
    if (n % 4 >= 2) {
      // the hold backing away from a worker ahead who walks on after it: 1-2 cm ahead with the command driving at it,
      // or inside the margin with the command turning
      const bool inside = n % 4 == 3;
      const double gap = inside ? uniform(0.001, 0.009) : uniform(0.0105, 0.02), v = uniform(0.0, 0.6);
      const double side = uniform(-0.3, 0.3), c = std::cos(x(2)), sn = std::sin(x(2)), along = front() + gap + 0.25;
      world.update_track("track/1", Vector3d(along * c - side * sn, along * sn + side * c, 0.9), 0.0, Vector3d(0.5, 0.5, 1.8),
                         Vector3d(-v * c, -v * sn, 0.0), 0.0);
      e << -uniform(0.05, 0.5), 0.0, uniform(-0.6, 0.6), uniform(-0.6, 0.6), uniform(-0.6, 0.6), uniform(-0.6, 0.6),
        uniform(-0.6, 0.6), uniform(-0.6, 0.6);
      u(0) = inside ? uniform(-0.1, 0.2) : uniform(0.0, 0.3);
      u(1) = inside ? std::copysign(uniform(0.3, 0.8), uniform(-1.0, 1.0)) : 0.0;
    } else {
      for (int k = 1; k <= 2; ++k) {
        const double b = uniform(-M_PI, M_PI), r = uniform(0.3, 1.2) + front(), v = uniform(0.4, 1.5);
        const Vector3d at(r * std::cos(b), r * std::sin(b), 0.9);
        world.update_track("track/" + std::to_string(k), at, 0.0, Vector3d(0.5, 0.5, 1.8),
                           Vector3d(-v * std::cos(b + uniform(-0.4, 0.4)), -v * std::sin(b + uniform(-0.4, 0.4)), 0.0), 0.0);
      }
      if (n % 4 == 1) e = u;
    }
    const StopCheckResult r1 = fast.check(x, u, e, world, 0.0), r2 = reference.check(x, u, e, world, 0.0);
    EXPECT_EQ(r1.ok, r2.ok) << n;
    EXPECT_EQ(r1.reason, r2.reason) << n;
    EXPECT_EQ(r1.obstacle, r2.obstacle) << n;
    EXPECT_EQ(r1.min_distance_m, r2.min_distance_m) << n;
    EXPECT_EQ(r1.mover_compared, r2.mover_compared) << n;
    EXPECT_EQ(r1.mover_passed, r2.mover_passed) << n;
    compared += r2.mover_compared;
    passed += r2.mover_passed;
  }
  std::printf("%d cases beside a box with workers walking at the robot: %d compared with the hold, %d passed\n", cases,
              compared, passed);
  EXPECT_GT(compared, 20);
  EXPECT_GT(passed, 5);
}
