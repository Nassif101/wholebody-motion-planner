#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "wholebody/mpc/world.hpp"

namespace wb = wholebody;
using namespace wholebody::mpc;
using Eigen::Vector2d;
using Eigen::Vector3d;

namespace
{
const ObstacleBox * find(const std::vector<ObstacleBox> & boxes, const std::string & name)
{
  for (const auto & box : boxes)
    if (box.name == name) return &box;
  return nullptr;
}

World world_with_one_static()
{
  World world;
  world.set_static({wb::Box{"post", Vector3d(1.0, 2.0, 1.2), Vector3d(0.4, 0.4, 2.4), 0.5}});
  return world;
}
}  // namespace

TEST(World, StaticBoxKeepsCentreSizeAndYaw)
{
  const auto boxes = world_with_one_static().at(1.0, 0.0);
  ASSERT_EQ(boxes.size(), 1u);
  EXPECT_LT((boxes[0].pose.translation() - Vector3d(1.0, 2.0, 1.2)).norm(), 1e-12);
  EXPECT_LT((boxes[0].pose.linear() - Eigen::AngleAxisd(0.5, Vector3d::UnitZ()).toRotationMatrix()).norm(), 1e-12);
  EXPECT_LT((boxes[0].size - Vector3d(0.4, 0.4, 2.4)).norm(), 1e-12);
}

TEST(World, StaticBoundsAreTheYawedBoxesBounds)
{
  // The 0.4 x 0.4 m post turned by 0.5 rad reaches 0.2 (|cos| + |sin|) from its centre in x and y.
  const World world = world_with_one_static();
  ASSERT_EQ(world.statics().size(), 1u);
  ASSERT_EQ(world.static_bounds().size(), 1u);
  const double reach = 0.2 * (std::cos(0.5) + std::sin(0.5));
  EXPECT_LT((world.static_bounds()[0].lo - Vector3d(1.0 - reach, 2.0 - reach, 0.0)).norm(), 1e-12);
  EXPECT_LT((world.static_bounds()[0].hi - Vector3d(1.0 + reach, 2.0 + reach, 2.4)).norm(), 1e-12);
}

TEST(World, AtIsTheStaticsThenTheMovers)
{
  World world = world_with_one_static();
  world.update_mover("worker", Vector2d(0.0, 0.0), Vector3d(0.5, 0.5, 1.8), 0.0);
  world.update_mover("worker", Vector2d(0.05, 0.0), Vector3d(0.5, 0.5, 1.8), 0.1);
  const auto all = world.at(1.0, 0.2);
  const auto movers = world.movers_at(1.0, 0.2);
  ASSERT_EQ(movers.size(), 1u);
  ASSERT_EQ(all.size(), 2u);
  EXPECT_EQ(all[0].name, world.statics()[0].name);
  EXPECT_EQ(all[1].name, movers[0].name);
  EXPECT_EQ(all[1].pose.translation(), movers[0].pose.translation());
  EXPECT_TRUE(world.movers_at(0.0, 2.0).empty());  // stale, as in at()
}

TEST(World, MoverPredictedAtConstantVelocity)
{
  World world = world_with_one_static();
  const Vector3d size(0.5, 0.5, 1.8);
  world.update_mover("worker", Vector2d(0.0, 0.0), size, 10.0);
  world.update_mover("worker", Vector2d(0.05, -0.02), size, 10.1);  // v = (0.5, -0.2)

  const auto boxes = world.at(1.0, 10.2);  // 1.1 s after the last sample
  ASSERT_EQ(boxes.size(), 2u);
  const ObstacleBox * worker = find(boxes, "worker");
  ASSERT_NE(worker, nullptr);
  EXPECT_LT((worker->pose.translation() - Vector3d(0.05 + 0.55, -0.02 - 0.22, 0.9)).norm(), 1e-9);
  EXPECT_LT((worker->pose.linear() - Eigen::Matrix3d::Identity()).norm(), 1e-12);
  EXPECT_LT((worker->size - size).norm(), 1e-12);

  // Prediction starts from the last sample, so at t_ahead = 0 and now = stamp it is the sample.
  EXPECT_LT((find(world.at(0.0, 10.1), "worker")->pose.translation() - Vector3d(0.05, -0.02, 0.9)).norm(), 1e-12);
}

TEST(World, AMoverIsFollowedAtMostTwoSecondsAhead)
{
  // the velocity is followed kMoverPredictS (2 s, the MPC's horizon) ahead of
  // now, then the mover is held; the medium planner's 8 s horizon carried a walking worker 8 m on. Mutant: the cap left
  // out
  World world;
  const Vector3d size(0.5, 0.5, 1.8);
  world.update_mover("worker", Vector2d(0.0, 0.0), size, 10.0);
  world.update_mover("worker", Vector2d(0.1, 0.0), size, 10.1);  // 1 m/s along x, sampled 0.2 s before now
  const auto at = [&](double t_ahead) { return find(world.at(t_ahead, 10.3), "worker")->pose.translation().x(); };
  EXPECT_NEAR(at(1.0), 0.1 + 1.2, 1e-9);
  EXPECT_NEAR(at(kMoverPredictS), 0.1 + 0.2 + kMoverPredictS, 1e-9);
  EXPECT_NEAR(at(8.0), 0.1 + 0.2 + kMoverPredictS, 1e-9) << "held from 2 s ahead of now on";
  EXPECT_DOUBLE_EQ(kMoverPredictS, 2.0);
}

TEST(World, FirstSampleHasZeroVelocity)
{
  World world;
  world.update_mover("worker", Vector2d(3.0, 4.0), Vector3d(0.5, 0.5, 1.8), 1.0);
  EXPECT_LT((world.at(2.0, 1.5).at(0).pose.translation().head<2>() - Vector2d(3.0, 4.0)).norm(), 1e-12);
}

TEST(World, MoverJumpResetsVelocity)
{
  World world;
  const Vector3d size(0.5, 0.5, 1.8);
  world.update_mover("worker", Vector2d(0.0, 0.0), size, 0.0);
  world.update_mover("worker", Vector2d(0.05, 0.0), size, 0.1);
  world.update_mover("worker", Vector2d(2.0, 0.0), size, 0.2);  // teleport: 1.95 m in 0.1 s
  EXPECT_LT((world.at(1.0, 0.2).at(0).pose.translation().head<2>() - Vector2d(2.0, 0.0)).norm(), 1e-12);

  // The next regular sample estimates the velocity again from the last two positions.
  world.update_mover("worker", Vector2d(2.05, 0.0), size, 0.3);
  EXPECT_LT((world.at(1.0, 0.3).at(0).pose.translation().head<2>() - Vector2d(2.55, 0.0)).norm(), 1e-9);
}

TEST(World, StaleMoverDropped)
{
  World world = world_with_one_static();
  world.update_mover("worker", Vector2d(0.0, 0.0), Vector3d(0.5, 0.5, 1.8), 5.0);
  EXPECT_NE(find(world.at(0.0, 5.9), "worker"), nullptr);
  const auto later = world.at(0.0, 6.1);
  EXPECT_EQ(find(later, "worker"), nullptr);
  EXPECT_NE(find(later, "post"), nullptr);  // known boxes never go stale

  // A fresh sample brings it back without a velocity from the stale one.
  world.update_mover("worker", Vector2d(0.3, 0.0), Vector3d(0.5, 0.5, 1.8), 7.0);
  EXPECT_LT((find(world.at(1.0, 7.0), "worker")->pose.translation().head<2>() - Vector2d(0.3, 0.0)).norm(), 1e-12);
}

TEST(World, SampleWithoutTimeProgressKeepsVelocity)
{
  World world;
  const Vector3d size(0.5, 0.5, 1.8);
  world.update_mover("worker", Vector2d(0.0, 0.0), size, 0.0);
  world.update_mover("worker", Vector2d(0.1, 0.0), size, 0.1);  // v = (1, 0)
  world.update_mover("worker", Vector2d(0.1, 0.0), size, 0.1);  // repeated sample
  EXPECT_LT((world.at(1.0, 0.1).at(0).pose.translation().head<2>() - Vector2d(1.1, 0.0)).norm(), 1e-9);
}

// ---- boxes with a full pose (they may float at panel height) ----

TEST(World, FloatingBoxKeepsItsHeightAndYawAndIsPredictedIn3d)
{
  World world;
  const Vector3d size(0.4, 0.3, 0.2);
  world.update_box("crate", Vector3d(1.0, 2.0, 1.3), 0.4, size, 10.0);
  world.update_box("crate", Vector3d(1.05, 2.0, 1.28), 0.4, size, 10.1);  // v = (0.5, 0, -0.2)

  const ObstacleBox * crate = find(world.at(1.0, 10.1), "crate");
  ASSERT_NE(crate, nullptr);
  EXPECT_LT((crate->pose.translation() - Vector3d(1.55, 2.0, 1.08)).norm(), 1e-9);
  const Eigen::Matrix3d yaw = Eigen::AngleAxisd(0.4, Vector3d::UnitZ()).toRotationMatrix();
  EXPECT_LT((crate->pose.linear() - yaw).norm(), 1e-12);
  EXPECT_LT((crate->size - size).norm(), 1e-12);
}

TEST(World, FloatingBoxJumpResetsVelocityAndStaleBoxIsDropped)
{
  World world;
  const Vector3d size(0.4, 0.4, 0.4);
  world.update_box("crate", Vector3d(0.0, 0.0, 1.0), 0.0, size, 0.0);
  world.update_box("crate", Vector3d(0.0, 0.0, 2.5), 0.0, size, 0.1);  // moved 1.5 m up in 0.1 s
  EXPECT_LT((world.at(1.0, 0.1).at(0).pose.translation() - Vector3d(0.0, 0.0, 2.5)).norm(), 1e-12);
  EXPECT_TRUE(world.at(0.0, 1.2).empty());
}

TEST(World, MoversStillStandOnTheGround)
{
  // update_mover is a box on z = 0 without yaw: unchanged by the full-pose boxes.
  World world;
  world.update_mover("worker", Vector2d(1.0, 2.0), Vector3d(0.5, 0.5, 1.8), 0.0);
  const ObstacleBox & worker = world.at(0.0, 0.0).at(0);
  EXPECT_LT((worker.pose.translation() - Vector3d(1.0, 2.0, 0.9)).norm(), 1e-12);
  EXPECT_LT((worker.pose.linear() - Eigen::Matrix3d::Identity()).norm(), 1e-12);
}

TEST(FullPoseBox, AnUprightBoxKeepsItsYaw)
{
  const Eigen::Quaterniond q(Eigen::AngleAxisd(0.7, Vector3d::UnitZ()));
  const YawedBox box = yawed_box(Vector3d(1.0, 2.0, 1.2), q, Vector3d(0.4, 0.3, 0.2));
  EXPECT_NEAR(box.yaw, 0.7, 1e-12);
  EXPECT_LT((box.size - Vector3d(0.4, 0.3, 0.2)).norm(), 1e-12);
  EXPECT_LT((box.center - Vector3d(1.0, 2.0, 1.2)).norm(), 1e-12);
}

TEST(FullPoseBox, ATiltedBoxBecomesItsAxisAlignedBounds)
{
  // Tipped 90 degrees about x: the 0.2 m height lies along y, the 0.3 m depth along z.
  const Eigen::Quaterniond q(Eigen::AngleAxisd(M_PI / 2, Vector3d::UnitX()));
  const YawedBox box = yawed_box(Vector3d(0.0, 0.0, 1.0), q, Vector3d(0.4, 0.3, 0.2));
  EXPECT_DOUBLE_EQ(box.yaw, 0.0);
  EXPECT_LT((box.size - Vector3d(0.4, 0.2, 0.3)).norm(), 1e-9);
  // Tipped 45 degrees: the bounds contain the box (larger than any face).
  const YawedBox diagonal = yawed_box(Vector3d::Zero(), Eigen::Quaterniond(Eigen::AngleAxisd(M_PI / 4, Vector3d::UnitX())),
                                      Vector3d(0.4, 0.3, 0.2));
  EXPECT_NEAR(diagonal.size.y(), (0.3 + 0.2) / std::sqrt(2.0), 1e-9);
}

// The perceived boxes (a second static set after the known boxes) and the tracks (movers that
// carry their own velocity).
namespace
{
ObstacleBox aabb(const std::string & name, const Vector3d & lo, const Vector3d & hi)
{
  Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
  pose.translation() = (lo + hi) / 2.0;
  return {name, pose, hi - lo};
}
}  // namespace

TEST(World, PerceivedBoxesFollowTheKnownOnes)
{
  World world = world_with_one_static();
  world.set_perceived({aabb("perceived/1", Vector3d(3.0, 0.0, 0.0), Vector3d(3.5, 0.2, 1.0)),
                       aabb("perceived/2", Vector3d(5.0, 1.0, 1.2), Vector3d(5.1, 1.1, 1.3))});
  const auto & statics = world.statics();
  ASSERT_EQ(statics.size(), 3u);
  EXPECT_EQ(statics[0].name, "post");
  EXPECT_EQ(statics[1].name, "perceived/1");
  EXPECT_EQ(statics[2].name, "perceived/2");
  ASSERT_EQ(world.static_bounds().size(), 3u);  // index for index
  EXPECT_LT((world.static_bounds()[1].lo - Vector3d(3.0, 0.0, 0.0)).norm(), 1e-12);
  EXPECT_LT((world.static_bounds()[1].hi - Vector3d(3.5, 0.2, 1.0)).norm(), 1e-12);
  EXPECT_LT((world.static_bounds()[2].hi - Vector3d(5.1, 1.1, 1.3)).norm(), 1e-12);
  EXPECT_EQ(world.at(0.5, 0.0).size(), 3u);

  world.set_perceived({aabb("perceived/3", Vector3d(0.0, 0.0, 0.0), Vector3d(0.1, 0.1, 0.1))});  // replaces the set
  ASSERT_EQ(world.statics().size(), 2u);
  EXPECT_EQ(world.statics()[1].name, "perceived/3");
  EXPECT_EQ(world.static_bounds().size(), 2u);
}

TEST(World, SetStaticKeepsThePerceived)
{
  World world;
  world.set_perceived({aabb("perceived/1", Vector3d(3.0, 0.0, 0.0), Vector3d(3.5, 0.2, 1.0))});
  world.set_static({wb::Box{"a", Vector3d(1.0, 2.0, 1.2), Vector3d(0.4, 0.4, 2.4), 0.0},
                    wb::Box{"b", Vector3d(2.0, 2.0, 1.2), Vector3d(0.4, 0.4, 2.4), 0.0}});
  ASSERT_EQ(world.statics().size(), 3u);
  EXPECT_EQ(world.statics()[0].name, "a");
  EXPECT_EQ(world.statics()[1].name, "b");
  EXPECT_EQ(world.statics()[2].name, "perceived/1");
  EXPECT_EQ(world.static_bounds().size(), 3u);
  EXPECT_LT((world.static_bounds()[2].lo - Vector3d(3.0, 0.0, 0.0)).norm(), 1e-12);
}

TEST(World, EmptyPerceivedLeavesAtUnchanged)
{
  World plain = world_with_one_static(), with_empty = world_with_one_static();
  plain.update_mover("worker", Vector2d(0.0, 0.0), Vector3d(0.5, 0.5, 1.8), 0.0);
  with_empty.update_mover("worker", Vector2d(0.0, 0.0), Vector3d(0.5, 0.5, 1.8), 0.0);
  with_empty.set_perceived({});
  for (double t : {0.0, 0.3, 0.9}) {
    const auto a = plain.at(t, 0.1), b = with_empty.at(t, 0.1);
    ASSERT_EQ(a.size(), b.size());
    for (size_t i = 0; i < a.size(); ++i) {
      EXPECT_EQ(a[i].name, b[i].name);
      EXPECT_EQ((a[i].pose.matrix() - b[i].pose.matrix()).norm(), 0.0);
      EXPECT_EQ((a[i].size - b[i].size).norm(), 0.0);
    }
  }
  EXPECT_EQ(plain.statics().size(), with_empty.statics().size());
}

TEST(World, TrackUsesItsOwnVelocity)
{
  World world;
  const Vector3d size(0.5, 0.5, 1.8), velocity(0.8, 0.0, 0.0);
  // two samples 0.1 s apart at the SAME position: a differenced velocity would be zero
  world.update_track("track/1", Vector3d(1.0, 2.0, 0.9), 0.0, size, velocity, 10.0);
  world.update_track("track/1", Vector3d(1.0, 2.0, 0.9), 0.0, size, velocity, 10.1);
  const auto movers = world.movers_at(1.0, 10.1);
  ASSERT_EQ(movers.size(), 1u);
  EXPECT_EQ(movers[0].name, "track/1");
  EXPECT_NEAR(movers[0].pose.translation().x(), 1.8, 1e-12);  // 0.8 m/s over 1 s
  EXPECT_NEAR(movers[0].pose.translation().y(), 2.0, 1e-12);
  // the first sample already carries it
  World first;
  first.update_track("track/2", Vector3d(0.0, 0.0, 0.9), 0.0, size, velocity, 5.0);
  EXPECT_NEAR(first.movers_at(0.5, 5.0)[0].pose.translation().x(), 0.4, 1e-12);
}

TEST(World, RemovedMoverIsGone)
{
  World world;
  world.update_track("track/1", Vector3d(1.0, 2.0, 0.9), 0.0, Vector3d(0.5, 0.5, 1.8), Vector3d::Zero(), 1.0);
  world.update_mover("worker", Vector2d(0.0, 0.0), Vector3d(0.5, 0.5, 1.8), 1.0);
  world.remove_mover("track/1");
  const auto movers = world.movers_at(0.0, 1.0);
  ASSERT_EQ(movers.size(), 1u);
  EXPECT_EQ(movers[0].name, "worker");
  world.remove_mover("no such mover");  // not an error
}

TEST(World, ATrackSampleForgetsStaleMovers)
{
  // as a mover sample does: an entry whose last sample is more than kMoverStaleS behind is dropped
  World world;
  world.update_mover("worker", Vector2d(0.0, 0.0), Vector3d(0.5, 0.5, 1.8), 1.0);
  world.update_track("track/1", Vector3d(1.0, 2.0, 0.9), 0.0, Vector3d(0.5, 0.5, 1.8), Vector3d::Zero(), 1.0);
  world.update_track("track/1", Vector3d(1.0, 2.0, 0.9), 0.0, Vector3d(0.5, 0.5, 1.8), Vector3d::Zero(), 2.5);
  // asked at the stale mover's own time it would still be listed if it had not been forgotten
  const auto movers = world.movers_at(0.0, 1.5);
  ASSERT_EQ(movers.size(), 1u);
  EXPECT_EQ(movers[0].name, "track/1");
}

// Who is a worker. The world says what each mover is (a scenario mover, a perceived track, a box a
// user placed) and how fast it moves; standing workers are annotations, never obstacles.
TEST(World, MoverStatesCarryKindAndVelocity)
{
  World world;
  world.update_mover("worker", Vector2d(3.0, 0.0), Vector3d(0.5, 0.5, 1.8), 10.0);
  world.update_mover("worker", Vector2d(3.0, -0.08), Vector3d(0.5, 0.5, 1.8), 10.1);
  world.update_track("track_1", Vector3d(5.0, 1.0, 0.9), 0.0, Vector3d(0.5, 0.5, 1.8), Vector3d(0.0, 0.6, 0.0), 10.1);
  world.update_box("crate", Vector3d(8.0, 0.0, 0.5), 0.0, Vector3d(1.0, 1.0, 1.0), 10.1);
  const auto states = world.mover_states(10.1);
  ASSERT_EQ(states.size(), 3u);  // by name: crate, track_1, worker
  EXPECT_EQ(states[0].name, "crate");
  EXPECT_EQ(states[0].kind, MoverState::Kind::Box);
  EXPECT_EQ(states[1].name, "track_1");
  EXPECT_EQ(states[1].kind, MoverState::Kind::Track);
  EXPECT_LT((states[1].velocity - Vector3d(0.0, 0.6, 0.0)).norm(), 1e-12);  // the tracker's own
  EXPECT_EQ(states[2].name, "worker");
  EXPECT_EQ(states[2].kind, MoverState::Kind::Mover);
  EXPECT_NEAR(states[2].velocity.y(), -0.8, 1e-9);
  EXPECT_LT((states[2].center - Vector3d(3.0, -0.08, 0.9)).norm(), 1e-12);
  EXPECT_LT((states[2].size - Vector3d(0.5, 0.5, 1.8)).norm(), 1e-12);
  EXPECT_DOUBLE_EQ(states[2].stamp, 10.1);
  // between samples: the centre where the mover is now. Mutant: the last sample's centre
  const auto between = world.mover_states(10.15);
  ASSERT_EQ(between.size(), 3u);
  EXPECT_LT((between[2].center - Vector3d(3.0, -0.12, 0.9)).norm(), 1e-9);
  EXPECT_LT((between[1].center - Vector3d(5.0, 1.03, 0.9)).norm(), 1e-9);
  // a stale one is left out, as in movers_at
  world.update_mover("worker", Vector2d(3.0, -0.16), Vector3d(0.5, 0.5, 1.8), 10.2);
  const auto later = world.mover_states(10.2 + kMoverStaleS - 0.05);
  ASSERT_EQ(later.size(), 1u);
  EXPECT_EQ(later[0].name, "worker");
  EXPECT_TRUE(world.mover_states(10.2 + kMoverStaleS + 0.05).empty());
}

TEST(World, StandingWorkersAreNoObstacles)
{
  World world = world_with_one_static();
  world.update_mover("worker", Vector2d(3.0, 0.0), Vector3d(0.5, 0.5, 1.8), 1.0);
  const auto before = world.at(0.5, 1.0);
  world.set_standing_workers({StandingWorker{"stood_1", Vector3d(6.0, 0.0, 0.9), Vector3d(0.5, 0.5, 1.8), 0.4}});
  ASSERT_EQ(world.standing_workers().size(), 1u);
  EXPECT_EQ(world.standing_workers().front().name, "stood_1");
  EXPECT_DOUBLE_EQ(world.standing_workers().front().since, 0.4);
  const auto after = world.at(0.5, 1.0);
  ASSERT_EQ(after.size(), before.size());
  for (std::size_t i = 0; i < before.size(); ++i) {
    EXPECT_EQ(after[i].name, before[i].name);
    EXPECT_TRUE(after[i].pose.isApprox(before[i].pose));
  }
  EXPECT_EQ(world.statics().size(), 1u);
  EXPECT_EQ(world.mover_states(1.0).size(), 1u);
  world.set_standing_workers({});
  EXPECT_TRUE(world.standing_workers().empty());
}

TEST(World, ExtraMoversOnlyInTheCopy)
{
  World world = world_with_one_static();
  world.update_mover("worker", Vector2d(3.0, 0.0), Vector3d(0.5, 0.5, 1.8), 1.0);
  ObstacleBox reserved{"reserve/worker/ahead", Eigen::Isometry3d::Identity(), Vector3d(1.2, 3.0, 1.8)};
  reserved.pose.translation() = Vector3d(3.0, -1.5, 0.9);
  const World planning = world.with_extra_movers({reserved}, 1.0);
  EXPECT_EQ(world.movers_at(0.0, 1.0).size(), 1u);  // the original is untouched
  const auto movers = planning.movers_at(1.5, 1.0);
  ASSERT_EQ(movers.size(), 2u);
  const ObstacleBox * box = find(movers, "reserve/worker/ahead");
  ASSERT_NE(box, nullptr);
  EXPECT_LT((box->pose.translation() - Vector3d(3.0, -1.5, 0.9)).norm(), 1e-12);  // zero velocity: where it was put
  EXPECT_LT((box->size - Vector3d(1.2, 3.0, 1.8)).norm(), 1e-12);
  EXPECT_EQ(planning.statics().size(), 1u);
  // an extra box is a Box kind: never a worker
  const auto states = planning.mover_states(1.0);
  const auto extra = std::find_if(states.begin(), states.end(), [](const MoverState & s) { return s.name == "reserve/worker/ahead"; });
  ASSERT_NE(extra, states.end());
  EXPECT_EQ(extra->kind, MoverState::Kind::Box);
}

// A known box may be tilted; the world keeps its whole rotation.
TEST(World, ATiltedStaticBoxKeepsItsRotation)
{
  const wb::Box beam{"beam", Vector3d(0, 0, 1), Vector3d(2, 0.2, 0.2), 0.0, 0.0, 0.3};
  World world;
  world.set_static({beam, wb::Box{"post", Vector3d(1.0, 2.0, 1.2), Vector3d(0.4, 0.4, 2.4), 0.5}});
  ASSERT_EQ(world.statics().size(), 2u);
  EXPECT_EQ(world.statics()[0].pose.linear(), wb::rotation(beam));
  const Bounds & bounds = world.static_bounds()[0];
  EXPECT_LT((bounds.lo - (beam.center - wb::half_extent(beam))).norm(), 1e-12);
  EXPECT_LT((bounds.hi - (beam.center + wb::half_extent(beam))).norm(), 1e-12);
  EXPECT_NEAR(bounds.lo.z(), 1.0 - 0.39105, 1e-5);
  // an upright box beside it: its rotation bit for bit as before
  EXPECT_EQ(world.statics()[1].pose.linear(), Eigen::AngleAxisd(0.5, Vector3d::UnitZ()).toRotationMatrix());
}
