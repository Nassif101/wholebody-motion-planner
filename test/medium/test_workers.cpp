// Who is a worker. The worker view built from the planners' world: scenario movers and perceived tracks, then the
// workers perception found standing; never a moved box.
#include <gtest/gtest.h>

#include "wholebody/medium/workers.hpp"

namespace medium = wholebody::medium;
namespace mpc = wholebody::mpc;
using Eigen::Vector2d;
using Eigen::Vector3d;


TEST(Workers, MovedBoxesAreNotWorkers)
{
  // A box moved at run time (World::update_box) gets no worker's clearance and no wait; the medium
  // planner's own reserved boxes (with_extra_movers) are no workers either. Mutant: every mover is a worker
  mpc::World world;
  world.update_box("crate", Vector3d(4.0, 0.0, 0.5), 0.3, Vector3d(1.0, 1.0, 1.0), 5.0);
  world.update_box("person_sized", Vector3d(6.0, 0.0, 0.9), 0.0, Vector3d(0.5, 0.5, 1.8), 5.0);
  EXPECT_TRUE(medium::workers_of(world, 5.0).empty());
  mpc::ObstacleBox reserved{"reserve/w/stop", Eigen::Isometry3d::Identity(), Vector3d(1.2, 1.2, 1.8)};
  EXPECT_TRUE(medium::workers_of(world.with_extra_movers({reserved}, 5.0), 5.0).empty());
}

TEST(Workers, MoversAndTracksAreWorkers)
{
  mpc::World world;
  world.update_mover("worker", Vector2d(3.0, 1.0), Vector3d(0.5, 0.6, 1.8), 4.9);
  world.update_mover("worker", Vector2d(3.0, 0.92), Vector3d(0.5, 0.6, 1.8), 5.0);
  world.update_track("track/2", Vector3d(7.0, -1.0, 0.9), 0.0, Vector3d(0.6, 0.5, 1.7), Vector3d(0.5, 0.0, 0.0), 5.0);
  world.update_box("crate", Vector3d(4.0, 0.0, 0.5), 0.0, Vector3d(1.0, 1.0, 1.0), 5.0);
  const auto workers = medium::workers_of(world, 5.0);
  ASSERT_EQ(workers.size(), 2u);  // by name: track/2, worker
  EXPECT_EQ(workers[0].name, "track/2");
  EXPECT_LT((workers[0].center - Vector2d(7.0, -1.0)).norm(), 1e-12);
  EXPECT_LT((workers[0].half - Vector2d(0.3, 0.25)).norm(), 1e-12);
  EXPECT_LT((workers[0].velocity - Vector2d(0.5, 0.0)).norm(), 1e-12);
  EXPECT_DOUBLE_EQ(workers[0].height, 1.7);
  EXPECT_FALSE(workers[0].detected_standing);
  EXPECT_EQ(workers[1].name, "worker");
  EXPECT_LT((workers[1].center - Vector2d(3.0, 0.92)).norm(), 1e-12);
  EXPECT_LT((workers[1].half - Vector2d(0.25, 0.3)).norm(), 1e-12);
  EXPECT_NEAR(workers[1].velocity.y(), -0.8, 1e-9);
  EXPECT_DOUBLE_EQ(workers[1].height, 1.8);
  // a stale mover is no worker any more
  EXPECT_TRUE(medium::workers_of(world, 5.0 + mpc::kMoverStaleS + 0.1).empty());
}

TEST(Workers, WorkersOfIncludesStandingDetections)
{
  // A worker-sized detection that stood still is a worker (velocity zero,
  // detected_standing), listed after the movers and tracks
  mpc::World world;
  world.update_track("track/2", Vector3d(7.0, -1.0, 0.9), 0.0, Vector3d(0.5, 0.5, 1.8), Vector3d(0.5, 0.0, 0.0), 5.0);
  world.set_standing_workers({mpc::StandingWorker{"stood/1", Vector3d(3.2, 0.4, 0.9), Vector3d(0.5, 0.5, 1.8), 2.1}});
  const auto workers = medium::workers_of(world, 5.0);
  ASSERT_EQ(workers.size(), 2u);
  EXPECT_EQ(workers[0].name, "track/2");
  EXPECT_EQ(workers[1].name, "stood/1");
  EXPECT_TRUE(workers[1].detected_standing);
  EXPECT_LT((workers[1].center - Vector2d(3.2, 0.4)).norm(), 1e-12);
  EXPECT_LT((workers[1].half - Vector2d(0.25, 0.25)).norm(), 1e-12);
  EXPECT_EQ(workers[1].velocity, Vector2d::Zero());
  EXPECT_DOUBLE_EQ(workers[1].height, 1.8);
  // standing workers do not go stale with the movers' clock: perception withdraws them itself
  const auto later = medium::workers_of(world, 5.0 + mpc::kMoverStaleS + 0.1);
  ASSERT_EQ(later.size(), 1u);
  EXPECT_EQ(later[0].name, "stood/1");
}

// What the medium planner keeps clear for each worker. A walking worker: the strip it sweeps if it walks
// on (reserve_ahead_s), its box where it is (it stops), the strip behind it (it turns back, reserve_back_s); a standing
// worker: its box. Each grown by clearance_m less the medium planner's arm margin, so the arm and panel plan at
// clearance_m.
namespace
{
const mpc::ObstacleBox * box_named(const std::vector<mpc::ObstacleBox> & boxes, const std::string & name)
{
  for (const auto & b : boxes)
    if (b.name == name) return &b;
  return nullptr;
}
}  // namespace

TEST(Workers, ReservationsCoverTheThreeOutcomes)
{
  const medium::Worker w{"w", Vector2d(5.0, 1.5), Vector2d(0.25, 0.25), Vector2d(0.0, -1.0), 1.8, false};
  const auto boxes = medium::reservations({w}, {}, medium::WorkerConfig{}, 0.05);
  ASSERT_EQ(boxes.size(), 3u);
  const double g = 0.25 + 0.35;  // half the worker's box and the growth (0.4 - 0.05)
  const auto ahead = box_named(boxes, "reserve/w/ahead"), stop = box_named(boxes, "reserve/w/stop"), back = box_named(boxes, "reserve/w/back");
  ASSERT_TRUE(ahead && stop && back);
  const mpc::Bounds a = mpc::bounds_of(*ahead), s = mpc::bounds_of(*stop), b = mpc::bounds_of(*back);
  EXPECT_NEAR(a.lo.x(), 5.0 - g, 1e-9);  // 3 s at 1 m/s: y 1.5 -> -1.5
  EXPECT_NEAR(a.hi.x(), 5.0 + g, 1e-9);
  EXPECT_NEAR(a.lo.y(), -1.5 - g, 1e-9);
  EXPECT_NEAR(a.hi.y(), 1.5 + g, 1e-9);
  EXPECT_NEAR(s.lo.x(), 5.0 - g, 1e-9);
  EXPECT_NEAR(s.hi.y(), 1.5 + g, 1e-9);
  EXPECT_NEAR(s.lo.y(), 1.5 - g, 1e-9);
  EXPECT_NEAR(b.lo.y(), 1.5 - g, 1e-9);  // 1 s back: y 1.5 -> 2.5
  EXPECT_NEAR(b.hi.y(), 2.5 + g, 1e-9);
  EXPECT_NEAR(b.lo.x(), 5.0 - g, 1e-9);
  for (const auto * box : {ahead, stop, back}) {  // the worker's height, standing on the ground
    EXPECT_NEAR(mpc::bounds_of(*box).lo.z(), 0.0, 1e-9);
    EXPECT_NEAR(mpc::bounds_of(*box).hi.z(), 1.8, 1e-9);
  }
  // walking across both axes: the strip follows the walk (no axis-aligned bound of a diagonal)
  const medium::Worker d{"d", Vector2d(0.0, 0.0), Vector2d(0.25, 0.25), Vector2d(0.6, 0.6), 1.8, false};
  const auto diagonal = medium::reservations({d}, {}, medium::WorkerConfig{}, 0.05);
  const auto strip = box_named(diagonal, "reserve/d/ahead");
  ASSERT_TRUE(strip);
  const Eigen::Vector3d far_corner = strip->pose.inverse() * Vector3d(2.2, -0.4, 0.9);  // 1.8 m off the walk's line
  EXPECT_GT(std::abs(far_corner.y()), 0.5 * strip->size.y());
  const Eigen::Vector3d on_line = strip->pose.inverse() * Vector3d(1.8, 1.8, 0.9);  // where it is after 3 s
  EXPECT_LT(std::abs(on_line.x()), 0.5 * strip->size.x());
  EXPECT_LT(std::abs(on_line.y()), 0.5 * strip->size.y());
}

TEST(Workers, StillWorkerGetsOnlyItsStopBox)
{
  const medium::Worker w{"w", Vector2d(5.0, 1.5), Vector2d(0.25, 0.3), Vector2d(0.0, -0.05), 1.7, false};
  const auto boxes = medium::reservations({w}, {"w"}, medium::WorkerConfig{}, 0.05);
  ASSERT_EQ(boxes.size(), 1u);
  EXPECT_EQ(boxes.front().name, "reserve/w/stop");
  const mpc::Bounds s = mpc::bounds_of(boxes.front());
  EXPECT_NEAR(s.lo.x(), 5.0 - 0.6, 1e-9);
  EXPECT_NEAR(s.hi.y(), 1.5 + 0.65, 1e-9);
  EXPECT_NEAR(s.hi.z(), 1.7, 1e-9);
  // a clearance equal to the medium planner's arm margin grows nothing; names are unique per worker
  medium::WorkerConfig tight;
  tight.clearance_m = 0.05;
  EXPECT_NEAR(mpc::bounds_of(medium::reservations({w}, {"w"}, tight, 0.05).front()).lo.x(), 4.75, 1e-9);
  const medium::Worker other{"v", Vector2d(9.0, 0.0), Vector2d(0.25, 0.25), Vector2d(0.8, 0.0), 1.8, false};
  EXPECT_EQ(medium::reservations({w, other}, {"w"}, medium::WorkerConfig{}, 0.05).size(), 4u);
}

TEST(Workers, SlowZoneOnlyForStillWorkers)
{
  // the slow pass: where the route band (band_half_m) comes within slow_pass_m of a standing worker's box
  const medium::Worker still{"s", Vector2d(5.0, 1.5), Vector2d(0.25, 0.25), Vector2d::Zero(), 1.8, false};
  const medium::Worker walking{"w", Vector2d(9.0, 0.0), Vector2d(0.25, 0.25), Vector2d(0.8, 0.0), 1.8, false};
  const auto zones = medium::slow_zones({still, walking}, {"s"}, medium::WorkerConfig{});
  ASSERT_EQ(zones.size(), 1u);
  EXPECT_LT((zones.front().center - Vector2d(5.0, 1.5)).norm(), 1e-12);
  EXPECT_LT((zones.front().half - Vector2d::Constant(0.25 + 1.0 + 0.385)).norm(), 1e-12);
  EXPECT_DOUBLE_EQ(zones.front().scale, 0.5);
  EXPECT_TRUE(medium::slow_zones({still, walking}, {}, medium::WorkerConfig{}).empty());
}

TEST(Workers, OverFootprintIsJudgedInTheBoxsOwnFrame)
{
  // What stands in a reserved box is the worker as the robot knows them. A
  // walking worker's strip is aligned with the walk, not with the world: 3.0 m long and 1.2 m wide, walking at 45 deg
  mpc::ObstacleBox strip{"reserve/w/ahead", Eigen::Isometry3d::Identity(), Vector3d(3.0, 1.2, 1.8)};
  strip.pose.translation() = Vector3d(2.0, 1.0, 0.9);
  strip.pose.linear() = Eigen::AngleAxisd(M_PI / 4.0, Vector3d::UnitZ()).toRotationMatrix();
  const auto at = [&](double along, double beside) -> Vector3d { return strip.pose * Vector3d(along, beside, 0.0); };
  EXPECT_TRUE(medium::over_footprint(strip, at(1.2, 0.0)));    // by the world's axes 0.85 m to the side: off a 1.2 m width
  EXPECT_FALSE(medium::over_footprint(strip, at(0.0, 0.8)));   // by the world's axes 0.57 m each way: on it
  EXPECT_TRUE(medium::over_footprint(strip, at(-1.49, 0.59)));
  EXPECT_FALSE(medium::over_footprint(strip, at(1.51, 0.0)));
  mpc::ObstacleBox box{"reserve/w/stop", Eigen::Isometry3d::Identity(), Vector3d(1.2, 1.2, 1.8)};
  box.pose.translation() = Vector3d(2.0, 1.0, 0.9);
  EXPECT_TRUE(medium::over_footprint(box, Vector3d(2.59, 0.41, 5.0)));  // the height does not count
  EXPECT_FALSE(medium::over_footprint(box, Vector3d(2.61, 1.0, 0.9)));
}
