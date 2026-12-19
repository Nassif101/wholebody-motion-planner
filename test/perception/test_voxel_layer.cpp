// The persistent voxel layer.
#include <gtest/gtest.h>

#include <chrono>
#include <thread>

#include "wholebody/perception/voxel_layer.hpp"

namespace mp = wholebody::perception;
using Eigen::Vector3d;
using Eigen::Vector3i;

namespace
{
const Vector3d kSensor(0.0, 0.0, 1.0);

mp::ScanPoints scan(const std::vector<Vector3d> & points, double t, const Vector3d & origin = kSensor)
{
  mp::ScanPoints s;
  for (const auto & p : points) {
    s.points.push_back(p);
    s.origins.push_back(origin);
    s.t.push_back(t);
    s.batch.push_back(0);
  }
  return s;
}

// Scans every 0.1 s from t0 to t1 (inclusive, to a tolerance) hitting `hits` (the same points clear their rays).
void hit(mp::VoxelLayer & layer, const std::vector<Vector3d> & hits, double t0, double t1, const Vector3d & origin = kSensor)
{
  for (int k = 0; t0 + 0.1 * k <= t1 + 1e-9; ++k) {
    const double t = t0 + 0.1 * k;
    layer.integrate(scan(hits, t, origin), scan(hits, t, origin), t);
  }
}

bool is_occupied(const mp::VoxelLayer & layer, const Vector3d & p)
{
  return layer.state(layer.voxel_of(p)) == mp::VoxelState::Occupied;
}

const Vector3d kA(3.02, 0.02, 1.02), kB(3.02, 2.02, 1.02);
}  // namespace

TEST(VoxelLayer, VoxelIndexIsTheFloorOfThePointOverThePitch)
{
  const mp::VoxelLayer layer{mp::PerceptionConfig{}};
  EXPECT_EQ(layer.voxel_of(Vector3d(0.12, -0.01, 1.0)), Vector3i(2, -1, 20));
  EXPECT_EQ(layer.state(Vector3i(2, -1, 20)), mp::VoxelState::Unobserved);
}

TEST(VoxelLayer, ConfirmsAfterConfirmS)
{
  mp::VoxelLayer layer{mp::PerceptionConfig{}};
  hit(layer, {kA}, 0.0, 1.9);
  EXPECT_EQ(layer.state(layer.voxel_of(kA)), mp::VoxelState::Candidate);
  EXPECT_TRUE(layer.occupied().empty());
  const auto revision = layer.revision();
  hit(layer, {kA}, 2.0, 2.0);
  EXPECT_TRUE(is_occupied(layer, kA));
  ASSERT_EQ(layer.occupied().size(), 1u);
  EXPECT_EQ(layer.occupied()[0], layer.voxel_of(kA));
  EXPECT_GT(layer.revision(), revision);
}

TEST(VoxelLayer, ConfirmationNeedsEnoughHits)
{
  // range noise is unbounded: a rare far-out return on a known wall can recur in one voxel within gap_s; a voxel is
  // confirmed only when confirm_hits scans hit it within the streak (5 by default)
  mp::VoxelLayer sparse{mp::PerceptionConfig{}}, dense{mp::PerceptionConfig{}};
  for (double t : {0.0, 1.0, 2.0, 3.0}) sparse.integrate(scan({kA}, t), scan({kA}, t), t);  // 4 hits over 3 s
  EXPECT_FALSE(is_occupied(sparse, kA));
  sparse.integrate(scan({kA}, 4.0), scan({kA}, 4.0), 4.0);  // the fifth
  EXPECT_TRUE(is_occupied(sparse, kA));
  for (double t : {0.0, 0.5, 1.0, 1.5, 2.0}) dense.integrate(scan({kA}, t), scan({kA}, t), t);  // 5 hits over 2 s
  EXPECT_TRUE(is_occupied(dense, kA));
  // two returns of one scan in the voxel count once
  mp::VoxelLayer twice{mp::PerceptionConfig{}};
  for (double t : {0.0, 1.0, 2.0}) twice.integrate(scan({kA, kA}, t), scan({kA, kA}, t), t);
  EXPECT_FALSE(is_occupied(twice, kA));
}

TEST(VoxelLayer, GapToleratesAMissedScan)
{
  mp::VoxelLayer layer{mp::PerceptionConfig{}};
  hit(layer, {kA}, 0.0, 0.5);
  layer.integrate(scan({}, 0.6), scan({}, 0.6), 0.6);  // a scan without a return on it
  hit(layer, {kA}, 0.7, 2.0);
  EXPECT_TRUE(is_occupied(layer, kA));
}

TEST(VoxelLayer, AGapLongerThanGapSRestartsTheConfirmation)
{
  mp::VoxelLayer layer{mp::PerceptionConfig{}};
  hit(layer, {kA}, 0.0, 0.5);
  hit(layer, {kA}, 1.7, 2.5);  // 1.2 s without a hit: the streak starts again at 1.7
  EXPECT_FALSE(is_occupied(layer, kA));
  hit(layer, {kA}, 2.6, 3.7);
  EXPECT_TRUE(is_occupied(layer, kA));
}

TEST(VoxelLayer, DecaysAfterDecaySInViewWithoutAHit)
{
  // a confirmed voxel that the lidar keeps looking at (rays end just behind it, inside the clearing margin, so they do
  // not clear it) and never hits again is forgotten after decay_s of such scans
  mp::VoxelLayer layer{mp::PerceptionConfig{}};
  hit(layer, {kA}, 0.0, 2.0);
  ASSERT_TRUE(is_occupied(layer, kA));
  const auto revision = layer.revision();
  const Vector3d just_behind = kA + (kA - kSensor).normalized() * 0.06;
  for (int k = 1; k <= 99; ++k) layer.integrate(scan({just_behind}, 0.0), scan({}, 0.0), 2.0 + 0.1 * k);  // to 11.9 s
  EXPECT_TRUE(is_occupied(layer, kA));
  for (int k = 100; k <= 102; ++k) layer.integrate(scan({just_behind}, 0.0), scan({}, 0.0), 2.0 + 0.1 * k);
  EXPECT_FALSE(is_occupied(layer, kA));
  EXPECT_NE(layer.state(layer.voxel_of(kA)), mp::VoxelState::Free);  // forgotten, not observed free
  EXPECT_GT(layer.revision(), revision);
}

TEST(VoxelLayer, UnobservedVoxelsAreNotForgotten)
{
  // what the lidar cannot see it does not forget: a confirmed voxel no ray reaches (the robot looks away; it lies in
  // the blind zone, behind the panel, or its returns are the self-filter's) stays, however long
  mp::VoxelLayer layer{mp::PerceptionConfig{}};
  hit(layer, {kA, kB}, 0.0, 2.0);
  const Vector3d elsewhere(-3.0, -3.0, 1.0);
  for (int k = 1; k <= 600; ++k) layer.integrate(scan({elsewhere}, 0.0), scan({}, 0.0), 2.0 + 0.1 * k);  // a minute
  EXPECT_TRUE(is_occupied(layer, kA));
  EXPECT_TRUE(is_occupied(layer, kB));
  hit(layer, {}, 62.1, 70.0);  // scans without any return
  EXPECT_TRUE(is_occupied(layer, kA));
}

TEST(VoxelLayer, ClearsOnlyAlongRays)
{
  mp::VoxelLayer layer{mp::PerceptionConfig{}};
  hit(layer, {kA, kB}, 0.0, 2.0);
  ASSERT_TRUE(is_occupied(layer, kA));
  ASSERT_TRUE(is_occupied(layer, kB));
  // the obstacle at A is gone: the rays that ended there now end 2 m behind it; nothing looks towards B
  const Vector3d behind_a = kSensor + (kA - kSensor) * (5.0 / 3.0);
  const auto through = scan({behind_a}, 0.0);
  for (int k = 1; k <= 9; ++k) layer.integrate(through, scan({}, 0.0), 2.0 + 0.1 * k);
  EXPECT_TRUE(is_occupied(layer, kA));  // 0.9 s since its last hit: not yet (clear_s 1.0)
  for (int k = 10; k <= 11; ++k) layer.integrate(through, scan({}, 0.0), 2.0 + 0.1 * k);
  EXPECT_EQ(layer.state(layer.voxel_of(kA)), mp::VoxelState::Free);
  EXPECT_TRUE(is_occupied(layer, kB));  // no ray crossed it
  ASSERT_EQ(layer.occupied().size(), 1u);
}

TEST(VoxelLayer, ASparselyHitSurfaceVoxelSurvivesThePassesBesideIt)
{
  // at range a surface voxel gets less than one return a scan, while rays pass through its empty part every scan (a
  // beam's lowest voxel holds 3 cm of beam): a hit within clear_s keeps it, however many scans pass through
  mp::VoxelLayer layer{mp::PerceptionConfig{}};
  hit(layer, {kA}, 0.0, 2.0);
  const Vector3d behind_a = kSensor + (kA - kSensor) * (5.0 / 3.0);
  for (int k = 1; k <= 100; ++k) {
    const double t = 2.0 + 0.1 * k;
    const bool hit_now = k % 6 == 0;  // one return every 0.6 s
    layer.integrate(scan(hit_now ? std::vector<Vector3d>{kA, behind_a} : std::vector<Vector3d>{behind_a}, t),
                    scan(hit_now ? std::vector<Vector3d>{kA} : std::vector<Vector3d>{}, t), t);
    ASSERT_TRUE(is_occupied(layer, kA)) << t;
  }
}

TEST(VoxelLayer, PassesCountOnceAScan)
{
  // many rays through a voxel in ONE scan are one scan's evidence: clearing needs clear_scans scans
  mp::VoxelLayer layer{mp::PerceptionConfig{}};
  hit(layer, {kA}, 0.0, 2.0);
  const Vector3d behind_a = kSensor + (kA - kSensor) * (5.0 / 3.0);
  layer.integrate(scan({behind_a, behind_a, behind_a, behind_a, behind_a}, 3.5), scan({}, 3.5), 3.5);  // 1.5 s after the last hit
  EXPECT_TRUE(is_occupied(layer, kA));
  layer.integrate(scan({behind_a}, 3.6), scan({}, 3.6), 3.6);
  EXPECT_TRUE(is_occupied(layer, kA));
  layer.integrate(scan({behind_a}, 3.7), scan({}, 3.7), 3.7);  // the third scan
  EXPECT_FALSE(is_occupied(layer, kA));
}

TEST(VoxelLayer, ClearsAtNegativeCoordinates)
{
  // half the site lies at negative x or y: the block index must floor, not truncate
  mp::VoxelLayer layer{mp::PerceptionConfig{}};
  const Vector3d origin(-0.3, -0.2, 1.0), a(-3.37, -2.02, 1.02), b(-0.42, -3.03, 0.52);
  hit(layer, {a, b}, 0.0, 2.0, origin);
  ASSERT_TRUE(is_occupied(layer, a));
  ASSERT_TRUE(is_occupied(layer, b));
  const std::vector<Vector3d> through = {origin + (a - origin) * 1.6, origin + (b - origin) * 1.6};
  for (int k = 1; k <= 12; ++k) layer.integrate(scan(through, 0.0, origin), scan({}, 0.0, origin), 2.0 + 0.1 * k);
  EXPECT_EQ(layer.state(layer.voxel_of(a)), mp::VoxelState::Free);
  EXPECT_EQ(layer.state(layer.voxel_of(b)), mp::VoxelState::Free);
}

TEST(VoxelLayer, AStrayReturnAmongManyRaysIsNotAHit)
{
  // close to a known wall a voxel in front of it sees dozens of rays a scan end on the wall just behind it, and now and
  // then one stray return (range noise beyond the map tolerance) inside it: a scan hits a voxel only when its returns
  // there are at least hit_share of the rays that reached it
  mp::VoxelLayer layer{mp::PerceptionConfig{}};  // hit_share 0.1
  const Vector3d on_wall = kA + (kA - kSensor).normalized() * 0.07;
  for (int k = 0; k <= 100; ++k) {
    const double t = 0.1 * k;
    std::vector<Vector3d> rays(30, on_wall);  // the wall's own returns: explained, they only clear
    rays.push_back(kA);
    layer.integrate(scan(rays, t), scan({kA}, t), t);  // and one stray return in the voxel, every scan for 10 s
    ASSERT_FALSE(is_occupied(layer, kA)) << t;
  }
  // the same returns with nothing behind them are an obstacle
  mp::VoxelLayer alone{mp::PerceptionConfig{}};
  hit(alone, {kA}, 0.0, 2.0);
  EXPECT_TRUE(is_occupied(alone, kA));
  // and so is a thin pole: a third of the rays that reach its voxel end on it
  mp::VoxelLayer pole{mp::PerceptionConfig{}};
  const Vector3d beside = kSensor + (kA - kSensor) * (5.0 / 3.0);
  for (int k = 0; k <= 20; ++k) {
    const double t = 0.1 * k;
    pole.integrate(scan({kA, beside, beside}, t), scan({kA}, t), t);
  }
  EXPECT_TRUE(is_occupied(pole, kA));
}

TEST(VoxelLayer, AFreedVoxelIsDroppedAfterAWhile)
{
  // the layer keeps what it must remember: a freed voxel's record goes after decay_s (a mission must not grow it)
  mp::VoxelLayer layer{mp::PerceptionConfig{}};
  hit(layer, {kA}, 0.0, 2.0);
  const Vector3d behind_a = kSensor + (kA - kSensor) * (5.0 / 3.0);
  for (int k = 1; k <= 12; ++k) layer.integrate(scan({behind_a}, 0.0), scan({}, 0.0), 2.0 + 0.1 * k);
  ASSERT_EQ(layer.state(layer.voxel_of(kA)), mp::VoxelState::Free);
  EXPECT_EQ(layer.stored(), 1u);
  hit(layer, {}, 3.3, 14.0);
  EXPECT_EQ(layer.state(layer.voxel_of(kA)), mp::VoxelState::Unobserved);
  EXPECT_EQ(layer.stored(), 0u);
}

TEST(VoxelLayer, AVoxelHitInTheSameScanIsNotCleared)
{
  mp::VoxelLayer layer{mp::PerceptionConfig{}};
  hit(layer, {kA}, 0.0, 2.0);
  // range noise at a surface: every scan one ray ends in A's voxel and another passes through it to just behind
  const Vector3d just_behind = kSensor + (kA - kSensor) * (3.2 / 3.0);
  for (int k = 1; k <= 10; ++k) {
    const double t = 2.0 + 0.1 * k;
    layer.integrate(scan({kA, just_behind}, t), scan({kA}, t), t);
  }
  EXPECT_TRUE(is_occupied(layer, kA));
}

TEST(VoxelLayer, ShadowedCellsStayUnobserved)
{
  mp::VoxelLayer layer{mp::PerceptionConfig{}};
  const Vector3d behind = kSensor + (kA - kSensor) * (4.0 / 3.0);
  // an obstacle behind A, confirmed from the side
  hit(layer, {behind}, 0.0, 2.0, Vector3d(4.0, 3.0, 1.0));
  ASSERT_TRUE(is_occupied(layer, behind));
  // from the front A hides it: the rays end at A
  hit(layer, {kA}, 2.1, 30.0);
  EXPECT_TRUE(is_occupied(layer, kA));
  EXPECT_TRUE(is_occupied(layer, behind));  // not seen: neither cleared nor forgotten, long past decay_s
  // and empty space behind A was never observed
  const Vector3d shadow = kSensor + (kA - kSensor) * (4.5 / 3.0);
  EXPECT_EQ(layer.state(layer.voxel_of(shadow)), mp::VoxelState::Unobserved);
}

TEST(VoxelLayer, RaysStopShortOfTheirEnd)
{
  mp::VoxelLayer layer{mp::PerceptionConfig{}};  // clear_margin_m 0.10
  hit(layer, {kA}, 0.0, 2.0);
  // returns 3 cm behind A along the ray (range noise on the same surface, landing in the next voxel): no ray reaches
  // through A's voxel, so A is not passed through
  const Vector3d next = kA + (kA - kSensor).normalized() * 0.03;
  for (int k = 1; k <= 5; ++k) layer.integrate(scan({next}, 0.0), scan({}, 0.0), 2.0 + 0.1 * k);
  EXPECT_TRUE(is_occupied(layer, kA));
}

TEST(VoxelLayer, OutsideTheBandOrRangeIsIgnored)
{
  mp::VoxelLayer layer{mp::PerceptionConfig{}};  // band 0.05-2.2 m, range 6 m
  const std::vector<Vector3d> outside = {Vector3d(3.0, 0.0, 0.02), Vector3d(3.0, 0.0, 2.5), Vector3d(7.5, 0.0, 1.0)};
  std::vector<Vector3d> all = outside;
  all.push_back(kA);  // the control: inside the band and the range
  hit(layer, all, 0.0, 3.0);
  for (const auto & p : outside) EXPECT_EQ(layer.state(layer.voxel_of(p)), mp::VoxelState::Unobserved);
  ASSERT_EQ(layer.occupied().size(), 1u);
  EXPECT_TRUE(is_occupied(layer, kA));
}

TEST(VoxelLayer, RefusesOutOfOrderTimes)
{
  mp::VoxelLayer layer{mp::PerceptionConfig{}};
  layer.integrate(scan({kA}, 1.0), scan({kA}, 1.0), 1.0);
  EXPECT_THROW(layer.integrate(scan({kA}, 0.5), scan({kA}, 0.5), 0.5), std::invalid_argument);
  layer.integrate(scan({kA}, 1.0), scan({kA}, 1.0), 1.0);  // the same time is accepted
}

TEST(VoxelLayer, OccupiedIsSortedAndClearEmptiesIt)
{
  mp::VoxelLayer layer{mp::PerceptionConfig{}};
  hit(layer, {kB, kA, Vector3d(-2.0, 1.0, 0.5)}, 0.0, 2.0);
  const auto voxels = layer.occupied();
  ASSERT_EQ(voxels.size(), 3u);
  for (size_t i = 1; i < voxels.size(); ++i)
    EXPECT_TRUE(std::make_tuple(voxels[i - 1].x(), voxels[i - 1].y(), voxels[i - 1].z()) <
                std::make_tuple(voxels[i].x(), voxels[i].y(), voxels[i].z()));
  layer.clear();
  EXPECT_TRUE(layer.occupied().empty());
  EXPECT_EQ(layer.state(layer.voxel_of(kA)), mp::VoxelState::Unobserved);
  layer.integrate(scan({kA}, 0.0), scan({kA}, 0.0), 0.0);  // a cleared layer starts its clock again
}

TEST(VoxelLayer, ReleaseForgetsTheVoxelsNotHitSince)
{
  // A worker that walked off takes the voxels its standing confirmed along. release() forgets the stored voxels within
  // the region whose streak began at or after `began` and whose last hit was no later than `since`: kA (0.5-2.5 s)
  // goes. kOld, there since 0.0 s (before the worker), stays; kC, hit again until 3.0 s (something is still there),
  // stays; kB beside the region and kHigh above it stay. Nothing to forget leaves the revision. Mutants: `began`,
  // `since`, the region in x-y, the region in z ignored
  mp::VoxelLayer layer{mp::PerceptionConfig{}};
  const Vector3d kC(3.02, 0.22, 1.02), kOld(3.02, -0.18, 1.02), kHigh(3.02, 0.02, 2.02);
  hit(layer, {kOld}, 0.0, 0.4);
  hit(layer, {kOld, kA, kB, kC, kHigh}, 0.5, 2.0);
  hit(layer, {kA, kB, kC, kHigh}, 2.1, 2.5);
  hit(layer, {kC}, 2.6, 3.0);
  for (const Vector3d & p : {kA, kB, kC, kOld, kHigh}) ASSERT_TRUE(is_occupied(layer, p)) << p.transpose();
  const auto revision = layer.revision();
  layer.release(Vector3d(2.9, -0.25, 0.5), Vector3d(3.1, 0.3, 1.5), 0.5, 2.5);
  EXPECT_EQ(layer.state(layer.voxel_of(kA)), mp::VoxelState::Unobserved);
  EXPECT_TRUE(is_occupied(layer, kOld)) << "there before the worker";
  EXPECT_TRUE(is_occupied(layer, kC)) << "hit after `since`";
  EXPECT_TRUE(is_occupied(layer, kB)) << "beside the region";
  EXPECT_TRUE(is_occupied(layer, kHigh)) << "above the region";
  EXPECT_GT(layer.revision(), revision);
  const auto after = layer.revision();
  layer.release(Vector3d(10.0, 10.0, 0.0), Vector3d(11.0, 11.0, 2.0), 0.0, 3.0);
  EXPECT_EQ(layer.revision(), after);
  hit(layer, {kB, kC}, 3.1, 3.1);  // the layer goes on
  EXPECT_TRUE(is_occupied(layer, kB) && is_occupied(layer, kC));
}

TEST(VoxelLayer, SimulationSpeedInvariant)
{
  mp::VoxelLayer fast{mp::PerceptionConfig{}}, slow{mp::PerceptionConfig{}};
  for (int k = 0; k <= 25; ++k) {
    const double t = 0.1 * k;
    const std::vector<Vector3d> hits = {kA, Vector3d(2.0 + 0.01 * k, 1.0, 0.8)};
    fast.integrate(scan(hits, t), scan(hits, t), t);
    slow.integrate(scan(hits, t), scan(hits, t), t);
    std::this_thread::sleep_for(std::chrono::milliseconds(3));  // only `slow`'s wall clock moves on between scans
    slow.state(slow.voxel_of(kA));
  }
  EXPECT_FALSE(fast.occupied().empty());
  EXPECT_EQ(fast.occupied(), slow.occupied());
  EXPECT_EQ(fast.revision(), slow.revision());
}
