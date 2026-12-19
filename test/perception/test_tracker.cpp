// Worker tracks and the moving/static split.
#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <chrono>
#include <cstdio>
#include <cmath>
#include <string>
#include <vector>

#include "wholebody/perception/perception.hpp"
#include "wholebody/perception/tracker.hpp"
#include "support.hpp"

using namespace perception_test;
namespace wb = wholebody;
using Eigen::Vector3d;

namespace
{
const Vector3d kSensor(0.3, 0.0, 0.9);
const Vector3d kWorker(0.5, 0.5, 1.8);

// The returns of an axis-aligned box's faces that face the sensor (every 5 cm, from 0.1 m up to its top).
std::vector<Vector3d> faces(const Vector3d & center, const Vector3d & size, const Vector3d & sensor = kSensor)
{
  std::vector<Vector3d> points;
  const Vector3d lo = center - 0.5 * size, hi = center + 0.5 * size;
  const double top = std::min(hi.z(), 2.0);
  for (int axis = 0; axis < 2; ++axis)
    for (const double side : {lo(axis), hi(axis)}) {
      if ((side == lo(axis) && sensor(axis) >= side) || (side == hi(axis) && sensor(axis) <= side)) continue;
      const int other = 1 - axis;
      for (double u = lo(other) + 0.025; u < hi(other); u += 0.05)
        for (double z = std::max(lo.z(), 0.1) + 0.025; z < top; z += 0.05) {
          Vector3d p;
          p(axis) = side;
          p(other) = u;
          p.z() = z;
          points.push_back(p);
        }
    }
  return points;
}
mp::ScanPoints scan(const std::vector<Vector3d> & points, double t, const Vector3d & sensor = kSensor)
{
  mp::ScanPoints s;
  for (const auto & p : points) {
    s.points.push_back(p);
    s.origins.push_back(sensor);
    s.t.push_back(t);
    s.batch.push_back(0);
  }
  return s;
}
// A worker's centre at t: from `start`, walking at `velocity` (on the ground: z is half its height)
Vector3d walking(const Vector3d & start, const Vector3d & velocity, double t) { return start + velocity * t; }

// The pipeline of test_perception (a robot standing at the origin, nothing known but a far wall)
mp::Perception pipeline()
{
  const wb::Box wall{"wall", Vector3d(4.0, 6.0, 1.0), Vector3d(2.0, 0.2, 2.0), 0.0};
  return mp::Perception(mp::PerceptionConfig{}, self_filter(), mp::MapSubtraction({wall}, 0.06), nullptr);
}
mr::LidarObservation at(double t, const std::vector<Vector3d> & map_points, std::uint64_t index)
{
  Eigen::Isometry3d sensor = Eigen::Isometry3d::Identity();
  sensor.translation() = kSensor;
  auto o = observation({{t, sensor, mr::Pose2{0.0, 0.0, 0.0}, pose("carry"), map_points}});
  o.scan = index;
  o.t_start = t - 0.1;
  o.t_end = o.t_received = t;
  o.batches[0].t = t;
  return o;
}
}  // namespace

TEST(Tracker, CrossingWorkerBecomesATrack)
{
  // a worker crossing 3 m ahead at 0.8 m/s: one track at its fifth detection, its speed within 0.1 m/s after 1 s and
  // its box where the worker is (the face seen pushed back to the footprint)
  mp::Tracker tracker{mp::PerceptionConfig{}};
  const Vector3d start(3.25, -1.5, 0.9), velocity(0.0, 0.8, 0.0);
  mp::TrackerResult r;
  for (int k = 1; k <= 10; ++k) {
    const double t = 0.1 * k;
    r = tracker.update(scan(faces(walking(start, velocity, t), kWorker), t), t);
    if (k == 4) EXPECT_TRUE(r.tracks.empty()) << "not before the fifth detection";
    if (k == 5) EXPECT_EQ(r.tracks.size(), 1u) << "born at the fifth detection";
  }
  ASSERT_EQ(r.tracks.size(), 1u);
  const mp::Track & track = r.tracks.front();
  EXPECT_EQ(track.name.rfind("track/", 0), 0u);
  EXPECT_FALSE(track.coasting);
  EXPECT_NEAR(track.velocity.norm(), 0.8, 0.1);
  EXPECT_NEAR(track.velocity.y(), 0.8, 0.1);
  EXPECT_LT((track.center.head<2>() - walking(start, velocity, 1.0).head<2>()).norm(), 0.1);
  EXPECT_NEAR(track.size.x(), 0.5, 1e-12);
  EXPECT_GE(track.size.z(), 1.8);
  EXPECT_TRUE(std::none_of(r.static_points.begin(), r.static_points.end(), [](bool b) { return b; }))
    << "a track's returns stay out of the layer";
}

TEST(Tracker, CrossingWorkerNeverEntersTheLayer)
{
  // through the pipeline: a worker walking slowly (0.25 m/s) across the view keeps its front face in a voxel for 2 s,
  // which the layer alone would confirm (walls behind it). Its returns stay out of the layer: no box, ever. Mutant: the
  // tracker's returns kept as hits
  auto p = pipeline();
  const Vector3d start(3.25, -0.8, 0.9), velocity(0.0, 0.25, 0.0);
  bool tracked = false;
  for (int k = 1; k <= 60; ++k) {
    const double t = 0.1 * k;
    const auto u = p.update(at(t, faces(walking(start, velocity, t), kWorker), static_cast<std::uint64_t>(k)));
    EXPECT_TRUE(u.boxes.empty()) << "at " << t << " s";
    tracked = tracked || !u.tracks.empty();
    if (k > 5) EXPECT_EQ(u.tracked, u.unexplained) << "every return of the worker held out at " << t << " s";
  }
  EXPECT_TRUE(tracked);
  EXPECT_TRUE(p.layer().occupied().empty());
}

TEST(Tracker, StoppedWorkerStaysATrack)
{
  // a worker walks 2 s at 0.8 m/s and stops for 3 s, swaying by a centimetre (the range noise's size): the same track
  // throughout, its velocity zero within the dead band (three still detections after the velocity window), its returns
  // still out of the layer. Mutant: no dead band (the sway's fitted velocity)
  mp::Tracker tracker{mp::PerceptionConfig{}};
  const Vector3d start(3.25, -1.5, 0.9), velocity(0.0, 0.8, 0.0);
  std::string name;
  mp::TrackerResult r;
  for (int k = 1; k <= 50; ++k) {
    const double t = 0.1 * k;
    const Vector3d sway(0.01 * std::sin(1.7 * k), 0.01 * std::cos(2.3 * k), 0.0);
    const Vector3d c = t <= 2.0 ? walking(start, velocity, t) : Vector3d(walking(start, velocity, 2.0) + sway);
    r = tracker.update(scan(faces(c, kWorker), t), t);
    EXPECT_TRUE(r.ended.empty()) << "at " << t << " s";
    if (k >= 5) {  // born at the fifth detection
      ASSERT_EQ(r.tracks.size(), 1u) << "at " << t << " s";
      if (name.empty()) name = r.tracks.front().name;
      EXPECT_EQ(r.tracks.front().name, name);
    }
    if (t >= 2.0 + 0.5 + 0.35) EXPECT_EQ(r.tracks.front().velocity.norm(), 0.0) << "at " << t << " s";
  }
  EXPECT_TRUE(std::none_of(r.static_points.begin(), r.static_points.end(), [](bool b) { return b; }));
  EXPECT_TRUE(r.turned_static.empty());
}

TEST(Tracker, AStillWorkerSizedObjectBecomesStaticAndKeepsItsConfirmation)
{
  // a post the size of a worker that never moves: a candidate (held out) until confirm_s, then static evidence that
  // credits the layer with its scans, so its voxels are confirmed when they would have been without the tracker; never
  // a track. A low pallet is no worker: static evidence from its first scan. Mutant: no credit (confirmed confirm_s
  // later)
  const Vector3d post(3.2, 0.0, 0.75), post_size(0.4, 0.4, 1.5);
  mp::Tracker tracker{mp::PerceptionConfig{}};
  bool turned = false;
  for (int k = 1; k <= 30; ++k) {
    const double t = 0.1 * k;
    const auto r = tracker.update(scan(faces(post, post_size), t), t);
    EXPECT_TRUE(r.tracks.empty());
    const bool all_static = std::all_of(r.static_points.begin(), r.static_points.end(), [](bool b) { return b; });
    if (!r.turned_static.empty()) {
      EXPECT_FALSE(turned);
      turned = true;
      EXPECT_NEAR(t, 0.1 + mp::PerceptionConfig{}.confirm_s, 1e-9);
      EXPECT_EQ(r.turned_static.front().hits, k - 1);
      EXPECT_NEAR(r.turned_static.front().since, 0.1, 1e-9);
    }
    EXPECT_EQ(all_static, turned) << "held out until it turned static, at " << t << " s";
  }
  EXPECT_TRUE(turned);

  // through the pipeline: the first box at the same scan as without the tracker
  const auto first_box = [&](bool tracker_on) {
    mp::PerceptionConfig config;
    if (!tracker_on) config.worker_min_height_m = 10.0;  // no cluster is a worker: the layer alone
    const wb::Box wall{"wall", Vector3d(4.0, 6.0, 1.0), Vector3d(2.0, 0.2, 2.0), 0.0};
    mp::Perception p(config, self_filter(), mp::MapSubtraction({wall}, 0.06), nullptr);
    for (int k = 1; k <= 40; ++k)
      if (!p.update(at(0.1 * k, faces(post, post_size), static_cast<std::uint64_t>(k))).boxes.empty()) return k;
    return -1;
  };
  const int with = first_box(true), without = first_box(false);
  ASSERT_GT(without, 0);
  EXPECT_EQ(with, without) << "the credit keeps the confirmation the held-out scans accumulated";

  mp::Tracker other{mp::PerceptionConfig{}};
  const auto pallet = other.update(scan(faces(Vector3d(3.4, 0.0, 0.25), Vector3d(1.2, 0.8, 0.5)), 0.1), 0.1);
  EXPECT_TRUE(std::all_of(pallet.static_points.begin(), pallet.static_points.end(), [](bool b) { return b; }));
}

TEST(Tracker, ACandidateSeenPartlyUpCloseKeepsItsConfirmation)
{
  // a static box the robot approaches is a candidate while it looks like a worker; up close only its lower part is in
  // view (no longer a worker-sized cluster). Its returns then go to the layer with the confirmation the candidate
  // accumulated: the first box at the same scan as without the tracker (else a box appearing late ahead of the robot is
  // confirmed too late to stop for). Mutant: the candidate dropped without the credit (confirmed 1.5 s later)
  const Vector3d post(3.2, 0.0, 0.75), post_size(0.4, 0.4, 1.5), low(3.2, 0.0, 0.3), low_size(0.4, 0.4, 0.6);
  const auto first_box = [&](bool tracker_on) {
    mp::PerceptionConfig config;
    if (!tracker_on) config.worker_min_height_m = 10.0;
    const wb::Box wall{"wall", Vector3d(4.0, 6.0, 1.0), Vector3d(2.0, 0.2, 2.0), 0.0};
    mp::Perception p(config, self_filter(), mp::MapSubtraction({wall}, 0.06), nullptr);
    for (int k = 1; k <= 40; ++k) {
      const double t = 0.1 * k;
      const auto points = t <= 1.5 + 1e-9 ? faces(post, post_size) : faces(low, low_size);
      if (!p.update(at(t, points, static_cast<std::uint64_t>(k))).boxes.empty()) return k;
    }
    return -1;
  };
  const int with = first_box(true), without = first_box(false);
  ASSERT_GT(without, 0);
  EXPECT_EQ(with, without);
}

TEST(Tracker, ShapesThatOnlySeemToMoveAreNoTracks)
{
  // the kinds of phantom simulated runs showed (the robot passing a beam's end, a shelf): (a) a static shape revealed
  // piece by piece, its visible part growing 15 cm a scan for four scans and then gone (its centre moves 0.75 m/s, in a
  // straight line); (b) a cluster whose centre jumps 8 cm back and forth while drifting 0.3 m/s (fit RMS 0.08 m); (c) a
  // shape revealed smoothly for a second, 5 cm a scan, one edge standing still (its centre 0.25 m/s, a clean line).
  // None is a track. Mutants: birth at the third detection (a), the fit's RMS not checked (b), the edges not checked
  // (c)
  mp::Tracker revealed{mp::PerceptionConfig{}};
  for (int k = 1; k <= 8; ++k) {
    const double t = 0.1 * k;
    const double width = 0.15 * std::min(k, 4);
    const auto points = k <= 4 ? faces(Vector3d(3.2, -0.3 + 0.5 * width, 0.6), Vector3d(0.6, width, 1.1)) : std::vector<Vector3d>{};
    EXPECT_TRUE(revealed.update(scan(points, t), t).tracks.empty()) << "(a) at " << t << " s";
  }
  mp::Tracker jumping{mp::PerceptionConfig{}};
  for (int k = 1; k <= 10; ++k) {
    const double t = 0.1 * k;
    const Vector3d c(3.2, 0.03 * k + (k % 2 == 0 ? 0.08 : -0.08), 0.9);
    EXPECT_TRUE(jumping.update(scan(faces(c, kWorker), t), t).tracks.empty()) << "(b) at " << t << " s";
  }
  mp::Tracker smooth{mp::PerceptionConfig{}};
  for (int k = 1; k <= 10; ++k) {
    const double t = 0.1 * k, width = 0.2 + 0.05 * (k - 1);
    const auto points = faces(Vector3d(3.2, -0.35 + 0.5 * width, 0.6), Vector3d(0.6, width, 1.1));
    EXPECT_TRUE(smooth.update(scan(points, t), t).tracks.empty()) << "(c) at " << t << " s";
  }
}

TEST(Tracker, ACloseCrossingIsPlacedWhereTheWorkerIs)
{
  // A worker crossing 1 m in front of the sensor is seen from inside its own slab (one face) and then from beside it
  // (two faces). The box is where the worker is all along, within 1.5 cm (the returns lie on a 5 cm grid), so no face
  // switch shows as motion. Mutant: the middle of the extent across the sensor's ray (up to 5 cm off, then a jump)
  mp::Tracker tracker{mp::PerceptionConfig{}};
  const Vector3d start(kSensor.x() + 1.0 + 0.25, -1.0, 0.9), velocity(0.0, 0.8, 0.0);
  int tracked = 0;
  for (int k = 1; k <= 25; ++k) {
    const double t = 0.1 * k;
    const Vector3d truth = walking(start, velocity, t);
    const auto r = tracker.update(scan(faces(truth, kWorker), t), t);
    if (r.tracks.empty()) continue;
    ++tracked;
    EXPECT_LT((r.tracks.front().center.head<2>() - truth.head<2>()).norm(), 0.015) << "at " << t << " s, y " << truth.y();
  }
  EXPECT_GE(tracked, 15);
}

TEST(Tracker, ATrackIsWhereTheWorkerIsAtTheScansEnd)
{
  // A scan's returns arrive in batches over its 0.1 s, the worker walking on between them. The track is placed at the
  // scan's end from its returns' mean time, not where they were half a scan earlier. Mutant: the returns taken at the
  // scan's end (0.8 m/s x 0.045 s: 3.6 cm behind)
  mp::Tracker tracker{mp::PerceptionConfig{}};
  const Vector3d start(3.25, -1.5, 0.9), velocity(0.0, 0.8, 0.0);
  mp::TrackerResult r;
  for (int k = 1; k <= 15; ++k) {
    const double t = 0.1 * k;
    mp::ScanPoints s;
    for (int b = 0; b < 10; ++b) {  // ten batches, each a tenth of the returns at its own time
      const double tb = t - 0.1 + 0.01 * (b + 1);
      const auto points = faces(walking(start, velocity, tb), kWorker);
      for (std::size_t i = static_cast<std::size_t>(b); i < points.size(); i += 10) {
        s.points.push_back(points[i]);
        s.origins.push_back(kSensor);
        s.t.push_back(tb);
        s.batch.push_back(static_cast<std::uint32_t>(b));
      }
    }
    r = tracker.update(s, t);
  }
  ASSERT_EQ(r.tracks.size(), 1u);
  EXPECT_LT((r.tracks.front().center.head<2>() - walking(start, velocity, 1.5).head<2>()).norm(), 0.015);
}

TEST(Tracker, ATracksBoxCoversItsReturns)
{
  // A cluster wider than the worker's square (a cart 0.7 x 0.4 m, 1 m tall, pushed at 0.5 m/s) is tracked with a box
  // that covers every return. Mutant: the square alone
  mp::Tracker tracker{mp::PerceptionConfig{}};
  const Vector3d start(3.2, -1.0, 0.5), size(0.4, 0.7, 1.0), velocity(0.0, 0.5, 0.0);
  mp::TrackerResult r;
  std::vector<Vector3d> last;
  for (int k = 1; k <= 12; ++k) {
    last = faces(walking(start, velocity, 0.1 * k), size);
    r = tracker.update(scan(last, 0.1 * k), 0.1 * k);
  }
  ASSERT_EQ(r.tracks.size(), 1u);
  const mp::Track & track = r.tracks.front();
  EXPECT_GE(track.size.y(), 0.7 - 0.05);
  for (const auto & p : last)
    EXPECT_TRUE(((p.head<2>() - track.center.head<2>()).cwiseAbs().array() <= 0.5 * track.size.head<2>().array() + 1e-9).all())
      << p.transpose();
}

TEST(Tracker, AShapeOnConfirmedVoxelsIsNoCandidate)
{
  // A worker-sized shape whose returns fall on voxels the layer has confirmed is static evidence: never a candidate
  // held out of the layer, never a track's (a coasting track could otherwise take it, and the layer would lose it).
  // Mutant: the layer not consulted (a candidate, its returns held out)
  const Vector3d post(3.2, 0.0, 0.75), post_size(0.4, 0.4, 1.5);
  mp::VoxelLayer layer{mp::PerceptionConfig{}};
  for (int k = 1; k <= 25; ++k) {
    const auto s = scan(faces(post, post_size), 0.1 * k);
    layer.integrate(s, s, 0.1 * k);
  }
  ASSERT_FALSE(layer.occupied().empty());
  mp::Tracker tracker{mp::PerceptionConfig{}};
  for (int k = 26; k <= 40; ++k) {
    const auto r = tracker.update(scan(faces(post, post_size), 0.1 * k), 0.1 * k, &layer);
    EXPECT_TRUE(std::all_of(r.static_points.begin(), r.static_points.end(), [](bool b) { return b; })) << "at " << 0.1 * k;
  }
}

TEST(Tracker, OccludedTrackCoasts)
{
  // a track loses its detections (the panel's shadow) for 1.0 s: still a track, coasting, carried by its velocity for
  // 0.5 s and then by a fading one; found again where the worker is, the same track
  mp::Tracker tracker{mp::PerceptionConfig{}};
  const Vector3d start(3.25, -1.5, 0.9), velocity(0.0, 0.8, 0.0);
  std::string name;
  for (int k = 1; k <= 10; ++k) {
    const auto r = tracker.update(scan(faces(walking(start, velocity, 0.1 * k), kWorker), 0.1 * k), 0.1 * k);
    if (!r.tracks.empty()) name = r.tracks.front().name;
  }
  ASSERT_FALSE(name.empty());
  mp::TrackerResult r;
  for (int k = 11; k <= 20; ++k) {
    r = tracker.update(scan({}, 0.1 * k), 0.1 * k);
    ASSERT_EQ(r.tracks.size(), 1u) << "at " << 0.1 * k << " s";
    EXPECT_TRUE(r.tracks.front().coasting);
    EXPECT_EQ(r.tracks.front().name, name);
  }
  // 1.0 s without detections: 0.5 s at full velocity, then half of the fade's 1.0 s (its mean share 0.75)
  EXPECT_NEAR(r.tracks.front().velocity.norm(), 0.8 * 0.5, 0.1);
  EXPECT_NEAR(r.tracks.front().center.y(), walking(start, velocity, 1.0).y() + 0.8 * (0.5 + 0.5 * 0.75), 0.1);
  r = tracker.update(scan(faces(walking(start, velocity, 2.1), kWorker), 2.1), 2.1);
  ASSERT_EQ(r.tracks.size(), 1u);
  EXPECT_EQ(r.tracks.front().name, name) << "found again within the gate";
  EXPECT_FALSE(r.tracks.front().coasting);
}

TEST(Tracker, ATrackEndsWhenItsSpaceIsSeenFree)
{
  // A track without detections keeps its box (its velocity faded to rest by 1.5 s) until its space is seen free: a
  // scan's rays pass through the box and end beyond it (on a wall behind). Out of view (no return at all) it stays past
  // 1.5 s; once seen free it ends, listed once. Mutants: a 1.5 s timer; the rays not counted
  mp::Tracker tracker{mp::PerceptionConfig{}};
  const Vector3d start(3.25, -1.5, 0.9), velocity(0.0, 0.8, 0.0);
  std::string name;
  for (int k = 1; k <= 10; ++k) {
    const auto r = tracker.update(scan(faces(walking(start, velocity, 0.1 * k), kWorker), 0.1 * k), 0.1 * k);
    if (!r.tracks.empty()) name = r.tracks.front().name;
  }
  ASSERT_FALSE(name.empty());
  for (int k = 11; k <= 40; ++k) {
    const auto r = tracker.update(scan({}, 0.1 * k), 0.1 * k, nullptr, nullptr);
    ASSERT_EQ(r.tracks.size(), 1u) << "out of view, at " << 0.1 * k << " s";
    EXPECT_TRUE(r.ended.empty());
  }
  // the box rests 1 s of walking beyond its last detection (y = -0.7 + 0.8): rays to a wall at x = 6 cross it
  std::vector<Vector3d> wall;
  for (double y = -0.1; y <= 0.3; y += 0.05)
    for (double z = 0.3; z <= 1.5; z += 0.2) wall.emplace_back(6.0, y, z);
  // seen free in two scans running (one scan's rays are not enough)
  const auto behind = scan(wall, 4.1);
  const auto once = tracker.update(scan({}, 4.1), 4.1, nullptr, &behind);
  EXPECT_EQ(once.tracks.size(), 1u) << "one scan seen free";
  const auto again = scan(wall, 4.2);
  const auto r = tracker.update(scan({}, 4.2), 4.2, nullptr, &again);
  EXPECT_TRUE(r.tracks.empty());
  EXPECT_EQ(std::count(r.ended.begin(), r.ended.end(), name), 1);
}

TEST(Tracker, ATrackOutOfViewIsForgotten)
{
  // a track whose space no ray reaches ends track_forget_s after its last detection, listed once
  mp::Tracker tracker{mp::PerceptionConfig{}};
  const Vector3d start(3.25, -1.5, 0.9), velocity(0.0, 0.8, 0.0);
  for (int k = 1; k <= 10; ++k) tracker.update(scan(faces(walking(start, velocity, 0.1 * k), kWorker), 0.1 * k), 0.1 * k);
  int listed = 0;
  for (int k = 11; k <= 120; ++k) {
    const auto r = tracker.update(scan({}, 0.1 * k), 0.1 * k);
    listed += static_cast<int>(r.ended.size());
    if (0.1 * k < 1.0 + mp::PerceptionConfig{}.track_forget_s - 0.05) EXPECT_EQ(r.tracks.size(), 1u) << "at " << 0.1 * k;
    if (0.1 * k > 1.0 + mp::PerceptionConfig{}.track_forget_s + 0.05) EXPECT_TRUE(r.tracks.empty()) << "at " << 0.1 * k;
  }
  EXPECT_EQ(listed, 1);
}

// A track of a worker who walked 1 s from (3.25, -1.5) at 0.8 m/s along +y and was then seen no more: its box comes to
// rest centred at (3.25, 0.1) by 2.5 s (the velocity faded out); `name` gets its name.
static mp::Tracker resting_track(std::string & name)
{
  mp::Tracker tracker{mp::PerceptionConfig{}};
  const Vector3d start(3.25, -1.5, 0.9), velocity(0.0, 0.8, 0.0);
  for (int k = 1; k <= 10; ++k) {
    const auto r = tracker.update(scan(faces(walking(start, velocity, 0.1 * k), kWorker), 0.1 * k), 0.1 * k);
    if (!r.tracks.empty()) name = r.tracks.front().name;
  }
  for (int k = 11; k <= 30; ++k) tracker.update(scan({}, 0.1 * k), 0.1 * k);
  return tracker;
}

// Points on a wall at x = 6 behind the resting box (seen from kSensor), at the wall's y values, z 0.3-1.5
static std::vector<Vector3d> wall_at(const std::vector<double> & ys)
{
  std::vector<Vector3d> wall;
  for (const double y : ys)
    for (double z = 0.3; z <= 1.5; z += 0.2) wall.emplace_back(6.0, y, z);
  return wall;
}

TEST(Tracker, OnlyRaysThroughItsCoreSeeATracksSpaceFree)
{
  // The box handed out runs past the worker by the estimate's error, so rays through its edge may pass a worker still
  // there. Rays crossing the resting box (y -0.15 to 0.35) beside its core (y 0.05 to 0.15) end no track; rays through
  // the core do. Mutant: the whole box counts
  std::string name;
  mp::Tracker tracker = resting_track(name);
  ASSERT_FALSE(name.empty());
  const auto sides = scan(wall_at({-0.2, -0.15, -0.1, 0.45, 0.5, 0.55}), 3.1);
  const auto beside = tracker.update(scan({}, 3.1), 3.1, nullptr, &sides);
  EXPECT_EQ(beside.tracks.size(), 1u) << "rays beside the core";
  const auto core = scan(wall_at({0.1, 0.15, 0.2, 0.25}), 3.2);
  EXPECT_EQ(tracker.update(scan({}, 3.2), 3.2, nullptr, &core).tracks.size(), 1u) << "one scan through the core";
  const auto core_again = scan(wall_at({0.1, 0.15, 0.2, 0.25}), 3.3);
  const auto through = tracker.update(scan({}, 3.3), 3.3, nullptr, &core_again);
  EXPECT_TRUE(through.tracks.empty());
  EXPECT_EQ(std::count(through.ended.begin(), through.ended.end(), name), 1);
}

TEST(Tracker, AReturnInsideItsBoxKeepsATrack)
{
  // A worker still there but no detection in this scan (here only its legs return, too short to be a worker) keeps its
  // track, even with rays through the core beside them. Mutant: returns inside not checked
  std::string name;
  mp::Tracker tracker = resting_track(name);
  std::vector<Vector3d> legs;
  for (double z = 0.125; z < 0.45; z += 0.05) legs.emplace_back(3.1, 0.3, z);
  std::vector<Vector3d> all = wall_at({0.1, 0.15, 0.2, 0.25});
  all.insert(all.end(), legs.begin(), legs.end());
  const auto rays = scan(all, 3.1);
  const auto r = tracker.update(scan(legs, 3.1), 3.1, nullptr, &rays);
  EXPECT_EQ(r.tracks.size(), 1u);
  EXPECT_TRUE(r.ended.empty());
}

TEST(Tracker, ABoxComeToRestOnTheSensorCanBeSeenFree)
{
  // A worker walking at the sensor and then seen no more coasts to rest over it (centre 0.3, 0); rays starting inside
  // the core and ending on a wall beyond the box see it free. Mutant: rays must start outside
  mp::Tracker tracker{mp::PerceptionConfig{}};
  const Vector3d start(1.9, 0.0, 0.9), velocity(-0.8, 0.0, 0.0);
  std::string name;
  for (int k = 1; k <= 10; ++k) {
    const auto r = tracker.update(scan(faces(walking(start, velocity, 0.1 * k), kWorker), 0.1 * k), 0.1 * k);
    if (!r.tracks.empty()) name = r.tracks.front().name;
  }
  ASSERT_FALSE(name.empty());
  for (int k = 11; k <= 30; ++k) ASSERT_EQ(tracker.update(scan({}, 0.1 * k), 0.1 * k).tracks.size(), 1u);
  const auto wall = scan(wall_at({-0.03, 0.0, 0.03}), 3.1);
  tracker.update(scan({}, 3.1), 3.1, nullptr, &wall);
  const auto wall_again = scan(wall_at({-0.03, 0.0, 0.03}), 3.2);
  const auto r = tracker.update(scan({}, 3.2), 3.2, nullptr, &wall_again);
  EXPECT_TRUE(r.tracks.empty());
  EXPECT_EQ(std::count(r.ended.begin(), r.ended.end(), name), 1);
}

TEST(Tracker, AWorkerCloseToTheSensorIsStillADetection)
{
  // the near field: half a metre from the sensor the view (7 degrees down, 52 up) shows 0.63 m of a worker; a cluster
  // of 0.6 m there is a detection (held out as a candidate), the same cluster 3 m away is not (the view would show 1.27
  // m of a worker there). Mutant: the fixed 0.8 m
  const auto face = [](double x) {
    std::vector<Vector3d> points;
    for (double y = -0.225; y < 0.25; y += 0.05)
      for (double z = 0.875; z < 1.45; z += 0.05) points.emplace_back(x, y, z);
    return points;
  };
  mp::Tracker near{mp::PerceptionConfig{}}, far{mp::PerceptionConfig{}};
  const auto n = near.update(scan(face(kSensor.x() + 0.45), 0.1), 0.1);
  const auto f = far.update(scan(face(kSensor.x() + 3.0), 0.1), 0.1);
  EXPECT_TRUE(std::none_of(n.static_points.begin(), n.static_points.end(), [](bool b) { return b; })) << "near: a candidate";
  EXPECT_TRUE(std::all_of(f.static_points.begin(), f.static_points.end(), [](bool b) { return b; })) << "far: static";
}

TEST(Tracker, AWorkerThatWalksOffReleasesWhereItStood)
{
  // A worker standing in view turns static after confirm_s (its spot credited to the layer); when it walks off, the
  // track born of it hands the spot back once, at its birth (walked_off: the spot's square and its returns' box grown
  // by 0.1 m; since: the last scan the spot was seen). Mutant: no release
  mp::Tracker tracker{mp::PerceptionConfig{}};
  const Vector3d spot(3.25, -1.0, 0.9), velocity(0.0, 0.8, 0.0);
  int released = 0;
  double since = -1.0;
  bool born = false;
  for (int k = 1; k <= 60; ++k) {
    const double t = 0.1 * k;
    const Vector3d at = t <= 3.0 + 1e-9 ? spot : walking(spot, velocity, t - 3.0);
    const auto r = tracker.update(scan(faces(at, kWorker), t), t);
    const bool first = !born && !r.tracks.empty();
    born = born || !r.tracks.empty();
    for (const auto & w : r.walked_off) {
      ++released;
      EXPECT_TRUE(first) << "at the track's birth, " << t << " s";
      EXPECT_LE(w.lo.x(), 3.0);
      EXPECT_GE(w.hi.x(), 3.5);
      EXPECT_LE(w.lo.y(), -1.25);
      EXPECT_GE(w.hi.y(), -0.75);
      EXPECT_LT(w.hi.y(), -0.5) << "the spot, not the walk";
      since = w.since;
    }
  }
  EXPECT_TRUE(born);
  EXPECT_EQ(released, 1);
  EXPECT_GT(since, 3.0 - 1e-9) << "seen there until it stepped off";
  EXPECT_LT(since, 3.8);
}

// A post the size of a worker at (3.2, 0) from 0.1 s (static after confirm_s) and a walker who appears at (3.2, 0.8),
// 0.8 m beside it, at 2.5 s and walks +y at 0.8 m/s; the post is seen after 2.5 s only if `post_stays`. True when the
// walker became a track; `released` counts the spots handed back.
static bool walker_beside_a_post(bool post_stays, int & released)
{
  mp::Tracker tracker{mp::PerceptionConfig{}};
  const Vector3d post(3.2, 0.0, 0.75), post_size(0.4, 0.4, 1.5), start(3.2, 0.8, 0.9), velocity(0.0, 0.8, 0.0);
  bool born = false;
  for (int k = 1; k <= 50; ++k) {
    const double t = 0.1 * k;
    std::vector<Vector3d> points;
    if (t < 2.5 - 1e-9 || post_stays) points = faces(post, post_size);
    if (t >= 2.5 - 1e-9) {
      const auto walker = faces(walking(start, velocity, t - 2.5), kWorker);
      points.insert(points.end(), walker.begin(), walker.end());
    }
    const auto r = tracker.update(scan(points, t), t);
    born = born || !r.tracks.empty();
    released += static_cast<int>(r.walked_off.size());
  }
  return born;
}

TEST(Tracker, AWorkerSettingOffBesideAShapeStillThereReleasesNothing)
{
  // a walker who appears beside a post that stands still is no one stepping off the post's spot: nothing is released,
  // whether the post is seen afterwards or hidden. Mutant: a link to any stood spot whose region, grown by
  // the gate, holds the new candidate
  for (const bool post_stays : {true, false}) {
    int released = 0;
    EXPECT_TRUE(walker_beside_a_post(post_stays, released));
    EXPECT_EQ(released, 0) << (post_stays ? "post seen" : "post hidden");
  }
}

TEST(Tracker, SomethingOnTheSpotAgainKeepsIt)
{
  // a worker stands at (3.25, -1.0) until 3 s and walks off +y; from 3.8 s another worker stands at (3.25, -1.3), on
  // the spot's square: the spot is not handed back when the first one's track is born. Mutant: the spot's later
  // sightings not checked
  mp::Tracker tracker{mp::PerceptionConfig{}};
  const Vector3d spot(3.25, -1.0, 0.9), velocity(0.0, 0.8, 0.0), other(3.25, -1.3, 0.9);
  bool born = false;
  for (int k = 1; k <= 60; ++k) {
    const double t = 0.1 * k;
    std::vector<Vector3d> points = faces(t <= 3.0 + 1e-9 ? spot : walking(spot, velocity, t - 3.0), kWorker);
    if (t >= 3.8 - 1e-9) {
      const auto second = faces(other, kWorker);
      points.insert(points.end(), second.begin(), second.end());
    }
    const auto r = tracker.update(scan(points, t), t);
    born = born || !r.tracks.empty();
    EXPECT_TRUE(r.walked_off.empty()) << "at " << t << " s";
  }
  EXPECT_TRUE(born);
}

TEST(Tracker, ASpotIsHandedBackOnlyOnceNoTrackHidesIt)
{
  // A worker stands at (3.25, 0), straight ahead of the sensor, until 3 s, walks back toward the sensor for 1.5 s (its
  // track born on the way, its box between the sensor and the spot) and then +y out of the line: the spot is handed
  // back once, after the turn, when no track hides it. Mutant: released at the birth
  mp::Tracker tracker{mp::PerceptionConfig{}};
  const Vector3d spot(3.25, 0.0, 0.9);
  double born_at = -1.0, released_at = -1.0;
  int released = 0;
  for (int k = 1; k <= 80; ++k) {
    const double t = 0.1 * k;
    Vector3d at = spot;
    if (t > 3.0) at = walking(spot, Vector3d(-0.8, 0.0, 0.0), std::min(t, 4.5) - 3.0);
    if (t > 4.5) at = walking(at, Vector3d(0.0, 0.8, 0.0), t - 4.5);
    const auto r = tracker.update(scan(faces(at, kWorker), t), t);
    if (born_at < 0.0 && !r.tracks.empty()) born_at = t;
    if (!r.walked_off.empty() && released_at < 0.0) released_at = t;
    released += static_cast<int>(r.walked_off.size());
  }
  ASSERT_GT(born_at, 0.0);
  ASSERT_LT(born_at, 4.5) << "born on the way back, in the line";
  EXPECT_EQ(released, 1);
  EXPECT_GT(released_at, 4.5) << "after the turn";
}

TEST(Tracker, AWaitingWorkersSpotLeavesTheMapWhenItWalksOff)
{
  // through the pipeline: a worker waits 3 s in view, nothing behind it (no ray ever passes through where it stood),
  // and walks off. Its spot was boxes while it stood; once its track is born the spot's voxels are released and no box
  // stays behind. Mutant: no release
  mp::Perception p = pipeline();
  const Vector3d spot(3.25, -1.0, 0.9), velocity(0.0, 0.8, 0.0);
  bool boxes_while_standing = false, tracked = false;
  mp::PerceptionUpdate last;
  for (int k = 1; k <= 60; ++k) {
    const double t = 0.1 * k;
    const Vector3d where = t <= 3.0 + 1e-9 ? spot : walking(spot, velocity, t - 3.0);
    last = p.update(at(t, faces(where, kWorker), static_cast<std::uint64_t>(k)));
    if (t <= 3.0 + 1e-9) boxes_while_standing = boxes_while_standing || !last.boxes.empty();
    tracked = tracked || !last.tracks.empty();
  }
  EXPECT_TRUE(boxes_while_standing);
  EXPECT_TRUE(tracked);
  EXPECT_TRUE(last.boxes.empty()) << last.boxes.size() << " box(es) left behind";
}

TEST(Tracker, AConfirmedWorkerBrushingPastAPostKeepsItsDetections)
{
  // A worker's square overlapping a static record (here a 0.4 m post 0.05 m from the worker as it passes behind it)
  // must not make the worker's detections static evidence (its track would coast): a confirmed track's nearest
  // detection is its own. Mutant caught: the claim not made
  mp::Tracker tracker{mp::PerceptionConfig{}};
  const Vector3d post(3.2, 0.0, 0.75), post_size(0.4, 0.4, 1.5), start(3.7, 2.0, 0.9), velocity(0.0, -0.8, 0.0);
  int beside = 0;
  for (int k = 1; k <= 70; ++k) {
    const double t = 0.1 * k;
    std::vector<Vector3d> points = faces(post, post_size);
    if (t >= 2.5 - 1e-9) {
      const auto walker = faces(walking(start, velocity, t - 2.5), kWorker);
      points.insert(points.end(), walker.begin(), walker.end());
    }
    const auto r = tracker.update(scan(points, t), t);
    const double y = walking(start, velocity, t - 2.5).y();
    if (t > 3.4 && std::abs(y) < 0.45) {  // a track by then; its square over the post's record
      ++beside;
      ASSERT_EQ(r.tracks.size(), 1u) << t;
      EXPECT_FALSE(r.tracks.front().coasting) << "at " << t << " s, y " << y;
    }
  }
  EXPECT_GT(beside, 5);
}

TEST(Tracker, SomeoneEnteringAPostsSquareAtItsEdgeTakesNothingAlong)
{
  // A candidate entering a stood record's square from its edge (here 0.6 m off its centre) while the post is hidden,
  // then walking on: its detections over the square looked like the occupant stepping off, and its next candidate's
  // track handed the post's spot back. The occupant shows a first offset below 0.2 m. Mutant caught: the first offset
  // not checked
  mp::Tracker tracker{mp::PerceptionConfig{}};
  const Vector3d post(3.2, 0.0, 0.75), post_size(0.4, 0.4, 1.5), start(3.7, 0.62, 0.9), velocity(0.0, -0.8, 0.0);
  int released = 0;
  bool born = false;
  for (int k = 1; k <= 80; ++k) {
    const double t = 0.1 * k;
    std::vector<Vector3d> points;
    if (t < 2.95) points = faces(post, post_size);  // hidden from 3.0 s
    if (t >= 2.9 - 1e-9) {
      const auto walker = faces(walking(start, velocity, t - 2.9), kWorker);
      points.insert(points.end(), walker.begin(), walker.end());
    }
    const auto r = tracker.update(scan(points, t), t);
    born = born || !r.tracks.empty();
    released += static_cast<int>(r.walked_off.size());
  }
  EXPECT_TRUE(born);
  EXPECT_EQ(released, 0);
}

TEST(Tracker, ACartsTrackIsNotSeenFreeOverItsTop)
{
  // A 1 m cart's track; its box runs to a worker's height, so rays passing over the cart (still there, hidden below 1
  // m) would cross a core as high as the box. The core ends at the highest return the cart showed. Mutant caught: the core to the
  // box's top
  mp::Tracker tracker{mp::PerceptionConfig{}};
  const Vector3d cart(0.5, 0.5, 1.0), start(3.25, -1.5, 0.5), velocity(0.0, 0.8, 0.0);
  std::string name;
  for (int k = 1; k <= 10; ++k) {
    const auto r = tracker.update(scan(faces(walking(start, velocity, 0.1 * k), cart), 0.1 * k), 0.1 * k);
    if (!r.tracks.empty()) name = r.tracks.front().name;
  }
  ASSERT_FALSE(name.empty());
  for (int k = 11; k <= 30; ++k) tracker.update(scan({}, 0.1 * k), 0.1 * k);
  for (int k = 31; k <= 33; ++k) {  // rays over the cart's top, through the resting box's core, to a wall at x = 6
    std::vector<Vector3d> over;
    for (const double y : {0.1, 0.15, 0.2, 0.25})
      for (double z = 2.1; z <= 2.9; z += 0.2) over.emplace_back(6.0, y, z);
    const auto rays = scan(over, 0.1 * k);
    EXPECT_EQ(tracker.update(scan({}, 0.1 * k), 0.1 * k, nullptr, &rays).tracks.size(), 1u) << 0.1 * k;
  }
}

TEST(Tracker, ALowShapeBesideTheSensorIsNoWorker)
{
  // Close to the sensor the least height a worker's cluster needs follows the view down to worker_near_floor_m (0.35
  // m), no lower: a shape 0.3 m tall a quarter metre from the sensor is static evidence. Mutant caught: no floor
  mp::Tracker tracker{mp::PerceptionConfig{}};
  std::vector<Vector3d> low;
  for (double y = -0.2; y <= 0.2; y += 0.05)
    for (double z = 0.125; z < 0.43; z += 0.05) low.emplace_back(kSensor.x() + 0.25, y, z);
  const auto r = tracker.update(scan(low, 0.1), 0.1);
  EXPECT_TRUE(std::all_of(r.static_points.begin(), r.static_points.end(), [](bool b) { return b; }));
}

TEST(Tracker, APostHiddenForAMomentKeepsItsConfirmation)
{
  // A worker-sized post seen from 0.1 s, hidden from 1.1 to 1.7 s: a candidate is kept as long as the layer keeps a
  // streak (gap_s), so it turns static confirm_s after its first detection, as unhidden. Mutant caught: the candidate
  // dropped after 0.5 s (static only 2 s after it is seen again)
  mp::Tracker tracker{mp::PerceptionConfig{}};
  const Vector3d post(3.2, 0.0, 0.75), post_size(0.4, 0.4, 1.5);
  double turned = -1.0;
  for (int k = 1; k <= 45 && turned < 0.0; ++k) {
    const double t = 0.1 * k;
    const bool hidden = t > 1.05 && t < 1.75;
    const auto r = tracker.update(scan(hidden ? std::vector<Vector3d>{} : faces(post, post_size), t), t);
    if (!r.turned_static.empty()) turned = t;
  }
  EXPECT_NEAR(turned, 0.1 + mp::PerceptionConfig{}.confirm_s, 1e-9);
}

TEST(Tracker, ABirthWindowKeepsItsEdgeSample)
{
  // Detections at 0.7, 0.9, 1.0, 1.1 and 1.2 s (0.8 s missed; scan times 0.1 k, as elsewhere) are five within the 0.5 s
  // window, but 0.1 * 12 - 0.1 * 7 > 0.5 in floating point would evict 0.7 s (no birth at 1.2 s). Mutant
  // caught: the window's tolerance
  mp::Tracker tracker{mp::PerceptionConfig{}};
  const Vector3d start(3.25, -1.5, 0.9), velocity(0.0, 0.8, 0.0);
  bool born_at_end = false;
  for (const int k : {7, 9, 10, 11, 12}) {
    const double t = 0.1 * k;
    const auto r = tracker.update(scan(faces(walking(start, velocity, t), kWorker), t), t);
    if (k == 12) born_at_end = !r.tracks.empty();
  }
  EXPECT_TRUE(born_at_end);
}

TEST(Tracker, AFaceSeenFromAPassingRobotInjectsNoVelocity)
{
  // a standing worker seen from a robot driving past (the visible faces switch from its side to its front): its box
  // stays where it is, so no track is born. Mutant: the box at the returns' centroid
  mp::Tracker tracker{mp::PerceptionConfig{}};
  const Vector3d worker(3.0, 1.0, 0.9);
  for (int k = 1; k <= 20; ++k) {
    const double t = 0.1 * k;
    const Vector3d sensor(0.3 + 0.3 * t, -1.0 + 1.0 * t, 0.9);  // the robot passes at 1 m/s
    const auto r = tracker.update(scan(faces(worker, kWorker, sensor), t, sensor), t);
    EXPECT_TRUE(r.tracks.empty()) << "at " << t << " s";
  }
}

// a worker-sized detection that stood still for confirm_s is exported as a standing worker (the worker policy's input)
// for as long as it stands there; a pallet never is; once it walks off it is not. Mutants:
// every static record exported; exported after it stepped off
TEST(Tracker, ExportsStandingWorkerSizedStatics)
{
  mp::Tracker tracker{mp::PerceptionConfig{}};
  const Vector3d spot(3.25, -1.0, 0.9), velocity(0.0, 0.8, 0.0), pallet(3.4, 1.5, 0.5), pallet_size(1.2, 0.8, 1.0);
  bool born = false;
  for (int k = 1; k <= 60; ++k) {
    const double t = 0.1 * k;
    const Vector3d at = t <= 3.0 + 1e-9 ? spot : walking(spot, velocity, t - 3.0);
    std::vector<Vector3d> points = faces(at, kWorker);
    const auto low = faces(pallet, pallet_size);
    points.insert(points.end(), low.begin(), low.end());
    const auto r = tracker.update(scan(points, t), t);
    born = born || !r.tracks.empty();
    if (t < 0.1 + mp::PerceptionConfig{}.confirm_s - 1e-9) {
      EXPECT_TRUE(r.standing.empty()) << "a candidate until confirm_s, at " << t;
    } else if (t <= 3.0 + 1e-9) {
      ASSERT_EQ(r.standing.size(), 1u) << t;  // the worker; never the pallet
      EXPECT_EQ(r.standing.front().name, "stood/1");
      EXPECT_LT((r.standing.front().center.head<2>() - spot.head<2>()).norm(), 0.1);
      EXPECT_NEAR(r.standing.front().size.x(), 0.5, 1e-9);
      EXPECT_NEAR(r.standing.front().size.z(), 1.8, 1e-9);
      EXPECT_NEAR(r.standing.front().since, 0.1, 1e-9);
    } else if (!born) {
      // from the moment it steps off until its track is born (about a second) the planners would know nothing of a
      // worker they knew was there. It stays exported, at the place it is seen now. Mutants: withdrawn when a candidate
      // steps off the record; kept at the record's centre
      ASSERT_EQ(r.standing.size(), 1u) << "stepping off, at " << t;
      EXPECT_EQ(r.standing.front().name, "stood/1");
      EXPECT_LT((r.standing.front().center.head<2>() - at.head<2>()).norm(), 0.12) << t;
    } else {
      EXPECT_TRUE(r.standing.empty()) << "a track now, at " << t;  // the track speaks for it
    }
  }
  EXPECT_TRUE(born);
}

TEST(Tracker, AStandingWorkerHiddenForAMomentStaysStanding)
{
  // hidden for 0.5 s (the panel's shadow, another worker passing in front): still standing, no flicker for the policy;
  // unseen for track_coast_s its record is forgotten and it is exported no more
  mp::Tracker tracker{mp::PerceptionConfig{}};
  const Vector3d spot(3.25, -1.0, 0.9);
  for (int k = 1; k <= 60; ++k) {
    const double t = 0.1 * k;
    const bool hidden = (t > 3.0 + 1e-9 && t < 3.5 + 1e-9) || t > 4.0 + 1e-9;
    const auto r = tracker.update(scan(hidden ? std::vector<Vector3d>{} : faces(spot, kWorker), t), t);
    if (t > 2.2 && t < 4.0 + 1e-9) EXPECT_EQ(r.standing.size(), 1u) << t;
    if (t > 4.0 + mp::PerceptionConfig{}.track_coast_s + 0.1 + 1e-9) EXPECT_TRUE(r.standing.empty()) << t;
  }
}

TEST(Tracker, AStandingWorkerWhoShiftsALittleStaysStanding)
{
  // The worker settles 0.15 m from where its record was made (a step sideways, a partial view when it was first seen):
  // the same standing worker, exported for as long as it stands. Mutant: the export tied to the walk-off's 0.1 m radius
  // (it drops out after track_coast_s and never comes back)
  mp::Tracker tracker{mp::PerceptionConfig{}};
  const Vector3d spot(3.25, -1.0, 0.9), shifted(3.25, -0.85, 0.9);
  for (int k = 1; k <= 70; ++k) {
    const double t = 0.1 * k;
    const auto r = tracker.update(scan(faces(t <= 3.0 + 1e-9 ? spot : shifted, kWorker), t), t);
    EXPECT_TRUE(r.tracks.empty()) << t;
    if (t > 2.2) {
      ASSERT_EQ(r.standing.size(), 1u) << t;
      EXPECT_EQ(r.standing.front().name, "stood/1") << t;
    }
  }
}

TEST(Tracker, AStandingWorkerWhoMovesOverIsExportedWhereItIs)
{
  // the worker shuffles 0.4 m (still on its record's square, so no new candidate) and stands there: exported at the
  // place it is seen, for as long as it is seen. Mutants: the record's centre; dropped after track_coast_s
  mp::Tracker tracker{mp::PerceptionConfig{}};
  const Vector3d spot(3.25, -1.0, 0.9), edge(3.25, -0.6, 0.9);
  for (int k = 1; k <= 70; ++k) {
    const double t = 0.1 * k;
    const Vector3d at = t <= 3.0 + 1e-9 ? spot : edge;
    const auto r = tracker.update(scan(faces(at, kWorker), t), t);
    if (t > 2.2) {
      ASSERT_EQ(r.standing.size(), 1u) << t;
      EXPECT_LT((r.standing.front().center.head<2>() - at.head<2>()).norm(), 0.12) << t;
    }
  }
}

TEST(Tracker, AStandingWorkerWhoStepsAsideAndStopsStaysExported)
{
  // a worker who cuts in: it stands, steps 0.6 m into the robot's way and is held there. It
  // never becomes a track (it is not walking) and turns static only after confirm_s: without the export the planners
  // know nothing of it for two seconds. It is exported throughout, where it is. Mutant: withdrawn while it is a
  // candidate
  mp::Tracker tracker{mp::PerceptionConfig{}};
  const Vector3d spot(3.25, -1.0, 0.9), aside(3.25, -0.4, 0.9);
  for (int k = 1; k <= 80; ++k) {
    const double t = 0.1 * k;
    const double u = std::clamp((t - 3.0) / 0.6, 0.0, 1.0);  // 1 m/s for 0.6 s
    const Vector3d at = spot + u * (aside - spot);
    const auto r = tracker.update(scan(faces(at, kWorker), t), t);
    EXPECT_TRUE(r.tracks.empty()) << t;
    if (t > 2.2) {
      ASSERT_FALSE(r.standing.empty()) << t;
      double nearest = 1e9;
      for (const auto & w : r.standing) nearest = std::min(nearest, (w.center.head<2>() - at.head<2>()).norm());
      EXPECT_LT(nearest, 0.15) << t;
    }
  }
}

TEST(Tracker, AStandingWorkerWhoStepsAsideAndIsSeenPartlyStaysAWorker)
{
  // a worker known standing steps 0.6 m aside (a candidate born of its record) and is then seen only partly for three
  // scans (up close, behind the panel): the candidate is dropped and its returns become static evidence. That record is
  // still the worker's: seen whole again it is exported as standing, where it stands now. As a record that "never
  // stood", the worker would be an ordinary obstacle (0.05 m, no clearance) once its first record is forgotten. Mutant:
  // the record made as for any lost candidate
  mp::Tracker tracker{mp::PerceptionConfig{}};
  const Vector3d spot(3.25, -1.0, 0.9), aside(3.25, -0.4, 0.9), low_size(0.5, 0.5, 0.5);
  for (int k = 1; k <= 90; ++k) {
    const double t = 0.1 * k;
    const double u = std::clamp((t - 3.0) / 0.6, 0.0, 1.0);  // 1 m/s for 0.6 s
    const Vector3d at = spot + u * (aside - spot);
    const bool partly = k >= 37 && k <= 39;
    const Vector3d low(at.x(), at.y(), 0.25);
    const auto r = tracker.update(scan(partly ? faces(low, low_size) : faces(at, kWorker), t), t);
    EXPECT_TRUE(r.tracks.empty()) << t;
    if (t > 2.2) {
      ASSERT_FALSE(r.standing.empty()) << t;
      double nearest = 1e9;
      for (const auto & w : r.standing) nearest = std::min(nearest, (w.center.head<2>() - at.head<2>()).norm());
      EXPECT_LT(nearest, 0.15) << t;
    }
  }
}

TEST(Tracker, AWorkerSeenPartlyAsideHandsBackItsWholeHeightWhenItWalksOff)
{
  // a record made while the worker is seen only up to 0.5 m must not take its spot's height from those returns: seen
  // whole there, and then walking off, it would hand back the voxels up to 0.6 m only, and what it left above (to 1.8
  // m, the panel's height) would stay in the map. The spot has the height the worker was known to have
  mp::Tracker tracker{mp::PerceptionConfig{}};
  const Vector3d spot(3.25, -1.0, 0.9), aside(3.25, -0.4, 0.9), low_size(0.5, 0.5, 0.5), velocity(0.0, 0.8, 0.0);
  double top = -1.0, bottom = 1e9;
  for (int k = 1; k <= 110; ++k) {
    const double t = 0.1 * k;
    const double u = std::clamp((t - 3.0) / 0.6, 0.0, 1.0);
    const Vector3d at = t <= 7.0 + 1e-9 ? Vector3d(spot + u * (aside - spot)) : walking(aside, velocity, t - 7.0);
    const bool partly = k >= 37 && k <= 39;
    const Vector3d low(at.x(), at.y(), 0.25);
    const auto r = tracker.update(scan(partly ? faces(low, low_size) : faces(at, kWorker), t), t);
    for (const auto & w : r.walked_off)
      if (std::abs(0.5 * (w.lo.y() + w.hi.y()) - aside.y()) < 0.2) {
        top = std::max(top, w.hi.z());
        bottom = std::min(bottom, w.lo.z());
      }
  }
  EXPECT_GT(top, 1.7);
  EXPECT_LT(bottom, 0.2);
}

TEST(Tracker, ALostCandidatesRecordIsNotAStandingWorker)
{
  // a worker-sized shape seen for 1 s, then only its lowest half metre for three scans (no worker's cluster: the
  // candidate is dropped and its returns become static evidence, a record that never stood for confirm_s), then whole
  // again: detections on that record are static evidence and it is not exported (a limit: such a person is an ordinary
  // obstacle until it moves). Mutant: every static record exported
  mp::Tracker tracker{mp::PerceptionConfig{}};
  const Vector3d spot(3.25, -1.0, 0.9), low(3.25, -1.0, 0.25), low_size(0.5, 0.5, 0.5);
  for (int k = 1; k <= 70; ++k) {
    const double t = 0.1 * k;
    const bool partly = k >= 11 && k <= 13;
    const auto r = tracker.update(scan(partly ? faces(low, low_size) : faces(spot, kWorker), t), t);
    EXPECT_TRUE(r.standing.empty()) << t;
    EXPECT_TRUE(r.tracks.empty()) << t;
  }
}

TEST(Tracker, ThePipelineHandsStandingWorkersOn)
{
  auto p = pipeline();
  const Vector3d spot(3.25, -1.0, 0.9);
  std::size_t standing = 0;
  for (int k = 1; k <= 30; ++k) standing = p.update(at(0.1 * k, faces(spot, kWorker), static_cast<std::uint64_t>(k))).standing.size();
  EXPECT_EQ(standing, 1u);
}

TEST(Tracker, IsDeterministic)
{
  // two trackers given the same scans give the same tracks, bit for bit
  mp::Tracker a{mp::PerceptionConfig{}}, b{mp::PerceptionConfig{}};
  const Vector3d s1(3.25, -1.5, 0.9), v1(0.0, 0.8, 0.0), s2(5.0, 1.5, 0.9), v2(-0.3, -0.6, 0.0);
  for (int k = 1; k <= 30; ++k) {
    const double t = 0.1 * k;
    auto points = faces(walking(s1, v1, t), kWorker);
    const auto more = faces(walking(s2, v2, t), kWorker);
    points.insert(points.end(), more.begin(), more.end());
    const auto ra = a.update(scan(points, t), t), rb = b.update(scan(points, t), t);
    ASSERT_EQ(ra.tracks.size(), rb.tracks.size());
    for (std::size_t i = 0; i < ra.tracks.size(); ++i) {
      EXPECT_EQ(ra.tracks[i].name, rb.tracks[i].name);
      EXPECT_EQ(ra.tracks[i].center, rb.tracks[i].center);
      EXPECT_EQ(ra.tracks[i].velocity, rb.tracks[i].velocity);
    }
    EXPECT_EQ(ra.static_points, rb.static_points);
    if (k == 30) EXPECT_EQ(ra.tracks.size(), 2u);
  }
}

TEST(Tracker, RefusesAScanThatDoesNotEndLater)
{
  mp::Tracker tracker{mp::PerceptionConfig{}};
  tracker.update(scan({}, 1.0), 1.0);
  EXPECT_THROW(tracker.update(scan({}, 1.0), 1.0), std::invalid_argument);
  mp::PerceptionConfig bad;
  bad.track_coast_s = bad.track_coast_full_s;
  EXPECT_THROW(mp::Tracker{bad}, std::invalid_argument);
}

TEST(Tracker, DISABLED_TimePerScan)
{
  // the tracker's wall time per scan on a dense face (a shelf 2 m wide, 1.45 m tall, sampled every 1-2 cm) and a worker
  // beside it; run by hand (--gtest_also_run_disabled_tests)
  for (const double step : {0.03, 0.02, 0.01}) {
    std::vector<Vector3d> points;
    for (double y = -1.0; y < 1.0; y += step)
      for (double z = 0.1; z < 1.45; z += step) points.emplace_back(3.0, y, z);
    mp::Tracker tracker{mp::PerceptionConfig{}};
    std::vector<double> ms;
    for (int k = 1; k <= 60; ++k) {
      auto all = points;
      const auto worker = faces(walking(Vector3d(3.5, 1.6, 0.9), Vector3d(0.0, -0.5, 0.0), 0.1 * k), kWorker);
      all.insert(all.end(), worker.begin(), worker.end());
      const auto s = scan(all, 0.1 * k);
      const auto start = std::chrono::steady_clock::now();
      tracker.update(s, 0.1 * k);
      ms.push_back(1e3 * std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    }
    std::sort(ms.begin(), ms.end());
    std::printf("tracker: %zu returns a scan: p50 %.3f ms, p99 %.3f ms, max %.3f ms\n", points.size(), ms[30], ms[59], ms.back());
  }
}
