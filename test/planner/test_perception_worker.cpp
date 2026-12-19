// The perception on a thread of its own: every scan is processed, in order, with the result the perception computes
// inline, stamped with the clock when it is done; an error reaches the caller once and ends the work.
#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <memory>

#include "hull_footprint/projection.hpp"
#include "wholebody/mpc/model.hpp"
#include "wholebody/mpc/payload.hpp"
#include "wholebody/planner/perception_worker.hpp"

#include "planner_support.hpp"
#include "scan_support.hpp"

namespace wb = wholebody;
namespace wp = wholebody::perception;
using planner_support::setup;

namespace
{
// Two seconds of scans (20 at 10 Hz) from a robot standing in the yard while a person-sized column walks across 3 m
// ahead; the yard's walls are known.
struct Scans
{
  std::vector<wb::routing::LidarObservation> observations;
  Scans()
  {
    const Eigen::Isometry3d mount = scan_support::mount(setup().urdf());
    const wb::mpc::State x = planner_support::carry_at(0.0, 0.0, 0.0);
    for (int k = 1; k <= 20; ++k) {
      const double t = 0.1 * k;
      auto seen = planner_support::yard();
      seen.push_back({"walker", {3.0, -1.0 + 1.0 * t, 0.85}, {0.5, 0.5, 1.7}});
      observations.push_back(scan_support::cast(k, t, x, mount, seen));
    }
  }
  // the perception as the planner builds it, without a route grid
  std::unique_ptr<wp::Perception> perception() const
  {
    const wp::PerceptionConfig pc;
    std::array<std::string, 6> joints;
    for (int i = 0; i < 6; ++i) joints[i] = wb::mpc::kArmJoints[i];
    auto kinematics = std::make_shared<const hull_footprint::FootprintProjector>(
      setup().urdf(), wb::mpc::payload_from_json(setup().payload()));
    return std::make_unique<wp::Perception>(
      pc, wp::SelfFilter(setup().primitives(), std::move(kinematics), joints, pc.self_tolerance_m),
      wp::MapSubtraction(planner_support::yard(), pc.map_tolerance_m), nullptr);
  }
};

const Scans & scans()
{
  static const Scans s;
  return s;
}
}  // namespace

TEST(PerceptionWorker, KeepsScanOrderAndComputesWhatTheInlinePerceptionDoes)
{
  const Scans & s = scans();
  auto inline_perception = s.perception();
  wb::planner::PerceptionWorker worker(s.perception(), [] { return 5.0; });
  for (const auto & o : s.observations) worker.push(o);  // all at once: a burst, none dropped
  worker.wait_idle();
  const auto results = worker.take();
  ASSERT_EQ(results.size(), s.observations.size());
  bool perceived_something = false;
  for (std::size_t i = 0; i < results.size(); ++i) {
    const wp::PerceptionUpdate expected = inline_perception->update(s.observations[i]);
    const wp::PerceptionUpdate & got = results[i].update;
    EXPECT_EQ(got.t_scan_end, expected.t_scan_end) << "scan " << i;
    EXPECT_EQ(got.self_removed, expected.self_removed) << "scan " << i;
    EXPECT_EQ(got.known_removed, expected.known_removed) << "scan " << i;
    EXPECT_EQ(got.unexplained, expected.unexplained) << "scan " << i;
    ASSERT_EQ(got.boxes.size(), expected.boxes.size()) << "scan " << i;
    for (std::size_t b = 0; b < got.boxes.size(); ++b) {
      EXPECT_EQ(got.boxes[b].name, expected.boxes[b].name);
      EXPECT_EQ(got.boxes[b].box.lo, expected.boxes[b].box.lo);
      EXPECT_EQ(got.boxes[b].box.hi, expected.boxes[b].box.hi);
    }
    ASSERT_EQ(got.tracks.size(), expected.tracks.size()) << "scan " << i;
    for (std::size_t k = 0; k < got.tracks.size(); ++k) {
      EXPECT_EQ(got.tracks[k].name, expected.tracks[k].name);
      EXPECT_EQ(got.tracks[k].center, expected.tracks[k].center);
    }
    perceived_something = perceived_something || !got.boxes.empty() || !got.tracks.empty() || got.unexplained > 0;
    EXPECT_EQ(results[i].completed_at, 5.0);
  }
  EXPECT_TRUE(perceived_something) << "the scans must hold something to perceive (else the comparison shows little)";
  EXPECT_GE(worker.queue_max(), 1u);
  EXPECT_TRUE(worker.take().empty()) << "taken once";
}

TEST(PerceptionWorker, DestroyedWhileBusyJoins)
{
  const Scans & s = scans();
  std::chrono::steady_clock::time_point t0;
  {
    wb::planner::PerceptionWorker worker(s.perception(), [] { return 0.0; });
    for (const auto & o : s.observations) worker.push(o);
    t0 = std::chrono::steady_clock::now();
  }
  EXPECT_LT(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), 1.0);
}

TEST(PerceptionWorker, StampsCompletionAfterTheUpdate)
{
  // the ready time is read when the update is done, not before: what counts as late depends on it
  const Scans & s = scans();
  const auto wall = [] {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  };
  wb::planner::PerceptionWorker worker(s.perception(), wall);
  const double pushed = wall();
  worker.push(s.observations.front());
  worker.wait_idle();
  const auto results = worker.take();
  ASSERT_EQ(results.size(), 1u);
  EXPECT_GE(results.front().completed_at, pushed + results.front().update.compute_s - 1e-6);
}

TEST(PerceptionWorker, TakeRethrowsAndTheWorkerStops)
{
  // an update that throws (here: a scan older than the one before) reaches the caller at every take from then on: the
  // perception has ended, and a caller that goes on must not take that for "nothing new". What waited, what had
  // finished and what comes after is dropped (the tracker's order is broken)
  const Scans & s = scans();
  wb::planner::PerceptionWorker worker(s.perception(), [] { return 0.0; });
  worker.push(s.observations[1]);
  worker.push(s.observations[0]);  // does not end after the one before
  worker.wait_idle();
  EXPECT_THROW(worker.take(), std::invalid_argument);
  EXPECT_THROW(worker.take(), std::invalid_argument) << "the failure stays";
  worker.push(s.observations[2]);
  worker.wait_idle();
  EXPECT_THROW(worker.take(), std::invalid_argument) << "nothing is processed after the error";
}

TEST(PerceptionWorker, NeedsAPerceptionAndAClock)
{
  EXPECT_THROW(wb::planner::PerceptionWorker(nullptr, [] { return 0.0; }), std::invalid_argument);
  EXPECT_THROW(wb::planner::PerceptionWorker(scans().perception(), nullptr), std::invalid_argument);
}
