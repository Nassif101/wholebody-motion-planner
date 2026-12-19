// The stepper's real-time mode. The medium planner runs on a worker; a plan takes effect by the delivery rule
// (assumed delay: at the assumed delay or, when later, the cycle after it was ready, a miss; ready: the cycle after it
// was ready). A fresh start stops the running solve; the same goal on a new route waits for it and carries its plan, as
// lockstep does. A plant that skipped cycles (a late loop) moves the stepper's clock on.
#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <limits>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <thread>

#include "medium_support.hpp"
#include "wholebody/medium/closed_loop.hpp"
#include "wholebody/mpc/references.hpp"
#include "wholebody/mpc/build_controller.hpp"
#include "wholebody/known_map.hpp"

namespace
{
using namespace medium_test;

// The simulator's clock as the worker reads it when a plan is done: `value`, or, while held, blocked until released
// (the medium planner stays busy as long as the test wants).
struct TestClock
{
  std::mutex m;
  std::condition_variable cv;
  bool held = false;
  double value = 0.0;
  double read()
  {
    std::unique_lock<std::mutex> lock(m);
    cv.wait(lock, [this] { return !held; });
    return value;
  }
  void set(double v)
  {
    std::lock_guard<std::mutex> lock(m);
    value = v;
  }
  void hold()
  {
    std::lock_guard<std::mutex> lock(m);
    held = true;
  }
  void release(double v)
  {
    {
      std::lock_guard<std::mutex> lock(m);
      value = v;
      held = false;
    }
    cv.notify_all();
  }
};

// Releases a held clock when a test ends early (a failed ASSERT): the stepper's end would wait on a worker blocked in
// it.
struct ReleaseOnExit
{
  TestClock & clock;
  ~ReleaseOnExit() { clock.release(clock.value); }
};

// The kinematic plant that can skip cycles: the next step advances 1 + skip_next cycles (a late loop's newest state).
class SkippingPlant : public mpc::ClosedLoopPlant
{
public:
  SkippingPlant(const mpc::State & start, const mpc::Breakaway & breakaway) : inner_(start, breakaway) {}
  const mpc::State & state() const override { return inner_.state(); }
  const mpc::Control & executed() const override { return inner_.executed(); }
  bool at_rest() const override { return inner_.at_rest(); }
  void step(const mpc::Control & command, const mpc::CycleOutput & cycle, double t, double dt) override
  {
    advanced_ = 1 + skip_next;
    inner_.step(command, cycle, t, dt * static_cast<double>(advanced_));
    skip_next = 0;
  }
  long cycles_advanced() const override { return advanced_; }
  long skip_next = 0;

private:
  mpc::KinematicClosedLoop inner_;
  long advanced_ = 1;
};

struct Rig
{
  // 2.5 Hz with the assumed delay of 0.28 s; `budget` 30 (quick plans) or 0 with a 10 s cap (a long full multi-start)
  explicit Rig(int budget = 30)
  {
    medium_config.rate_hz = 2.5;
    medium_config.torque_dt = 0.48;
    mpc_config.medium_speed_index = mpc::MediumSpeedIndex::Arc;
    std::map<std::string, Joints> poses;
    for (const auto & item : payload().at("poses_rad").items()) poses[item.key()] = pose(item.key());
    medium = std::make_unique<medium::MediumPlanner>(
      problem(medium_config), medium::make_dense_solver(medium_config.qp_backend, medium::DenseQpOptions{medium_config.qp_tolerance}),
      poses, primitives().back().dims);
    medium->set_solve_cap_s(10.0);
    medium->set_iteration_budget(budget);
    options.timeout_s = 60.0;
    options.fixed_latency_s = 0.28;
    counts = std::make_shared<medium::RealtimeCounts>();
    options.realtime = medium::MediumRealtime{medium::DeliveryRule::AssumedDelay, [this] { return clock.read(); }, counts};
  }
  ~Rig() { clock.release(clock.value); }  // never leave the worker blocked in the clock

  std::unique_ptr<medium::ClosedLoopStepper> stepper(mpc::ClosedLoopPlant & plant)
  {
    return std::make_unique<medium::ClosedLoopStepper>(*mpc, *medium, mpc_config, posture, route, goal, plant, mpc::World{},
                                                    primitives(), options);
  }

  mpc::MpcConfig mpc_config = mpc::load_mpc_config(share() + "/config/wholebody_mpc.yaml");
  std::unique_ptr<mpc::Controller> mpc = mpc::build_controller(mpc_config, limits(), medium_test::urdf(), payload(), 50.0, false);
  mpc::PostureTargets posture =
    mpc::posture_targets(payload(), mpc_config.comfort_pose, mpc_config.posture_mode, mpc_config.tight_poses);
  medium::MediumConfig medium_config;
  std::unique_ptr<medium::MediumPlanner> medium;
  medium::ClosedLoopOptions options;
  std::shared_ptr<medium::RealtimeCounts> counts;
  TestClock clock;
  mpc::Route route = straight_route(0.0, 8.0);
  wb::XYYaw goal{8.0, 0.0, 0.0};
  mpc::State start = state(0.0, 0.0, 0.0, pose("carry"));
};

// Steps until the stepper's next cycle is at `t` (a cycle at exactly `t` not yet run).
void step_to(medium::ClosedLoopStepper & s, double t)
{
  while (s.time() < t - 1e-9) ASSERT_TRUE(s.step());
}

const medium::RealtimeEffect * effect_of(const medium::RealtimeCounts & c, uint64_t plan_id)
{
  for (const auto & e : c.effects)
    if (e.plan_id == plan_id) return &e;
  return nullptr;
}
}  // namespace

TEST(ClosedLoopRealtime, AssumedDelayRuleDeliversAtTheDelay)
{
  Rig rig;
  SkippingPlant plant(rig.start, rig.medium->problem().limits().breakaway);
  auto s = rig.stepper(plant);
  rig.clock.set(0.05);  // the first plan is ready 0.05 s after its request
  ASSERT_TRUE(s->step());  // t = 0: the request
  s->wait_medium_idle();
  step_to(*s, 0.30);
  ASSERT_FALSE(rig.counts->effects.empty());
  const auto & first = rig.counts->effects.front();
  EXPECT_NEAR(first.requested_at, 0.0, 1e-12);
  EXPECT_NEAR(first.took_effect_at, 0.28, 1e-9);
  EXPECT_EQ(rig.counts->misses, 0);
  EXPECT_EQ(rig.counts->requests, 1);
  ASSERT_EQ(rig.counts->latency_s.size(), 1u);
  EXPECT_NEAR(rig.counts->latency_s.front(), 0.05, 1e-12);
}

TEST(ClosedLoopRealtime, AssumedDelayRuleCountsALatePlan)
{
  Rig rig;
  SkippingPlant plant(rig.start, rig.medium->problem().limits().breakaway);
  auto s = rig.stepper(plant);
  rig.clock.set(0.31);  // ready after the assumed 0.28 s: a miss, in effect at the next cycle
  ASSERT_TRUE(s->step());
  s->wait_medium_idle();
  step_to(*s, 0.36);
  ASSERT_FALSE(rig.counts->effects.empty());
  EXPECT_NEAR(rig.counts->effects.front().took_effect_at, 0.32, 1e-9);
  EXPECT_EQ(rig.counts->misses, 1);
}

TEST(ClosedLoopRealtime, ReadyRuleDeliversAtCompletion)
{
  Rig rig;
  rig.options.realtime->rule = medium::DeliveryRule::Ready;
  SkippingPlant plant(rig.start, rig.medium->problem().limits().breakaway);
  auto s = rig.stepper(plant);
  rig.clock.set(0.05);
  ASSERT_TRUE(s->step());
  s->wait_medium_idle();
  step_to(*s, 0.12);
  ASSERT_FALSE(rig.counts->effects.empty());
  EXPECT_NEAR(rig.counts->effects.front().took_effect_at, 0.06, 1e-9);
  EXPECT_EQ(rig.counts->misses, 0);
}

TEST(ClosedLoopRealtime, BusyTickStartsLate)
{
  Rig rig;
  SkippingPlant plant(rig.start, rig.medium->problem().limits().breakaway);
  auto s = rig.stepper(plant);
  ReleaseOnExit release{rig.clock};
  rig.clock.hold();  // the first solve stays busy past the next tick (0.4 s)
  ASSERT_TRUE(s->step());
  step_to(*s, 0.46);  // the tick at 0.40 finds the medium planner busy
  EXPECT_EQ(rig.counts->requests, 1);
  EXPECT_EQ(rig.counts->late_requests, 1);
  rig.clock.release(0.45);
  s->wait_medium_idle();
  ASSERT_TRUE(s->step());  // 0.46: the first result is taken (a miss: in effect now) and the owed request starts
  EXPECT_EQ(rig.counts->requests, 2);
  ASSERT_EQ(rig.counts->effects.size(), 1u);
  EXPECT_NEAR(rig.counts->effects.front().took_effect_at, 0.46, 1e-9);
  EXPECT_EQ(rig.counts->misses, 1);
  s->wait_medium_idle();
  step_to(*s, 0.80);
  EXPECT_EQ(rig.counts->requests, 2) << "the owed request is the tick's, not one more";
}

TEST(ClosedLoopRealtime, NewGoalStopsTheSolve)
{
  Rig rig(0);  // a long full multi-start
  SkippingPlant plant(rig.start, rig.medium->problem().limits().breakaway);
  auto s = rig.stepper(plant);
  ASSERT_TRUE(s->step());  // the request runs
  ASSERT_TRUE(s->medium_busy());
  const auto t0 = std::chrono::steady_clock::now();
  s->adopt_route(straight_route(0.0, 6.0), {6.0, 0.0, 0.0}, 2, true);
  EXPECT_LT(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), 0.05);
  EXPECT_EQ(rig.counts->stopped, 1);
  EXPECT_FALSE(s->medium_busy());
  s->wait_medium_idle();
  step_to(*s, 0.40);
  for (const auto & e : rig.counts->effects) EXPECT_EQ(e.route_id, 2u) << "no plan of the old goal takes effect";
}

TEST(ClosedLoopRealtime, SameGoalChangeWaitsAndCarries)
{
  Rig rig;
  SkippingPlant plant(rig.start, rig.medium->problem().limits().breakaway);
  auto s = rig.stepper(plant);
  ReleaseOnExit release{rig.clock};
  rig.clock.hold();
  ASSERT_TRUE(s->step());  // t = 0: the request (held busy)
  ASSERT_TRUE(s->step());  // t = 0.02
  s->adopt_route(straight_route(0.0, 8.0), rig.goal, 2, false);  // the same goal on a new route at t = 0.04
  EXPECT_EQ(rig.counts->deferred_changes, 1);
  EXPECT_EQ(s->route_id(), 2u) << "the MPC's side changes at once";
  step_to(*s, 0.10);
  EXPECT_TRUE(rig.counts->effects.empty()) << "nothing is carried while the solve runs";
  rig.clock.release(0.05);
  s->wait_medium_idle();
  step_to(*s, 0.30);
  const uint64_t carried = rig.medium->last_plan().plan_id;
  const auto * e = effect_of(*rig.counts, carried);
  ASSERT_NE(e, nullptr) << "the carried plan took effect";
  EXPECT_EQ(e->route_id, 2u);
  EXPECT_NEAR(e->took_effect_at, 0.28, 1e-9) << "lockstep's carry: after the plan it carries";
}

TEST(ClosedLoopRealtime, FreshStartDropsADeferredChange)
{
  Rig rig(0);
  SkippingPlant plant(rig.start, rig.medium->problem().limits().breakaway);
  auto s = rig.stepper(plant);
  ASSERT_TRUE(s->step());
  ASSERT_TRUE(s->medium_busy());
  s->adopt_route(straight_route(0.0, 8.0), rig.goal, 2, false);  // deferred
  s->adopt_route(straight_route(0.0, 6.0), {6.0, 0.0, 0.0}, 3, true);  // a new goal: stop, drop the deferred change
  EXPECT_EQ(rig.counts->deferred_changes, 1);
  EXPECT_EQ(rig.counts->stopped, 1);
  s->wait_medium_idle();
  step_to(*s, 0.60);
  for (const auto & e : rig.counts->effects) EXPECT_EQ(e.route_id, 3u);
}

TEST(ClosedLoopRealtime, SkipAdvancesTheClock)
{
  Rig rig;
  SkippingPlant plant(rig.start, rig.medium->problem().limits().breakaway);
  auto s = rig.stepper(plant);
  rig.clock.set(0.05);
  ASSERT_TRUE(s->step());
  s->wait_medium_idle();
  step_to(*s, 0.38);
  EXPECT_EQ(rig.counts->requests, 1);
  plant.skip_next = 2;  // the cycle at 0.38 is late: the next state is at 0.44, the tick at 0.40 inside the skip
  ASSERT_TRUE(s->step());
  EXPECT_NEAR(s->time(), 0.44, 1e-9);
  EXPECT_EQ(rig.counts->skipped_cycles, 2);
  rig.clock.set(0.47);
  ASSERT_TRUE(s->step());  // 0.44: the missed tick's request
  EXPECT_EQ(rig.counts->requests, 2);
  s->wait_medium_idle();
  ASSERT_TRUE(s->step());  // 0.46: no second request (no catch-up burst)
  ASSERT_TRUE(s->step());
  EXPECT_EQ(rig.counts->requests, 2);
}

TEST(ClosedLoopRealtime, LongSkipDoesNotBurst)
{
  // a skip across two ticks (0.40, 0.80): one request when the loop is back, no second tick right after it
  Rig rig;
  SkippingPlant plant(rig.start, rig.medium->problem().limits().breakaway);
  auto s = rig.stepper(plant);
  ReleaseOnExit release{rig.clock};
  rig.clock.set(0.05);
  ASSERT_TRUE(s->step());
  s->wait_medium_idle();
  step_to(*s, 0.38);
  plant.skip_next = 30;  // 0.38 -> 1.00
  ASSERT_TRUE(s->step());
  EXPECT_NEAR(s->time(), 1.00, 1e-9);
  EXPECT_EQ(rig.counts->skipped_cycles, 30);
  rig.clock.hold();        // the next request stays busy
  ASSERT_TRUE(s->step());  // 1.00: the request
  ASSERT_TRUE(s->step());  // 1.02
  ASSERT_TRUE(s->step());  // 1.04
  EXPECT_EQ(rig.counts->requests, 2);
  EXPECT_EQ(rig.counts->late_requests, 0) << "no tick owed from inside the skip";
}

TEST(ClosedLoopRealtime, SkipAdvancesTheHoldProfile)
{
  // a hold that began with the arm moving: after a skip, the next hold tick sends what a twin without the skip sends at
  // the same time (the checked stop follows the time that passed)
  const auto hold_command_at_006 = [](long skip) {
    Rig rig;
    rig.options.initial_command(2) = 0.8;  // the arm's first joint (base v, omega, then the six joints)
    SkippingPlant plant(rig.start, rig.medium->problem().limits().breakaway);
    auto s = rig.stepper(plant);
    plant.skip_next = skip;  // the first hold tick moves the clock 1 + skip cycles
    while (s->time() < 0.06 - 1e-9) s->step_holding();
    s->step_holding();  // the tick at 0.06
    return mpc::Control(s->last_command());
  };
  const mpc::Control skipped = hold_command_at_006(2), twin = hold_command_at_006(0);
  ASSERT_GT(twin.tail<6>().norm(), 1e-6) << "the arm still brakes at 0.06 (else the test shows nothing)";
  EXPECT_LT((skipped.tail<6>() - twin.tail<6>()).norm(), 1e-12);
}

TEST(ClosedLoopRealtime, RouteUpdateWhileBusyIsDeferred)
{
  // step()'s own route update (a route planner's replans) while the medium planner solves: deferred, then the carry at lockstep's
  // time
  Rig rig;
  rig.options.route_update_period_s = 0.1;
  SkippingPlant plant(rig.start, rig.medium->problem().limits().breakaway);
  auto s = rig.stepper(plant);
  ReleaseOnExit release{rig.clock};
  rig.clock.hold();
  ASSERT_TRUE(s->step());  // 0: the request, held busy
  step_to(*s, 0.12);       // the update at 0.10 finds the medium planner busy
  EXPECT_EQ(rig.counts->deferred_changes, 1);
  EXPECT_TRUE(rig.counts->effects.empty());
  rig.clock.release(0.05);
  s->wait_medium_idle();
  step_to(*s, 0.30);
  const uint64_t carried = rig.medium->last_plan().plan_id;
  const auto * e = effect_of(*rig.counts, carried);
  ASSERT_NE(e, nullptr) << "the carried plan took effect";
  EXPECT_EQ(e->route_id, s->route_id());
  EXPECT_NEAR(e->took_effect_at, 0.28, 1e-9);
}

TEST(ClosedLoopRealtime, SkipAcrossTheDeadlineTimesOut)
{
  Rig rig;
  rig.options.timeout_s = 0.1;
  SkippingPlant plant(rig.start, rig.medium->problem().limits().breakaway);
  auto s = rig.stepper(plant);
  plant.skip_next = 10;
  ASSERT_TRUE(s->step());  // t = 0, the next state at 0.22
  EXPECT_NEAR(s->time(), 0.22, 1e-9);
  EXPECT_FALSE(s->step());
  EXPECT_TRUE(s->timed_out());
}

TEST(ClosedLoopRealtime, RefusesWhatItCannotRun)
{
  {
    Rig rig;
    rig.options.fixed_latency_s = std::numeric_limits<double>::quiet_NaN();
    SkippingPlant plant(rig.start, rig.medium->problem().limits().breakaway);
    EXPECT_THROW(rig.stepper(plant), std::invalid_argument);
  }
  {
    Rig rig;
    rig.options.realtime->clock = nullptr;
    SkippingPlant plant(rig.start, rig.medium->problem().limits().breakaway);
    EXPECT_THROW(rig.stepper(plant), std::invalid_argument);
  }
}

TEST(ClosedLoopRealtime, EndMediumStopsARunningSolveAndCountsAFinishedOne)
{
  // the run's end: a running solve is stopped and counted, a finished one counted, twice is once
  {
    Rig rig(0);  // a long full multi-start
    SkippingPlant plant(rig.start, rig.medium->problem().limits().breakaway);
    auto s = rig.stepper(plant);
    ASSERT_TRUE(s->step());
    ASSERT_TRUE(s->medium_busy());
    s->end_medium();
    EXPECT_FALSE(s->medium_busy());
    EXPECT_EQ(rig.counts->stopped, 1);
    s->end_medium();
    EXPECT_EQ(rig.counts->stopped, 1) << "idempotent";
  }
  {
    Rig rig;
    SkippingPlant plant(rig.start, rig.medium->problem().limits().breakaway);
    auto s = rig.stepper(plant);
    rig.clock.set(0.05);
    ASSERT_TRUE(s->step());
    s->wait_medium_idle();  // finished, not taken
    s->end_medium();
    EXPECT_EQ(rig.counts->stopped, 0);
    ASSERT_EQ(rig.counts->latency_s.size(), 1u) << "the finished result counts";
    EXPECT_NEAR(rig.counts->latency_s.front(), 0.05, 1e-12);
  }
}
