// The medium planner's stop flag and the worker thread that runs a request while the loop goes on. The worker must
// compute exactly what the planner computes inline; a stop ends a running solve within one SCP iteration and drops its
// result.
#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <thread>

#include "wholebody/medium/medium_worker.hpp"
#include "wholebody/medium/planner.hpp"
#include "medium_support.hpp"

namespace
{
using namespace medium_test;
using Clock = std::chrono::steady_clock;

medium::MediumConfig config(int parallel_seeds = 1)
{
  medium::MediumConfig c;
  c.parallel_seeds = parallel_seeds;
  c.torque_dt = 0.48;    // fewer torque rows, as test_planner's behaviour tests
  c.solve_cap_s = 10.0;  // no cap: a solve ends by its budget, its iterations or a stop
  return c;
}

medium::MediumPlanner planner(int iteration_budget, int parallel_seeds = 1, bool with_route = true)
{
  const medium::MediumConfig c = config(parallel_seeds);
  std::map<std::string, Joints> poses;
  for (const auto & item : payload().at("poses_rad").items()) poses[item.key()] = pose(item.key());
  const Eigen::Vector3d half = primitives().back().dims;  // the payload box, appended last (half extents)
  medium::MediumPlanner p(problem(c), medium::make_dense_solver(c.qp_backend, medium::DenseQpOptions{c.qp_tolerance}), poses, half);
  p.set_iteration_budget(iteration_budget);
  if (with_route) p.set_route(straight_route(0.0, 4.0), {4.0, 0.0, 0.0}, 1);
  return p;
}

mpc::World door_world()
{
  // a wall beside the route with a gap the panel must swing through: a full multi-start with several seeds
  return world_of({{"wall", Eigen::Vector3d(1.6, 1.225, 1.0), Eigen::Vector3d(0.2, 1.55, 2.0), 0.0}});
}

medium::MediumRequest request(double t)
{
  return {t, state(0, 0, 0, pose("carry")), Eigen::Matrix<double, 9, 1>::Zero(), door_world()};
}

double seconds_since(Clock::time_point t0) { return std::chrono::duration<double>(Clock::now() - t0).count(); }
}  // namespace

TEST(MediumWorker, ResultEqualsInlinePlan)
{
  auto inline_planner = planner(30);
  auto worked_planner = planner(30);
  medium::MediumWorker worker(worked_planner, [] { return 7.5; });
  for (int cycle = 0; cycle < 2; ++cycle) {  // a full multi-start, then the incumbent's cycle
    const medium::MediumRequest r = request(0.4 * cycle);
    const medium::PlanOutput expected = inline_planner.plan(r.t, r.state, r.rate, r.world);
    worker.start(r);
    worker.wait_idle();
    const auto result = worker.take();
    ASSERT_TRUE(result.has_value()) << "cycle " << cycle;
    const medium::PlanOutput & out = result->out;
    EXPECT_EQ(out.plan_id, expected.plan_id);
    EXPECT_EQ(out.status, expected.status);
    EXPECT_EQ(out.seed, expected.seed);
    EXPECT_EQ(out.cost, expected.cost);
    EXPECT_EQ(out.capped, expected.capped);
    EXPECT_EQ(out.deadline_cut, expected.deadline_cut);
    EXPECT_EQ(out.feasible_mpc, expected.feasible_mpc);
    EXPECT_EQ(out.splice_s, expected.splice_s);
    EXPECT_EQ(out.planned_at, expected.planned_at);
    EXPECT_FALSE(out.stopped);
    ASSERT_EQ(out.samples.size(), expected.samples.size());
    for (size_t i = 0; i < out.samples.size(); ++i) {
      EXPECT_EQ(out.samples[i].x, expected.samples[i].x);
      EXPECT_EQ(out.samples[i].y, expected.samples[i].y);
      EXPECT_EQ(out.samples[i].yaw, expected.samples[i].yaw);
      EXPECT_EQ(out.samples[i].q, expected.samples[i].q);
      EXPECT_EQ(out.samples[i].t, expected.samples[i].t);
    }
    EXPECT_EQ(result->completed_at, 7.5);
    EXPECT_EQ(result->request.t, r.t);
    EXPECT_GT(result->wall_s, 0.0);
    EXPECT_FALSE(worker.take().has_value()) << "a result is taken once";
  }
}

TEST(MediumWorker, StopFlagSetBeforeThePlanEndsTheCycleAtOnce)
{
  auto p = planner(0);
  std::atomic<bool> stop{true};
  p.set_stop_flag(&stop);
  const medium::MediumRequest r = request(0.0);
  const auto t0 = Clock::now();
  const medium::PlanOutput & out = p.plan(r.t, r.state, r.rate, r.world);
  EXPECT_LT(seconds_since(t0), 0.05);
  EXPECT_TRUE(out.stopped);
  EXPECT_TRUE(out.capped);
  p.set_stop_flag(nullptr);
  const medium::PlanOutput & again = p.plan(0.4, r.state, r.rate, r.world);
  EXPECT_FALSE(again.stopped) << "without the flag the planner plans as before";
}

namespace
{
void expect_stop_within_one_iteration(medium::MediumPlanner & p)
{
  medium::MediumWorker worker(p, [] { return 0.0; });
  worker.start(request(0.0));
  std::this_thread::sleep_for(std::chrono::milliseconds(5));
  ASSERT_TRUE(worker.busy()) << "the solve must still run when it is stopped";
  const auto t0 = Clock::now();
  worker.stop();
  EXPECT_LT(seconds_since(t0), 0.05);
  EXPECT_FALSE(worker.busy());
  EXPECT_EQ(worker.stopped(), 1);
  EXPECT_FALSE(worker.take().has_value()) << "a stopped solve is never delivered";
  // the planner works after a stop
  worker.start(request(0.4));
  worker.wait_idle();
  const auto result = worker.take();
  ASSERT_TRUE(result.has_value());
  EXPECT_FALSE(result->out.stopped);
}
}  // namespace

TEST(MediumWorker, StopEndsTheSolveWithinOneIteration)
{
  auto p = planner(0);  // no budget, a 10 s cap: the full multi-start runs every seed to its iterations
  expect_stop_within_one_iteration(p);
}

TEST(MediumWorker, StopEndsTheSeedWorkersSolveWithinOneIteration)
{
  auto p = planner(0, 2);  // parallel_seeds 2: the stop reaches the pool's lanes
  expect_stop_within_one_iteration(p);
}

TEST(MediumWorker, NotBusyOnceDoneButStartsOnlyAfterTake)
{
  auto p = planner(30);
  medium::MediumWorker worker(p, [] { return 1.0; });
  worker.start(request(0.0));
  worker.wait_idle();
  EXPECT_FALSE(worker.busy()) << "done: not busy, its result waits";
  EXPECT_THROW(worker.start(request(0.4)), std::logic_error) << "the result must be taken first";
  ASSERT_TRUE(worker.take().has_value());
  worker.start(request(0.4));
  worker.wait_idle();
  EXPECT_TRUE(worker.take().has_value());
}

TEST(MediumWorker, TakeRethrowsWhatPlanThrew)
{
  auto p = planner(30, 1, false);  // no route: plan() throws std::logic_error
  medium::MediumWorker worker(p, [] { return 0.0; });
  worker.start(request(0.0));
  worker.wait_idle();
  EXPECT_THROW(worker.take(), std::logic_error);
  EXPECT_FALSE(worker.take().has_value()) << "rethrown once";
  p.set_route(straight_route(0.0, 4.0), {4.0, 0.0, 0.0}, 1);  // the worker is idle: the loop may change the planner
  worker.start(request(0.4));
  worker.wait_idle();
  EXPECT_TRUE(worker.take().has_value());
}

TEST(MediumWorker, StartWhileBusyThrows)
{
  auto p = planner(0);
  medium::MediumWorker worker(p, [] { return 0.0; });
  worker.start(request(0.0));
  EXPECT_THROW(worker.start(request(0.4)), std::logic_error);
  worker.stop();
}

TEST(MediumWorker, DestroyedWhileBusyJoins)
{
  auto p = planner(0);
  Clock::time_point t0;
  {
    medium::MediumWorker worker(p, [] { return 0.0; });
    worker.start(request(0.0));
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    ASSERT_TRUE(worker.busy()) << "the solve must run when the worker is destroyed";
    t0 = Clock::now();
  }
  EXPECT_LT(seconds_since(t0), 0.05);
}
