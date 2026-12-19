#pragma once
// The medium planner on a thread of its own. The loop hands a request over (start) and goes on; the worker runs
// MediumPlanner::plan on it and keeps the result, with the clock's value when plan() returned, until the loop takes it.
// While a request runs only the worker calls the planner: the loop changes the planner only while the worker is idle,
// or after stop(), which ends the running solve within one SCP iteration (the planner's stop flag) and drops its
// result.
#include <atomic>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <optional>
#include <thread>

#include "wholebody/medium/planner.hpp"

namespace wholebody::medium
{
// What the planner gets: the cycle's time, the plant's state and rate, and the world to plan in (the request's own
// copy).
struct MediumRequest
{
  double t = 0.0;
  mpc::State state = mpc::State::Zero();
  Eigen::Matrix<double, 9, 1> rate = Eigen::Matrix<double, 9, 1>::Zero();
  mpc::World world;
};

struct MediumResult
{
  MediumRequest request;
  PlanOutput out;             // MediumPlanner::last_plan() as plan() returned it
  double completed_at = 0.0;  // the clock's value when plan() returned (the simulator's time in the real-time mode)
  double wall_s = 0.0;        // plan()'s wall time
};

class MediumWorker
{
public:
  // `planner` outlives the worker; `clock` is read on the worker's thread when a plan is done.
  MediumWorker(MediumPlanner & planner, std::function<double()> clock);
  ~MediumWorker();  // stop(), then the thread joins
  MediumWorker(const MediumWorker &) = delete;
  MediumWorker & operator=(const MediumWorker &) = delete;

  // A request waits or runs. False as soon as it is done, while its result (or error) still waits for take(): a caller
  // that finds the worker not busy takes the result before it starts another request or changes the planner (an idle
  // worker cannot finish anything between busy() and take()).
  bool busy() const;
  // Hands a request over. std::logic_error while busy or while a finished result has not been taken.
  void start(MediumRequest request);
  // The finished result, once; nullopt while busy or with nothing finished. Never blocks. Rethrows the exception
  // plan() threw, once.
  std::optional<MediumResult> take();
  // Ends the running solve within one SCP iteration and waits for it; drops a waiting request and any result not taken
  // (take it first to keep it). Counted in stopped() when a request was waiting or running. Returns at once when
  // idle. A stop leaves the planner as a capped cycle does: the caller starts afresh (set_route(..., true)).
  void stop();
  long stopped() const;
  // Blocks until no request waits or runs; its result may then wait for take() (tests).
  void wait_idle();

private:
  void run();

  MediumPlanner & planner_;
  std::function<double()> clock_;
  std::atomic<bool> stop_flag_{false};
  mutable std::mutex mutex_;
  std::condition_variable cv_;
  std::optional<MediumRequest> request_;  // handed over, not yet picked up by the thread
  std::optional<MediumResult> result_;    // finished, not yet taken
  std::exception_ptr error_;              // plan() threw: take() rethrows it
  bool running_ = false;                  // the thread runs a request
  bool quit_ = false;
  long stopped_ = 0;
  std::thread thread_;
};
}  // namespace wholebody::medium
