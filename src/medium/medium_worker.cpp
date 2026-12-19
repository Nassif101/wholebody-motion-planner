#include "wholebody/medium/medium_worker.hpp"

#include <chrono>
#include <exception>
#include <stdexcept>
#include <utility>

namespace wholebody::medium
{
MediumWorker::MediumWorker(MediumPlanner & planner, std::function<double()> clock)
: planner_(planner), clock_(std::move(clock))
{
  if (!clock_) throw std::invalid_argument("MediumWorker: a clock is needed");
  thread_ = std::thread([this] { run(); });
}

MediumWorker::~MediumWorker()
{
  {
    std::lock_guard<std::mutex> lock(mutex_);
    quit_ = true;
    request_.reset();
    if (running_) stop_flag_.store(true, std::memory_order_relaxed);
  }
  cv_.notify_all();
  thread_.join();
}

bool MediumWorker::busy() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return running_ || request_.has_value();
}

void MediumWorker::start(MediumRequest request)
{
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (running_ || request_) throw std::logic_error("MediumWorker::start: a request is running");
    if (result_ || error_) throw std::logic_error("MediumWorker::start: the last result has not been taken");
    request_ = std::move(request);
  }
  cv_.notify_all();
}

std::optional<MediumResult> MediumWorker::take()
{
  std::lock_guard<std::mutex> lock(mutex_);
  if (error_) {  // plan() threw on the worker: the loop gets it here, as it would have inline
    std::exception_ptr error = error_;
    error_ = nullptr;
    std::rethrow_exception(error);
  }
  std::optional<MediumResult> result = std::move(result_);
  result_.reset();
  return result;
}

void MediumWorker::stop()
{
  std::unique_lock<std::mutex> lock(mutex_);
  const bool had = running_ || request_.has_value();
  request_.reset();
  if (running_) {
    stop_flag_.store(true, std::memory_order_relaxed);
    cv_.wait(lock, [this] { return !running_; });
    stop_flag_.store(false, std::memory_order_relaxed);
  }
  result_.reset();
  error_ = nullptr;
  if (had) ++stopped_;
}

long MediumWorker::stopped() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return stopped_;
}

void MediumWorker::wait_idle()
{
  std::unique_lock<std::mutex> lock(mutex_);
  cv_.wait(lock, [this] { return !running_ && !request_; });
}

void MediumWorker::run()
{
  std::unique_lock<std::mutex> lock(mutex_);
  for (;;) {
    cv_.wait(lock, [this] { return quit_ || request_.has_value(); });
    if (quit_) return;
    MediumRequest request = std::move(*request_);
    request_.reset();
    running_ = true;
    lock.unlock();

    std::optional<MediumResult> done;
    std::exception_ptr error;
    planner_.set_stop_flag(&stop_flag_);
    try {
      const auto t0 = std::chrono::steady_clock::now();
      const PlanOutput & out = planner_.plan(request.t, request.state, request.rate, request.world);
      const double completed_at = clock_();
      const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      done = MediumResult{std::move(request), out, completed_at, wall_s};
    } catch (...) {
      error = std::current_exception();
    }
    planner_.set_stop_flag(nullptr);

    lock.lock();
    running_ = false;
    if (!stop_flag_.load(std::memory_order_relaxed)) {  // a stopped request's result (or error) is dropped
      result_ = std::move(done);
      error_ = error;
    }
    cv_.notify_all();
  }
}
}  // namespace wholebody::medium
