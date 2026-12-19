#include "wholebody/planner/perception_worker.hpp"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace wholebody::planner
{
PerceptionWorker::PerceptionWorker(std::unique_ptr<perception::Perception> perception, std::function<double()> clock)
: perception_(std::move(perception)), clock_(std::move(clock))
{
  if (!perception_ || !clock_) throw std::invalid_argument("PerceptionWorker: a perception and a clock are needed");
  thread_ = std::thread([this] { run(); });
}

PerceptionWorker::~PerceptionWorker()
{
  {
    std::lock_guard<std::mutex> lock(mutex_);
    quit_ = true;
    queue_.clear();
  }
  cv_.notify_all();
  thread_.join();
}

void PerceptionWorker::push(routing::LidarObservation observation)
{
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (error_) return;  // an update threw: the tracker's order is broken, nothing more is processed
    queue_.push_back(std::move(observation));
    queue_max_ = std::max(queue_max_, queue_.size() + (running_ ? 1 : 0));
  }
  cv_.notify_all();
}

std::vector<PerceptionResult> PerceptionWorker::take()
{
  std::lock_guard<std::mutex> lock(mutex_);
  if (error_) std::rethrow_exception(error_);
  std::vector<PerceptionResult> out = std::move(done_);
  done_.clear();
  return out;
}

std::size_t PerceptionWorker::queue_max() const
{
  std::lock_guard<std::mutex> lock(mutex_);
  return queue_max_;
}

void PerceptionWorker::wait_idle()
{
  std::unique_lock<std::mutex> lock(mutex_);
  cv_.wait(lock, [this] { return !running_ && queue_.empty(); });
}

void PerceptionWorker::run()
{
  std::unique_lock<std::mutex> lock(mutex_);
  for (;;) {
    cv_.wait(lock, [this] { return quit_ || !queue_.empty(); });
    if (quit_) return;
    const routing::LidarObservation next = std::move(queue_.front());
    queue_.pop_front();
    running_ = true;
    lock.unlock();
    PerceptionResult result;
    std::exception_ptr error;
    try {
      result.update = perception_->update(next);
      result.completed_at = clock_();
    } catch (...) {
      error = std::current_exception();
    }
    lock.lock();
    running_ = false;
    if (error) {  // the planner hears it at every take() from now on; the rest is dropped
      error_ = error;
      queue_.clear();
      done_.clear();
    } else {
      done_.push_back(std::move(result));
    }
    cv_.notify_all();
  }
}
}  // namespace wholebody::planner
