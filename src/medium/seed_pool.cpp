#include "wholebody/medium/seed_pool.hpp"

#include <stdexcept>
#include <utility>

#include <Eigen/Core>

namespace wholebody::medium
{
SeedPool::SeedPool(int workers, std::unique_ptr<DenseQpSolver> first, const std::string & backend, DenseQpOptions options)
{
  if (workers < 1) throw std::invalid_argument("SeedPool: at least one worker");
  if (!first) throw std::invalid_argument("SeedPool: no solver for worker 0");
  // A seed's result is independent of its worker's history with DAQP only (its first QP is cold)
  if (workers > 1 && backend != "daqp") throw std::invalid_argument("SeedPool: several workers need the daqp backend");
  Eigen::initParallel();
  solvers_.push_back(std::move(first));
  for (int w = 1; w < workers; ++w) solvers_.push_back(make_dense_solver(backend, options));
  threads_.reserve(static_cast<size_t>(workers));
  try {
    for (int w = 0; w < workers; ++w) threads_.emplace_back([this, w] { loop(w); });
  } catch (...) {  // a thread that does not start; the started ones are stopped and joined
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stop_ = true;
    }
    start_.notify_all();
    for (auto & t : threads_) t.join();
    throw;
  }
}

SeedPool::~SeedPool()
{
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stop_ = true;
  }
  start_.notify_all();
  for (auto & t : threads_) t.join();
}

void SeedPool::run(const std::vector<Job> & jobs)
{
  if (jobs.empty()) return;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    jobs_ = &jobs;
    errors_.assign(jobs.size(), nullptr);
    pending_ = workers();
    ++generation_;
  }
  start_.notify_all();
  std::unique_lock<std::mutex> lock(mutex_);
  done_.wait(lock, [this] { return pending_ == 0; });
  jobs_ = nullptr;
  for (const auto & e : errors_)
    if (e) std::rethrow_exception(e);
}

void SeedPool::loop(int worker)
{
  std::uint64_t seen = 0;
  for (;;) {
    const std::vector<Job> * jobs = nullptr;
    {
      std::unique_lock<std::mutex> lock(mutex_);
      start_.wait(lock, [&] { return stop_ || generation_ != seen; });
      if (stop_) return;
      seen = generation_;
      jobs = jobs_;
    }
    for (size_t i = static_cast<size_t>(worker); i < jobs->size(); i += solvers_.size()) {
      try {
        (*jobs)[i](*solvers_[static_cast<size_t>(worker)], worker);
      } catch (...) {
        errors_[i] = std::current_exception();
      }
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (--pending_ == 0) done_.notify_one();
    }
  }
}
}  // namespace wholebody::medium
