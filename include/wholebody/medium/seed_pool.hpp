#pragma once
// The worker pool for the medium planner's seeds side by side: a fixed set of threads, each owning a dense
// QP solver, started with the pool and idle between runs. A seed's SCP is independent of its worker's history (its
// first QP is cold), so which worker solves it does not change its result. Not copyable or movable: the planner holds
// it by pointer, so the planner stays movable.
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "wholebody/medium/dense_qp.hpp"

namespace wholebody::medium
{
class SeedPool
{
public:
  using Job = std::function<void(DenseQpSolver & solver, int worker)>;

  // Worker 0 owns `first`, the others a make_dense_solver(backend, options) each. std::invalid_argument for workers <
  // 1, a null `first`, or several workers with a backend other than daqp. Calls Eigen::initParallel().
  SeedPool(int workers, std::unique_ptr<DenseQpSolver> first, const std::string & backend, DenseQpOptions options);
  ~SeedPool();  // stops and joins the threads
  SeedPool(const SeedPool &) = delete;
  SeedPool & operator=(const SeedPool &) = delete;

  int workers() const { return static_cast<int>(solvers_.size()); }
  // Runs jobs[i] on worker i % workers(), each worker's jobs in index order, on the pool's threads; returns when all
  // are done; rethrows the exception of the lowest-index job that threw (the other jobs still run). One run at a time.
  // A job that blocks blocks the run (and the destructor, which waits for a run's end).
  void run(const std::vector<Job> & jobs);

private:
  void loop(int worker);

  std::vector<std::unique_ptr<DenseQpSolver>> solvers_;
  std::vector<std::thread> threads_;
  std::mutex mutex_;
  std::condition_variable start_, done_;
  const std::vector<Job> * jobs_ = nullptr;
  std::vector<std::exception_ptr> errors_;  // per job; each written only by the job's worker
  std::uint64_t generation_ = 0;
  int pending_ = 0;
  bool stop_ = false;
};
}  // namespace wholebody::medium
