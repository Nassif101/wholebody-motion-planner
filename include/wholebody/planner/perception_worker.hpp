#pragma once
// The perception on a thread of its own, for a planner in real time. The planner pushes every scan in order (none is
// dropped: the tracker needs every one); the worker runs Perception::update on each and keeps the update, with the
// clock's value when it was done, until the planner takes it. Only the worker touches the Perception it owns.
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "wholebody/perception/perception.hpp"
#include "wholebody/routing/observation.hpp"

namespace wholebody::planner
{
struct PerceptionResult
{
  perception::PerceptionUpdate update;
  double completed_at = 0.0;  // the clock's value when the update was done
};

class PerceptionWorker
{
public:
  // `clock` is read on the worker's thread when an update is done. std::invalid_argument without either.
  PerceptionWorker(std::unique_ptr<perception::Perception> perception, std::function<double()> clock);
  ~PerceptionWorker();  // drops what waits, lets the running update finish, joins
  PerceptionWorker(const PerceptionWorker &) = delete;
  PerceptionWorker & operator=(const PerceptionWorker &) = delete;

  // After an update threw, scans are dropped (the tracker's order is broken).
  void push(routing::LidarObservation observation);
  // The finished updates in scan order, once; never blocks. Throws what an update threw, at every call from then on:
  // the worker has dropped what waited and what had finished, and works on nothing more.
  std::vector<PerceptionResult> take();
  std::size_t queue_max() const;  // the most scans that waited or ran at once
  void wait_idle();               // blocks until no scan waits or runs

private:
  void run();

  std::unique_ptr<perception::Perception> perception_;
  std::function<double()> clock_;
  mutable std::mutex mutex_;
  std::condition_variable cv_;
  std::deque<routing::LidarObservation> queue_;
  std::vector<PerceptionResult> done_;
  std::exception_ptr error_;
  bool running_ = false, quit_ = false;
  std::size_t queue_max_ = 0;
  std::thread thread_;
};
}  // namespace wholebody::planner
