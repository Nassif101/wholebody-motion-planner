#pragma once
// An executor spun on its own thread, stopped and joined however the scope ends. A bare std::thread still joinable when
// an exception unwinds calls std::terminate; and Jazzy's Executor::cancel() does not latch, so a cancel that comes
// before the thread enters spin() is lost and the spin never ends. The thread checks a stop flag before spinning, and
// the destructor cancels again until it is done.
#include <atomic>
#include <memory>
#include <thread>

#include <rclcpp/rclcpp.hpp>

namespace wholebody::ros
{
class SpinThread
{
public:
  explicit SpinThread(rclcpp::Node::SharedPtr node);                // its own single-threaded executor with the node
  explicit SpinThread(std::shared_ptr<rclcpp::Executor> executor);  // an executor the caller set up
  ~SpinThread();
  SpinThread(const SpinThread &) = delete;
  SpinThread & operator=(const SpinThread &) = delete;

private:
  void start();
  std::shared_ptr<rclcpp::Executor> executor_;
  std::atomic<bool> stop_{false}, done_{false};
  std::thread thread_;
};
}  // namespace wholebody::ros
