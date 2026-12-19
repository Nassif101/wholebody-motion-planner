// An executor on its own thread, stopped and joined however the scope ends (spin_thread.hpp).
#include "wholebody_ros/spin_thread.hpp"

#include <chrono>

namespace wholebody::ros
{
SpinThread::SpinThread(rclcpp::Node::SharedPtr node)
{
  rclcpp::ExecutorOptions options;
  options.context = node->get_node_base_interface()->get_context();
  executor_ = std::make_shared<rclcpp::executors::SingleThreadedExecutor>(options);
  executor_->add_node(std::move(node));
  start();
}

SpinThread::SpinThread(std::shared_ptr<rclcpp::Executor> executor) : executor_(std::move(executor)) { start(); }

void SpinThread::start()
{
  thread_ = std::thread([this] {
    if (!stop_.load()) executor_->spin();
    done_.store(true);
  });
}

SpinThread::~SpinThread()
{
  stop_.store(true);
  while (!done_.load()) {  // a cancel before spin() starts is lost: repeat it until the thread is out
    executor_->cancel();
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  if (thread_.joinable()) thread_.join();
}
}  // namespace wholebody::ros
