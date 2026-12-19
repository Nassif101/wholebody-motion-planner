// planner_node: the whole-body planner as a ROS 2 node (wholebody_ros/planner_node.hpp; the README lists its parameters
// and topics).
#include <atomic>
#include <exception>
#include <memory>

#include <rclcpp/rclcpp.hpp>

#include "wholebody_ros/planner_node.hpp"
#include "wholebody_ros/spin_thread.hpp"
#include "wholebody_ros/stop_on_signals.hpp"

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv, rclcpp::InitOptions(), rclcpp::SignalHandlerOptions::None);
  static std::atomic<bool> signalled{false};  // outlives everything the handlers could still see
  wholebody::ros::stop_on_signals(&signalled);
  auto node = std::make_shared<rclcpp::Node>("wholebody_planner");
  int status = 1;
  try {
    wholebody::ros::PlannerNode planner(node);
    wholebody::ros::SpinThread spin(node);  // its callbacks end before the planner's node goes
    status = planner.run(&signalled);
  } catch (const std::exception & e) {
    RCLCPP_FATAL(node->get_logger(), "%s", e.what());
  }
  rclcpp::shutdown();
  return status;
}
