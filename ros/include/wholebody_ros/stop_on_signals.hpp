#pragma once
// SIGINT, SIGTERM and SIGHUP set a flag instead of shutting ROS down at once, so that the node can still stop the robot and end
// its goals. rclcpp must be initialized without its own signal handlers.
#include <atomic>

namespace wholebody::ros
{
// `flag` must outlive the handlers or be replaced first (nullptr: the signals set nothing); a second call replaces it.
void stop_on_signals(std::atomic<bool> * flag);
}  // namespace wholebody::ros
