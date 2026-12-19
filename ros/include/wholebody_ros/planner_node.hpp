#pragma once
// The planner as a ROS 2 node: goals come through the action navigate_to_pose or the topic goal_pose, the robot is
// behind topics (RosRobot), and the route, the plan and what the lidar perception sees go out to be shown. The README
// lists the parameters and the topics.
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include <diagnostic_msgs/msg/diagnostic_array.hpp>
#include <geometry_msgs/msg/pose_stamped.hpp>
#include <nav2_msgs/action/navigate_to_pose.hpp>
#include <nav_msgs/msg/path.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_action/rclcpp_action.hpp>
#include <visualization_msgs/msg/marker_array.hpp>

#include "wholebody/planner.hpp"
#include "wholebody_ros/ros_robot.hpp"

namespace wholebody::ros
{
class PlannerNode
{
public:
  using NavigateToPose = nav2_msgs::action::NavigateToPose;
  // The action result's error_code when it did not succeed; error_msg says why.
  enum ErrorCode : std::uint16_t { kRejected = 1, kFailed = 2, kTimedOut = 3, kReplaced = 4, kPlannerEnded = 5 };

  // Declares and reads the parameters. std::invalid_argument, rclcpp's exception for a wrong type, or the known map's
  // reader's, naming what is wrong. The caller spins `node` while run() runs.
  explicit PlannerNode(rclcpp::Node::SharedPtr node);
  ~PlannerNode();
  PlannerNode(const PlannerNode &) = delete;
  PlannerNode & operator=(const PlannerNode &) = delete;

  // Waits for the robot, then takes goals, plans and drives until stop(), `also_stop` or ROS's shutdown (0), or until
  // the robot's state stops coming or the planner fails (1). It leaves the base with a zero twist and every goal ended;
  // a shutdown of ROS waits for that.
  int run(const std::atomic<bool> * also_stop = nullptr);
  void stop() { stop_ = true; }  // from any thread

private:
  using GoalHandle = rclcpp_action::ServerGoalHandle<NavigateToPose>;
  struct Goal
  {
    std::shared_ptr<GoalHandle> handle;  // null: it came on the topic
    routing::Pose2 target;
    double accepted = 0.0;  // the robot's clock
  };

  // While it lives, a shutdown of ROS first stops run() and waits until it has ended (3 s at most): the zero twist and
  // the goals' results need ROS.
  class ShutdownWaits
  {
  public:
    explicit ShutdownWaits(PlannerNode & node);
    ~ShutdownWaits();
    void run_begins();
    void run_ended();

  private:
    rclcpp::Context::SharedPtr context_;
    rclcpp::PreShutdownCallbackHandle handle_;
    std::mutex mutex_;
    std::condition_variable ended_;
    bool running_ = false;
  };

  int plan_and_drive();
  void read_parameters();
  std::string robot_file(const std::string & name) const;  // a file of the robot's directory, read
  bool takes(const geometry_msgs::msg::PoseStamped & goal);  // logs why not
  void queue(Goal goal);
  bool stopping() const;
  bool wait_for_robot();
  void take_requests(Planner & planner);
  void take_events(Planner & planner);
  void end(Goal & goal, rclcpp_action::ResultCode code, std::uint16_t error, const std::string & message);
  void end_all(const std::string & message);
  void give_feedback(const Planner & planner);
  void show(const Planner & planner);
  void report(const Planner & planner);

  rclcpp::Node::SharedPtr node_;
  PlannerConfig config_;
  KnownMap map_;
  std::string map_frame_;
  std::unique_ptr<RosRobot> robot_;

  std::mutex mutex_;  // the two below: the node's callbacks fill them
  std::vector<Goal> requests_;
  bool open_ = false;  // goals are taken: the robot is there, and run() has not ended

  std::map<std::uint64_t, Goal> goals_;  // the planner's, by its goal id
  std::atomic<bool> stop_{false};
  const std::atomic<bool> * also_stop_ = nullptr;  // run()'s
  long cycle_ = 0;
  std::optional<std::vector<Eigen::Vector2d>> shown_route_;
  RosRobot::Counts reported_;

  rclcpp_action::Server<NavigateToPose>::SharedPtr action_;
  rclcpp::Subscription<geometry_msgs::msg::PoseStamped>::SharedPtr goal_sub_;
  rclcpp::Publisher<nav_msgs::msg::Path>::SharedPtr route_pub_, plan_pub_;
  rclcpp::Publisher<visualization_msgs::msg::MarkerArray>::SharedPtr perceived_pub_;
  rclcpp::Publisher<visualization_msgs::msg::Marker>::SharedPtr payload_pub_;
  rclcpp::Publisher<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr diagnostics_pub_;
  ShutdownWaits shutdown_waits_;  // registered before the robot's own stop at a shutdown, and the first to go
};
}  // namespace wholebody::ros
