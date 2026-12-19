#pragma once
// A robot behind ROS topics as the planner's Robot. It reads the odometry, the joint states, the lidar's clouds and TF,
// and sends the base's twist and the arm's joint trajectories. Its clock runs on while the planner works, so the
// planner must run in real time (PlannerConfig::realtime).
#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include <geometry_msgs/msg/twist.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <tf2_ros/buffer.h>
#include <tf2_ros/transform_listener.h>
#include <trajectory_msgs/msg/joint_trajectory.hpp>

#include "wholebody/mpc/formulation.hpp"
#include "wholebody/robot.hpp"
#include "wholebody_ros/conversions.hpp"
#include "wholebody_ros/spin_thread.hpp"

namespace wholebody::ros
{
struct RosRobotOptions
{
  std::string map_frame = "map";
  ArmJointNames arm_joints = {"shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
                              "wrist_1_joint",      "wrist_2_joint",       "wrist_3_joint"};
  mpc::Breakaway breakaway{};    // its rest speeds decide at_rest()
  double state_timeout_s = 2.0;  // how long step() waits for the robot's next state (wall time)
  // Asked while step() waits for that state: true ends the wait, and step() throws. It runs under the robot's lock: it
  // must not call the robot.
  std::function<bool()> stop_asked;
  bool lidar = true;             // false: no clouds are read
  double cloud_timeout_s = 2.0;  // without a cloud that can be used for so long (the robot's clock) step() throws
};

// The robot's clock is the stamp of the state it reports, counted from its first one (wait_for_state). Its messages are
// read on a thread of its own, best effort, which hears reliable publishers too; every call but now() and stop() belongs
// to the planner's thread. A shutdown of ROS stops the robot first. It listens to odom, joint_states and livox/lidar and
// sends to cmd_vel and arm_controller/joint_trajectory: remap them where a robot's are called otherwise.
class RosRobot : public Robot
{
public:
  RosRobot(rclcpp::Node::SharedPtr node, RosRobotOptions options);
  ~RosRobot() override;  // sends nothing: stop() first
  RosRobot(const RosRobot &) = delete;
  RosRobot & operator=(const RosRobot &) = delete;

  // Waits for the first odometry, joint states with the six arm joints, a cloud, the transforms from the odometry's and
  // the cloud's frames to the map, the base and the arm's controller listening and, on simulated time, the clock: call
  // it before the planner is made. std::runtime_error naming what did not come within `wall_timeout_s`, when the
  // odometry's stamps are not on the node's clock (use_sim_time forgotten, or two computers apart) or the joint states'
  // not on the odometry's, or when ROS shuts down.
  void wait_for_state(double wall_timeout_s);
  std::string missing() const;  // what wait_for_state would wait for now, to tell; empty: nothing

  double time() const override { return time_.load(); }
  double now() const override;                      // the node's clock; 0 before wait_for_state
  const mpc::State & state() const override { return state_; }
  const mpc::Control & executed() const override { return executed_; }  // as measured: the odometry's twist, the joints'
  bool at_rest() const override;
  bool follows_arm_trajectories() const override { return true; }
  // Sends the command (a trajectory once), then waits for the state one cycle on; a state that is there already is taken
  // at once. After a second of zero twists none is sent until the next that is not zero, so that another source
  // (teleoperation) can drive a robot that the planner lets stand. std::runtime_error, and nothing sent from then on: no
  // such state within state_timeout_s, a clock that ran backwards, no cloud that could be used for cloud_timeout_s (the
  // planner would see nobody), stop_asked, stop(), or ROS shut down.
  void step(const RobotCommand & command, double dt) override;
  long cycles_advanced() const override { return cycles_; }
  // The clouds stamped up to time(). A later one waits, and so does one whose transform to the map is not there yet
  // (0.1 s at most). Left out: a cloud that is not after the last one, is older than the states kept (1 s) or stamped
  // by another clock, has no transform or not one return, or cannot be read (to_observation).
  std::vector<routing::LidarObservation> take_scans() override;

  // Sends a zero twist, the last thing this robot is sent; from any thread. The arm ends the trajectory it has.
  void stop();

  struct Counts
  {
    long steps = 0, late_steps = 0;  // late: the robot's clock moved more than one cycle
    long clouds_dropped = 0;
    long stale_pose_steps = 0;  // with a transform from the odometry's frame to the map more than 1 s old
  };
  Counts counts() const { return counts_; }

private:
  struct BaseSample
  {
    double stamp;  // ROS time (s)
    XYYaw pose;    // in the odometry's frame
    double v, omega;
  };
  struct ArmSample
  {
    double stamp;
    Vec6 q, qd;
  };
  void send_and_wait(const RobotCommand & command, double dt);
  void on_odometry(const nav_msgs::msg::Odometry & message);
  void on_joint_states(const sensor_msgs::msg::JointState & message);
  void on_cloud(sensor_msgs::msg::PointCloud2::ConstSharedPtr message);
  bool stopping() const;        // under mutex_: ROS shuts down
  struct Located
  {
    XYYaw map_from_odom;
    double stamp;  // 0: a static transform
  };
  std::optional<Located> locate() const;  // the latest; nullopt: none yet
  void refresh();                         // the state from the latest messages
  void drop(const char * why);

  rclcpp::Node::SharedPtr node_;
  const RosRobotOptions options_;
  std::shared_ptr<tf2_ros::Buffer> tf_;
  std::shared_ptr<tf2_ros::TransformListener> tf_listener_;
  rclcpp::Publisher<geometry_msgs::msg::Twist>::SharedPtr twist_pub_;
  rclcpp::Publisher<trajectory_msgs::msg::JointTrajectory>::SharedPtr arm_pub_;

  std::mutex send_mutex_;  // stopped_ and the publishers
  bool stopped_ = false;

  mutable std::mutex mutex_;  // what the messages write, down to shutting_down_
  std::condition_variable arrived_;
  std::string odom_frame_;
  std::deque<BaseSample> base_;  // the last second
  std::deque<ArmSample> arm_;
  std::deque<sensor_msgs::msg::PointCloud2::ConstSharedPtr> clouds_;
  long clouds_lost_ = 0;  // left out because nobody took them
  bool started_ = false, clock_ran_back_ = false, shutting_down_ = false;

  double start_stamp_ = 0.0;  // the ROS time at which this robot's clock read 0
  double grid_ = 0.0;         // the cycle the planner is in: whole cycles since the start
  std::atomic<bool> counting_{false};  // the clock runs: wait_for_state is through
  std::atomic<double> time_{0.0};
  mutable std::atomic<double> last_now_{0.0};
  long cycles_ = 1;
  XYYaw map_from_odom_{};
  mpc::State state_ = mpc::State::Zero();
  mpc::Control executed_ = mpc::Control::Zero();
  std::optional<double> sent_start_;  // the start time of the arm trajectory sent last
  double zero_for_s_ = 0.0;           // how long the commanded twist has been zero
  double last_scan_ = -1.0;
  std::uint64_t scans_ = 0;
  std::string last_drop_;  // why the last cloud that could not be used was left out
  Counts counts_;

  rclcpp::PreShutdownCallbackHandle before_shutdown_;
  rclcpp::OnShutdownCallbackHandle shutdown_;
  rclcpp::CallbackGroup::SharedPtr group_;
  rclcpp::Subscription<nav_msgs::msg::Odometry>::SharedPtr odom_sub_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joints_sub_;
  rclcpp::Subscription<sensor_msgs::msg::PointCloud2>::SharedPtr cloud_sub_;
  std::unique_ptr<SpinThread> spin_;
};
}  // namespace wholebody::ros
