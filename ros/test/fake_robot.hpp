#pragma once
// A robot in ROS for the tests, in this process: it publishes the clock, the odometry with its transform, the joint
// states and clouds, and executes /cmd_vel and the arm's trajectories as sent. Its time moves when the test says so,
// one cycle for every twist it gets, or at a pace of its own.
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <geometry_msgs/msg/twist.hpp>
#include <nav_msgs/msg/odometry.hpp>
#include <rclcpp/rclcpp.hpp>
#include <rosgraph_msgs/msg/clock.hpp>
#include <sensor_msgs/msg/joint_state.hpp>
#include <sensor_msgs/msg/point_cloud2.hpp>
#include <tf2_ros/static_transform_broadcaster.h>
#include <tf2_ros/transform_broadcaster.h>
#include <trajectory_msgs/msg/joint_trajectory.hpp>

#include "wholebody/mpc/arm_stream.hpp"
#include "wholebody_ros/conversions.hpp"
#include "wholebody_ros/ros_robot.hpp"
#include "wholebody_ros/spin_thread.hpp"

namespace fake
{
constexpr double kCycle = 0.02;
constexpr double kStart = 10.0;  // its first stamp

class FakeRobot
{
public:
  struct Options
  {
    wholebody::XYYaw map_from_odom{0.0, 0.0, 0.0}, start{0.0, 0.0, 0.0};  // the start in the odometry's frame
    wholebody::Vec6 arm = wholebody::Vec6::Zero();
    double period = kCycle;  // between its states
    bool one_cycle_per_twist = true;
    bool joint_states = true;
    double joint_stamps_off = 0.0;  // added to the joint states' stamps
    double clock_behind = 0.0;      // how far /clock lags behind the states
    bool localized = false;         // map -> odom comes with every state, as from a localization; else it is static
    bool best_effort = false;       // the states' publishers
  };
  explicit FakeRobot(Options options) : o_(options), pose_(options.start), map_from_odom_(options.map_from_odom), q_(options.arm)
  {
    context_ = std::make_shared<rclcpp::Context>();  // its own: it goes on when the planner's side shuts ROS down
    context_->init(0, nullptr);
    node_ = std::make_shared<rclcpp::Node>("fake_robot", rclcpp::NodeOptions().context(context_));
    const rclcpp::QoS qos(10);
    clock_ = node_->create_publisher<rosgraph_msgs::msg::Clock>("/clock", qos);
    const rclcpp::QoS states = o_.best_effort ? rclcpp::QoS(qos).best_effort() : qos;
    odom_ = node_->create_publisher<nav_msgs::msg::Odometry>("odom", states);
    joints_ = node_->create_publisher<sensor_msgs::msg::JointState>("joint_states", states);
    clouds_ = node_->create_publisher<sensor_msgs::msg::PointCloud2>("livox/lidar", qos);
    tf_ = std::make_unique<tf2_ros::TransformBroadcaster>(*node_);
    static_tf_ = std::make_unique<tf2_ros::StaticTransformBroadcaster>(*node_);
    mount("lidar");
    if (!o_.localized) static_tf_->sendTransform(transform("map", "odom", map_from_odom_, 0.0, 0.0));
    twist_ = node_->create_subscription<geometry_msgs::msg::Twist>(
      "cmd_vel", qos, [this](geometry_msgs::msg::Twist::ConstSharedPtr m) {
        bool advance_now = false;
        {
          std::lock_guard<std::mutex> lock(mutex_);
          v_ = m->linear.x;
          omega_ = m->angular.z;
          ++twists_;
          advance_now = o_.one_cycle_per_twist && !paused_;
        }
        if (advance_now) advance();
      });
    arm_ = node_->create_subscription<trajectory_msgs::msg::JointTrajectory>(
      "arm_controller/joint_trajectory", qos, [this](trajectory_msgs::msg::JointTrajectory::ConstSharedPtr m) {
        std::lock_guard<std::mutex> lock(mutex_);
        trajectories_.push_back(*m);
        wholebody::ArmTrajectory t;
        t.start_time = wholebody::ros::seconds(m->header.stamp);
        for (const auto & p : m->points) {
          wholebody::mpc::StreamPoint s;
          s.t = p.time_from_start.sec + 1e-9 * p.time_from_start.nanosec;
          for (int i = 0; i < 6; ++i) {
            s.q(i) = p.positions.at(i);
            s.v(i) = p.velocities.at(i);
          }
          t.points.push_back(s);
        }
        trajectory_ = t;
      });
    spin_ = std::make_unique<wholebody::ros::SpinThread>(node_);
  }
  ~FakeRobot()
  {
    pause();
    if (pace_.joinable()) pace_.join();
    spin_.reset();
    context_->shutdown("the test is over");
  }

  // The transform of a lidar 0.2 m ahead of the base, 0.5 m up.
  void mount(const std::string & frame)
  {
    static_tf_->sendTransform(transform("base_footprint", frame, {0.2, 0.0, 0.0}, 0.5, 0.0));
  }
  void correct(const wholebody::XYYaw & map_from_odom)  // the localization changes its mind, from the next state on
  {
    std::lock_guard<std::mutex> lock(mutex_);
    map_from_odom_ = map_from_odom;
  }
  void lose_localization()
  {
    std::lock_guard<std::mutex> lock(mutex_);
    lost_ = true;
  }
  void publish_clock(double stamp)  // one message more
  {
    rosgraph_msgs::msg::Clock clock;
    clock.clock = wholebody::ros::to_stamp(stamp);
    clock_->publish(clock);
  }
  void publish_odometry(double stamp)  // one message more, out of its turn
  {
    nav_msgs::msg::Odometry odom;
    odom.header.stamp = wholebody::ros::to_stamp(stamp);
    odom.header.frame_id = "odom";
    odom.pose.pose.orientation.w = 1.0;
    odom_->publish(odom);
  }
  // Publishes the state as it is, or moves `cycles` cycles on, publishing each.
  void publish()
  {
    std::lock_guard<std::mutex> lock(mutex_);
    publish_locked();
  }
  void advance(int cycles = 1)
  {
    std::lock_guard<std::mutex> lock(mutex_);
    for (int i = 0; i < cycles; ++i) {
      ++cycle_;
      pose_[0] += v_ * o_.period * std::cos(pose_[2] + 0.5 * omega_ * o_.period);
      pose_[1] += v_ * o_.period * std::sin(pose_[2] + 0.5 * omega_ * o_.period);
      pose_[2] += omega_ * o_.period;
      if (trajectory_) {
        const wholebody::Vec6 held = q_;
        wholebody::mpc::sample_stream(*trajectory_, held, stamp_locked(), q_, qd_);
      }
      publish_locked();
    }
  }
  // Moves at `factor` times the wall clock until pause().
  void run(double factor)
  {
    pace_ = std::thread([this, factor] {
      auto next = std::chrono::steady_clock::now();
      while (!paused_) {
        advance();
        next += std::chrono::duration_cast<std::chrono::steady_clock::duration>(
          std::chrono::duration<double>(o_.period / factor));
        std::this_thread::sleep_until(next);
      }
    });
  }
  void pause() { paused_ = true; }
  void restart_clock()  // as a simulator that starts again: the first stamps once more
  {
    std::lock_guard<std::mutex> lock(mutex_);
    cycle_ = 0;
    publish_locked();
  }
  void publish_cloud(double stamp, const std::string & frame, const std::vector<std::array<float, 3>> & points,
                     bool readable = true)
  {
    sensor_msgs::msg::PointCloud2 c;
    c.header.frame_id = frame;
    c.header.stamp = wholebody::ros::to_stamp(stamp);
    c.height = 1;
    c.width = static_cast<uint32_t>(points.size());
    c.point_step = 12;
    c.row_step = 12 * c.width;
    const char * names[] = {"x", "y", "z"};
    for (uint32_t i = 0; i < (readable ? 3U : 2U); ++i) {
      sensor_msgs::msg::PointField f;
      f.name = names[i];
      f.offset = 4 * i;
      f.datatype = sensor_msgs::msg::PointField::FLOAT32;
      f.count = 1;
      c.fields.push_back(f);
    }
    c.data.resize(c.row_step);
    if (!points.empty()) std::memcpy(c.data.data(), points.data(), c.data.size());
    clouds_->publish(c);
  }

  double stamp() const
  {
    std::lock_guard<std::mutex> lock(mutex_);
    return stamp_locked();
  }
  wholebody::XYYaw pose_in_map() const
  {
    std::lock_guard<std::mutex> lock(mutex_);
    return wholebody::ros::compose(map_from_odom_, pose_);
  }
  std::array<double, 2> twist() const  // the last one it got
  {
    std::lock_guard<std::mutex> lock(mutex_);
    return {v_, omega_};
  }
  long twists() const
  {
    std::lock_guard<std::mutex> lock(mutex_);
    return twists_;
  }
  std::vector<trajectory_msgs::msg::JointTrajectory> trajectories() const
  {
    std::lock_guard<std::mutex> lock(mutex_);
    return trajectories_;
  }
  std::size_t listeners() const { return odom_->get_subscription_count(); }
  std::size_t cloud_listeners() const { return clouds_->get_subscription_count(); }
  bool hears_commands() const { return twist_->get_publisher_count() > 0 && arm_->get_publisher_count() > 0; }

private:
  static geometry_msgs::msg::TransformStamped transform(const std::string & parent, const std::string & child,
                                                        const wholebody::XYYaw & pose, double z, double stamp)
  {
    geometry_msgs::msg::TransformStamped t;
    t.header.frame_id = parent;
    t.header.stamp = wholebody::ros::to_stamp(stamp);
    t.child_frame_id = child;
    t.transform.translation.x = pose[0];
    t.transform.translation.y = pose[1];
    t.transform.translation.z = z;
    t.transform.rotation.z = std::sin(pose[2] / 2.0);
    t.transform.rotation.w = std::cos(pose[2] / 2.0);
    return t;
  }
  double stamp_locked() const { return kStart + static_cast<double>(cycle_) * o_.period; }
  void publish_locked()
  {
    const auto stamp = wholebody::ros::to_stamp(stamp_locked());
    rosgraph_msgs::msg::Clock clock;
    clock.clock = wholebody::ros::to_stamp(stamp_locked() - o_.clock_behind);
    clock_->publish(clock);
    if (o_.localized && !lost_) tf_->sendTransform(transform("map", "odom", map_from_odom_, 0.0, stamp_locked()));
    tf_->sendTransform(transform("odom", "base_footprint", pose_, 0.0, stamp_locked()));
    if (o_.joint_states) {
      sensor_msgs::msg::JointState joints;
      joints.header.stamp = wholebody::ros::to_stamp(stamp_locked() + o_.joint_stamps_off);
      joints.name = {"front_left_wheel_joint"};
      joints.position = {1.0};
      joints.velocity = {0.0};
      const wholebody::ros::ArmJointNames names = wholebody::ros::RosRobotOptions().arm_joints;
      for (int i = 5; i >= 0; --i) {
        joints.name.push_back(names[static_cast<std::size_t>(i)]);
        joints.position.push_back(q_(i));
        joints.velocity.push_back(qd_(i));
      }
      joints_->publish(joints);
    }
    nav_msgs::msg::Odometry odom;
    odom.header.stamp = stamp;
    odom.header.frame_id = "odom";
    odom.child_frame_id = "base_footprint";
    odom.pose.pose.position.x = pose_[0];
    odom.pose.pose.position.y = pose_[1];
    odom.pose.pose.orientation.z = std::sin(pose_[2] / 2.0);
    odom.pose.pose.orientation.w = std::cos(pose_[2] / 2.0);
    odom.twist.twist.linear.x = v_;
    odom.twist.twist.angular.z = omega_;
    odom_->publish(odom);
  }

  const Options o_;
  mutable std::mutex mutex_;
  std::atomic<bool> paused_{false};
  long cycle_ = 0, twists_ = 0;
  wholebody::XYYaw pose_, map_from_odom_;
  bool lost_ = false;
  double v_ = 0.0, omega_ = 0.0;
  wholebody::Vec6 q_, qd_ = wholebody::Vec6::Zero();
  std::optional<wholebody::ArmTrajectory> trajectory_;
  std::vector<trajectory_msgs::msg::JointTrajectory> trajectories_;

  rclcpp::Context::SharedPtr context_;
  rclcpp::Node::SharedPtr node_;
  rclcpp::Publisher<rosgraph_msgs::msg::Clock>::SharedPtr clock_;
  rclcpp::Publisher<nav_msgs::msg::Odometry>::SharedPtr odom_;
  rclcpp::Publisher<sensor_msgs::msg::JointState>::SharedPtr joints_;
  rclcpp::Publisher<sensor_msgs::msg::PointCloud2>::SharedPtr clouds_;
  std::unique_ptr<tf2_ros::TransformBroadcaster> tf_;
  std::unique_ptr<tf2_ros::StaticTransformBroadcaster> static_tf_;
  rclcpp::Subscription<geometry_msgs::msg::Twist>::SharedPtr twist_;
  rclcpp::Subscription<trajectory_msgs::msg::JointTrajectory>::SharedPtr arm_;
  std::unique_ptr<wholebody::ros::SpinThread> spin_;
  std::thread pace_;
};

// Waits (wall time) until `done`; false after `timeout_s`.
template<typename Done>
bool wait_until(const Done & done, double timeout_s = 10.0)
{
  const auto end = std::chrono::steady_clock::now() + std::chrono::duration<double>(timeout_s);
  while (!done()) {
    if (std::chrono::steady_clock::now() > end) return false;
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  return true;
}
}  // namespace fake
