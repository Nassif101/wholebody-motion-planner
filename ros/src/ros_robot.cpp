#include "wholebody_ros/ros_robot.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <utility>

#include <tf2/exceptions.h>
#include <tf2_ros/buffer_interface.h>

#include "wholebody/mpc/controller.hpp"

namespace wholebody::ros
{
namespace
{
constexpr double kQuietAfterS = 1.0;     // after zero twists for so long none is sent until the next that is not zero
constexpr double kHistoryS = 1.0;        // the states kept for the scans
constexpr std::size_t kCloudsKept = 50;  // at most, when nobody takes them
constexpr double kTransformWaitS = 0.1;  // how long a cloud waits for its transform (the robot's clock)
constexpr double kClocksApartS = 1.0;    // more than any delay of a message: two clocks
constexpr double kRestartS = 0.5;        // odometry so much older than the last: the clock started again
constexpr double kEarly = 0.25;          // a state this part of a cycle early counts as the next cycle's

// The last sample at or before `stamp`; the first when there is none.
template<typename Sample>
const Sample & sample_at(const std::deque<Sample> & samples, double stamp)
{
  const auto after = std::upper_bound(samples.begin(), samples.end(), stamp + 1e-9,
                                      [](double t, const Sample & s) { return t < s.stamp; });
  return after == samples.begin() ? *after : *std::prev(after);
}

template<typename Sample>
void keep(std::deque<Sample> & samples, Sample sample)
{
  samples.push_back(std::move(sample));
  while (samples.front().stamp < samples.back().stamp - kHistoryS) samples.pop_front();
}
}  // namespace

RosRobot::RosRobot(rclcpp::Node::SharedPtr node, RosRobotOptions options)
: node_(std::move(node)), options_(std::move(options)), tf_(std::make_shared<tf2_ros::Buffer>(node_->get_clock()))
{
  const auto qos = rclcpp::QoS(10);
  const auto best_effort = rclcpp::QoS(10).best_effort();
  twist_pub_ = node_->create_publisher<geometry_msgs::msg::Twist>("cmd_vel", qos);
  arm_pub_ = node_->create_publisher<trajectory_msgs::msg::JointTrajectory>("arm_controller/joint_trajectory", qos);
  tf_listener_ = std::make_shared<tf2_ros::TransformListener>(*tf_, node_, true);  // on its own thread

  // a group of its own, spun by spin_ alone
  group_ = node_->create_callback_group(rclcpp::CallbackGroupType::MutuallyExclusive, false);
  rclcpp::SubscriptionOptions in_group;
  in_group.callback_group = group_;
  odom_sub_ = node_->create_subscription<nav_msgs::msg::Odometry>(
    "odom", best_effort, [this](nav_msgs::msg::Odometry::ConstSharedPtr m) { on_odometry(*m); }, in_group);
  joints_sub_ = node_->create_subscription<sensor_msgs::msg::JointState>(
    "joint_states", best_effort,
    [this](sensor_msgs::msg::JointState::ConstSharedPtr m) { on_joint_states(*m); }, in_group);
  if (options_.lidar)
    cloud_sub_ = node_->create_subscription<sensor_msgs::msg::PointCloud2>(
      "livox/lidar", best_effort,
      [this](sensor_msgs::msg::PointCloud2::ConstSharedPtr m) { on_cloud(std::move(m)); }, in_group);
  rclcpp::ExecutorOptions in_context;
  in_context.context = node_->get_node_base_interface()->get_context();
  auto executor = std::make_shared<rclcpp::executors::SingleThreadedExecutor>(in_context);
  executor->add_callback_group(group_, node_->get_node_base_interface());
  spin_ = std::make_unique<SpinThread>(executor);
  // last: nothing after them can throw and leave them behind. The flag is set under the lock, so that the wake-up
  // cannot fall between a wait's check and its sleep
  const auto context = node_->get_node_base_interface()->get_context();
  before_shutdown_ = context->add_pre_shutdown_callback([this] { stop(); });
  shutdown_ = context->add_on_shutdown_callback([this] {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      shutting_down_ = true;
    }
    arrived_.notify_all();
  });
}

RosRobot::~RosRobot()
{
  const auto context = node_->get_node_base_interface()->get_context();
  context->remove_pre_shutdown_callback(before_shutdown_);
  context->remove_on_shutdown_callback(shutdown_);
  spin_.reset();  // before anything its callbacks touch
}

void RosRobot::on_odometry(const nav_msgs::msg::Odometry & m)
{
  const XYYaw pose = planar(m.pose.pose);
  const double v = m.twist.twist.linear.x, omega = m.twist.twist.angular.z;
  if (!std::isfinite(pose[0] + pose[1] + pose[2] + v + omega)) return;
  const double stamp = seconds(m.header.stamp);
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!base_.empty() && stamp < base_.back().stamp) {
      if (stamp > base_.back().stamp - kRestartS) return;  // out of its turn
      if (started_) {
        clock_ran_back_ = true;
      } else {  // a simulator started again before the planner did
        base_.clear();
        clouds_.clear();
      }
    }
    if (!clock_ran_back_) {
      odom_frame_ = m.header.frame_id;
      keep(base_, {stamp, pose, v, omega});
    }
  }
  arrived_.notify_all();
}

void RosRobot::on_joint_states(const sensor_msgs::msg::JointState & m)
{
  ArmSample sample;
  if (!arm_joints(m, options_.arm_joints, sample.q, sample.qd)) return;
  sample.stamp = seconds(m.header.stamp);
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!arm_.empty() && sample.stamp < arm_.back().stamp) {
      if (started_ || sample.stamp > arm_.back().stamp - kRestartS) return;  // the odometry tells of a restart
      arm_.clear();
    }
    keep(arm_, sample);
  }
  arrived_.notify_all();
}

void RosRobot::on_cloud(sensor_msgs::msg::PointCloud2::ConstSharedPtr m)
{
  std::lock_guard<std::mutex> lock(mutex_);
  clouds_.push_back(std::move(m));
  if (clouds_.size() <= kCloudsKept) return;
  clouds_.pop_front();
  if (started_) ++clouds_lost_;
}

bool RosRobot::stopping() const
{
  return shutting_down_ || !node_->get_node_base_interface()->get_context()->is_valid();
}

std::optional<RosRobot::Located> RosRobot::locate() const
{
  std::string frame;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    frame = odom_frame_;
  }
  if (frame == options_.map_frame) return Located{{0.0, 0.0, 0.0}, 0.0};
  try {
    const auto latest = tf_->lookupTransform(options_.map_frame, frame, tf2::TimePointZero);
    return Located{planar(latest.transform), seconds(latest.header.stamp)};
  } catch (const tf2::TransformException &) {
    return std::nullopt;
  }
}

std::string RosRobot::missing() const
{
  std::string what;
  const auto add = [&](const std::string & item) { what += (what.empty() ? "" : ", ") + item; };
  bool odometry = false, joints = false, cloud = false;
  std::string frame, cloud_frame;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    odometry = !base_.empty();
    joints = !arm_.empty();
    cloud = !clouds_.empty() || !options_.lidar;
    if (!clouds_.empty()) cloud_frame = clouds_.back()->header.frame_id;
    frame = odom_frame_;
  }
  if (!odometry) add(odom_sub_->get_topic_name());
  if (!joints) add(std::string(joints_sub_->get_topic_name()) + " with the six arm joints");
  if (!cloud) add(cloud_sub_->get_topic_name());
  if (odometry && !locate()) add("the transform from " + frame + " to " + options_.map_frame);
  else if (!cloud_frame.empty() && !tf_->canTransform(options_.map_frame, cloud_frame, tf2::TimePointZero))
    add("the transform from " + cloud_frame + " to " + options_.map_frame);
  if (twist_pub_->get_subscription_count() == 0) add(std::string("a base that listens on ") + twist_pub_->get_topic_name());
  if (arm_pub_->get_subscription_count() == 0)
    add(std::string("a controller that listens on ") + arm_pub_->get_topic_name());
  if (node_->get_clock()->ros_time_is_active() && node_->now().nanoseconds() == 0) add("/clock");
  return what;
}

void RosRobot::wait_for_state(double wall_timeout_s)
{
  const auto end = std::chrono::steady_clock::now() + std::chrono::duration<double>(wall_timeout_s);
  while (true) {
    const std::string still = missing();
    std::unique_lock<std::mutex> lock(mutex_);
    if (stopping()) throw std::runtime_error("ROS was shut down before the robot's first state");
    std::string problem = "the robot's state did not come: no " + still;
    if (still.empty() && !base_.empty()) {
      const double stamp = base_.back().stamp, joints_behind = stamp - arm_.back().stamp;
      const double behind = node_->now().seconds() - stamp;
      // both may be so for a moment when a simulator has just started again
      if (std::abs(behind) > kClocksApartS) {
        problem = "the odometry's stamps are " + std::to_string(behind) + " s behind this node's clock: set use_sim_time "
                  "for a simulated robot, or synchronize the computers' clocks";
      } else if (std::abs(joints_behind) > kClocksApartS) {
        problem = std::string("the stamps on ") + joints_sub_->get_topic_name() + " are " +
                  std::to_string(joints_behind) + " s behind the odometry's";
      } else {
        start_stamp_ = stamp;
        started_ = true;
        clouds_.clear();  // from before the start
        break;
      }
    }
    if (std::chrono::steady_clock::now() > end) throw std::runtime_error(problem);
    arrived_.wait_for(lock, std::chrono::milliseconds(20));
  }
  refresh();
  counting_ = true;
}

double RosRobot::now() const
{
  if (!counting_) return 0.0;
  // several threads ask: the largest answer so far is kept, and none gets less
  double now = std::max(node_->now().seconds() - start_stamp_, time_.load());
  double last = last_now_.load();
  while (last < now && !last_now_.compare_exchange_weak(last, now)) {
  }
  return std::max(now, last);
}

bool RosRobot::at_rest() const { return mpc::base_at_rest(executed_(0), executed_(1), options_.breakaway); }

void RosRobot::refresh()
{
  const auto located = locate();
  if (located) map_from_odom_ = located->map_from_odom;
  std::lock_guard<std::mutex> lock(mutex_);
  const BaseSample & base = base_.back();
  if (located && located->stamp > 0.0 && base.stamp - located->stamp > kClocksApartS) {
    ++counts_.stale_pose_steps;
    auto steady = rclcpp::Clock(RCL_STEADY_TIME);
    RCLCPP_WARN_THROTTLE(node_->get_logger(), steady, 5000, "the transform from %s to %s is %.1f s old: is the robot "
                         "still localized?", odom_frame_.c_str(), options_.map_frame.c_str(),
                         base.stamp - located->stamp);
  }
  const ArmSample & arm = arm_.back();
  const XYYaw pose = compose(map_from_odom_, base.pose);
  state_ << pose[0], pose[1], pose[2], arm.q;
  executed_ << base.v, base.omega, arm.qd;
  time_.store(base.stamp - start_stamp_);
}

void RosRobot::step(const RobotCommand & command, double dt)
{
  try {
    send_and_wait(command, dt);
  } catch (const std::exception &) {
    std::lock_guard<std::mutex> lock(send_mutex_);
    stopped_ = true;  // this step was the last
    throw;
  }
}

void RosRobot::send_and_wait(const RobotCommand & command, double dt)
{
  const auto check = [&] {  // under mutex_
    if (stopping()) throw std::runtime_error("ROS was shut down");
    if (clock_ran_back_)
      throw std::runtime_error(std::string("the robot's clock ran backwards (") + odom_sub_->get_topic_name() + ")");
  };
  {
    std::lock_guard<std::mutex> lock(mutex_);
    check();
  }
  if (options_.lidar && time() - std::max(0.0, last_scan_) > options_.cloud_timeout_s)
    throw std::runtime_error(std::string("no cloud on ") + cloud_sub_->get_topic_name() + " could be used for " +
                             std::to_string(options_.cloud_timeout_s) + " s" +
                             (last_drop_.empty() ? "" : "; the last one was left out: " + last_drop_));
  std::unique_lock<std::mutex> sending(send_mutex_);
  if (stopped_) throw std::runtime_error("the robot was stopped");
  if (command.v != 0.0 || command.omega != 0.0) zero_for_s_ = 0.0;
  if (zero_for_s_ < kQuietAfterS - 1e-9) {
    geometry_msgs::msg::Twist twist;
    twist.linear.x = command.v;
    twist.angular.z = command.omega;
    twist_pub_->publish(twist);
  }
  if (command.v == 0.0 && command.omega == 0.0) zero_for_s_ += dt;
  if (command.arm_trajectory && command.arm_trajectory->start_time != sent_start_) {
    arm_pub_->publish(to_joint_trajectory(*command.arm_trajectory, options_.arm_joints, start_stamp_));
    sent_start_ = command.arm_trajectory->start_time;
  }
  sending.unlock();

  // the cycles lie on a grid from the start, so that stamps that jitter or drift do not change their rate
  const double due = grid_ + dt;
  {
    std::unique_lock<std::mutex> lock(mutex_);
    const auto there = [&](const auto & samples) { return samples.back().stamp - start_stamp_ >= due - kEarly * dt; };
    const auto end = std::chrono::steady_clock::now() + std::chrono::duration<double>(options_.state_timeout_s);
    const auto arrived = [&] { return clock_ran_back_ || stopping() || (there(base_) && there(arm_)); };
    while (!arrived_.wait_for(lock, std::chrono::milliseconds(20), arrived) && std::chrono::steady_clock::now() < end)
      if (options_.stop_asked && options_.stop_asked()) throw std::runtime_error("stopped");
    check();
    if (!arrived())
      throw std::runtime_error("the robot's state stopped: nothing new on " +
                               std::string((there(base_) ? joints_sub_->get_topic_name() : odom_sub_->get_topic_name())) +
                               " for " + std::to_string(options_.state_timeout_s) + " s");
  }
  refresh();
  cycles_ = std::max(1L, 1L + static_cast<long>(std::floor((time() - due) / dt + kEarly)));
  grid_ += static_cast<double>(cycles_) * dt;
  ++counts_.steps;
  if (cycles_ > 1) ++counts_.late_steps;
  std::lock_guard<std::mutex> lock(mutex_);
  counts_.clouds_dropped += std::exchange(clouds_lost_, 0);
}

void RosRobot::drop(const char * why)
{
  ++counts_.clouds_dropped;
  last_drop_ = why;
  auto steady = rclcpp::Clock(RCL_STEADY_TIME);
  RCLCPP_WARN_THROTTLE(node_->get_logger(), steady, 5000, "a cloud on %s is left out: %s", cloud_sub_->get_topic_name(), why);
}

std::vector<routing::LidarObservation> RosRobot::take_scans()
{
  std::vector<routing::LidarObservation> scans;
  while (true) {
    sensor_msgs::msg::PointCloud2::ConstSharedPtr cloud;
    BaseSample base;
    ArmSample arm;
    std::string odom_frame;
    bool old = false;
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (clouds_.empty()) return scans;
      cloud = clouds_.front();
      odom_frame = odom_frame_;
      const double stamp = seconds(cloud->header.stamp), ahead = stamp - start_stamp_ - time();
      if (ahead > 1e-6 && ahead <= kClocksApartS) return scans;
      old = stamp < std::max(base_.front().stamp, arm_.front().stamp) - 1e-6;
      base = sample_at(base_, stamp);
      arm = sample_at(arm_, stamp);
    }
    const double t = seconds(cloud->header.stamp) - start_stamp_;
    geometry_msgs::msg::TransformStamped sensor;
    XYYaw map_from_odom{0.0, 0.0, 0.0};
    const char * wrong = nullptr;
    if (t < -kClocksApartS || t > time() + kClocksApartS) {
      wrong = "its stamp is not on the robot's clock";
    } else if (t < 0.0) {
      wrong = "";  // from just before the start
    } else if (t <= last_scan_) {
      wrong = "its stamp is not after the last one's";
    } else if (old) {
      wrong = "it is older than the robot's states kept";
    } else {
      try {
        const auto when = tf2_ros::fromMsg(cloud->header.stamp);
        sensor = tf_->lookupTransform(options_.map_frame, cloud->header.frame_id, when);
        // the robot of the same moment, not where the localization has put it since
        if (odom_frame != options_.map_frame)
          map_from_odom = planar(tf_->lookupTransform(options_.map_frame, odom_frame, when).transform);
      } catch (const tf2::TransformException &) {
        if (time() - t < kTransformWaitS) return scans;  // it may still come
        wrong = "no transform from its frame to the map at its stamp";
      }
    }
    {
      std::lock_guard<std::mutex> lock(mutex_);
      if (!clouds_.empty() && clouds_.front() == cloud) clouds_.pop_front();  // unless on_cloud made room
    }
    if (wrong) {
      if (*wrong) drop(wrong);
      continue;
    }
    const auto & p = sensor.transform.translation;
    const auto & q = sensor.transform.rotation;
    const XYYaw at = compose(map_from_odom, base.pose);
    routing::RobotConfiguration robot;
    robot.base = {at[0], at[1], at[2]};
    for (std::size_t i = 0; i < robot.q.size(); ++i) robot.q[i] = arm.q(static_cast<Eigen::Index>(i));
    auto scan = to_observation(*cloud, {p.x, p.y, p.z, q.w, q.x, q.y, q.z}, robot, t);
    if (!scan) {
      drop("it cannot be read (float32 x, y and z, little-endian, as long as its header says)");
      continue;
    }
    if (scan->points.empty()) {  // the ground at least gives returns
      drop("it has no return at all");
      continue;
    }
    scan->scan = ++scans_;
    scan->t_received = std::max(t, time());
    last_scan_ = t;
    scans.push_back(std::move(*scan));
  }
}

void RosRobot::stop()
{
  std::lock_guard<std::mutex> lock(send_mutex_);
  stopped_ = true;
  if (node_->get_node_base_interface()->get_context()->is_valid()) twist_pub_->publish(geometry_msgs::msg::Twist());
}
}  // namespace wholebody::ros
