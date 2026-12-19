#include "wholebody_ros/planner_node.hpp"

#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <thread>
#include <utility>

#include <diagnostic_msgs/msg/key_value.hpp>
#include <rcl_interfaces/msg/parameter_descriptor.hpp>

#include "wholebody/medium/closed_loop.hpp"
#include "wholebody/mpc/payload.hpp"
#include "wholebody/paths.hpp"

namespace wholebody::ros
{
using planner::GoalAction;
using planner::GoalEventKind;
using rclcpp_action::ResultCode;

namespace
{
constexpr long kPlanEvery = 5, kPerceivedEvery = 10, kFeedbackEvery = 10, kReportEvery = 50;  // cycles

std::string text_of(const std::string & path)
{
  std::ifstream file(path);
  if (!file) throw std::invalid_argument("cannot read " + path);
  std::stringstream text;
  text << file.rdbuf();
  return text.str();
}

std::string at(const routing::Pose2 & p)
{
  std::ostringstream text;
  text.precision(2);
  text << std::fixed << "(" << p.x << ", " << p.y << ", " << p.yaw << ")";
  return text.str();
}

// The route's points with the heading of the segment each starts; the last has the goal's.
std::vector<XYYaw> poses_of(const std::vector<Eigen::Vector2d> & points, double goal_yaw)
{
  std::vector<XYYaw> poses;
  for (std::size_t i = 0; i < points.size(); ++i) {
    double yaw = goal_yaw;
    if (i + 1 < points.size()) yaw = std::atan2(points[i + 1].y() - points[i].y(), points[i + 1].x() - points[i].x());
    poses.push_back({points[i].x(), points[i].y(), yaw});
  }
  return poses;
}
}  // namespace

PlannerNode::ShutdownWaits::ShutdownWaits(PlannerNode & node)
: context_(node.node_->get_node_base_interface()->get_context())
{
  handle_ = context_->add_pre_shutdown_callback([this, &node] {
    node.stop();
    std::unique_lock<std::mutex> lock(mutex_);
    ended_.wait_for(lock, std::chrono::seconds(3), [this] { return !running_; });
  });
}

PlannerNode::ShutdownWaits::~ShutdownWaits() { context_->remove_pre_shutdown_callback(handle_); }

void PlannerNode::ShutdownWaits::run_begins()
{
  std::lock_guard<std::mutex> lock(mutex_);
  running_ = true;
}

void PlannerNode::ShutdownWaits::run_ended()
{
  {
    std::lock_guard<std::mutex> lock(mutex_);
    running_ = false;
  }
  ended_.notify_all();
}

PlannerNode::PlannerNode(rclcpp::Node::SharedPtr node) : node_(std::move(node)), shutdown_waits_(*this)
{
  read_parameters();
  const auto latched = rclcpp::QoS(1).transient_local();
  route_pub_ = node_->create_publisher<nav_msgs::msg::Path>("~/route", latched);
  plan_pub_ = node_->create_publisher<nav_msgs::msg::Path>("~/plan", 10);
  perceived_pub_ = node_->create_publisher<visualization_msgs::msg::MarkerArray>("~/perceived", 10);
  payload_pub_ = node_->create_publisher<visualization_msgs::msg::Marker>("~/payload", latched);
  payload_pub_->publish(to_marker(mpc::payload_from_json(nlohmann::ordered_json::parse(robot_file("payload.json")))));
  diagnostics_pub_ = node_->create_publisher<diagnostic_msgs::msg::DiagnosticArray>("/diagnostics", 10);
  goal_sub_ = node_->create_subscription<geometry_msgs::msg::PoseStamped>(
    "goal_pose", 10, [this](geometry_msgs::msg::PoseStamped::ConstSharedPtr m) {
      const XYYaw p = planar(m->pose);
      if (takes(*m)) queue({nullptr, {p[0], p[1], p[2]}});
    });
  action_ = rclcpp_action::create_server<NavigateToPose>(
    node_, "navigate_to_pose",
    [this](const rclcpp_action::GoalUUID &, NavigateToPose::Goal::ConstSharedPtr goal) {
      return takes(goal->pose) ? rclcpp_action::GoalResponse::ACCEPT_AND_EXECUTE : rclcpp_action::GoalResponse::REJECT;
    },
    // run() sees that the goal is canceling and cancels it
    [](const std::shared_ptr<GoalHandle> &) { return rclcpp_action::CancelResponse::ACCEPT; },
    [this](const std::shared_ptr<GoalHandle> & handle) {
      const XYYaw p = planar(handle->get_goal()->pose.pose);
      queue({handle, {p[0], p[1], p[2]}});
    });
}

PlannerNode::~PlannerNode() = default;

std::string PlannerNode::robot_file(const std::string & name) const
{
  return text_of((config_.robot_dir.empty() ? share_dir() + "/robot" : config_.robot_dir) + "/" + name);
}

void PlannerNode::read_parameters()
{
  const auto text = [&](const char * name, const std::string & by_default = "") {
    return node_->declare_parameter<std::string>(name, by_default);
  };
  const auto flag = [&](const char * name) { return node_->declare_parameter<bool>(name, true); };
  const auto number = [&](const char * name, double by_default, bool may_be_zero) {
    rcl_interfaces::msg::ParameterDescriptor any_type;
    any_type.dynamic_typing = true;  // 60 as well as 60.0
    const rclcpp::ParameterValue given = node_->declare_parameter(name, rclcpp::ParameterValue(by_default), any_type);
    double value = NAN;
    if (given.get_type() == rclcpp::PARAMETER_DOUBLE) value = given.get<double>();
    if (given.get_type() == rclcpp::PARAMETER_INTEGER) value = static_cast<double>(given.get<std::int64_t>());
    if (!std::isfinite(value) || value < 0.0 || (value == 0.0 && !may_be_zero))
      throw std::invalid_argument(std::string("parameter ") + name + " must be a number, " +
                                  (may_be_zero ? "0 or more" : "more than 0"));
    return value;
  };
  const auto path = [&](const char * name) {  // empty, or a file or directory that is there
    const std::string value = text(name);
    if (!value.empty() && !std::filesystem::exists(value))
      throw std::invalid_argument(std::string("parameter ") + name + ": there is no " + value);
    return value;
  };

  const std::string boxes = text("boxes");
  if (boxes.empty()) throw std::invalid_argument("parameter boxes is needed: the known map's boxes file");
  try {
    map_.boxes = load_boxes(boxes);
  } catch (const std::exception & e) {
    throw std::invalid_argument("parameter boxes: " + boxes + ": " + e.what());
  }
  map_.route_map = path("route_map");
  const auto on_route_map = node_->declare_parameter<std::int64_t>("route_map_boxes", 0);
  if (on_route_map < 0 || on_route_map > static_cast<std::int64_t>(map_.boxes.size()))
    throw std::invalid_argument("parameter route_map_boxes must be from 0 to the number of boxes, " +
                                std::to_string(map_.boxes.size()));
  map_.route_map_boxes = static_cast<std::size_t>(on_route_map);

  config_.realtime = true;
  config_.mpc_config = path("mpc_config");
  config_.medium_config = path("medium_config");
  config_.routing_config = path("routing_config");
  config_.robot_dir = path("robot_dir");
  config_.envelope = path("envelope");
  config_.tracking_model = text("tracking_model", share_dir() + "/config/tracking_model.yaml");
  const bool turn_gain_correction = flag("turn_gain_correction");
  if (config_.tracking_model != "none") {
    if (!config_.tracking_model.empty() && !std::filesystem::exists(config_.tracking_model))
      throw std::invalid_argument("parameter tracking_model: there is no " + config_.tracking_model);
    config_.turn_gain_correction = turn_gain_correction;
  }
  config_.medium = flag("medium");
  config_.perception = flag("perception");
  config_.stop_check = flag("stop_check");
  const std::string delivery = text("delivery", "assumed_delay");
  if (delivery != "assumed_delay" && delivery != "ready")
    throw std::invalid_argument("parameter delivery must be assumed_delay or ready, not " + delivery);
  config_.delivery = delivery == "ready" ? medium::DeliveryRule::Ready : medium::DeliveryRule::AssumedDelay;
  planner_mpc_config(config_);  // a mistake in the MPC's or the medium planner's file shows now, not with the robot
  config_.goal_timeout_s = number("goal_timeout_s", 120.0, false);
  config_.stall_s = number("stall_s", 0.0, true);

  RosRobotOptions robot;
  map_frame_ = text("map_frame", robot.map_frame);
  robot.map_frame = map_frame_;
  const auto joints = node_->declare_parameter<std::vector<std::string>>(
    "arm_joints", std::vector<std::string>(robot.arm_joints.begin(), robot.arm_joints.end()));
  if (joints.size() != robot.arm_joints.size())
    throw std::invalid_argument("parameter arm_joints must name the arm's six joints");
  std::copy(joints.begin(), joints.end(), robot.arm_joints.begin());
  robot.stop_asked = [this] { return stopping(); };
  robot.lidar = flag("lidar");
  if (config_.perception && !robot.lidar)
    throw std::invalid_argument("parameters perception and lidar: the perception needs the lidar's clouds; set "
                                "perception to false to plan on the known map alone");
  robot.state_timeout_s = number("state_timeout_s", robot.state_timeout_s, false);
  robot.cloud_timeout_s = number("cloud_timeout_s", robot.cloud_timeout_s, false);
  robot.breakaway = mpc::load_limits(
    config_.envelope.empty() ? share_dir() + "/config/operating_envelope.yaml" : config_.envelope,
    robot_file("mobile_manipulator.urdf")).breakaway;
  robot_ = std::make_unique<RosRobot>(node_, robot);
}

bool PlannerNode::takes(const geometry_msgs::msg::PoseStamped & pose)
{
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (!open_) {
      RCLCPP_WARN(node_->get_logger(), "a goal is refused: the planner does not run (yet)");
      return false;
    }
  }
  const XYYaw p = planar(pose.pose);
  if (!pose.header.frame_id.empty() && pose.header.frame_id != map_frame_) {
    RCLCPP_WARN(node_->get_logger(), "a goal in frame %s is refused: goals are given in %s", pose.header.frame_id.c_str(),
                map_frame_.c_str());
    return false;
  }
  if (std::isfinite(p[0] + p[1] + p[2])) return true;
  RCLCPP_WARN(node_->get_logger(), "a goal that is not finite is refused");
  return false;
}

void PlannerNode::queue(Goal goal)
{
  {
    std::lock_guard<std::mutex> lock(mutex_);
    if (open_) {
      requests_.push_back(std::move(goal));
      return;
    }
  }
  end(goal, ResultCode::ABORTED, kPlannerEnded, "the planner has ended");
}

bool PlannerNode::stopping() const
{
  return stop_ || (also_stop_ && *also_stop_) || !node_->get_node_base_interface()->get_context()->is_valid();
}

bool PlannerNode::wait_for_robot()
{
  auto steady = rclcpp::Clock(RCL_STEADY_TIME);
  for (std::string still = robot_->missing(); !still.empty(); still = robot_->missing()) {
    if (stopping()) return false;
    RCLCPP_INFO_THROTTLE(node_->get_logger(), steady, 5000, "waiting for %s", still.c_str());
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  robot_->wait_for_state(1.0);
  return true;
}

int PlannerNode::run(const std::atomic<bool> * also_stop)
{
  struct Running
  {
    ShutdownWaits & waits;
    explicit Running(ShutdownWaits & w) : waits(w) { waits.run_begins(); }
    ~Running() { waits.run_ended(); }
  } running(shutdown_waits_);
  also_stop_ = also_stop;
  return plan_and_drive();
}

int PlannerNode::plan_and_drive()
{
  int status = 0;
  std::string why = "the planner was stopped";
  std::unique_ptr<Planner> planner;
  try {
    if (wait_for_robot()) {
      planner = std::make_unique<Planner>(config_, map_, *robot_);
      {
        std::lock_guard<std::mutex> lock(mutex_);
        open_ = true;
      }
      RCLCPP_INFO(node_->get_logger(), "ready: %zu boxes on the map, perception %s", map_.boxes.size(),
                  config_.perception ? "on" : "off");
    }
    for (; !stopping(); ++cycle_) {
      take_requests(*planner);
      planner->step();
      take_events(*planner);
      if (cycle_ % kFeedbackEvery == 0) give_feedback(*planner);
      show(*planner);
    }
  } catch (const std::exception & e) {
    if (!stopping()) {
      status = 1;
      why = e.what();
    }
  }
  robot_->stop();  // before anything that takes time
  if (status) RCLCPP_FATAL(node_->get_logger(), "the planner ends: %s", why.c_str());
  end_all(why);
  planner.reset();  // its threads read the robot's clock
  return status;
}

void PlannerNode::take_requests(Planner & planner)
{
  std::vector<Goal> requests;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    requests.swap(requests_);
  }
  for (Goal & goal : requests) {
    if (goal.handle && goal.handle->is_canceling()) {  // canceled before it began
      end(goal, ResultCode::CANCELED, 0, "");
      continue;
    }
    goal.accepted = planner.time();
    const planner::GoalAcknowledgement answer = planner.submit_goal(goal.target);
    if (answer.action != GoalAction::Accepted) {
      end(goal, ResultCode::ABORTED, kRejected, "rejected: " + answer.reason);
      continue;
    }
    RCLCPP_INFO(node_->get_logger(), "goal %s accepted", at(goal.target).c_str());
    goals_[answer.goal_id] = std::move(goal);
    take_events(planner);  // the goal it replaces ends
  }
  for (const auto & [id, goal] : goals_) {
    if (!goal.handle || !goal.handle->is_canceling()) continue;
    planner.cancel_goal();
    take_events(planner);
    break;  // take_events changed goals_; the planner has one goal
  }
}

void PlannerNode::take_events(Planner & planner)
{
  for (const planner::GoalEvent & e : planner.take_goal_events()) {
    const auto found = e.goal ? goals_.find(e.goal->search_token.goal) : goals_.end();
    if (found == goals_.end()) continue;
    const auto ends = [&](ResultCode code, std::uint16_t error, const std::string & message) {
      Goal goal = std::move(found->second);
      goals_.erase(found);
      end(goal, code, error, message);
    };
    switch (e.kind) {
      case GoalEventKind::Reached: ends(ResultCode::SUCCEEDED, 0, ""); break;
      case GoalEventKind::Canceled: ends(ResultCode::CANCELED, 0, ""); break;
      case GoalEventKind::Superseded: ends(ResultCode::ABORTED, kReplaced, "replaced by a new goal"); break;
      case GoalEventKind::TimedOut: ends(ResultCode::ABORTED, kTimedOut, "timed out"); break;
      case GoalEventKind::Failed: ends(ResultCode::ABORTED, kFailed, "failed: " + e.reason); break;
      case GoalEventKind::Blocked:
        RCLCPP_WARN(node_->get_logger(), "blocked: %s; the goal stays", e.reason.c_str());
        break;
      default: break;
    }
  }
}

void PlannerNode::end(Goal & goal, ResultCode code, std::uint16_t error, const std::string & message)
{
  if (error)
    RCLCPP_WARN(node_->get_logger(), "goal %s %s", at(goal.target).c_str(), message.c_str());
  else
    RCLCPP_INFO(node_->get_logger(), "goal %s %s", at(goal.target).c_str(),
                code == ResultCode::SUCCEEDED ? "reached" : "canceled");
  if (!goal.handle || !node_->get_node_base_interface()->get_context()->is_valid()) return;
  auto result = std::make_shared<NavigateToPose::Result>();
  result->error_code = error;
  result->error_msg = message;
  if (code == ResultCode::SUCCEEDED) goal.handle->succeed(result);
  else if (code == ResultCode::CANCELED && goal.handle->is_canceling()) goal.handle->canceled(result);
  else goal.handle->abort(result);
}

void PlannerNode::end_all(const std::string & message)
{
  std::vector<Goal> left;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    open_ = false;
    left.swap(requests_);
  }
  for (auto & [id, goal] : goals_) left.push_back(std::move(goal));
  goals_.clear();
  for (Goal & goal : left) end(goal, ResultCode::ABORTED, kPlannerEnded, message);
}

void PlannerNode::give_feedback(const Planner & planner)
{
  for (const auto & [id, goal] : goals_) {
    if (!goal.handle || !goal.handle->is_active()) continue;
    const mpc::State & x = robot_->state();
    auto feedback = std::make_shared<NavigateToPose::Feedback>();
    feedback->current_pose = to_path({{x(0), x(1), x(2)}}, map_frame_, node_->now()).poses.front();
    const auto so_far = to_stamp(planner.time() - goal.accepted);
    feedback->navigation_time.sec = so_far.sec;
    feedback->navigation_time.nanosec = so_far.nanosec;
    feedback->distance_remaining = static_cast<float>(std::hypot(goal.target.x - x(0), goal.target.y - x(1)));
    goal.handle->publish_feedback(feedback);
  }
}

void PlannerNode::show(const Planner & planner)
{
  const mpc::Route * route = planner.route();
  const std::vector<Eigen::Vector2d> points = route ? route->points() : std::vector<Eigen::Vector2d>();
  if (!shown_route_ || *shown_route_ != points) {
    const double yaw = planner.goal() ? planner.goal()->submission.target.yaw : 0.0;
    route_pub_->publish(to_path(poses_of(points, yaw), map_frame_, node_->now()));
    shown_route_ = points;
  }
  if (cycle_ % kPlanEvery == 0 && plan_pub_->get_subscription_count() > 0) {
    std::vector<XYYaw> poses;
    for (const mpc::State & x : planner.last_cycle().plan.x) poses.push_back({x(0), x(1), x(2)});
    plan_pub_->publish(to_path(poses, map_frame_, node_->now()));
  }
  if (cycle_ % kPerceivedEvery == 0 && perceived_pub_->get_subscription_count() > 0)
    perceived_pub_->publish(to_markers(planner.perceived(), map_frame_, node_->now()));
  if (cycle_ % kReportEvery == 0) report(planner);
}

void PlannerNode::report(const Planner & planner)
{
  using diagnostic_msgs::msg::DiagnosticStatus;
  const RosRobot::Counts robot = robot_->counts();
  const PlannerCounts counts = planner.counts();
  DiagnosticStatus status;
  status.name = std::string(node_->get_name()) + ": planner";
  status.hardware_id = "none";
  const long steps = robot.steps - reported_.steps, late = robot.late_steps - reported_.late_steps;
  reported_ = robot;
  const bool slow = 10 * late > steps;
  status.level = slow ? DiagnosticStatus::WARN : DiagnosticStatus::OK;
  status.message = slow ? "more than a tenth of the last cycles were late"
                        : (goals_.empty() ? "no goal" : (planner.route() ? "driving to a goal" : "planning a route"));
  const auto add = [&](const char * key, long value) {
    diagnostic_msgs::msg::KeyValue item;
    item.key = key;
    item.value = std::to_string(value);
    status.values.push_back(item);
  };
  add("cycles", robot.steps);
  add("late_cycles", robot.late_steps);
  add("mpc_cycles", counts.mpc_cycles);
  add("following_cycles", counts.following_cycles);
  add("medium_plans", counts.medium_plans);
  if (const auto realtime = planner.realtime_counts()) {
    add("late_medium_plans", realtime->misses);
    add("skipped_cycles", realtime->skipped_cycles);
  }
  add("stop_holds", counts.stop_holds);
  add("scans", counts.scans);
  add("clouds_dropped", robot.clouds_dropped);
  add("stale_pose_cycles", robot.stale_pose_steps);
  add("scan_backlog", counts.scan_backlog);
  add("late_perception_updates", counts.late_updates);
  add("perceived_boxes", counts.perceived_boxes);
  add("worker_cycles", counts.worker_cycles);
  add("backoffs", counts.backoffs);
  diagnostic_msgs::msg::DiagnosticArray array;
  array.header.stamp = node_->now();
  array.status.push_back(status);
  diagnostics_pub_->publish(array);
}
}  // namespace wholebody::ros
