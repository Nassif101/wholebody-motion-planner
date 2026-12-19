// The planner's node end to end, with the planner itself, on a robot in this process that runs at the wall clock's
// pace: goals through the action and the topic, what it publishes, and how it ends.
#include <gtest/gtest.h>

#include <unistd.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <future>

#include <nlohmann/json.hpp>

#include "fake_robot.hpp"
#include "wholebody/paths.hpp"
#include "wholebody_ros/planner_node.hpp"

namespace wr = wholebody::ros;
namespace fs = std::filesystem;
using fake::FakeRobot;
using wr::PlannerNode;
using NavigateToPose = PlannerNode::NavigateToPose;
using ClientHandle = rclcpp_action::ClientGoalHandle<NavigateToPose>;

namespace
{
wholebody::Vec6 carry()
{
  const auto payload = nlohmann::json::parse(std::ifstream(wholebody::share_dir() + "/robot/payload.json"));
  const auto q = payload.at("poses_rad").at("carry").get<std::vector<double>>();
  return Eigen::Map<const wholebody::Vec6>(q.data());
}

geometry_msgs::msg::PoseStamped pose(double x, double y, const std::string & frame = "map")
{
  geometry_msgs::msg::PoseStamped p;
  p.header.frame_id = frame;
  p.pose.position.x = x;
  p.pose.position.y = y;
  p.pose.orientation.w = 1.0;
  return p;
}

class Node : public testing::Test
{
protected:
  void SetUp() override
  {
    rclcpp::init(0, nullptr);
    // a yard of 12 x 8 m with a wall ahead on its left half
    boxes = (fs::temp_directory_path() / ("planner_node_" + std::to_string(::getpid()) + ".yaml")).string();
    std::ofstream(boxes) << "frame_id: map\nboxes:\n"
                            "  - {name: west, center: [-3, 0, 1], size: [0.2, 8, 2], yaw: 0}\n"
                            "  - {name: east, center: [9, 0, 1], size: [0.2, 8, 2], yaw: 0}\n"
                            "  - {name: south, center: [3, -4, 1], size: [12, 0.2, 2], yaw: 0}\n"
                            "  - {name: north, center: [3, 4, 1], size: [12, 0.2, 2], yaw: 0}\n"
                            "  - {name: wall, center: [6, 2, 1], size: [0.3, 3, 2], yaw: 0}\n";
  }
  void TearDown() override
  {
    if (node) node->stop();
    if (ended.valid()) ended.wait();
    client_spin.reset();
    node_spin.reset();
    client.reset();
    node.reset();
    sim.reset();
    if (rclcpp::ok()) rclcpp::shutdown();
    fs::remove(boxes);
  }
  std::unique_ptr<PlannerNode> make(std::vector<rclcpp::Parameter> more = {})
  {
    std::vector<rclcpp::Parameter> parameters = {{"use_sim_time", true}, {"boxes", boxes}, {"perception", false},
                                                 {"lidar", false},       {"state_timeout_s", 1.0}};
    for (const auto & p : more) {
      const auto same = [&](const rclcpp::Parameter & q) { return q.get_name() == p.get_name(); };
      parameters.erase(std::remove_if(parameters.begin(), parameters.end(), same), parameters.end());
      parameters.push_back(p);
    }
    ros_node = std::make_shared<rclcpp::Node>("wholebody_planner",
                                              rclcpp::NodeOptions().parameter_overrides(parameters));
    return std::make_unique<PlannerNode>(ros_node);
  }
  void start(std::vector<rclcpp::Parameter> more = {})
  {
    FakeRobot::Options o;
    o.arm = carry();
    o.one_cycle_per_twist = false;
    sim = std::make_unique<FakeRobot>(o);
    node = make(std::move(more));
    node_spin = std::make_unique<wr::SpinThread>(ros_node);
    client_node = std::make_shared<rclcpp::Node>("client");
    client = rclcpp_action::create_client<NavigateToPose>(client_node, "navigate_to_pose");
    goal_pub = client_node->create_publisher<geometry_msgs::msg::PoseStamped>("goal_pose", 10);
    route_sub = client_node->create_subscription<nav_msgs::msg::Path>(
      "/wholebody_planner/route", rclcpp::QoS(1).transient_local(), [this](nav_msgs::msg::Path::ConstSharedPtr m) {
        std::lock_guard<std::mutex> lock(mutex);
        routes.push_back(*m);
      });
    plan_sub = client_node->create_subscription<nav_msgs::msg::Path>(
      "/wholebody_planner/plan", 10, [this](nav_msgs::msg::Path::ConstSharedPtr m) {
        std::lock_guard<std::mutex> lock(mutex);
        plans.push_back(*m);
      });
    diagnostics_sub = client_node->create_subscription<diagnostic_msgs::msg::DiagnosticArray>(
      "/diagnostics", 10, [this](diagnostic_msgs::msg::DiagnosticArray::ConstSharedPtr m) {
        std::lock_guard<std::mutex> lock(mutex);
        diagnostics.push_back(*m);
      });
    client_spin = std::make_unique<wr::SpinThread>(client_node);
    ended = std::async(std::launch::async, [this] { return node->run(); });
    sim->run(1.0);
    ASSERT_TRUE(client->wait_for_action_server(std::chrono::seconds(10)));
    ASSERT_TRUE(fake::wait_until([&] { return sim->twists() > 0 && goal_pub->get_subscription_count() > 0; }, 30.0))
      << "the planner runs";
  }
  // Null when the goal was refused.
  ClientHandle::SharedPtr send(const geometry_msgs::msg::PoseStamped & target)
  {
    NavigateToPose::Goal goal;
    goal.pose = target;
    rclcpp_action::Client<NavigateToPose>::SendGoalOptions options;
    options.feedback_callback = [this](ClientHandle::SharedPtr, std::shared_ptr<const NavigateToPose::Feedback> f) {
      std::lock_guard<std::mutex> lock(mutex);
      feedback.push_back(*f);
    };
    auto sent = client->async_send_goal(goal, options);
    EXPECT_EQ(sent.wait_for(std::chrono::seconds(5)), std::future_status::ready);
    return sent.get();
  }
  ClientHandle::WrappedResult result(const ClientHandle::SharedPtr & handle, double timeout_s = 40.0)
  {
    auto done = client->async_get_result(handle);
    if (done.wait_for(std::chrono::duration<double>(timeout_s)) != std::future_status::ready) {
      ADD_FAILURE() << "no result";
      return {};
    }
    return done.get();
  }
  bool stands() const { return std::abs(sim->twist()[0]) < 0.01 && std::abs(sim->twist()[1]) < 0.01; }

  std::string boxes;
  std::unique_ptr<FakeRobot> sim;
  rclcpp::Node::SharedPtr ros_node, client_node;
  std::unique_ptr<PlannerNode> node;
  std::unique_ptr<wr::SpinThread> node_spin, client_spin;
  rclcpp_action::Client<NavigateToPose>::SharedPtr client;
  rclcpp::Publisher<geometry_msgs::msg::PoseStamped>::SharedPtr goal_pub;
  rclcpp::Subscription<nav_msgs::msg::Path>::SharedPtr route_sub, plan_sub;
  rclcpp::Subscription<diagnostic_msgs::msg::DiagnosticArray>::SharedPtr diagnostics_sub;
  std::future<int> ended;
  std::mutex mutex;  // what the subscriptions below write
  std::vector<nav_msgs::msg::Path> routes, plans;
  std::vector<diagnostic_msgs::msg::DiagnosticArray> diagnostics;
  std::vector<NavigateToPose::Feedback> feedback;
};

std::string failure_of(const std::function<void()> & call)
{
  try {
    call();
  } catch (const std::exception & e) {
    return e.what();
  }
  return "no exception";
}
}  // namespace

TEST_F(Node, AGoalIsReachedAndShown)
{
  start();
  const auto handle = send(pose(2.0, 0.0));
  ASSERT_TRUE(handle);
  const auto r = result(handle);
  EXPECT_EQ(r.code, rclcpp_action::ResultCode::SUCCEEDED) << r.result->error_msg;
  EXPECT_EQ(r.result->error_code, NavigateToPose::Result::NONE);
  const auto at = sim->pose_in_map();
  EXPECT_LT(std::hypot(at[0] - 2.0, at[1]), 0.15);
  EXPECT_TRUE(fake::wait_until([&] { return stands(); }, 2.0));
  std::this_thread::sleep_for(std::chrono::milliseconds(1200));  // the last diagnostics
  std::lock_guard<std::mutex> lock(mutex);
  // the route while it is tracked, then none
  ASSERT_GE(routes.size(), 2u);
  const auto tracked = std::find_if(routes.begin(), routes.end(), [](const auto & p) { return !p.poses.empty(); });
  ASSERT_NE(tracked, routes.end());
  EXPECT_EQ(tracked->header.frame_id, "map");
  EXPECT_NEAR(tracked->poses.back().pose.position.x, 2.0, 0.1);
  EXPECT_TRUE(routes.back().poses.empty());
  const auto moving = std::find_if(plans.begin(), plans.end(), [](const auto & p) {
    return p.poses.size() > 5 && p.poses.back().pose.position.x > p.poses.front().pose.position.x + 0.2;
  });
  EXPECT_NE(moving, plans.end()) << "a plan that drives";
  ASSERT_GE(feedback.size(), 5u);
  EXPECT_LT(feedback.back().distance_remaining, feedback.front().distance_remaining);
  EXPECT_GT(feedback.back().navigation_time.sec, 0);
  ASSERT_FALSE(diagnostics.empty());
  const auto & values = diagnostics.back().status.at(0).values;
  const auto cycles = std::find_if(values.begin(), values.end(), [](const auto & v) { return v.key == "mpc_cycles"; });
  ASSERT_NE(cycles, values.end());
  EXPECT_GT(std::stol(cycles->value), 50);
}

TEST_F(Node, ShowsThePayloadItPlansWith)
{
  node = make();
  client_node = std::make_shared<rclcpp::Node>("client");
  client_spin = std::make_unique<wr::SpinThread>(client_node);
  std::vector<visualization_msgs::msg::Marker> got;
  const auto sub = client_node->create_subscription<visualization_msgs::msg::Marker>(
    "/wholebody_planner/payload", rclcpp::QoS(1).transient_local(),
    [&](visualization_msgs::msg::Marker::ConstSharedPtr m) {
      std::lock_guard<std::mutex> lock(mutex);
      got.push_back(*m);
    });
  ASSERT_TRUE(fake::wait_until([&] {
    std::lock_guard<std::mutex> lock(mutex);
    return !got.empty();
  })) << "also for one who listens later";
  std::lock_guard<std::mutex> lock(mutex);
  EXPECT_EQ(got[0].header.frame_id, "tool0");
  EXPECT_TRUE(got[0].frame_locked) << "it moves with the arm";
  EXPECT_DOUBLE_EQ(got[0].scale.x, 1.2);
  EXPECT_DOUBLE_EQ(got[0].scale.z, 0.04);
  EXPECT_DOUBLE_EQ(got[0].pose.position.z, 0.035);
}

TEST_F(Node, AGoalFromTheTopicIsTaken)
{
  start();
  goal_pub->publish(pose(0.0, 0.0, "odom"));  // another frame: left out
  goal_pub->publish(pose(2.0, 0.0));
  EXPECT_TRUE(fake::wait_until([&] { return sim->pose_in_map()[0] > 0.5; }, 20.0));
}

TEST_F(Node, ANewGoalReplacesTheOldOne)
{
  start();
  const auto first = send(pose(4.0, -2.0));
  ASSERT_TRUE(first);
  ASSERT_TRUE(fake::wait_until([&] { return sim->pose_in_map()[0] > 0.2; }, 20.0));
  const auto second = send(pose(2.5, 0.0));
  ASSERT_TRUE(second);
  const auto replaced = result(first);
  EXPECT_EQ(replaced.code, rclcpp_action::ResultCode::ABORTED);
  EXPECT_EQ(replaced.result->error_code, PlannerNode::kReplaced);
  EXPECT_NE(replaced.result->error_msg.find("replaced"), std::string::npos) << replaced.result->error_msg;
  EXPECT_EQ(result(second).code, rclcpp_action::ResultCode::SUCCEEDED);
}

TEST_F(Node, ACancelStopsTheRobot)
{
  start();
  const auto handle = send(pose(4.0, -2.0));
  ASSERT_TRUE(handle);
  ASSERT_TRUE(fake::wait_until([&] { return sim->twist()[0] > 0.1; }, 20.0));
  client->async_cancel_goal(handle);
  EXPECT_EQ(result(handle, 5.0).code, rclcpp_action::ResultCode::CANCELED);
  EXPECT_TRUE(fake::wait_until([&] { return stands(); }, 2.0));
  const auto at = sim->pose_in_map();
  std::this_thread::sleep_for(std::chrono::milliseconds(500));
  EXPECT_LT(std::hypot(sim->pose_in_map()[0] - at[0], sim->pose_in_map()[1] - at[1]), 0.01) << "and it stays";
}

TEST_F(Node, ARejectedGoalLeavesTheRunningOne)
{
  start();
  const auto first = send(pose(2.0, 0.0));
  ASSERT_TRUE(first);
  ASSERT_TRUE(fake::wait_until([&] { return sim->twist()[0] > 0.1; }, 20.0));
  const auto inside_the_wall = send(pose(6.0, 2.0));
  ASSERT_TRUE(inside_the_wall);
  EXPECT_EQ(result(inside_the_wall, 5.0).result->error_code, PlannerNode::kRejected);
  EXPECT_EQ(result(first).code, rclcpp_action::ResultCode::SUCCEEDED);
}

TEST_F(Node, AGoalItCannotPlanForIsRefusedOrAborted)
{
  start();
  EXPECT_FALSE(send(pose(2.0, 0.0, "odom"))) << "another frame";
  EXPECT_FALSE(send(pose(NAN, 0.0)));
  const auto handle = send(pose(6.0, 2.0));  // inside the wall
  ASSERT_TRUE(handle);
  const auto r = result(handle, 10.0);
  EXPECT_EQ(r.code, rclcpp_action::ResultCode::ABORTED);
  EXPECT_NE(r.result->error_code, NavigateToPose::Result::NONE);
  EXPECT_FALSE(r.result->error_msg.empty());
  EXPECT_LT(std::abs(sim->pose_in_map()[0]), 0.01) << "the robot did not move";
}

TEST_F(Node, WhenTheStateStopsTheGoalIsAbortedAndTheNodeEnds)
{
  start();
  const auto handle = send(pose(4.0, -2.0));
  ASSERT_TRUE(handle);
  ASSERT_TRUE(fake::wait_until([&] { return sim->twist()[0] > 0.1; }, 20.0));
  sim->pause();  // the simulator hangs; its node still hears
  const auto r = result(handle, 10.0);
  EXPECT_EQ(r.code, rclcpp_action::ResultCode::ABORTED);
  EXPECT_EQ(r.result->error_code, PlannerNode::kPlannerEnded);
  EXPECT_NE(r.result->error_msg.find("/odom"), std::string::npos) << r.result->error_msg;
  ASSERT_EQ(ended.wait_for(std::chrono::seconds(10)), std::future_status::ready);
  EXPECT_EQ(ended.get(), 1);
  EXPECT_TRUE(fake::wait_until([&] { return sim->twist() == std::array<double, 2>{0.0, 0.0}; }, 2.0));
  EXPECT_FALSE(send(pose(2.0, 0.0))) << "it takes no goal any more";
}

TEST_F(Node, StoppedItLeavesTheRobotAtRestAndTheGoalEnded)
{
  start();
  const auto handle = send(pose(4.0, -2.0));
  ASSERT_TRUE(handle);
  ASSERT_TRUE(fake::wait_until([&] { return sim->twist()[0] > 0.1; }, 20.0));
  node->stop();
  EXPECT_EQ(result(handle, 5.0).code, rclcpp_action::ResultCode::ABORTED);
  ASSERT_EQ(ended.wait_for(std::chrono::seconds(10)), std::future_status::ready);
  EXPECT_EQ(ended.get(), 0);
  EXPECT_TRUE(fake::wait_until([&] { return sim->twist() == std::array<double, 2>{0.0, 0.0}; }, 2.0));
}

TEST_F(Node, StoppedWhileItWaitsForTheStateItStopsAtOnce)
{
  start({{"state_timeout_s", 20.0}});
  const auto handle = send(pose(4.0, -2.0));
  ASSERT_TRUE(handle);
  ASSERT_TRUE(fake::wait_until([&] { return sim->twist()[0] > 0.1; }, 20.0));
  sim->pause();
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  node->stop();
  ASSERT_EQ(ended.wait_for(std::chrono::seconds(2)), std::future_status::ready) << "not after the state's timeout";
  EXPECT_EQ(ended.get(), 0);
  EXPECT_TRUE(fake::wait_until([&] { return sim->twist() == std::array<double, 2>{0.0, 0.0}; }, 2.0));
  EXPECT_EQ(result(handle, 5.0).result->error_code, PlannerNode::kPlannerEnded);
}

TEST_F(Node, AShutdownOfRosMidGoalIsAStop)
{
  start();
  ASSERT_TRUE(send(pose(4.0, -2.0)));
  ASSERT_TRUE(fake::wait_until([&] { return sim->twist()[0] > 0.1; }, 20.0));
  rclcpp::shutdown();  // not through the node: somebody else's
  ASSERT_EQ(ended.wait_for(std::chrono::seconds(10)), std::future_status::ready);
  EXPECT_EQ(ended.get(), 0);
  EXPECT_TRUE(fake::wait_until([&] { return sim->twist() == std::array<double, 2>{0.0, 0.0}; }, 2.0));
}

TEST_F(Node, OfTwoGoalsAtOnceTheLaterOneIsDriven)
{
  start();
  NavigateToPose::Goal first, second;
  first.pose = pose(4.0, -2.0);
  second.pose = pose(1.5, 0.0);
  auto a = client->async_send_goal(first), b = client->async_send_goal(second);
  ASSERT_EQ(b.wait_for(std::chrono::seconds(5)), std::future_status::ready);
  const auto replaced = result(a.get(), 5.0);
  EXPECT_EQ(replaced.code, rclcpp_action::ResultCode::ABORTED);
  EXPECT_EQ(replaced.result->error_code, PlannerNode::kReplaced);
  EXPECT_EQ(result(b.get()).code, rclcpp_action::ResultCode::SUCCEEDED);
}

TEST_F(Node, AGoalTimesOut)
{
  start({{"goal_timeout_s", 2}});  // an integer does for a number
  const auto handle = send(pose(4.0, -2.0));
  ASSERT_TRUE(handle);
  const auto r = result(handle, 10.0);
  EXPECT_EQ(r.code, rclcpp_action::ResultCode::ABORTED);
  EXPECT_EQ(r.result->error_code, PlannerNode::kTimedOut);
  EXPECT_TRUE(fake::wait_until([&] { return stands(); }, 2.0));
}

TEST_F(Node, WithoutAGoalItFallsSilent)
{
  // another source can drive the robot while the planner has nothing to do; and the planner goes on from there
  start();
  std::this_thread::sleep_for(std::chrono::milliseconds(1500));
  const long before = sim->twists();
  std::this_thread::sleep_for(std::chrono::milliseconds(500));
  EXPECT_EQ(sim->twists(), before);
  const auto teleop = client_node->create_publisher<geometry_msgs::msg::Twist>("cmd_vel", 10);
  ASSERT_TRUE(fake::wait_until([&] { return teleop->get_subscription_count() > 0; }));
  geometry_msgs::msg::Twist forward;
  forward.linear.x = 0.2;
  teleop->publish(forward);
  ASSERT_TRUE(fake::wait_until([&] { return sim->pose_in_map()[0] > 0.3; }, 5.0));
  teleop->publish(geometry_msgs::msg::Twist());
  const auto handle = send(pose(2.0, 0.0));
  ASSERT_TRUE(handle);
  EXPECT_EQ(result(handle).code, rclcpp_action::ResultCode::SUCCEEDED);
}

TEST_F(Node, WaitsForTheRobotUntilStoppedAndTakesNoGoalMeanwhile)
{
  // a goal kept until the robot comes would set it off by surprise
  node = make();
  node_spin = std::make_unique<wr::SpinThread>(ros_node);
  client_node = std::make_shared<rclcpp::Node>("client");
  client = rclcpp_action::create_client<NavigateToPose>(client_node, "navigate_to_pose");
  client_spin = std::make_unique<wr::SpinThread>(client_node);
  ended = std::async(std::launch::async, [this] { return node->run(); });
  ASSERT_TRUE(client->wait_for_action_server(std::chrono::seconds(10)));
  EXPECT_FALSE(send(pose(2.0, 0.0)));
  EXPECT_EQ(ended.wait_for(std::chrono::milliseconds(500)), std::future_status::timeout);
  node->stop();
  ASSERT_EQ(ended.wait_for(std::chrono::seconds(2)), std::future_status::ready);
  EXPECT_EQ(ended.get(), 0);
}

TEST_F(Node, ABadParameterIsNamed)
{
  const auto fails = [&](rclcpp::Parameter p) { return failure_of([&] { make({p}); }); };
  EXPECT_NE(fails({"boxes", ""}).find("boxes"), std::string::npos);
  EXPECT_NE(fails({"boxes", "/no/such/file.yaml"}).find("/no/such/file.yaml"), std::string::npos);
  EXPECT_NE(fails({"delivery", "soon"}).find("delivery"), std::string::npos);
  EXPECT_NE(fails({"goal_timeout_s", 0.0}).find("goal_timeout_s"), std::string::npos);
  EXPECT_NE(fails({"stall_s", "long"}).find("stall_s"), std::string::npos) << "a wrong type";
  EXPECT_NE(fails({"state_timeout_s", NAN}).find("state_timeout_s"), std::string::npos);
  EXPECT_NE(fails({"route_map", "/no/such/map.yaml"}).find("route_map"), std::string::npos);
  EXPECT_NE(fails({"mpc_config", "/no/such/mpc.yaml"}).find("mpc_config"), std::string::npos);
  EXPECT_NE(fails({"tracking_model", "unknown"}).find("tracking_model"), std::string::npos);
  EXPECT_NE(fails({"arm_joints", std::vector<std::string>{"a", "b"}}).find("arm_joints"), std::string::npos);
  EXPECT_NE(fails({"route_map_boxes", 9}).find("route_map_boxes"), std::string::npos) << "more than the file has";
  const std::string both = fails({"perception", true});
  EXPECT_NE(both.find("perception"), std::string::npos) << both;
  EXPECT_NE(both.find("lidar"), std::string::npos) << both;
}
