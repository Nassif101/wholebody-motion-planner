// The robot behind ROS topics, against a robot in this process that publishes and executes what a real one would.
#include <gtest/gtest.h>

#include <cmath>
#include <cstring>

#include "fake_robot.hpp"
#include "wholebody_ros/ros_robot.hpp"

namespace wr = wholebody::ros;
using fake::FakeRobot;
using fake::kCycle;
using fake::kStart;

namespace
{
class Ros : public testing::Test
{
protected:
  void SetUp() override { rclcpp::init(0, nullptr); }
  void TearDown() override
  {
    robot.reset();
    sim.reset();
    if (rclcpp::ok()) rclcpp::shutdown();
  }
  static rclcpp::Node::SharedPtr make_node(bool sim_time = true)
  {
    return std::make_shared<rclcpp::Node>("planner",
                                          rclcpp::NodeOptions().parameter_overrides({{"use_sim_time", sim_time}}));
  }
  static wr::RosRobotOptions options()
  {
    wr::RosRobotOptions options;
    options.breakaway.rest_linear_mps = 0.01;
    options.breakaway.rest_yaw_radps = 0.02;
    options.lidar = false;
    return options;
  }
  // The robot and its adapter, connected, the first state in.
  void start(FakeRobot::Options o = {})
  {
    connect(o);
    come_in();
    robot->wait_for_state(1.0);
  }
  // The state as it stands (and a cloud) until it has come in. A message sent while the middleware still matches its two
  // ends is lost; a robot sends the next one.
  void come_in(bool cloud = false)
  {
    ASSERT_TRUE(fake::wait_until([&] {
      sim->publish();
      if (cloud) sim->publish_cloud(sim->stamp(), "lidar", kPoint);
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      return robot->missing().empty();
    })) << robot->missing();
  }
  void connect(FakeRobot::Options o = {}, wr::RosRobotOptions with = options())
  {
    sim = std::make_unique<FakeRobot>(o);
    robot = std::make_unique<wr::RosRobot>(make_node(), with);
    ASSERT_TRUE(fake::wait_until([&] {
      return sim->listeners() > 0 && (!with.lidar || sim->cloud_listeners() > 0) && sim->hears_commands();
    }));
  }
  // The same with the lidar: its first cloud is there and taken, so its transform is known too.
  void start_with_lidar(FakeRobot::Options o = {}, double cloud_timeout_s = 60.0)
  {
    auto with = options();
    with.lidar = true;
    with.cloud_timeout_s = cloud_timeout_s;
    connect(o, with);
    come_in(true);
    robot->wait_for_state(1.0);
    ASSERT_TRUE(fake::wait_until([&] {
      sim->publish_cloud(kStart, "lidar", kPoint);
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      return !robot->take_scans().empty();
    }));
    std::this_thread::sleep_for(std::chrono::milliseconds(50));  // the copies of it on their way
    robot->take_scans();
    dropped_before = robot->counts().clouds_dropped;
  }
  std::vector<wholebody::routing::LidarObservation> wait_for_scans(std::size_t n)
  {
    std::vector<wholebody::routing::LidarObservation> scans;
    EXPECT_TRUE(fake::wait_until([&] {
      for (auto & s : robot->take_scans()) scans.push_back(s);
      return scans.size() >= n;
    }));
    return scans;
  }
  static const std::vector<std::array<float, 3>> kPoint;
  long dropped_before = 0;  // copies of the first cloud
  std::string failure_of(const std::function<void()> & call)
  {
    try {
      call();
    } catch (const std::runtime_error & e) {
      return e.what();
    }
    return "no exception";
  }
  std::unique_ptr<FakeRobot> sim;
  std::unique_ptr<wr::RosRobot> robot;
};

const std::vector<std::array<float, 3>> Ros::kPoint = {{1.0F, 0.0F, 0.0F}};

wholebody::RobotCommand drive(double v, double omega)
{
  wholebody::RobotCommand c;
  c.v = v;
  c.omega = omega;
  return c;
}
}  // namespace

TEST_F(Ros, ReportsTheStateInTheMapFrame)
{
  FakeRobot::Options o;
  o.map_from_odom = {1.0, 2.0, M_PI / 2};
  o.start = {3.0, 0.5, 0.2};
  o.arm << 0.1, 0.2, 0.3, 0.4, 0.5, 0.6;
  start(o);
  const auto & x = robot->state();
  EXPECT_NEAR(x(0), 0.5, 1e-9);
  EXPECT_NEAR(x(1), 5.0, 1e-9);
  EXPECT_NEAR(x(2), M_PI / 2 + 0.2, 1e-9);
  for (int i = 0; i < 6; ++i) EXPECT_DOUBLE_EQ(x(3 + i), 0.1 * (i + 1));
  EXPECT_TRUE(robot->at_rest());
  EXPECT_TRUE(robot->executed().isZero());
}

TEST_F(Ros, TheClockStartsAtTheFirstState)
{
  start();
  EXPECT_EQ(robot->time(), 0.0);
  EXPECT_GE(robot->now(), 0.0);
  EXPECT_LT(robot->now(), 1.0);
}

TEST_F(Ros, AStepSendsTheCommandAndWaitsOneCycle)
{
  start();
  for (int k = 1; k <= 50; ++k) {
    robot->step(drive(0.3, 0.1), kCycle);
    ASSERT_NEAR(robot->time(), k * kCycle, 1e-9);
    ASSERT_EQ(robot->cycles_advanced(), 1);
  }
  EXPECT_EQ(sim->twist(), (std::array<double, 2>{0.3, 0.1}));
  EXPECT_DOUBLE_EQ(robot->executed()(0), 0.3);
  EXPECT_DOUBLE_EQ(robot->executed()(1), 0.1);
  EXPECT_FALSE(robot->at_rest());
  EXPECT_NEAR(robot->state()(2), 0.1, 1e-9) << "50 cycles at 0.1 rad/s";
  EXPECT_EQ(robot->counts().steps, 50);
  EXPECT_EQ(robot->counts().late_steps, 0);
}

TEST_F(Ros, ALateStepSkipsCycles)
{
  start();
  robot->step(drive(0.0, 0.0), kCycle);
  sim->advance(5);  // the planner took five cycles over this one
  ASSERT_TRUE(fake::wait_until([&] { return robot->now() >= 6 * kCycle - 1e-6; }));
  std::this_thread::sleep_for(std::chrono::milliseconds(50));  // the state follows the clock
  robot->step(drive(0.1, 0.0), kCycle);
  const long first = robot->cycles_advanced();
  EXPECT_GE(first, 5);
  EXPECT_LE(first, 6);
  EXPECT_NEAR(robot->time(), (1 + first) * kCycle, 1e-9);
  EXPECT_EQ(robot->counts().late_steps, 1);
  robot->step(drive(0.1, 0.0), kCycle);  // and goes on cycle by cycle
  EXPECT_LE(robot->cycles_advanced(), 2);
  EXPECT_NEAR(robot->time(), (1 + first + robot->cycles_advanced()) * kCycle, 1e-9);
}

TEST_F(Ros, StatesOffTheCyclesRateKeepTheRate)
{
  // a robot that reports every 19.9 ms: each state is a little early for its cycle, and one is left out when the
  // earliness adds up; the cycles stay 20 ms long on average and none counts as late
  FakeRobot::Options o;
  o.period = 0.0199;
  o.one_cycle_per_twist = false;
  start(o);
  sim->run(2.0);
  long cycles = 0;
  for (int i = 0; i < 200; ++i) {
    robot->step(drive(0.0, 0.0), kCycle);
    cycles += robot->cycles_advanced();
    const double ahead = robot->time() - static_cast<double>(cycles) * kCycle;
    ASSERT_GE(ahead, -0.0051) << "never more than a quarter cycle early";
    ASSERT_LE(ahead, 0.0201);
  }
  EXPECT_LE(robot->counts().late_steps, 10) << "0 on a host that keeps up";
}

TEST_F(Ros, ANewArmTrajectoryIsSentOnce)
{
  start();
  auto command = drive(0.0, 0.0);
  robot->step(command, kCycle);
  EXPECT_TRUE(sim->trajectories().empty()) << "none before the first";
  wholebody::ArmTrajectory trajectory;
  trajectory.start_time = robot->time();
  trajectory.points.push_back({0.1, wholebody::Vec6::Constant(0.2), wholebody::Vec6::Zero()});
  command.arm_trajectory = trajectory;
  for (int i = 0; i < 3; ++i) robot->step(command, kCycle);  // the one in effect, every cycle
  command.arm_trajectory->start_time = robot->time();
  robot->step(command, kCycle);
  ASSERT_TRUE(fake::wait_until([&] { return sim->trajectories().size() >= 2; }));
  robot->step(command, kCycle);
  const auto sent = sim->trajectories();
  ASSERT_EQ(sent.size(), 2u);
  EXPECT_NEAR(wr::seconds(sent[0].header.stamp), kStart + 1 * kCycle, 1e-6) << "in ROS time";
  EXPECT_NEAR(wr::seconds(sent[1].header.stamp), kStart + 4 * kCycle, 1e-6);
  EXPECT_EQ(sent[0].joint_names.front(), "shoulder_pan_joint");
}

TEST_F(Ros, AfterASecondOfZerosItIsSilent)
{
  FakeRobot::Options o;
  o.one_cycle_per_twist = false;
  start(o);
  sim->run(4.0);
  const auto steps = [&](int n, double v) {
    const long before = sim->twists();
    for (int i = 0; i < n; ++i) robot->step(drive(v, 0.0), kCycle);
    std::this_thread::sleep_for(std::chrono::milliseconds(50));  // the last ones arrive
    return sim->twists() - before;
  };
  EXPECT_EQ(steps(50, 0.0), 50) << "for a second it says stop";
  EXPECT_EQ(steps(20, 0.0), 0);
  EXPECT_EQ(steps(5, 0.1), 5);
  EXPECT_EQ(steps(10, 0.0), 10);
}

TEST_F(Ros, WaitForStateNamesWhatIsMissing)
{
  FakeRobot::Options o;
  o.joint_states = false;
  connect(o);
  sim->run(1.0);
  ASSERT_TRUE(fake::wait_until([&] { return robot->missing().find("/odom") == std::string::npos; }));
  const std::string what = failure_of([&] { robot->wait_for_state(0.5); });
  EXPECT_NE(what.find("/joint_states"), std::string::npos) << what;
  EXPECT_EQ(what.find("/odom"), std::string::npos) << what;
  EXPECT_EQ(sim->twists(), 0);
}

TEST_F(Ros, WaitForStateRefusesStampsOfAnotherClock)
{
  // the node on the wall clock, the robot on simulated time: use_sim_time forgotten
  sim = std::make_unique<FakeRobot>(FakeRobot::Options{});
  robot = std::make_unique<wr::RosRobot>(make_node(false), options());
  ASSERT_TRUE(fake::wait_until([&] { return sim->listeners() > 0; }));
  const std::string what = failure_of([&] {
    std::thread publisher([&] {
      for (int i = 0; i < 20; ++i) {
        sim->advance();
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
      }
    });
    try {
      robot->wait_for_state(0.5);
    } catch (...) {
      publisher.join();
      throw;
    }
    publisher.join();
  });
  EXPECT_NE(what.find("use_sim_time"), std::string::npos) << what;
}

TEST_F(Ros, AStepWithoutStateThrowsAndSendsNothingMore)
{
  auto with = options();
  with.state_timeout_s = 0.5;
  connect({}, with);
  come_in();
  robot->wait_for_state(1.0);
  robot->step(drive(0.2, 0.0), kCycle);
  sim->pause();
  const auto before = std::chrono::steady_clock::now();
  const std::string what = failure_of([&] { robot->step(drive(0.2, 0.0), kCycle); });
  const double waited = std::chrono::duration<double>(std::chrono::steady_clock::now() - before).count();
  EXPECT_NE(what.find("/odom"), std::string::npos) << what;
  EXPECT_GE(waited, 0.5);
  EXPECT_LT(waited, 1.5);
  robot->stop();
  ASSERT_TRUE(fake::wait_until([&] { return sim->twists() == 3; }));
  EXPECT_EQ(sim->twist(), (std::array<double, 2>{0.0, 0.0}));
  // stopped for good: what is still on its way from the planner does not move the robot again
  EXPECT_NE(failure_of([&] { robot->step(drive(0.2, 0.0), kCycle); }).find("stopped"), std::string::npos);
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  EXPECT_EQ(sim->twists(), 3);
}

TEST_F(Ros, AClockThatJumpsBackThrows)
{
  start();
  for (int i = 0; i < 50; ++i) robot->step(drive(0.1, 0.0), kCycle);
  sim->restart_clock();
  std::string what;
  // the message may come during the step it meets
  for (int i = 0; i < 3 && what.find("backwards") == std::string::npos; ++i)
    what = failure_of([&] { robot->step(drive(0.1, 0.0), kCycle); });
  EXPECT_NE(what.find("backwards"), std::string::npos) << what;
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  const long twists = sim->twists();
  EXPECT_NE(failure_of([&] { robot->step(drive(0.1, 0.0), kCycle); }).find("backwards"), std::string::npos);
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  EXPECT_EQ(sim->twists(), twists) << "nothing more is sent";
}

TEST_F(Ros, AMessageOutOfItsTurnIsLeftOut)
{
  start();
  for (int i = 0; i < 10; ++i) robot->step(drive(0.1, 0.0), kCycle);
  sim->publish_odometry(sim->stamp() - 0.001);
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  for (int i = 0; i < 5; ++i) robot->step(drive(0.1, 0.0), kCycle);
  EXPECT_NEAR(robot->time(), 15 * kCycle, 1e-9);
  EXPECT_NEAR(robot->state()(0), 0.03, 1e-9);
}

TEST_F(Ros, ASimulatorRestartedBeforeTheStartIsNoMatter)
{
  auto with = options();
  with.lidar = true;
  connect({}, with);
  sim->advance(100);
  come_in(true);
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  sim->restart_clock();
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  come_in(true);  // TF forgets what it knew when the clock goes back
  robot->wait_for_state(5.0);
  for (int i = 0; i < 5; ++i) robot->step(drive(0.1, 0.0), kCycle);
  sim->publish_cloud(kStart + 3 * kCycle, "map", kPoint);
  EXPECT_EQ(wait_for_scans(1).size(), 1u) << "the states from before are gone: it is not older than they are";
  EXPECT_NEAR(robot->time(), 5 * kCycle, 1e-9);
  EXPECT_NEAR(sim->stamp(), kStart + 5 * kCycle, 1e-9);
}

TEST_F(Ros, JointStatesOnAnotherClockAreNamed)
{
  FakeRobot::Options o;
  o.joint_stamps_off = -fake::kStart;
  connect(o);
  come_in();
  const std::string what = failure_of([&] { robot->wait_for_state(0.5); });
  EXPECT_NE(what.find("/joint_states"), std::string::npos) << what;
  EXPECT_NE(what.find("stamps"), std::string::npos) << what;
}

TEST_F(Ros, HearsABestEffortRobot)
{
  FakeRobot::Options o;
  o.best_effort = true;
  start(o);
  robot->step(drive(0.1, 0.0), kCycle);
  EXPECT_NEAR(robot->time(), kCycle, 1e-9);
}

TEST_F(Ros, AShutdownOfRosStopsTheRobotFirst)
{
  start();
  robot->step(drive(0.3, 0.0), kCycle);
  EXPECT_EQ(sim->twist()[0], 0.3);
  rclcpp::shutdown();
  EXPECT_TRUE(fake::wait_until([&] { return sim->twist() == std::array<double, 2>{0.0, 0.0}; }, 2.0));
}

TEST_F(Ros, ShutdownEndsAWait)
{
  start();
  sim->pause();
  std::thread off([] {
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    rclcpp::shutdown();
  });
  const auto before = std::chrono::steady_clock::now();
  const std::string what = failure_of([&] { robot->step(drive(0.1, 0.0), kCycle); });
  off.join();
  EXPECT_NE(what.find("shut"), std::string::npos) << what;
  EXPECT_LT(std::chrono::duration<double>(std::chrono::steady_clock::now() - before).count(), 1.5);
  robot->stop();  // no message can go out any more: no exception
}

TEST_F(Ros, AScanHasItsSensorAndTheRobotAtItsStamp)
{
  FakeRobot::Options o;
  o.map_from_odom = {1.0, 2.0, M_PI / 2};
  start_with_lidar(o);
  for (int i = 0; i < 10; ++i) robot->step(drive(0.5, 0.0), kCycle);  // 0.1 m along the odometry's x, the map's y
  sim->publish_cloud(kStart + 5 * kCycle, "lidar", {{1.0F, 0.0F, 0.0F}, {0.0F, 0.0F, 0.0F}});
  const auto scans = wait_for_scans(1);
  ASSERT_EQ(scans.size(), 1u);
  EXPECT_NO_THROW(wholebody::routing::validate(scans[0]));
  EXPECT_NEAR(scans[0].t_end, 5 * kCycle, 1e-6);
  EXPECT_EQ(scans[0].rays, 2);
  ASSERT_EQ(scans[0].batches.size(), 1u);
  const auto & b = scans[0].batches[0];
  EXPECT_NEAR(b.sensor.x, 1.0, 1e-6);
  EXPECT_NEAR(b.sensor.y, 2.0 + 0.05 + 0.2, 1e-6) << "0.2 m ahead of the base, where it was at the stamp";
  EXPECT_NEAR(b.sensor.z, 0.5, 1e-6);
  EXPECT_NEAR(b.robot.base.y, 2.05, 1e-6);
  const auto p = wholebody::routing::to_map(b, scans[0].points[0]);
  EXPECT_NEAR(p[0], 1.0, 1e-6);
  EXPECT_NEAR(p[1], 3.25, 1e-6);
}

TEST_F(Ros, ALocalizationsCorrectionMovesTheRobotAndNotItsOldScans)
{
  FakeRobot::Options o;
  o.localized = true;
  start_with_lidar(o);
  for (int i = 0; i < 8; ++i) robot->step(drive(0.0, 0.0), kCycle);
  sim->correct({0.3, 0.0, 0.0});
  for (int i = 0; i < 4; ++i) robot->step(drive(0.0, 0.0), kCycle);
  EXPECT_TRUE(fake::wait_until([&] {
    robot->step(drive(0.0, 0.0), kCycle);
    return std::abs(robot->state()(0) - 0.3) < 1e-6;
  }));
  sim->publish_cloud(kStart + 5 * kCycle, "lidar", kPoint);  // from before the correction
  const auto scans = wait_for_scans(1);
  ASSERT_EQ(scans.size(), 1u);
  const auto & b = scans[0].batches.at(0);
  EXPECT_NEAR(b.sensor.x, 0.2, 1e-6);
  EXPECT_NEAR(b.robot.base.x, 0.0, 1e-6) << "the sensor stays 0.2 m ahead of the base";
}

TEST_F(Ros, ALocalizationThatStopsIsCounted)
{
  FakeRobot::Options o;
  o.localized = true;
  start(o);
  for (int i = 0; i < 60; ++i) robot->step(drive(0.1, 0.0), kCycle);
  EXPECT_EQ(robot->counts().stale_pose_steps, 0);
  sim->lose_localization();
  for (int i = 0; i < 100; ++i) robot->step(drive(0.1, 0.0), kCycle);
  EXPECT_NEAR(static_cast<double>(robot->counts().stale_pose_steps), 50.0, 3.0) << "from a second on";
}

TEST_F(Ros, WithTheLidarALostLocalizationEndsTheRun)
{
  // the clouds still come, but nobody knows where in the map they were taken
  FakeRobot::Options o;
  o.localized = true;
  start_with_lidar(o, 0.5);
  sim->lose_localization();
  std::string what = "no exception";
  for (int i = 0; i < 100 && what == "no exception"; ++i) {
    if (i % 5 == 0) sim->publish_cloud(sim->stamp(), "lidar", kPoint);
    robot->take_scans();
    what = failure_of([&] { robot->step(drive(0.1, 0.0), kCycle); });
  }
  EXPECT_NE(what.find("no transform"), std::string::npos) << what;
}

TEST_F(Ros, AScanAheadOfTheStateWaits)
{
  start_with_lidar();
  robot->step(drive(0.0, 0.0), kCycle);
  // in the map's own frame, which needs no transform: only the stamp holds it back
  sim->publish_cloud(kStart + 4 * kCycle, "map", kPoint);
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  EXPECT_TRUE(robot->take_scans().empty());
  for (int i = 0; i < 4; ++i) robot->step(drive(0.0, 0.0), kCycle);
  EXPECT_EQ(wait_for_scans(1).size(), 1u);
  EXPECT_EQ(robot->counts().clouds_dropped, dropped_before);
}

TEST_F(Ros, AScanWaitsForItsTransform)
{
  start_with_lidar();
  for (int i = 0; i < 5; ++i) robot->step(drive(0.0, 0.0), kCycle);
  sim->publish_cloud(kStart + 5 * kCycle, "second_lidar", kPoint);
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  EXPECT_TRUE(robot->take_scans().empty());
  EXPECT_EQ(robot->counts().clouds_dropped, dropped_before);
  sim->mount("second_lidar");
  EXPECT_EQ(wait_for_scans(1).size(), 1u);
}

TEST_F(Ros, UnusableCloudsAreDroppedAndCounted)
{
  start_with_lidar();
  for (int i = 0; i < 100; ++i) robot->step(drive(0.0, 0.1), kCycle);
  sim->publish_cloud(kStart + 5 * kCycle, "lidar", kPoint);          // older than the states kept
  sim->publish_cloud(kStart + 80 * kCycle, "lidar", kPoint);
  sim->publish_cloud(kStart + 80 * kCycle, "lidar", kPoint);         // the same stamp again
  sim->publish_cloud(kStart + 81 * kCycle, "nowhere", kPoint);       // a frame TF does not know
  sim->publish_cloud(kStart + 82 * kCycle, "lidar", kPoint, false);  // no field z
  sim->publish_cloud(1.0, "lidar", kPoint);                          // a clock of its own: behind
  sim->publish_cloud(kStart + 1000.0, "lidar", kPoint);              // and ahead
  sim->publish_cloud(kStart + 83 * kCycle, "lidar", kPoint);
  const auto scans = wait_for_scans(2);
  ASSERT_EQ(scans.size(), 2u);
  EXPECT_NEAR(scans[0].t_end, 80 * kCycle, 1e-6);
  EXPECT_NEAR(scans[1].t_end, 83 * kCycle, 1e-6);
  EXPECT_GT(scans[1].scan, scans[0].scan);
  EXPECT_EQ(robot->counts().clouds_dropped - dropped_before, 6);
}

TEST_F(Ros, WaitForStateWaitsForTheLidarToo)
{
  auto with = options();
  with.lidar = true;
  connect({}, with);
  sim->run(1.0);
  ASSERT_TRUE(fake::wait_until([&] { return robot->missing().find("/odom") == std::string::npos; }));
  const std::string what = failure_of([&] { robot->wait_for_state(0.5); });
  EXPECT_NE(what.find("/livox/lidar"), std::string::npos) << what;
}

TEST_F(Ros, WaitForStateWaitsForTheLidarsTransform)
{
  auto with = options();
  with.lidar = true;
  connect({}, with);
  ASSERT_TRUE(fake::wait_until([&] {
    sim->publish();
    sim->publish_cloud(sim->stamp(), "late_lidar", kPoint);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    const std::string still = robot->missing();
    return still.find("/odom") == std::string::npos && still.find("/livox/lidar") == std::string::npos;
  }));
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  EXPECT_NE(robot->missing().find("late_lidar"), std::string::npos) << robot->missing();
  sim->mount("late_lidar");
  EXPECT_TRUE(fake::wait_until([&] {
    sim->publish();
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    return robot->missing().empty();
  })) << robot->missing();
}

TEST_F(Ros, AStepThatFailedIsTheLast)
{
  auto with = options();
  with.state_timeout_s = 0.3;
  connect({}, with);
  come_in();
  robot->wait_for_state(1.0);
  sim->pause();
  EXPECT_NE(failure_of([&] { robot->step(drive(0.2, 0.0), kCycle); }).find("/odom"), std::string::npos);
  ASSERT_TRUE(fake::wait_until([&] { return sim->twists() == 1; }));
  EXPECT_NE(failure_of([&] { robot->step(drive(0.2, 0.0), kCycle); }), "no exception");
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  EXPECT_EQ(sim->twists(), 1) << "nothing is sent after a failure";
}

TEST_F(Ros, ALidarWithoutASingleReturnIsBlind)
{
  start_with_lidar({}, 0.5);
  std::string what = "no exception";
  for (int i = 0; i < 60 && what == "no exception"; ++i) {
    if (i % 5 == 0) sim->publish_cloud(sim->stamp(), "lidar", {{0.0F, 0.0F, 0.0F}, {NAN, NAN, NAN}});
    robot->take_scans();
    what = failure_of([&] { robot->step(drive(0.1, 0.0), kCycle); });
  }
  EXPECT_NE(what.find("no return"), std::string::npos) << what;
}

TEST_F(Ros, ALidarThatGoesBlindEndsTheRun)
{
  // clouds come, but none can be used: the planner would see nobody
  start_with_lidar({}, 0.5);
  std::string what = "no exception";
  int steps = 0;
  for (; steps < 60 && what == "no exception"; ++steps) {
    if (steps % 5 == 0) sim->publish_cloud(1.0 + steps * kCycle, "lidar", kPoint);
    robot->take_scans();
    what = failure_of([&] { robot->step(drive(0.1, 0.0), kCycle); });
  }
  EXPECT_NE(what.find("/livox/lidar"), std::string::npos) << what;
  EXPECT_NE(what.find("stamp"), std::string::npos) << "and why: " << what;
  EXPECT_GE(steps, 25);
  EXPECT_LE(steps, 28) << "0.5 s";
}

TEST_F(Ros, NowIsNeverBehindTheStateWhenTheClockIs)
{
  FakeRobot::Options o;
  o.clock_behind = 0.06;
  start(o);
  EXPECT_LT(robot->now(), 1.0);
  for (int i = 0; i < 20; ++i) {
    robot->step(drive(0.1, 0.0), kCycle);
    ASSERT_GE(robot->now(), robot->time());
  }
}

TEST_F(Ros, NowStandsWhileAClockIsSetBack)
{
  start();
  sim->publish_clock(kStart + 0.3);
  ASSERT_TRUE(fake::wait_until([&] { return robot->now() > 0.29; }));
  sim->publish_clock(kStart + 0.2);
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  EXPECT_NEAR(robot->now(), 0.3, 1e-6);
  sim->publish_clock(kStart + 0.4);
  EXPECT_TRUE(fake::wait_until([&] { return robot->now() > 0.39; }));
}

TEST_F(Ros, NowBeforeTheStartDoesNotSpoilIt)
{
  connect();
  come_in();
  EXPECT_EQ(robot->now(), 0.0);
  robot->wait_for_state(5.0);
  for (int i = 0; i < 10; ++i) robot->step(drive(0.1, 0.0), kCycle);
  EXPECT_LT(robot->now(), 1.0);
}

TEST_F(Ros, NowNeverRunsBehindTheStateNorBack)
{
  start();
  std::atomic<bool> done{false};
  std::atomic<long> back{0};
  std::thread reader([&] {  // as the planner's threads read it while the robot steps
    double last = 0.0;
    while (!done) {
      const double now = robot->now();
      if (!(now >= last)) ++back;
      last = now;
    }
  });
  for (int i = 0; i < 200; ++i) {
    robot->step(drive(0.1, 0.0), kCycle);
    EXPECT_GE(robot->now(), robot->time());
  }
  done = true;
  reader.join();
  EXPECT_EQ(back, 0);
}
