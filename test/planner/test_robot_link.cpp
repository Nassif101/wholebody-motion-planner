// The robot link: a robot that takes joint velocities gets the MPC's command as it is; an arm that follows
// trajectories gets the streamed plan, and the MPC sees the stream's reference in place of the measured joints.
#include <gtest/gtest.h>

#include <limits>

#include "wholebody/medium/problem.hpp"
#include "wholebody/mpc/arm_stream.hpp"
#include "wholebody/paths.hpp"
#include "wholebody/planner/robot_link.hpp"
#include "wholebody/planner/setup.hpp"

namespace wb = wholebody;
namespace mpc = wholebody::mpc;

namespace
{
// A robot that keeps its state and records the commands it gets.
class RecordingRobot : public wb::Robot
{
public:
  RecordingRobot(const mpc::State & x, bool trajectories) : x_(x), trajectories_(trajectories) {}
  double time() const override { return t_; }
  const mpc::State & state() const override { return nan_report ? nan_ : x_; }
  const mpc::Control & executed() const override { return executed_; }
  bool at_rest() const override { return true; }
  bool follows_arm_trajectories() const override { return trajectories_; }
  double now() const override { return t_ + ahead_s; }
  void step(const wb::RobotCommand & command, double dt) override
  {
    commands.push_back(command);
    t_ += dt;
  }
  std::vector<wb::RobotCommand> commands;
  bool nan_report = false;
  double ahead_s = 0.0;  // how far the robot's clock has run on since its state

private:
  mpc::State nan_ = mpc::State::Constant(std::numeric_limits<double>::quiet_NaN());
  mpc::State x_;
  mpc::Control executed_ = mpc::Control::Zero();
  bool trajectories_;
  double t_ = 0.0;
};

struct Fixture
{
  wb::planner::Setup setup{wb::medium::load_medium_config(wb::share_dir() + "/config/medium.yaml"),
                           wb::share_dir() + "/robot", wb::share_dir() + "/config/operating_envelope.yaml"};
  mpc::MpcConfig config = mpc::load_mpc_config(wb::share_dir() + "/config/wholebody_mpc.yaml");

  mpc::State carry() const
  {
    mpc::State x;
    x << 2.0, 1.0, 0.3, setup.poses().at("carry");
    return x;
  }
  // a plan whose arm moves the pan at 0.2 rad/s
  mpc::CycleOutput moving(const mpc::State & x0) const
  {
    mpc::CycleOutput out;
    out.status = mpc::CycleStatus::Ok;
    mpc::State x = x0;
    for (int k = 0; k <= config.horizon; ++k) {
      out.plan.x.push_back(x);
      if (k < config.horizon) {
        mpc::Control u = mpc::Control::Zero();
        u(2) = 0.2;
        out.plan.u.push_back(u);
        x(3) += 0.2 * config.dt;
      }
    }
    return out;
  }
};
}  // namespace

TEST(RobotLink, VelocityRobotGetsTheMpcCommand)
{
  Fixture f;
  RecordingRobot robot(f.carry(), false);
  wb::planner::RobotLink link(robot, f.setup.limits(), f.config, f.setup.primitives());
  mpc::Control u;
  u << 0.3, -0.2, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06;
  const mpc::CycleOutput cycle = f.moving(f.carry());
  link.step(u, cycle, 0.0, 0.02);
  ASSERT_EQ(robot.commands.size(), 1u);
  const wb::RobotCommand & c = robot.commands.front();
  EXPECT_EQ(c.v, 0.3);
  EXPECT_EQ(c.omega, -0.2);
  EXPECT_EQ(c.arm_velocity, u.tail<6>());
  EXPECT_FALSE(c.arm_trajectory);
  EXPECT_EQ(link.state(), robot.state()) << "the MPC sees the measured state";
  EXPECT_FALSE(link.previous_arm_velocity());
  EXPECT_EQ(link.last_cycle().plan.x.size(), cycle.plan.x.size());
}

TEST(RobotLink, TrajectoryArmGetsTheStreamAndTheReference)
{
  Fixture f;
  const mpc::State measured = f.carry();
  RecordingRobot robot(measured, true);
  wb::planner::RobotLink link(robot, f.setup.limits(), f.config, f.setup.primitives());
  EXPECT_EQ(link.state(), measured) << "before any stream the reference is the measured state";
  mpc::Control u = mpc::Control::Zero();
  u(0) = 0.3;
  u(2) = 0.2;
  link.step(u, f.moving(measured), 0.0, 0.02);
  ASSERT_EQ(robot.commands.size(), 1u);
  const wb::RobotCommand & c = robot.commands.front();
  EXPECT_EQ(c.v, 0.3);
  ASSERT_TRUE(c.arm_trajectory);
  EXPECT_EQ(c.arm_trajectory->start_time, 0.0) << "the trajectory starts at the cycle's time";
  ASSERT_GE(c.arm_trajectory->points.size(), 3u);
  EXPECT_EQ(c.arm_trajectory->points.back().v, wb::Vec6::Zero()) << "the stream ends at rest";

  // the MPC's arm state is the stream sampled at the robot's clock, not the joints the robot measured
  wb::Vec6 q, v;
  mpc::sample_stream(*c.arm_trajectory, measured.tail<6>(), robot.time(), q, v);
  EXPECT_LT((link.state().tail<6>() - q).cwiseAbs().maxCoeff(), 1e-12);
  EXPECT_GT(link.state()(3) - measured(3), 0.0) << "the reference moved on with the plan";
  EXPECT_EQ(link.state().head<3>(), measured.head<3>());
  EXPECT_LT((link.executed().tail<6>() - v).cwiseAbs().maxCoeff(), 1e-12);
  ASSERT_TRUE(link.previous_arm_velocity());
  EXPECT_LT((*link.previous_arm_velocity() - v).cwiseAbs().maxCoeff(), 1e-12);

  // a hold streams once; the next cycle, with nothing new, resends the trajectory in effect
  mpc::CycleOutput hold;
  hold.status = mpc::CycleStatus::Holding;
  link.step(mpc::Control::Zero(), hold, 0.02, 0.02);
  link.step(mpc::Control::Zero(), hold, 0.04, 0.02);
  ASSERT_EQ(robot.commands.size(), 3u);
  ASSERT_TRUE(robot.commands[1].arm_trajectory);
  EXPECT_EQ(robot.commands[1].arm_trajectory->start_time, 0.02) << "the hold's own trajectory";
  ASSERT_TRUE(robot.commands[2].arm_trajectory);
  EXPECT_EQ(robot.commands[2].arm_trajectory->start_time, 0.02) << "resent";
}

TEST(RobotLink, InRealTimeTheArmTrajectoryStartsAtTheHandOver)
{
  // the robot's clock is 30 ms past the state the cycle was computed from: the trajectory starts then, made for that
  // start (the plan's first 30 ms are behind it); in lockstep the robot's now() is not read
  Fixture f;
  const mpc::State measured = f.carry();
  mpc::Control u = mpc::Control::Zero();
  u(2) = 0.2;
  const auto first = [&](bool realtime) {
    RecordingRobot robot(measured, true);
    robot.ahead_s = 0.03;
    wb::planner::RobotLink link(robot, f.setup.limits(), f.config, f.setup.primitives(), nullptr, realtime);
    link.step(u, f.moving(measured), 0.0, 0.02);
    return *robot.commands.at(0).arm_trajectory;
  };
  const wb::ArmTrajectory lockstep = first(false), realtime = first(true);
  EXPECT_EQ(lockstep.start_time, 0.0);
  EXPECT_EQ(realtime.start_time, 0.03);
  // both follow the same plan on the robot's clock: at 0.1 s the pan is where the plan has it
  wb::Vec6 q_lockstep, q_realtime, v;
  mpc::sample_stream(lockstep, measured.tail<6>(), 0.1, q_lockstep, v);
  mpc::sample_stream(realtime, measured.tail<6>(), 0.1, q_realtime, v);
  EXPECT_NEAR(q_realtime(0), q_lockstep(0), 1e-3);
  EXPECT_GT(q_lockstep(0) - measured(3), 0.01) << "the pan moved";
}

TEST(RobotLink, KeepsTheLastFiniteReport)
{
  Fixture f;
  RecordingRobot robot(f.carry(), true);
  wb::planner::RobotLink link(robot, f.setup.limits(), f.config, f.setup.primitives());
  mpc::Control u = mpc::Control::Zero();
  u(2) = 0.2;
  link.step(u, f.moving(f.carry()), 0.0, 0.02);
  ASSERT_TRUE(link.report_finite());
  const mpc::State before = link.state();
  const mpc::Control executed = link.executed();
  robot.nan_report = true;
  link.step(u, f.moving(f.carry()), 0.02, 0.02);
  EXPECT_FALSE(link.report_finite());
  EXPECT_EQ(link.state(), before) << "the MPC never sees a report that is not finite";
  EXPECT_EQ(link.executed(), executed);
  robot.nan_report = false;
  link.step(u, f.moving(f.carry()), 0.04, 0.02);
  EXPECT_TRUE(link.report_finite());
  EXPECT_TRUE(link.state().allFinite());
}
