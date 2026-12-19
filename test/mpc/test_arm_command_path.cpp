// The arm command path: the MPC's arm state is the reference it streamed (re-anchored on the measured joints beyond
// 0.15 rad), Ok/Fallback cycles stream the plan with point 0 and a braking tail, braking/holding/stale/blocked cycles
// hold once.
#include <gtest/gtest.h>

#include <random>

#include "wholebody/mpc/arm_command_path.hpp"
#include "wholebody/paths.hpp"
#include "wholebody/planner/setup.hpp"
#include "wholebody/mpc/arm_stream.hpp"

namespace mpc = wholebody::mpc;
using wholebody::Vec6;

namespace
{
struct Fixture
{
  wholebody::planner::Setup bench{
    wholebody::medium::load_medium_config(wholebody::share_dir() + "/config/medium.yaml"), wholebody::share_dir() + "/robot",
    wholebody::share_dir() + "/config/operating_envelope.yaml"};
  mpc::MpcConfig config = mpc::load_mpc_config(wholebody::share_dir() + "/config/wholebody_mpc.yaml");
  mpc::ArmCommandPath path{bench.limits(), config, bench.primitives()};

  mpc::State carry() const
  {
    mpc::State x;
    x << 12.0, 0.0, 0.0, bench.poses().at("carry");
    return x;
  }
  // a plan whose arm moves the pan at 0.2 rad/s
  mpc::CycleOutput moving(const mpc::State & x0, mpc::CycleStatus status = mpc::CycleStatus::Ok) const
  {
    mpc::CycleOutput out;
    out.status = status;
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

TEST(ArmCommandPath, StreamsThePlanFromPointZeroToRest)
{
  Fixture f;
  const mpc::State x = f.carry();
  const auto sent = f.path.command(f.moving(x), x, 10.0, nullptr, Eigen::Vector2d::Zero());
  ASSERT_TRUE(sent.has_value());
  const auto & pts = sent->points;
  ASSERT_GE(pts.size(), 3u);
  EXPECT_EQ(pts.front().t, 0.0);
  EXPECT_LT((pts.front().q - x.tail<6>()).norm(), 1e-12);  // offset 0, no reference velocity before the first stream
  // the middle points are the plan's (mpc::plan_stream_points), the last the braking tail at rest
  EXPECT_EQ(pts.back().v, Vec6::Zero());
  const double tail = std::max(0.5, 0.2 / f.bench.limits().qdd_max(0));
  EXPECT_NEAR(pts.back().t, f.config.horizon * f.config.dt + tail, 1e-12);
  EXPECT_NEAR(pts.back().q(0), x(3) + 0.2 * f.config.horizon * f.config.dt + 0.5 * tail * 0.2, 1e-9);
}

TEST(ArmCommandPath, TheMpcSeesTheReferenceUntilItIsFarFromTheJoints)
{
  Fixture f;
  const mpc::State x = f.carry();
  f.path.command(f.moving(x), x, 10.0, nullptr, Eigen::Vector2d::Zero());
  mpc::State measured = x;  // the arm lagging behind its reference
  const mpc::State mpc = f.path.mpc_state(measured, 10.5);
  EXPECT_NEAR(mpc(3), x(3) + 0.2 * 0.5, 1e-6);  // the reference 0.5 s on
  EXPECT_FALSE(f.path.reanchored());
  EXPECT_NEAR(f.path.reference_v()(0), 0.2, 1e-9);
  measured(3) -= 0.2;  // more than 0.15 rad from the reference: re-anchored on the measured joints
  EXPECT_EQ(f.path.mpc_state(measured, 10.5)(3), measured(3));
  EXPECT_TRUE(f.path.reanchored());
}

TEST(ArmCommandPath, HoldsOnceOnBraking)
{
  Fixture f;
  const mpc::State x = f.carry();
  f.path.command(f.moving(x), x, 10.0, nullptr, Eigen::Vector2d::Zero());
  const auto hold = f.path.command(f.moving(x, mpc::CycleStatus::Braking), x, 10.2, nullptr, Eigen::Vector2d::Zero());
  ASSERT_TRUE(hold.has_value());
  ASSERT_EQ(hold->points.size(), 2u);
  const double T = std::max(mpc::kArmHoldMinS, 0.2 / f.bench.limits().qdd_max(0));
  EXPECT_NEAR(hold->points[1].t, T, 1e-9);
  EXPECT_NEAR(hold->points[1].q(0), hold->points[0].q(0) + 0.5 * T * hold->points[0].v(0), 1e-9);
  EXPECT_FALSE(f.path.command(f.moving(x, mpc::CycleStatus::Holding), x, 10.22, nullptr, Eigen::Vector2d::Zero()));  // held
  EXPECT_TRUE(f.path.command(f.moving(x), x, 10.24, nullptr, Eigen::Vector2d::Zero()));  // tracking resumes
  EXPECT_FALSE(f.path.command(f.moving(x, mpc::CycleStatus::GoalReached), x, 10.26, nullptr, Eigen::Vector2d::Zero()));
}

TEST(ArmCommandPath, AHoldMarkedToStreamItsArmPlanStreamsIt)
{
  // The back-off's swing is a hold whose arm part is a short plan (stream_arm_plan). The arm
  // follows a streamed trajectory only, so the path streams it as a tracking cycle's; the hold after it is the one
  // braking hold again. A hold that merely carries a plan (the MPC's holds do) is still held (HoldsOnceOnBraking)
  Fixture f;
  const mpc::State x = f.carry();
  ASSERT_TRUE(f.path.command(f.moving(x, mpc::CycleStatus::Holding), x, 10.0, nullptr, Eigen::Vector2d::Zero()));   // the hold
  ASSERT_FALSE(f.path.command(f.moving(x, mpc::CycleStatus::Holding), x, 10.02, nullptr, Eigen::Vector2d::Zero()));  // held
  mpc::CycleOutput swing = f.moving(x, mpc::CycleStatus::Holding);
  swing.stream_arm_plan = true;
  const auto sent = f.path.command(swing, x, 10.04, nullptr, Eigen::Vector2d::Zero());
  ASSERT_TRUE(sent.has_value());
  EXPECT_GE(sent->points.size(), 3u);
  EXPECT_GT(sent->points.back().q(0), x(3) + 0.2 * f.config.horizon * f.config.dt);  // the plan and its braking tail
  EXPECT_EQ(sent->points.back().v, Vec6::Zero());
  EXPECT_NEAR(f.path.mpc_state(x, 10.14)(3), x(3) + 0.2 * 0.1, 1e-6);  // the MPC's state follows the streamed reference
  const auto hold = f.path.command(f.moving(x, mpc::CycleStatus::Holding), x, 10.14, nullptr, Eigen::Vector2d::Zero());
  ASSERT_TRUE(hold.has_value());  // the swing over: the braking hold, once
  EXPECT_EQ(hold->points.size(), 2u);
  EXPECT_FALSE(f.path.command(f.moving(x, mpc::CycleStatus::Holding), x, 10.16, nullptr, Eigen::Vector2d::Zero()));
  mpc::CycleOutput empty;  // marked, but no stages: nothing to stream, the hold's rule
  empty.status = mpc::CycleStatus::Holding;
  empty.stream_arm_plan = true;
  EXPECT_FALSE(f.path.command(empty, x, 10.18, nullptr, Eigen::Vector2d::Zero()));
}

TEST(ArmCommandPath, AnEmptyPlanSendsNothing)
{
  Fixture f;
  mpc::CycleOutput out;
  out.status = mpc::CycleStatus::Ok;  // no stages
  EXPECT_FALSE(f.path.command(out, f.carry(), 1.0, nullptr, Eigen::Vector2d::Zero()).has_value());
}

TEST(ArmCommandPath, NothingSentMeansMeasuredAtRest)
{
  Fixture f;
  const mpc::State x = f.carry();
  EXPECT_EQ(f.path.mpc_state(x, 3.0), x);
  EXPECT_EQ(f.path.reference_v(), Vec6::Zero());
}

TEST(ArmCommandPath, TheHoldPredictsTheBaseWithTheCyclesTrackingModel)
{
  // the braking hold rolls the base out with the model the cycle planned with
  // (CycleOutput::tracking_model), as a live system's hold does with the controller's: a box 0.085 m beside the carry
  // panel, the base turning at 0.3 rad/s, the pan swinging at -0.5 rad/s (the identity's hold lasts 0.205 s, the
  // model's 0.102 s)
  Fixture f;
  const mpc::State x = f.carry();
  const mpc::CollisionModel model(f.bench.primitives(), f.config.collision);
  auto box_at = [&](double y) {
    mpc::World w;
    w.set_static({wholebody::Box{"box", Eigen::Vector3d(x(0), y, 1.3), Eigen::Vector3d(2.0, 0.2, 0.6), 0.0}});
    return w;
  };
  const double probe = 1.0;
  const double at_probe = model.clearance_with_joints({x}, x.tail<6>(), 0.1, 0.0, box_at(probe));
  const mpc::World world = box_at(probe - (at_probe - 0.085));
  const Eigen::Vector2d base_vw(0.1, 0.3);
  const mpc::TrackingModel tracking = mpc::load_tracking_model(
    wholebody::share_dir() + "/config/tracking_model.yaml");
  auto held = [&](const mpc::TrackingModel & m) {
    mpc::ArmCommandPath path{f.bench.limits(), f.config, f.bench.primitives()};
    mpc::CycleOutput moving = f.moving(x);
    for (auto & u : moving.plan.u) u(2) = -0.5;  // the pan swings the panel towards the box
    for (size_t k = 1; k < moving.plan.x.size(); ++k) moving.plan.x[k](3) = x(3) - 0.5 * f.config.dt * k;
    path.command(moving, x, 10.0, &world, base_vw);
    mpc::CycleOutput braking = f.moving(x, mpc::CycleStatus::Braking);
    braking.tracking_model = m;
    return *path.command(braking, x, 10.1, &world, base_vw);
  };
  const auto with_model = held(tracking), with_identity = held(mpc::TrackingModel{});
  ASSERT_EQ(with_model.points.size(), 2u);
  mpc::State at = x;
  at.tail<6>() = with_model.points[0].q;
  const mpc::ArmHold expected =
    mpc::safe_arm_hold(model, world, 10.1, at, with_model.points[0].v, f.bench.limits(), base_vw, tracking);
  EXPECT_EQ(with_model.points[1].t, expected.duration_s);
  EXPECT_EQ(with_model.points[1].q, expected.target);
  EXPECT_GT((with_model.points[1].q - with_identity.points[1].q).cwiseAbs().maxCoeff() +
              std::abs(with_model.points[1].t - with_identity.points[1].t), 1e-6)
    << "the model made no difference to this hold: the test does not exercise it";
}

TEST(ArmCommandPath, ALateHandOverKeepsTheArmAndTheMpcOnThePlansClock)
{
  // A real-time simulation hands the stream over `offset` after the cycle's time t, and the controller starts it then.
  // The stream counts from the hand-over, and the MPC's reference with it, so the two agree, and the plan's stage 1 is
  // reached at its own time t + dt
  Fixture f;
  const mpc::State x = f.carry();
  const double t = 3.0, offset = 0.006;
  auto sent = f.path.command(f.moving(x), x, t, nullptr, Eigen::Vector2d::Zero(), offset);
  ASSERT_TRUE(sent.has_value());
  sent->start_time = t + offset;  // the controller starts it on receipt
  for (const double T : {t + offset, t + 0.02, t + 0.05, t + f.config.dt}) {
    Vec6 q_jtc, v_jtc;
    mpc::sample_stream(*sent, x.tail<6>(), T, q_jtc, v_jtc);
    EXPECT_LT((f.path.mpc_state(x, T).tail<6>() - q_jtc).cwiseAbs().maxCoeff(), 1e-12) << "T - t = " << T - t;
  }
  Vec6 q1, v1;
  mpc::sample_stream(*sent, x.tail<6>(), t + f.config.dt, q1, v1);
  EXPECT_NEAR(q1(0), x(3) + 0.2 * f.config.dt, 1e-9);
}
