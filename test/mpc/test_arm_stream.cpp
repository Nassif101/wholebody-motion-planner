// How an arm's trajectory controller samples a streamed trajectory: the hold before anything was sent, the first point
// before it starts, a cubic Hermite spline between points, and rest at the last point.
#include <gtest/gtest.h>

#include "wholebody/mpc/arm_stream.hpp"

using namespace wholebody::mpc;
using Vec6 = Eigen::Matrix<double, 6, 1>;

namespace
{
ArmTrajectory two_points()
{
  ArmTrajectory t;
  t.start_time = 10.0;
  t.points.push_back({0.0, Vec6::Zero(), Vec6::Constant(0.5)});
  t.points.push_back({1.0, Vec6::Constant(1.0), Vec6::Constant(0.5)});
  return t;
}
}  // namespace

TEST(ArmStream, AnEmptyTrajectoryHoldsAtRest)
{
  Vec6 q, v;
  sample_stream(ArmTrajectory{}, Vec6::Constant(0.3), 5.0, q, v);
  EXPECT_TRUE(q.isApprox(Vec6::Constant(0.3)));
  EXPECT_TRUE(v.isZero());
}

TEST(ArmStream, BeforeItStartsTheFirstPoint)
{
  Vec6 q, v;
  sample_stream(two_points(), Vec6::Zero(), 9.0, q, v);
  EXPECT_TRUE(q.isZero());
  EXPECT_TRUE(v.isApprox(Vec6::Constant(0.5)));
}

TEST(ArmStream, BetweenPointsTheHermiteSpline)
{
  // q0 0, v0 0.5, q1 1, v1 0.5 over h = 1: at the midpoint q = 0.5 and v = 1.25
  Vec6 q, v;
  sample_stream(two_points(), Vec6::Zero(), 10.5, q, v);
  EXPECT_NEAR(q(0), 0.5, 1e-12);
  EXPECT_NEAR(v(0), 1.25, 1e-12);
}

TEST(ArmStream, AfterTheLastPointAtRestThere)
{
  Vec6 q, v;
  sample_stream(two_points(), Vec6::Zero(), 12.0, q, v);
  EXPECT_TRUE(q.isApprox(Vec6::Constant(1.0)));
  EXPECT_TRUE(v.isZero());
}
