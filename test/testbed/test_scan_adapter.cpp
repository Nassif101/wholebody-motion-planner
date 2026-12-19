// The test bed's lidar scans as the planner's observations: each batch of points with the sensor's pose and the robot's
// configuration at its cast time, a batch without them dropped, a malformed scan refused, and every scan of a run
// handed over once.
#include <gtest/gtest.h>

#include <memory>
#include <stdexcept>
#include <vector>

#include "wholebody/testbed/scan_adapter.hpp"
#include "wholebody/testbed/sim_robot_adapter.hpp"

namespace tb = site_testbed;
namespace wt = wholebody::testbed;
namespace wr = wholebody::routing;

namespace
{
// Three batches of two points each; the middle one without its acquisition state when `known_middle` is false.
tb::PlantScan synthetic_scan(double t0, bool known_middle = true)
{
  tb::PlantScan s;
  s.scan = 3;
  s.t_start = t0;
  s.t_end = t0 + 0.1;
  s.rays = 9;
  for (int b = 0; b < 3; ++b) {
    tb::CastBatch batch;
    batch.t = t0 + 0.02 * (b + 1);
    batch.first_point = static_cast<int>(s.points.size());
    batch.first_ray = 3 * b;
    batch.rays = 3;
    batch.sensor_position = Eigen::Vector3d(1.0 + b, 2.0 + b, 0.5 + b);
    batch.sensor_rotation = Eigen::Quaterniond(Eigen::AngleAxisd(0.3 + b, Eigen::Vector3d(1.0, 2.0, 3.0).normalized()));
    batch.robot.known = b != 1 || known_middle;
    batch.robot.x = 1.0 + b;
    batch.robot.y = -4.0 - b;
    batch.robot.yaw = 0.7 + b;
    for (int j = 0; j < 6; ++j) batch.robot.q(j) = 0.1 * (j + 1) + b;
    for (int i = 0; i < 2; ++i) {
      s.points.push_back(Eigen::Vector3f(1.0f + b, 0.1f * i, 0.0f));
      s.dt.push_back(static_cast<float>(batch.t - t0));
      s.ray.push_back(3 * b + i);
      s.geom.push_back(10 * b + i);
      s.cls.push_back(tb::HitClass::Site);
    }
    batch.points = 2;
    s.batches.push_back(batch);
  }
  return s;
}

// Holds the robot still and keeps the scans its adapter hands over.
class Holding : public tb::Controller
{
public:
  std::string name() const override { return "holding"; }
  void start(const tb::Scenario &, tb::SimRobot & robot) override
  {
    adapter_ = std::make_unique<wt::SimRobotAdapter>(robot);
  }
  bool cycle(tb::SimRobot &) override
  {
    adapter_->step(wholebody::RobotCommand{}, 0.02);
    for (auto & scan : adapter_->take_scans()) scans.push_back(std::move(scan));
    return true;
  }
  std::vector<wr::LidarObservation> scans;

private:
  std::unique_ptr<wt::SimRobotAdapter> adapter_;
};
}  // namespace

TEST(ScanAdapter, ABatchWithoutItsAcquisitionStateIsDroppedNotSubstituted)
{
  const wr::LidarObservation o = wt::adapt_scan(synthetic_scan(1.0, false), 1.12);
  ASSERT_EQ(o.batches.size(), 2u);
  ASSERT_EQ(o.points.size(), 4u);
  EXPECT_EQ(o.batches[1].first_point, 2u);  // re-indexed after the gap
  EXPECT_EQ(o.batches[1].points, 2u);
  // the third batch keeps its own time, sensor pose and robot configuration, field for field
  const wr::ObservationBatch & third = o.batches[1];
  EXPECT_DOUBLE_EQ(third.t, 1.06);
  EXPECT_DOUBLE_EQ(third.sensor.x, 3.0);
  EXPECT_DOUBLE_EQ(third.sensor.y, 4.0);
  EXPECT_DOUBLE_EQ(third.sensor.z, 2.5);
  const Eigen::Quaterniond rotation(Eigen::AngleAxisd(2.3, Eigen::Vector3d(1.0, 2.0, 3.0).normalized()));
  EXPECT_DOUBLE_EQ(third.sensor.qw, rotation.w());
  EXPECT_DOUBLE_EQ(third.sensor.qx, rotation.x());
  EXPECT_DOUBLE_EQ(third.sensor.qy, rotation.y());
  EXPECT_DOUBLE_EQ(third.sensor.qz, rotation.z());
  EXPECT_DOUBLE_EQ(third.robot.base.x, 3.0);
  EXPECT_DOUBLE_EQ(third.robot.base.y, -6.0);
  EXPECT_DOUBLE_EQ(third.robot.base.yaw, 2.7);
  for (int j = 0; j < 6; ++j) EXPECT_DOUBLE_EQ(third.robot.q[j], 0.1 * (j + 1) + 2.0) << "joint " << j;
  EXPECT_FLOAT_EQ(o.points[2][0], 3.0f);
  EXPECT_FLOAT_EQ(o.points[3][1], 0.1f);
  EXPECT_EQ(o.scan, 3u);
  EXPECT_EQ(o.rays, 9);
  EXPECT_DOUBLE_EQ(o.t_start, 1.0);
  EXPECT_DOUBLE_EQ(o.t_end, 1.1);
  EXPECT_DOUBLE_EQ(o.t_received, 1.12);
  EXPECT_NO_THROW(wr::validate(o));
}

TEST(ScanAdapter, AMalformedScanIsRefusedBeforeItIsRead)
{
  auto overlap = synthetic_scan(1.0);
  overlap.batches[1].first_point = 0;  // two batches selecting the same points
  EXPECT_THROW(wt::adapt_scan(overlap, 1.2), std::invalid_argument);
  auto outside = synthetic_scan(1.0);
  outside.batches[2].first_point = 100;
  EXPECT_THROW(wt::adapt_scan(outside, 1.2), std::invalid_argument);
  auto negative = synthetic_scan(1.0, false);
  negative.batches[1].points = -1;  // also on a batch that would be dropped
  EXPECT_THROW(wt::adapt_scan(negative, 1.2), std::invalid_argument);
  auto uncovered = synthetic_scan(1.0);
  uncovered.batches.pop_back();  // points outside every batch
  EXPECT_THROW(wt::adapt_scan(uncovered, 1.2), std::invalid_argument);
  EXPECT_NO_THROW(wt::adapt_scan(synthetic_scan(1.0, false), 1.2));  // a missing state is a drop, not an error
}

TEST(SimRobotAdapter, HandsOverEveryScanOfTheRun)
{
  tb::RunOptions o;
  o.scenario = "v2_open_yard_nav";
  o.lidar = true;
  o.time_limit_s = 2.05;  // 20 scans at 10 Hz
  Holding controller;
  EXPECT_EQ(tb::run_scenario(o, controller).end, "time limit");
  ASSERT_EQ(controller.scans.size(), 20u);
  double last_end = 0.0;
  for (const auto & scan : controller.scans) {
    EXPECT_NO_THROW(wr::validate(scan));
    EXPECT_FALSE(scan.batches.empty());
    EXPECT_GT(scan.points.size(), 1000u);
    EXPECT_GE(scan.t_received, scan.t_end);
    EXPECT_LT(scan.t_received, scan.t_end + 0.02 + 1e-9) << "taken in the cycle it was finished in";
    EXPECT_GT(scan.t_end, last_end);
    last_end = scan.t_end;
  }
}

TEST(SimRobotAdapter, HandsOverNoScanWithTheLidarOff)
{
  tb::RunOptions o;
  o.scenario = "v2_open_yard_nav";
  o.time_limit_s = 1.0;
  Holding controller;
  EXPECT_EQ(tb::run_scenario(o, controller).end, "time limit");
  EXPECT_TRUE(controller.scans.empty());
}
