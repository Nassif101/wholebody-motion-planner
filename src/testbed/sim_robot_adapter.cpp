#include "wholebody/testbed/sim_robot_adapter.hpp"

#include <filesystem>

#include <site_testbed/scenario.hpp>

#include "wholebody/testbed/scan_adapter.hpp"

namespace wholebody::testbed
{
namespace tb = site_testbed;

SimRobotAdapter::SimRobotAdapter(tb::SimRobot & robot)
: robot_(robot), trajectories_(robot.mode() == tb::PlantMode::Realistic)
{
}

const mpc::State & SimRobotAdapter::state() const
{
  const tb::PlantState & s = robot_.state();
  x_ << s.base.x, s.base.y, s.base.yaw, s.q;
  return x_;
}

const mpc::Control & SimRobotAdapter::executed() const
{
  const tb::PlantState & s = robot_.state();
  executed_ << s.v, s.omega, s.qd;
  return executed_;
}

void SimRobotAdapter::step(const RobotCommand & command, double dt)
{
  tb::PlantCommand c;
  c.stamp = robot_.now();  // sent now: the plant applies its command delays from here
  c.v = command.v;
  c.omega = command.omega;
  if (trajectories_) {
    if (command.arm_trajectory) {
      arm_ = tb::ArmReference{};
      arm_.start_time = command.arm_trajectory->start_time;
      for (const auto & p : command.arm_trajectory->points) arm_.points.push_back({p.t, p.q, p.v});
    }
    c.arm = arm_;
  } else {
    c.arm.joint_velocity = command.arm_velocity;
  }
  robot_.step(c, dt);
}

std::vector<routing::LidarObservation> SimRobotAdapter::take_scans()
{
  std::vector<routing::LidarObservation> scans;
  while (const auto scan = robot_.scan()) scans.push_back(adapt_scan(*scan, robot_.time()));
  return scans;
}

KnownMap known_map(const tb::Scenario & scenario)
{
  KnownMap map;
  for (const tb::SceneBox & b : tb::known_boxes(scenario))
    map.boxes.push_back({b.name, b.center, b.size, b.yaw, b.roll, b.pitch});
  const auto file = std::filesystem::path(tb::site_model_path(scenario)).parent_path() / "map.yaml";
  if (std::filesystem::exists(file)) {
    map.route_map = file.string();
    map.route_map_boxes = tb::load_site_boxes(scenario).size();
  }
  return map;
}
}  // namespace wholebody::testbed
