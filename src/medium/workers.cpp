#include "wholebody/medium/workers.hpp"

#include <algorithm>
#include <cmath>

#include <Eigen/Geometry>

namespace wholebody::medium
{

std::vector<Worker> workers_of(const mpc::World & world, double now)
{
  std::vector<Worker> workers;
  for (const mpc::MoverState & m : world.mover_states(now)) {
    if (m.kind == mpc::MoverState::Kind::Box) continue;
    workers.push_back({m.name, m.center.head<2>(), 0.5 * m.size.head<2>(), m.velocity.head<2>(), m.size.z(), false});
  }
  for (const mpc::StandingWorker & s : world.standing_workers())
    workers.push_back({s.name, s.center.head<2>(), 0.5 * s.size.head<2>(), Eigen::Vector2d::Zero(), s.size.z(), true});
  return workers;
}

namespace
{
// The worker's box grown by `grow`, swept from its place over `reach` along the unit direction `u` (reach 0: the box).
mpc::ObstacleBox swept(const std::string & name, const Worker & w, const Eigen::Vector2d & u, double reach, double grow)
{
  mpc::ObstacleBox box;
  box.name = name;
  box.pose = Eigen::Isometry3d::Identity();
  if (reach <= 0.0) {
    box.pose.translation() << w.center.x(), w.center.y(), 0.5 * w.height;
    box.size << 2.0 * (w.half.x() + grow), 2.0 * (w.half.y() + grow), w.height;
    return box;
  }
  // aligned with the walk: the box's extent along and across it
  const double along = w.half.x() * std::abs(u.x()) + w.half.y() * std::abs(u.y());
  const double across = w.half.x() * std::abs(u.y()) + w.half.y() * std::abs(u.x());
  const Eigen::Vector2d center = w.center + 0.5 * reach * u;
  box.pose.translation() << center.x(), center.y(), 0.5 * w.height;
  box.pose.linear() = Eigen::AngleAxisd(std::atan2(u.y(), u.x()), Eigen::Vector3d::UnitZ()).toRotationMatrix();
  box.size << reach + 2.0 * (along + grow), 2.0 * (across + grow), w.height;
  return box;
}
}  // namespace

std::vector<mpc::ObstacleBox> reservations(const std::vector<Worker> & workers, const std::set<std::string> & still,
                                           const WorkerConfig & config, double arm_margin_m)
{
  const double grow = std::max(0.0, config.clearance_m - arm_margin_m);
  std::vector<mpc::ObstacleBox> boxes;
  for (const Worker & w : workers) {
    const std::string base = "reserve/" + w.name;
    const double speed = w.velocity.norm();
    if (!still.count(w.name) && speed > 1e-6) {
      const Eigen::Vector2d u = w.velocity / speed;
      boxes.push_back(swept(base + "/ahead", w, u, speed * config.reserve_ahead_s, grow));
      boxes.push_back(swept(base + "/stop", w, u, 0.0, grow));
      boxes.push_back(swept(base + "/back", w, -u, speed * config.reserve_back_s, grow));
    } else {
      boxes.push_back(swept(base + "/stop", w, Eigen::Vector2d::UnitX(), 0.0, grow));
    }
  }
  return boxes;
}

bool over_footprint(const mpc::ObstacleBox & box, const Eigen::Vector3d & point)
{
  const Eigen::Vector3d off = (box.pose.inverse() * point).cwiseAbs();
  return off.x() <= 0.5 * box.size.x() && off.y() <= 0.5 * box.size.y();
}

std::vector<SlowZone> slow_zones(const std::vector<Worker> & workers, const std::set<std::string> & still, const WorkerConfig & config)
{
  std::vector<SlowZone> zones;
  for (const Worker & w : workers)
    if (still.count(w.name))
      zones.push_back({w.center, w.half + Eigen::Vector2d::Constant(config.slow_pass_m + config.band_half_m), config.slow_pass_scale});
  return zones;
}
}  // namespace wholebody::medium
