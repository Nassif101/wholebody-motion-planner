#pragma once
// A synthetic lidar for the planner's tests: a kinematic robot whose lidar casts a fan of rays against boxes and the
// ground and hands the planner one scan every 0.1 s.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <Eigen/Geometry>

#include "hull_footprint/projection.hpp"
#include "wholebody/known_map.hpp"
#include "wholebody/robot.hpp"
#include "wholebody/routing/observation.hpp"

namespace scan_support
{
// The lidar's pose in the base frame: the URDF's livox_frame.
inline Eigen::Isometry3d mount(const std::string & urdf)
{
  return hull_footprint::FootprintProjector(urdf, std::nullopt).link_pose("livox_frame", {});
}

// Where the ray from `origin` along `direction` (unit) enters the upright box, as a distance; nullopt: it misses.
inline std::optional<double> hit(const Eigen::Vector3d & origin, const Eigen::Vector3d & direction,
                                 const wholebody::Box & box)
{
  double near = 0.0, far = INFINITY;
  for (int i = 0; i < 3; ++i) {
    const double lo = box.center[i] - 0.5 * box.size[i], hi = box.center[i] + 0.5 * box.size[i];
    if (std::abs(direction(i)) < 1e-12) {
      if (origin(i) < lo || origin(i) > hi) return std::nullopt;
      continue;
    }
    double a = (lo - origin(i)) / direction(i), b = (hi - origin(i)) / direction(i);
    if (a > b) std::swap(a, b);
    near = std::max(near, a);
    far = std::min(far, b);
  }
  if (near > far || near <= 0.0) return std::nullopt;
  return near;
}

// One scan ending at t from the lidar of a robot at `x`: rays 1 degree apart over the whole azimuth and from -7 to 52
// degrees of elevation, each with its nearest return on `boxes` (taken as upright and axis-aligned) or the
// ground within `range_m`. One batch, taken at t.
inline wholebody::routing::LidarObservation cast(std::uint64_t scan, double t, const wholebody::mpc::State & x,
                                                  const Eigen::Isometry3d & mount,
                                                  const std::vector<wholebody::Box> & boxes, double range_m = 30.0)
{
  const Eigen::Isometry3d base =
    Eigen::Translation3d(x(0), x(1), 0.0) * Eigen::AngleAxisd(x(2), Eigen::Vector3d::UnitZ());
  const Eigen::Isometry3d sensor = base * mount;
  const Eigen::Quaterniond q(sensor.rotation());
  wholebody::routing::LidarObservation o;
  o.scan = scan;
  o.t_start = t - 0.1;
  o.t_end = o.t_received = t;
  wholebody::routing::ObservationBatch batch;
  batch.t = t;
  const Eigen::Vector3d origin = sensor.translation();
  batch.sensor = {origin.x(), origin.y(), origin.z(), q.w(), q.x(), q.y(), q.z()};
  batch.robot.base = {x(0), x(1), x(2)};
  for (int j = 0; j < 6; ++j) batch.robot.q[j] = x(3 + j);
  for (int elevation = -7; elevation <= 52; ++elevation) {
    for (int azimuth = 0; azimuth < 360; ++azimuth) {
      const double e = elevation * M_PI / 180.0, a = azimuth * M_PI / 180.0;
      const Eigen::Vector3d in_sensor(std::cos(e) * std::cos(a), std::cos(e) * std::sin(a), std::sin(e));
      const Eigen::Vector3d direction = sensor.rotation() * in_sensor;
      ++o.rays;
      double range = range_m;
      bool any = false;
      if (direction.z() < -1e-9 && -origin.z() / direction.z() < range) {  // the ground
        range = -origin.z() / direction.z();
        any = true;
      }
      for (const wholebody::Box & box : boxes)
        if (const auto d = hit(origin, direction, box); d && *d < range) {
          range = *d;
          any = true;
        }
      if (!any) continue;
      const Eigen::Vector3f p = (range * in_sensor).cast<float>();
      o.points.push_back({p.x(), p.y(), p.z()});
    }
  }
  batch.points = o.points.size();
  o.batches.push_back(batch);
  return o;
}

// A kinematic robot with that lidar: every fifth cycle (0.1 s) a scan of the boxes `scene` gives for the robot's time
// and state.
class LidarRobot : public wholebody::KinematicRobot
{
public:
  using Scene = std::function<std::vector<wholebody::Box>(double t, const wholebody::mpc::State & x)>;
  LidarRobot(const wholebody::mpc::State & start, const wholebody::mpc::Breakaway & breakaway, const std::string & urdf,
             Scene scene)
  : KinematicRobot(start, breakaway), mount_(mount(urdf)), scene_(std::move(scene))
  {
  }
  void step(const wholebody::RobotCommand & command, double dt) override
  {
    KinematicRobot::step(command, dt);
    if (++cycles_ % 5 == 0) scans_.push_back(cast(++scan_, time(), state(), mount_, scene_(time(), state())));
  }
  std::vector<wholebody::routing::LidarObservation> take_scans() override { return std::exchange(scans_, {}); }
  std::size_t queued() const { return scans_.size(); }  // the scans not taken yet

private:
  Eigen::Isometry3d mount_;
  Scene scene_;
  long cycles_ = 0;
  std::uint64_t scan_ = 0;
  std::vector<wholebody::routing::LidarObservation> scans_;
};
}  // namespace scan_support
