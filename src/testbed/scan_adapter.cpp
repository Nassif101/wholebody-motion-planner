#include "wholebody/testbed/scan_adapter.hpp"

#include <cstddef>
#include <stdexcept>

namespace wholebody::testbed
{
namespace
{
// The scan's own invariants, checked before anything is indexed.
void check(const site_testbed::PlantScan & scan)
{
  const std::size_t n = scan.points.size();
  std::size_t next = 0;
  for (const auto & b : scan.batches) {
    if (b.first_point < 0 || b.points < 0 || static_cast<std::size_t>(b.first_point) != next ||
        static_cast<std::size_t>(b.points) > n - next)
      throw std::invalid_argument("adapt_scan: the cast batches must partition the points in order");
    next += static_cast<std::size_t>(b.points);
  }
  if (next != n) throw std::invalid_argument("adapt_scan: the cast batches must cover every point");
}
}  // namespace

routing::LidarObservation adapt_scan(const site_testbed::PlantScan & scan, double t_received)
{
  check(scan);
  routing::LidarObservation o;
  o.scan = scan.scan;
  o.t_start = scan.t_start;
  o.t_end = scan.t_end;
  o.t_received = t_received;
  o.rays = scan.rays;
  for (const auto & b : scan.batches) {
    if (!b.robot.known) continue;
    routing::ObservationBatch batch;
    batch.t = b.t;
    batch.first_point = o.points.size();
    batch.points = static_cast<std::size_t>(b.points);
    batch.sensor = {b.sensor_position.x(), b.sensor_position.y(), b.sensor_position.z(), b.sensor_rotation.w(),
                    b.sensor_rotation.x(), b.sensor_rotation.y(), b.sensor_rotation.z()};
    batch.robot.base = {b.robot.x, b.robot.y, b.robot.yaw};
    for (int i = 0; i < 6; ++i) batch.robot.q[i] = b.robot.q(i);
    for (int i = b.first_point; i < b.first_point + b.points; ++i) {
      const auto & p = scan.points[i];
      o.points.push_back({p.x(), p.y(), p.z()});
    }
    o.batches.push_back(batch);
  }
  routing::validate(o);
  return o;
}
}  // namespace wholebody::testbed
