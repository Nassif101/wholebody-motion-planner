#include "wholebody/perception/types.hpp"

#include <cmath>
#include <stdexcept>

namespace wholebody::perception
{
namespace mr = wholebody::routing;

ScanPoints to_map_points(const mr::LidarObservation & observation)
{
  ScanPoints out;
  out.points.reserve(observation.points.size());
  out.origins.reserve(observation.points.size());
  out.t.reserve(observation.points.size());
  out.batch.reserve(observation.points.size());
  for (std::size_t b = 0; b < observation.batches.size(); ++b) {
    const mr::ObservationBatch & batch = observation.batches[b];
    if (batch.first_point + batch.points > observation.points.size())
      throw std::invalid_argument("to_map_points: a batch reaches past the observation's points");
    const auto origin = mr::sensor_origin(batch);
    const Eigen::Vector3d sensor(origin[0], origin[1], origin[2]);
    for (std::size_t i = batch.first_point; i < batch.first_point + batch.points; ++i) {
      const auto p = mr::to_map(batch, observation.points[i]);
      // no return: not finite, or beyond the pipeline's reach (a comparison with a NaN is false)
      if (!(std::abs(p[0]) <= kMaxCoordinateM && std::abs(p[1]) <= kMaxCoordinateM && std::abs(p[2]) <= kMaxCoordinateM))
        continue;
      out.points.emplace_back(p[0], p[1], p[2]);
      out.origins.push_back(sensor);
      out.t.push_back(batch.t);
      out.batch.push_back(static_cast<std::uint32_t>(b));
    }
  }
  return out;
}

std::size_t erase_points(ScanPoints & points, const std::vector<bool> & remove)
{
  if (remove.size() != points.size()) throw std::invalid_argument("erase_points: one flag per point");
  std::size_t kept = 0;
  for (std::size_t i = 0; i < remove.size(); ++i) {
    if (remove[i]) continue;
    if (kept != i) {
      points.points[kept] = points.points[i];
      points.origins[kept] = points.origins[i];
      points.t[kept] = points.t[i];
      points.batch[kept] = points.batch[i];
    }
    ++kept;
  }
  const std::size_t removed = remove.size() - kept;
  points.points.resize(kept);
  points.origins.resize(kept);
  points.t.resize(kept);
  points.batch.resize(kept);
  return removed;
}
}  // namespace wholebody::perception
