#include "wholebody/perception/map_subtraction.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace wholebody::perception
{
MapSubtraction::MapSubtraction(std::vector<wholebody::Box> known, double tolerance_m, double ground_z)
: tolerance_(tolerance_m), ground_z_(ground_z)
{
  if (!std::isfinite(tolerance_) || tolerance_ < 0.0) throw std::invalid_argument("MapSubtraction: tolerance >= 0");
  if (known.size() > std::numeric_limits<std::uint32_t>::max()) throw std::invalid_argument("MapSubtraction: too many boxes");
  double x_lo = std::numeric_limits<double>::infinity(), y_lo = x_lo, x_hi = -x_lo, y_hi = -x_lo;
  std::vector<std::array<double, 4>> extent;  // per box: its footprint's bounds grown by the tolerance
  for (const auto & box : known) {
    if (!box.center.allFinite() || !box.size.allFinite() || (box.size.array() <= 0.0).any() || !std::isfinite(box.yaw) ||
        !std::isfinite(box.roll) || !std::isfinite(box.pitch))
      throw std::invalid_argument("MapSubtraction: invalid known box " + box.name);
    const double c = std::cos(box.yaw), s = std::sin(box.yaw);
    const bool tilted = wholebody::tilted(box);
    boxes_.push_back({box.center, box.size / 2.0, c, s, tilted,
                      tilted ? wholebody::rotation(box) : Eigen::Matrix3d(Eigen::Matrix3d::Identity())});
    double ex = std::abs(c) * box.size.x() / 2.0 + std::abs(s) * box.size.y() / 2.0 + tolerance_;
    double ey = std::abs(s) * box.size.x() / 2.0 + std::abs(c) * box.size.y() / 2.0 + tolerance_;
    if (tilted) {
      const Eigen::Vector3d half = wholebody::half_extent(box);
      ex = half.x() + tolerance_;
      ey = half.y() + tolerance_;
    }
    extent.push_back({box.center.x() - ex, box.center.x() + ex, box.center.y() - ey, box.center.y() + ey});
    x_lo = std::min(x_lo, extent.back()[0]);
    x_hi = std::max(x_hi, extent.back()[1]);
    y_lo = std::min(y_lo, extent.back()[2]);
    y_hi = std::max(y_hi, extent.back()[3]);
  }
  if (boxes_.empty()) return;
  x0_ = x_lo;
  y0_ = y_lo;
  nx_ = static_cast<int>(std::floor((x_hi - x_lo) / cell_m_)) + 1;
  ny_ = static_cast<int>(std::floor((y_hi - y_lo) / cell_m_)) + 1;
  cells_.assign(static_cast<std::size_t>(nx_) * static_cast<std::size_t>(ny_), {});
  for (std::size_t b = 0; b < boxes_.size(); ++b) {
    const int i0 = static_cast<int>(std::floor((extent[b][0] - x0_) / cell_m_));
    const int i1 = static_cast<int>(std::floor((extent[b][1] - x0_) / cell_m_));
    const int j0 = static_cast<int>(std::floor((extent[b][2] - y0_) / cell_m_));
    const int j1 = static_cast<int>(std::floor((extent[b][3] - y0_) / cell_m_));
    for (int j = std::max(j0, 0); j <= std::min(j1, ny_ - 1); ++j)
      for (int i = std::max(i0, 0); i <= std::min(i1, nx_ - 1); ++i)
        cells_[static_cast<std::size_t>(j) * static_cast<std::size_t>(nx_) + static_cast<std::size_t>(i)].push_back(
          static_cast<std::uint32_t>(b));
  }
}

double MapSubtraction::box_distance(const Known & box, const Eigen::Vector3d & p) const
{
  if (box.tilted) {
    // the point in the box's own axes; the distance is the length of what lies outside its half extents
    const Eigen::Vector3d local = box.rotation.transpose() * (p - box.center);
    return (local.cwiseAbs() - box.half).cwiseMax(0.0).norm();
  }
  const double dx = p.x() - box.center.x(), dy = p.y() - box.center.y();
  // the point in the box's own axes; the distance to the box is the length of what lies outside its half extents
  const double along = box.cos_yaw * dx + box.sin_yaw * dy, across = -box.sin_yaw * dx + box.cos_yaw * dy;
  const double ox = std::max(std::abs(along) - box.half.x(), 0.0), oy = std::max(std::abs(across) - box.half.y(), 0.0);
  const double oz = std::max(std::abs(p.z() - box.center.z()) - box.half.z(), 0.0);
  return std::sqrt(ox * ox + oy * oy + oz * oz);
}

double MapSubtraction::distance(const Eigen::Vector3d & p) const
{
  double best = std::abs(p.z() - ground_z_);
  for (const Known & box : boxes_) best = std::min(best, box_distance(box, p));
  return best;
}

bool MapSubtraction::explained(const Eigen::Vector3d & p) const
{
  if (p.z() - ground_z_ <= tolerance_) return true;  // the ground, and anything measured below it
  if (boxes_.empty()) return false;
  const int i = static_cast<int>(std::floor((p.x() - x0_) / cell_m_)), j = static_cast<int>(std::floor((p.y() - y0_) / cell_m_));
  if (i < 0 || j < 0 || i >= nx_ || j >= ny_) return false;
  for (const std::uint32_t b : cells_[static_cast<std::size_t>(j) * static_cast<std::size_t>(nx_) + static_cast<std::size_t>(i)])
    if (box_distance(boxes_[b], p) <= tolerance_) return true;
  return false;
}

std::size_t MapSubtraction::apply(ScanPoints & points) const
{
  std::vector<bool> remove(points.size(), false);
  for (std::size_t i = 0; i < points.size(); ++i) remove[i] = explained(points.points[i]);
  return erase_points(points, remove);
}
}  // namespace wholebody::perception
