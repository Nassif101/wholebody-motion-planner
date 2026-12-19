#include "wholebody/mpc/medium_reference.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace wholebody::mpc
{
namespace
{
constexpr double kHintWindowM = 1.0;  // start_hint searches the samples within this of the start
constexpr double kSameM = 1e-9;

Route route_of(const std::vector<MediumSample> & samples, const Route & nav2, double splice_s, bool & remainder)
{
  if (samples.size() < 2) throw std::invalid_argument("MediumReference: fewer than two samples");
  for (const auto & s : samples)
    if (!std::isfinite(s.x) || !std::isfinite(s.y) || !std::isfinite(s.yaw) || !std::isfinite(s.speed) ||
        !s.q.allFinite())
      throw std::invalid_argument("MediumReference: a sample is not finite");
  std::vector<Eigen::Vector2d> points;
  for (const auto & sample : samples) points.emplace_back(sample.x, sample.y);
  remainder = splice_s < nav2.length() - kSameM;
  if (remainder) {
    points.push_back(nav2.at(splice_s));
    double s = 0.0;
    const auto & p = nav2.points();
    for (size_t i = 1; i < p.size(); ++i) {
      s += (p[i] - p[i - 1]).norm();
      if (s > splice_s + kSameM) points.push_back(p[i]);
    }
  }
  const bool stationary = std::all_of(points.begin(), points.end(), [&](const Eigen::Vector2d & p) {
    return (p - points.front()).norm() <= kSameM;
  });
  if (stationary && nav2.is_stationary())
    return Route::stationary(points.front(), samples.back().yaw);
  return Route(std::move(points));
}
}  // namespace

MediumReference::MediumReference(std::vector<MediumSample> samples, const Route & nav2_route, double splice_s,
                                 const Eigen::Matrix<double, 6, 1> & comfort, MediumSpeedIndex index)
: samples_(std::move(samples)),
  route_(route_of(samples_, nav2_route, splice_s, remainder_)),
  comfort_(comfort)
{
  s_.resize(samples_.size());
  s_[0] = 0.0;
  for (size_t i = 1; i < samples_.size(); ++i)
    s_[i] = s_[i - 1] + std::hypot(samples_[i].x - samples_[i - 1].x, samples_[i].y - samples_[i - 1].y);
  if (s_.back() <= kSameM && !nav2_route.is_stationary())
    throw std::invalid_argument("MediumReference: the samples do not span a route");
  if (route_.is_stationary())
    for (const auto & sample : samples_)
      if (std::abs(sample.speed) > 1e-6)
        throw std::invalid_argument("MediumReference: an in-place plan has nonzero translational speed");
  if (index == MediumSpeedIndex::Time || index == MediumSpeedIndex::Trajectory) {
    if (!std::isfinite(samples_.front().t)) throw std::invalid_argument("MediumReference: a non-finite sample time");
    for (size_t i = 1; i < samples_.size(); ++i)
      if (!std::isfinite(samples_[i].t) || samples_[i].t < samples_[i - 1].t)
        throw std::invalid_argument("MediumReference: the sample times decrease");
    if (!route_.is_stationary() && samples_.back().t <= samples_.front().t)
      throw std::invalid_argument("MediumReference: a moving plan without sample times");
  }
}

size_t MediumReference::index_at(double s) const
{
  const auto after = std::upper_bound(s_.begin(), s_.end(), s + kSameM);
  return after == s_.begin() ? 0 : static_cast<size_t>(after - s_.begin()) - 1;
}

bool MediumReference::beyond_samples(double s) const { return remainder_ && s > samples_length() + kSameM; }

double MediumReference::yaw_at(double s) const
{
  if (route_.is_stationary()) return samples_.back().yaw;
  if (beyond_samples(s)) return route_.heading_at(s);
  const size_t i = index_at(s);
  if (i + 1 >= samples_.size()) return samples_[i].yaw;
  const double u = (s - s_[i]) / (s_[i + 1] - s_[i]);
  return samples_[i].yaw + u * std::remainder(samples_[i + 1].yaw - samples_[i].yaw, 2.0 * M_PI);
}

double MediumReference::speed_at(double s) const
{
  if (route_.is_stationary()) return 0.0;
  if (beyond_samples(s)) return std::numeric_limits<double>::infinity();
  const size_t i = index_at(s);
  if (i + 1 >= samples_.size()) return samples_[i].speed;
  const double u = (s - s_[i]) / (s_[i + 1] - s_[i]);
  return samples_[i].speed + u * (samples_[i + 1].speed - samples_[i].speed);
}

double MediumReference::speed_at_time(double tau) const
{
  if (route_.is_stationary()) return 0.0;
  if (tau <= samples_.front().t) return samples_.front().speed;
  for (size_t i = 1; i < samples_.size(); ++i) {
    if (tau > samples_[i].t) continue;
    const double span = samples_[i].t - samples_[i - 1].t;
    if (span <= 0.0) return samples_[i].speed;
    const double u = (tau - samples_[i - 1].t) / span;
    return samples_[i - 1].speed + u * (samples_[i].speed - samples_[i - 1].speed);
  }
  return samples_.back().speed;
}

double MediumReference::arc_at_time(double tau) const
{
  if (route_.is_stationary() || tau <= samples_.front().t) return s_.front();
  for (size_t i = 1; i < samples_.size(); ++i) {
    if (tau > samples_[i].t) continue;
    const double span = samples_[i].t - samples_[i - 1].t;
    if (span <= 0.0) return s_[i];
    return s_[i - 1] + (tau - samples_[i - 1].t) / span * (s_[i] - s_[i - 1]);
  }
  return s_.back();
}

namespace
{
// The sample interval [i - 1, i] that holds plan time tau and the fraction into it; i 0 before the first sample, the
// last index (fraction 1) beyond the last.
std::pair<size_t, double> time_interval(const std::vector<MediumSample> & samples, double tau)
{
  if (tau <= samples.front().t) return {0, 0.0};
  for (size_t i = 1; i < samples.size(); ++i) {
    if (tau > samples[i].t) continue;
    const double span = samples[i].t - samples[i - 1].t;
    return {i, span <= 0.0 ? 1.0 : (tau - samples[i - 1].t) / span};
  }
  return {samples.size() - 1, 1.0};
}
}  // namespace

double MediumReference::yaw_at_time(double tau) const
{
  if (tau >= samples_.back().t) return samples_.back().yaw;  // as yaw_at beyond the samples: the last as given
  const auto [i, u] = time_interval(samples_, tau);
  if (i == 0) return samples_.front().yaw;
  return samples_[i - 1].yaw + u * std::remainder(samples_[i].yaw - samples_[i - 1].yaw, 2.0 * M_PI);
}

Eigen::Matrix<double, 6, 1> MediumReference::posture_at_time(double tau) const
{
  const auto [i, u] = time_interval(samples_, tau);
  if (i == 0) return samples_.front().q;
  return samples_[i - 1].q + u * (samples_[i].q - samples_[i - 1].q);
}

double medium_progress_speed(const MediumReference & medium, double s, double tau, MediumSpeedIndex index,
                             double breakaway_mps)
{
  const double arc = medium.speed_at(s);
  if (index == MediumSpeedIndex::Arc) return arc;
  // The plan's own speed by time; beyond the samples (the Nav2 remainder) the MPC's own, as by arc
  if (index == MediumSpeedIndex::Trajectory) return std::isinf(arc) ? arc : medium.speed_at_time(tau);
  // Lifted only while the plan is ahead of the robot at that time or within kLiftLookaheadS of it (a
  // planned stop or wait is never crept through, nor the samples' end passed), and then to at least the breakaway
  // (below it the base does not move at all; the plan's own speed from rest is below it).
  // The look-ahead: at a fresh plan's start the plan and the robot are at one place (projection noise of millimetres);
  // The medium planner's plans from rest move 1-3 cm in their first 0.5 s.
  constexpr double kLiftLookaheadS = 0.5;
  if (!(s < medium.arc_at_time(tau + kLiftLookaheadS))) return arc;
  return std::max(arc, breakaway_mps);
}

Eigen::Matrix<double, 6, 1> MediumReference::posture_at(double s) const
{
  if (route_.is_stationary()) return samples_.back().q;
  if (beyond_samples(s)) return comfort_;
  const size_t i = index_at(s);
  if (i + 1 >= samples_.size()) return samples_[i].q;
  const double u = (s - s_[i]) / (s_[i + 1] - s_[i]);
  return samples_[i].q + u * (samples_[i + 1].q - samples_[i].q);
}

double MediumReference::start_hint(const Eigen::Vector2d & base) const
{
  double best = std::numeric_limits<double>::infinity(), hint = 0.0;
  for (size_t i = 0; i < samples_.size() && s_[i] <= kHintWindowM + kSameM; ++i) {
    const double d = (Eigen::Vector2d(samples_[i].x, samples_[i].y) - base).norm();
    if (d < best) {
      best = d;
      hint = s_[i];
    }
  }
  return hint;
}

MediumFallback medium_fallback(double plan_age_s, uint64_t plan_route, uint64_t active_route, double offset_m,
                               const MpcConfig & config)
{
  if (std::isnan(plan_age_s)) return MediumFallback::NoPlan;
  if (plan_route != active_route) return MediumFallback::RouteId;
  if (plan_age_s > config.medium_stale_s) return MediumFallback::Stale;
  if (offset_m > config.medium_max_offset_m) return MediumFallback::Offset;
  return MediumFallback::None;
}

const char * to_string(MediumFallback reason)
{
  switch (reason) {
    case MediumFallback::None: return "";
    case MediumFallback::NoPlan: return "no_plan";
    case MediumFallback::Stale: return "stale";
    case MediumFallback::RouteId: return "route_id";
    case MediumFallback::Offset: return "offset";
    case MediumFallback::Infeasible: return "infeasible";
  }
  return "";
}
}  // namespace wholebody::mpc
