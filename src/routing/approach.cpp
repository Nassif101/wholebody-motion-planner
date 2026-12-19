#include "wholebody/routing/approach.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <stdexcept>
#include <utility>

namespace wholebody::routing
{
namespace
{
constexpr double kSamePositionM = 1e-6, kTurnRad = 1e-3;
constexpr double kPoseM = 1e-4, kPoseRad = 1e-4;
constexpr double kAxisM = 0.05, kAxisRad = 0.09;
constexpr double kOnGateM = 1e-9;
constexpr double kSamePassageM = 0.5, kSamePassageRad = 0.5;
constexpr double kPastExitM = 0.1;   // a goal or a next approach pose is at least this far past the exit pose
constexpr double kTurnClearM = 1.0;  // no turn in place within this much route of the poses a route is planned through

bool finite(const Point2 & p) { return std::isfinite(p.x) && std::isfinite(p.y); }

double separation(const Pose2 & a, const Pose2 & b) { return std::hypot(b.x - a.x, b.y - a.y); }

bool same_pose(const Pose2 & a, const Pose2 & b)
{
  return separation(a, b) <= kPoseM && std::abs(wrap_angle(a.yaw - b.yaw)) <= kPoseRad;
}

// Along and beside a passage's axis from its entry.
double along_axis(const Pose2 & pose, const Passage & p)
{
  return (pose.x - p.entry.x) * std::cos(p.yaw) + (pose.y - p.entry.y) * std::sin(p.yaw);
}
double beside_axis(const Pose2 & pose, const Passage & p)
{
  return (pose.y - p.entry.y) * std::cos(p.yaw) - (pose.x - p.entry.x) * std::sin(p.yaw);
}

Pose2 pose_on_axis(const Point2 & from, double yaw, double distance_m, const std::vector<double> & lattice_headings)
{
  return {from.x + distance_m * std::cos(yaw), from.y + distance_m * std::sin(yaw),
          nearest_heading(yaw, lattice_headings)};
}

struct Crossing
{
  double at = 0.0;  // the route's pose index, with the fraction of the segment
  Passage passage;
};

// The route's crossings of one passage's gate.
void find_crossings(const std::vector<Pose2> & route, const GivenPassage & given, std::vector<Crossing> & out)
{
  const double length = distance(given.a, given.b);
  if (!(length > kPoseM) || !(given.width_m > 0.0)) throw std::invalid_argument("a given passage has no axis or width");
  const Point2 axis{(given.b.x - given.a.x) / length, (given.b.y - given.a.y) / length};
  const Point2 middle{0.5 * (given.a.x + given.b.x), 0.5 * (given.a.y + given.b.y)};
  const double half = 0.5 * given.width_m;
  const auto along = [&](const Pose2 & p) { return (p.x - middle.x) * axis.x + (p.y - middle.y) * axis.y; };
  const auto beside = [&](const Pose2 & p) { return (p.y - middle.y) * axis.x - (p.x - middle.x) * axis.y; };

  // Where the route's poses first..last, all on the gate's plane, first lie in the gate.
  const auto first_inside = [&](std::size_t first, std::size_t end) -> std::optional<double> {
    if (std::abs(beside(route[first])) <= half) return static_cast<double>(first);
    for (std::size_t k = first; k < end; ++k) {
      const double b0 = beside(route[k]), b1 = beside(route[k + 1]);
      const double edge = b0 > 0.0 ? half : -half;  // b0 is outside: the edge on its side
      if ((b0 > edge) != (b1 > edge) || b1 == edge) return static_cast<double>(k) + (edge - b0) / (b1 - b0);
    }
    return std::nullopt;
  };

  std::optional<std::size_t> last;  // the last pose off the gate's plane
  for (std::size_t i = 0; i < route.size(); ++i) {
    const double s = along(route[i]);
    if (std::abs(s) <= kOnGateM) continue;
    if (last && (along(route[*last]) < 0.0) != (s < 0.0)) {
      std::optional<double> at;
      if (i - *last > 1) {
        at = first_inside(*last + 1, i - 1);
      } else {
        const double s0 = along(route[*last]), t = s0 / (s0 - s);
        if (std::abs(beside(route[*last]) + t * (beside(route[i]) - beside(route[*last]))) <= half)
          at = static_cast<double>(*last) + t;
      }
      if (at) {
        const bool forward = s > 0.0;
        Crossing crossing;
        crossing.at = *at;
        crossing.passage.entry = forward ? given.a : given.b;
        crossing.passage.far = forward ? given.b : given.a;
        crossing.passage.yaw = forward ? std::atan2(axis.y, axis.x) : std::atan2(-axis.y, -axis.x);
        crossing.passage.width_m = given.width_m;
        out.push_back(crossing);
      }
    }
    last = i;
  }
}

// The unit direction from one position to the other, and positions in its frame.
struct Line
{
  Line(const Pose2 & from, const Pose2 & to)
  : origin{from.x, from.y}, length(separation(from, to)), ux((to.x - from.x) / length), uy((to.y - from.y) / length),
    yaw(std::atan2(uy, ux)) {}
  double along(const Pose2 & p) const { return (p.x - origin.x) * ux + (p.y - origin.y) * uy; }
  double beside(const Pose2 & p) const { return (p.y - origin.y) * ux - (p.x - origin.x) * uy; }
  Point2 origin;
  double length, ux, uy, yaw;
};

// Whether the poses start at `from` and follow the line to `to`: up to `to`'s distance along it, or all of them
// (`whole`).
bool straight(const std::vector<Pose2> & poses, const Pose2 & from, const Pose2 & to, bool whole)
{
  if (poses.size() < 2 || separation(from, to) <= kPoseM || separation(poses.front(), from) > kPoseM) return false;
  const Line line(from, to);
  bool moved = false;
  for (std::size_t i = 1; i < poses.size(); ++i) {
    if (separation(poses[i - 1], poses[i]) <= kSamePositionM) continue;
    moved = true;
    const double yaw = std::atan2(poses[i].y - poses[i - 1].y, poses[i].x - poses[i - 1].x);
    if (std::abs(wrap_angle(yaw - line.yaw)) > kAxisRad) return false;  // so the poses only advance along the line
    const double s0 = line.along(poses[i - 1]), s1 = line.along(poses[i]);
    const double t = !whole && s1 > line.length ? (line.length - s0) / (s1 - s0) : 1.0;  // the part before `to`
    const double beside = line.beside(poses[i - 1]) + t * (line.beside(poses[i]) - line.beside(poses[i - 1]));
    if (std::abs(beside) > kAxisM) return false;
    if (!whole && s1 >= line.length - kPoseM) return true;
  }
  return moved;
}
}  // namespace

void validate(const ApproachSettings & s)
{
  const auto require = [](bool valid, const std::string & what) {
    if (!valid) throw std::invalid_argument("invalid passage approach settings: " + what);
  };
  const auto positive = [](double v) { return std::isfinite(v) && v > 0.0; };
  require(positive(s.narrow_width_m), "narrow_width_m must be positive");
  require(positive(s.run_in_m), "run_in_m must be positive");
  require(positive(s.run_out_m), "run_out_m must be positive");
  require(std::isfinite(s.detour_m) && s.detour_m >= 0.0, "detour_m must not be negative");
  require(s.max_passages >= 1, "max_passages must be at least 1");
  require(s.leg_iterations >= 0, "leg_iterations must not be negative");
  double previous = s.run_in_m;
  for (const double step : s.run_in_steps_m) {
    require(positive(step) && step < previous, "run_in_steps_m must decrease from run_in_m and stay positive");
    previous = step;
  }
  previous = s.run_out_m;
  for (const double step : s.run_out_steps_m) {
    require(std::isfinite(step) && step >= 0.0 && step < previous,
            "run_out_steps_m must decrease from run_out_m and not be negative");
    previous = step;
  }
  for (const auto & p : s.given_passages)
    require(finite(p.a) && finite(p.b) && distance(p.a, p.b) > kPoseM && positive(p.width_m),
            "given_passages need two different points and a positive width_m");
}

double nearest_heading(double yaw, const std::vector<double> & lattice_headings)
{
  if (lattice_headings.empty() || !std::isfinite(yaw))
    throw std::invalid_argument("the passage approach needs the lattice's headings and a finite yaw");
  const auto best = std::min_element(lattice_headings.begin(), lattice_headings.end(), [&](double a, double b) {
    return std::abs(wrap_angle(a - yaw)) < std::abs(wrap_angle(b - yaw));
  });
  return wrap_angle(*best);
}

Pose2 approach_pose(const Passage & passage, double run_in_m, const std::vector<double> & lattice_headings)
{
  return pose_on_axis(passage.entry, passage.yaw, -run_in_m, lattice_headings);
}

Pose2 exit_pose(const Passage & passage, double run_out_m, const std::vector<double> & lattice_headings)
{
  return pose_on_axis(passage.far, passage.yaw, run_out_m, lattice_headings);
}

std::vector<Passage> crossed_passages(const std::vector<Pose2> & route, const std::vector<GivenPassage> & given)
{
  std::vector<Crossing> crossings;
  for (const auto & passage : given) find_crossings(route, passage, crossings);
  std::stable_sort(crossings.begin(), crossings.end(), [](const Crossing & a, const Crossing & b) { return a.at < b.at; });
  std::vector<Passage> out;
  out.reserve(crossings.size());
  for (auto & crossing : crossings) out.push_back(std::move(crossing.passage));
  return out;
}

bool same_crossings(const std::vector<Passage> & a, const std::vector<Passage> & b)
{
  return std::equal(a.begin(), a.end(), b.begin(), b.end(), [](const Passage & p, const Passage & q) {
    return std::hypot(0.5 * (p.entry.x + p.far.x - q.entry.x - q.far.x),
                      0.5 * (p.entry.y + p.far.y - q.entry.y - q.far.y)) <= kSamePassageM &&
           std::abs(wrap_angle(p.yaw - q.yaw)) <= kSamePassageRad;
  });
}

std::vector<double> turn_places(const std::vector<Pose2> & poses, bool allow_at_start, bool allow_at_end)
{
  std::vector<double> places;
  if (poses.size() < 2) return places;
  // [begin, end): the pairs (i, i + 1) to check
  std::size_t begin = 0, end = poses.size() - 1;
  if (allow_at_start)
    while (begin < end && separation(poses[begin], poses[begin + 1]) <= kSamePositionM) ++begin;
  if (allow_at_end)
    while (end > begin && separation(poses[end - 1], poses[end]) <= kSamePositionM) --end;
  double along = 0.0;
  for (std::size_t i = begin; i < end; ++i) {
    const double d = separation(poses[i], poses[i + 1]);
    if (d > kSamePositionM) along += d;
    else if (std::abs(wrap_angle(poses[i + 1].yaw - poses[i].yaw)) > kTurnRad &&
             (places.empty() || along - places.back() > kSamePositionM))
      places.push_back(along);
  }
  return places;
}

bool turns_in_place(const std::vector<Pose2> & poses, bool allow_at_start, bool allow_at_end)
{
  return !turn_places(poses, allow_at_start, allow_at_end).empty();
}

bool starts_at(const std::vector<Pose2> & poses, const Pose2 & pose)
{
  return !poses.empty() && same_pose(poses.front(), pose);
}

bool ends_at(const std::vector<Pose2> & poses, const Pose2 & pose)
{
  return !poses.empty() && same_pose(poses.back(), pose);
}

bool straight_up_to(const std::vector<Pose2> & poses, const Pose2 & from, const Pose2 & to)
{
  return straight(poses, from, to, false);
}

bool straight_between(const std::vector<Pose2> & poses, const Pose2 & from, const Pose2 & to)
{
  return straight(poses, from, to, true) && separation(poses.back(), to) <= kPoseM;
}

bool on_axis(const Pose2 & pose, const Passage & passage)
{
  return std::abs(beside_axis(pose, passage)) <= kAxisM && std::abs(wrap_angle(pose.yaw - passage.yaw)) <= kAxisRad;
}

bool inside_run_in(const Pose2 & pose, const Passage & passage, double run_in_m)
{
  return along_axis(pose, passage) >= -run_in_m && past_far_side(pose, passage) <= 0.0 &&
         std::abs(beside_axis(pose, passage)) <= 0.5 * passage.width_m;
}

double past_far_side(const Pose2 & pose, const Passage & passage)
{
  return along_axis(pose, passage) - distance(passage.entry, passage.far);
}

double length_m(const std::vector<Pose2> & poses)
{
  double length = 0.0;
  for (std::size_t i = 1; i < poses.size(); ++i) length += separation(poses[i - 1], poses[i]);
  return length;
}

ApproachPlan::ApproachPlan(ApproachSettings settings, std::vector<double> lattice_headings, const Pose2 & start,
                           const Pose2 & goal, std::vector<Passage> crossed)
: settings_(std::move(settings)), headings_(std::move(lattice_headings)), run_ins_{settings_.run_in_m},
  run_outs_{settings_.run_out_m}, start_(start), goal_(goal), crossed_(std::move(crossed)), choices_(crossed_.size())
{
  run_ins_.insert(run_ins_.end(), settings_.run_in_steps_m.begin(), settings_.run_in_steps_m.end());
  run_outs_.insert(run_outs_.end(), settings_.run_out_steps_m.begin(), settings_.run_out_steps_m.end());
  if (crossed_.empty()) return;
  if (crossed_.size() > static_cast<std::size_t>(settings_.max_passages)) {
    give_up("more than max_passages");
    return;
  }
  for (std::size_t i = 0; i + 1 < crossed_.size(); ++i)
    limit_exit(i, distance(crossed_[i].far, crossed_[i + 1].entry) - settings_.run_in_m - kPastExitM,
               "the next passage is too near");
  limit_exit(crossed_.size() - 1, past_far_side(goal_, crossed_.back()) - kPastExitM, "the goal is too near");
  if (inside_run_in(start_, crossed_.front(), settings_.run_in_m)) {
    auto & c = choices_.front();
    c.approach = false;
    c.exit = c.exit && on_axis(start_, crossed_.front());
    c.reason = "start inside the run-in";
  }
}

std::size_t ApproachPlan::applied() const
{
  return static_cast<std::size_t>(std::count_if(choices_.begin(), choices_.end(),
                                                [](const Choice & c) { return c.approach || c.exit; }));
}

std::vector<PassageOutcome> ApproachPlan::outcomes() const
{
  std::vector<PassageOutcome> out;
  for (std::size_t i = 0; i < crossed_.size(); ++i) {
    const auto & c = choices_[i];
    out.push_back({crossed_[i], c.approach || c.exit, c.exit, c.approach ? run_ins_[c.run_in] : 0.0,
                   c.exit ? run_outs_[c.run_out] : 0.0, c.reason});
  }
  return out;
}

std::vector<RouteNode> ApproachPlan::nodes() const
{
  std::vector<RouteNode> out{{start_, NodeKind::Start}};
  for (std::size_t i = 0; i < crossed_.size(); ++i) {
    const auto & c = choices_[i];
    if (c.approach) out.push_back({approach_pose(crossed_[i], run_ins_[c.run_in], headings_), NodeKind::Approach, i, c.run_in});
    if (c.exit) out.push_back({exit_pose(crossed_[i], run_outs_[c.run_out], headings_), NodeKind::Exit, i, c.run_out});
  }
  out.push_back({goal_, NodeKind::Goal});
  return out;
}

Pose2 ApproachPlan::far_side(std::size_t passage) const { return exit_pose(crossed_[passage], 0.0, headings_); }

std::vector<Pose2> ApproachPlan::sweep(const RouteNode & node) const
{
  const Pose2 far = far_side(node.passage);
  return node.kind == NodeKind::Approach ? std::vector<Pose2>{node.pose, far} : std::vector<Pose2>{far, node.pose};
}

void ApproachPlan::blocked(const RouteNode & node)
{
  if (node.kind == NodeKind::Approach) next_run_in(node.passage, "pose blocked");
  else next_run_out(node.passage, "pose blocked");
}

bool ApproachPlan::accept(std::size_t k, const LegResult & leg)
{
  const auto route = nodes();
  const RouteNode & a = route.at(k), & b = route.at(k + 1);
  const bool first = k == 0, last = k + 2 == route.size();
  std::string why;
  bool at_start = false, crooked = false;  // what is wrong lies where the leg starts; in the passage it goes through
  if (!leg.found) {
    why = leg.reason;
    at_start = !first && leg.start_blocked;
  } else if (!first && !starts_at(leg.poses, a.pose)) {
    why = "the legs do not meet";
    at_start = true;
  } else if (!last && !ends_at(leg.poses, b.pose)) {
    why = "leg ends beside its pose";
  } else if (b.kind == NodeKind::Exit
               ? !straight_between(leg.poses, a.pose, b.pose)
               : a.kind == NodeKind::Approach && !straight_up_to(leg.poses, a.pose, far_side(a.passage))) {
    why = "leg not straight through the passage";
    crooked = true;
  } else {
    // a turn in place away from the poses is the first pass's business as well; near them it is a corner in the route
    const double length = length_m(leg.poses);
    bool near_end = false;
    for (const double place : turn_places(leg.poses, first, last)) {
      at_start = at_start || (!first && place < kTurnClearM);
      near_end = near_end || (!last && length - place < kTurnClearM);
    }
    if (!at_start && !near_end) return true;
    why = "leg turns in place";
  }
  if (b.kind == NodeKind::Exit) next_run_out(b.passage, why);
  else if (at_start && a.kind == NodeKind::Exit) next_run_out(a.passage, why);
  else if (at_start || crooked) drop(a.passage, why);
  else if (b.kind == NodeKind::Approach) next_run_in(b.passage, why);
  else if (a.kind == NodeKind::Exit) next_run_out(a.passage, why);
  else drop(a.passage, why);
  return false;
}

std::optional<JoinedRoute> ApproachPlan::join(const std::vector<LegResult> & legs, double first_pass_length_m,
                                              std::size_t first_pass_turns, std::size_t max_poses)
{
  JoinedRoute joined;
  joined.smoothed = true;
  for (std::size_t k = 0; k < legs.size(); ++k) {
    joined.poses.insert(joined.poses.end(), legs[k].poses.begin() + (k == 0 ? 0 : 1), legs[k].poses.end());
    joined.smoothed = joined.smoothed && legs[k].smoothed;
  }
  if (joined.poses.size() > max_poses) {
    give_up("the route exceeds the pose limit");
    return std::nullopt;
  }
  if (length_m(joined.poses) > first_pass_length_m + settings_.detour_m * static_cast<double>(applied())) {
    give_up("detour");
    return std::nullopt;
  }
  if (turn_places(joined.poses, true, true).size() > first_pass_turns) {
    give_up("more turns in place than the first pass");
    return std::nullopt;
  }
  if (!same_crossings(crossed_passages(joined.poses, settings_.given_passages), crossed_)) {
    give_up("another passage");
    return std::nullopt;
  }
  return joined;
}

void ApproachPlan::give_up(const std::string & reason)
{
  for (std::size_t i = 0; i < choices_.size(); ++i)
    if (choices_[i].approach || choices_[i].exit) drop(i, reason);
}

void ApproachPlan::drop(std::size_t passage, const std::string & reason)
{
  choices_[passage] = {0, 0, false, false, reason};
}

// No exit pose past `run_out_m`.
void ApproachPlan::limit_exit(std::size_t passage, double run_out_m, const std::string & reason)
{
  while (choices_[passage].exit && run_outs_[choices_[passage].run_out] > run_out_m) next_run_out(passage, reason);
}

void ApproachPlan::next_run_out(std::size_t passage, const std::string & reason)
{
  auto & c = choices_[passage];
  if (c.run_out + 1 == run_outs_.size()) c.exit = false;
  else ++c.run_out;
  c.reason = reason;
}

void ApproachPlan::next_run_in(std::size_t passage, const std::string & reason)
{
  if (choices_[passage].run_in + 1 == run_ins_.size()) return drop(passage, reason);
  ++choices_[passage].run_in;
  choices_[passage].reason = reason;
}
}  // namespace wholebody::routing
