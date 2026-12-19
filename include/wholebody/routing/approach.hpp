#pragma once

#include <optional>
#include <string>
#include <utility>
#include <vector>
#include "wholebody/routing/types.hpp"

namespace wholebody::routing
{
// The aligned approach to narrow passages: the geometry of a passage as a route
// crosses it, the poses a route is planned through, and the checks on the legs between them.

// A passage given by hand: the two points where its axis meets its two faces, and its free width. Undirected.
struct GivenPassage
{
  Point2 a, b;
  double width_m = 0.0;
};

// A passage as a route crosses it: `entry` and `far` on its axis, `yaw` from entry to far.
struct Passage
{
  Point2 entry, far;
  double yaw = 0.0, width_m = 0.0;
};

struct ApproachSettings
{
  bool enabled = false;
  double narrow_width_m = 1.25;                // a free width at or below this is a passage (passage detection from the map)
  double run_in_m = 0.65;                      // the approach pose before the entry
  std::vector<double> run_in_steps_m{0.55, 0.45};  // the shorter run-ins tried when a leg fails, decreasing
  double run_out_m = 0.5;                      // the exit pose past the far side
  std::vector<double> run_out_steps_m{0.25};   // the nearer exit poses tried when one fails, decreasing
  double detour_m = 1.0;                       // the joined route's extra length allowed per applied passage
  int max_passages = 4;
  int leg_iterations = 0;  // a leg's Smac iteration cap; 0: twice the first pass's iterations + 4,096
  std::vector<GivenPassage> given_passages;
};

// Throws std::invalid_argument.
void validate(const ApproachSettings & settings);

// The lattice heading nearest to `yaw`, wrapped to [-pi, pi]; the first of equals. Throws std::invalid_argument without
// headings or for a nonfinite yaw.
double nearest_heading(double yaw, const std::vector<double> & lattice_headings);

// On the passage's axis, `run_in_m` before its entry (`run_out_m` past its far side), with the nearest lattice heading.
Pose2 approach_pose(const Passage & passage, double run_in_m, const std::vector<double> & lattice_headings);
Pose2 exit_pose(const Passage & passage, double run_out_m, const std::vector<double> & lattice_headings);

// The given passages the route's polyline crosses, in route order, directed by the crossing; a passage crossed twice
// appears twice. A passage's gate is the segment of `width_m` through the middle of its axis, normal to it; a crossing
// goes from strictly one side of it to strictly the other. A route that starts or ends on the gate has not crossed it.
// Throws std::invalid_argument for a passage without an axis (a == b) or a width.
std::vector<Passage> crossed_passages(const std::vector<Pose2> & route, const std::vector<GivenPassage> & given);

// Whether the two lists cross the same passages in the same order and direction: pairwise, the middles within 0.5 m and
// the axes within 0.5 rad (a crossing found again on another route through the same door lies a cell or two beside).
bool same_crossings(const std::vector<Passage> & a, const std::vector<Passage> & b);

// The places where a position repeats (within 1e-6 m) with another yaw (over 1e-3 rad), as distances along the poses;
// without the unbroken run of poses at the first (last) position when turning there is allowed.
std::vector<double> turn_places(const std::vector<Pose2> & poses, bool allow_at_start, bool allow_at_end);
bool turns_in_place(const std::vector<Pose2> & poses, bool allow_at_start, bool allow_at_end);

// Whether the poses start (end) at `pose` (1e-4 m, 1e-4 rad).
bool starts_at(const std::vector<Pose2> & poses, const Pose2 & pose);
bool ends_at(const std::vector<Pose2> & poses, const Pose2 & pose);

// Whether the polyline is the straight line between the two positions: it starts at `from` and ends at `to` (1e-4 m),
// every pose lies within 0.05 m of the line, every chord within 0.09 rad of its direction (so it only advances).
bool straight_between(const std::vector<Pose2> & poses, const Pose2 & from, const Pose2 & to);

// The same up to `to`'s distance along the line only: what comes after may turn away. A polyline that ends before it is
// checked whole.
bool straight_up_to(const std::vector<Pose2> & poses, const Pose2 & from, const Pose2 & to);

// Whether the pose stands on the passage's axis and faces along it (0.05 m, 0.09 rad).
bool on_axis(const Pose2 & pose, const Passage & passage);

// Whether the position is inside the passage or its run-in: along the axis from `run_in_m` before the entry to the far
// side, beside it at most half the width.
bool inside_run_in(const Pose2 & pose, const Passage & passage, double run_in_m);

// How far past the passage's far side the position is, along the axis.
double past_far_side(const Pose2 & pose, const Passage & passage);

double length_m(const std::vector<Pose2> & poses);

// What became of a passage the first pass's route crosses.
struct PassageOutcome
{
  Passage passage;
  bool applied = false;    // the route is planned through this passage's approach pose, or its exit pose alone
  bool exit_pose = false;  // and through its exit pose
  double run_in_m = 0.0;   // the approach pose's run-in; 0 without one
  double run_out_m = 0.0;  // the exit pose's run-out; 0 without one
  std::string reason;      // why it was not applied, or why not with every pose as set
};

// A pose the route is planned through, and a leg between two of them as its search ended.
enum class NodeKind { Start, Approach, Exit, Goal };
struct RouteNode
{
  Pose2 pose;
  NodeKind kind = NodeKind::Start;
  std::size_t passage = 0, step = 0;  // which of the run-ins (an approach pose) or run-outs (an exit pose)
};
struct LegResult
{
  bool found = false;
  std::string reason;  // why it was not found
  std::vector<Pose2> poses;
  bool smoothed = false;       // the plan as Smac returned it (smoothed where Smac smooths), not its raw fallback
  bool start_blocked = false;  // not found because of where it starts
};
struct JoinedRoute
{
  std::vector<Pose2> poses;
  bool smoothed = false;  // of every leg
};

// The poses a route is planned through at the passages its first pass crosses, and what a failure costs: an approach
// pose is tried at the shorter run-ins and then dropped with its passage, an exit pose at the shorter run-outs and then
// dropped. The choices only narrow, so the attempts are bounded. No search, no grid.
class ApproachPlan
{
public:
  ApproachPlan(ApproachSettings settings, std::vector<double> lattice_headings, const Pose2 & start, const Pose2 & goal,
               std::vector<Passage> crossed);

  // The passages with a pose left; none: the first pass's route stands.
  std::size_t applied() const;
  std::vector<PassageOutcome> outcomes() const;
  // Start, the poses in route order, goal. Leg k goes from node k to node k + 1.
  std::vector<RouteNode> nodes() const;
  // The straight sweep that must be clear for an approach or exit pose: between it and the passage's far side.
  std::vector<Pose2> sweep(const RouteNode & node) const;
  void blocked(const RouteNode & node);  // its sweep is not clear
  // Whether leg k can stay; otherwise what it costs is dropped and nodes() has changed.
  bool accept(std::size_t k, const LegResult & leg);
  // The accepted legs joined, each joint pose once. None, and no passage left, when the route has too many poses, is
  // longer than the first pass's by more than the detour allowed, turns in place inside the route more often than the
  // first pass or does not cross the same passages.
  std::optional<JoinedRoute> join(const std::vector<LegResult> & legs, double first_pass_length_m,
                                  std::size_t first_pass_turns, std::size_t max_poses);

private:
  struct Choice
  {
    std::size_t run_in = 0, run_out = 0;
    bool approach = true, exit = true;
    std::string reason;
  };
  void give_up(const std::string & reason);
  void drop(std::size_t passage, const std::string & reason);
  void limit_exit(std::size_t passage, double run_out_m, const std::string & reason);
  void next_run_out(std::size_t passage, const std::string & reason);
  void next_run_in(std::size_t passage, const std::string & reason);
  Pose2 far_side(std::size_t passage) const;

  ApproachSettings settings_;
  std::vector<double> headings_, run_ins_, run_outs_;
  Pose2 start_, goal_;
  std::vector<Passage> crossed_;
  std::vector<Choice> choices_;
};
}  // namespace wholebody::routing
