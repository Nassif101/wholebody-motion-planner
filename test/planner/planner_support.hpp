#pragma once
// What the planner's tests share: a walled yard as a known map, the shipped robot's setup, a kinematic robot in its
// carry pose, and a loop that steps the planner and keeps its goal events.
#include <cmath>
#include <string>
#include <utility>
#include <vector>

#include "wholebody/medium/problem.hpp"
#include "wholebody/paths.hpp"
#include "wholebody/planner.hpp"
#include "wholebody/planner/setup.hpp"

namespace planner_support
{
using wholebody::planner::GoalEventKind;

inline wholebody::Box wall(const std::string & name, double x, double y, double sx, double sy)
{
  return {name, {x, y, 0.25}, {sx, sy, 0.5}};
}
// An 8 m by 6 m yard: x from -1 to 7, y from -3 to 3.
inline std::vector<wholebody::Box> yard()
{
  return {wall("north", 3.0, 3.0, 8.2, 0.1), wall("south", 3.0, -3.0, 8.2, 0.1), wall("west", -1.0, 0.0, 0.1, 6.0),
          wall("east", 7.0, 0.0, 0.1, 6.0)};
}
inline wholebody::KnownMap map_of(std::vector<wholebody::Box> boxes)
{
  wholebody::KnownMap map;
  map.boxes = std::move(boxes);
  return map;
}

inline const wholebody::planner::Setup & setup()
{
  const std::string share = wholebody::share_dir();
  static const wholebody::planner::Setup s(wholebody::medium::load_medium_config(share + "/config/medium.yaml"),
                                           share + "/robot", share + "/config/operating_envelope.yaml");
  return s;
}
inline wholebody::mpc::State carry_at(double x, double y, double yaw)
{
  wholebody::mpc::State s;
  s << x, y, yaw, setup().poses().at("carry");
  return s;
}
inline wholebody::KinematicRobot robot_at(double x, double y, double yaw)
{
  return wholebody::KinematicRobot(carry_at(x, y, yaw), setup().limits().breakaway);
}

// Steps the planner until no goal is active or the robot's clock passes `limit_s`, keeping the goal events.
struct Events
{
  std::vector<wholebody::planner::GoalEvent> all;
  bool run(wholebody::Planner & planner, double limit_s)
  {
    while (planner.time() < limit_s) {
      const bool active = planner.step();
      take(planner);
      if (!active) return true;
    }
    return false;
  }
  void take(wholebody::Planner & planner)
  {
    for (auto & e : planner.take_goal_events()) all.push_back(std::move(e));
  }
  const wholebody::planner::GoalEvent * last(GoalEventKind kind) const
  {
    for (auto it = all.rbegin(); it != all.rend(); ++it)
      if (it->kind == kind) return &*it;
    return nullptr;
  }
  // The last event of the kind that applied at `t` or before.
  const wholebody::planner::GoalEvent * last(GoalEventKind kind, double t) const
  {
    for (auto it = all.rbegin(); it != all.rend(); ++it)
      if (it->kind == kind && it->applied_at <= t) return &*it;
    return nullptr;
  }
  // The first event of the kind after `after` (null: from the start).
  const wholebody::planner::GoalEvent * next(GoalEventKind kind,
                                             const wholebody::planner::GoalEvent * after = nullptr) const
  {
    for (auto it = after ? all.begin() + (after - all.data()) + 1 : all.begin(); it != all.end(); ++it)
      if (it->kind == kind) return &*it;
    return nullptr;
  }
};

inline double distance_to(const wholebody::Robot & robot, double x, double y)
{
  return std::hypot(robot.state()(0) - x, robot.state()(1) - y);
}
}  // namespace planner_support
