#pragma once
// The planner in mujoco-site-testbed's live session: destinations come from the client, and the stream shows what is
// planned. The frames and commands it adds to the session's are listed here; the session's own are in the test bed's
// PROTOCOL.md.
//
// Commands, each answered by the event goal_ack {command, client_request, action, goal_id, reason}: action is "accepted",
// "applied", "rejected", ...; client_request is the command's own, returned as it came. A target that is not one gets the
// session's error event instead.
//   submit_goal {target: [x, y, yaw]}  drive there, instead of to the current goal
//   cancel_goal                        stop
// Frames (times are the simulation's; "layout" in a header says what the block holds):
//   Goal        {t, event, reason, goal_id, state, target, route_id, deadline}, whenever something happens to a goal:
//               accepted, route_accepted, replan_requested, blocked (a worker stands in the way), and its end: reached,
//               failed, timed_out, canceled, superseded. A destination that was rejected has goal_id 0, and no state and
//               deadline (null).
//   Route       {t, goal_id, route_id}, after its goal's route_accepted, but for a route that the same cycle ended or gave
//               up; block: x, y, yaw of the route's poses, from the robot to the destination
//   Plans       {t, plan_id, goal_id, route_id, status, homotopy}: a plan of the medium planner, made at t; block: every
//               0.1 s its time from t, x, y, yaw and the six arm joints
//   Prediction  {t, status, stage_dt}: the MPC's plan, every fifth one; block: x, y, yaw and the arm joints every stage_dt
//               from t. It is driven with the status "ok" or "fallback", else the robot holds.
// In the run's Hello's "controller": {name, capabilities: the commands it takes and "route", "plans" (without --mpc-only)
// and "prediction", perception, stop_check, goal_timeout_s}.
// In every State's "controller": {status, holding, following, goal_id, route_id, medium_plans, stop_holds, scans,
// perceived_boxes}; holding: no route is tracked; following: the MPC follows a medium plan; goal_id and route_id: the
// last goal's, also after its end (0: none yet); medium_plans: made for it; the other counts are the run's.
#include <cstdint>
#include <string>
#include <vector>

#include <site_testbed/live.hpp>

#include "wholebody/testbed/planner_controller.hpp"

namespace wholebody::testbed
{
class LivePlanner : public PlannerController, public site_testbed::LiveController
{
public:
  static constexpr double kGoalTimeoutS = 300.0;  // enough to cross the site

  explicit LivePlanner(PlannerConfig config = testbed_config());
  // The scenario's world and start; its goals are left to the client.
  void start(const site_testbed::Scenario & scenario, site_testbed::SimRobot & robot) override;
  bool cycle(site_testbed::SimRobot & robot) override;

  nlohmann::json describe() const override;
  nlohmann::json status() const override;
  std::optional<nlohmann::json> command(const nlohmann::json & control, site_testbed::SimRobot & robot) override;
  std::vector<std::string> take_frames() override;
  std::vector<std::string> resync_frames() const override;  // the last goal, its route and its plan

private:
  void on_goal_event(const planner::GoalEvent & event) override;

  bool medium_, perception_, stop_check_;
  double stage_dt_;
  std::vector<std::string> frames_;
  std::string goal_frame_, route_frame_, plan_frame_;  // the last of each that still holds; empty: none
  std::uint64_t shown_plan_ = 0;
  long solved_ = 0;
  bool following_ = false;
};
}  // namespace wholebody::testbed
