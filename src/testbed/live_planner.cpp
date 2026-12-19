#include "wholebody/testbed/live_planner.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

#include <site_testbed/frames.hpp>

#include "wholebody/medium/planner.hpp"

namespace wholebody::testbed
{
namespace tb = site_testbed;
using nlohmann::json;
using planner::GoalEventKind;

namespace
{
constexpr long kPredictionEvery = 5;  // MPC cycles

json pose_json(const routing::Pose2 & p) { return {p.x, p.y, p.yaw}; }

json acknowledgement(const json & control, const planner::GoalAcknowledgement & ack)
{
  json out = {{"event", "goal_ack"}, {"command", control.at("cmd")}, {"action", planner::to_string(ack.action)},
              {"goal_id", ack.goal_id}, {"reason", ack.reason}};
  if (control.contains("client_request")) out["client_request"] = control.at("client_request");
  return out;
}

routing::Pose2 target_of(const json & control)
{
  const auto wrong = [] { return std::invalid_argument("submit_goal: target must be [x, y, yaw]"); };
  if (!control.contains("target") || !control.at("target").is_array() || control.at("target").size() != 3) throw wrong();
  double v[3];
  for (std::size_t i = 0; i < 3; ++i) {
    const json & number = control.at("target").at(i);
    if (!number.is_number()) throw wrong();
    v[i] = number.get<double>();
  }
  return {v[0], v[1], v[2]};
}
}  // namespace

LivePlanner::LivePlanner(PlannerConfig config)
: PlannerController(config), medium_(config.medium), perception_(config.perception), stop_check_(config.stop_check),
  stage_dt_(planner_mpc_config(config).dt)
{
}

void LivePlanner::start(const tb::Scenario & scenario, tb::SimRobot & robot)
{
  frames_.clear();
  goal_frame_.clear();
  route_frame_.clear();
  plan_frame_.clear();
  shown_plan_ = 0;
  solved_ = 0;
  following_ = false;
  tb::Scenario world = scenario;
  world.goals.clear();
  world.timeout_s = kGoalTimeoutS;
  PlannerController::start(world, robot);
}

bool LivePlanner::cycle(tb::SimRobot & robot)
{
  const double from = robot.time();
  const PlannerCounts before = planner().counts();
  const bool more = PlannerController::cycle(robot);
  const PlannerCounts now = planner().counts();
  following_ = now.following_cycles > before.following_cycles;

  const medium::PlanOutput * plan = planner().medium_plan();
  if (plan && plan->plan_id != shown_plan_ && !plan->display.empty() && planner().goal()) {
    shown_plan_ = plan->plan_id;
    std::vector<float> samples;
    samples.reserve(10 * plan->display.size());
    for (const auto & row : plan->display)
      for (const double v : row) samples.push_back(static_cast<float>(v));
    plan_frame_ = tb::encode(tb::FrameType::Plans,
                             {{"t", plan->planned_at}, {"plan_id", plan->plan_id},
                              {"goal_id", planner().goal()->search_token.goal}, {"route_id", plan->route_id},
                              {"status", plan->status}, {"homotopy", plan->homotopy},
                              {"layout", "t x y yaw q0..q5"}},
                             {samples});
    frames_.push_back(plan_frame_);
  }
  if (now.mpc_cycles > before.mpc_cycles && solved_++ % kPredictionEvery == 0) {
    const mpc::CycleOutput & cycle = planner().last_cycle();
    std::vector<float> states;
    for (const mpc::State & x : cycle.plan.x)
      for (int i = 0; i < x.size(); ++i) states.push_back(static_cast<float>(x(i)));
    if (!states.empty())  // a hold in the place of the MPC's command comes without a plan
      frames_.push_back(tb::encode(tb::FrameType::Prediction,
                                   {{"t", from}, {"status", mpc::to_string(cycle.status)}, {"stage_dt", stage_dt_},
                                    {"layout", "x y yaw q0..q5"}},
                                   {states}));
  }
  return more;
}

void LivePlanner::on_goal_event(const planner::GoalEvent & e)
{
  if (e.kind == GoalEventKind::EnvironmentChanged || e.kind == GoalEventKind::Reset) return;  // the map's, not a goal's
  json header = {{"t", planner().time()}, {"event", planner::to_string(e.kind)}, {"reason", e.reason}, {"goal_id", 0},
                 {"state", nullptr}, {"target", nullptr}, {"route_id", 0}, {"deadline", nullptr}};
  if (e.goal) {
    header["goal_id"] = e.goal->search_token.goal;
    header["state"] = planner::to_string(e.goal->state);
    header["target"] = pose_json(e.goal->submission.target);
    header["route_id"] = e.goal->route_id;
    header["deadline"] = e.goal->deadline;
  } else if (e.request) {
    header["target"] = pose_json(e.request->target);
  }
  frames_.push_back(tb::encode(tb::FrameType::Goal, header, {}));
  if (!e.goal) return;
  goal_frame_ = frames_.back();
  const bool active = e.goal->state == planner::GoalState::Planning || e.goal->state == planner::GoalState::Tracking;
  if (!active || e.kind == GoalEventKind::Accepted) {
    route_frame_.clear();
    plan_frame_.clear();
  }
  if (e.kind != GoalEventKind::RouteAccepted) return;
  std::vector<float> poses;
  for (const routing::Pose2 & p : planner().route_poses())
    for (const double v : {p.x, p.y, p.yaw}) poses.push_back(static_cast<float>(v));
  route_frame_.clear();
  if (poses.empty()) return;  // the same cycle ended the goal (the robot was there already) or gave the route up
  route_frame_ = tb::encode(tb::FrameType::Route,
                            {{"t", planner().time()}, {"goal_id", e.goal->search_token.goal}, {"route_id", e.goal->route_id},
                             {"layout", "x y yaw"}},
                            {poses});
  frames_.push_back(route_frame_);
}

json LivePlanner::describe() const
{
  json capabilities = {"submit_goal", "cancel_goal", "route", "prediction"};
  if (medium_) capabilities.push_back("plans");
  return {{"capabilities", capabilities}, {"perception", perception_}, {"stop_check", stop_check_},
          {"goal_timeout_s", kGoalTimeoutS}};
}

json LivePlanner::status() const
{
  const Planner & p = planner();
  const PlannerCounts counts = p.counts();
  const bool holding = !p.route();
  return {{"status", holding ? "holding" : mpc::to_string(p.last_cycle().status)}, {"holding", holding},
          {"following", following_ && !holding}, {"goal_id", p.goal() ? p.goal()->search_token.goal : 0},
          {"route_id", p.goal() ? p.goal()->route_id : 0}, {"medium_plans", counts.medium_plans},
          {"stop_holds", counts.stop_holds}, {"scans", counts.scans}, {"perceived_boxes", counts.perceived_boxes}};
}

std::optional<json> LivePlanner::command(const json & control, tb::SimRobot &)
{
  planner::GoalAcknowledgement ack;
  if (control.at("cmd") == "submit_goal") ack = planner().submit_goal(target_of(control));
  else if (control.at("cmd") == "cancel_goal") ack = planner().cancel_goal();
  else return std::nullopt;
  take_events();
  return acknowledgement(control, ack);
}

std::vector<std::string> LivePlanner::take_frames() { return std::exchange(frames_, {}); }

std::vector<std::string> LivePlanner::resync_frames() const
{
  std::vector<std::string> out;
  for (const std::string & f : {goal_frame_, route_frame_, plan_frame_})
    if (!f.empty()) out.push_back(f);
  return out;
}
}  // namespace wholebody::testbed
