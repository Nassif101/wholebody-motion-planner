#include "wholebody/testbed/planner_controller.hpp"

#include <algorithm>
#include <stdexcept>

#include "wholebody/medium/closed_loop.hpp"
#include "wholebody/mpc/formulation.hpp"
#include "wholebody/paths.hpp"

namespace wholebody::testbed
{
namespace tb = site_testbed;
using planner::GoalEventKind;

namespace
{
constexpr double kStallS = 45.0;  // the tools': a goal without progress for this long has failed

bool ends_goal(GoalEventKind kind)
{
  switch (kind) {
    case GoalEventKind::Reached:
    case GoalEventKind::Failed:
    case GoalEventKind::TimedOut:
    case GoalEventKind::Canceled:
    case GoalEventKind::Superseded:
    case GoalEventKind::Rejected: return true;
    default: return false;
  }
}

// The arguments both tools take for the planner; false: not one of them.
template <class Value>
bool planner_argument(const std::string & arg, const Value & value, PlannerConfig & planner)
{
  if (arg == "--mpc-config") planner.mpc_config = value();
  else if (arg == "--medium-config") planner.medium_config = value();
  else if (arg == "--tracking-model") planner.tracking_model = value();
  else if (arg == "--mpc-only") planner.medium = false;
  else if (arg == "--no-perception") planner.perception = false;
  else if (arg == "--no-stop-check") planner.stop_check = false;
  else return false;
  return true;
}

tb::PlantMode plant_mode(const std::string & v)
{
  if (v == "ideal") return tb::PlantMode::Ideal;
  if (v == "realistic") return tb::PlantMode::Realistic;
  throw std::invalid_argument("--mode " + v + ": ideal or realistic");
}

unsigned long long whole_number(const std::string & arg, const std::string & v)
{
  std::size_t used = 0;
  unsigned long long number = 0;
  try {
    number = std::stoull(v, &used);
  } catch (const std::exception &) {
    used = 0;
  }
  if (used != v.size() || v.empty() || v.front() == '-') throw std::invalid_argument(arg + " " + v + ": not a whole number");
  return number;
}
}  // namespace

PlannerConfig testbed_config(PlannerConfig base)
{
  const std::string mpc_config = base.mpc_config.empty() ? share_dir() + "/config/wholebody_mpc.yaml" : base.mpc_config;
  if (base.tracking_model.empty() && mpc::load_mpc_config(mpc_config).tracking_model.empty()) {
    base.tracking_model = share_dir() + "/config/tracking_model.yaml";
    if (!base.turn_gain_correction) base.turn_gain_correction = true;
  }
  return base;
}

PlannerController::PlannerController(PlannerConfig config) : config_(std::move(config)) {}
PlannerController::~PlannerController() = default;

void PlannerController::start(const tb::Scenario & scenario, tb::SimRobot & robot)
{
  const bool unmapped = std::any_of(scenario.obstacles.begin(), scenario.obstacles.end(),
                                    [](const tb::Obstacle & o) { return !o.known; });
  needs_lidar_ = config_.perception && (unmapped || !scenario.movers.empty());
  const double rate = robot.profile().lidar.rate_hz;
  no_scan_s_ = rate > 0.0 ? kNoScanPeriods / rate : 1.0;
  started_ = robot.time();
  scenario_ = scenario.name;
  // nothing of the run before is left, also when this one does not start
  planner_.reset();
  robot_.reset();
  realtime_.reset();
  final_counts_ = PlannerCounts{};
  routes_ = replans_ = blocked_ = most_boxes_ = 0;
  goals_.clear();
  next_ = 0;
  settling_ = 0;
  ended_ = nlohmann::json::array();
  // The planner's threads read the robot's clock, which only a real-time run keeps for them; and a lockstep planner
  // would hold a real-time run up at every plan.
  if (config_.realtime != robot.realtime())
    throw std::invalid_argument(config_.realtime
                                  ? "PlannerController: the planner is in real time (PlannerConfig::realtime) and the "
                                    "run is not (site_testbed::RunOptions::realtime)"
                                  : "PlannerController: the run is in real time (site_testbed::RunOptions::realtime) "
                                    "and the planner is not (PlannerConfig::realtime)");
  PlannerConfig config = config_;
  config.goal_timeout_s = scenario.timeout_s;
  robot_ = std::make_unique<SimRobotAdapter>(robot);
  planner_ = std::make_unique<Planner>(config, known_map(scenario), *robot_);
  realtime_ = planner_->realtime_counts();
  for (const tb::Pose2 & g : scenario.goals) goals_.push_back({g.x, g.y, g.yaw});
  if (!goals_.empty()) submit_next();
}

void PlannerController::submit_next()
{
  planner_->submit_goal(goals_.at(next_++));
  take_events();
}

void PlannerController::take_events()
{
  for (const auto & e : planner_->take_goal_events()) {
    routes_ += e.kind == GoalEventKind::RouteAccepted;
    replans_ += e.kind == GoalEventKind::ReplanRequested;
    blocked_ += e.kind == GoalEventKind::Blocked;
    on_goal_event(e);
    if (!ends_goal(e.kind)) continue;
    nlohmann::json target = nullptr;
    if (e.goal) target = {e.goal->submission.target.x, e.goal->submission.target.y, e.goal->submission.target.yaw};
    else if (e.request) target = {e.request->target.x, e.request->target.y, e.request->target.yaw};
    ended_.push_back({{"target", target}, {"end", planner::to_string(e.kind)}, {"reason", e.reason}, {"t", e.applied_at}});
  }
}

bool PlannerController::cycle(tb::SimRobot & robot)
{
  // one planner step a cycle: one command (a hold while no goal is active)
  const bool active = planner_->step();
  const PlannerCounts counts = planner_->counts();
  most_boxes_ = std::max(most_boxes_, counts.perceived_boxes);
  take_events();
  if (needs_lidar_ && counts.scans == 0 && robot.time() - started_ > no_scan_s_)
    throw std::runtime_error("PlannerController: " + scenario_ +
                             " has obstacles the map lacks or workers, and no lidar scan came: the run needs the lidar "
                             "(site_testbed::RunOptions::lidar)");
  if (active) return true;
  // No goal is active (it ended, or was refused). A goal reached within the tolerances, as Nav2's goal checker judges it,
  // can leave the base braking: the executor holds the robot until it rests (at most 2 s), so the runner judges it at
  // rest; then the next goal.
  if (!robot.base_at_rest() && settling_ < kSettleCycles) {
    ++settling_;
    return true;
  }
  settling_ = 0;
  if (next_ >= goals_.size()) return false;
  submit_next();
  return true;
}

void PlannerController::end()
{
  if (!planner_) return;
  final_counts_ = planner_->counts();
  planner_.reset();  // its threads read the run's robot: they are stopped and joined here
}

nlohmann::json PlannerController::record() const
{
  const PlannerCounts counts = planner_ ? planner_->counts() : final_counts_;
  nlohmann::json record = {{"goals", ended_},
                           {"counts",
                            {{"routes", routes_}, {"replans", replans_}, {"blocked", blocked_},
                             {"stop_holds", counts.stop_holds}, {"scans", counts.scans},
                             {"perceived_boxes", most_boxes_}, {"worker_cycles", counts.worker_cycles},
                             {"backoffs", counts.backoffs}}}};
  if (!realtime_) return record;
  const medium::RealtimeCounts & rt = *realtime_;
  std::vector<double> delays;
  for (const medium::RealtimeEffect & e : rt.effects) delays.push_back(e.took_effect_at - e.requested_at);
  nlohmann::json delay = nullptr;
  if (!delays.empty()) {
    std::nth_element(delays.begin(), delays.begin() + delays.size() / 2, delays.end());
    delay = delays[delays.size() / 2];
  }
  record["realtime"] = {{"delivery", config_.delivery == medium::DeliveryRule::Ready ? "ready" : "assumed"},
                        {"plans_requested", rt.requests}, {"plans_finished", rt.latency_s.size()},
                        {"plans_stopped", rt.stopped}, {"plans_late", rt.misses}, {"plan_effect_delay_s", delay},
                        {"skipped_cycles", rt.skipped_cycles}, {"scan_backlog", counts.scan_backlog},
                        {"late_updates", counts.late_updates}};
  return record;
}

RunArguments parse_run_arguments(const std::vector<std::string> & args)
{
  RunArguments a;
  a.run.mode = tb::PlantMode::Realistic;
  a.planner.stall_s = kStallS;
  bool delivery = false;
  const auto value = [&](std::size_t & i) -> const std::string & {
    if (i + 1 >= args.size()) throw std::invalid_argument(args[i] + " needs a value");
    return args[++i];
  };
  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string & arg = args[i];
    if (arg == "--scenario") a.run.scenario = value(i);
    else if (arg == "--catalog") a.run.catalog = value(i);
    else if (arg == "--out") a.run.out_dir = value(i);
    else if (planner_argument(arg, [&] { return value(i); }, a.planner)) continue;
    else if (arg == "--realtime") a.run.realtime = a.planner.realtime = true;
    else if (arg == "--delivery") {
      const std::string & v = value(i);
      if (v == "assumed") a.planner.delivery = medium::DeliveryRule::AssumedDelay;
      else if (v == "ready") a.planner.delivery = medium::DeliveryRule::Ready;
      else throw std::invalid_argument("--delivery " + v + ": assumed or ready");
      delivery = true;
    }
    else if (arg == "--seed") a.run.seed = whole_number(arg, value(i));
    else if (arg == "--mode") a.run.mode = plant_mode(value(i));
    else throw std::invalid_argument("unknown argument " + arg);
  }
  if (a.run.scenario.empty()) throw std::invalid_argument("--scenario is required");
  if (a.run.out_dir.empty()) throw std::invalid_argument("--out is required");
  if (a.run.realtime && a.run.mode != tb::PlantMode::Realistic)
    throw std::invalid_argument("--realtime needs the realistic mode");
  if (delivery && !a.run.realtime) throw std::invalid_argument("--delivery needs --realtime");
  a.planner = testbed_config(a.planner);
  a.run.lidar = a.planner.perception;  // the scans are the perception's only
  return a;
}

ServeArguments parse_serve_arguments(const std::vector<std::string> & args)
{
  ServeArguments a;
  a.planner.stall_s = kStallS;
  for (std::size_t i = 0; i < args.size(); ++i) {
    const std::string & arg = args[i];
    const auto value = [&]() -> const std::string & {
      if (i + 1 >= args.size()) throw std::invalid_argument(arg + " needs a value");
      return args[++i];
    };
    if (planner_argument(arg, value, a.planner)) continue;
    if (arg == "--port") {
      const auto port = whole_number(arg, value());
      if (port > 65535) throw std::invalid_argument("--port " + std::to_string(port) + ": not a port");
      a.live.port = static_cast<int>(port);
    } else if (arg == "--any-address") a.live.any_address = true;
    else if (arg == "--catalog") a.live.catalog = value();
    else if (arg == "--mode") a.live.mode = plant_mode(value());
    else if (arg == "--log") a.live.log = value();
    else throw std::invalid_argument("unknown argument " + arg);
  }
  a.planner = testbed_config(a.planner);
  a.live.lidar = a.planner.perception;
  return a;
}
}  // namespace wholebody::testbed
