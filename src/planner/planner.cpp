#include "wholebody/planner.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>

#include "hull_footprint/polygon_ops.hpp"
#include "hull_footprint/projection.hpp"
#include "wholebody/medium/closed_loop.hpp"
#include "wholebody/medium/workers.hpp"
#include "wholebody/medium/problem.hpp"
#include "wholebody/mpc/build_controller.hpp"
#include "wholebody/mpc/payload.hpp"
#include "wholebody/mpc/references.hpp"
#include "wholebody/mpc/stop_check.hpp"
#include "wholebody/mpc/tracking_model.hpp"
#include "wholebody/paths.hpp"
#include "wholebody/perception/perception.hpp"
#include "wholebody/planner/perception_feed.hpp"
#include "wholebody/planner/perception_worker.hpp"
#include "wholebody/planner/robot_link.hpp"
#include "wholebody/planner/route_map.hpp"
#include "wholebody/planner/routing_inputs.hpp"
#include "wholebody/planner/setup.hpp"
#include "wholebody/planner/stop_check_record.hpp"
#include "wholebody/planner/worker_policy.hpp"
#include "wholebody/routing/footprint.hpp"
#include "wholebody/routing/search.hpp"

namespace wholebody
{
namespace
{
using planner::GoalAction;
using planner::GoalState;

constexpr double kRateHz = 50.0, kCycleS = 0.02;  // the MPC's rate and period
constexpr double kStallBaseM = 0.05, kStallYawRad = 0.1, kStallJointRad = 0.05;  // what counts as progress
// A route whose first direction of travel is this far from the base's heading starts with a turn in place (the
// rotate-to-heading angle of Nav2's Regulated Pure Pursuit): the medium planner's plan cannot start with a turn on the
// spot; the MPC turns in place through a stationary route's heading goal.
constexpr double kTurnFirstRad = 0.785;
// An adoption connector shorter than this is no leg of its own; the first direction of travel is taken from the
// route's first point beyond it too.
constexpr double kConnectorDirectM = 1e-3;
// How far along the tracked route its index may move in one cycle (the robot covers about 5 mm of it): 0.25 m lets the
// index catch up after a cut corner and stays within the robot's own length.
constexpr double kRouteIndexWindowM = 0.25;
// The back-off. To go round a standing worker's block the robot must be able to turn where it stands: the circle its
// footprint sweeps against the block's box. The block is drawn on the route map's grid and the search places its start
// on a cell's centre: two cells of room are "clear", less is "no room to turn".
constexpr double kBackoffClearCells = 2.0;
constexpr double kBackoffAgainM = 1.0;   // no second back-off before the robot is this far from where the last ended
constexpr double kBackoffMovedM = 0.01;  // less than this: nothing came of it
constexpr double kInf = std::numeric_limits<double>::infinity();
// A scan cannot end after the robot's clock; the allowance is for a stamp rounded on its way.
constexpr double kScanAheadS = 1.0e-3;

// The events that end a goal.
bool ends_goal(planner::GoalEventKind kind)
{
  using planner::GoalEventKind;
  return kind == GoalEventKind::Reached || kind == GoalEventKind::Failed || kind == GoalEventKind::TimedOut ||
         kind == GoalEventKind::Canceled || kind == GoalEventKind::Superseded;
}

std::string or_installed(const std::string & path, const std::string & installed)
{
  return path.empty() ? share_dir() + installed : path;
}

std::string medium_path(const PlannerConfig & c) { return or_installed(c.medium_config, "/config/medium.yaml"); }

// How often and for how long a goal whose adoption connector stays blocked is planned again. A search from the same
// pose on the same map gives the same plan and the same blocked connector, so neither a robot at rest nor one that
// keeps moving a little is re-planned without bound.
class BlockedConnectors
{
public:
  // From one place (the poses within kPlaceM and kPlaceRad of the first blocked check there): one re-plan would do
  // for a robot at rest on an unchanged map; three leave room for the held robot settling there.
  static constexpr int kPerPlace = 3;
  static constexpr double kPlaceM = 1e-3, kPlaceRad = 1e-3;
  // Of one goal, wherever the robot was: the time since its first blocked check after its last adopted route. A robot
  // that brakes while it is re-planned moves on between its checks, so a count of checks bounds no brake. The bound
  // covers the longest brake (0.46 m/s, the fastest the base was measured, at the envelope's worst-case deceleration
  // of 0.25 m/s^2: 1.84 s), then kPerPlace searches of up to 2.2 s each (the longest planning hold measured on the test
  // bed's site), about 1.5 s for the robot to settle, and 2 s spare.
  static constexpr double kBrakeS = 0.46 / 0.25, kLongestSearchS = 2.2;
  static constexpr double kPerGoalS = 12.0;
  static_assert(kPerGoalS >= kBrakeS + kPerPlace * kLongestSearchS + 1.5, "the bound must cover a brake and the re-plans");

  // The adoption check of `goal` from `pose` at `time` found the connector blocked. True: the goal is planned again
  // (counted); false: a bound is reached and the goal fails with reason().
  bool replan(std::uint64_t goal, const routing::Pose2 & pose, double time)
  {
    if (!counting_ || goal != goal_) {
      counting_ = true;
      goal_ = goal;
      place_ = pose;
      here_ = 0;
      since_ = time;
    } else if (std::hypot(pose.x - place_.x, pose.y - place_.y) > kPlaceM ||
               std::abs(routing::wrap_angle(pose.yaw - place_.yaw)) > kPlaceRad) {
      place_ = pose;  // the robot has moved: a new place, the goal's time goes on
      here_ = 0;
    }
    const bool late = time - since_ > kPerGoalS;
    if (here_ >= kPerPlace || late) return false;
    ++here_;
    return true;
  }
  std::string reason() const
  {
    const std::string blocked = "connector_blocked: the connector from the robot to the route stayed blocked ";
    if (here_ >= kPerPlace) return blocked + "over " + std::to_string(kPerPlace) + " re-plans from one place";
    std::ostringstream seconds;
    seconds << kPerGoalS;
    return blocked + "for more than " + seconds.str() + " s of re-plans of the goal";
  }
  void clear() { *this = BlockedConnectors(); }

private:
  bool counting_ = false;
  std::uint64_t goal_ = 0;
  routing::Pose2 place_;  // the robot's at the first blocked check of the place
  int here_ = 0;          // re-plans from the place
  double since_ = 0.0;    // the time of the goal's first blocked check
};
}  // namespace

mpc::MpcConfig planner_mpc_config(const PlannerConfig & c)
{
  mpc::MpcConfig m = mpc::load_mpc_config(or_installed(c.mpc_config, "/config/wholebody_mpc.yaml"));
  if (c.tracking_model == "none") {
    // the unicycle, without the online correction (it would learn a turn map onto the identity)
    if (c.turn_gain_correction.value_or(false))
      throw std::invalid_argument("PlannerConfig: tracking_model none is the unicycle: it takes no turn_gain_correction");
    m.tracking_model.clear();
    m.tracking = mpc::TrackingModel{};
    m.tracking_adaptation = false;
  } else if (!c.tracking_model.empty()) {
    m.tracking = mpc::load_tracking_model(c.tracking_model);
    m.tracking_model = c.tracking_model;
  }
  if (c.turn_gain_correction) {
    m.tracking_adaptation = *c.turn_gain_correction;
    if (*c.turn_gain_correction) m.tracking_adapt_sideslip = false;
  }
  // the MPC's limit on a medium plan's age: a plan is stamped at its request and takes effect a solve cap later, one
  // period before the next; 0.16 s spare
  const medium::MediumConfig medium = medium::load_medium_config(medium_path(c));
  m.medium_stale_s = 1.0 / medium.rate_hz + medium.solve_cap_s + 0.16;
  return m;
}

struct Planner::Impl
{
  Impl(const PlannerConfig & c, KnownMap known, Robot & r);

  // A route whose first direction of travel is more than kTurnFirstRad from the base's heading runs as two legs: a
  // turn in place onto that direction, then this drive leg.
  struct DriveLeg
  {
    std::uint64_t goal_id = 0, route_id = 0;
    mpc::Route route;
    XYYaw goal;
  };

  PlannerConfig config;
  Robot & robot;
  mpc::MpcConfig mpc_config;
  planner::Setup setup;
  std::unique_ptr<mpc::Controller> mpc;
  std::unique_ptr<medium::MediumPlanner> medium;
  mpc::PostureTargets posture;
  mpc::World world;
  planner::RoutingInputs routing;
  routing::SearchConfiguration search_config;
  routing::WorkBudget budget;
  std::unique_ptr<routing::FootprintChecker> checker;
  std::shared_ptr<routing::RoutePlanner> route_planner;
  std::unique_ptr<planner::GoalManager> goals;
  // With PlannerConfig::perception every lidar scan goes through the pipeline after the cycle's command. Its boxes and
  // tracks reach the planners' world through the feed, a latency after the scan's end (RobotLink::update_world); its
  // observed layer becomes the route planner's map (route_layer and the functions below).
  // In real time the pipeline is its thread's (perception_worker): the scans are checked here and pushed, and the
  // updates it has finished go into the feed at the start of a cycle, each with the time it was ready.
  std::unique_ptr<perception::Perception> pipeline;
  std::unique_ptr<planner::PerceptionFeed> feed;
  std::unique_ptr<planner::PerceptionWorker> perception_worker;
  double pushed_scan_end = -kInf;  // the end of the last scan pushed to the worker
  double voxel_m = 0.0;            // the perception's voxel
  long scans = 0;
  // Real time's record of the medium planner's thread, shared by the planner's executors (null in lockstep).
  std::shared_ptr<medium::RealtimeCounts> realtime_counts;
  // The route planner's map with the perceived layer. The robot stands in what it perceives beside it (a body it is
  // held next to, a voxel grown over its own hull), and a search cannot start in an occupied cell: each map leaves out
  // the layer's cells under the robot (route_map_clearing), tested with the hull grown by the route planner's padding.
  std::unique_ptr<routing::FootprintChecker> clearing_footprint;
  // the layer the map was last built from (the perception's, with the worker blocks' cells); empty before the first
  std::vector<routing::Cell> route_layer;
  std::vector<std::size_t> route_cleared;  // the layer's cells that map leaves out
  // The cells the last search's start cleared and that are kept clear while the robot is on the start part of the
  // route it gave: tracked_route's poses before tracked_start_part.
  std::vector<std::size_t> search_kept;
  std::vector<routing::Pose2> tracked_route;  // the adopted route's poses, checked again when the map changes
  std::vector<routing::Pose2> route_poses;    // the same with the connector as planned, with perception or without
  std::optional<medium::PlanOutput> last_plan;  // the current goal's
  std::size_t tracked_index = 0, tracked_start_part = 0;  // where the robot is on it; where its start part ends
  // The worker policy (the medium config's workers.policy, with perception): the workers are the perception's tracks
  // and standing detections. Every cycle it says who stands still and which standing workers block the route: the
  // medium planner keeps the walking workers' paths and the standing workers' boxes clear, and a block goes into the
  // route map (composed_route_layer). While a worker blocks the way a search without a route does not fail the goal, a
  // long way round is taken only after the wait, and a robot without the room to turn beside the block backs off first.
  std::unique_ptr<planner::WorkerPolicy> worker_policy;
  planner::BlockedReport blocked_report{0.0, 0.0};
  std::vector<planner::RouteBlock> worker_blocks;
  std::vector<routing::Cell> perception_layer;  // the perception's latest layer, without the worker blocks
  std::vector<routing::Cell> base_observed;     // the first map's observed layer: the layer before the perception's
  bool worker_layer_dirty = false;      // the blocks changed: the route map is rebuilt after the cycle
  bool worker_policy_event = false;     // the policy's "blocked" of this cycle
  bool worker_blocked_pending = false;  // "blocked" is reported after the cycle
  double blocked_remainder_m = kInf;    // what was left of the blocked route (the policy's "not much longer")
  // after a search that found nothing with a worker's block in the map: again when the map has changed, or at this time
  double worker_search_retry_at = -kInf;
  std::uint64_t worker_search_failed_revision = 0;
  std::optional<Eigen::Vector2d> backoff;          // where the back-off that runs began
  std::optional<Eigen::Vector2d> last_backoff_at;  // where the last one ended
  bool backoff_report_owed = false;     // the back-off took the place of a "blocked" report
  bool backoff_replan_pending = false;  // a route still tracked is planned again from where the back-off ended
  long backoffs = 0, worker_cycles = 0;
  std::unique_ptr<planner::RobotLink> link;
  // With PlannerConfig::stop_check every command the MPC proposes goes through the stop check (the executor's command
  // guard; a refusal holds), and every cycle the planner holds anyway is checked for the record. A refused cycle in an
  // episode that has lasted StopCheckRecord::kReplanS, held by a static box reaching into the route band (not a mover,
  // not overhead: a re-plan cannot route around those), requests one re-plan, after the cycle.
  std::unique_ptr<mpc::StopCheck> stop_check;
  planner::StopCheckRecord stop_record;  // of the goal the executor runs now, or ran last
  long stop_holds_before = 0;            // the holds of the records before it
  std::unique_ptr<medium::ClosedLoopStepper> stepper;  // after what it refers to: destroyed first

  std::unique_ptr<routing::Search> search;
  std::optional<routing::MotionCheck> adoption_check;
  routing::Pose2 adoption_start;
  std::vector<routing::Pose2> adoption_poses;
  bool adoption_direct = false;  // the connector checked as one segment
  BlockedConnectors adoption_blocked;
  std::optional<DriveLeg> drive_leg;
  std::uint64_t executing_goal_id = 0, client_request = 0;
  mpc::State progress_ref = mpc::State::Zero();  // the stall detector's
  double progress_t = 0.0;
  bool recovering = false;  // the robot's report was not finite: the executor starts anew when it is again
  std::vector<planner::GoalEvent> events;

  bool start_executor();
  routing::Pose2 pose() const
  {
    const mpc::State & x = link->state();
    return {x(0), x(1), x(2)};
  }
  // The robot's report now, and the one the robot link read after the last step (the next cycle runs on that).
  bool robot_finite() const
  {
    return std::isfinite(robot.time()) && robot.state().allFinite() && robot.executed().allFinite();
  }
  bool link_finite() const { return link->report_finite(); }
  void drain()
  {
    for (auto & e : goals->take_events()) {
      if (worker_policy) note_goal_event(e.kind);
      // real time: the plan being made for a goal that has ended is of no use
      if (config.realtime && stepper && ends_goal(e.kind)) stepper->end_medium();
      if (ends_goal(e.kind)) last_plan.reset();
      events.push_back(std::move(e));
    }
  }
  void synchronize_goals();
  void advance_search();
  void execute_cycle(bool holding);
  void hold_not_finite();
  bool stop_check_guard(double t, const mpc::State & x, const mpc::CycleOutput & out);
  void stop_check_hold(double t, const mpc::State & x);
  void take_scans();
  void take_updates();
  void note_goal_event(planner::GoalEventKind kind);
  void plan_for_workers(double t);
  std::vector<routing::Cell> composed_route_layer() const;
  bool worker_keeps_goal();
  double worker_turn_room() const;
  bool start_backoff();
  void end_backoff();
  void after_worker_cycle();
  void follow_route_map(bool tracking);
  std::vector<std::size_t> search_start_band() const;
  std::vector<std::size_t> observed(const std::vector<std::size_t> & cells) const;
  std::vector<std::size_t> route_map_clearing() const;
  void rebuild_route_map(std::vector<std::size_t> cleared);
  void prepare_route_planner();
  void apply_route_layer(std::vector<routing::Cell> cells);
  void end_route_start_part();
  bool tracked_route_blocked() const;
  void invalidate_tracked_route();
};

Planner::Impl::Impl(const PlannerConfig & c, KnownMap known, Robot & r)
: config(c),
  robot(r),
  mpc_config(planner_mpc_config(c)),
  setup(medium::load_medium_config(medium_path(c)),
        or_installed(c.robot_dir, "/robot"), or_installed(c.envelope, "/config/operating_envelope.yaml"))
{
  if (config.medium) {
    // the MPC indexes the medium planner's plan by time exactly when the plan carries time samples
    const bool timed = setup.config().sample_dt > 0.0;
    if ((mpc_config.medium_speed_index == mpc::MediumSpeedIndex::Trajectory) != timed)
      throw std::invalid_argument(
        "Planner: the MPC's medium_speed_index trajectory and the medium config's sample_dt > 0 go together");
  }
  mpc = mpc::build_controller(mpc_config, setup.limits(), setup.urdf(), setup.payload(), kRateHz, false);
  if (config.realtime && config.medium && config.iteration_budget <= 0)
    throw std::invalid_argument("Planner: real time needs iteration_budget > 0 (a plan's assumed delay is the medium "
                                "config's solve cap then)");
  medium = std::make_unique<medium::MediumPlanner>(setup.planner());
  medium->set_iteration_budget(config.iteration_budget);
  // lockstep: the budget alone ends a plan. In real time the solve cap stays: a plan that is not done by then is cut.
  if (config.iteration_budget > 0 && !config.realtime) medium->set_solve_cap_s(10.0);
  if (config.realtime) realtime_counts = std::make_shared<medium::RealtimeCounts>();
  posture = mpc::posture_targets(setup.payload(), mpc_config.comfort_pose, mpc_config.posture_mode,
                                 mpc_config.tight_poses);
  world.set_static(known.boxes);
  if (config.stop_check)
    stop_check = std::make_unique<mpc::StopCheck>(
      mpc->collision(), mpc::stop_check_config(mpc_config, setup.limits(), kCycleS, setup.limits().command_delay_s));

  routing = planner::load_routing_inputs(or_installed(config.routing_config, "/config/routing.yaml"), setup.urdf(),
                                         setup.payload(), known);
  checker = std::make_unique<routing::FootprintChecker>(routing.grid, routing.footprint);
  budget = config.search_budget;
  search_config.lattice = routing.lattice;
  search_config.costmap = routing.costmap;
  routing::smac::Footprint costmap_footprint;
  for (const auto & p : routing.costmap_footprint) costmap_footprint.push_back({p.x, p.y});
  route_planner = std::make_shared<routing::RoutePlanner>(routing.grid, costmap_footprint, routing.footprint,
                                                          search_config);
  goals = std::make_unique<planner::GoalManager>(
    planner::GoalManagerLimits{},
    [this](const routing::Pose2 & target, const planner::GoalEnvironment &) -> std::optional<std::string> {
      if (!checker->pose_clear(target)) return "destination footprint is occupied, unknown, or outside the map";
      return std::nullopt;
    },
    planner::GoalEnvironment{routing.grid->revision(), 1, 1});
  if (config.perception) {
    // the robot's own primitives and kinematics for the self filter, the known boxes for the map subtraction, the
    // route planner's grid for the route layer
    const perception::PerceptionConfig pc;
    std::array<std::string, 6> joints;
    for (int i = 0; i < 6; ++i) joints[i] = mpc::kArmJoints[i];
    auto kinematics = std::make_shared<const hull_footprint::FootprintProjector>(setup.urdf(),
                                                                                 mpc::payload_from_json(setup.payload()));
    pipeline = std::make_unique<perception::Perception>(
      pc, perception::SelfFilter(setup.primitives(), std::move(kinematics), joints, pc.self_tolerance_m),
      perception::MapSubtraction(known.boxes, pc.map_tolerance_m), routing.grid);
    voxel_m = pipeline->layer().voxel_m();
    feed = std::make_unique<planner::PerceptionFeed>(
      pc.latency_s, config.realtime ? config.delivery : medium::DeliveryRule::AssumedDelay);
    if (config.realtime)
      perception_worker = std::make_unique<planner::PerceptionWorker>(std::move(pipeline),
                                                                      [&robot = robot] { return robot.now(); });
    // The clearing footprint: the hull grown by the larger of the route planner's footprint padding (the search tests
    // the padded footprint) and a diagonal of the validation's sampling step.
    const double grown = std::max(routing.costmap.footprint_padding, std::sqrt(2.0) * search_config.max_point_step_m);
    hull_footprint::Polygon hull;
    for (const auto & p : routing.footprint) hull.push_back({p.x, p.y});
    routing::Polygon polygon;
    for (const auto & p : hull_footprint::offset_outward(hull_footprint::convex_hull(hull), grown))
      polygon.push_back({p[0], p[1]});
    clearing_footprint = std::make_unique<routing::FootprintChecker>(routing.grid, std::move(polygon));
    base_observed = routing.grid->observed();
    const medium::WorkerConfig & workers = setup.config().workers;
    if (workers.policy) {
      worker_policy = std::make_unique<planner::WorkerPolicy>(workers);
      blocked_report = planner::BlockedReport(workers.wait_s, workers.still_s);
    }
  }
  if (!start_executor()) throw std::invalid_argument("Planner: the robot's state is not finite");
}

// The robot link and an executor holding the robot where it is (a stationary route); goals re-arm it. False: the
// link's report is not finite (no executor).
bool Planner::Impl::start_executor()
{
  stepper.reset();
  link = std::make_unique<planner::RobotLink>(robot, setup.limits(), mpc_config, setup.primitives(), feed.get(),
                                              config.realtime);
  if (!link_finite()) return false;
  medium::ClosedLoopOptions options;
  options.timeout_s = config.goal_timeout_s;
  options.medium = config.medium;
  options.start_time_s = robot.time();
  if (config.iteration_budget > 0 || config.realtime) options.fixed_latency_s = setup.config().solve_cap_s;
  options.on_plan = [this](double, const mpc::State &, const medium::PlanOutput & plan) { last_plan = plan; };
  if (config.realtime)  // the medium planner on its own thread; a plan is ready at the robot's clock then
    options.realtime = medium::MediumRealtime{config.delivery, [&robot = robot] { return robot.now(); }, realtime_counts};
  if (stop_check) {
    options.command_guard = [this](double t, const mpc::State & at, const mpc::CycleOutput & out) {
      return stop_check_guard(t, at, out);
    };
    options.hold_observer = [this](double t, const mpc::State & at) { stop_check_hold(t, at); };
  }
  const mpc::State & x = link->state();
  stepper = std::make_unique<medium::ClosedLoopStepper>(*mpc, *medium, mpc_config, posture,
                                                        mpc::Route::stationary(x.head<2>(), x(2)),
                                                        XYYaw{x(0), x(1), x(2)}, *link, world, setup.primitives(),
                                                        options);
  executing_goal_id = 0;
  stop_holds_before += stop_record.holds;
  stop_record = planner::StopCheckRecord{};  // with the executor's counts
  drive_leg.reset();
  return true;
}

void Planner::Impl::synchronize_goals()
{
  planner::GoalAdvance boundary;
  do {
    boundary = goals->advance(robot.time());
    drain();
  } while (!boundary.complete);  // the goal journal is drained before the robot moves
  const auto token = goals->pending_search();
  if (search && (!token || search->result().revisions != *token)) {
    search->cancel();
    search.reset();
    adoption_check.reset();
    adoption_poses.clear();
  }
}

void Planner::Impl::advance_search()
{
  auto token = goals->pending_search();
  if (!token) return;
  // after a search that found nothing with a worker's block in the map: again when the map has changed, or after the
  // wait
  if (!search && worker_policy && robot.time() < worker_search_retry_at - 1e-9 &&
      routing.grid->revision() == worker_search_failed_revision)
    return;
  if (!search && backoff) return;  // the search starts where the back-off ends
  if (!search) {
    // a layer has arrived (the perception's, or a worker's block): a map for where the robot stands now
    if (!route_layer.empty()) {
      prepare_route_planner();
      token = goals->pending_search();  // the map's revision may have moved on
      if (!token) return;
    }
    search = std::make_unique<routing::Search>(route_planner,
                                               routing::SearchRequest{pose(), goals->current()->submission.target, *token});
  }
  const auto & result = search->advance(budget, {}, token);
  if (result.status == routing::SearchStatus::Pending) return;
  if (!goals->matches(result.revisions)) {
    search.reset();
    adoption_check.reset();
    return;
  }
  if (result.status != routing::SearchStatus::Found) {
    if (worker_keeps_goal()) return;
    goals->fail_search(*token, std::string(routing::to_string(result.status)) + ": " + result.reason);
    drain();
    search.reset();
    return;
  }

  // While a standing worker blocks the way, a route that is not much longer than what was left is taken at once (it
  // passes beside); a long way round only after the wait. Until then the result is kept and asked again each cycle; a
  // change of the blocks rebuilds the map and drops it.
  if (worker_policy && worker_policy->blocked() &&
      !worker_policy->may_adopt(result.length_m, blocked_remainder_m, robot.time()))
    return;

  // The held robot can still settle while a search spans cycles: the short connector from where it is now to the
  // plan's start is checked before the result is adopted (the plan itself was checked by the search).
  const auto current = pose();
  auto same_pose = [](const routing::Pose2 & a, const routing::Pose2 & b) {
    return std::hypot(a.x - b.x, a.y - b.y) <= 1e-9 && std::abs(routing::wrap_angle(a.yaw - b.yaw)) <= 1e-9;
  };
  if (!adoption_check || !same_pose(current, adoption_start)) {
    adoption_check.reset();
    adoption_poses.clear();
    const auto & from = result.poses.front();
    const double separation = std::hypot(current.x - from.x, current.y - from.y);
    if (separation > search_config.connector_radius_cells * routing.grid->resolution() + 1e-9) {
      goals->request_replan();
      drain();
      search.reset();
      return;
    }
    adoption_start = current;
    adoption_poses.push_back(current);
    if (separation > 1e-12) {
      const double heading = std::atan2(from.y - current.y, from.x - current.x);
      adoption_poses.push_back({current.x, current.y, heading});
      adoption_poses.push_back({from.x, from.y, heading});
    }
    adoption_poses.insert(adoption_poses.end(), result.poses.begin(), result.poses.end());
    std::vector<routing::Pose2> prefix(adoption_poses.begin(),
                                       adoption_poses.begin() + (separation > 1e-12 ? 4 : 2));
    // A held robot is within rounding of the search's start (the plan's poses come from 32-bit map coordinates, about
    // 1e-6 m off), and the connector's turn towards a point that close has an arbitrary heading: its sweep can be up
    // to half a turn in place, which an obstacle within the base's circumscribed radius blocks. A connector below
    // kConnectorDirectM is therefore checked as it is driven: from the robot's pose straight to the plan's first one.
    // The adopted poses keep the connector.
    adoption_direct = separation > 1e-12 && separation <= kConnectorDirectM;
    if (adoption_direct) prefix = {current, from};
    adoption_check.emplace(checker->motion(std::move(prefix), search_config.max_point_step_m));
  }
  auto cell_budget = budget.cell_tests;
  const auto checked = adoption_check->advance(cell_budget);
  if (checked == routing::CheckStatus::Pending) return;
  if (checked != routing::CheckStatus::Clear) {
    // A blocked connector is planned again within BlockedConnectors' bounds, else the goal fails.
    const auto applied = [](const planner::GoalAcknowledgement & acknowledgement, const char * what) {
      if (acknowledgement.action != GoalAction::Applied)
        throw std::logic_error(std::string("Planner: ") + what + " after a blocked connector was not applied: " +
                               acknowledgement.reason);
    };
    if (adoption_blocked.replan(token->goal, adoption_start, robot.time())) {
      applied(goals->request_replan(), "the re-plan");
    } else if (worker_keeps_goal()) {
      adoption_blocked.clear();
      return;
    } else {
      applied(goals->fail_search(*token, adoption_blocked.reason()), "the failure");
      adoption_blocked.clear();
    }
    drain();
    search.reset();
    adoption_check.reset();
    return;
  }
  std::vector<Eigen::Vector2d> points;
  for (const auto & p : adoption_poses)
    if (points.empty() || (points.back() - Eigen::Vector2d(p.x, p.y)).norm() > 1e-12) points.emplace_back(p.x, p.y);
  const auto target = goals->current()->submission.target;
  const auto route = points.size() == 1 ? mpc::Route::stationary(points.front(), target.yaw) : mpc::Route(points);
  const auto acknowledgement = goals->accept_route(*token);
  if (acknowledgement.action != GoalAction::Applied) return;
  adoption_blocked.clear();
  if (worker_policy) {
    worker_policy->route_found();
    backoff_report_owed = false;  // a route was found: nothing to report
    worker_search_retry_at = -kInf;
  }
  route_poses = adoption_poses;
  if (feed) {
    tracked_route = adoption_poses;
    // as it was checked here: without the connector's turn towards a point within rounding (see above)
    if (adoption_direct) tracked_route.erase(tracked_route.begin() + 1, tracked_route.begin() + 3);
    tracked_index = 0;
    // how far this route runs through the cells its search cleared (none where nothing of the start's band was
    // occupied)
    tracked_start_part = planner::route_start_part(*routing.grid, *checker, tracked_route, search_kept,
                                                   search_config.max_point_step_m);
  }
  const auto & accepted = *goals->current();
  bool new_goal = executing_goal_id != token->goal;
  drive_leg.reset();
  // the first direction of travel against the base's heading: a large difference turns in place first
  std::optional<double> heading;
  for (std::size_t i = 1; i < points.size() && !heading; ++i)
    if ((points[i] - points.front()).norm() > kConnectorDirectM)
      heading = std::atan2(points[i].y() - points.front().y(), points[i].x() - points.front().x());
  if (heading && std::abs(std::remainder(*heading - current.yaw, 2.0 * M_PI)) > kTurnFirstRad) {
    drive_leg = DriveLeg{token->goal, accepted.route_id, route, {target.x, target.y, target.yaw}};
    // the turn leg: a new goal re-arms the executor; a re-plan of the same goal updates the running goal's route; the
    // drive leg follows on the same goal (execute_cycle)
    if (!new_goal && stepper->done()) new_goal = true;
    stepper->adopt_route(mpc::Route::stationary(points.front(), *heading),
                         {points.front().x(), points.front().y(), *heading}, accepted.route_id, new_goal,
                         accepted.deadline);
  } else {
    stepper->adopt_route(route, {target.x, target.y, target.yaw}, accepted.route_id, new_goal, accepted.deadline);
  }
  if (new_goal) {
    executing_goal_id = token->goal;
    stop_holds_before += stop_record.holds;
    stop_record = planner::StopCheckRecord{};
  }
  // the stall window starts with each adopted route (the robot was held while the route was planned)
  progress_ref = link->state();
  progress_t = robot.time();
  drain();
  search.reset();
  adoption_check.reset();
  adoption_poses.clear();
}

void Planner::Impl::execute_cycle(bool holding)
{
  if (worker_policy) plan_for_workers(robot.time());  // tracking and holding alike
  // while a back-off runs, its step in place of the hold's or the MPC's
  const medium::WorkerConfig & workers = setup.config().workers;
  bool stepped = backoff ? stepper->step_backing_off(workers.backoff_speed_mps, workers.backoff_swing_radps,
                                                     workers.backoff_swing_rad)
                         : holding ? stepper->step_holding() : stepper->step();
  bool tracked = stepped && !holding;
  if (!stepped && !holding) {
    // The executor ended its goal or the goal's turn leg this cycle without moving the robot: the outcome goes to the
    // goal manager, and the cycle still sends one command (the drive leg's first, or the executor's hold, which brakes
    // from the last command): no cycle goes without one.
    if (stepper->done() && goals->active()) {
      if (stepper->result().reached && drive_leg && drive_leg->goal_id == executing_goal_id) {
        // the turn leg is done: the same goal drives on (its result and deadline continue)
        const DriveLeg leg = std::move(*drive_leg);
        drive_leg.reset();
        stepper->continue_with(leg.route, leg.goal, leg.route_id);
        progress_ref = link->state();
        progress_t = robot.time();
        tracked = stepped = stepper->step();
      } else {
        if (stepper->result().reached) goals->note_reached(executing_goal_id);
        else goals->note_failed(executing_goal_id, stepper->timed_out() ? "timeout" : stepper->result().end_status);
        drain();
      }
    }
    if (!stepped) stepper->step_holding();
  }
  if (tracked && config.stall_s > 0.0) {  // progress: base or joints
    const mpc::State & x = link->state();
    const bool moved = (x.head<2>() - progress_ref.head<2>()).norm() > kStallBaseM ||
                       std::abs(std::remainder(x(2) - progress_ref(2), 2.0 * M_PI)) > kStallYawRad ||
                       (x.tail<6>() - progress_ref.tail<6>()).cwiseAbs().maxCoeff() > kStallJointRad;
    // waiting for a worker is not a stall: the goal lives on to its deadline
    const bool waiting = worker_policy && (stepper->last_worker_hold() || worker_policy->blocked());
    if (moved || waiting) {
      progress_ref = x;
      progress_t = robot.time();
    } else if (robot.time() - progress_t >= config.stall_s) {
      goals->note_failed(executing_goal_id, "stalled");
      drain();
    }
  }
}

// One proposed command through the stop check. False holds (ClosedLoopOptions::command_guard).
bool Planner::Impl::stop_check_guard(double t, const mpc::State & x, const mpc::CycleOutput & out)
{
  mpc::StopCheckResult r;
  try {
    // the command is swept through the map the MPC planned it with (its online correction's); the planner's holds
    // after it through the same (an executed start round-trips through any map)
    stop_check->set_tracking(out.tracking_model);
    r = stop_check->check(x, out.command, link->executed(), stepper->world(), t);
  } catch (const std::exception &) {  // the executor would hold it too; here it is counted
    ++stop_record.errors;
    r.ok = false;
  }
  stop_record.note(t, r, !r.ok);
  // requested after the cycle (Planner::step), not inside the executor's
  if (!r.ok) stop_record.replan(t, planner::blocks_the_route_band(stepper->world(), r.obstacle));
  return r.ok;
}

// A cycle the planner holds proposes no command, so nothing reaches the guard; its hold is checked for the record (an
// intrusion, or no stopping room), with no effect on the robot.
void Planner::Impl::stop_check_hold(double t, const mpc::State & x)
{
  try {
    stop_record.note(t, stop_check->hold(x, link->executed(), stepper->world(), t), false);
  } catch (const std::exception &) {
    ++stop_record.errors;
  }
}

// A goal that starts or ends: the wait starts anew, and the old goal's blocks, its wait and its back-off end with it
// (the next cycle's policy update, with no route to judge, takes the blocks out of the route map).
void Planner::Impl::note_goal_event(planner::GoalEventKind kind)
{
  using Kind = planner::GoalEventKind;
  if (kind != Kind::Accepted && kind != Kind::Reached && kind != Kind::Failed && kind != Kind::TimedOut &&
      kind != Kind::Superseded && kind != Kind::Canceled)
    return;
  if (backoff) end_backoff();  // counted, if it moved the robot
  worker_policy->new_goal();
  blocked_report.reset();
  worker_blocked_pending = worker_policy_event = false;
  last_backoff_at.reset();
  backoff_report_owed = backoff_replan_pending = false;
  blocked_remainder_m = kInf;
  worker_search_retry_at = -kInf;
}

// Every cycle, before the step: who the workers are and which of them stand still (the policy), then what the medium
// planner keeps clear for them: a walking worker's strips and box, a standing worker's box, the slow zones. The MPC
// and the stop check keep the executor's own world. Every cycle, not only before a medium plan: the executor's hold (a
// worker's strip over the robot, a worker stopped in front of it) reads these boxes each cycle. The world is the
// executor's as of the cycle before (the perception's update is applied inside the step).
void Planner::Impl::plan_for_workers(double t)
{
  const medium::MediumConfig & mc = setup.config();
  planner::PolicyInput in;
  in.t = t;
  in.workers = medium::workers_of(stepper->world(), t);
  // the route the robot is on: the drive leg's while it turns onto it; the last one tracked while a new one is planned
  const mpc::Route & route = drive_leg ? drive_leg->route : stepper->route();
  // only the route of the goal the executor runs: a goal that has ended, or a new one that has no route yet, has no
  // way a worker could stand in
  const auto & goal = goals->current();
  const bool own_route = goal && goal->search_token.goal == executing_goal_id &&
                         (goal->state == GoalState::Planning || goal->state == GoalState::Tracking);
  const Eigen::Vector2d here = link->state().head<2>();
  if (own_route && !route.is_stationary()) {  // the route ahead of the robot, to the policy's reach and a little beyond
    const double s0 = route.project_range(here, 0.0, route.length()).s;
    const double s1 = std::min(route.length(), s0 + mc.workers.reach_m + 1.0);
    for (double at = s0; at < s1; at += 0.25) in.route_ahead.push_back(route.at(at));
    in.route_ahead.push_back(route.at(s1));
  }
  const planner::PolicyOutput out = worker_policy->update(in);
  medium::WorkerPlanInputs inputs;
  inputs.grown_m = std::max(0.0, mc.workers.clearance_m - mc.arm_margin_m);
  inputs.reserved = medium::reservations(in.workers, out.still, mc.workers, mc.arm_margin_m);
  inputs.slow = medium::slow_zones(in.workers, out.still, mc.workers);
  stepper->set_worker_inputs(std::move(inputs));
  worker_cycles += !in.workers.empty();
  if (out.blocks_changed) {  // into the route map, after this cycle
    worker_blocks = out.blocks;
    worker_layer_dirty = true;
  }
  worker_policy_event = out.blocked_event;
  // (PolicyOutput::resume is not followed: on the long way the robot has turned away from the worker, and what the
  // lidar then sees of it is no evidence that it left. The long way is kept.)
  // What is left of the blocked route from where the robot is; the robot holds while the way is blocked, so this
  // stands still. Infinite without such a route: whatever is found is taken.
  if (own_route && worker_policy->blocked() && !route.is_stationary())
    blocked_remainder_m = std::max(0.0, route.length() - route.project_range(here, 0.0, route.length()).s);
}

// The route map's observed layer: the perception's latest (the map's own before the first) with the cells under every
// worker block Occupied.
std::vector<routing::Cell> Planner::Impl::composed_route_layer() const
{
  std::vector<routing::Cell> cells = perception_layer.empty() ? base_observed : perception_layer;
  const routing::GridSnapshot & grid = *routing.grid;
  const double res = grid.resolution();
  const routing::Point2 origin = grid.origin();
  const auto cell = [&](double v, double from, int last) {
    return std::clamp(static_cast<int>(std::floor((v - from) / res)), 0, last);
  };
  for (const planner::RouteBlock & block : worker_blocks) {
    if (!block.center.allFinite() || !block.half.allFinite()) continue;
    if (block.center.x() + block.half.x() < origin.x || block.center.y() + block.half.y() < origin.y ||
        block.center.x() - block.half.x() >= origin.x + grid.width() * res ||
        block.center.y() - block.half.y() >= origin.y + grid.height() * res)
      continue;  // off the map
    const int x0 = cell(block.center.x() - block.half.x(), origin.x, grid.width() - 1);
    const int x1 = cell(block.center.x() + block.half.x(), origin.x, grid.width() - 1);
    const int y0 = cell(block.center.y() - block.half.y(), origin.y, grid.height() - 1);
    const int y1 = cell(block.center.y() + block.half.y(), origin.y, grid.height() - 1);
    for (int y = y0; y <= y1; ++y)
      for (int x = x0; x <= x1; ++x)
        cells[static_cast<std::size_t>(y) * static_cast<std::size_t>(grid.width()) + static_cast<std::size_t>(x)] =
          routing::Cell::Occupied;
  }
  return cells;
}

// While a standing worker blocks the robot's way, a search that ends without a route does not fail the goal. The
// policy is told (it reports "blocked" at the wait's end), and the search starts again when the map changes or after
// wait_s. The goal ends by its own deadline, or goes on when the worker leaves. Only while a worker blocks the way of
// the route the robot is on: not for a block it has passed, which stays in the map, nor for a goal that never had a
// way. When the worker leaves, the block is lifted at once and the body's perceived cells a little later: a search
// that ends without a route in between fails the goal.
bool Planner::Impl::worker_keeps_goal()
{
  if (!worker_policy || !worker_policy->blocked()) return false;
  worker_policy->no_route(robot.time());
  worker_search_retry_at = robot.time() + setup.config().workers.wait_s;
  worker_search_failed_revision = routing.grid->revision();
  if (backoff_report_owed) {  // backed off, and still no route: "blocked" after all
    backoff_report_owed = false;
    worker_blocked_pending = true;
  }
  search.reset();
  adoption_check.reset();
  return true;
}

// The least room to turn on the spot beside a worker's block (planner::turn_room), over the route planner's two
// footprints. +infinity without a block.
double Planner::Impl::worker_turn_room() const
{
  double room = kInf;
  const Eigen::Vector2d at = link->state().head<2>();
  for (const auto * polygon : {&routing.footprint, &routing.costmap_footprint}) {
    std::vector<Eigen::Vector2d> footprint;
    for (const auto & p : *polygon) footprint.emplace_back(p.x, p.y);
    for (const planner::RouteBlock & block : worker_blocks)
      room = std::min(room, planner::turn_room(footprint, at, block.center, block.half));
  }
  return room;
}

// A robot inside a standing worker's block, without the room to turn, backs straight off before the route is searched
// again. False: no back-off (off, one runs, no goal, too near the last one, or there is room).
bool Planner::Impl::start_backoff()
{
  const medium::WorkerConfig & w = setup.config().workers;
  if (backoff || !(w.backoff_m > 0.0)) return false;
  const auto & goal = goals->current();
  if (!goal || (goal->state != GoalState::Planning && goal->state != GoalState::Tracking)) return false;
  const Eigen::Vector2d at = link->state().head<2>();
  if (last_backoff_at && (at - *last_backoff_at).norm() < kBackoffAgainM) return false;
  if (worker_turn_room() >= kBackoffClearCells * routing.grid->resolution()) return false;
  backoff = at;
  search.reset();  // a search from where the robot stands is of no use: it starts again where the back-off ends
  adoption_check.reset();
  return true;
}

void Planner::Impl::end_backoff()
{
  const Eigen::Vector2d at = link->state().head<2>();
  const double travelled = (at - *backoff).norm();
  backoff.reset();
  last_backoff_at = at;
  worker_search_retry_at = -kInf;  // the route is searched again at once
  if (!(travelled >= kBackoffMovedM)) {  // refused before it moved (or not known): the report it took the place of
    backoff_report_owed = false;
    worker_blocked_pending = true;
    return;
  }
  ++backoffs;
  backoff_replan_pending = true;
}

// After the cycle's step: a back-off ends refused, clear of the blocks, or at its cap; and a hold for a worker that
// lasts wait_s is reported "blocked" like a search without a route (a worker stopped in front of the robot with a
// route still tracked: the search has nothing to say). One report per wait.
void Planner::Impl::after_worker_cycle()
{
  if (backoff) {
    const double travelled = (link->state().head<2>() - *backoff).norm();
    if (!stepper->backing_off()) end_backoff();
    else if (worker_turn_room() >= kBackoffClearCells * routing.grid->resolution()) end_backoff();
    else if (travelled >= setup.config().workers.backoff_m - 1e-9) end_backoff();
  }
  const bool held = stepper->last_worker_hold();
  if (blocked_report.update(robot.time(), held, held || worker_policy->blocked(), worker_policy_event)) {
    // a robot inside a worker's block backs off in place of the report; the report follows if no route is found
    if (start_backoff()) backoff_report_owed = true;
    else worker_blocked_pending = true;
  }
  worker_policy_event = false;
}

// The scans the robot finished since the last cycle go through the pipeline; each update waits in the feed for its
// latency. They are taken with perception off too, so that a robot that queues them does not pile them up. A scan that
// is not valid (routing::validate, or one that does not end after the last) is dropped: the planners keep what was
// perceived. So is a scan that ends after the robot's clock: the perception takes scans in the order of their ends,
// and one stamped far ahead would have it refuse every scan after it. Any other error of the perception is not caught.
// In real time the scans go to the perception's thread, which stops for good at a scan it refuses: what the
// perception would refuse is checked here first.
void Planner::Impl::take_scans()
{
  auto taken = robot.take_scans();
  if (!feed) return;
  for (routing::LidarObservation & scan : taken) {
    if (!(scan.t_end <= robot.time() + kScanAheadS)) continue;
    try {
      if (perception_worker) {
        perception::Perception::check(scan);
        if (!(scan.t_end > pushed_scan_end)) continue;
        pushed_scan_end = scan.t_end;
        perception_worker->push(std::move(scan));
      } else {
        feed->push(pipeline->update(scan));
      }
      ++scans;
    } catch (const std::invalid_argument &) {
    }
  }
}

// Real time, before a cycle: the updates the perception's thread has finished wait in the feed from the time they
// were ready. An error of the perception (none is expected after take_scans' checks) ended it: it is thrown here, at
// every cycle from then on, before the cycle commands the robot.
void Planner::Impl::take_updates()
{
  for (planner::PerceptionResult & result : perception_worker->take())
    feed->push(std::move(result.update), result.completed_at);
}

// After the cycle: where the robot is on its route, and the new layer (the perception's, if one took effect this
// cycle, with the worker blocks as they are now), if either changed, into the route planner's map. `tracking`: the goal
// tracked a route when the cycle began.
void Planner::Impl::follow_route_map(bool tracking)
{
  if (!feed) return;
  // followed cycle by cycle, so that the index moves on in small steps and never jumps to another pass of the route
  const std::size_t before = tracked_index;
  if (tracking && tracked_route.size() > 1)
    tracked_index = planner::route_index_ahead(tracked_route, tracked_index, pose(), kRouteIndexWindowM);
  // the cycle the robot passes its route's start part, the search's cells count again (a layer that arrives in the
  // same cycle builds the map without them already)
  const bool part_ended = before < tracked_start_part && tracked_index >= tracked_start_part;
  if (!worker_policy) {  // the perception's layer as it is
    if (auto cells = feed->take_route()) apply_route_layer(std::move(*cells));
  } else {  // with the worker blocks' cells; applied when either changed
    bool changed = false;
    if (auto cells = feed->take_route()) {
      perception_layer = std::move(*cells);
      changed = true;
    }
    if (worker_layer_dirty) {
      worker_layer_dirty = false;
      changed = true;
    }
    if (changed) apply_route_layer(composed_route_layer());
  }
  // (not when the layer has invalidated the route or made the goal plan again)
  const auto & goal = goals->current();
  if (part_ended && tracked_start_part > 0 && goal && goal->state == GoalState::Tracking) end_route_start_part();
}

// The cells a search that starts at the robot's pose now tests there. Smac does not start at the robot's yaw: its
// search starts from the lattice's nearest heading, the plan's first pose has that heading and the adoption connector
// turns the robot onto it; Smac tests it at its collision checker's heading, with the footprint at the cell's centre.
// So the cells are those the clearing footprint sweeps in that turn in place (planner::search_start_cells).
std::vector<std::size_t> Planner::Impl::search_start_band() const
{
  const auto here = pose();
  // the centre of the robot's cell as Smac's collision checker takes it (mapToWorld of the truncated map coordinates)
  const routing::smac::Costmap & map = route_planner->costmap->costmap;
  routing::Point2 centre{here.x, here.y};
  float mx = 0.0f, my = 0.0f;
  if (map.worldToMapContinuous(here.x, here.y, mx, my))
    map.mapToWorld(static_cast<unsigned int>(mx), static_cast<unsigned int>(my), centre.x, centre.y);
  return planner::search_start_cells(*routing.grid, *clearing_footprint, route_planner->smac->metadata(), here, centre,
                                     search_config.max_point_step_m);
}

// Those of `cells` (ascending) that the layer has Occupied: what a route map leaves out. The layer holds the worker
// blocks' cells too, so a block's cells under the robot are left out like a perceived body's: a robot inside a block
// can still plan, and whether it has the room to turn there is the back-off's question (worker_turn_room).
std::vector<std::size_t> Planner::Impl::observed(const std::vector<std::size_t> & cells) const
{
  std::vector<std::size_t> under;
  for (const std::size_t index : cells)
    if (route_layer[index] == routing::Cell::Occupied) under.push_back(index);
  return under;
}

// What a route map built now leaves out of the layer (the Occupied ones of these cells: observed()).
// - For a robot on its way: its own footprint at its yaw. The turn onto a search's headings is cleared for a search's
//   start only; between lattice headings on any curve, the robot never makes that turn.
// - A tracked route still on its start part keeps the cells its own search cleared, wherever the robot is on that
//   part. The route begins with the turn and runs through those cells: a layer that counted them again would block it,
//   and the search that followed would clear them and plan the same kind of route, a re-plan with every layer. The
//   part ends at the first motion of the route that is clear of those cells; from there they count again
//   (end_route_start_part). The cells kept are those of the band that were Occupied then and a ring of the band around
//   them (planner::kept_search_cells): a cell of the band confirmed since, beyond the ring, is in the map.
// - While the goal is planned: what the search that starts on the map will clear (prepare_route_planner), so that the
//   search finds its cells cleared and builds no second map for a robot at rest.
std::vector<std::size_t> Planner::Impl::route_map_clearing() const
{
  const auto & goal = goals->current();
  if (goal && goal->state == GoalState::Planning) return search_start_band();
  auto own = planner::footprint_cells(*routing.grid, *clearing_footprint, pose());
  if (goal && goal->state == GoalState::Tracking && tracked_index < tracked_start_part) {
    std::vector<std::size_t> both;
    std::set_union(own.begin(), own.end(), search_kept.begin(), search_kept.end(), std::back_inserter(both));
    return both;
  }
  return own;
}

// The route map of the perception's layer without the cells in `cleared`. Nothing reads a grid's inflation costs on the
// route path (Smac inflates its own costmap from the occupancy, the checkers test the occupancy), so the rebuilt grid
// carries none: the distance transform is most of a grid's cost.
void Planner::Impl::rebuild_route_map(std::vector<std::size_t> cleared)
{
  const routing::GridSnapshot & old = *routing.grid;
  auto cells = route_layer;
  for (const std::size_t index : cleared) cells[index] = routing::Cell::Free;
  route_cleared = std::move(cleared);
  auto grid = std::make_shared<const routing::GridSnapshot>(old.width(), old.height(), old.resolution(), old.origin(),
                                                            old.known(), std::move(cells),
                                                            routing::InflationParameters{0.0, 0.0}, old.revision() + 1);
  routing.grid = grid;
  checker = std::make_unique<routing::FootprintChecker>(grid, routing.footprint);
  search.reset();  // a search in flight starts again on the new map (its token goes stale with the environment)
  adoption_check.reset();
  adoption_poses.clear();
}

// Before a search starts on a route map with a perceived layer. The robot may have moved since the map was built (a
// layer arrives while it drives, or brakes for the re-plan): the cells it has left count again and the ones the
// search's start tests now do not. The cells cleared are kept for the route this search gives (route_map_clearing);
// the ring around the Occupied ones is the perception's voxel in map cells.
void Planner::Impl::prepare_route_planner()
{
  const auto band = search_start_band();
  auto under = observed(band);
  const int ring = planner::voxel_ring_cells(voxel_m, routing.grid->resolution());
  search_kept = planner::kept_search_cells(band, under, routing.grid->width(), ring);
  tracked_start_part = 0;
  if (under != route_cleared) {
    rebuild_route_map(std::move(under));
    goals->update_environment({routing.grid->revision(), 1, 1}, false);
    drain();
  }
  // The Smac planner (its costmap with the inflation, the validation grid) is built for a search only: the layers that
  // arrive while a route is tracked swap the grid and the checker and leave the planner behind.
  if (route_planner->grid != routing.grid) {
    routing::smac::Footprint costmap_footprint;
    for (const auto & p : routing.costmap_footprint) costmap_footprint.push_back({p.x, p.y});
    route_planner = std::make_shared<routing::RoutePlanner>(routing.grid, costmap_footprint, routing.footprint,
                                                            search_config);
  }
}

// The route planner's map takes the layer (the perception's, with the worker blocks' cells). A route being tracked that
// the new map blocks is planned again
// (the robot holds meanwhile, as for any re-plan); one that stays clear is kept.
void Planner::Impl::apply_route_layer(std::vector<routing::Cell> cells)
{
  if (route_layer.empty() ? cells == routing.grid->observed() : cells == route_layer) return;
  route_layer = std::move(cells);
  rebuild_route_map(observed(route_map_clearing()));
  const bool blocked = tracked_route_blocked();
  goals->update_environment({routing.grid->revision(), 1, 1}, blocked);
  if (blocked) invalidate_tracked_route();
  drain();
}

// The robot has passed its route's start part, or its goal ended on it: the cells the search cleared count again.
// Without this the map would keep them cleared until the perception's cells next change (in a still scene: for good).
void Planner::Impl::end_route_start_part()
{
  auto under = observed(route_map_clearing());
  // the same: a layer in this cycle has built the map without them, or what is left of them is under the robot
  if (under == route_cleared) return;
  rebuild_route_map(std::move(under));
  const bool blocked = tracked_route_blocked();
  goals->update_environment({routing.grid->revision(), 1, 1}, blocked);
  if (blocked) invalidate_tracked_route();
  drain();
}

// Whether the route being tracked is blocked on the map as it is now, from where the robot is on it.
bool Planner::Impl::tracked_route_blocked() const
{
  const auto & goal = goals->current();
  if (!goal || goal->state != GoalState::Tracking || tracked_route.size() <= 1) return false;
  std::vector<routing::Pose2> remaining(tracked_route.begin() + static_cast<std::ptrdiff_t>(tracked_index),
                                        tracked_route.end());
  if (remaining.size() <= 1) return false;
  auto check = checker->motion(std::move(remaining), search_config.max_point_step_m);
  routing::CheckStatus status = routing::CheckStatus::Pending;
  while (status == routing::CheckStatus::Pending) {
    std::size_t cells = std::numeric_limits<std::size_t>::max();
    status = check.advance(cells);
  }
  return status != routing::CheckStatus::Clear;
}

void Planner::Impl::invalidate_tracked_route()
{
  tracked_route.clear();
  tracked_index = tracked_start_part = 0;
}

// A robot whose report is not finite gets a zero command (the arm keeps the trajectory in effect, which ends at rest),
// and its goal fails; the executor starts anew once the report is finite again (Planner::step).
void Planner::Impl::hold_not_finite()
{
  if (search) search->cancel();
  search.reset();
  adoption_check.reset();
  adoption_poses.clear();
  if (std::isfinite(robot.time())) synchronize_goals();
  const auto & goal = goals->current();
  if (goal && goals->active()) {
    goals->note_failed(goal->search_token.goal, "the robot's state is not finite");
    drain();
  }
  recovering = true;
  robot.step(RobotCommand{}, kCycleS);
  robot.take_scans();  // dropped: nothing the robot reports is used while its state is not finite
}

Planner::Planner(const PlannerConfig & config, KnownMap map, Robot & robot)
: impl_(std::make_unique<Impl>(config, std::move(map), robot))
{
}

Planner::~Planner() = default;

planner::GoalAcknowledgement Planner::submit_goal(const routing::Pose2 & goal)
{
  Impl & s = *impl_;
  const bool clock = std::isfinite(s.robot.time());  // the goal manager advances on the robot's clock
  if (clock) s.synchronize_goals();
  auto acknowledgement = s.goals->submit({s.goals->epoch(), "planner", ++s.client_request, goal, s.config.goal_timeout_s});
  s.drain();
  if (clock) s.synchronize_goals();
  return acknowledgement;
}

planner::GoalAcknowledgement Planner::cancel_goal()
{
  Impl & s = *impl_;
  const bool clock = std::isfinite(s.robot.time());
  if (clock) s.synchronize_goals();
  auto acknowledgement = s.goals->cancel("client");
  s.drain();
  if (clock) s.synchronize_goals();
  return acknowledgement;
}

bool Planner::step()
{
  Impl & s = *impl_;
  if (s.recovering && s.robot_finite() && s.start_executor()) {
    // the controller's history has the zero command the holds sent
    s.mpc->record_external_command(s.robot.time(), mpc::Control::Zero());
    s.recovering = false;
  }
  if (s.recovering || !s.robot_finite() || !s.link_finite()) {
    s.hold_not_finite();
    return s.goals->active();
  }
  s.synchronize_goals();
  s.advance_search();
  const auto & goal = s.goals->current();
  const bool tracking = goal && goal->state == GoalState::Tracking;
  if (s.perception_worker) s.take_updates();
  s.execute_cycle(!tracking);
  if (s.worker_policy) s.after_worker_cycle();
  s.take_scans();
  if (s.stop_record.replan_pending) {  // a long refusal by a static box in the route band
    s.stop_record.replan_pending = false;
    const auto & held = s.goals->current();
    if (held && held->state == GoalState::Tracking && s.goals->request_replan().action == GoalAction::Applied)
      ++s.stop_record.replans;
    s.drain();
  }
  if (s.backoff_replan_pending) {  // a route still tracked is planned again from where the back-off ended
    s.backoff_replan_pending = false;
    const auto & backed = s.goals->current();
    if (backed && backed->state == GoalState::Tracking) s.goals->request_replan();
    s.drain();
  }
  if (s.worker_blocked_pending) {  // "blocked", a report: the goal stays as it is
    s.worker_blocked_pending = false;
    const auto & waiting = s.goals->current();
    if (waiting && (waiting->state == GoalState::Planning || waiting->state == GoalState::Tracking))
      s.goals->note_blocked(waiting->search_token.goal, "a worker stands in the way and no route is taken");
    s.drain();
  }
  s.follow_route_map(tracking);
  s.synchronize_goals();
  // A goal that ends on its route's start part (canceled, failed, out of time, a route that never leaves the search's
  // cells) gives those cells back to the map; in a still scene no new layer would.
  if (s.feed && s.tracked_start_part > 0 && s.tracked_index < s.tracked_start_part) {
    const auto & ended = s.goals->current();
    if (!ended || (ended->state != GoalState::Tracking && ended->state != GoalState::Planning)) {
      s.end_route_start_part();
      s.tracked_start_part = 0;
    }
  }
  return s.goals->active();
}

double Planner::time() const { return impl_->robot.time(); }

const std::optional<planner::GoalRecord> & Planner::goal() const { return impl_->goals->current(); }

std::vector<planner::GoalEvent> Planner::take_goal_events() { return std::exchange(impl_->events, {}); }

const mpc::Route * Planner::route() const
{
  const auto & goal = impl_->goals->current();
  if (!goal || goal->state != GoalState::Tracking || !impl_->stepper) return nullptr;
  return &impl_->stepper->route();
}

const std::vector<routing::Pose2> & Planner::route_poses() const
{
  static const std::vector<routing::Pose2> none;
  return route() ? impl_->route_poses : none;
}

const medium::PlanOutput * Planner::medium_plan() const { return impl_->last_plan ? &*impl_->last_plan : nullptr; }

const mpc::CycleOutput & Planner::last_cycle() const { return impl_->link->last_cycle(); }

PlannerCounts Planner::counts() const
{
  PlannerCounts counts;
  counts.scans = impl_->scans;
  counts.worker_cycles = impl_->worker_cycles;
  counts.backoffs = impl_->backoffs;
  counts.stop_holds = impl_->stop_holds_before + impl_->stop_record.holds;
  if (impl_->feed) {
    counts.perceived_boxes = static_cast<long>(impl_->feed->boxes().size());
    counts.late_updates = impl_->feed->misses();
  }
  if (impl_->perception_worker) counts.scan_backlog = static_cast<long>(impl_->perception_worker->queue_max());
  if (!impl_->stepper) return counts;
  const auto & r = impl_->stepper->result();
  counts.mpc_cycles = r.mpc_cycles;
  counts.following_cycles = r.following_cycles;
  counts.medium_plans = r.medium_cycles;
  return counts;
}

PerceivedWorld Planner::perceived() const
{
  PerceivedWorld seen;
  if (!impl_->feed) return seen;
  for (const perception::PerceivedBox & b : impl_->feed->boxes())
    seen.boxes.push_back({b.name, (b.box.lo + b.box.hi) / 2.0, b.box.hi - b.box.lo});
  if (!impl_->stepper || !std::isfinite(impl_->robot.time())) return seen;
  for (const medium::Worker & w : medium::workers_of(impl_->stepper->world(), impl_->robot.time()))
    seen.workers.push_back({w.name, {w.center.x(), w.center.y(), w.height / 2.0},
                            {2.0 * w.half.x(), 2.0 * w.half.y(), w.height}});
  return seen;
}

std::shared_ptr<const medium::RealtimeCounts> Planner::realtime_counts() const { return impl_->realtime_counts; }
}  // namespace wholebody
