#pragma once
// The planner as a controller of mujoco-site-testbed's scenario runner, and the arguments of the test bed's tools.
#include <memory>
#include <string>
#include <vector>

#include <site_testbed/live.hpp>
#include <site_testbed/runner.hpp>

#include "wholebody/planner.hpp"
#include "wholebody/testbed/sim_robot_adapter.hpp"

namespace wholebody::testbed
{
// The planner's configuration on the test bed: `base`, with the test bed's tracking model (config/tracking_model.yaml)
// and its turn-gain correction when neither `base` nor the MPC configuration names a model (the correction as `base`
// sets it, if it does).
PlannerConfig testbed_config(PlannerConfig base = {});

// Plans the scenario's goals in turn, each with the scenario's timeout, on the scenario's known map. What the map lacks
// (unmapped obstacles, workers) the planner learns from the lidar: a run with perception needs the lidar on
// (site_testbed::RunOptions::lidar; wholebody_testbed_run switches it with the perception). In a scenario with
// unmapped obstacles or workers, perception on and no scan in the first second, cycle() throws. A real-time run
// (site_testbed::RunOptions::realtime) goes with PlannerConfig::realtime and a lockstep run with a lockstep planner:
// start() throws std::invalid_argument otherwise. The planner and its threads end with the run (end()).
class PlannerController : public site_testbed::Controller
{
public:
  explicit PlannerController(PlannerConfig config = testbed_config());
  ~PlannerController() override;
  std::string name() const override { return "wholebody_planner"; }
  void start(const site_testbed::Scenario & scenario, site_testbed::SimRobot & robot) override;
  bool cycle(site_testbed::SimRobot & robot) override;  // false: every goal has ended
  void end() override;                                  // the planner ends: its threads read the run's robot
  // {"goals": [{"target": [x, y, yaw], "end": "reached" | "failed" | "timed_out" | "rejected" | ..., "reason", "t"}],
  //  "counts": {"routes", "replans", "blocked", "stop_holds", "scans", "perceived_boxes", "worker_cycles", "backoffs"}}
  // over the run: routes accepted, re-plans requested, "blocked" reports, commands the stop check turned into holds,
  // scans taken in, the most perceived boxes at once, cycles with a worker in the planners' world, back-offs.
  // With PlannerConfig::realtime also
  //  "realtime": {"delivery": "assumed" | "ready", "plans_requested", "plans_finished", "plans_stopped", "plans_late",
  //               "plan_effect_delay_s", "skipped_cycles", "scan_backlog", "late_updates"}:
  // the medium planner's plans asked for, finished, stopped (a goal's end, the run's end) and ready later than the
  // assumed delay; the median time from asking for a plan to its taking effect (null: none did); the cycles a late
  // step skipped; the most scans waiting for the perception at once and its updates ready later than its latency.
  nlohmann::json record() const override;
  Planner & planner() { return *planner_; }  // from start() until the run's end
  const Planner & planner() const { return *planner_; }

protected:
  void take_events();  // the planner's goal events, each through on_goal_event
  virtual void on_goal_event(const planner::GoalEvent &) {}

private:
  void submit_next();
  PlannerConfig config_;
  std::unique_ptr<SimRobotAdapter> robot_;
  std::unique_ptr<Planner> planner_;
  std::vector<routing::Pose2> goals_;
  std::size_t next_ = 0;
  static constexpr int kSettleCycles = 100;  // after a goal: 2 s of holding at most
  int settling_ = 0;
  nlohmann::json ended_ = nlohmann::json::array();
  bool needs_lidar_ = false;  // the scenario has what only the lidar shows, and perception is on
  static constexpr double kNoScanPeriods = 10.0;  // so many of the lidar's scan periods without a scan: no lidar
  double started_ = 0.0, no_scan_s_ = 1.0;
  std::string scenario_;
  long routes_ = 0, replans_ = 0, blocked_ = 0, most_boxes_ = 0;
  PlannerCounts final_counts_;  // the planner's, taken at the run's end
  std::shared_ptr<const medium::RealtimeCounts> realtime_;
};

// wholebody_testbed_run's arguments: --scenario NAME [--catalog F] [--seed N] [--mode ideal|realistic] [--mpc-only]
// [--no-perception] [--no-stop-check] [--realtime [--delivery assumed|ready]] [--mpc-config F] [--medium-config F]
// [--tracking-model F|none] --out DIR. The defaults: the realistic plant, the start perturbed by the seed, the lidar
// and the perception on, the stop check on, lockstep, a goal that makes no progress for 45 s fails as stalled.
// --no-perception switches the lidar off with it. --realtime runs the plant at 1x on its own thread and the planner in
// real time (the realistic mode only); --delivery is the planner's rule then (PlannerConfig::delivery; assumed by
// default). The worker policy follows the medium config (workers.policy). std::invalid_argument naming what is wrong.
struct RunArguments
{
  site_testbed::RunOptions run;
  PlannerConfig planner;
};
RunArguments parse_run_arguments(const std::vector<std::string> & args);

// wholebody_testbed_serve's: [--port N] [--any-address] [--catalog F] [--mode ideal|realistic] [--mpc-only]
// [--no-perception] [--no-stop-check] [--mpc-config F] [--medium-config F] [--tracking-model F|none] [--log FILE]. The
// defaults as wholebody_testbed_run's, on port 7700 of this machine only.
struct ServeArguments
{
  site_testbed::LiveOptions live;
  PlannerConfig planner;
};
ServeArguments parse_serve_arguments(const std::vector<std::string> & args);
}  // namespace wholebody::testbed
