// The planner as a controller of the test bed's runner: a scenario's goal reached on the realistic plant, the same seed
// giving the same run, what only the lidar shows (an unmapped pallet, a low beam, workers) perceived and driven around,
// the run in real time (the plant at 1x on its own thread, the planner's work on threads of its own), and
// wholebody_testbed_run's arguments.
#include <gtest/gtest.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <unistd.h>

#include "wholebody/medium/closed_loop.hpp"
#include "wholebody/medium/problem.hpp"
#include "wholebody/paths.hpp"
#include "wholebody/testbed/planner_controller.hpp"

namespace tb = site_testbed;
namespace wt = wholebody::testbed;
namespace fs = std::filesystem;

namespace
{
std::string temp_dir(const std::string & name)
{
  return (fs::temp_directory_path() / ("wholebody_testbed_" + std::to_string(::getpid()) + "_" + name)).string();
}
std::string bytes(const std::string & path)
{
  std::ifstream in(path, std::ios::binary);
  return std::string(std::istreambuf_iterator<char>(in), {});
}

// The controller, watched every cycle: when the first perceived box reached the planners, when a route was first
// planned again, and each route tracked with the time it was first seen.
class Watched : public wt::PlannerController
{
public:
  using wt::PlannerController::PlannerController;
  bool cycle(tb::SimRobot & robot) override
  {
    const bool more = wt::PlannerController::cycle(robot);
    if (std::isnan(first_box_s) && planner().counts().perceived_boxes > 0) first_box_s = robot.time();
    if (std::isnan(first_replan_s) && record().at("counts").at("replans") > 0) first_replan_s = robot.time();
    const wholebody::PerceivedWorld seen = planner().perceived();
    if (static_cast<long>(seen.boxes.size()) != planner().counts().perceived_boxes) counts_agree = false;
    for (const wholebody::Box & w : seen.workers) workers.push_back(w);
    if (!seen.boxes.empty()) last_boxes = seen.boxes;
    const wholebody::mpc::Route * route = planner().route();
    if (route && !route->is_stationary() && (routes.empty() || routes.back() != route->points())) {
      routes.push_back(route->points());
      route_s.push_back(robot.time());
    }
    return more;
  }
  double first_box_s = NAN, first_replan_s = NAN;
  bool counts_agree = true;               // Planner::perceived() has as many boxes as the planner counts
  std::vector<wholebody::Box> last_boxes;  // the last perceived boxes there were
  std::vector<wholebody::Box> workers;     // every worker of every cycle
  std::vector<std::vector<Eigen::Vector2d>> routes;
  std::vector<double> route_s;
};

tb::RunResult run(const std::string & scenario, tb::Controller & controller, double time_limit_s = 0.0)
{
  tb::RunOptions o;
  o.scenario = scenario;
  o.lidar = true;
  o.time_limit_s = time_limit_s;
  return tb::run_scenario(o, controller);
}

// The distance from `p` to the pallet of v2_unknown_pallet_nav on the ground: 1.2 x 0.8 m at (0, -5.5).
double to_pallet(const Eigen::Vector2d & p)
{
  return std::hypot(std::max(0.0, std::abs(p.x()) - 0.6), std::max(0.0, std::abs(p.y() + 5.5) - 0.4));
}
}  // namespace

TEST(PlannerController, ReachesTheOpenYardGoal)
{
  tb::RunOptions o;
  o.scenario = "v2_open_yard_nav";
  wt::PlannerController controller;
  const tb::RunResult r = tb::run_scenario(o, controller);
  EXPECT_EQ(r.end, "finished");
  ASSERT_EQ(r.goals.size(), 1u);
  EXPECT_TRUE(r.goals[0].reached);
  EXPECT_EQ(r.goals[0].contact_steps, 0);
  EXPECT_GT(r.goals[0].min_clearance_m, 0.3);
  const auto record = controller.record();
  ASSERT_EQ(record.at("goals").size(), 1u);
  EXPECT_EQ(record.at("goals")[0].at("end"), "reached");
  // the stop check is on and passes normal driving; without the lidar there is no scan
  EXPECT_EQ(record.at("counts").at("stop_holds"), 0);
  EXPECT_EQ(record.at("counts").at("routes"), 1);
  EXPECT_EQ(record.at("counts").at("scans"), 0);
}

TEST(PlannerController, SameSeedSameRun)
{
  const auto run = [](const std::string & dir) {
    tb::RunOptions o;
    o.scenario = "v2_unknown_pallet_nav";
    o.seed = 3;
    o.lidar = true;
    // the start of the drive: the medium planner's plans and the arm's stream in play, the pallet perceived and the
    // route planned again
    o.time_limit_s = 6.0;
    o.out_dir = dir;
    wt::PlannerController controller;
    return tb::run_scenario(o, controller);
  };
  const std::string a = temp_dir("a"), b = temp_dir("b");
  EXPECT_EQ(run(a).end, "time limit");
  EXPECT_EQ(run(b).end, "time limit");
  const std::string log = bytes(a + "/run.mmlog");
  EXPECT_GT(log.size(), 10000u);
  EXPECT_EQ(log, bytes(b + "/run.mmlog")) << "every State frame of the two runs, bit for bit";
  fs::remove_all(a);
  fs::remove_all(b);
}

TEST(PlannerController, PerceivesThePalletAfterTheConfirmationAndTheLatency)
{
  // the pallet stands 4.4 m ahead of the start, inside the lidar's range from the first scan (it ends at 0.1 s). It is
  // confirmed by the first scan more than 2 s later, the one that ends at 2.2 s, and reaches the planners 0.1 s after
  // that: in the cycle after 2.3 s
  Watched controller;
  EXPECT_EQ(run("v2_unknown_pallet_nav", controller, 5.0).end, "time limit");
  EXPECT_GE(controller.first_box_s, 2.3 - 1e-9);
  EXPECT_LT(controller.first_box_s, 2.4);
  EXPECT_GE(controller.record().at("counts").at("scans"), 49) << "every scan of the 5 s at 10 Hz";
  EXPECT_TRUE(controller.counts_agree);
  ASSERT_FALSE(controller.last_boxes.empty());
  for (const wholebody::Box & box : controller.last_boxes) {  // nothing else is off the map here
    EXPECT_LT(to_pallet(box.center.head<2>()), 0.05) << box.name;
    EXPECT_GT(box.size.minCoeff(), 0.0) << box.name;
    EXPECT_LT(box.center.z() + box.size.z() / 2.0, 1.15) << box.name << ": the pallet is 1 m high";
  }
}

TEST(PlannerController, GoesRoundThePalletItPerceives)
{
  // the first route runs straight through the pallet nobody told the planner about; once the lidar has confirmed it,
  // the route is found blocked and planned again, and the robot goes round it
  Watched controller;
  const tb::RunResult r = run("v2_unknown_pallet_nav", controller);
  EXPECT_EQ(r.end, "finished");
  ASSERT_EQ(r.goals.size(), 1u);
  EXPECT_TRUE(r.goals[0].reached);
  EXPECT_EQ(r.contact_steps, 0);
  const auto counts = controller.record().at("counts");
  EXPECT_EQ(counts.at("routes"), 2) << "the first route and the one round the pallet";
  EXPECT_EQ(counts.at("replans"), 1);
  EXPECT_GT(counts.at("perceived_boxes"), 0);
  ASSERT_GE(controller.routes.size(), 2u);
  const auto nearest = [](const std::vector<Eigen::Vector2d> & route) {
    double d = INFINITY;
    for (const auto & p : route) d = std::min(d, to_pallet(p));
    return d;
  };
  EXPECT_EQ(nearest(controller.routes.front()), 0.0) << "the first route runs through the pallet";
  // more than the base's half width with its wheels (about 0.4 m)
  EXPECT_GT(nearest(controller.routes.back()), 0.5) << "the last one passes beside it";
  EXPECT_GT(r.goals[0].min_clearance_m, 0.1) << "and so does the robot";
}

TEST(PlannerController, PassesUnderTheBeamItPerceives)
{
  // a beam at 1.23 m that is not on the map: the lidar has to find it before the arm lowers the panel under it.
  // Nothing of the robot or the panel becomes a perceived box (one inside them would hold the robot)
  Watched controller;
  const tb::RunResult r = run("v2_low_beam_123_nav", controller);
  EXPECT_EQ(r.end, "finished");
  ASSERT_EQ(r.goals.size(), 1u);
  EXPECT_TRUE(r.goals[0].reached);
  EXPECT_EQ(r.contact_steps, 0);
  EXPECT_GT(controller.record().at("counts").at("perceived_boxes"), 0);
}

TEST(PlannerController, KnownBoxesAndTheRobotItselfLeaveNoPerceivedBoxes)
{
  // the open yard, a door and a lane under a sloped beam, all on the map: whatever the lidar returns from the site,
  // the known boxes (tilted ones too) and the robot are taken out, and nothing is left to perceive
  for (const char * scenario : {"v2_open_yard_nav", "v2_door_105_nav", "tilt_beam_nav"}) {
    Watched controller;
    EXPECT_EQ(run(scenario, controller, 8.0).end, "time limit") << scenario;
    const auto counts = controller.record().at("counts");
    EXPECT_GE(counts.at("scans"), 79) << scenario;
    EXPECT_EQ(counts.at("perceived_boxes"), 0) << scenario;
    EXPECT_EQ(counts.at("worker_cycles"), 0) << scenario;
    EXPECT_EQ(counts.at("routes"), 1) << scenario;
  }
}

TEST(PlannerController, GivesWayToTheCrossingWorker)
{
  // a worker crosses the robot's lane; the lidar finds it, and the robot keeps clear of it and reaches the goal
  Watched controller;
  const tb::RunResult r = run("v2_worker_crossing_nav", controller);
  EXPECT_EQ(r.end, "finished");
  ASSERT_EQ(r.goals.size(), 1u);
  EXPECT_TRUE(r.goals[0].reached);
  EXPECT_EQ(r.contact_steps, 0);
  ASSERT_EQ(r.workers.size(), 1u);
  EXPECT_EQ(r.workers[0].contact_steps, 0);
  EXPECT_GT(r.workers[0].min_robot_m, 0.3);
  const auto counts = controller.record().at("counts");
  EXPECT_GT(counts.at("worker_cycles"), 0);
  EXPECT_EQ(counts.at("backoffs"), 0);
  EXPECT_TRUE(controller.counts_agree);
  EXPECT_GE(static_cast<long>(controller.workers.size()), counts.at("worker_cycles").get<long>());
  for (const wholebody::Box & w : controller.workers) {  // a person on the ground, on the crossing's line
    EXPECT_NEAR(w.center.z(), w.size.z() / 2.0, 0.3);
    EXPECT_GT(w.size.z(), 1.0);
    EXPECT_NEAR(w.center.x(), -12.25, 0.5);
  }
}

TEST(PlannerController, PassesBesideTheWorkerWhoStopsInTheLane)
{
  // a worker stops in the robot's lane and stays. Once the worker counts as standing, the route is planned again with
  // the worker's clearance in the map and passes beside, at once: no pushing through, and no waiting for the worker
  // to walk on (that wait is for a way round that is much longer)
  Watched controller;
  const tb::RunResult r = run("v2_worker_stops_in_lane_nav", controller);
  EXPECT_EQ(r.end, "finished");
  ASSERT_EQ(r.goals.size(), 1u);
  EXPECT_TRUE(r.goals[0].reached);
  EXPECT_EQ(r.contact_steps, 0);
  ASSERT_EQ(r.workers.size(), 1u);
  EXPECT_EQ(r.workers[0].contact_steps, 0);
  EXPECT_GE(r.workers[0].min_robot_m, 0.3);
  const auto counts = controller.record().at("counts");
  EXPECT_GT(counts.at("worker_cycles"), 0);
  EXPECT_EQ(counts.at("blocked"), 0);
  EXPECT_EQ(counts.at("backoffs"), 0);
  ASSERT_TRUE(std::isfinite(controller.first_replan_s));
  ASSERT_GE(controller.route_s.size(), 2u);
  EXPECT_GE(controller.route_s[1], controller.first_replan_s);
  EXPECT_LT(controller.route_s[1] - controller.first_replan_s, 1.0) << "the route beside the worker is taken at once";
}

TEST(PlannerController, NeedsTheLidarForWhatTheMapLacks)
{
  // perception on, the lidar off, in scenarios with an unmapped pallet or a worker: the run ends with an error that
  // says so, where it would otherwise drive blind
  for (const char * scenario : {"v2_unknown_pallet_nav", "v2_worker_crossing_nav"}) {
    tb::RunOptions o;
    o.scenario = scenario;
    wt::PlannerController controller;
    const tb::RunResult r = tb::run_scenario(o, controller);
    EXPECT_EQ(r.end.rfind("error: ", 0), 0u) << r.end;
    EXPECT_NE(r.end.find("lidar"), std::string::npos) << r.end;
  }
}

TEST(PlannerController, WithoutPerceptionRunsWithoutTheLidar)
{
  // perception off: the planner drives on its map alone, and the missing lidar is no error
  tb::RunOptions o;
  o.scenario = "v2_unknown_pallet_nav";
  o.time_limit_s = 3.0;
  wholebody::PlannerConfig config;
  config.perception = false;
  wt::PlannerController controller(config);
  EXPECT_EQ(tb::run_scenario(o, controller).end, "time limit");
  EXPECT_EQ(controller.record().at("counts").at("scans"), 0);
}

namespace
{
wholebody::PlannerConfig realtime_config(wholebody::medium::DeliveryRule rule = wholebody::medium::DeliveryRule::AssumedDelay)
{
  wholebody::PlannerConfig c;
  c.realtime = true;
  c.delivery = rule;
  return wt::testbed_config(c);
}
tb::RunResult run_realtime(const std::string & scenario, tb::Controller & controller, double time_limit_s)
{
  tb::RunOptions o;
  o.scenario = scenario;
  o.lidar = true;
  o.realtime = true;
  o.time_limit_s = time_limit_s;
  return tb::run_scenario(o, controller);
}
// The delay a lockstep run assumes for a medium plan: the medium config's solve cap.
double assumed_delay_s()
{
  return wholebody::medium::load_medium_config(wholebody::share_dir() + "/config/medium.yaml").solve_cap_s;
}
}  // namespace

TEST(PlannerController, RealTimeRunKeepsRealTime)
{
  // 5 s of the open yard at 1x: the run takes its time on the wall clock, the medium planner plans on its own thread
  // at its rate, and a plan takes effect no sooner than the assumed delay after it was asked for
  wt::PlannerController controller(realtime_config());
  const auto wall0 = std::chrono::steady_clock::now();
  const tb::RunResult r = run_realtime("v2_open_yard_nav", controller, 5.0);
  const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
  EXPECT_EQ(r.end, "time limit");
  EXPECT_GT(wall_s, 4.5) << "the run took its simulated time in wall time";
  EXPECT_LT(r.missed_cycles, 125) << "a busy host may cost cycles, not most of them";
  EXPECT_EQ(r.contact_steps, 0);
  const auto record = controller.record();
  EXPECT_EQ(record.at("counts").at("routes"), 1);
  const auto rt = record.at("realtime");
  EXPECT_EQ(rt.at("delivery"), "assumed");
  EXPECT_GT(rt.at("plans_requested").get<long>(), 8) << "2.5 Hz over 5 s";
  EXPECT_EQ(rt.at("plans_requested").get<long>(), rt.at("plans_finished").get<long>() + rt.at("plans_stopped").get<long>())
    << "every plan asked for ended as a result or was stopped (the run's end stops one being made)";
  EXPECT_EQ(rt.at("skipped_cycles"), r.missed_cycles) << "the planner saw the cycles the runner counted";
  ASSERT_FALSE(rt.at("plan_effect_delay_s").is_null());
  EXPECT_GE(rt.at("plan_effect_delay_s").get<double>(), assumed_delay_s() - 1e-9);
}

TEST(PlannerController, RealTimeReadyDeliveryTakesEffectSooner)
{
  // the ready rule reaches the medium planner's thread: its plans take effect before the assumed delay
  wt::PlannerController controller(realtime_config(wholebody::medium::DeliveryRule::Ready));
  EXPECT_EQ(run_realtime("v2_open_yard_nav", controller, 3.0).end, "time limit");
  const auto rt = controller.record().at("realtime");
  EXPECT_EQ(rt.at("delivery"), "ready");
  ASSERT_FALSE(rt.at("plan_effect_delay_s").is_null());
  EXPECT_LT(rt.at("plan_effect_delay_s").get<double>(), assumed_delay_s() - 1e-9);
}

TEST(PlannerController, RealTimeRunPerceivesOnItsOwnThread)
{
  // the pallet of the lockstep test, at 1x: every scan goes through the perception's thread, and the pallet reaches
  // the planners after the confirmation and the latency, as in lockstep (later only if the perception was late)
  Watched controller(realtime_config());
  EXPECT_EQ(run_realtime("v2_unknown_pallet_nav", controller, 4.0).end, "time limit");
  const auto record = controller.record();
  EXPECT_GE(record.at("counts").at("scans"), 35) << "the scans of the 4 s at 10 Hz";
  EXPECT_GE(record.at("realtime").at("scan_backlog"), 1);
  EXPECT_GE(controller.first_box_s, 2.3 - 1e-9);
  EXPECT_LT(controller.first_box_s, 3.0);
}

TEST(PlannerController, RealTimeRunEndedMidPlanJoins)
{
  // the run ends in the cycle that asks the medium planner for a plan: the runner's end() stops the plan and joins the
  // planner's threads before the run's robot is gone
  class EndsWhenPlanning : public wt::PlannerController
  {
  public:
    using wt::PlannerController::PlannerController;
    bool cycle(tb::SimRobot & robot) override
    {
      wt::PlannerController::cycle(robot);
      return planner().realtime_counts()->requests == 0;
    }
    void end() override
    {
      const auto t0 = std::chrono::steady_clock::now();
      wt::PlannerController::end();
      end_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    }
    double end_s = -1.0;
  };
  wholebody::PlannerConfig config = realtime_config();
  config.iteration_budget = 120;  // a plan that outlasts a cycle
  EndsWhenPlanning controller(config);
  EXPECT_EQ(run_realtime("v2_unknown_pallet_nav", controller, 5.0).end, "finished");
  EXPECT_GE(controller.end_s, 0.0);
  EXPECT_LT(controller.end_s, 1.0);
  const auto rt = controller.record().at("realtime");
  EXPECT_EQ(rt.at("plans_requested"), 1);
  EXPECT_EQ(rt.at("plans_stopped"), 1) << "the plan was being made when the run ended";
}

TEST(PlannerController, ASecondRealTimeRunWorks)
{
  // the same controller on a second run: the first run's planner and its threads are gone
  wt::PlannerController controller(realtime_config());
  EXPECT_EQ(run_realtime("v2_open_yard_nav", controller, 0.6).end, "time limit");
  const long first = controller.record().at("realtime").at("plans_requested");
  EXPECT_GT(first, 0);
  EXPECT_EQ(run_realtime("v2_open_yard_nav", controller, 1.0).end, "time limit");
  const auto record = controller.record();
  const long second = record.at("realtime").at("plans_requested");
  EXPECT_GT(second, first) << "the longer run asks for more plans";
  EXPECT_LE(second, 3) << "the second run's own count (at most 3 at 2.5 Hz in 1 s), not both runs'";
  EXPECT_EQ(record.at("counts").at("routes"), 1);
}

TEST(PlannerController, ARunInTheOtherTimeModeIsRefused)
{
  // real time is the planner's and the run's together: the planner's threads read the robot's clock, which only a
  // real-time run keeps for them; and a lockstep planner would hold a real-time run up at every plan
  wt::PlannerController controller(realtime_config());
  EXPECT_EQ(run_realtime("v2_open_yard_nav", controller, 0.6).end, "time limit");
  ASSERT_TRUE(controller.record().contains("realtime"));
  ASSERT_GT(controller.record().at("counts").at("scans"), 0);
  tb::RunOptions o;
  o.scenario = "v2_open_yard_nav";
  o.lidar = true;
  o.time_limit_s = 0.6;
  const tb::RunResult refused = tb::run_scenario(o, controller);  // lockstep
  EXPECT_NE(refused.end.find("error"), std::string::npos) << refused.end;
  EXPECT_NE(refused.end.find("real time"), std::string::npos) << refused.end;
  // the refused run's record is its own, not the run's before it
  const auto record = controller.record();
  EXPECT_FALSE(record.contains("realtime"));
  EXPECT_EQ(record.at("counts").at("scans"), 0);
  EXPECT_EQ(record.at("counts").at("routes"), 0);
  EXPECT_TRUE(record.at("goals").empty());

  wt::PlannerController lockstep;
  const tb::RunResult other = run_realtime("v2_open_yard_nav", lockstep, 0.6);
  EXPECT_NE(other.end.find("error"), std::string::npos) << other.end;
  EXPECT_NE(other.end.find("real time"), std::string::npos) << other.end;
}

TEST(TestbedRun, LidarIsOnWithPerception)
{
  const wt::RunArguments on = wt::parse_run_arguments({"--scenario", "v2_unknown_pallet_nav", "--out", "o"});
  EXPECT_TRUE(on.planner.perception);
  EXPECT_TRUE(on.run.lidar);
  EXPECT_TRUE(on.planner.stop_check);
  const wt::RunArguments off = wt::parse_run_arguments(
    {"--scenario", "v2_unknown_pallet_nav", "--out", "o", "--no-perception", "--no-stop-check"});
  EXPECT_FALSE(off.planner.perception);
  EXPECT_FALSE(off.run.lidar);
  EXPECT_FALSE(off.planner.stop_check);
}

TEST(TestbedRun, ParsesItsArguments)
{
  const wt::RunArguments a = wt::parse_run_arguments(
    {"--scenario", "gap_turn_nav", "--seed", "7", "--mode", "ideal", "--mpc-only", "--tracking-model", "none", "--out", "o"});
  EXPECT_EQ(a.run.scenario, "gap_turn_nav");
  EXPECT_EQ(a.run.seed, 7u);
  EXPECT_EQ(a.run.mode, tb::PlantMode::Ideal);
  EXPECT_EQ(a.run.out_dir, "o");
  EXPECT_FALSE(a.planner.medium);
  EXPECT_EQ(a.planner.tracking_model, "none");
  EXPECT_FALSE(a.planner.turn_gain_correction) << "the unicycle takes no correction";

  // the defaults: the realistic plant, a 45 s stall, the test bed's tracking model with its turn-gain correction
  const wt::RunArguments d = wt::parse_run_arguments({"--scenario", "v2_open_yard_nav", "--out", "o"});
  EXPECT_EQ(d.run.mode, tb::PlantMode::Realistic);
  EXPECT_EQ(d.run.seed, 1u);
  EXPECT_TRUE(d.run.perturb_start);
  EXPECT_TRUE(d.planner.medium);
  EXPECT_EQ(d.planner.stall_s, 45.0);
  EXPECT_EQ(d.planner.tracking_model, wholebody::share_dir() + "/config/tracking_model.yaml");
  ASSERT_TRUE(d.planner.turn_gain_correction);
  EXPECT_TRUE(*d.planner.turn_gain_correction);
  EXPECT_FALSE(d.run.realtime);
  EXPECT_FALSE(d.planner.realtime);

  // real time: the runner's plant at 1x and the planner's threads go together
  const wt::RunArguments rt = wt::parse_run_arguments({"--scenario", "v2_open_yard_nav", "--out", "o", "--realtime"});
  EXPECT_TRUE(rt.run.realtime);
  EXPECT_TRUE(rt.planner.realtime);
  EXPECT_EQ(rt.planner.delivery, wholebody::medium::DeliveryRule::AssumedDelay);
  const wt::RunArguments ready = wt::parse_run_arguments(
    {"--scenario", "v2_open_yard_nav", "--out", "o", "--realtime", "--delivery", "ready"});
  EXPECT_EQ(ready.planner.delivery, wholebody::medium::DeliveryRule::Ready);
}

TEST(TestbedRun, RefusesWhatItCannotRun)
{
  const auto error = [](std::vector<std::string> args) {
    try {
      wt::parse_run_arguments(args);
    } catch (const std::invalid_argument & e) {
      return std::string(e.what());
    }
    return std::string();
  };
  EXPECT_NE(error({"--out", "o"}).find("--scenario"), std::string::npos);
  EXPECT_NE(error({"--scenario", "s"}).find("--out"), std::string::npos);
  EXPECT_NE(error({"--scenario", "s", "--out", "o", "--mode", "fast"}).find("--mode"), std::string::npos);
  EXPECT_NE(error({"--scenario", "s", "--out", "o", "--seed", "-1"}).find("--seed"), std::string::npos);
  EXPECT_NE(error({"--scenario", "s", "--out", "o", "--seed", "4x"}).find("--seed"), std::string::npos);
  EXPECT_NE(error({"--scenario", "s", "--out", "o", "--speed", "2"}).find("--speed"), std::string::npos);
  EXPECT_NE(error({"--scenario", "s", "--out"}).find("needs a value"), std::string::npos);
  EXPECT_NE(error({"--scenario", "s", "--out", "o", "--realtime", "--mode", "ideal"}).find("--realtime"), std::string::npos);
  EXPECT_NE(error({"--scenario", "s", "--out", "o", "--realtime", "--delivery", "soon"}).find("--delivery"),
            std::string::npos);
  EXPECT_NE(error({"--scenario", "s", "--out", "o", "--delivery", "ready"}).find("needs --realtime"), std::string::npos);
}
