// The planner in the test bed's live session, as a viewer sees it: destinations sent and answered, driven to, replaced
// and canceled, the route, the plans and the goals in the stream, and what a client that comes later gets.
#include <gtest/gtest.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <filesystem>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

#include <site_testbed/frames.hpp>
#include <site_testbed/live.hpp>
#include <site_testbed/run_log.hpp>
#include <site_testbed/scenario.hpp>

#include "wholebody/testbed/live_planner.hpp"

#include "stream_client.hpp"  // the test bed's

namespace tb = site_testbed;
namespace wt = wholebody::testbed;
using nlohmann::json;
using test_support::Frame;
using test_support::StreamClient;
using Type = tb::FrameType;

namespace
{
struct Running
{
  explicit Running(wt::ServeArguments a = wt::parse_serve_arguments({"--port", "0"}))
  : planner(a.planner), session(a.live, planner), thread([this] { session.serve(stop); })
  {
  }
  ~Running()
  {
    stop = true;
    thread.join();
  }
  wt::LivePlanner planner;
  std::atomic<bool> stop{false};
  tb::LiveSession session;
  std::thread thread;
};

struct Viewer : StreamClient
{
  explicit Viewer(const Running & r) : StreamClient(r.session.port())
  {
    Frame f;
    EXPECT_TRUE(next(f));
    control({{"cmd", "hello"}, {"schema", tb::kSchemaVersion}});
  }
  json reset(const std::string & scenario, int seed = 1)
  {
    control({{"cmd", "reset"}, {"scenario", scenario}, {"seed", seed}});
    Frame f, state;
    EXPECT_TRUE(next_of(Type::Hello, f, 30.0));
    EXPECT_TRUE(next_of(Type::State, state));
    return f.header;
  }
  void submit(double x, double y, double yaw, int request)
  {
    control({{"cmd", "submit_goal"}, {"target", {x, y, yaw}}, {"client_request", request}});
  }
  json ack()
  {
    Frame f;
    return next_event("goal_ack", f) ? f.header : json();
  }
  // The next Goal frame of `event`.
  json goal(const std::string & event, double timeout_s = 10.0)
  {
    Frame f;
    return next_where([&](const Frame & g) { return g.type == Type::Goal && g.header.at("event") == event; }, f, timeout_s)
             ? f.header : json();
  }
  // Runs as fast as it goes until the goal has ended, every frame kept.
  std::vector<Frame> drive(double timeout_s = 240.0)
  {
    control({{"cmd", "run"}, {"speed", 0}});
    std::vector<Frame> out;
    Frame f;
    const auto ended = [](const Frame & g) {
      if (g.type != Type::Goal || !g.header.at("state").is_string()) return false;
      const std::string state = g.header.at("state");
      return state != "planning" && state != "tracking";
    };
    while (next(f, timeout_s)) {
      out.push_back(f);
      if (ended(f)) break;
    }
    control({{"cmd", "pause"}});
    return out;
  }
};

const Frame * first_of(const std::vector<Frame> & frames, Type type)
{
  for (const Frame & f : frames)
    if (f.type == type) return &f;
  return nullptr;
}
}  // namespace

TEST(LivePlanner, AGoalFromTheStreamIsDrivenToAndShown)
{
  Running r;
  Viewer viewer(r);
  const json hello = viewer.reset("v2_open_yard_nav");
  EXPECT_EQ(hello.at("controller").at("name"), "wholebody_planner");
  const json & capabilities = hello.at("controller").at("capabilities");
  for (const char * c : {"submit_goal", "cancel_goal", "route", "plans", "prediction"})
    EXPECT_NE(std::find(capabilities.begin(), capabilities.end(), c), capabilities.end()) << c;
  EXPECT_EQ(hello.at("lidar"), true);
  const json target = hello.at("goals").at(0);
  viewer.submit(target[0], target[1], target[2], 7);
  const json ack = viewer.ack();
  EXPECT_EQ(ack.at("command"), "submit_goal");
  EXPECT_EQ(ack.at("action"), "accepted");
  EXPECT_EQ(ack.at("client_request"), 7);
  const auto goal_id = ack.at("goal_id").get<std::uint64_t>();
  EXPECT_GT(goal_id, 0u);
  const json accepted = viewer.goal("accepted");
  EXPECT_EQ(accepted.at("goal_id"), goal_id) << "shown at once, also while paused";
  EXPECT_EQ(accepted.at("target"), target);
  EXPECT_EQ(accepted.at("state"), "planning");

  const std::vector<Frame> run = viewer.drive();
  ASSERT_FALSE(run.empty());
  EXPECT_EQ(run.back().header.at("event"), "reached");
  EXPECT_EQ(run.back().header.at("goal_id"), goal_id);

  // the route follows its goal's event, and starts at the robot and ends at the target
  std::size_t at = 0;
  while (at < run.size() && !(run[at].type == Type::Goal && run[at].header.at("event") == "route_accepted")) ++at;
  ASSERT_LT(at + 1, run.size());
  const Frame & route = run[at + 1];
  ASSERT_EQ(route.type, Type::Route);
  EXPECT_EQ(route.header.at("goal_id"), goal_id);
  EXPECT_EQ(route.header.at("route_id"), run[at].header.at("route_id"));
  const auto & poses = route.blocks.at(0);
  ASSERT_GE(poses.size(), 6u);
  EXPECT_NEAR(poses[0], hello.at("start").at(0).get<double>(), 0.05);
  EXPECT_NEAR(poses[1], hello.at("start").at(1).get<double>(), 0.05);
  EXPECT_NEAR(poses[poses.size() - 3], target[0].get<double>(), 0.15);
  EXPECT_NEAR(poses[poses.size() - 2], target[1].get<double>(), 0.15);

  // plans of the medium planner, each once, every 0.1 s a state, starting where the robot was when it was made
  std::map<double, std::pair<float, float>> truth;  // by time, in 0.02 s; the run begins with the start's State
  truth[0.0] = {hello.at("start").at(0).get<float>(), hello.at("start").at(1).get<float>()};
  long plans = 0, predictions = 0, states = 0, following = 0;
  std::uint64_t last_plan = 0;
  for (std::size_t i = 0; i < run.size(); ++i) {
    const Frame & f = run[i];
    if (f.type == Type::State) {
      ++states;
      truth[std::round(f.header.at("t").get<double>() * 50.0)] = {f.blocks[0][0], f.blocks[0][1]};
      EXPECT_EQ(f.header.at("contacts"), 0);
      const json & c = f.header.at("controller");
      following += c.at("following").get<bool>();
      EXPECT_EQ(c.at("holding").get<bool>(), c.at("status") == "holding");
    } else if (f.type == Type::Plans) {
      ++plans;
      EXPECT_GT(i, at) << "no plan before the first route";
      EXPECT_GT(f.header.at("plan_id").get<std::uint64_t>(), last_plan);
      last_plan = f.header.at("plan_id");
      EXPECT_EQ(f.header.at("goal_id"), goal_id);
      const auto & b = f.blocks.at(0);
      ASSERT_GE(b.size(), 200u);
      ASSERT_EQ(b.size() % 10, 0u);
      EXPECT_FLOAT_EQ(b[0], 0.0f);
      EXPECT_FLOAT_EQ(b[10], 0.1f);
      const auto was = truth.find(std::round(f.header.at("t").get<double>() * 50.0));
      if (was != truth.end()) {
        EXPECT_LT(std::hypot(b[1] - was->second.first, b[2] - was->second.second), 0.2);
      }
    } else if (f.type == Type::Prediction) {
      ++predictions;
      const auto & b = f.blocks.at(0);
      ASSERT_GE(b.size(), 18u);
      ASSERT_EQ(b.size() % 9, 0u);
      EXPECT_GT(f.header.at("stage_dt").get<double>(), 0.0);
      const auto was = truth.find(std::round(f.header.at("t").get<double>() * 50.0));
      ASSERT_NE(was, truth.end()) << "t is the time of the state the cycle read";
      EXPECT_LT(std::hypot(b[0] - was->second.first, b[1] - was->second.second), 0.1);
    }
  }
  const double seconds = 0.02 * static_cast<double>(states);
  EXPECT_GT(plans, seconds) << "more than one a second";
  EXPECT_NEAR(static_cast<double>(predictions) / seconds, 10.0, 2.0);
  EXPECT_GT(following, states / 2);
  Frame f;
  viewer.control({{"cmd", "step"}, {"n", 100}});  // it comes to rest
  for (int i = 0; i < 100; ++i) ASSERT_TRUE(viewer.next_of(Type::State, f));
  while (viewer.next(f, 0.3)) {
  }
  viewer.control({{"cmd", "step"}});
  ASSERT_TRUE(viewer.next_of(Type::State, f));
  EXPECT_LT(std::hypot(f.blocks[0][0] - target[0].get<double>(), f.blocks[0][1] - target[1].get<double>()), 0.15);
  EXPECT_EQ(f.header.at("controller").at("holding"), true);
}

TEST(LivePlanner, ALiveRunIsTheBatchRun)
{
  namespace fs = std::filesystem;
  const fs::path dir = fs::temp_directory_path() / ("wholebody_live_" + std::to_string(::getpid()));
  wt::RunArguments a = wt::parse_run_arguments({"--scenario", "v2_open_yard_nav", "--seed", "3", "--out", dir.string()});
  wt::PlannerController batch(a.planner);
  ASSERT_EQ(tb::run_scenario(a.run, batch).end, "finished");
  std::vector<std::vector<float>> expected;
  tb::RunLogReader log((dir / "run.mmlog").string());
  for (std::string bytes; log.next(bytes);) {
    Frame f;
    std::size_t used = 0;
    ASSERT_TRUE(tb::decode(bytes, f.type, f.header, f.blocks, used));
    if (f.type == Type::State) expected.push_back(f.blocks.at(0));
  }
  fs::remove_all(dir);

  Running r;
  Viewer viewer(r);
  const json hello = viewer.reset("v2_open_yard_nav", 3);
  viewer.submit(hello.at("goals")[0][0], hello.at("goals")[0][1], hello.at("goals")[0][2], 1);
  std::vector<std::vector<float>> got;
  for (const Frame & f : viewer.drive())
    if (f.type == Type::State) got.push_back(f.blocks.at(0));
  ASSERT_GT(got.size(), 1000u);
  ASSERT_LE(got.size(), expected.size());
  expected.resize(got.size());
  EXPECT_EQ(got, expected) << "the same goal, seed and planner: the same run, whoever asks for it";
}

TEST(LivePlanner, WithoutAGoalTheRobotStands)
{
  Running r;
  Viewer viewer(r);
  const json hello = viewer.reset("v2_worker_crossing_nav");  // whose own goal is the client's to send
  viewer.control({{"cmd", "step"}, {"n", 200}});
  Frame f;
  for (int i = 0; i < 200; ++i) {
    ASSERT_TRUE(viewer.next_where([](const Frame & g) { return g.type != Type::Scan; }, f));
    ASSERT_EQ(f.type, Type::State) << "nothing but states and scans";
  }
  EXPECT_NEAR(f.blocks[0][0], hello.at("start").at(0).get<double>(), 2e-3);
  EXPECT_NEAR(f.blocks[0][1], hello.at("start").at(1).get<double>(), 2e-3);
  const json & c = f.header.at("controller");
  EXPECT_EQ(c.at("status"), "holding");
  EXPECT_EQ(c.at("goal_id"), 0);
  EXPECT_GT(c.at("scans").get<long>(), 30);
}

TEST(LivePlanner, EveryRequestIsAnswered)
{
  Running r;
  Viewer viewer(r);
  Frame f;
  viewer.submit(0.0, 0.0, 0.0, 1);
  ASSERT_TRUE(viewer.next_event("error", f)) << "before a run";
  const json hello = viewer.reset("v2_open_yard_nav");
  const double x = hello.at("start").at(0), y = hello.at("start").at(1);

  viewer.control({{"cmd", "cancel_goal"}});
  EXPECT_NE(viewer.ack().at("action"), "applied") << "there is none";
  for (const json & target : {json::array({1, 2}), json("there"), json::array({1, "a", 0}), json()}) {
    viewer.control({{"cmd", "submit_goal"}, {"target", target}});
    ASSERT_TRUE(viewer.next_event("error", f)) << target;
    EXPECT_NE(f.header.at("reason").get<std::string>().find("target"), std::string::npos);
  }
  // inside a wall of the building, and off the site
  for (const auto & [tx, ty] : std::vector<std::pair<double, double>>{{18.8, 11.25}, {500.0, 0.0}}) {
    viewer.submit(tx, ty, 0.0, 2);
    const json ack = viewer.ack();
    if (ack.at("action") == "accepted") {  // refused by the search then
      const std::vector<Frame> run = viewer.drive(60.0);
      ASSERT_FALSE(run.empty());
      EXPECT_EQ(run.back().header.at("event"), "failed") << tx;
      EXPECT_FALSE(run.back().header.at("reason").get<std::string>().empty());
    } else {
      EXPECT_EQ(ack.at("action"), "rejected") << tx;
      EXPECT_FALSE(ack.at("reason").get<std::string>().empty());
      EXPECT_FALSE(viewer.goal("rejected").is_null());
    }
  }
  // a second destination replaces the first, also before the robot has moved
  viewer.submit(x + 3.0, y, 0.0, 3);
  const json first = viewer.ack();
  EXPECT_EQ(first.at("action"), "accepted");
  viewer.submit(x + 2.0, y, 0.0, 4);
  const json second = viewer.ack();
  EXPECT_EQ(second.at("action"), "accepted");
  EXPECT_EQ(second.at("client_request"), 4);
  const json superseded = viewer.goal("superseded");
  EXPECT_EQ(superseded.at("goal_id"), first.at("goal_id"));
  EXPECT_EQ(viewer.goal("accepted").at("goal_id"), second.at("goal_id"));
  viewer.control({{"cmd", "cancel_goal"}});
  EXPECT_EQ(viewer.ack().at("action"), "applied");
  EXPECT_EQ(viewer.goal("canceled").at("goal_id"), second.at("goal_id"));
}

TEST(LivePlanner, AResetForgetsTheGoal)
{
  Running r;
  Viewer viewer(r);
  const json hello = viewer.reset("v2_open_yard_nav");
  viewer.submit(hello.at("goals")[0][0], hello.at("goals")[0][1], hello.at("goals")[0][2], 1);
  viewer.control({{"cmd", "step"}, {"n", 250}});
  Frame f;
  ASSERT_TRUE(viewer.next_of(Type::Plans, f, 30.0));
  viewer.reset("v2_open_yard_nav");
  viewer.control({{"cmd", "step"}, {"n", 50}});
  for (int i = 0; i < 50; ++i) {
    ASSERT_TRUE(viewer.next_where([](const Frame & g) { return g.type != Type::Scan; }, f));
    ASSERT_EQ(f.type, Type::State);
    EXPECT_EQ(f.header.at("controller").at("goal_id"), 0);
  }
}

TEST(LivePlanner, ALaterClientLearnsTheGoalTheRouteAndThePlan)
{
  Running r;
  std::string goal_frame, route_frame, plan_frame;
  const auto bytes = [](const Frame & f) { return tb::encode(f.type, f.header, f.blocks); };
  {
    Viewer viewer(r);
    const json hello = viewer.reset("v2_open_yard_nav");
    viewer.submit(hello.at("goals")[0][0], hello.at("goals")[0][1], hello.at("goals")[0][2], 1);
    viewer.control({{"cmd", "step"}, {"n", 300}});
    Frame f;
    for (int states = 0; states < 300;) {
      ASSERT_TRUE(viewer.next(f, 30.0));
      states += f.type == Type::State;
      if (f.type == Type::Goal) goal_frame = bytes(f);
      if (f.type == Type::Route) route_frame = bytes(f);
      if (f.type == Type::Plans) plan_frame = bytes(f);
    }
    while (viewer.next(f, 0.3))
      if (f.type == Type::Plans) plan_frame = bytes(f);
  }
  ASSERT_FALSE(plan_frame.empty());
  Viewer later(r);
  std::vector<std::string> got;
  Frame f;
  while (later.next(f, 1.0)) got.push_back(bytes(f));
  ASSERT_EQ(got.size(), 5u) << "the header, a State, and these";
  EXPECT_EQ(got[2], goal_frame);
  EXPECT_EQ(got[3], route_frame);
  EXPECT_EQ(got[4], plan_frame);

  later.control({{"cmd", "cancel_goal"}});
  EXPECT_EQ(later.goal("canceled").at("state"), "canceled");
  later.leave();
  Viewer last(r);
  std::vector<Frame> after;
  while (last.next(f, 1.0)) after.push_back(f);
  ASSERT_EQ(after.size(), 3u) << "the header, a State and the goal's end: its route and plan are gone";
  EXPECT_EQ(after[2].header.at("event"), "canceled");
  EXPECT_EQ(after[1].header.at("controller").at("holding"), true);
  EXPECT_EQ(after[1].header.at("controller").at("following"), false);
}

TEST(LivePlanner, ThePalletIsFoundThroughTheLidarAndTheRoutePlannedAgain)
{
  Running r;
  Viewer viewer(r);
  const json hello = viewer.reset("v2_unknown_pallet_nav");
  viewer.submit(hello.at("goals")[0][0], hello.at("goals")[0][1], hello.at("goals")[0][2], 1);
  long most = 0;
  std::string end;
  std::vector<Frame> routes;
  Frame state;
  state.header = {{"t", 0.0}};
  state.blocks = {{hello.at("start").at(0).get<float>(), hello.at("start").at(1).get<float>()}};
  for (const Frame & f : viewer.drive()) {
    if (f.type == Type::State) {
      most = std::max(most, f.header.at("controller").at("perceived_boxes").get<long>());
      EXPECT_EQ(f.header.at("contacts"), 0);
      state = f;
    } else if (f.type == Type::Goal) {
      end = f.header.at("event");
      if (end != "accepted") {
        EXPECT_EQ(f.header.at("t"), state.header.at("t")) << end << ": the time of the cycle it happened in";
      }
    } else if (f.type == Type::Route) {
      EXPECT_EQ(f.header.at("t"), state.header.at("t"));
      const auto & poses = f.blocks.at(0);
      ASSERT_GE(poses.size(), 6u);
      EXPECT_LT(std::hypot(poses[0] - state.blocks[0][0], poses[1] - state.blocks[0][1]), 0.3) << "from where the robot is";
      EXPECT_NEAR(poses[poses.size() - 3], hello.at("goals")[0][0].get<double>(), 0.15);
      routes.push_back(f);
    }
  }
  EXPECT_GT(most, 0);
  EXPECT_EQ(end, "reached");
  ASSERT_GE(routes.size(), 2u) << "through the pallet, then around it";
  EXPECT_NE(routes[0].blocks, routes[1].blocks);
  EXPECT_LT(routes[0].header.at("route_id"), routes[1].header.at("route_id"));
}

TEST(LivePlanner, ADestinationWhereTheRobotStandsHasNoRouteToShow)
{
  Running r;
  Viewer viewer(r);
  const json hello = viewer.reset("v2_open_yard_nav");
  viewer.submit(hello.at("start")[0], hello.at("start")[1], hello.at("start")[2], 1);
  const std::vector<Frame> run = viewer.drive(30.0);
  ASSERT_FALSE(run.empty());
  EXPECT_EQ(run.back().header.at("event"), "reached");
  for (const Frame & f : run) {
    if (f.type == Type::Route) {
      EXPECT_GE(f.blocks.at(0).size(), 3u) << "a route has poses";
    }
    if (f.type == Type::Prediction) {
      EXPECT_GE(f.blocks.at(0).size(), 9u) << "a plan has states";
    }
  }
}

TEST(LivePlanner, TheMpcAloneSendsNoPlans)
{
  Running r(wt::parse_serve_arguments({"--port", "0", "--mpc-only", "--no-perception"}));
  Viewer viewer(r);
  const json hello = viewer.reset("v2_open_yard_nav");
  const json & capabilities = hello.at("controller").at("capabilities");
  EXPECT_EQ(std::find(capabilities.begin(), capabilities.end(), "plans"), capabilities.end());
  EXPECT_EQ(hello.at("lidar"), false);
  viewer.submit(hello.at("goals")[0][0], hello.at("goals")[0][1], hello.at("goals")[0][2], 1);
  const std::vector<Frame> run = viewer.drive();
  ASSERT_FALSE(run.empty());
  EXPECT_EQ(run.back().header.at("event"), "reached");
  EXPECT_EQ(first_of(run, Type::Plans), nullptr);
  EXPECT_EQ(first_of(run, Type::Scan), nullptr);
  EXPECT_NE(first_of(run, Type::Prediction), nullptr);
}

TEST(Serve, ParsesItsArguments)
{
  const wt::ServeArguments none = wt::parse_serve_arguments({});
  EXPECT_EQ(none.live.port, 7700);
  EXPECT_FALSE(none.live.any_address);
  EXPECT_EQ(none.live.mode, tb::PlantMode::Realistic);
  EXPECT_TRUE(none.live.lidar);
  EXPECT_TRUE(none.live.log.empty());
  EXPECT_TRUE(none.planner.medium);
  EXPECT_TRUE(none.planner.perception);
  EXPECT_TRUE(none.planner.stop_check);
  EXPECT_FALSE(none.planner.tracking_model.empty()) << "the test bed's";
  const wt::ServeArguments all = wt::parse_serve_arguments(
    {"--port", "7701", "--any-address", "--catalog", "c.yaml", "--mode", "ideal", "--mpc-only", "--no-perception",
     "--no-stop-check", "--mpc-config", "", "--tracking-model", "none", "--log", "run.mmlog"});
  EXPECT_EQ(all.live.port, 7701);
  EXPECT_TRUE(all.live.any_address);
  EXPECT_EQ(all.live.catalog, "c.yaml");
  EXPECT_EQ(all.live.mode, tb::PlantMode::Ideal);
  EXPECT_FALSE(all.live.lidar);
  EXPECT_EQ(all.live.log, "run.mmlog");
  EXPECT_FALSE(all.planner.medium);
  EXPECT_FALSE(all.planner.perception);
  EXPECT_FALSE(all.planner.stop_check);
  EXPECT_EQ(all.planner.tracking_model, "none");
  for (const std::vector<std::string> & wrong : std::vector<std::vector<std::string>>{
         {"--port"}, {"--port", "70000"}, {"--port", "x"}, {"--mode", "fast"}, {"--scenario", "v2_open_yard_nav"}, {"x"}})
    EXPECT_THROW(wt::parse_serve_arguments(wrong), std::invalid_argument) << wrong.front();
}
