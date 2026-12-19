// The planner makes the decisions of the framework it was taken from. A run of that framework on mujoco-site-testbed's
// realistic plant was recorded (test/data/reference: the robot's side every cycle, every command and the arm trajectory
// in effect after it, the goal events); replayed here cycle by cycle, with the robot's side as recorded, the planner
// sends every command within 1e-6 and makes the same goal events at the same times. A recording of a run with the
// lidar also has every scan (a .scans file beside it, too large to ship: WHOLEBODY_REFERENCE_DIR names a directory of
// recordings to replay instead of the shipped one).
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <vector>

#include "wholebody/json.hpp"
#include "wholebody/paths.hpp"
#include "wholebody/planner.hpp"

namespace wb = wholebody;
namespace fs = std::filesystem;
using wb::planner::GoalEventKind;

namespace
{
constexpr double kTolerance = 1e-6;

// The header (scenario, goal, timeout, extra boxes, goal events) and the binary data (its layout in the header).
struct Reference
{
  explicit Reference(const fs::path & header_file)
  : header(wb::Json::parse(std::ifstream(header_file))), cycles(header.at("cycles").get<std::size_t>())
  {
    std::ifstream in(fs::path(header_file).replace_extension(".bin"), std::ios::binary);
    data.resize(cycles * 18 + (cycles - 1) * 17);
    in.read(reinterpret_cast<char *>(data.data()), static_cast<std::streamsize>(data.size() * sizeof(double)));
    if (!in) throw std::runtime_error("reference: cannot read the data of " + header_file.string());
    if (perceived()) {
      scans.open(fs::path(header_file).replace_extension(".scans"), std::ios::binary);
      if (!scans) throw std::runtime_error("reference: no scans beside " + header_file.string());
    }
  }
  const double * robot(std::size_t k) const { return &data[k * 18]; }
  const double * step(std::size_t k) const { return &data[cycles * 18 + k * 17]; }
  bool perceived() const { return header.value("perceived", false); }

  wb::Json header;
  std::size_t cycles;
  std::vector<double> data;
  mutable std::ifstream scans;  // read in order, once
};

template <typename T>
T get(std::ifstream & in)
{
  T value{};
  in.read(reinterpret_cast<char *>(&value), sizeof(T));
  return value;
}

// The recorded robot: its side as recorded, cycle by cycle; each command compared with the recorded one.
class ReplayRobot : public wb::Robot
{
public:
  explicit ReplayRobot(const Reference & r) : r_(r) { load(); }
  double time() const override { return static_cast<double>(10 * k_) * 0.002; }  // the plant's clock: 2 ms steps
  const wb::mpc::State & state() const override { return x_; }
  const wb::mpc::Control & executed() const override { return executed_; }
  bool at_rest() const override { return rest_; }
  bool follows_arm_trajectories() const override { return true; }
  void step(const wb::RobotCommand & c, double /*dt*/) override
  {
    if (k_ + 1 >= r_.cycles) {
      ++overrun;
      return;
    }
    const double * s = r_.step(k_);
    double d = std::max(std::abs(c.v - s[0]), std::abs(c.omega - s[1]));
    if (!c.arm_trajectory) {
      if (s[3] != 0.0) d = std::max(d, 1.0);  // the recording had a trajectory
    } else {
      const auto & a = *c.arm_trajectory;
      std::vector<double> sums(13, 0.0);
      for (const auto & p : a.points) {
        sums[0] += p.t;
        for (int i = 0; i < 6; ++i) {
          sums[1 + i] += p.q(i);
          sums[7 + i] += p.v(i);
        }
      }
      d = std::max(d, std::abs(a.start_time - s[2]));
      if (static_cast<double>(a.points.size()) != s[3]) d = std::max(d, 1.0);
      for (int i = 0; i < 13; ++i) d = std::max(d, std::abs(sums[i] - s[4 + i]));
    }
    worst = std::max(worst, d);
    if (d > kTolerance && first_difference < 0) first_difference = static_cast<long>(k_);
    ++k_;
    load();
  }
  // The scans the recorded run took in this cycle (the header's layout).
  std::vector<wb::routing::LidarObservation> take_scans() override
  {
    std::vector<wb::routing::LidarObservation> out;
    std::ifstream & in = r_.scans;
    while (in.is_open()) {
      if (!next_scan_) {
        const auto cycle = get<std::uint64_t>(in);
        if (!in) break;  // the last scan was taken
        next_scan_ = cycle;
      }
      if (*next_scan_ > k_) break;
      next_scan_.reset();
      wb::routing::LidarObservation o;
      o.scan = get<std::uint64_t>(in);
      o.t_start = get<double>(in);
      o.t_end = get<double>(in);
      o.t_received = get<double>(in);
      o.rays = static_cast<int>(get<std::int64_t>(in));
      o.batches.resize(get<std::uint64_t>(in));
      o.points.resize(get<std::uint64_t>(in));
      for (auto & b : o.batches) {
        b.t = get<double>(in);
        b.first_point = get<std::uint64_t>(in);
        b.points = get<std::uint64_t>(in);
        wb::routing::SensorPose & s = b.sensor;
        wb::routing::Pose2 & base = b.robot.base;
        for (double * v : {&s.x, &s.y, &s.z, &s.qw, &s.qx, &s.qy, &s.qz, &base.x, &base.y, &base.yaw})
          *v = get<double>(in);
        for (double & v : b.robot.q) v = get<double>(in);
      }
      in.read(reinterpret_cast<char *>(o.points.data()),
              static_cast<std::streamsize>(o.points.size() * sizeof(o.points[0])));
      if (!in) throw std::runtime_error("reference: the scans end inside a scan");
      ++scans;
      out.push_back(std::move(o));
    }
    return out;
  }
  std::size_t cycle() const { return k_; }

  double worst = 0.0;
  long first_difference = -1, overrun = 0, scans = 0;

private:
  void load()
  {
    const double * s = r_.robot(k_);
    for (int i = 0; i < 9; ++i) x_(i) = s[i];
    for (int i = 0; i < 8; ++i) executed_(i) = s[9 + i];
    rest_ = s[17] != 0.0;
  }
  const Reference & r_;
  std::size_t k_ = 0;
  std::optional<std::uint64_t> next_scan_;  // the cycle of the scan that is read next
  wb::mpc::State x_;
  wb::mpc::Control executed_;
  bool rest_ = false;
};

// Whether this build rounds as the recording's did: a Release build by GCC on aarch64, which fuses a * b + c into one
// rounding (the probe catches flags that turn the fusing off). A build that rounds otherwise (x86-64; aarch64 without
// fused multiply-adds; another compiler) differs in the last bits, and the first medium-horizon plan then resolves a
// near-tie between seeds the other way (cycle 17 of door B); a Debug build diverges at the same cycle. The other build
// types are unverified and skip too: the replay holds for the recording's arithmetic only.
bool rounds_as_the_recording()
{
#if defined(__aarch64__) && defined(__GNUC__) && !defined(__clang__) && RELEASE_BUILD
  volatile double a = 1.0 + std::ldexp(1.0, -30), b = 1.0 - std::ldexp(1.0, -30), c = -1.0;
  const double x = a, y = b, z = c;
  return x * y + z != 0.0;  // fused: -2^-60; rounded twice: 0
#else
  return false;
#endif
}

// The goal event names of the recordings
std::string name_of(GoalEventKind kind)
{
  switch (kind) {
    case GoalEventKind::Queued: return "goal_scheduled";
    case GoalEventKind::Accepted: return "goal_accepted";
    case GoalEventKind::Rejected: return "goal_rejected";
    case GoalEventKind::Superseded: return "goal_superseded";
    case GoalEventKind::ReplanRequested: return "replan_requested";
    case GoalEventKind::RouteAccepted: return "route_accepted";
    case GoalEventKind::Reached: return "goal_reached";
    case GoalEventKind::Failed: return "failed";
    case GoalEventKind::TimedOut: return "timeout";
    case GoalEventKind::Canceled: return "goal_canceled";
    case GoalEventKind::Reset: return "planner_reset";
    case GoalEventKind::EnvironmentChanged: return "routing_environment_changed";
    case GoalEventKind::Blocked: return "blocked";
  }
  return "goal_event";
}

void replay(const fs::path & file)
{
  SCOPED_TRACE(file.filename().string());
  const Reference r(file);
  const auto & h = r.header;
  // the planner's configuration of the recorded runs: its defaults (the perception on, which without a lidar gets no
  // scan), the stop check as recorded (on), the test bed's tracking model with its turn-gain correction, a 45 s
  // stall, the scenario's timeout
  wb::PlannerConfig config;
  config.tracking_model = wb::share_dir() + "/config/tracking_model.yaml";
  config.turn_gain_correction = true;
  config.stall_s = 45.0;
  config.stop_check = h.value("stop_check", true);
  config.goal_timeout_s = h.at("timeout_s").get<double>();
  // what it knew: the site's boxes, the scenario's boxes (with a lidar: those on the map) and the site's map
  wb::KnownMap map;
  map.boxes = wb::load_boxes(std::string(MPC_TEST_DATA) + "/site_v2.boxes.yaml");
  ASSERT_EQ(map.boxes.size(), h.at("site_boxes").get<std::size_t>());
  for (const auto & b : h.at("boxes")) {
    if (r.perceived() && !b.value("known", true)) continue;
    const auto c = b.at("center").get<std::vector<double>>(), s = b.at("size").get<std::vector<double>>();
    map.boxes.push_back({b.at("name").get<std::string>(), {c[0], c[1], c[2]}, {s[0], s[1], s[2]}, b.at("yaw").get<double>(),
                         b.at("roll").get<double>(), b.at("pitch").get<double>()});
  }
  map.route_map = std::string(ROUTING_TEST_DATA) + "/site_map.yaml";
  map.route_map_boxes = h.at("site_boxes").get<std::size_t>();

  ReplayRobot robot(r);
  wb::Planner planner(config, map, robot);
  const auto g = h.at("goal").get<std::vector<double>>();
  ASSERT_EQ(planner.submit_goal({g[0], g[1], g[2]}).action, wb::planner::GoalAction::Accepted);
  std::vector<wb::planner::GoalEvent> events = planner.take_goal_events();
  // until the goal ends; the cycle that judges it reached sends the executor's hold, one step beyond the recording
  while (planner.step() && robot.overrun == 0) {
    for (auto & e : planner.take_goal_events()) events.push_back(std::move(e));
  }
  for (auto & e : planner.take_goal_events()) events.push_back(std::move(e));

  EXPECT_EQ(robot.cycle() + 1, r.cycles) << "the recorded steps, all of them";
  EXPECT_EQ(robot.overrun, 1) << "the hold of the cycle that ends the goal, and no more";
  EXPECT_LE(robot.worst, kTolerance) << "the first command that differs: cycle " << robot.first_difference;
  EXPECT_EQ(robot.scans, h.value("scans", 0L)) << "every recorded scan was taken";
  const auto & recorded = h.at("events");
  ASSERT_EQ(events.size(), recorded.size());
  for (std::size_t i = 0; i < events.size(); ++i) {
    EXPECT_EQ(name_of(events[i].kind), recorded[i].at("event").get<std::string>()) << i;
    EXPECT_NEAR(events[i].applied_at, recorded[i].at("applied_at").get<double>(), 1e-9) << i;
    EXPECT_EQ(events[i].reason, recorded[i].at("reason").get<std::string>()) << i;
  }
}
}  // namespace

TEST(Reference, ReproducesTheRecordedCommands)
{
  if (!rounds_as_the_recording())
    GTEST_SKIP() << "the replay is verified for a Release build by GCC on aarch64 with fused multiply-adds only";
  const char * other = std::getenv("WHOLEBODY_REFERENCE_DIR");
  std::vector<fs::path> files;
  for (const auto & entry : fs::directory_iterator(other && *other ? other : REFERENCE_DATA))
    if (entry.path().extension() == ".json") files.push_back(entry.path());
  std::sort(files.begin(), files.end());
  ASSERT_FALSE(files.empty());
  for (const auto & file : files) replay(file);
}
