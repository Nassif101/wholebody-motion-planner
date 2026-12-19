// The robot the planner plans for is the robot the test bed simulates: the same URDF and payload file, and a plant that
// sees the robot touching itself where the MPC's collision model does (robot geoms collide only through the model's
// explicit pairs: the panel against the MPC's self links, the arm links that can swing down against the base).
#include <gtest/gtest.h>

#include <algorithm>
#include <fstream>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <site_testbed/paths.hpp>
#include <site_testbed/plant.hpp>
#include <site_testbed/scenario.hpp>

#include "hull_footprint/robot_model.hpp"
#include "wholebody/json.hpp"
#include "wholebody/mpc/collision.hpp"
#include "wholebody/mpc/formulation.hpp"
#include "wholebody/mpc/payload.hpp"
#include "wholebody/paths.hpp"

namespace tb = site_testbed;
namespace mpc = wholebody::mpc;

namespace
{
std::string read(const std::string & path)
{
  std::ifstream in(path, std::ios::binary);
  std::stringstream text;
  text << in.rdbuf();
  return text.str();
}

const tb::RobotProfile & profile()
{
  static const tb::RobotProfile instance = tb::load_profile(tb::data_dir() + "/robot/profile.yaml");
  return instance;
}
// The MPC's collision model with its self links (wholebody_mpc.yaml collision.self_links)
mpc::CollisionModel mpc_model()
{
  const std::string urdf = read(wholebody::share_dir() + "/robot/mobile_manipulator.urdf");
  const auto payload = wholebody::Json::parse(read(wholebody::share_dir() + "/robot/payload.json"));
  mpc::CollisionConfig config;
  config.self_rows = true;
  config.self_links = {"forearm_link", "shoulder_pan_link", "upper_arm_link", "wrist_1_link"};
  return mpc::CollisionModel(hull_footprint::load_primitives(urdf, mpc::payload_from_json(payload)), config);
}
const tb::Pose2 kYard{-5.0, -5.5, 0.0};  // the open delivery yard: nothing within 3 m

bool robot(const std::string & geom) { return geom.rfind("robot/", 0) == 0; }
// The robot-robot contacts of the plant reset at q.
std::vector<tb::Contact> self_contacts(tb::Plant & plant, const tb::Vec6 & q)
{
  plant.reset({}, kYard, q, 1);
  std::vector<tb::Contact> out;
  for (const auto & c : plant.ground_truth().contacts)
    if (robot(c.robot_geom) && robot(c.other_geom)) out.push_back(c);
  return out;
}
const double kLo[6] = {-2.9, -1.7, -2.3, -3.1, -2.0, -3.1}, kHi[6] = {2.9, 1.7, 2.3, 3.1, 1.7, 3.1};
}  // namespace

TEST(RobotFiles, EqualTheTestBeds)
{
  for (const char * name : {"mobile_manipulator.urdf", "payload.json"}) {
    const std::string planner = read(wholebody::share_dir() + "/robot/" + name);
    ASSERT_FALSE(planner.empty()) << name;
    EXPECT_EQ(planner, read(site_testbed::data_dir() + "/robot/" + name)) << name;
  }
  // the routing tests' copy of the site's map
  const std::string map = read(std::string(ROUTING_TEST_DATA) + "/site_map.pgm");
  ASSERT_FALSE(map.empty());
  EXPECT_EQ(map, read(site_testbed::data_dir() + "/sites/construction_site_v2/map.pgm"));
}

TEST(RobotFiles, EnvelopeDelayEqualsTheTestBeds)
{
  // the stop check sweeps a command for the delay the test bed's robot gives it: the larger of the base's and the arm's
  const wholebody::mpc::Limits limits =
    wholebody::mpc::load_limits(wholebody::share_dir() + "/config/operating_envelope.yaml",
                                read(wholebody::share_dir() + "/robot/mobile_manipulator.urdf"));
  EXPECT_DOUBLE_EQ(limits.command_delay_s, std::max(profile().base_command_delay_s, profile().arm_command_delay_s));
}

TEST(RobotFiles, QualifiedPosesAreContactFree)
{
  tb::Plant plant(profile(), tb::site_model_path("construction_site_v2"), tb::PlantMode::Ideal);
  ASSERT_GE(profile().poses.size(), 5u);
  for (const auto & [name, q] : profile().poses) {
    const auto contacts = self_contacts(plant, q);
    EXPECT_TRUE(contacts.empty()) << name << ": "
                                  << (contacts.empty() ? "" : contacts.front().robot_geom + " / " + contacts.front().other_geom);
    EXPECT_GT(plant.ground_truth().min_self_clearance_m, 0.0) << name;
  }
}

TEST(RobotFiles, ThePanelInAnArmLinkIsAContact)
{
  // a pose where the MPC's own model has the panel 2 cm or more inside one of its self links (a seeded search)
  const mpc::CollisionModel model = mpc_model();
  std::mt19937 rng(5);
  mpc::State x = mpc::State::Zero();
  std::optional<mpc::NearestPair> inside;
  for (int k = 0; k < 20000 && !inside; ++k) {
    for (int j = 0; j < 6; ++j) x(3 + j) = std::uniform_real_distribution<double>(kLo[j], kHi[j])(rng);
    const auto self = model.nearest_self(x);
    if (self && self->distance < -0.02) inside = self;
  }
  ASSERT_TRUE(inside.has_value()) << "no such pose found";
  tb::Plant plant(profile(), tb::site_model_path("construction_site_v2"), tb::PlantMode::Ideal);
  const auto contacts = self_contacts(plant, x.tail<6>());
  ASSERT_FALSE(contacts.empty()) << "the panel inside " << inside->obstacle << " (" << inside->distance << " m) is no contact";
  const std::string link = "robot/" + inside->obstacle.substr(0, inside->obstacle.size() - std::string("_link").size()) + "_collision";
  EXPECT_TRUE(std::any_of(contacts.begin(), contacts.end(), [&](const tb::Contact & c) {
    return (c.robot_geom == "robot/panel" && c.other_geom == link) || (c.robot_geom == link && c.other_geom == "robot/panel");
  })) << link;
  EXPECT_LT(plant.ground_truth().min_self_clearance_m, 0.0);
}

TEST(RobotFiles, AnArmLinkInTheBaseIsAContact)
{
  // some pose drives a distal arm link into a base geom; the plant must report it (a seeded search over the bounds)
  tb::Plant plant(profile(), tb::site_model_path("construction_site_v2"), tb::PlantMode::Ideal);
  std::mt19937 rng(11);
  const std::vector<std::string> base = {"robot/base_chassis_collision", "robot/arm_mount_collision",
                                         "robot/front_left_wheel_collision", "robot/front_right_wheel_collision",
                                         "robot/rear_left_wheel_collision", "robot/rear_right_wheel_collision"};
  const auto is_base = [&](const std::string & g) { return std::find(base.begin(), base.end(), g) != base.end(); };
  bool found = false;
  for (int k = 0; k < 400 && !found; ++k) {
    tb::Vec6 q;
    for (int j = 0; j < 6; ++j) q(j) = std::uniform_real_distribution<double>(kLo[j], kHi[j])(rng);
    for (const auto & c : self_contacts(plant, q))
      found |= c.robot_geom != "robot/panel" && c.other_geom != "robot/panel" && (is_base(c.robot_geom) != is_base(c.other_geom));
  }
  EXPECT_TRUE(found) << "no arm-against-base contact in 400 random poses";
}
