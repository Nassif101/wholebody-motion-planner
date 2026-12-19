#pragma once
// Test helpers of the medium layer: the installed robot description, payload, envelope and a problem on a route.
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "wholebody/mpc/payload.hpp"
#include "wholebody/paths.hpp"

#include "hull_footprint/projection.hpp"
#include "wholebody/medium/problem.hpp"
#include "wholebody/known_map.hpp"

namespace medium_test
{
namespace medium = wholebody::medium;
namespace mpc = wholebody::mpc;
namespace wb = wholebody;
using Joints = medium::Joints;

inline std::string read_file(const std::string & path)
{
  std::ifstream stream(path);
  std::stringstream buffer;
  buffer << stream.rdbuf();
  return buffer.str();
}

inline std::string share() { return wholebody::share_dir(); }

inline const wb::Json & payload()
{
  static const wb::Json json = wb::Json::parse(read_file(share() + "/robot/payload.json"));
  return json;
}

inline const std::string & urdf()
{
  static const std::string text = read_file(share() + "/robot/mobile_manipulator.urdf");
  return text;
}

inline const std::vector<hull_footprint::Primitive> & primitives()
{
  static const auto instance =
    hull_footprint::load_primitives(urdf(), wholebody::mpc::payload_from_json(payload()));
  return instance;
}

inline const mpc::Limits & limits()
{
  static const mpc::Limits instance =
    mpc::load_limits(share() + "/config/operating_envelope.yaml", urdf());
  return instance;
}

inline std::shared_ptr<const mpc::StaticTorque> statics()
{
  static const auto instance = std::make_shared<const mpc::GeneratedStaticTorque>();  // as the planner's
  return instance;
}

inline Joints pose(const std::string & name)
{
  Joints q;
  for (int i = 0; i < 6; ++i) q(i) = payload().at("poses_rad").at(name).at(i).get<double>();
  return q;
}

inline medium::MediumProblem problem(medium::MediumConfig config = {})
{
  return medium::MediumProblem(config, limits(), primitives(), mpc::CollisionConfig{}, statics(), pose("carry"));
}

inline mpc::World world_of(const std::vector<wb::Box> & boxes)
{
  mpc::World world;
  world.set_static(boxes);
  return world;
}

inline mpc::State state(double x, double y, double yaw, const Joints & q)
{
  mpc::State s;
  s << x, y, yaw, q;
  return s;
}

// A straight route along +x from (x0, y) to (x1, y).
inline mpc::Route straight_route(double x0, double x1, double y = 0.0)
{
  return mpc::Route({Eigen::Vector2d(x0, y), Eigen::Vector2d(x1, y)});
}
}  // namespace medium_test
