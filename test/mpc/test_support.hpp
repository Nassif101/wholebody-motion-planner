#pragma once
// Shared fixtures of the MPC tests that run closed loops on the installed robot description,
// payload, operating envelope and MPC configuration (test_formulation, test_controller).
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "wholebody/mpc/payload.hpp"
#include "wholebody/paths.hpp"

#include "hull_footprint/robot_model.hpp"
#include "wholebody/mpc/collision.hpp"
#include "wholebody/mpc/formulation.hpp"
#include "wholebody/mpc/osqp_solver.hpp"
#include "wholebody/mpc/world.hpp"
#include "wholebody/known_map.hpp"

namespace mpc_test
{
using namespace wholebody::mpc;
using Joints = Eigen::Matrix<double, 6, 1>;

inline std::string read_file(const std::string & path)
{
  std::ifstream stream(path);
  std::stringstream buffer;
  buffer << stream.rdbuf();
  return buffer.str();
}

inline std::string share() { return wholebody::share_dir(); }

inline const Json & payload()
{
  static const Json json = Json::parse(read_file(share() + "/robot/payload.json"));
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

inline const Limits & limits()
{
  static const Limits instance =
    load_limits(share() + "/config/operating_envelope.yaml", urdf());
  return instance;
}

inline const MpcConfig & config()
{
  static const MpcConfig instance = load_mpc_config(share() + "/config/wholebody_mpc.yaml");
  return instance;
}

inline OsqpOptions solver_options()
{
  OsqpOptions options;
  options.eps_abs = options.eps_rel = config().solver_eps;
  options.max_iter = config().solver_max_iter;
  return options;
}

inline Formulation formulation() { return Formulation(config().horizon, config().dt, limits(), config().weights); }

inline const PostureTargets & posture()
{
  static const PostureTargets targets = posture_targets(payload());
  return targets;
}

inline State state(double x, double y, double yaw, const Joints & q)
{
  State s;
  s << x, y, yaw, q;
  return s;
}

inline World world_of(const std::vector<wholebody::Box> & boxes)
{
  World world;
  world.set_static(boxes);
  return world;
}
}  // namespace mpc_test
