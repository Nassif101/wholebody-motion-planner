#include "wholebody/planner/setup.hpp"

#include <fstream>
#include <sstream>
#include <stdexcept>

#include "wholebody/medium/dense_qp.hpp"
#include "wholebody/mpc/payload.hpp"

namespace wholebody::planner
{
namespace
{
// The file's text (std::runtime_error naming a file that cannot be read).
std::string read_text_file(const std::string & path)
{
  std::ifstream stream(path);
  if (!stream) throw std::runtime_error("cannot read " + path);
  std::stringstream buffer;
  buffer << stream.rdbuf();
  return buffer.str();
}
}  // namespace

Setup::Setup(medium::MediumConfig config, const std::string & robot_dir, const std::string & envelope_yaml)
: config_(std::move(config))
{
  urdf_ = read_text_file(robot_dir + "/mobile_manipulator.urdf");
  payload_ = Json::parse(read_text_file(robot_dir + "/payload.json"));
  primitives_ = hull_footprint::load_primitives(urdf_, mpc::payload_from_json(payload_));
  limits_ = mpc::load_limits(envelope_yaml, urdf_);
  statics_ = std::make_shared<const mpc::GeneratedStaticTorque>();
  for (const auto & item : payload_.at("poses_rad").items()) {
    Joints q;
    for (int i = 0; i < 6; ++i) q(i) = item.value().at(i).get<double>();
    poses_[item.key()] = q;
  }
}

medium::MediumPlanner Setup::planner() const
{
  medium::MediumProblem problem(config_, limits_, primitives_, mpc::CollisionConfig{}, statics_, poses_.at("carry"));
  return medium::MediumPlanner(std::move(problem),
                               medium::make_dense_solver(config_.qp_backend, medium::DenseQpOptions{config_.qp_tolerance}),
                               poses_, primitives_.back().dims);
}
}  // namespace wholebody::planner
