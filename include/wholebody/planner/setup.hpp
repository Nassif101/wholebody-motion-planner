#pragma once
// The planner's common setup: the robot (URDF, payload file, collision primitives, limits, named poses) and medium
// planners built from one configuration.
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "hull_footprint/robot_model.hpp"
#include "wholebody/json.hpp"
#include "wholebody/medium/planner.hpp"
#include "wholebody/mpc/formulation.hpp"
#include "wholebody/mpc/statics.hpp"

namespace wholebody::planner
{
class Setup
{
public:
  using Joints = medium::Joints;
  // `robot_dir` holds mobile_manipulator.urdf and payload.json; `envelope_yaml` the operating envelope (load_limits).
  Setup(medium::MediumConfig config, const std::string & robot_dir, const std::string & envelope_yaml);
  medium::MediumPlanner planner() const;
  const medium::MediumConfig & config() const { return config_; }
  const std::string & urdf() const { return urdf_; }
  const Json & payload() const { return payload_; }
  const std::vector<hull_footprint::Primitive> & primitives() const { return primitives_; }
  const mpc::Limits & limits() const { return limits_; }
  const std::map<std::string, Joints> & poses() const { return poses_; }

private:
  medium::MediumConfig config_;
  std::string urdf_;
  Json payload_;
  std::vector<hull_footprint::Primitive> primitives_;
  mpc::Limits limits_;
  std::shared_ptr<const mpc::StaticTorque> statics_;
  std::map<std::string, Joints> poses_;
};
}  // namespace wholebody::planner
