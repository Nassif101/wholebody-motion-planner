#include "wholebody/mpc/payload.hpp"

namespace wholebody::mpc
{
namespace
{
Eigen::Vector3d vector3(const nlohmann::ordered_json & value)
{
  return {value.at(0).get<double>(), value.at(1).get<double>(), value.at(2).get<double>()};
}
}  // namespace

hull_footprint::Payload payload_from_json(const nlohmann::ordered_json & payload_file)
{
  const auto & payload = payload_file.at("payload");
  return {"tool0", vector3(payload.at("dimensions_tool_ros_m")), vector3(payload.at("com_tool_ros_m"))};
}

}  // namespace wholebody::mpc
