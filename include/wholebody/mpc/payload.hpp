#pragma once
// The carried panel from the robot's payload.json, as the geometry library takes it.
#include <nlohmann/json.hpp>

#include "hull_footprint/robot_model.hpp"

namespace wholebody::mpc
{
// The panel box rigidly attached to tool0: its size (payload.dimensions_tool_ros_m) and centre (payload.com_tool_ros_m)
// in tool0. Throws nlohmann::json::exception for a missing key.
hull_footprint::Payload payload_from_json(const nlohmann::ordered_json & payload_file);
}  // namespace wholebody::mpc
