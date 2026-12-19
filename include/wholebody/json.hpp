#pragma once
// The JSON type of the planner's configuration and records: nlohmann's, keys in file order.
#include <nlohmann/json.hpp>

namespace wholebody
{
using Json = nlohmann::ordered_json;
}  // namespace wholebody
