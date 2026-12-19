#pragma once
#include <filesystem>
#include "wholebody/routing/grid.hpp"
namespace wholebody::routing
{
GridSnapshot load_map(const std::filesystem::path & yaml_path, InflationParameters inflation = {});
}  // namespace wholebody::routing
