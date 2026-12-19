#pragma once
// The route planner's inputs: the occupancy grid of the known map, the motion primitives, the search footprint, the
// costmap's settings and Smac Lattice's parameters (config/routing.yaml).
#include <memory>
#include <string>
#include <vector>

#include "wholebody/json.hpp"
#include "wholebody/known_map.hpp"
#include "wholebody/routing/footprint.hpp"
#include "wholebody/routing/primitives.hpp"
#include "wholebody/routing/smac/costmap.hpp"
#include "wholebody/routing/smac/planner.hpp"

namespace wholebody::planner
{
struct RoutingInputs
{
  std::shared_ptr<const routing::GridSnapshot> grid;
  std::shared_ptr<const routing::PrimitiveSet> primitives;
  // The validation pass's footprint: the hull with the geometric padding only, the same polygon as costmap_footprint
  // (Smac pads the latter by the costmap's footprint padding for its own pose checks).
  routing::Polygon footprint;
  routing::Polygon costmap_footprint;
  routing::smac::CostmapSettings costmap;  // footprint padding and the inflation layer's settings
  std::string primitive_path;
  routing::smac::LatticeSettings lattice;  // with lattice_filepath set to primitive_path
};

// From `routing_yaml` (config/routing.yaml; std::runtime_error naming the file and the key for an unknown key or a
// missing one), the robot (`urdf`, the payload file) and the known map:
// - `known.route_map` given (a map YAML of a trinary PGM at 0.05 m): that grid, holding the first
//   `known.route_map_boxes` boxes already; the others are rasterized into it;
// - empty: an empty grid over the boxes' extent plus 2 m at 0.05 m, every box rasterized into it.
// Only boxes that reach into the 0.02-0.60 m height band mark cells (a box above it is overhead, not an obstacle to
// the base); a tilted box marks its outline inside the band. `primitive_path` empty: share_dir()'s diff_5cm.json.
RoutingInputs load_routing_inputs(const std::string & routing_yaml, const std::string & urdf, const Json & payload,
                                  const KnownMap & known, const std::string & primitive_path = "");
}  // namespace wholebody::planner
