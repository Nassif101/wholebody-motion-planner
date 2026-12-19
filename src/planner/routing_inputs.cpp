#include "wholebody/planner/routing_inputs.hpp"

#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <limits>
#include <set>
#include <stdexcept>
#include <vector>

#include <Eigen/Core>

#include "hull_footprint/polygon_ops.hpp"
#include "hull_footprint/projection.hpp"
#include "wholebody/mpc/payload.hpp"
#include "wholebody/paths.hpp"
#include "wholebody/routing/map_io.hpp"
#include "wholebody/routing/search.hpp"

namespace wholebody::planner
{
namespace
{
namespace mr = wholebody::routing;
namespace fs = std::filesystem;

bool intersects(const mr::Polygon & polygon, double x0, double y0, double x1, double y1)
{
  const double cx=(x0+x1)*0.5, cy=(y0+y1)*0.5, hx=(x1-x0)*0.5, hy=(y1-y0)*0.5;
  const auto separated=[&](double nx,double ny) {
    double lo=std::numeric_limits<double>::infinity(), hi=-lo;
    for (const auto & p:polygon) {
      const double v=nx*(p.x-cx)+ny*(p.y-cy);
      lo=std::min(lo,v); hi=std::max(hi,v);
    }
    const double reach=std::abs(nx)*hx+std::abs(ny)*hy;
    return hi < -reach-1e-12 || lo > reach+1e-12;
  };
  if (separated(1,0) || separated(0,1)) return false;
  for (std::size_t i=0; i<polygon.size(); ++i) {
    const auto & a=polygon[i]; const auto & b=polygon[(i+1)%polygon.size()];
    if (separated(a.y-b.y,b.x-a.x)) return false;
  }
  return true;
}

constexpr double kBandLow=0.02, kBandHigh=0.60;  // the route map's height band (m)

// Whether the box reaches into the route map's height band (0.02-0.60 m): only such boxes are rasterized. A tilted
// box reaches as far down and up as its corners.
bool in_route_band(const Box & box)
{
  const double half=wholebody::tilted(box) ?
    wholebody::half_extent(box).z() : box.size.z()*0.5;
  return !(box.center.z()+half < kBandLow || box.center.z()-half > kBandHigh);
}

// The floor outline of a tilted box's part inside the band: its corners inside the band and the points where its
// twelve edges cross the band's two planes, projected to the floor, as their convex hull (the part of a box between
// two planes is convex, and so is its projection). Empty when the box only touches the band.
mr::Polygon band_outline(const Box & box)
{
  const Eigen::Matrix3d R=wholebody::rotation(box);
  std::array<Eigen::Vector3d,8> corner;
  for (int i=0; i<8; ++i)
    corner[i]=box.center+R*Eigen::Vector3d((i&1 ? 0.5 : -0.5)*box.size.x(),(i&2 ? 0.5 : -0.5)*box.size.y(),
                                           (i&4 ? 0.5 : -0.5)*box.size.z());
  std::vector<hull_footprint::Point2> points;
  for (const auto & c:corner)
    if (c.z()>=kBandLow && c.z()<=kBandHigh) points.push_back({c.x(),c.y()});
  for (int i=0; i<8; ++i) {
    for (int bit=1; bit<8; bit<<=1) {
      if (i&bit) continue;  // each edge once, from its corner without the bit
      const Eigen::Vector3d & from=corner[i]; const Eigen::Vector3d & to=corner[i|bit];
      for (const double plane:{kBandLow,kBandHigh}) {
        if ((from.z()-plane)*(to.z()-plane)>=0.0) continue;
        const Eigen::Vector3d at=from+(plane-from.z())/(to.z()-from.z())*(to-from);
        points.push_back({at.x(),at.y()});
      }
    }
  }
  mr::Polygon polygon;
  if (points.size()<3) return polygon;
  try {
    for (const auto & point:hull_footprint::convex_hull(points)) polygon.push_back({point[0],point[1]});
  } catch (const std::invalid_argument &) {
    polygon.clear();  // the points lie on one line: no area inside the band
  }
  return polygon;
}

void require_valid(const Box & box)
{
  if (!box.center.allFinite() || !box.size.allFinite() || (box.size.array()<=0).any() ||
      box.center.cwiseAbs().maxCoeff()>1e6 || box.size.maxCoeff()>1e6 || !std::isfinite(box.yaw) ||
      !std::isfinite(box.roll) || !std::isfinite(box.pitch))
    throw std::invalid_argument("invalid explicitly known routing box");
}

void rasterize(const mr::GridSnapshot & grid, std::vector<mr::Cell> & known,
               const Box & box)
{
  require_valid(box);
  if (!in_route_band(box)) return;
  mr::Polygon polygon;
  if (wholebody::tilted(box)) {
    polygon=band_outline(box);
    if (polygon.size()<3) return;
  } else {
    const double c=std::cos(box.yaw), s=std::sin(box.yaw);
    for (const auto & sign:std::array<mr::Point2,4>{{{-1,-1},{1,-1},{1,1},{-1,1}}}) {
      const double x=sign.x*box.size.x()*0.5, y=sign.y*box.size.y()*0.5;
      polygon.push_back({box.center.x()+c*x-s*y,box.center.y()+s*x+c*y});
    }
  }
  const auto origin=grid.origin(); const double r=grid.resolution();
  // Clamp in floating point before integer conversion; boxes may straddle map bounds.
  double lo_x=polygon[0].x, hi_x=lo_x, lo_y=polygon[0].y, hi_y=lo_y;
  for (const auto & p:polygon) {
    lo_x=std::min(lo_x,p.x); hi_x=std::max(hi_x,p.x);
    lo_y=std::min(lo_y,p.y); hi_y=std::max(hi_y,p.y);
  }
  if (hi_x<origin.x || hi_y<origin.y || lo_x>origin.x+grid.width()*r || lo_y>origin.y+grid.height()*r) return;
  const auto low=[](double v,int n) { return static_cast<int>(std::clamp(std::floor(v)-1.0,0.0,double(n-1))); };
  const auto high=[](double v,int n) { return static_cast<int>(std::clamp(std::floor(v)+1.0,0.0,double(n-1))); };
  for (int y=low((lo_y-origin.y)/r,grid.height()); y<=high((hi_y-origin.y)/r,grid.height()); ++y)
    for (int x=low((lo_x-origin.x)/r,grid.width()); x<=high((hi_x-origin.x)/r,grid.width()); ++x)
      if (intersects(polygon,origin.x+x*r,origin.y+y*r,origin.x+(x+1)*r,origin.y+(y+1)*r))
        known[static_cast<std::size_t>(y)*grid.width()+x]=mr::Cell::Occupied;
}

// A mapping of the routing file with exactly the keys it may have (std::runtime_error naming the key otherwise).
YAML::Node section(const YAML::Node & parent, const std::string & name, const std::set<std::string> & keys,
                   const std::string & where)
{
  const YAML::Node node = parent[name];
  if (!node || !node.IsMap()) throw std::runtime_error(where + ": missing mapping '" + name + "'");
  for (const auto & item : node) {
    const std::string key = item.first.as<std::string>();
    if (!keys.count(key)) throw std::runtime_error(where + ": unknown key '" + name + "." + key + "'");
  }
  return node;
}

YAML::Node value(const YAML::Node & node, const std::string & key, const std::string & where)
{
  const YAML::Node v = node[key];
  if (!v) throw std::runtime_error(where + ": missing key '" + key + "'");
  return v;
}

// An empty grid over the boxes' floor extent plus `margin` on every side.
mr::GridSnapshot empty_grid(const std::vector<Box> & boxes, double resolution, double margin,
                            const mr::InflationParameters & inflation)
{
  if (boxes.empty()) throw std::invalid_argument("load_routing_inputs: no route map and no boxes to build one from");
  double lo_x = std::numeric_limits<double>::infinity(), lo_y = lo_x, hi_x = -lo_x, hi_y = -lo_x;
  for (const auto & box : boxes) {
    require_valid(box);
    const Eigen::Vector3d half = wholebody::half_extent(box);
    lo_x = std::min(lo_x, box.center.x() - half.x());
    hi_x = std::max(hi_x, box.center.x() + half.x());
    lo_y = std::min(lo_y, box.center.y() - half.y());
    hi_y = std::max(hi_y, box.center.y() + half.y());
  }
  const mr::Point2 origin{std::floor((lo_x - margin) / resolution) * resolution,
                          std::floor((lo_y - margin) / resolution) * resolution};
  const int width = static_cast<int>(std::ceil((hi_x + margin - origin.x) / resolution));
  const int height = static_cast<int>(std::ceil((hi_y + margin - origin.y) / resolution));
  return mr::GridSnapshot(width, height, resolution, origin,
                          std::vector<mr::Cell>(static_cast<std::size_t>(width) * height, mr::Cell::Free), {}, inflation);
}
}  // namespace

RoutingInputs load_routing_inputs(const std::string & routing_yaml, const std::string & urdf, const Json & payload,
                                  const KnownMap & known, const std::string & primitive_path)
{
  const std::string & where = routing_yaml;
  YAML::Node root;
  try {
    root = YAML::LoadFile(routing_yaml);
  } catch (const std::exception & e) {
    throw std::runtime_error(routing_yaml + ": cannot be read (" + e.what() + ")");
  }
  for (const auto & item : root) {
    const std::string key = item.first.as<std::string>();
    if (key != "footprint" && key != "costmap" && key != "lattice")
      throw std::runtime_error(where + ": unknown key '" + key + "'");
  }
  const YAML::Node footprint = section(root, "footprint", {"base_links", "padding_m"}, where);
  const YAML::Node costmap = section(root, "costmap", {"footprint_padding_m", "inflation_radius_m", "cost_scaling_factor"}, where);
  const YAML::Node planner = section(root, "lattice",
    {"tolerance", "allow_unknown", "max_iterations", "max_on_approach_iterations", "analytic_expansion_ratio",
     "analytic_expansion_max_length", "analytic_expansion_max_cost", "analytic_expansion_max_cost_override",
     "reverse_penalty", "change_penalty", "non_straight_penalty", "cost_penalty", "rotation_penalty",
     "retrospective_penalty", "lookup_table_size", "cache_obstacle_heuristic", "smooth_path", "smoother"}, where);
  const double geometry_padding = value(footprint, "padding_m", where).as<double>();
  const double map_padding = value(costmap, "footprint_padding_m", where).as<double>();
  if (!std::isfinite(geometry_padding) || geometry_padding < 0 || !std::isfinite(map_padding) || map_padding < 0)
    throw std::invalid_argument(where + ": invalid footprint padding");
  std::set<std::string> links;
  for (const auto & link : value(footprint, "base_links", where)) links.insert(link.as<std::string>());
  if (links.empty()) throw std::invalid_argument(where + ": footprint.base_links is empty");
  hull_footprint::FootprintProjector projector(urdf, mpc::payload_from_json(payload));
  const auto points = projector.projected_points({}, hull_footprint::ProjectionOptions{16, links, false});
  const auto costmap_polygon = hull_footprint::offset_outward(hull_footprint::convex_hull(points), geometry_padding);
  RoutingInputs out;
  // The swept validation checks the hull with the geometric padding only; Smac checks its poses with the costmap's
  // footprint padding added. The smaller footprint offsets the checker's cell dilation, which would otherwise reject
  // clear routes through tight doors.
  for (const auto & p : costmap_polygon) out.footprint.push_back({p[0], p[1]});
  for (const auto & p : costmap_polygon) out.costmap_footprint.push_back({p[0], p[1]});
  out.costmap.footprint_padding = map_padding;
  const fs::path primitive =
    primitive_path.empty() ? fs::path(wholebody::share_dir()) / "data" / "routing" / "diff_5cm.json" : fs::path(primitive_path);
  const mr::InflationParameters inflation{value(costmap, "inflation_radius_m", where).as<double>(),
                                          value(costmap, "cost_scaling_factor", where).as<double>()};
  out.costmap.inflation_radius = inflation.radius_m;
  out.costmap.cost_scaling_factor = inflation.scaling;
  const bool has_map = !known.route_map.empty();
  if (has_map && known.route_map_boxes > known.boxes.size())
    throw std::invalid_argument("load_routing_inputs: route_map_boxes exceeds the known boxes");
  auto grid = has_map ? mr::load_map(known.route_map, inflation) : empty_grid(known.boxes, 0.05, 2.0, inflation);
  if (std::abs(grid.resolution() - 0.05) > 1e-9)
    throw std::invalid_argument("load_routing_inputs: the motion primitives need a 0.05 m map");
  // The boxes the grid does not hold yet. A box outside the band adds nothing (no new grid revision).
  std::vector<Box> in_band;
  for (std::size_t i = has_map ? known.route_map_boxes : 0; i < known.boxes.size(); ++i) {
    const Box & box = known.boxes[i];
    require_valid(box);  // above the band as inside it
    // a tilted box that only touches the band (no outline inside it) marks no cell: it adds nothing either
    if (in_route_band(box) && (!wholebody::tilted(box) || band_outline(box).size() >= 3)) in_band.push_back(box);
  }
  if (!in_band.empty()) {
    auto cells = grid.known();
    for (const auto & box : in_band) rasterize(grid, cells, box);
    out.grid = std::make_shared<const mr::GridSnapshot>(grid.width(), grid.height(), grid.resolution(), grid.origin(),
                                                         std::move(cells), grid.observed(), inflation, grid.revision() + 1);
  } else {
    out.grid = std::make_shared<const mr::GridSnapshot>(std::move(grid));
  }
  out.primitives = std::make_shared<const mr::PrimitiveSet>(mr::PrimitiveSet::load(primitive, out.grid->resolution()));
  out.primitive_path = primitive.string();
  auto & l = out.lattice;
  const std::string lattice_where = where + " lattice";
  const auto f = [&](const char * key, float & v) {
    v = static_cast<float>(value(planner, key, lattice_where).as<double>());
  };
  const auto d = [&](const char * key, double & v) { v = value(planner, key, lattice_where).as<double>(); };
  const auto i = [&](const char * key, int & v) { v = value(planner, key, lattice_where).as<int>(); };
  const auto b = [&](const char * key, bool & v) { v = value(planner, key, lattice_where).as<bool>(); };
  l.lattice_filepath = out.primitive_path;
  f("tolerance", l.tolerance); b("allow_unknown", l.allow_unknown); i("max_iterations", l.max_iterations);
  i("max_on_approach_iterations", l.max_on_approach_iterations);
  d("analytic_expansion_max_length", l.analytic_expansion_max_length_m);
  f("analytic_expansion_ratio", l.analytic_expansion_ratio); f("analytic_expansion_max_cost", l.analytic_expansion_max_cost);
  b("analytic_expansion_max_cost_override", l.analytic_expansion_max_cost_override);
  f("reverse_penalty", l.reverse_penalty); f("change_penalty", l.change_penalty);
  f("non_straight_penalty", l.non_straight_penalty); f("cost_penalty", l.cost_penalty);
  f("rotation_penalty", l.rotation_penalty); f("retrospective_penalty", l.retrospective_penalty);
  d("lookup_table_size", l.lookup_table_size); b("cache_obstacle_heuristic", l.cache_obstacle_heuristic);
  b("smooth_path", l.smooth_path);
  {
    const YAML::Node sm = section(planner, "smoother",
      {"max_iterations", "w_smooth", "w_data", "tolerance", "do_refinement", "refinement_num"}, lattice_where);
    const std::string smoother_where = lattice_where + ".smoother";
    l.smoother.max_its_ = value(sm, "max_iterations", smoother_where).as<int>();
    l.smoother.w_smooth_ = value(sm, "w_smooth", smoother_where).as<double>();
    l.smoother.w_data_ = value(sm, "w_data", smoother_where).as<double>();
    l.smoother.tolerance_ = value(sm, "tolerance", smoother_where).as<double>();
    l.smoother.do_refinement_ = value(sm, "do_refinement", smoother_where).as<bool>();
    l.smoother.refinement_num_ = value(sm, "refinement_num", smoother_where).as<int>();
  }
  const mr::FootprintChecker validated_footprint(out.grid, out.footprint);
  (void)validated_footprint;  // throws for a footprint the grid cannot check
  return out;
}
}  // namespace wholebody::planner
