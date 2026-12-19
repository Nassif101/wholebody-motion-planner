// The route planner's inputs: the search footprint from the base's links, the grid from the route map and the known
// boxes (only what reaches into the base's height band), and the routing file's strict keys.
#include <gtest/gtest.h>

#include <unistd.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "wholebody/paths.hpp"
#include "wholebody/planner/routing_inputs.hpp"

namespace wb = wholebody;
namespace fs = std::filesystem;
using wb::planner::load_routing_inputs;

namespace
{
std::string read(const fs::path & path)
{
  std::ifstream stream(path);
  std::ostringstream value;
  value << stream.rdbuf();
  return value.str();
}
std::string routing_yaml() { return wb::share_dir() + "/config/routing.yaml"; }
std::string robot() { return read(wb::share_dir() + "/robot/mobile_manipulator.urdf"); }
wb::Json payload() { return wb::Json::parse(read(wb::share_dir() + "/robot/payload.json")); }
std::string site_map() { return ROUTING_TEST_DATA "/site_map.yaml"; }

// A free 60 x 60 map of 0.05 m cells around the origin (cell (30, 30) at x = y = 0).
struct MapFixture
{
  fs::path root = fs::temp_directory_path() / ("wholebody-routing-inputs-" + std::to_string(::getpid()));
  MapFixture()
  {
    fs::create_directories(root);
    std::ofstream image(root / "map.pgm", std::ios::binary);
    image << "P5\n60 60\n255\n";
    const std::string white(3600, char(255));
    image.write(white.data(), white.size());
    image.close();
    std::ofstream(root / "map.yaml") << "image: map.pgm\nmode: trinary\nresolution: 0.05\n"
                                        "origin: [-1.5, -1.5, 0]\nnegate: 0\noccupied_thresh: 0.65\nfree_thresh: 0.25\n";
  }
  ~MapFixture()
  {
    std::error_code ignored;
    fs::remove_all(root, ignored);
  }
  wb::planner::RoutingInputs load(const std::vector<wb::Box> & boxes) const
  {
    return load_routing_inputs(routing_yaml(), robot(), payload(), wb::KnownMap{boxes, (root / "map.yaml").string(), 0});
  }
};

std::string message_of(const std::string & yaml)
{
  try {
    load_routing_inputs(yaml, robot(), payload(), wb::KnownMap{{}, site_map(), 0});
  } catch (const std::exception & e) {
    return e.what();
  }
  return "";
}
}  // namespace

TEST(RoutingInputs, UsesTheBaseGeometryAndTheSiteMap)
{
  const auto inputs = load_routing_inputs(routing_yaml(), robot(), payload(), wb::KnownMap{{}, site_map(), 0});
  EXPECT_EQ(inputs.grid->width(), 1000);
  EXPECT_EQ(inputs.grid->height(), 800);
  EXPECT_DOUBLE_EQ(inputs.grid->resolution(), 0.05);
  ASSERT_GE(inputs.footprint.size(), 4u);
  double xmin = 1e9, xmax = -1e9, ymin = 1e9, ymax = -1e9;
  for (const auto & p : inputs.footprint) {
    xmin = std::min(xmin, p.x);
    xmax = std::max(xmax, p.x);
    ymin = std::min(ymin, p.y);
    ymax = std::max(ymax, p.y);
  }
  EXPECT_GT(xmax - xmin, 0.85);
  EXPECT_LT(xmax - xmin, 1.1);
  EXPECT_GT(ymax - ymin, 0.7);
  EXPECT_LT(ymax - ymin, 1.0);  // the 1.24 m wide panel is not part of the base's footprint
  EXPECT_DOUBLE_EQ(inputs.costmap.footprint_padding, 0.01);
  EXPECT_DOUBLE_EQ(inputs.costmap.inflation_radius, 1.0);
  EXPECT_DOUBLE_EQ(inputs.costmap.cost_scaling_factor, 5.0);
  EXPECT_FLOAT_EQ(inputs.lattice.tolerance, 0.2f);
  EXPECT_EQ(inputs.lattice.max_iterations, 1000000);
  EXPECT_EQ(inputs.lattice.smoother.max_its_, 1000);
  EXPECT_EQ(inputs.lattice.lattice_filepath, inputs.primitive_path);
}

TEST(RoutingInputs, TheSweptValidationUsesTheGeometricPaddingOnly)
{
  // Smac checks its poses with the costmap's footprint padding added; the swept validation between them checks the hull
  // with the geometric padding only, the polygon the costmap is configured with.
  const auto inputs = load_routing_inputs(routing_yaml(), robot(), payload(), wb::KnownMap{{}, site_map(), 0});
  ASSERT_EQ(inputs.footprint.size(), inputs.costmap_footprint.size());
  for (std::size_t i = 0; i < inputs.footprint.size(); ++i) {
    EXPECT_DOUBLE_EQ(inputs.footprint[i].x, inputs.costmap_footprint[i].x);
    EXPECT_DOUBLE_EQ(inputs.footprint[i].y, inputs.costmap_footprint[i].y);
  }
}

TEST(RoutingInputs, AddsOnlyBoxesInTheBaseHeightBand)
{
  const MapFixture map;
  wb::Box low{"known", {0, 0, 0.2}, {0.2, 0.2, 0.4}, 0.0};
  auto high = low;
  high.name = "overhead";
  high.center = {0.5, 0.5, 2.0};
  const auto empty = map.load({});
  EXPECT_FALSE(empty.grid->blocked(30, 30));
  const auto added = map.load({low, high});
  EXPECT_TRUE(added.grid->blocked(30, 30));
  EXPECT_FALSE(added.grid->blocked(40, 40));
  EXPECT_GT(added.grid->revision(), empty.grid->revision());
  // a box outside the band adds nothing: the grid and its revision are the map's alone
  EXPECT_EQ(map.load({high}).grid->revision(), empty.grid->revision());
  low.center.x() = std::numeric_limits<double>::infinity();
  EXPECT_THROW(map.load({low}), std::invalid_argument);
}

TEST(RoutingInputs, ATiltedBoxMarksOnlyItsPartInsideTheBand)
{
  const MapFixture map;
  const auto empty = map.load({});
  // A 2.4 m beam along x, centre at 1.0 m, pitched 0.3 rad (its +x end down): its underside is below 0.60 m from
  // 1.03 m along the beam on, which is x 0.955 to 1.132 m on the floor (the map's columns 49 to 52; its row 30 is y 0).
  wb::Box beam{"beam", {0, 0, 1.0}, {2.4, 0.2, 0.2}, 0.0, 0.0, 0.3};
  const auto tilted = map.load({beam});
  EXPECT_TRUE(tilted.grid->blocked(50, 30));
  EXPECT_TRUE(tilted.grid->blocked(51, 30));
  EXPECT_FALSE(tilted.grid->blocked(44, 30));  // 0.2 m before the band's part: the beam is above the band there
  EXPECT_FALSE(tilted.grid->blocked(30, 30));  // under the beam's middle
  EXPECT_FALSE(tilted.grid->blocked(8, 30));   // under its high end
  EXPECT_FALSE(tilted.grid->blocked(50, 22));  // beside it
  EXPECT_GT(tilted.grid->revision(), empty.grid->revision());
  // level at the same height it is above the band: the map's grid alone
  beam.pitch = 0.0;
  EXPECT_EQ(map.load({beam}).grid->revision(), empty.grid->revision());
  // rolled 0.4 rad about its long axis it stays above the band too (its low edge at 0.87 m)
  beam.roll = 0.4;
  EXPECT_EQ(map.load({beam}).grid->revision(), empty.grid->revision());
  // a tilted box wholly inside the band: its whole floor projection. A 0.4 m cube with its centre at 0.30 m, pitched
  // 0.6 rad, spans 0.2 (cos 0.6 + sin 0.6) = 0.278 m about its centre: z 0.022 to 0.578 m, and x +- 0.278 m on the
  // floor (columns 24 to 35; upright it would end at +- 0.2 m and leave columns 24 and 35 free)
  const wb::Box cube{"cube", {0, 0, 0.30}, {0.4, 0.4, 0.4}, 0.0, 0.0, 0.6};
  const auto low = map.load({cube});
  EXPECT_TRUE(low.grid->blocked(24, 30));
  EXPECT_TRUE(low.grid->blocked(35, 30));
  EXPECT_FALSE(low.grid->blocked(22, 30));
  EXPECT_FALSE(low.grid->blocked(37, 30));
  wb::Box upright = cube;
  upright.pitch = 0.0;
  EXPECT_FALSE(map.load({upright}).grid->blocked(24, 30));
  EXPECT_FALSE(map.load({upright}).grid->blocked(35, 30));
  wb::Box bad = cube;
  bad.roll = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW(map.load({bad}), std::invalid_argument);
}

// A box counts as an addition (the grid's revision) exactly when it marks a cell, also for a tilted box whose low edge
// touches the band's top within rounding; and a bad box is refused above the band as inside it.
TEST(RoutingInputs, ABoxCountsWhenItMarksACellAndABadBoxIsRefusedAboveTheBandToo)
{
  const MapFixture map;
  const auto empty = map.load({});
  wb::Box beam{"beam", {0, 0, 1.0}, {2.4, 0.2, 0.2}, 0.0, 0.0, 0.3};
  double z = 0.60 + wb::half_extent(beam).z();  // its low edge at the band's top
  for (int k = 0; k < 4; ++k) z = std::nextafter(z, 0.0);
  for (int k = -4; k <= 4; ++k, z = std::nextafter(z, 10.0)) {
    beam.center.z() = z;
    const auto in = map.load({beam});
    bool marked = false;
    for (int row = 0; row < in.grid->height(); ++row)
      for (int col = 0; col < in.grid->width(); ++col) marked = marked || in.grid->blocked(col, row) != empty.grid->blocked(col, row);
    EXPECT_EQ(in.grid->revision() > empty.grid->revision(), marked) << k;
  }
  wb::Box high{"high", {0, 0, 2.0}, {0.4, 0.4, 0.4}, std::numeric_limits<double>::quiet_NaN()};
  EXPECT_THROW(map.load({high}), std::invalid_argument);  // a bad yaw
  high.yaw = 0.0;
  high.size.x() = 0.0;
  EXPECT_THROW(map.load({high}), std::invalid_argument);  // no size
  high.size.x() = 0.4;
  high.pitch = std::numeric_limits<double>::infinity();
  EXPECT_THROW(map.load({high}), std::invalid_argument);  // a bad tilt
  high.pitch = 0.0;
  EXPECT_EQ(map.load({high}).grid->revision(), empty.grid->revision());
}

TEST(RoutingInputs, TheBoxesTheRouteMapHoldsAreNotRasterizedAgain)
{
  const MapFixture map;
  const wb::Box held{"held", {0, 0, 0.2}, {0.2, 0.2, 0.4}, 0.0};
  const wb::Box added{"added", {0.5, 0.5, 0.2}, {0.2, 0.2, 0.4}, 0.0};
  const auto inputs =
    load_routing_inputs(routing_yaml(), robot(), payload(), wb::KnownMap{{held, added}, (map.root / "map.yaml").string(), 1});
  EXPECT_FALSE(inputs.grid->blocked(30, 30));  // held: the map's own, which this map does not mark
  EXPECT_TRUE(inputs.grid->blocked(40, 40));   // added: rasterized
}

TEST(RoutingInputs, WithoutARouteMapTheBoxesMakeTheGrid)
{
  const wb::Box wall{"wall", {3.0, 0.0, 0.5}, {0.2, 4.0, 1.0}, 0.0};
  const wb::Box beam{"beam", {6.0, 0.0, 1.5}, {0.2, 4.0, 0.2}, 0.0};
  const auto inputs = load_routing_inputs(routing_yaml(), robot(), payload(), wb::KnownMap{{wall, beam}, "", 0});
  const auto & g = *inputs.grid;
  EXPECT_DOUBLE_EQ(g.resolution(), 0.05);
  // the boxes' extent (x 2.9 to 6.1, y -2 to 2) plus at least 2 m, the origin on the cells' lattice
  EXPECT_LE(g.origin().x, 0.9 + 1e-9);
  EXPECT_GT(g.origin().x, 0.9 - g.resolution() - 1e-9);
  EXPECT_LE(g.origin().y, -4.0 + 1e-9);
  EXPECT_GT(g.origin().y, -4.0 - g.resolution() - 1e-9);
  EXPECT_GE(g.origin().x + g.width() * g.resolution(), 8.1 - 1e-9);
  EXPECT_GE(g.origin().y + g.height() * g.resolution(), 4.0 - 1e-9);
  const auto cell = [&](double x, double y) {
    return g.blocked(static_cast<int>((x - g.origin().x) / g.resolution()), static_cast<int>((y - g.origin().y) / g.resolution()));
  };
  EXPECT_TRUE(cell(3.0, 0.0));   // the wall
  EXPECT_FALSE(cell(6.0, 0.0));  // the overhead beam
  EXPECT_FALSE(cell(1.5, 0.0));
  EXPECT_THROW(load_routing_inputs(routing_yaml(), robot(), payload(), wb::KnownMap{{}, "", 0}), std::invalid_argument);
}

TEST(RoutingInputs, RejectsAnUnknownKeyNamingIt)
{
  const fs::path path = fs::temp_directory_path() / ("wholebody-routing-" + std::to_string(::getpid()) + ".yaml");
  std::ofstream(path) << read(routing_yaml()) << "\ncostmp:\n  x: 1\n";
  EXPECT_NE(message_of(path.string()).find("costmp"), std::string::npos) << message_of(path.string());
  std::ofstream(path) << read(routing_yaml()) << "\n" << "  smoother_x: 1\n";  // under lattice
  EXPECT_NE(message_of(path.string()).find("lattice.smoother_x"), std::string::npos) << message_of(path.string());
  fs::remove(path);
}

TEST(RoutingInputs, RejectsAMissingLatticeKeyNamingIt)
{
  const fs::path path = fs::temp_directory_path() / ("wholebody-routing-" + std::to_string(::getpid()) + ".yaml");
  for (const std::string key : {"rotation_penalty", "w_smooth"}) {
    std::string text = read(routing_yaml());
    const auto at = text.find(key + ":");
    ASSERT_NE(at, std::string::npos) << key;
    const auto line = text.rfind('\n', at) + 1;
    text.erase(line, text.find('\n', at) - line + 1);  // the key's line
    std::ofstream(path) << text;
    EXPECT_NE(message_of(path.string()).find(key), std::string::npos) << key << ": " << message_of(path.string());
  }
  fs::remove(path);
}

TEST(RoutingInputs, NamesTheFileItCannotRead)
{
  EXPECT_NE(message_of("/no/such/routing.yaml").find("/no/such/routing.yaml"), std::string::npos);
}
