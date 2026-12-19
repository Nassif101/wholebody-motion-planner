// Map subtraction.
#include <gtest/gtest.h>

#include <cmath>

#include "wholebody/perception/map_subtraction.hpp"

namespace mp = wholebody::perception;
namespace wb = wholebody;
using Eigen::Vector3d;

namespace
{
// A wall 2.0 x 0.2 x 2.0 m centred at (4, 1, 1), and the same wall turned by 0.5 rad at (-3, -2, 1).
const wb::Box kWall{"wall", Vector3d(4.0, 1.0, 1.0), Vector3d(2.0, 0.2, 2.0), 0.0};
const wb::Box kTurned{"turned", Vector3d(-3.0, -2.0, 1.0), Vector3d(2.0, 0.2, 2.0), 0.5};

mp::ScanPoints points_of(const std::vector<Vector3d> & map_points)
{
  mp::ScanPoints points;
  for (const auto & p : map_points) {
    points.points.push_back(p);
    points.origins.push_back(Vector3d(0.0, 0.0, 0.9));
    points.t.push_back(0.0);
    points.batch.push_back(0);
  }
  return points;
}
}  // namespace

TEST(MapSubtraction, DistanceToABoxAndTheGround)
{
  const mp::MapSubtraction known({kWall}, 0.06);
  EXPECT_NEAR(known.distance(Vector3d(4.0, 1.4, 1.0)), 0.3, 1e-12);   // 0.3 m off the wall's face
  EXPECT_NEAR(known.distance(Vector3d(4.0, 1.0, 1.0)), 0.0, 1e-12);   // inside the wall
  EXPECT_NEAR(known.distance(Vector3d(5.3, 1.5, 1.0)), 0.5, 1e-12);   // off the corner: (0.3, 0.4)
  EXPECT_NEAR(known.distance(Vector3d(20.0, 20.0, 0.25)), 0.25, 1e-12);  // the ground is nearest
  EXPECT_NEAR(known.distance(Vector3d(4.0, 1.0, 2.5)), 0.5, 1e-12);   // above the wall's top
}

TEST(MapSubtraction, DropsPointsOnKnownBoxesWithinTolerance)
{
  const mp::MapSubtraction known({kWall}, 0.06);
  mp::ScanPoints points = points_of({Vector3d(4.5, 1.10, 1.0),    // on the face
                                     Vector3d(4.5, 1.15, 1.2),    // 0.05 m off: lidar noise
                                     Vector3d(4.5, 1.05, 0.8),    // 0.05 m inside the surface
                                     Vector3d(3.2, 0.9 - 0.059, 1.9)});
  EXPECT_EQ(known.apply(points), 4u);
  EXPECT_EQ(points.size(), 0u);
}

TEST(MapSubtraction, KeepsAPointJustBeyondTolerance)
{
  const mp::MapSubtraction known({kWall}, 0.06);
  mp::ScanPoints points = points_of({Vector3d(4.5, 1.1 + 0.061, 1.0), Vector3d(4.5, 1.1 + 0.059, 1.0)});
  EXPECT_EQ(known.apply(points), 1u);
  ASSERT_EQ(points.size(), 1u);
  EXPECT_NEAR(points.points[0].y(), 1.161, 1e-12);
  EXPECT_EQ(points.origins.size(), 1u);  // the alignment is kept
}

TEST(MapSubtraction, RespectsYaw)
{
  const mp::MapSubtraction known({kTurned}, 0.06);
  const double c = std::cos(0.5), s = std::sin(0.5);
  const auto in_map = [&](double along, double across, double z) {
    return Vector3d(-3.0 + c * along - s * across, -2.0 + s * along + c * across, z);
  };
  // on the turned wall's face near its end: an axis-aligned reading of the same box would be 0.4 m away
  mp::ScanPoints on_face = points_of({in_map(0.9, 0.1, 1.0)});
  EXPECT_EQ(known.apply(on_face), 1u);
  // where the axis-aligned box would be, but 0.3 m off the turned one
  mp::ScanPoints off_face = points_of({in_map(0.9, 0.4, 1.0)});
  EXPECT_EQ(known.apply(off_face), 0u);
  EXPECT_NEAR(known.distance(in_map(0.9, 0.4, 1.0)), 0.3, 1e-9);
}

TEST(MapSubtraction, DropsGround)
{
  const mp::MapSubtraction known({kWall}, 0.06);
  mp::ScanPoints points = points_of({Vector3d(10.0, 10.0, 0.03), Vector3d(10.0, 10.0, -0.02), Vector3d(10.0, 10.0, 0.07)});
  EXPECT_EQ(known.apply(points), 2u);
  ASSERT_EQ(points.size(), 1u);
  EXPECT_NEAR(points.points[0].z(), 0.07, 1e-12);
}

TEST(MapSubtraction, ManyBoxesAndPointsOutsideThemAll)
{
  // boxes on a 40 x 40 m lattice, as a site has: a point is explained by its own box only, and a point far outside
  // every box (and the index's extent) is kept
  std::vector<wb::Box> boxes;
  for (int i = 0; i < 20; ++i)
    for (int j = 0; j < 20; ++j)
      boxes.push_back({"b", Vector3d(2.0 * i, 2.0 * j, 0.5), Vector3d(0.4, 0.4, 1.0), 0.1 * i});
  const mp::MapSubtraction known(boxes, 0.06);
  mp::ScanPoints points = points_of({Vector3d(6.0, 8.0, 0.5),      // inside box (3, 4)
                                     Vector3d(7.0, 9.0, 0.5),      // between boxes
                                     Vector3d(-50.0, 100.0, 0.5),  // outside the index
                                     Vector3d(38.0, 38.0, 1.03)}); // just above the last box's top
  EXPECT_EQ(known.apply(points), 2u);
  ASSERT_EQ(points.size(), 2u);
  EXPECT_NEAR(points.points[0].x(), 7.0, 1e-12);
  EXPECT_NEAR(points.points[1].x(), -50.0, 1e-12);
}

TEST(MapSubtraction, NoKnownBoxesLeavesOnlyTheGround)
{
  const mp::MapSubtraction known({}, 0.06);
  EXPECT_NEAR(known.distance(Vector3d(1.0, 2.0, 0.8)), 0.8, 1e-12);
}

// A tilted known box explains the returns on its own, tilted surface.
TEST(MapSubtraction, ATiltedBoxExplainsItsOwnSurface)
{
  const mp::MapSubtraction m({{"beam", {0, 0, 1}, {2, 0.2, 0.2}, 0.0, 0.0, 0.3}}, 0.05);
  EXPECT_NEAR(m.distance({0.88933, 0.0, 0.82956}), 0.0, 1e-4);   // on the tilted top face, 0.9 m along the beam
  EXPECT_NEAR(m.distance({0.9, 0.0, 1.1}), 0.2615, 1e-3);        // where the upright box's top face would be
  mp::ScanPoints points = points_of({Vector3d(0.88933, 0.0, 0.82956), Vector3d(0.9, 0.0, 1.1)});
  EXPECT_EQ(m.apply(points), 1u);
  ASSERT_EQ(points.size(), 1u);
  EXPECT_DOUBLE_EQ(points.points[0].z(), 1.1);
}

TEST(MapSubtraction, ALeaningBoxIsFoundBeyondItsUprightFootprint)
{
  // a 2 m post pitched 0.5 rad: its top's centre is 0.48 m from the foot's, outside the upright footprint's cells
  const mp::MapSubtraction m({{"post", {0, 0, 1}, {0.2, 0.2, 2.0}, 0.0, 0.0, 0.5}}, 0.05);
  const Vector3d top(std::sin(0.5), 0.0, 1.0 + std::cos(0.5));
  EXPECT_NEAR(m.distance(top), 0.0, 1e-12);
  mp::ScanPoints points = points_of({top, Vector3d(-std::sin(0.5), 0.0, 1.0 + std::cos(0.5))});
  EXPECT_EQ(m.apply(points), 1u);  // the mirrored point is in the open
  EXPECT_THROW(mp::MapSubtraction({{"bad", {0, 0, 1}, {1, 1, 1}, 0.0, std::nan(""), 0.0}}, 0.05), std::invalid_argument);
}

TEST(MapSubtraction, AnUprightBoxBesideATiltedOneIsJudgedAsBefore)
{
  const mp::MapSubtraction alone({kTurned}, 0.06), beside({kTurned, {"beam", {0, 0, 1}, {2, 0.2, 0.2}, 0.0, 0.0, 0.3}}, 0.06);
  for (const Vector3d & p : {Vector3d(-3.0, -2.0, 2.5), Vector3d(-2.2, -1.4, 1.0), Vector3d(-4.5, -2.5, 0.7)})
    EXPECT_EQ(alone.distance(p), beside.distance(p));  // bit for bit: the beam is farther from each
}
