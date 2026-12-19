// The known map's boxes: upright and tilted rotations, the map-frame extent, and the boxes file.
#include <gtest/gtest.h>

#include <unistd.h>

#include <cmath>
#include <filesystem>
#include <fstream>
#include <string>

#include <Eigen/Geometry>

#include "wholebody/known_map.hpp"

namespace wb = wholebody;

TEST(KnownMap, AnUprightBoxRotatesExactlyByItsYaw)
{
  const wb::Box b{"b", {1, 2, 3}, {2, 0.2, 0.2}, 0.7};
  EXPECT_FALSE(wb::tilted(b));
  // bitwise: the yaw-only arithmetic every consumer uses for an upright box
  EXPECT_EQ(wb::rotation(b), Eigen::AngleAxisd(0.7, Eigen::Vector3d::UnitZ()).toRotationMatrix());
  EXPECT_NEAR(wb::half_extent(b).x(), std::abs(std::cos(0.7)) * 1.0 + std::abs(std::sin(0.7)) * 0.1, 1e-12);
  EXPECT_DOUBLE_EQ(wb::half_extent(b).z(), 0.1);
}

TEST(KnownMap, APitchedBoxHasItsMapFrameExtent)
{
  const wb::Box b{"b", {0, 0, 1}, {2, 0.2, 0.2}, 0.0, 0.0, 0.3};
  EXPECT_TRUE(wb::tilted(b));
  EXPECT_NEAR(wb::half_extent(b).x(), 0.98489, 1e-5);
  EXPECT_NEAR(wb::half_extent(b).y(), 0.1, 1e-12);
  EXPECT_NEAR(wb::half_extent(b).z(), 0.39105, 1e-5);
  EXPECT_NEAR((wb::rotation(b) * Eigen::Vector3d::UnitX()).z(), -std::sin(0.3), 1e-12);  // +pitch: the +x end goes down
}

TEST(KnownMap, TheRotationIsYawThenPitchThenRoll)
{
  const wb::Box b{"b", {0, 0, 1}, {1, 1, 1}, 1.0, 0.2, -0.1};  // yaw 1.0, roll 0.2, pitch -0.1
  const Eigen::Matrix3d expected = (Eigen::AngleAxisd(1.0, Eigen::Vector3d::UnitZ()) *
                                    Eigen::AngleAxisd(-0.1, Eigen::Vector3d::UnitY()) *
                                    Eigen::AngleAxisd(0.2, Eigen::Vector3d::UnitX())).toRotationMatrix();
  EXPECT_TRUE(wb::rotation(b).isApprox(expected, 1e-12));
  EXPECT_TRUE(wb::tilted(wb::Box{"r", {0, 0, 1}, {1, 1, 1}, 0.0, 0.2, 0.0}));  // roll alone tilts
}

TEST(KnownMap, LoadsATiltedBox)
{
  const auto file = std::filesystem::temp_directory_path() / ("known_map_" + std::to_string(::getpid()) + ".yaml");
  std::ofstream(file) << "frame_id: map\nboxes:\n"
                         "  - {name: beam, center: [1, 2, 1.5], size: [0.2, 3, 0.2], yaw: 0.3, roll: 0.25, pitch: -0.1}\n"
                         "  - {name: wall, center: [0, 0, 1], size: [4, 0.2, 2], yaw: 0}\n";
  const auto boxes = wb::load_boxes(file.string());
  std::filesystem::remove(file);
  ASSERT_EQ(boxes.size(), 2u);
  EXPECT_DOUBLE_EQ(boxes[0].yaw, 0.3);
  EXPECT_DOUBLE_EQ(boxes[0].roll, 0.25);
  EXPECT_DOUBLE_EQ(boxes[0].pitch, -0.1);
  EXPECT_TRUE(wb::tilted(boxes[0]));
  EXPECT_FALSE(wb::tilted(boxes[1]));
}

TEST(KnownMap, LoadsABoxesFile)
{
  const auto boxes = wb::load_boxes(std::string(MPC_TEST_DATA) + "/site_v1.boxes.yaml");
  ASSERT_EQ(boxes.size(), 28u);
  EXPECT_DOUBLE_EQ(boxes.front().center.x(), 5.0);
  EXPECT_DOUBLE_EQ(boxes.front().size.z(), 3.0);
}
