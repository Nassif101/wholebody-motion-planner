#include <gtest/gtest.h>

#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>

#include "wholebody/paths.hpp"

namespace fs = std::filesystem;
using wholebody::detail::installed_share_dir;
using wholebody::detail::resolve_share_dir;

TEST(Paths, ShareDirFromTheEnvironment)
{
  const auto dir = fs::temp_directory_path().string();
  EXPECT_EQ(resolve_share_dir(dir.c_str(), "/nowhere/installed", "/nowhere/source"), dir);
}

TEST(Paths, ShareDirRejectsAMissingEnvironmentPath)
{
  try {
    resolve_share_dir("/no/such/wholebody/share", "", "/nowhere/source");
    FAIL() << "no exception";
  } catch (const std::runtime_error & e) {
    EXPECT_NE(std::string(e.what()).find("/no/such/wholebody/share"), std::string::npos) << e.what();
  }
}

TEST(Paths, InstalledShareFirstThenTheSourceTree)
{
  const auto dir = fs::temp_directory_path().string();
  EXPECT_EQ(resolve_share_dir(nullptr, dir, "/source"), dir);
  EXPECT_EQ(resolve_share_dir("", "/no/such/installed", "/source"), "/source");
}

TEST(Paths, InstalledShareIsBesideTheLibrary)
{
  EXPECT_EQ(installed_share_dir("/opt/x/" INSTALL_LIBDIR "/libwholebody.so"),
            (fs::path("/opt/x") / INSTALL_DATADIR / "wholebody_motion_planner").string());
}

TEST(Paths, ConfigRobotAndDataAreFound)
{
  const fs::path share = wholebody::share_dir();
  EXPECT_TRUE(fs::exists(share / "robot" / "mobile_manipulator.urdf")) << share;
  EXPECT_TRUE(fs::exists(share / "robot" / "payload.json")) << share;
  EXPECT_TRUE(fs::exists(share / "data" / "routing" / "diff_5cm.json")) << share;
  EXPECT_TRUE(fs::exists(share / "config" / "wholebody_mpc.yaml")) << share;
  EXPECT_TRUE(fs::exists(share / "config" / "operating_envelope.yaml")) << share;
}
