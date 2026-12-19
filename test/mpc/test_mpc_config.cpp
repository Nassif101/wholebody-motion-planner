// The MPC's configuration file: a misspelled key or a missing file is an error that names it, never a silent default.
#include <gtest/gtest.h>

#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

#include "wholebody/mpc/formulation.hpp"
#include "wholebody/paths.hpp"

using namespace wholebody::mpc;
namespace fs = std::filesystem;

namespace
{
std::string shipped() { return wholebody::share_dir() + "/config/wholebody_mpc.yaml"; }

// The shipped configuration with `lines` appended, in a file of this process's own; removed with the object.
struct Variant
{
  explicit Variant(const std::string & lines)
  : path((fs::temp_directory_path() / ("wholebody_mpc_test_" + std::to_string(::getpid()) + ".yaml")).string())
  {
    std::ifstream in(shipped());
    std::ofstream out(path);
    out << in.rdbuf() << "\n" << lines << "\n";
  }
  ~Variant() { fs::remove(path); }
  std::string path;
};

std::string message_of(const std::string & path)
{
  try {
    load_mpc_config(path);
  } catch (const std::exception & e) {
    return e.what();
  }
  return "";
}
}  // namespace

TEST(MpcConfig, TheShippedFileLoads) { EXPECT_NO_THROW(load_mpc_config(shipped())); }

TEST(MpcConfig, RejectsAnUnknownKey)
{
  const Variant v("horizn: 20");
  const std::string message = message_of(v.path);
  EXPECT_NE(message.find("horizn"), std::string::npos) << message;
  EXPECT_NE(message.find(v.path), std::string::npos) << message;
}

TEST(MpcConfig, RejectsAKeyAtTheWrongLevel)
{
  // midstage_rows belongs under collision: at the root it would leave the mid-stage rows off without a word
  const Variant root("midstage_rows: true");
  EXPECT_NE(message_of(root.path).find("midstage_rows"), std::string::npos) << message_of(root.path);
}

TEST(MpcConfig, RejectsAnUnknownKeyInANestedMapping)
{
  const Variant v("rti_max_deviation:\n  base_m: 0.05\n  yaw_rad: 0.05\n  joint_rad: 0.05\n  joints_rad: 0.1");
  EXPECT_NE(message_of(v.path).find("rti_max_deviation.joints_rad"), std::string::npos) << message_of(v.path);
}

TEST(MpcConfig, NamesTheFileItCannotRead)
{
  const std::string message = message_of("/no/such/wholebody_mpc.yaml");
  EXPECT_NE(message.find("/no/such/wholebody_mpc.yaml"), std::string::npos) << message;
}

TEST(OperatingEnvelope, RejectsAnUnknownKeyNamingTheFile)
{
  std::ifstream in(wholebody::share_dir() + "/config/operating_envelope.yaml");
  const std::string text((std::istreambuf_iterator<char>(in)), {});
  std::ifstream urdf_in(wholebody::share_dir() + "/robot/mobile_manipulator.urdf");
  const std::string urdf((std::istreambuf_iterator<char>(urdf_in)), {});
  const std::string path =
    (fs::temp_directory_path() / ("wholebody_envelope_" + std::to_string(::getpid()) + ".yaml")).string();
  const auto message = [&](const std::string & from, const std::string & to) {
    std::string variant = text;
    const auto at = variant.find(from);
    EXPECT_NE(at, std::string::npos) << from;
    variant.replace(at, from.size(), to);
    std::ofstream(path) << variant;
    try {
      load_limits(path, urdf);
    } catch (const std::exception & e) {
      return std::string(e.what());
    }
    return std::string();
  };
  EXPECT_NO_THROW(load_limits(wholebody::share_dir() + "/config/operating_envelope.yaml", urdf));
  for (const auto & [from, to] : {std::pair<std::string, std::string>{"joint_bounds:", "joint_bound:"},
                                  {"acceleration:", "acceleratio:"}, {"max_yaw_radps:", "max_yaw_rad:"}}) {
    const std::string m = message(from, to);
    EXPECT_NE(m.find(path), std::string::npos) << m;
    EXPECT_NE(m.find(to.substr(0, to.size() - 1)), std::string::npos) << m;
  }
  // the commands' transport delay: read, and refused when negative or missing
  EXPECT_DOUBLE_EQ(load_limits(wholebody::share_dir() + "/config/operating_envelope.yaml", urdf).command_delay_s, 0.03);
  EXPECT_NE(message("command_delay_s: 0.03", "command_delay_s: -0.01").find("command_delay_s"), std::string::npos);
  EXPECT_NE(message("command_delay_s: 0.03", "").find("command_delay_s"), std::string::npos);
  fs::remove(path);
}
