// The medium planner's configuration file: a misspelled key or a missing file is an error that names it.
#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

#include <unistd.h>

#include "wholebody/medium/problem.hpp"
#include "wholebody/paths.hpp"

using namespace wholebody::medium;
namespace fs = std::filesystem;

namespace
{
std::string config(const std::string & name) { return wholebody::share_dir() + "/config/" + name; }

// The shipped configuration with one more top-level line, in a file of this process's own; removed with the object.
struct Variant
{
  explicit Variant(const std::string & line)
  : path((fs::temp_directory_path() / ("wholebody_medium_test_" + std::to_string(::getpid()) + ".yaml")).string())
  {
    std::ifstream in(config("medium.yaml"));
    std::ofstream out(path);
    out << in.rdbuf() << "\n" << line << "\n";
  }
  ~Variant() { fs::remove(path); }
  std::string path;
};

std::string message_of(const std::string & path)
{
  try {
    load_medium_config(path);
  } catch (const std::exception & e) {
    return e.what();
  }
  return "";
}
}  // namespace

TEST(MediumConfig, TheShippedFilesLoad)
{
  for (const char * name : {"medium.yaml", "medium_4joint.yaml", "medium_5hz.yaml"})
    EXPECT_NO_THROW(load_medium_config(config(name))) << name;
}

TEST(MediumConfig, RejectsAnUnknownKey)
{
  const Variant variant("rate_hzz: 5.0");
  const std::string message = message_of(variant.path);
  EXPECT_NE(message.find("rate_hzz"), std::string::npos) << message;
}

TEST(MediumConfig, NamesTheFileItCannotRead)
{
  const std::string message = message_of("/no/such/medium.yaml");
  EXPECT_NE(message.find("/no/such/medium.yaml"), std::string::npos) << message;
}
