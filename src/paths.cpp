#include "wholebody/paths.hpp"

#include <dlfcn.h>

#include <cstdlib>
#include <filesystem>
#include <stdexcept>

namespace wholebody
{
namespace fs = std::filesystem;

namespace detail
{
std::string resolve_share_dir(const char * env, const std::string & installed, const std::string & source)
{
  if (env && *env) {
    if (!fs::is_directory(env)) throw std::runtime_error(std::string("WHOLEBODY_SHARE is not a directory: ") + env);
    return env;
  }
  if (!installed.empty() && fs::is_directory(installed)) return installed;
  return source;
}

std::string installed_share_dir(const std::string & library_path)
{
  return (fs::path(library_path).parent_path() / WHOLEBODY_LIB_TO_SHARE).lexically_normal().string();
}
}  // namespace detail

namespace
{
// The installed share directory's candidate for the library holding this code.
std::string installed_candidate()
{
  Dl_info info{};
  if (dladdr(reinterpret_cast<void *>(&installed_candidate), &info) == 0 || !info.dli_fname) return "";
  return detail::installed_share_dir(info.dli_fname);
}
}  // namespace

std::string share_dir()
{
  return detail::resolve_share_dir(std::getenv("WHOLEBODY_SHARE"), installed_candidate(), WHOLEBODY_SOURCE_SHARE);
}
}  // namespace wholebody
