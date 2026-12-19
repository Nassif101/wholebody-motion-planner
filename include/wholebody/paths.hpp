#pragma once
// Where the planner's files are: config/, robot/ and data/ under one directory.
#include <string>

namespace wholebody
{
// $WHOLEBODY_SHARE when set (std::runtime_error naming it if it is not a directory); else the installed
// <prefix>/share/wholebody_motion_planner beside the library, wherever the install was moved; else the source tree.
std::string share_dir();

namespace detail
{
// share_dir()'s rule with its inputs given (tests).
std::string resolve_share_dir(const char * env, const std::string & installed, const std::string & source);
// The installed share directory for the library at `library_path`.
std::string installed_share_dir(const std::string & library_path);
}  // namespace detail
}  // namespace wholebody
