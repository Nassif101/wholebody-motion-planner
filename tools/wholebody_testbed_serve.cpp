// The planner in a live session of mujoco-site-testbed, for a viewer: serves one client after the other until Ctrl-C.
// Exit status: 0 when stopped, 2 for bad arguments or a session that cannot run.
#include <atomic>
#include <csignal>
#include <iostream>
#include <string>
#include <vector>

#include "wholebody/testbed/live_planner.hpp"

namespace
{
std::atomic<bool> stop{false};
}

int main(int argc, char ** argv)
{
  namespace wt = wholebody::testbed;
  wt::ServeArguments a;
  try {
    a = wt::parse_serve_arguments(std::vector<std::string>(argv + 1, argv + argc));
  } catch (const std::exception & e) {
    std::cerr << "wholebody_testbed_serve: " << e.what() << "\n"
              << "usage: wholebody_testbed_serve [--port N] [--any-address] [--catalog FILE] [--mode ideal|realistic]\n"
                 "         [--mpc-only] [--no-perception] [--no-stop-check] [--mpc-config FILE] [--medium-config FILE]\n"
                 "         [--tracking-model FILE|none] [--log FILE]\n";
    return 2;
  }
  std::signal(SIGINT, [](int) { stop = true; });
  std::signal(SIGTERM, [](int) { stop = true; });
  try {
    wt::LivePlanner planner(a.planner);
    site_testbed::LiveSession session(a.live, planner);
    std::cout << "serving on port " << session.port() << (a.live.any_address ? " of every address" : " of this machine")
              << std::endl;
    session.serve(stop);
    return 0;
  } catch (const std::exception & e) {
    std::cerr << "wholebody_testbed_serve: " << e.what() << "\n";
    return 2;
  }
}
