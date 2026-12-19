// Runs the planner on a scenario of mujoco-site-testbed and writes the run's summary.json and run.mmlog to --out.
// Exit status: 0 when every goal was reached, 1 when one was not, 2 for bad arguments.
#include <iostream>
#include <string>
#include <vector>

#include "wholebody/testbed/planner_controller.hpp"

int main(int argc, char ** argv)
{
  namespace wt = wholebody::testbed;
  wt::RunArguments a;
  try {
    a = wt::parse_run_arguments(std::vector<std::string>(argv + 1, argv + argc));
  } catch (const std::exception & e) {
    std::cerr << "wholebody_testbed_run: " << e.what() << "\n"
              << "usage: wholebody_testbed_run --scenario NAME [--catalog FILE] [--seed N] [--mode ideal|realistic]\n"
                 "         [--mpc-only] [--no-perception] [--no-stop-check] [--realtime [--delivery assumed|ready]]\n"
                 "         [--mpc-config FILE] [--medium-config FILE] [--tracking-model FILE|none] --out DIR\n";
    return 2;
  }
  try {
    wt::PlannerController controller(a.planner);
    const site_testbed::RunResult r = site_testbed::run_scenario(a.run, controller);
    bool all = !r.goals.empty();
    for (std::size_t i = 0; i < r.goals.size(); ++i) {
      const auto & g = r.goals[i];
      std::cout << "goal " << i << ": " << (g.reached ? "reached at " + std::to_string(g.time_s) + " s" : "not reached")
                << ", closest " << g.min_clearance_m << " m, " << g.contact_steps << " contact steps\n";
      all = all && g.reached;
    }
    std::cout << "end: " << r.end << "\n";
    return all ? 0 : 1;
  } catch (const std::exception & e) {
    std::cerr << "wholebody_testbed_run: " << e.what() << "\n";
    return 2;
  }
}
