#include "wholebody/mpc/solver_factory.hpp"

#include <stdexcept>

#include "wholebody/mpc/hpipm_solver.hpp"
#include "wholebody/mpc/osqp_solver.hpp"

namespace wholebody::mpc
{
std::unique_ptr<QpSolver> make_solver(const MpcConfig & config)
{
  if (config.solver.backend == "osqp") {
    OsqpOptions options;
    options.eps_abs = options.eps_rel = config.solver_eps;
    options.max_iter = config.solver_max_iter;
    options.adaptive_rho_interval = config.solver.osqp_adaptive_rho_interval;
    return std::make_unique<OsqpSolver>(options);
  }
  if (config.solver.backend == "hpipm") {
    HpipmOptions options = config.solver.hpipm;
    options.tol = config.solver_eps;
    return std::make_unique<HpipmSolver>(options);
  }
  throw std::invalid_argument("make_solver: no backend " + config.solver.backend);
}
}  // namespace wholebody::mpc
