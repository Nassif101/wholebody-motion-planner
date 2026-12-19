#pragma once
// Sequential convex programming on the medium problem: each outer iteration solves the
// problem's linearization as one dense QP inside a trust region and keeps the step only if the exact merit decreases.
#include <atomic>
#include <chrono>

#include "wholebody/medium/dense_qp.hpp"
#include "wholebody/medium/problem.hpp"

namespace wholebody::medium
{
struct ScpResult
{
  Trajectory traj;
  double merit = 0.0;
  Violations violations;
  int iterations = 0;      // outer iterations run (QPs solved or attempted)
  bool converged = false;  // the step or the merit change fell below the tolerances (or the trust region collapsed)
  bool interrupted = false;  // stopped by the deadline, the iteration budget or the stop flag before converging or max_iter
  bool feasible = false;   // collision < slack_feasible_m, torque, base speed and hull within tolerance
  double solve_s = 0.0, linearize_s = 0.0, qp_s = 0.0, merit_s = 0.0;
  LinearizeTiming linearize_parts;  // summed over the iterations
};

// Feasible: collision slack below slack_feasible_m, the torque (1e-3 of the limit), the base speed
// (1e-3 m/s) and the hull (1e-6) within their tolerances.
bool feasible(const Violations & v, const MediumConfig & config);
// The same with the collision judged at the MPC's margin (Violations::collision_mpc_m): a plan the MPC can
// follow although it is infeasible at the medium planner's planning margin (PlanOutput::feasible_mpc).
bool feasible_for_mpc(const Violations & v, const MediumConfig & config);

// The decrease of the merit the QP's model predicts for its solution `x` around a nominal with violations `at_nominal`:
// at dp = 0 each slack equals the nominal's violation of its kind, priced as the merit prices it.
double predicted_decrease(const MediumQp & lin, const Eigen::VectorXd & x, const Violations & at_nominal,
                          const MediumWeights & weights);

// From `seed`, at most config.scp.max_iter outer iterations, stopping early at `deadline` (the result so far) or, with
// `iterations_left`, when that count (decremented per iteration) reaches 0: interrupted as at the deadline; also
// when `stop` reads true (the real-time mode's stop flag; nullptr: none).
ScpResult solve_scp(const MediumProblem & problem, DenseQpSolver & solver, Trajectory seed, const RouteTask & task,
                    const mpc::World & world, double now, std::chrono::steady_clock::time_point deadline,
                    int * iterations_left = nullptr, const std::atomic<bool> * stop = nullptr);
}  // namespace wholebody::medium
