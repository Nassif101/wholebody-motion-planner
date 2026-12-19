#pragma once
// The QP backend of a wholebody_mpc.yaml configuration (solver.backend).
#include <memory>

#include "wholebody/mpc/formulation.hpp"
#include "wholebody/mpc/qp.hpp"

namespace wholebody::mpc
{
// OSQP with solver.eps (absolute and relative) and solver.max_iter, or HPIPM with solver.hpipm and solver.eps as its
// tolerance. Throws std::invalid_argument for another backend.
std::unique_ptr<QpSolver> make_solver(const MpcConfig & config);
}  // namespace wholebody::mpc
