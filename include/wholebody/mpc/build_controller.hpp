#pragma once
// The MPC controller built from its configuration at a rate.
#include <memory>
#include <string>

#include "wholebody/json.hpp"
#include "wholebody/mpc/controller.hpp"
#include "wholebody/mpc/formulation.hpp"

namespace wholebody::mpc
{
// The controller from `config` at rate_hz, with the robot's URDF and payload file (`diagnostics`: extra measurements
// per cycle).
std::unique_ptr<Controller> build_controller(const MpcConfig & config, const Limits & limits, const std::string & urdf,
                                             const wholebody::Json & payload, double rate_hz, bool diagnostics);
}  // namespace wholebody::mpc
