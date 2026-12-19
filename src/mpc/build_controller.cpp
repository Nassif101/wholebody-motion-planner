#include "wholebody/mpc/build_controller.hpp"

#include <stdexcept>
#include <utility>

#include "hull_footprint/robot_model.hpp"
#include "wholebody/mpc/payload.hpp"
#include "wholebody/mpc/solver_factory.hpp"

namespace wholebody::mpc
{
std::unique_ptr<Controller> build_controller(const MpcConfig & config, const Limits & limits, const std::string & urdf,
                                             const wholebody::Json & payload, double rate_hz, bool diagnostics)
{
  if (!(rate_hz > 0.0)) throw std::invalid_argument("build_controller: rate_hz must be positive");
  ControllerOptions controller = controller_options(config, 1.0 / rate_hz);
  controller.diagnostics = diagnostics;
  Formulation formulation(config.horizon, config.dt, limits, config.weights, config.collision);
  formulation.set_tracking(config.tracking);  // the configured tracking model (identity: the unicycle)
  formulation.set_goal_taper(config.goal_taper, config.goal_taper_decel_share);
  return std::make_unique<Controller>(
    std::move(formulation),
    CollisionModel(hull_footprint::load_primitives(urdf, payload_from_json(payload)), config.collision),
    make_solver(config), limits.breakaway, fallback_cycles_for(config.fallback_s, rate_hz), kGoalXyM,
    kGoalYawRad, config.slack_gate, controller);
}
}  // namespace wholebody::mpc
