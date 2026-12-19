#pragma once
// The plant a closed loop drives: the kinematic stand-in or the MuJoCo plant behind one
// interface, so run_closed_loop runs the MPC and the medium layer on either.
#include <optional>

#include "wholebody/mpc/controller.hpp"
#include "wholebody/mpc/kinematic_plant.hpp"
#include "wholebody/mpc/world.hpp"

namespace wholebody::mpc
{
class ClosedLoopPlant
{
public:
  virtual ~ClosedLoopPlant() = default;
  // The state the MPC measures, the base and arm command executed last, and whether the base is at rest.
  virtual const State & state() const = 0;
  virtual const Control & executed() const = 0;
  virtual bool at_rest() const = 0;
  // Applies the MPC's cycle output (its command now and its plan, for a plant that streams the arm) at time `t` for
  // `dt`.
  virtual void step(const Control & command, const CycleOutput & cycle, double t, double dt) = 0;
  // Gives the world what the robot side knows of it before the MPC's cycle at `t` (movers from perception; the arm
  // command path's world); nothing by default.
  virtual void update_world(World & /*world*/, double /*t*/) {}
  // The arm velocity the MPC takes as its previous arm control (reset_command), when the arm follows streamed
  // trajectories: the streamed reference's velocity now. nullopt: the MPC keeps its own (the kinematic plant).
  virtual std::optional<Eigen::Matrix<double, 6, 1>> previous_arm_velocity() const { return std::nullopt; }
  // The MPC cycles the last step() moved the plant's clock. 1 in lockstep; more for a real-time plant after a late
  // cycle (the loop then works from the newest state, the cycles between are skipped).
  virtual long cycles_advanced() const { return 1; }
};

// The kinematic plant (ideal actuators with the base's static friction) behind the interface.
class KinematicClosedLoop : public ClosedLoopPlant
{
public:
  KinematicClosedLoop(const State & start, const Breakaway & breakaway) : plant_{start, Control::Zero(), breakaway} {}
  const State & state() const override { return plant_.x; }
  const Control & executed() const override { return plant_.executed; }
  bool at_rest() const override { return plant_.at_rest(); }
  void step(const Control & command, const CycleOutput & /*cycle*/, double /*t*/, double dt) override { plant_.step(command, dt); }

private:
  KinematicPlant plant_;
};
}  // namespace wholebody::mpc
