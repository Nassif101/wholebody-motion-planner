#include "wholebody/robot.hpp"

namespace wholebody
{
void KinematicRobot::step(const RobotCommand & command, double dt)
{
  mpc::Control u;
  u << command.v, command.omega, command.arm_velocity;
  plant_.step(u, dt);
  t_ += dt;
}
}  // namespace wholebody
