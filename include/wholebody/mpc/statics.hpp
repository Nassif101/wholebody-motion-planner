#pragma once
// The arm's static gravity torque: per arm joint, the torque gravity exerts about the joint's axis
// on everything below it (the URDF links' masses and the payload); the actuator holds its negative. It
// depends on the arm joints only (the base turns about the vertical). The medium planner's torque constraint and the
// closed loop's torque record use it.
#include <memory>
#include <string>

#include <Eigen/Core>

#include "wholebody/json.hpp"

namespace wholebody::mpc
{
// What the torque's users need: the torque and its Jacobian in the model's joint order (kArmJoints).
class StaticTorque
{
public:
  virtual ~StaticTorque() = default;
  // N m about each joint axis.
  virtual Eigen::Matrix<double, 6, 1> torque(const Eigen::Matrix<double, 6, 1> & q) const = 0;
  // d torque / d q.
  virtual Eigen::Matrix<double, 6, 6> jacobian(const Eigen::Matrix<double, 6, 1> & q) const = 0;
};

// From any robot description and payload: a walk over the URDF, the Jacobian by central differences (the reference the
// generated model is checked against).
class StaticTorqueModel : public StaticTorque
{
public:
  // `urdf_text` the robot description, `qualified_payload` payload.json (payload box, link and mass).
  // Throws std::runtime_error when a joint of kArmJoints is missing from the URDF.
  StaticTorqueModel(const std::string & urdf_text, const wholebody::Json & qualified_payload);
  ~StaticTorqueModel() override;
  StaticTorqueModel(StaticTorqueModel &&) noexcept;
  StaticTorqueModel & operator=(StaticTorqueModel &&) noexcept;

  // N m about each joint axis, in the model's joint order (kArmJoints).
  Eigen::Matrix<double, 6, 1> torque(const Eigen::Matrix<double, 6, 1> & q) const override;
  // d torque / d q by central differences (step 1e-6 rad).
  Eigen::Matrix<double, 6, 6> jacobian(const Eigen::Matrix<double, 6, 1> & q) const override;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

// The same torque generated with CasADi from the robot description and the payload (model.hpp
// static_torque), with the exact Jacobian: the medium planner's torque rows.
class GeneratedStaticTorque : public StaticTorque
{
public:
  Eigen::Matrix<double, 6, 1> torque(const Eigen::Matrix<double, 6, 1> & q) const override;
  Eigen::Matrix<double, 6, 6> jacobian(const Eigen::Matrix<double, 6, 1> & q) const override;
};
}  // namespace wholebody::mpc
