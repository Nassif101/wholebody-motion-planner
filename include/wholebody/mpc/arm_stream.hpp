#pragma once
// The arm's command stream: the trajectory the planner sends an arm that follows trajectories (a joint trajectory
// controller), and how such a controller samples it.
#include <Eigen/Core>
#include <vector>

namespace wholebody::mpc
{
// The start time (s, the sender's clock) of a streamed trajectory led by `lead_s`: `now_s - lead_s`, or 0 (start on
// receipt) without a lead or before the clock passes it. The sender's own sampling of what it sent keeps counting from
// the send time: the plan's time, where the arm is once the lead covers its delay.
inline double stream_start_seconds(double now_s, double lead_s)
{
  return lead_s > 0.0 && now_s - lead_s > 0.0 ? now_s - lead_s : 0.0;
}

// A streamed point: its time from the trajectory's start, positions and velocities (the model's joint order).
struct StreamPoint
{
  double t;
  Eigen::Matrix<double, 6, 1> q, v;
};

// A trajectory for the arm: its start time on the robot's clock and its points.
struct ArmTrajectory
{
  double start_time = 0.0;
  std::vector<StreamPoint> points;
};

// The arm stream's points after point 0 up to the plan's last stage, from the plan's arm joints q_stage (stages 0..N)
// and velocities u_stage (stages 0..N-1); trajectory time 0 lies `offset` after the plan's stage 0, and nothing is
// streamed within `min_lead_s` of it. Stage points: stage k at k dt - offset, the mean of the adjacent controls as
// velocity (the last stage's own). With dense_s > 0, points every dense_dt_s up to dense_s on the plan's
// own path, q_k + u_k (t - k dt) with velocity u_k, replace the stage points after the first one (which stays, so the
// first segment from point 0 keeps its length), so the controller's splines follow the plan instead of bulging between
// stages.
std::vector<StreamPoint> plan_stream_points(const std::vector<Eigen::Matrix<double, 6, 1>> & q_stage,
                                            const std::vector<Eigen::Matrix<double, 6, 1>> & u_stage, double dt,
                                            double offset, double min_lead_s, double dense_s, double dense_dt_s);

// Position and velocity of `trajectory` at robot time `t`, as a joint trajectory controller samples it: a cubic
// Hermite spline between points; the first point before it; at rest at the last point after it; `q_hold` at rest for
// an empty trajectory.
void sample_stream(const ArmTrajectory & trajectory, const Eigen::Matrix<double, 6, 1> & q_hold, double t,
                   Eigen::Matrix<double, 6, 1> & q, Eigen::Matrix<double, 6, 1> & v);
}  // namespace wholebody::mpc
