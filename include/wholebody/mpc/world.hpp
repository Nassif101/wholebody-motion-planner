#pragma once
// The MPC's obstacle world in the map frame: the known boxes and
// the movers, predicted at constant velocity over the horizon.
#include <map>
#include <string>
#include <vector>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include "wholebody/known_map.hpp"

namespace wholebody::mpc
{
// Box in the map frame: centre pose and full size along its axes. A known box is upright with a yaw or
// tilted by roll and pitch too (wholebody::rotation).
struct ObstacleBox
{
  std::string name;
  Eigen::Isometry3d pose;
  Eigen::Vector3d size;
};

// Axis-aligned bounding box in the map frame.
struct Bounds
{
  Eigen::Vector3d lo, hi;
};

// The bounding box of an obstacle box.
Bounds bounds_of(const ObstacleBox & box);

constexpr double kMoverJumpM = 1.0;   // a larger step between samples resets the velocity
constexpr double kMoverStaleS = 1.0;  // movers whose last sample is older are dropped
// A mover's velocity is followed at most this far ahead of now (the MPC's
// horizon), then it is held where that leaves it; unbounded, the medium planner's 8 s horizon carried a walking worker
// 8 m on, through walls. The stop check's sweeps (at most about 1.6 s) lie within it.
constexpr double kMoverPredictS = 2.0;

// A box for World::update_box from a full orientation (obstacles that are moved and may tip over):
// an upright box (tilted less than kUprightTiltRad) keeps its yaw; a tilted one becomes its axis-aligned bounds, a
// conservative stand-in, since World boxes turn about z only.
constexpr double kUprightTiltRad = 0.05;
struct YawedBox
{
  Eigen::Vector3d center;
  double yaw;
  Eigen::Vector3d size;
};
YawedBox yawed_box(const Eigen::Vector3d & center, const Eigen::Quaterniond & orientation, const Eigen::Vector3d & size);

// A mover as the planners' world holds it now. Kind says where it came from: a scenario mover (update_mover), a
// perceived track (update_track) or a box with a full pose (update_box: obstacles that are moved, the medium planner's
// reserved boxes), which is never a worker.
struct MoverState
{
  std::string name;
  enum class Kind { Mover, Track, Box } kind;
  Eigen::Vector3d center, velocity, size;  // the centre predicted to `now`
  double stamp;
};
// A person-sized object perception found standing: an annotation for the worker policy. Its obstacle is
// the perceived static box the same detection exports; this entry is never an obstacle and never in at().
struct StandingWorker
{
  std::string name;
  Eigen::Vector3d center, size;
  double since;  // when it was first seen standing (s)
};

class World
{
public:
  // Replaces the known boxes (and their bounds: known boxes never move). The perceived boxes stay.
  void set_static(const std::vector<wholebody::Box> & boxes);
  // Replaces the perceived boxes, the static obstacles the lidar adds to the
  // known world. statics() and static_bounds() hold the known boxes, then these (bounds computed here); they have no
  // velocity and never go stale. Without a call the world is the known boxes alone.
  void set_perceived(std::vector<ObstacleBox> boxes);

  // A mover sample: centre position on the ground (the box stands on z = 0, axis-aligned),
  // full size, sample time. The velocity comes from the last two samples; it is zero for the
  // first sample and after a jump of more than kMoverJumpM. A sample with a stamp not later
  // than the previous one replaces the position and keeps the velocity.
  void update_mover(const std::string & name, const Eigen::Vector2d & position, const Eigen::Vector3d & size,
                    double stamp);

  // A box with a full pose (obstacles that are moved and may float at panel height): centre in the map
  // frame, yaw, full size, sample time. Velocity, jumps and staleness as for a mover, in 3D; a mover is such a
  // box standing on z = 0 without yaw.
  void update_box(const std::string & name, const Eigen::Vector3d & center, double yaw, const Eigen::Vector3d & size,
                  double stamp);

  // A tracked object, a mover whose velocity is the tracker's own (never
  // differenced from the samples); staleness as for a mover. remove_mover forgets a mover or track at once (a track
  // its tracker ended); an unknown name is not an error.
  void update_track(const std::string & name, const Eigen::Vector3d & center, double yaw, const Eigen::Vector3d & size,
                    const Eigen::Vector3d & velocity, double stamp);
  void remove_mover(const std::string & name);
  // The known boxes, then the movers (by name) predicted to now + t_ahead (at most kMoverPredictS ahead of now: held
  // from there); movers whose last sample is more than kMoverStaleS before `now` are left out.
  std::vector<ObstacleBox> at(double t_ahead, double now) const;

  // The two parts of at() without copying the static boxes: the known boxes followed by the perceived ones and,
  // index for index, their bounds; the movers alone, predicted and filtered as in at().
  const std::vector<ObstacleBox> & statics() const { return static_; }
  const std::vector<Bounds> & static_bounds() const { return static_bounds_; }
  std::vector<ObstacleBox> movers_at(double t_ahead, double now) const;

  // The movers movers_at keeps (stale ones left out), by name, with their kind and velocity.
  std::vector<MoverState> mover_states(double now) const;
  // The standing workers perception reports (replaced whole; empty without perception). Annotations only.
  void set_standing_workers(std::vector<StandingWorker> workers) { standing_ = std::move(workers); }
  const std::vector<StandingWorker> & standing_workers() const { return standing_; }
  // A copy of this world with `boxes` added as zero-velocity movers (kind Box) stamped `stamp`: the medium planner's
  // planning world with its reserved boxes. This world is unchanged.
  World with_extra_movers(const std::vector<ObstacleBox> & boxes, double stamp) const;

private:
  struct Mover
  {
    Eigen::Vector3d center;
    Eigen::Vector3d velocity;
    double yaw;
    Eigen::Vector3d size;
    double stamp;
    MoverState::Kind kind = MoverState::Kind::Box;
  };
  void forget_stale(double stamp);
  std::vector<ObstacleBox> static_;  // the known boxes [0, known_), then the perceived ones
  std::vector<Bounds> static_bounds_;
  std::size_t known_ = 0;
  std::map<std::string, Mover> movers_;
  std::vector<StandingWorker> standing_;
};
}  // namespace wholebody::mpc
