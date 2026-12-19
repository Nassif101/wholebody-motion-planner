#pragma once
// The whole-body stop check: one check outside the optimizer, in front of every command. It asks whether the robot, its
// arm and the carried panel can still come to rest clear of the world if the proposed command is sent now: the command
// acts for the delay (the control period until the next check plus the command's transport delay), then every axis
// brakes at its limit. A refused command's hold is sent in the same cycle, so its room is swept with the transport
// delay alone. The sweep follows the MPC's own base model (the tracking model's turn map) and is sampled so that no
// point of the robot travels more than max_sample_travel_m between samples. At every sample each obstacle's own
// distance is taken with the collision model's exact distances: the known and perceived boxes within reach, the movers
// and tracks predicted to the sample's time, the floor and the robot itself (the panel against its own links).
#include <map>
#include <string>
#include <utility>
#include <vector>

#include "wholebody/mpc/collision.hpp"
#include "wholebody/mpc/formulation.hpp"
#include "wholebody/mpc/tracking_model.hpp"
#include "wholebody/mpc/world.hpp"

namespace wholebody::mpc
{
struct StopCheckConfig
{
  double delay_s = 0.05;       // the command acts this long before braking can begin
  // the hold acts after this (the transport delay; at most delay_s): the velocities the robot has carry on this long
  double hold_delay_s = 0.03;
  double base_decel = 0.5;     // m/s^2
  double yaw_decel = 1.0;      // rad/s^2
  Eigen::Matrix<double, 6, 1> arm_decel = Eigen::Matrix<double, 6, 1>::Constant(1.0);  // rad/s^2 per joint
  // The arm stops as the MPC's hold stops it (safe_arm_hold): all joints together over T = max(arm_hold_min_s, the
  // largest |v_j| / arm_decel_j), each at constant deceleration (a joint travels v T / 2): the hold's first and slowest
  // stop, the one validated on the simulated robot's stops. Where it has no room, safe_arm_hold falls back to 2, 4
  // or 8 times faster stops or its 0.1 s emergency stop; those are not validated, and a faster stop is not always
  // clearer (its joints travel less, but the arm's motion may have been moving the panel away). So the check keeps this
  // stop, and an incident's no stopping room means no room for it.
  double arm_hold_min_s = 0.5;  // kArmHoldMinS
  double margin_m = 0.01;      // the sweep must keep this clearance to every obstacle
  double step_s = 0.04;        // the sweep's longest time step
  double reach_m = 2.5;        // boxes farther than this plus the sweep's travel from the base are left out
  // No point of the robot moves farther than this between two samples: the step shrinks with the speed, a point's speed
  // bounded by |v| + (|omega| + the joint speeds' sum) x lever_m.
  double max_sample_travel_m = 0.02;
  double lever_m = 1.6;        // the farthest point of the robot and the panel from the base frame's origin
  // Inside the margin a moving sweep must end at least this much farther from the obstacle than it began.
  double retreat_m = 0.001;
  // A turning start is swept with its turn and with its turn stopped at once; a stop between the two can lie outside
  // both (up to about lever_m times half the turn). When a world obstacle (a box or a mover; not the floor or the robot
  // itself, which a turn does not bring nearer) comes that close to either, this many stops between are swept too, the
  // turn's motion scaled evenly between (3: 1/4, 1/2, 3/4; validated on the simulated robot's stops with the
  // five). 0: the two only.
  int between_sweeps = 3;
  // The check's cost with perceived boxes: an obstacle is measured exactly only where its distance can change the
  // result, elsewhere its lower bound stands in (CollisionModel::nearest_each's exact_below; the threshold in sweep()).
  // Static obstacles only: movers are measured at every sample (the comparison with the hold reads their entry times
  // and last distances). false: every obstacle measured at every sample, the reference the cull is tested against (the
  // results are the same).
  bool cull = true;
  // The base's map from command to motion (the MPC's own; identity: the unicycle). It must rise (g_0 and g_inf > 0):
  // the check takes executed velocities back through its inverse. The MPC adapts its turn gain online (turn_delta_inf,
  // within +-0.5), and a gain adapted upwards turns a commanded start faster than the reset map sweeps it (an executed
  // start round-trips either way), so the check follows the MPC's model of each cycle (StopCheck::set_tracking).
  TrackingModel tracking;
};

struct StopCheckResult
{
  bool ok = true;         // the command may be sent
  bool incident = false;  // an intrusion at the present state, or no room for the hold sent now
  // empty when ok and no incident; "would_collide", "no_stopping_room", "intrusion", "invalid" (a value not finite)
  std::string reason;
  std::string link, obstacle;   // the pair that fails the check, else the closest pair of the sweep
  double min_distance_m = 0.0;  // that pair's smallest distance over the sweep; +infinity without an obstacle in reach
  double stop_time_s = 0.0;     // the sweep's length
  // the sweeps run for the command: 1 for a start that does not turn, 2 for one that does, 2 + between_sweeps near an
  // obstacle (stopping at the first that fails); an opposing command adds its reversed start's; against movers the
  // hold's sweeps and the command's again are counted too
  int sweeps = 0;
  // the hold's sweeps when the command is refused (as a start's, after hold_delay_s). A refused opposing command near
  // an obstacle runs up to 15 in all without movers; the comparison with the hold adds its own, counted in sweeps
  int room_sweeps = 0;
  // the comparison with the hold ran (the command failed on movers alone), and it let the command pass
  bool mover_compared = false, mover_passed = false;
};

class StopCheck
{
public:
  StopCheck(const CollisionModel & collision, StopCheckConfig config);
  // `x`: the measured state; `command`: the proposed command; `executed`: the velocities the robot has now. The sweeps
  // start as sweep_starts gives them: per axis the larger of the two in command space; on an axis where they point
  // opposite ways both are swept (the executed motion, which must stop first, and the commanded one) and both must
  // pass. A turning start is also swept with its turn stopped at once (the base may stop turning sooner than the yaw
  // braking assumes) and, near an obstacle, with between_sweeps stops between; every sweep must pass (a stop between
  // two swept ones is not covered by construction; validated on the simulated robot's stops with the five). Every
  // obstacle is judged on its own distance: the sweep must keep margin_m to it; to an obstacle already inside the
  // margin it must never come closer than it is now and, if it moves at all, end at least retreat_m farther away
  // (standing still and retreating stay possible, sliding along it does not). A mover is judged so too, and where it
  // alone fails a command that is no worse than holding passes (a worker walking into the robot fails every command,
  // the hold included): the command's sweeps bring each failing mover into the margin and into contact no sooner than
  // the hold's, both over the same window (each robot at rest after its stop until the latest of the command's and the
  // hold's stops; the mover keeps walking). A mover already inside the margin is entered at once by every sweep: there
  // the command comes no closer than the hold, at its closest and at the end, goes 2 cm deeper than now no sooner and,
  // not yet in contact, into contact no sooner. A value that is not finite fails the check. A refused command's room:
  // the hold, braking from the executed velocities after hold_delay_s, swept as a start is (judged as above, without
  // the comparison: holding into a worker's margin is an incident).
  StopCheckResult check(const State & x, const Control & command, const Control & executed, const World & world,
                        double now) const;
  // A cycle that holds anyway (no command proposed): the room check() gives a refused command, the hold braking from
  // the executed velocities after hold_delay_s, swept as a start is. ok: the hold keeps clear; incident: an intrusion
  // at the present state ("intrusion") or no stopping room ("no_stopping_room"); `sweeps` its sweeps.
  StopCheckResult hold(const State & x, const Control & executed, const World & world, double now) const;
  // The base's map the next checks sweep with (StopCheckConfig::tracking): the MPC's model of the cycle.
  // std::invalid_argument for a map that does not rise (g_0 and g_inf > 0).
  void set_tracking(const TrackingModel & tracking);
  const StopCheckConfig & config() const { return config_; }

private:
  // When a sweep first brings a mover within the margin, into contact and 2 cm deeper than now, and its distances
  struct MoverEntry
  {
    double margin_at, contact_at, deeper_at;  // entries (seconds; infinity: never)
    double smallest, last;                    // distances: over the sweep, at its end
  };
  struct Verdict
  {
    bool clear = true;       // every obstacle passes
    bool intrusion = false;  // some obstacle is penetrated at the present state
    std::string link, obstacle;
    double min_distance = 0.0;
    double duration = 0.0;
    double yaw_travel = 0.0;  // how far the sweep turns the base, in magnitude
    // the smallest distance to a world obstacle (the boxes and movers; not the floor or the robot itself, which a turn
    // does not bring nearer), clear or not
    double obstacle_distance = 0.0;
    bool movers_only = true;                   // not clear: every failing obstacle is a mover
    std::map<std::string, MoverEntry> movers;  // each mover's earliest entries over the sweep (over sweeps_of's sweeps)
  };
  // A start's sweeps: the start, its turn stopped at once and, when a world obstacle comes within margin_m plus lever_m
  // times half the turn of either, between_sweeps stops between; the first that fails, else the closest. Adds the
  // sweeps run to `count`. `delay`: how long the start acts before braking (delay_s, or hold_delay_s for a hold).
  // `hold_movers` and `until` as for sweep().
  Verdict sweeps_of(const State & x, const Control & start, const World & world, double now, double delay,
                    int & count, const std::map<std::string, MoverEntry> * hold_movers = nullptr,
                    double until = 0.0) const;
  // `paired_yaw_travel`: the yaw travel whose between-sweeps trigger this sweep's obstacle distance is compared with
  // when larger than its own (the turn stopped at once is judged by its full turn's). `hold_movers`: the hold's
  // earliest entries per mover; a failing mover passes when this sweep enters its margin and contact no sooner.
  // `until`: the robot rests at its stop until then (the movers keep moving).
  Verdict sweep(const State & x, const Control & start, const World & world, double now, double delay,
                double paired_yaw_travel = 0.0, const std::map<std::string, MoverEntry> * hold_movers = nullptr,
                double until = 0.0) const;
  CollisionModel collision_;
  StopCheckConfig config_;
};

// The sweeps' starts for a command and the velocities the robot has, in command space: the base's executed axes are
// motion and are taken back through `config.tracking`'s inverse first (a measured yaw rate compared with a command
// directly would let a command between the two win and be swept below the motion). Per axis the larger in magnitude;
// where command and execution oppose, `start` holds the executed one and `reversed` the command (the second sweep),
// else both hold the same.
struct SweepStarts
{
  Control start = Control::Zero(), reversed = Control::Zero();
  bool opposes = false;
};
SweepStarts sweep_starts(const StopCheckConfig & config, const Control & command, const Control & executed);

// The states a check with `config` sweeps for the hold (the allowed travel a qualification against a simulated or real
// robot compares with): from `x`, the velocities the robot has (`executed`, its motion, the base's taken back through
// the tracking map to the commands that give it) for the hold's delay, then braked to rest, as StopCheck::check sweeps
// a refused command's room; the present state first.
std::vector<State> hold_path(const StopCheckConfig & config, const State & x, const Control & executed);

// The check's bounds: the delay is the control period plus the command's transport delay (the larger of the base's and
// the arm's), the hold's delay the transport delay alone; the decelerations are the operating envelope's; the base's
// map is the MPC configuration's tracking model. std::invalid_argument for a period that is not positive or a negative
// delay.
StopCheckConfig stop_check_config(const MpcConfig & config, const Limits & limits, double control_period_s,
                                  double command_delay_s);
}  // namespace wholebody::mpc
