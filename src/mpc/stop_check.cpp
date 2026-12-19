#include "wholebody/mpc/stop_check.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>

#include "wholebody/mpc/model.hpp"

namespace wholebody::mpc
{
namespace
{
constexpr double kInf = std::numeric_limits<double>::infinity();
constexpr double kNotWorse = 1e-6;  // a sweep this close to the present clearance does not reduce it
// At rest after its stop, the robot is sampled this often (a walking mover, 1 m/s, moves 2 cm between samples)
constexpr double kRestStepS = 0.02;
// A mover already inside the margin: how much deeper than now a sweep may go before the comparison with the hold asks
// when (the penetration depth orders two sweeps near the surface, not deep inside)
constexpr double kDeeperM = 0.02;

// One obstacle over the sweep: its distance now, its smallest, its last, and the robot link at the smallest.
struct Trace
{
  double present = kInf, smallest = kInf, last = kInf;
  bool at_present = false;  // it existed at the present state
  bool mover = false;       // one of the world's movers
  // When it first comes within the margin, into contact and kDeeperM deeper than now (seconds into the sweep,
  // interpolated between samples: the command's and the hold's sweeps are sampled on different grids; infinity: never)
  double margin_at = kInf, contact_at = kInf, deeper_at = kInf;
  double previous_t = 0.0, previous = kInf;  // the last exact sample, for the interpolation
  std::string link;
};

// A sweep's samples from `start` (the base's part as commands, through the tracking map): (time, state), the present
// state first: the start acts for `delay`, then every axis brakes to rest
std::vector<std::pair<double, State>> sweep_path(const StopCheckConfig & config, const State & x, const Control & start,
                                                 double delay)
{
  Eigen::Matrix<double, kNu, 1> decel;
  decel << config.base_decel, config.yaw_decel, config.arm_decel;
  // a time step short enough that no point of the robot travels more than max_sample_travel_m at velocities u
  const auto step_for = [&](const Control & u) {
    const double speed = std::abs(u(0)) + (std::abs(u(1)) + u.tail<6>().cwiseAbs().sum()) * config.lever_m;
    return speed > 0.0 ? std::min(config.step_s, config.max_sample_travel_m / speed) : config.step_s;
  };
  std::vector<std::pair<double, State>> samples{{0.0, x}};
  State at = x;
  Control u = start;
  double t = 0.0;
  // the start acts for the delay
  while (t < delay - 1e-12) {
    const double dt = std::min(step_for(u), delay - t);
    at = discrete_step(at, u, dt, config.tracking).x_next;
    t += dt;
    samples.emplace_back(t, at);
  }
  // then every axis brakes to rest: the base's axes at their limits, the arm's joints together as the MPC's hold stops
  // them (each at the constant deceleration that stops it within the same T)
  if (!u.tail<6>().isZero()) {
    double hold = config.arm_hold_min_s;
    for (int j = 0; j < 6; ++j) hold = std::max(hold, std::abs(u(2 + j)) / config.arm_decel(j));
    for (int j = 0; j < 6; ++j) decel(2 + j) = std::max(std::abs(u(2 + j)) / hold, 1e-9);
  }
  while ((u.array() != 0.0).any()) {
    const double dt = step_for(u);
    Control mean;
    for (int i = 0; i < kNu; ++i) {
      const double speed = std::abs(u(i)), drop = decel(i) * dt;
      // the axis's mean velocity over the step: it travels speed^2 / (2 a) when it comes to rest within it
      const double travelled = speed > drop ? (speed - drop / 2.0) * dt : speed * speed / (2.0 * decel(i));
      mean(i) = std::copysign(travelled / dt, u(i));
      u(i) = speed > drop ? std::copysign(speed - drop, u(i)) : 0.0;
    }
    at = discrete_step(at, mean, dt, config.tracking).x_next;
    t += dt;
    samples.emplace_back(t, at);
  }
  return samples;
}

// `u` with its base axes that are the robot's motion (`v_executed`, `omega_executed`) taken back to the commands that
// give that motion through the tracking map
Control as_command(const StopCheckConfig & config, const Control & u, bool v_executed, bool omega_executed)
{
  const TrackingModel & map = config.tracking;
  Control out = u;
  if (omega_executed) out(1) = turn_command(map, u(1));
  if (v_executed && map.speed_turn != 0.0) {
    // forward speed = v (1 - speed_turn sabs(yaw rate)), sabs(x) = sqrt(x^2 + 1e-4) - 0.01 (TrackingModel); the factor
    // reaches 0 only beyond yaw rates the MPC's limits allow (speed_turn <= 1), so a speed is left as it is there
    const double yaw = turn_rate(map, out(1));
    const double scale = 1.0 - map.speed_turn * (std::sqrt(yaw * yaw + 1e-4) - 0.01);
    if (scale > 1e-6) out(0) = u(0) / scale;
  }
  return out;
}
}  // namespace

SweepStarts sweep_starts(const StopCheckConfig & config, const Control & command, const Control & executed)
{
  // the executed velocities as the commands that give them (the map is odd and rising: signs are kept): the turn first,
  // then the speed at the turn the start takes (with speed_turn the map scales a speed command by the yaw rate the base
  // turns at, which may be the command's)
  Control motion = executed;
  motion(1) = as_command(config, executed, false, true)(1);
  SweepStarts out;
  const auto choose = [&](int i) {
    const bool against = command(i) * motion(i) < 0.0;
    out.opposes |= against;
    out.start(i) = against || std::abs(motion(i)) > std::abs(command(i)) ? motion(i) : command(i);
    out.reversed(i) = against ? command(i) : out.start(i);
  };
  for (int i = 1; i < kNu; ++i) choose(i);
  Control at_turn = executed;
  at_turn(1) = out.start(1);  // the start's turn command (as_command takes its motion)
  motion(0) = as_command(config, at_turn, true, false)(0);
  choose(0);
  return out;
}

std::vector<State> hold_path(const StopCheckConfig & config, const State & x, const Control & executed)
{
  std::vector<State> states;
  for (auto & sample : sweep_path(config, x, as_command(config, executed, true, true), config.hold_delay_s))
    states.push_back(std::move(sample.second));
  return states;
}

StopCheck::StopCheck(const CollisionModel & collision, StopCheckConfig config) : collision_(collision), config_(config)
{
  if (!(config_.delay_s >= 0.0) || !(config_.base_decel > 0.0) || !(config_.yaw_decel > 0.0) ||
      !(config_.arm_decel.array() > 0.0).all() || !(config_.margin_m >= 0.0) || !(config_.step_s > 0.0) ||
      !(config_.reach_m > 0.0) || !(config_.max_sample_travel_m > 0.0) || !(config_.lever_m > 0.0) ||
      !(config_.retreat_m >= 0.0) || !(config_.arm_hold_min_s >= 0.0))
    throw std::invalid_argument("StopCheck: delay, margin, retreat, hold >= 0; decelerations, step, reach, travel, lever > 0");
  // and finite (an infinite value passes the tests above)
  for (const double v : {config_.delay_s, config_.hold_delay_s, config_.base_decel, config_.yaw_decel, config_.margin_m,
                         config_.step_s, config_.reach_m, config_.max_sample_travel_m, config_.lever_m, config_.retreat_m,
                         config_.arm_hold_min_s})
    if (!std::isfinite(v)) throw std::invalid_argument("StopCheck: a setting is not finite");
  if (!config_.arm_decel.allFinite()) throw std::invalid_argument("StopCheck: a setting is not finite");
  if (!(config_.hold_delay_s >= 0.0 && config_.hold_delay_s <= config_.delay_s))
    throw std::invalid_argument("StopCheck: 0 <= hold_delay_s <= delay_s (the hold is sent in the cycle it is decided)");
  set_tracking(config_.tracking);
  if (config_.between_sweeps < 0) throw std::invalid_argument("StopCheck: between_sweeps >= 0");
}

void StopCheck::set_tracking(const TrackingModel & tracking)
{
  // executed velocities are taken back through the map's inverse, so it must rise
  if (!std::isfinite(tracking.turn_delta_zero) || !std::isfinite(tracking.turn_delta_inf) ||
      !(std::min(1.0 + tracking.turn_delta_zero, 1.0 + tracking.turn_delta_inf) > 0.0))
    throw std::invalid_argument("StopCheck: the tracking model's turn map must rise (g_0 and g_inf > 0, finite)");
  if ((tracking.turn_delta_zero != 0.0 || tracking.turn_delta_inf != 0.0) && !(tracking.turn_scale > 0.0 && std::isfinite(tracking.turn_scale)))
    throw std::invalid_argument("StopCheck: the tracking model's turn scale must be > 0");
  config_.tracking = tracking;
}

StopCheck::Verdict StopCheck::sweep(const State & x, const Control & start, const World & world, double now,
                                    double delay, double paired_yaw_travel,
                                    const std::map<std::string, MoverEntry> * hold_movers, double until) const
{
  // the known and perceived boxes the sweep can reach: within the robot's reach plus the base's travel
  const double v = std::abs(start(0));
  const double radius = config_.reach_m + v * delay + v * v / (2.0 * config_.base_decel);
  std::vector<ObstacleBox> statics;
  const auto & boxes = world.statics();
  const auto & bounds = world.static_bounds();
  for (std::size_t i = 0; i < boxes.size(); ++i) {
    if (bounds[i].lo.x() > x(0) + radius || bounds[i].hi.x() < x(0) - radius || bounds[i].lo.y() > x(1) + radius ||
        bounds[i].hi.y() < x(1) - radius)
      continue;
    statics.push_back(boxes[i]);
  }

  std::map<std::string, Trace> traces;  // by obstacle name; "floor" and "self/<link>" beside the world's
  const auto note = [&](const std::string & name, double distance, const std::string & link, bool present, double t) {
    Trace & trace = traces[name];
    if (present) {
      trace.present = distance;
      trace.at_present = true;
    }
    const auto entry = [&](double level, double & at) {
      if (!(distance < level) || at < kInf) return;
      at = trace.previous >= level && t > trace.previous_t
             ? trace.previous_t + (trace.previous - level) / (trace.previous - distance) * (t - trace.previous_t)
             : t;
    };
    entry(config_.margin_m, trace.margin_at);
    entry(0.0, trace.contact_at);
    if (trace.at_present) entry(trace.present - kDeeperM, trace.deeper_at);
    trace.previous_t = t;
    trace.previous = distance;
    if (distance < trace.smallest) {
      trace.smallest = distance;
      trace.link = link;
    }
    trace.last = distance;
  };
  const bool moves = (start.array() != 0.0).any();
  auto samples = sweep_path(config_, x, start, delay);
  // the yaw the sweep turns through, sample by sample (one wrapped difference of the ends under-reports a travel beyond
  // pi)
  double yaw_travel = 0.0;
  for (std::size_t k = 1; k < samples.size(); ++k)
    yaw_travel += std::abs(std::remainder(samples[k].second(2) - samples[k - 1].second(2), 2.0 * M_PI));
  const double stopped = samples.back().first;
  // at rest at its stop until `until`, the movers walking on
  for (double t = stopped + kRestStepS; t < until + kRestStepS - 1e-9; t += kRestStepS)
    samples.emplace_back(std::min(t, until), samples.back().second);
  // The cull: past the present state an obstacle is measured only when its lower bound is within a threshold above
  // every value of it the result reads: the margin plus the retreat (whether it passes; a box inside the margin must
  // retreat by retreat_m, so a bound above that settles its last), the between-sweeps trigger (sweeps_of compares the
  // world obstacles' distance with it) and the smallest distance measured so far (the closest pair a clear sweep
  // reports: a bound above it is never that pair). Beyond the threshold its bound is noted as its last value only. The
  // cull applies to the static obstacles; the movers are measured at every sample (below).
  const double keep = config_.cull ? std::max(config_.margin_m + config_.retreat_m,
                                              config_.margin_m + config_.lever_m * std::max(yaw_travel, paired_yaw_travel) / 2.0)
                                   : kInf;
  double measured = kInf;  // the smallest distance measured so far
  const auto look = [&](const State & at, double t, bool present) {
    const double floor = collision_.floor_distance(at);
    if (std::isfinite(floor)) {
      note("floor", floor, "panel", present, t);
      measured = std::min(measured, floor);
    }
    // the robot itself, each pair on its own trace (one trace for every link would let a link retreating inside the
    // margin mask another entering it): the panel against the self links, and against the base
    const std::vector<std::string> & self_links = collision_.config().self_links;
    for (const auto & [link, d] : collision_.self_distances(at)) {
      if (std::find(self_links.begin(), self_links.end(), link) == self_links.end()) continue;
      note("self/" + link, d, "panel", present, t);
      measured = std::min(measured, d);
    }
    const double base = collision_.panel_base_distance(at);
    if (std::isfinite(base)) {
      note("self/base", base, "panel", present, t);
      measured = std::min(measured, base);
    }
    const double below = present ? kInf : std::max(keep, measured);
    std::vector<NearestPair> pairs = collision_.nearest_each(at, statics, below);
    // the movers at t, measured at every sample (the comparison with the hold reads a mover's entry times and last
    // distance, which a skipped sample would interpolate across or leave as a lower bound)
    const std::vector<ObstacleBox> movers = world.movers_at(t, now);
    if (!movers.empty()) {
      const std::vector<NearestPair> exact = collision_.nearest_each(at, movers, kInf);
      pairs.insert(pairs.end(), exact.begin(), exact.end());
    }
    for (std::size_t i = 0; i < pairs.size(); ++i) {
      const NearestPair & pair = pairs[i];
      if (i >= statics.size()) traces[pair.obstacle].mover = true;
      if (!pair.exact) {
        traces[pair.obstacle].last = pair.distance;
        continue;
      }
      note(pair.obstacle, pair.distance, pair.link, present, t);
      measured = std::min(measured, pair.distance);
    }
  };
  for (std::size_t k = 0; k < samples.size(); ++k) look(samples[k].second, samples[k].first, k == 0);

  Verdict verdict;
  verdict.duration = stopped;
  verdict.yaw_travel = yaw_travel;
  verdict.min_distance = kInf;
  verdict.obstacle_distance = kInf;
  double worst = kInf;  // of the failing obstacles: the one deepest below what it must keep
  for (const auto & [name, trace] : traces) {
    if (name != "floor" && name.rfind("self/", 0) != 0)
      verdict.obstacle_distance = std::min(verdict.obstacle_distance, trace.smallest);
    if (trace.at_present && trace.present < 0.0) verdict.intrusion = true;
    bool passes;
    if (trace.smallest >= config_.margin_m) {
      passes = true;
    } else if (trace.at_present && trace.present < config_.margin_m) {
      // already inside the margin: never closer than now, and a moving sweep ends farther away
      passes = trace.smallest >= trace.present - kNotWorse && (!moves || trace.last >= trace.present + config_.retreat_m);
    } else {
      passes = false;  // it would enter the margin
    }
    if (!passes && trace.mover && hold_movers != nullptr) {  // no worse than holding
      const auto it = hold_movers->find(name);
      if (it != hold_movers->end()) {
        const MoverEntry & hold = it->second;
        if (!(trace.at_present && trace.present < config_.margin_m)) {
          // within its margin and in contact no sooner than holding
          passes = trace.margin_at >= hold.margin_at && trace.contact_at >= hold.contact_at;
        } else {
          // already inside the margin (both enter it at once, so the entries alone would let any command pass): no
          // closer than the hold comes, at its closest and at the end, kDeeperM deeper than now no sooner (deep inside,
          // where the depth stops ordering the two) and, not yet in contact, in contact no sooner
          passes = trace.smallest >= hold.smallest - kNotWorse && trace.last >= hold.last - kNotWorse &&
                   trace.deeper_at >= hold.deeper_at && (trace.present < 0.0 || trace.contact_at >= hold.contact_at);
        }
      }
    }
    if (trace.mover)
      verdict.movers[name] = MoverEntry{trace.margin_at, trace.contact_at, trace.deeper_at, trace.smallest, trace.last};
    if (!passes) {
      verdict.clear = false;
      verdict.movers_only = verdict.movers_only && trace.mover;
      if (trace.smallest < worst) {
        worst = trace.smallest;
        verdict.link = trace.link;
        verdict.obstacle = name;
        verdict.min_distance = trace.smallest;
      }
    } else if (verdict.clear && trace.smallest < verdict.min_distance) {
      verdict.link = trace.link;
      verdict.obstacle = name;
      verdict.min_distance = trace.smallest;
    }
  }
  return verdict;
}

// A stop between the full turn and the turn stopped at once can lie outside both (a corner by about a b / (a + b) times
// the turn, (a, b) the corner from the turning point); measured on the simulated robot, up to 8 mm against the two, 2.9
// mm against five. So when a world obstacle comes within the margin plus lever_m times half the turn of either, the
// stops between are swept as well (the turn's motion scaled evenly).
StopCheck::Verdict StopCheck::sweeps_of(const State & x, const Control & start, const World & world, double now,
                                        double delay, int & count, const std::map<std::string, MoverEntry> * hold_movers,
                                        double until) const
{
  const auto scaled = [&](Control u, double share) {  // the turn's motion times `share`, as a command
    u(1) = turn_command(config_.tracking, share * turn_rate(config_.tracking, u(1)));
    return u;
  };
  const Verdict full = sweep(x, start, world, now, delay, 0.0, hold_movers, until);
  ++count;
  Verdict best = full;
  std::map<std::string, MoverEntry> movers = full.movers;  // each mover's earliest entries over every sweep run
  const auto consider = [&](const Verdict & verdict) {
    ++count;
    for (const auto & [name, entry] : verdict.movers) {
      const auto [it, fresh] = movers.try_emplace(name, entry);
      if (!fresh) {  // the hold's worst over its sweeps
        it->second.margin_at = std::min(it->second.margin_at, entry.margin_at);
        it->second.contact_at = std::min(it->second.contact_at, entry.contact_at);
        it->second.deeper_at = std::min(it->second.deeper_at, entry.deeper_at);
        it->second.smallest = std::min(it->second.smallest, entry.smallest);
        it->second.last = std::min(it->second.last, entry.last);
      }
    }
    if (best.clear && (!verdict.clear || verdict.min_distance < best.min_distance)) best = verdict;
  };
  const auto done = [&]() {
    best.movers = movers;
    return best;
  };
  // A sweep that fails ends the search, the hold's included when the comparison gathers its movers' entries: the hold's
  // reference then comes from the sweeps run so far, its full turn first. Conservative: an entry the skipped sweeps
  // would have made later only lets fewer commands pass.
  if (start(1) == 0.0 || !best.clear) return done();
  const Verdict straight = sweep(x, scaled(start, 0.0), world, now, delay, full.yaw_travel, hold_movers, until);
  consider(straight);
  const double nearest = std::min(full.obstacle_distance, straight.obstacle_distance);
  if (!best.clear || nearest >= config_.margin_m + config_.lever_m * full.yaw_travel / 2.0) return done();
  for (int k = 1; k <= config_.between_sweeps && best.clear; ++k)
    consider(sweep(x, scaled(start, static_cast<double>(k) / (config_.between_sweeps + 1)), world, now, delay,
                   full.yaw_travel, hold_movers, until));
  return done();
}

StopCheckResult StopCheck::check(const State & x, const Control & command, const Control & executed, const World & world,
                                 double now) const
{
  StopCheckResult result;
  if (!x.allFinite() || !command.allFinite() || !executed.allFinite() || !std::isfinite(now)) {
    result.ok = false;
    result.reason = "invalid";
    return result;
  }
  // per axis the larger of the two in command space; where they oppose, the motion the robot has (it must stop first)
  // and, in a second sweep, the commanded one (the robot follows it once the first has stopped): both must pass
  const SweepStarts starts = sweep_starts(config_, command, executed);
  // The base may stop its turn sooner than the yaw braking assumes (the simulated robot does, for the distance it
  // drives, and brakes its speed harder too), so a turning start is also swept with its turn stopped at once, and near
  // an obstacle with stops between (sweeps_of)
  int count = 0;
  const Verdict first = sweeps_of(x, starts.start, world, now, config_.delay_s, count);
  Verdict proposed = first;
  if (starts.opposes && proposed.clear) {
    const Verdict other = sweeps_of(x, starts.reversed, world, now, config_.delay_s, count);
    if (!other.clear || other.min_distance < proposed.min_distance) proposed = other;
  }
  // Failing on movers alone, the command passes against them where it is no worse than holding: it brings each into its
  // margin and into contact no sooner than the hold does (a signed distance cannot order two sweeps that both overlap a
  // mover: the penetration depth stops growing). The hold's sweeps give each mover's earliest entries, and the
  // command's sweeps run again judged against them, both with the robot at rest after its stop until the command's
  // sweep ends (the movers walk on)
  if (!proposed.clear && proposed.movers_only) {
    // one window for every sweep compared: the latest of the command's starts' stops and the hold's (the first pass's
    // verdict may be its turn stopped at once, or the reversed start's)
    const Control hold = as_command(config_, executed, true, true);
    double until = std::max(sweep_path(config_, x, starts.start, config_.delay_s).back().first,
                            sweep_path(config_, x, hold, config_.hold_delay_s).back().first);
    if (starts.opposes) until = std::max(until, sweep_path(config_, x, starts.reversed, config_.delay_s).back().first);
    result.mover_compared = true;
    const Verdict reference = sweeps_of(x, hold, world, now, config_.hold_delay_s, count, nullptr, until);
    Verdict again = sweeps_of(x, starts.start, world, now, config_.delay_s, count, &reference.movers, until);
    if (starts.opposes && again.clear) {
      const Verdict other = sweeps_of(x, starts.reversed, world, now, config_.delay_s, count, &reference.movers, until);
      if (!other.clear || other.min_distance < again.min_distance) again = other;
    }
    proposed = again;
    result.mover_passed = proposed.clear;
  }
  result.sweeps = count;
  result.ok = proposed.clear;
  result.link = proposed.link;
  result.obstacle = proposed.obstacle;
  result.min_distance_m = proposed.min_distance;
  result.stop_time_s = proposed.duration;
  if (proposed.intrusion) {
    result.incident = true;
    result.reason = "intrusion";
  } else if (!result.ok) {
    // would refusing the command be enough? the hold is sent now and acts after the transport delay (swept with the
    // command's delay, a refusal one cycle after an allowance near the margin would have no room by construction): it
    // brakes from the executed velocities after hold_delay_s, swept as a start is (sweeps_of: its turn stopped at once
    // and, near an obstacle, the stops between)
    const Control hold = as_command(config_, executed, true, true);
    const bool room = sweeps_of(x, hold, world, now, config_.hold_delay_s, result.room_sweeps).clear;
    result.incident = !room;
    result.reason = room ? "would_collide" : "no_stopping_room";
  }
  return result;
}

StopCheckResult StopCheck::hold(const State & x, const Control & executed, const World & world, double now) const
{
  StopCheckResult result;
  if (!x.allFinite() || !executed.allFinite() || !std::isfinite(now)) {
    result.ok = false;
    result.reason = "invalid";
    return result;
  }
  const Verdict room = sweeps_of(x, as_command(config_, executed, true, true), world, now, config_.hold_delay_s,
                                 result.sweeps);
  result.ok = room.clear;
  result.link = room.link;
  result.obstacle = room.obstacle;
  result.min_distance_m = room.min_distance;
  result.stop_time_s = room.duration;
  result.incident = room.intrusion || !room.clear;
  result.reason = room.intrusion ? "intrusion" : room.clear ? "" : "no_stopping_room";
  return result;
}

StopCheckConfig stop_check_config(const MpcConfig & config, const Limits & limits, double control_period_s,
                                  double command_delay_s)
{
  if (!(control_period_s > 0.0) || !(command_delay_s >= 0.0))
    throw std::invalid_argument("stop_check_config: a positive control period and a delay >= 0");
  StopCheckConfig bounds;
  bounds.delay_s = control_period_s + command_delay_s;
  bounds.hold_delay_s = command_delay_s;
  bounds.base_decel = limits.decel;
  bounds.yaw_decel = limits.yaw_decel;
  bounds.arm_decel = limits.qdd_max;
  bounds.tracking = config.tracking;
  return bounds;
}
}  // namespace wholebody::mpc
