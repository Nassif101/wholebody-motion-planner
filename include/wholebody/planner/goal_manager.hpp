#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "wholebody/routing/types.hpp"

namespace wholebody::planner
{
struct GoalEnvironment
{
  std::uint64_t map = 0, footprint = 0, configuration = 0;
  bool operator==(const GoalEnvironment & other) const
  {
    return map == other.map && footprint == other.footprint && configuration == other.configuration;
  }
};

struct GoalSubmission
{
  std::uint64_t epoch = 1;
  std::string client;
  std::uint64_t client_request = 0;
  wholebody::routing::Pose2 target;
  double timeout_s = 120.0;
};

enum class GoalState { Planning, Tracking, Reached, Failed, TimedOut, Superseded, Canceled };
const char * to_string(GoalState state);
enum class GoalAction { Applied, Accepted, Scheduled, Duplicate, Rejected, Stale, Backpressure, NoChange };
const char * to_string(GoalAction action);
enum class GoalEventKind
{
  Queued, Accepted, Rejected, Superseded, ReplanRequested, RouteAccepted,
  Reached, Failed, TimedOut, Canceled, Reset, EnvironmentChanged,
  Blocked  // a worker stands in the way and no route is taken (a report: the goal stays as it is)
};
const char * to_string(GoalEventKind kind);

struct GoalRecord
{
  GoalSubmission submission;
  wholebody::routing::Revisions search_token;
  std::uint64_t input_sequence = 0, route_id = 0;  // Last accepted route; terminal states retain it for history only.
  double accepted_at = 0.0, deadline = 0.0;
  std::optional<double> scheduled_for;
  GoalState state = GoalState::Planning;
};

struct GoalAcknowledgement
{
  GoalAction action = GoalAction::Rejected;
  std::optional<GoalAction> duplicate_of;  // Preserve the recorded outcome when action is Duplicate.
  std::uint64_t goal_id = 0, input_sequence = 0, route_id = 0;
  std::optional<wholebody::routing::Revisions> search_token;
  std::string reason;
};

struct GoalEvent
{
  std::uint64_t sequence = 0, input_sequence = 0;
  GoalEventKind kind = GoalEventKind::Rejected;
  double applied_at = 0.0;
  std::optional<double> scheduled_for;
  std::optional<GoalRecord> goal;
  std::string client;
  std::uint64_t client_request = 0, epoch = 0, requested_epoch = 0;
  std::string reason;
  // The submission the event concerns, also when no goal record exists (queued, rejected, or canceled before it was
  // applied): its target and timeout
  std::optional<GoalSubmission> request;
};

struct GoalManagerLimits
{
  std::size_t max_scheduled = 128;
  std::size_t max_events = 512;  // Must fit reset's queued cancellations + active cancellation + reset.
  std::size_t max_clients = 32;
  std::size_t receipts_per_client = 64;
  std::size_t max_client_bytes = 64;
  std::size_t max_reason_bytes = 256;
};

struct GoalAdvance
{
  bool complete = true;
  double applied_at = 0.0;
  std::size_t scheduled_applied = 0;
};

// No ROS, simulator or wall-clock dependency. The caller supplies the time.
// advance(now) applies an expired current goal first, then due submissions in requested-time /
// input-sequence order, all at now (never a fabricated earlier application timestamp).
// Same-epoch time cannot move backwards. Only reset creates a new epoch and may restart time.
//
// A full journal causes explicit backpressure, never silent event loss. Drain take_events(), then
// retry advance at the same boundary before making other mutations or advancing physical execution.
// Per-client request IDs increase monotonically within an epoch. Recent identical duplicates return
// their recorded acknowledgement; expired/out-of-order IDs reject instead of starting another goal.
// Rejected requests reserve neither IDs nor receipt entries. Queued requests reserve their ID on intake.
// Calls are serialized by the owning planner; validators must not re-enter the manager.
class GoalManager
{
public:
  using Validator = std::function<std::optional<std::string>(
    const wholebody::routing::Pose2 &, const GoalEnvironment &)>;

  explicit GoalManager(GoalManagerLimits limits = {}, Validator validator = {}, GoalEnvironment environment = {});
  ~GoalManager();
  GoalManager(GoalManager &&) noexcept;
  GoalManager & operator=(GoalManager &&) noexcept;
  GoalManager(const GoalManager &) = delete;
  GoalManager & operator=(const GoalManager &) = delete;

  double time() const;
  std::uint64_t epoch() const;
  const GoalEnvironment & environment() const;
  const std::optional<GoalRecord> & current() const;
  bool active() const;
  std::optional<wholebody::routing::Revisions> pending_search() const;
  bool matches(const wholebody::routing::Revisions & token) const;
  std::size_t scheduled_count() const;
  std::size_t journal_size() const;
  bool backpressured() const;

  GoalAcknowledgement submit(GoalSubmission request);
  GoalAcknowledgement schedule(GoalSubmission request, double requested_at);
  GoalAdvance advance(double now);
  GoalAcknowledgement request_replan();
  // Ends the active goal and every scheduled submission (Canceled events) in the same epoch; Rejected
  // "no_goal" when neither exists.
  GoalAcknowledgement cancel(std::string reason);
  // The routing inputs changed (map, footprint or configuration revision). `replan` (the default): an active goal
  // returns to planning on the new inputs. Without it (a route the caller found still clear on
  // the new map) a tracked route stays; a search in flight restarts all the same.
  GoalAcknowledgement update_environment(GoalEnvironment environment, bool replan = true);
  GoalAcknowledgement accept_route(const wholebody::routing::Revisions & token);
  GoalAcknowledgement fail_search(const wholebody::routing::Revisions & token, std::string reason);
  GoalAcknowledgement note_reached(std::uint64_t goal_id);
  GoalAcknowledgement note_failed(std::uint64_t goal_id, std::string reason);
  // Reports the active goal blocked (a Blocked event). Not an end: the goal keeps its
  // state (Planning or Tracking) and its deadline. Stale for a goal that is not the active one.
  GoalAcknowledgement note_blocked(std::uint64_t goal_id, std::string reason);
  GoalAcknowledgement reset(double now = 0.0, GoalEnvironment environment = {});

  std::vector<GoalEvent> take_events(std::size_t maximum = std::numeric_limits<std::size_t>::max());
private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace wholebody::planner
