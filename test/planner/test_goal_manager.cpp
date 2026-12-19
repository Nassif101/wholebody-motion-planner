#include <gtest/gtest.h>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include "wholebody/planner/goal_manager.hpp"

namespace planner = wholebody::planner;
namespace routing = wholebody::routing;
namespace
{
planner::GoalSubmission request(std::uint64_t id, double x = 1.0, double timeout = 120.0,
                                 std::string client = "script", std::uint64_t epoch = 1)
{
  return {epoch,std::move(client),id,{x,2.0,0.3},timeout};
}

std::vector<planner::GoalEventKind> kinds(const std::vector<planner::GoalEvent> & events)
{
  std::vector<planner::GoalEventKind> result;
  for (const auto & event : events) result.push_back(event.kind);
  return result;
}
}  // namespace

TEST(GoalManager, AcceptedGoalHasBackendIdentityAndDeadline)
{
  planner::GoalManager manager({}, {}, {3,4,5});
  ASSERT_TRUE(manager.advance(2.0).complete);
  const auto acknowledgement = manager.submit(request(1,1.0,10.0));
  ASSERT_EQ(acknowledgement.action,planner::GoalAction::Accepted);
  ASSERT_TRUE(acknowledgement.search_token);
  EXPECT_EQ(*acknowledgement.search_token,(routing::Revisions{1,1,1,3,4,5}));
  ASSERT_TRUE(manager.current());
  EXPECT_DOUBLE_EQ(manager.current()->accepted_at,2.0);
  EXPECT_DOUBLE_EQ(manager.current()->deadline,12.0);
  EXPECT_EQ(manager.current()->state,planner::GoalState::Planning);
  EXPECT_EQ(manager.current()->route_id,0u);
  EXPECT_TRUE(manager.matches(*acknowledgement.search_token));
  EXPECT_TRUE(manager.active());
}

TEST(GoalManager, InvalidSubmissionDoesNotPreemptOrReserveItsClientRequest)
{
  planner::GoalManager manager({}, [](const routing::Pose2 & pose,const planner::GoalEnvironment &)
    -> std::optional<std::string> { return pose.x < 0 ? std::optional<std::string>("outside map") : std::nullopt; });
  const auto a = manager.submit(request(1));
  ASSERT_TRUE(a.search_token);
  auto invalid = request(2);
  invalid.target.yaw = std::numeric_limits<double>::quiet_NaN();
  EXPECT_EQ(manager.submit(invalid).action,planner::GoalAction::Rejected);
  EXPECT_EQ(manager.submit(request(2,-1)).action,planner::GoalAction::Rejected);
  EXPECT_EQ(manager.pending_search(),a.search_token);
  const auto corrected = manager.submit(request(2,3));
  EXPECT_EQ(corrected.action,planner::GoalAction::Accepted);
  EXPECT_EQ(corrected.goal_id,a.goal_id+1);
  EXPECT_EQ(corrected.search_token->request,a.search_token->request+1);
}

TEST(GoalManager, RapidReplacementsArchiveOldGoalsAndRejectTheirResults)
{
  planner::GoalManager manager;
  const auto a = manager.submit(request(1,1));
  const auto b = manager.submit(request(2,2));
  const auto c = manager.submit(request(3,3));
  ASSERT_TRUE(a.search_token && b.search_token && c.search_token);
  EXPECT_EQ(manager.accept_route(*a.search_token).action,planner::GoalAction::Stale);
  EXPECT_EQ(manager.fail_search(*b.search_token,"late no_path").action,planner::GoalAction::Stale);
  const auto route = manager.accept_route(*c.search_token);
  EXPECT_EQ(route.action,planner::GoalAction::Applied);
  EXPECT_EQ(route.route_id,1u);
  EXPECT_EQ(manager.current()->state,planner::GoalState::Tracking);
  EXPECT_FALSE(manager.pending_search());
  const auto events = manager.take_events();
  ASSERT_EQ(events.size(),6u);
  EXPECT_EQ(kinds(events),(std::vector<planner::GoalEventKind>{planner::GoalEventKind::Accepted,
    planner::GoalEventKind::Superseded,planner::GoalEventKind::Accepted,
    planner::GoalEventKind::Superseded,planner::GoalEventKind::Accepted,planner::GoalEventKind::RouteAccepted}));
  ASSERT_TRUE(events[1].goal);
  EXPECT_EQ(events[1].goal->state,planner::GoalState::Superseded);
  EXPECT_EQ(events[1].goal->search_token.goal,a.goal_id);
  EXPECT_EQ(events[3].goal->search_token.goal,b.goal_id);
  for (std::size_t i = 1; i < events.size(); ++i) EXPECT_LT(events[i-1].sequence,events[i].sequence);
}

TEST(GoalManager, SameGoalReplanPreservesDeadlineAndDistinguishesNewDestination)
{
  planner::GoalManager manager;
  const auto a = manager.submit(request(1,1,10));
  ASSERT_EQ(manager.accept_route(*a.search_token).action,planner::GoalAction::Applied);
  manager.advance(2.0);
  const auto replanned = manager.request_replan();
  ASSERT_TRUE(replanned.search_token);
  EXPECT_EQ(replanned.goal_id,a.goal_id);
  EXPECT_GT(replanned.search_token->request,a.search_token->request);
  EXPECT_EQ(manager.current()->route_id,1u);
  EXPECT_DOUBLE_EQ(manager.current()->accepted_at,0.0);
  EXPECT_DOUBLE_EQ(manager.current()->deadline,10.0);
  EXPECT_EQ(manager.accept_route(*a.search_token).action,planner::GoalAction::Stale);
  EXPECT_EQ(manager.accept_route(*replanned.search_token).route_id,2u);
  const auto b = manager.submit(request(2,1,10));  // Same coordinates but a new accepted destination request.
  EXPECT_NE(b.goal_id,a.goal_id);
  EXPECT_EQ(manager.current()->route_id,0u);
  EXPECT_DOUBLE_EQ(manager.current()->deadline,12.0);
}

TEST(GoalManager, EveryEnvironmentRevisionParticipatesInSearchIdentity)
{
  planner::GoalManager manager({}, {}, {1,2,3});
  const auto a = manager.submit(request(1));
  ASSERT_TRUE(a.search_token);
  for (int field = 0; field < 6; ++field) {
    auto altered = *a.search_token;
    auto * value = field == 0 ? &altered.epoch : field == 1 ? &altered.goal : field == 2 ? &altered.request :
      field == 3 ? &altered.map : field == 4 ? &altered.footprint : &altered.configuration;
    ++*value;
    EXPECT_FALSE(manager.matches(altered));
  }
  EXPECT_EQ(manager.update_environment({1,2,3}).action,planner::GoalAction::NoChange);
  const auto changed = manager.update_environment({9,8,7});
  ASSERT_TRUE(changed.search_token);
  EXPECT_EQ(changed.search_token->map,9u);
  EXPECT_EQ(changed.search_token->footprint,8u);
  EXPECT_EQ(changed.search_token->configuration,7u);
  EXPECT_FALSE(manager.matches(*a.search_token));
  EXPECT_EQ(manager.fail_search(*a.search_token,"stale").action,planner::GoalAction::Stale);
  EXPECT_EQ(manager.accept_route(*changed.search_token).action,planner::GoalAction::Applied);
}

// the route map changes whenever the lidar confirms or clears something. A route that is
// still clear keeps being tracked (no hold, no new search); a search in flight restarts on the new inputs.
TEST(GoalManager, AnEnvironmentUpdateWithoutReplanKeepsATrackedRoute)
{
  planner::GoalManager manager({},{},{1,2,3});
  const auto a = manager.submit(request(1,1,2));
  ASSERT_TRUE(a.search_token);
  ASSERT_EQ(manager.accept_route(*a.search_token).action,planner::GoalAction::Applied);
  ASSERT_EQ(manager.current()->state,planner::GoalState::Tracking);
  const auto route = manager.current()->route_id;
  manager.take_events();
  const auto kept = manager.update_environment({4,2,3},false);
  EXPECT_EQ(kept.action,planner::GoalAction::Applied);
  EXPECT_EQ(manager.environment().map,4u);
  EXPECT_EQ(manager.current()->state,planner::GoalState::Tracking);
  EXPECT_EQ(manager.current()->route_id,route);
  EXPECT_FALSE(manager.pending_search());
  EXPECT_EQ(kinds(manager.take_events()),(std::vector<planner::GoalEventKind>{planner::GoalEventKind::EnvironmentChanged}));
  // a later replan of the same goal searches on the new map
  const auto replan = manager.request_replan();
  ASSERT_TRUE(replan.search_token);
  EXPECT_EQ(replan.search_token->map,4u);
  // while that search is pending, another map change restarts it: the old token is stale
  const auto restarted = manager.update_environment({5,2,3},false);
  ASSERT_TRUE(restarted.search_token);
  EXPECT_EQ(restarted.search_token->map,5u);
  EXPECT_FALSE(manager.matches(*replan.search_token));
  EXPECT_EQ(manager.accept_route(*replan.search_token).action,planner::GoalAction::Stale);
  EXPECT_EQ(manager.accept_route(*restarted.search_token).action,planner::GoalAction::Applied);
  // the default still replans a tracked route
  manager.update_environment({6,2,3});
  EXPECT_EQ(manager.current()->state,planner::GoalState::Planning);
}

TEST(GoalManager, EqualTimeScheduledGoalsUseInputOrderAtActualBoundary)
{
  planner::GoalManager manager;
  const auto a = manager.schedule(request(1,1,2),5.0);
  const auto b = manager.schedule(request(2,2,2),5.0);
  EXPECT_EQ(a.action,planner::GoalAction::Scheduled);
  EXPECT_EQ(b.action,planner::GoalAction::Scheduled);
  EXPECT_LT(a.input_sequence,b.input_sequence);
  EXPECT_FALSE(manager.current());
  EXPECT_EQ(manager.advance(4.99).scheduled_applied,0u);
  const auto result = manager.advance(5.2);
  EXPECT_TRUE(result.complete);
  EXPECT_EQ(result.scheduled_applied,2u);
  ASSERT_TRUE(manager.current());
  EXPECT_DOUBLE_EQ(manager.current()->submission.target.x,2.0);
  EXPECT_DOUBLE_EQ(manager.current()->accepted_at,5.2);
  EXPECT_DOUBLE_EQ(manager.current()->deadline,7.2);
  EXPECT_EQ(manager.current()->scheduled_for,std::optional<double>(5.0));
  EXPECT_EQ(manager.scheduled_count(),0u);
  const auto events = manager.take_events();
  ASSERT_EQ(events.size(),5u);
  EXPECT_EQ(events[2].kind,planner::GoalEventKind::Accepted);
  EXPECT_EQ(events[3].kind,planner::GoalEventKind::Superseded);
  EXPECT_EQ(events[4].kind,planner::GoalEventKind::Accepted);
  for (std::size_t i = 2; i < events.size(); ++i) EXPECT_DOUBLE_EQ(events[i].applied_at,5.2);
}

TEST(GoalManager, DeadlineIsAppliedBeforeDueInputsAtTheSameBoundary)
{
  planner::GoalManager manager;
  const auto a = manager.submit(request(1,1,3));
  manager.schedule(request(2,2,2),3.0);
  manager.take_events();
  const auto result = manager.advance(10.0);
  EXPECT_TRUE(result.complete);
  EXPECT_EQ(result.scheduled_applied,1u);
  const auto events = manager.take_events();
  ASSERT_EQ(events.size(),2u);
  EXPECT_EQ(events[0].kind,planner::GoalEventKind::TimedOut);
  EXPECT_EQ(events[0].goal->search_token.goal,a.goal_id);
  EXPECT_EQ(events[1].kind,planner::GoalEventKind::Accepted);
  EXPECT_DOUBLE_EQ(events[0].applied_at,10.0);
  EXPECT_DOUBLE_EQ(events[1].applied_at,10.0);
  EXPECT_DOUBLE_EQ(manager.current()->accepted_at,10.0);
  EXPECT_DOUBLE_EQ(manager.current()->deadline,12.0);
  EXPECT_EQ(manager.current()->scheduled_for,std::optional<double>(3.0));
}

TEST(GoalManager, ScheduleOrderUsesRequestedTimeBeforeInputSequence)
{
  planner::GoalManager manager;
  manager.schedule(request(1,10),10.0);
  manager.schedule(request(2,5),5.0);
  manager.take_events();
  EXPECT_EQ(manager.advance(11).scheduled_applied,2u);
  const auto events = manager.take_events();
  ASSERT_EQ(events.size(),3u);
  EXPECT_DOUBLE_EQ(events.front().goal->submission.target.x,5.0);
  EXPECT_DOUBLE_EQ(events.back().goal->submission.target.x,10.0);
}

TEST(GoalManager, ScheduledDuplicateAfterApplicationReturnsRecordedReceipt)
{
  planner::GoalManager manager;
  const auto original = request(1);
  manager.schedule(original,2.0);
  manager.advance(3.0);
  const auto goal = manager.current()->search_token.goal;
  manager.take_events();
  const auto duplicate = manager.schedule(original,2.0);
  EXPECT_EQ(duplicate.action,planner::GoalAction::Duplicate);
  EXPECT_EQ(duplicate.duplicate_of,std::optional<planner::GoalAction>(planner::GoalAction::Accepted));
  EXPECT_EQ(duplicate.goal_id,goal);
  EXPECT_EQ(manager.journal_size(),0u);
  EXPECT_EQ(manager.scheduled_count(),0u);
  EXPECT_EQ(manager.schedule(request(2),2.0).action,planner::GoalAction::Rejected);
}

TEST(GoalManager, RecentDuplicateIsIdempotentAndConflictingPayloadRejects)
{
  planner::GoalManager manager;
  const auto original = request(1);
  const auto accepted = manager.submit(original);
  manager.take_events();
  manager.advance(1.0);
  EXPECT_EQ(manager.submit(original).action,planner::GoalAction::Duplicate);
  EXPECT_EQ(manager.journal_size(),0u);
  EXPECT_EQ(manager.submit(request(1,99)).action,planner::GoalAction::Rejected);
  EXPECT_EQ(manager.current()->search_token.goal,accepted.goal_id);
  EXPECT_DOUBLE_EQ(manager.current()->submission.target.x,1.0);
  EXPECT_EQ(manager.schedule(original,2.0).action,planner::GoalAction::Rejected);
}

TEST(GoalManager, ExpiredReceiptNeverReactivatesAnOldRequest)
{
  planner::GoalManagerLimits limits;
  limits.receipts_per_client = 2;
  planner::GoalManager manager(limits);
  manager.submit(request(1,1));
  manager.submit(request(2,2));
  const auto current = manager.submit(request(3,3));
  EXPECT_EQ(manager.submit(request(1,1)).action,planner::GoalAction::Rejected);
  EXPECT_EQ(manager.submit(request(3,3)).action,planner::GoalAction::Duplicate);
  EXPECT_EQ(manager.current()->search_token.goal,current.goal_id);
  EXPECT_DOUBLE_EQ(manager.current()->submission.target.x,3.0);
}

TEST(GoalManager, FailedValidationDoesNotPoisonFutureClientIds)
{
  planner::GoalManager manager;
  auto invalid = request(100);
  invalid.timeout_s = -1;
  EXPECT_EQ(manager.submit(invalid).action,planner::GoalAction::Rejected);
  EXPECT_EQ(manager.submit(request(1)).action,planner::GoalAction::Accepted);
  EXPECT_EQ(manager.submit(request(100)).action,planner::GoalAction::Accepted);
}

TEST(GoalManager, BoundsClientsScheduledQueueAndPendingReceipts)
{
  planner::GoalManagerLimits limits;
  limits.max_clients = 1;
  limits.max_scheduled = 2;
  limits.receipts_per_client = 1;
  planner::GoalManager manager(limits);
  EXPECT_EQ(manager.schedule(request(1),2).action,planner::GoalAction::Scheduled);
  EXPECT_EQ(manager.schedule(request(2),3).action,planner::GoalAction::Backpressure);
  EXPECT_EQ(manager.submit(request(1,1,120,"another")).action,planner::GoalAction::Backpressure);
  EXPECT_EQ(manager.scheduled_count(),1u);
  manager.advance(2);
  EXPECT_EQ(manager.schedule(request(2),3).action,planner::GoalAction::Scheduled);

  limits.max_scheduled = 1;
  limits.receipts_per_client = 64;
  planner::GoalManager queue(limits);
  EXPECT_EQ(queue.schedule(request(1),2).action,planner::GoalAction::Scheduled);
  EXPECT_EQ(queue.schedule(request(2),3).action,planner::GoalAction::Backpressure);
  queue.advance(2);
  EXPECT_EQ(queue.schedule(request(2),3).action,planner::GoalAction::Scheduled);
}

TEST(GoalManager, JournalBackpressurePreservesStateAndCanResumeAtSameBoundary)
{
  planner::GoalManagerLimits limits;
  limits.max_scheduled = 0;
  limits.max_events = 2;
  planner::GoalManager manager(limits);
  const auto a = manager.submit(request(1,1,2));
  ASSERT_EQ(manager.accept_route(*a.search_token).action,planner::GoalAction::Applied);
  EXPECT_EQ(manager.journal_size(),2u);
  EXPECT_EQ(manager.submit(request(2)).action,planner::GoalAction::Backpressure);
  EXPECT_EQ(manager.current()->search_token.goal,a.goal_id);
  EXPECT_EQ(manager.take_events(1).size(),1u);
  EXPECT_EQ(manager.submit(request(2)).action,planner::GoalAction::Backpressure);  // replacement needs two events
  manager.take_events();
  const auto b = manager.submit(request(2,2,2));
  ASSERT_EQ(b.action,planner::GoalAction::Accepted);
  EXPECT_EQ(manager.journal_size(),2u);
  EXPECT_FALSE(manager.advance(3.0).complete);
  EXPECT_TRUE(manager.backpressured());
  EXPECT_FALSE(manager.pending_search());
  EXPECT_EQ(manager.accept_route(*b.search_token).action,planner::GoalAction::Backpressure);
  const auto prior = manager.take_events();
  EXPECT_EQ(kinds(prior),(std::vector<planner::GoalEventKind>{planner::GoalEventKind::Superseded,
    planner::GoalEventKind::Accepted}));
  EXPECT_TRUE(manager.advance(3.0).complete);
  EXPECT_FALSE(manager.backpressured());
  EXPECT_EQ(manager.current()->state,planner::GoalState::TimedOut);
  EXPECT_EQ(manager.take_events().front().kind,planner::GoalEventKind::TimedOut);
}

TEST(GoalManager, PartialScheduledAdvanceNeverDropsOrReordersDueInputs)
{
  planner::GoalManagerLimits limits;
  limits.max_scheduled = 2;
  limits.max_events = 4;
  planner::GoalManager manager(limits);
  manager.schedule(request(1,1),2);
  manager.schedule(request(2,2),2);
  // Two Queued events leave room for one acceptance but not its subsequent replacement pair.
  EXPECT_FALSE(manager.advance(2).complete);
  EXPECT_EQ(manager.scheduled_count(),1u);
  EXPECT_DOUBLE_EQ(manager.current()->submission.target.x,1.0);
  const auto first = manager.take_events();
  ASSERT_EQ(first.size(),3u);
  EXPECT_TRUE(manager.advance(2).complete);
  const auto second = manager.take_events();
  ASSERT_EQ(second.size(),2u);
  EXPECT_EQ(second[0].kind,planner::GoalEventKind::Superseded);
  EXPECT_EQ(second[1].kind,planner::GoalEventKind::Accepted);
  EXPECT_GT(second.front().sequence,first.back().sequence);
  EXPECT_DOUBLE_EQ(manager.current()->submission.target.x,2.0);
}

TEST(GoalManager, ResetPreservesUndrainedHistoryAndRejectsOldEpochInputs)
{
  planner::GoalManager manager;
  manager.advance(10);
  const auto a = manager.submit(request(1));
  manager.schedule(request(2),20);
  EXPECT_EQ(manager.reset(0,{7,8,9}).action,planner::GoalAction::Applied);
  EXPECT_EQ(manager.epoch(),2u);
  EXPECT_DOUBLE_EQ(manager.time(),0.0);
  EXPECT_FALSE(manager.current());
  EXPECT_EQ(manager.scheduled_count(),0u);
  EXPECT_EQ(manager.accept_route(*a.search_token).action,planner::GoalAction::Stale);
  const auto events = manager.take_events();
  EXPECT_EQ(kinds(events),(std::vector<planner::GoalEventKind>{planner::GoalEventKind::Accepted,
    planner::GoalEventKind::Queued,planner::GoalEventKind::Canceled,planner::GoalEventKind::Canceled,
    planner::GoalEventKind::Reset}));
  EXPECT_EQ(events.front().epoch,1u);
  EXPECT_EQ(events.back().epoch,2u);
  EXPECT_DOUBLE_EQ(events[2].applied_at,10.0);
  EXPECT_DOUBLE_EQ(events.back().applied_at,0.0);
  EXPECT_EQ(manager.submit(request(1)).action,planner::GoalAction::Rejected);
  EXPECT_EQ(manager.submit(request(1,1,120,"script",2)).action,planner::GoalAction::Accepted);
  EXPECT_EQ(manager.pending_search()->map,7u);
}

TEST(GoalManager, ResetBackpressureDoesNotPretendToInvalidateTheOldEpoch)
{
  planner::GoalManagerLimits limits;
  limits.max_scheduled = 0;
  limits.max_events = 2;
  planner::GoalManager manager(limits);
  const auto a = manager.submit(request(1));
  EXPECT_EQ(manager.reset().action,planner::GoalAction::Backpressure);
  EXPECT_EQ(manager.epoch(),1u);
  EXPECT_TRUE(manager.matches(*a.search_token));
  manager.take_events();
  EXPECT_EQ(manager.reset().action,planner::GoalAction::Applied);
  EXPECT_EQ(manager.epoch(),2u);
  EXPECT_FALSE(manager.matches(*a.search_token));
}

TEST(GoalManager, NewGoalAfterReachedFailedOrTimeoutGetsItsOwnInterval)
{
  planner::GoalManager manager;
  const auto a = manager.submit(request(1,1,1));
  manager.accept_route(*a.search_token);
  manager.advance(0.5);
  EXPECT_EQ(manager.note_reached(a.goal_id).action,planner::GoalAction::Applied);
  manager.advance(20);
  const auto b = manager.submit(request(2,2,10));
  EXPECT_DOUBLE_EQ(manager.current()->deadline,30.0);
  manager.advance(25);
  EXPECT_EQ(manager.current()->state,planner::GoalState::Planning);
  EXPECT_EQ(manager.fail_search(*b.search_token,"no_path").action,planner::GoalAction::Applied);
  EXPECT_FALSE(manager.active());
  EXPECT_EQ(manager.request_replan().action,planner::GoalAction::Stale);
  const auto c = manager.submit(request(3,3,2));
  EXPECT_EQ(c.action,planner::GoalAction::Accepted);
  manager.advance(27);
  EXPECT_EQ(manager.current()->state,planner::GoalState::TimedOut);
  const auto d = manager.submit(request(4,4,5));
  EXPECT_EQ(d.action,planner::GoalAction::Accepted);
  EXPECT_DOUBLE_EQ(manager.current()->accepted_at,27.0);
  EXPECT_DOUBLE_EQ(manager.current()->deadline,32.0);
}

TEST(GoalManager, QueuedGoalIsValidatedAgainAtApplicationWithoutPreemptingOnRejection)
{
  bool blocked = false;
  planner::GoalManager manager({}, [&](const routing::Pose2 &,const planner::GoalEnvironment &)
    -> std::optional<std::string> { return blocked ? std::optional<std::string>("now blocked") : std::nullopt; });
  const auto a = manager.submit(request(1));
  manager.schedule(request(2),2);
  blocked = true;
  manager.advance(2);
  EXPECT_EQ(manager.current()->search_token.goal,a.goal_id);
  const auto duplicate = manager.schedule(request(2),2);
  EXPECT_EQ(duplicate.action,planner::GoalAction::Duplicate);
  EXPECT_EQ(duplicate.duplicate_of,std::optional<planner::GoalAction>(planner::GoalAction::Rejected));
  EXPECT_EQ(duplicate.goal_id,0u);
  EXPECT_EQ(duplicate.reason,"now blocked");
}

TEST(GoalManager, SameEpochClockRejectsBackwardsOrNonfiniteTime)
{
  planner::GoalManager manager;
  manager.advance(2);
  EXPECT_THROW(manager.advance(1.999),std::invalid_argument);
  EXPECT_THROW(manager.advance(std::numeric_limits<double>::infinity()),std::invalid_argument);
  EXPECT_THROW(manager.advance(std::numeric_limits<double>::quiet_NaN()),std::invalid_argument);
  EXPECT_DOUBLE_EQ(manager.time(),2.0);
  EXPECT_THROW(manager.reset(-1),std::invalid_argument);
  EXPECT_THROW(manager.reset(std::numeric_limits<double>::quiet_NaN()),std::invalid_argument);
  EXPECT_EQ(manager.reset(0).action,planner::GoalAction::Applied);
  EXPECT_NO_THROW(manager.advance(0));
}

TEST(GoalManager, DiagnosticsAndCapacityConfigurationAreBounded)
{
  planner::GoalManagerLimits limits;
  limits.max_reason_bytes = 8;
  planner::GoalManager manager(limits);
  const auto a = manager.submit(request(1));
  manager.fail_search(*a.search_token,std::string(10000,'x'));
  EXPECT_EQ(manager.take_events().back().reason.size(),8u);
  limits.max_clients = 0;
  EXPECT_THROW(planner::GoalManager{limits},std::invalid_argument);
  limits.max_clients = 1;
  limits.max_events = 2;  // insufficient room to reset the configured scheduled queue
  EXPECT_THROW(planner::GoalManager{limits},std::invalid_argument);
  limits.max_events = 1000000000;
  EXPECT_THROW(planner::GoalManager{limits},std::invalid_argument);
}

TEST(GoalManager, DeadlineRepresentationDoesNotBreakOldDuplicateReceipts)
{
  planner::GoalManager manager;
  const auto original = request(1);
  manager.submit(original);
  manager.advance(1e308);
  EXPECT_EQ(manager.submit(original).action,planner::GoalAction::Duplicate);
  EXPECT_EQ(manager.submit(request(2)).action,planner::GoalAction::Rejected);
}

// A client cancels the active goal and any scheduled submissions without a new epoch
TEST(GoalManager, CancelEndsTheActiveGoal)
{
  planner::GoalManager manager;
  const auto submitted = manager.submit(request(1));
  ASSERT_EQ(submitted.action,planner::GoalAction::Accepted);
  const auto epoch = manager.epoch();
  manager.take_events();
  const auto ack = manager.cancel("client");
  EXPECT_EQ(ack.action,planner::GoalAction::Applied);
  EXPECT_EQ(ack.goal_id,submitted.goal_id);
  EXPECT_FALSE(manager.active());
  ASSERT_TRUE(manager.current());
  EXPECT_EQ(manager.current()->state,planner::GoalState::Canceled);
  EXPECT_EQ(manager.epoch(),epoch);
  const auto events = manager.take_events();
  ASSERT_EQ(kinds(events),std::vector<planner::GoalEventKind>{planner::GoalEventKind::Canceled});
  EXPECT_EQ(events[0].reason,"client");
  ASSERT_TRUE(events[0].goal);
  EXPECT_EQ(events[0].goal->search_token.goal,submitted.goal_id);
  EXPECT_FALSE(manager.pending_search());
}

TEST(GoalManager, CancelRemovesScheduledSubmissions)
{
  planner::GoalManager manager;
  ASSERT_EQ(manager.schedule(request(1),5.0).action,planner::GoalAction::Scheduled);
  manager.take_events();
  EXPECT_EQ(manager.cancel("client").action,planner::GoalAction::Applied);
  EXPECT_EQ(manager.scheduled_count(),0u);
  const auto events = manager.take_events();
  ASSERT_EQ(kinds(events),std::vector<planner::GoalEventKind>{planner::GoalEventKind::Canceled});
  EXPECT_FALSE(events[0].goal);
  ASSERT_TRUE(events[0].request);
  EXPECT_DOUBLE_EQ(events[0].request->target.x,1.0);
  ASSERT_TRUE(manager.advance(6.0).complete);
  EXPECT_FALSE(manager.current());
  EXPECT_FALSE(manager.active());
}

TEST(GoalManager, CancelWithoutGoalIsRejected)
{
  planner::GoalManager manager;
  const auto ack = manager.cancel("client");
  EXPECT_EQ(ack.action,planner::GoalAction::Rejected);
  EXPECT_EQ(ack.reason,"no_goal");
  EXPECT_EQ(manager.journal_size(),0u);
  ASSERT_EQ(manager.submit(request(1)).action,planner::GoalAction::Accepted);
  ASSERT_EQ(manager.note_failed(manager.current()->search_token.goal,"test").action,planner::GoalAction::Applied);
  manager.take_events();
  EXPECT_EQ(manager.cancel("client").action,planner::GoalAction::Rejected);  // a finished goal is not canceled
  EXPECT_EQ(manager.current()->state,planner::GoalState::Failed);
}

TEST(GoalManager, CancelUnderBackpressureAnswersBackpressure)
{
  planner::GoalManagerLimits limits;
  limits.max_events = 2;
  limits.max_scheduled = 0;
  planner::GoalManager manager(limits);
  ASSERT_EQ(manager.submit(request(1)).action,planner::GoalAction::Accepted);
  ASSERT_EQ(manager.request_replan().action,planner::GoalAction::Applied);
  ASSERT_EQ(manager.journal_size(),2u);  // full
  EXPECT_EQ(manager.cancel("client").action,planner::GoalAction::Backpressure);
  EXPECT_TRUE(manager.active());
  manager.take_events();
  EXPECT_EQ(manager.cancel("client").action,planner::GoalAction::Applied);
}

// canceled scheduled submissions release their client receipt slots; their IDs stay used
TEST(GoalManager, CancelReleasesScheduledReceipts)
{
  planner::GoalManagerLimits limits;
  limits.receipts_per_client = 2;
  planner::GoalManager manager(limits);
  std::uint64_t id = 0;
  for (int cycle = 0; cycle < 4; ++cycle) {  // repeated schedule/cancel never exhausts the client's receipts
    ASSERT_EQ(manager.schedule(request(++id),50.0).action,planner::GoalAction::Scheduled) << cycle;
    ASSERT_EQ(manager.schedule(request(++id),60.0).action,planner::GoalAction::Scheduled) << cycle;
    ASSERT_EQ(manager.cancel("client").action,planner::GoalAction::Applied) << cycle;
    manager.take_events();
  }
  EXPECT_EQ(manager.submit(request(++id)).action,planner::GoalAction::Accepted);
  EXPECT_NE(manager.submit(request(id-1)).action,planner::GoalAction::Accepted);  // a canceled ID stays spent
  ASSERT_TRUE(manager.advance(61.0).complete);
  EXPECT_EQ(manager.scheduled_count(),0u);
}

// "blocked" is a report, not an end. The goal keeps its state and its deadline; a worker
// who leaves later still lets the robot finish. Mutant: blocked ends the goal like a failure
TEST(GoalManager, BlockedIsNotTerminal)
{
  planner::GoalManager manager;
  ASSERT_EQ(manager.submit(request(1)).action,planner::GoalAction::Accepted);
  const auto goal = manager.current()->search_token.goal;
  manager.take_events();
  const auto ack = manager.note_blocked(goal,"a worker stands in the way");
  EXPECT_EQ(ack.action,planner::GoalAction::Applied);
  EXPECT_TRUE(manager.active());
  EXPECT_EQ(manager.current()->state,planner::GoalState::Planning);
  EXPECT_TRUE(manager.pending_search().has_value());  // it still searches
  const auto events = manager.take_events();
  ASSERT_EQ(events.size(),1u);
  EXPECT_EQ(events.front().kind,planner::GoalEventKind::Blocked);
  EXPECT_EQ(events.front().reason,"a worker stands in the way");
  ASSERT_TRUE(events.front().goal.has_value());
  EXPECT_EQ(events.front().goal->search_token.goal,goal);
  // the route found later is accepted, and the goal can still be reached
  ASSERT_EQ(manager.accept_route(*manager.pending_search()).action,planner::GoalAction::Applied);
  EXPECT_EQ(manager.current()->state,planner::GoalState::Tracking);
  EXPECT_EQ(manager.note_blocked(goal,"again").action,planner::GoalAction::Applied);  // while tracking too
  EXPECT_EQ(manager.note_reached(goal).action,planner::GoalAction::Applied);
  // not for a goal that is not current, nor one that has ended
  EXPECT_EQ(manager.note_blocked(goal + 7,"other").action,planner::GoalAction::Stale);
  EXPECT_EQ(manager.note_blocked(goal,"ended").action,planner::GoalAction::Stale);
}
