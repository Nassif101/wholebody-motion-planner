#include "wholebody/routing/search.hpp"

#include "wholebody/routing/primitives.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

namespace wholebody::routing
{
using Outcome = smac::SmacPlannerLattice::Outcome;

const char * to_string(SearchStatus status)
{
  switch (status) {
    case SearchStatus::Pending: return "pending";
    case SearchStatus::Found: return "found";
    case SearchStatus::InvalidStart: return "invalid_start";
    case SearchStatus::InvalidGoal: return "invalid_goal";
    case SearchStatus::NoPath: return "no_path";
    case SearchStatus::BudgetExhausted: return "budget_exhausted";
    case SearchStatus::Canceled: return "canceled";
    case SearchStatus::Stale: return "stale";
    case SearchStatus::Rejected: return "rejected";
  }
  return "unknown";
}

namespace
{
std::shared_ptr<const GridSnapshot> unknown_as_free(const GridSnapshot & grid)
{
  auto known = grid.known();
  auto observed = grid.observed();
  for (auto & c : known) if (c == Cell::Unknown) c = Cell::Free;
  for (auto & c : observed) if (c == Cell::Unknown) c = Cell::Free;
  return std::make_shared<const GridSnapshot>(grid.width(), grid.height(), grid.resolution(), grid.origin(),
                                              std::move(known), std::move(observed), InflationParameters{},
                                              grid.revision());
}

void validate(const SearchConfiguration & c)
{
  if (c.lattice.lattice_filepath.empty()) throw std::invalid_argument("the route planner needs a lattice file");
  if (c.lattice.max_iterations <= 0 || !std::isfinite(c.lattice.tolerance) || c.lattice.tolerance < 0.0f ||
      !std::isfinite(c.max_point_step_m) || c.max_point_step_m <= 0.0 || c.max_path_poses == 0 ||
      c.max_path_poses > 100000 || c.connector_radius_cells < 0 || c.refusal_retries < 0)
    throw std::invalid_argument("invalid route planner limits");
  wholebody::routing::validate(c.approach);
}
}  // namespace

RoutePlanner::RoutePlanner(std::shared_ptr<const GridSnapshot> grid_in, const smac::Footprint & smac_footprint,
                           Polygon validation_footprint_in, SearchConfiguration configuration_in)
: grid(std::move(grid_in)), validation_footprint(std::move(validation_footprint_in)),
  configuration(std::move(configuration_in))
{
  if (!grid) throw std::invalid_argument("the route planner needs a grid");
  validate(configuration);
  costmap = std::make_shared<const smac::LayeredCostmap>(smac::build_costmap(*grid, smac_footprint,
                                                                             configuration.costmap));
  validation_grid = unknown_as_free(*grid);
  FootprintChecker check(validation_grid, validation_footprint);  // validates the polygon
  (void)check;
  smac = std::make_shared<smac::SmacPlannerLattice>(configuration.lattice, costmap->costmap.getResolution());
  if (configuration.approach.enabled)
    headings = PrimitiveSet::load(configuration.lattice.lattice_filepath, grid->resolution()).headings;
}

namespace
{
constexpr const char * kOverCap = "leg over its cap";
// A default tick's iterations. Added to a leg's cap, and a leg's begin_cost: its set-up (clearing the port's graph and
// heuristic, then a first iteration that searches the heuristic) does not stack up in one tick.
constexpr std::size_t kTickIterations = 4096;

// One Smac search from a start to a goal with its swept validation and its re-plans around refused segments: the whole
// of a search without an approach, and each part of a route planned through poses. The planner's one Smac port serves
// a leg from its first advance to its end.
class Leg
{
public:
  // `max_iterations`: Smac's iterations over all of the leg's searches; at exactly this many it fails. `begin_cost`:
  // iterations taken from a call's budget (and from nothing else) for the set-up of each search.
  Leg(std::shared_ptr<RoutePlanner> planner, const Pose2 & start, const Pose2 & goal,
      std::size_t max_iterations = std::numeric_limits<std::size_t>::max(), std::size_t begin_cost = 0)
  : planner_(std::move(planner)), start_(start), goal_(goal), max_iterations_(max_iterations), begin_cost_(begin_cost) {}

  SearchStatus status() const { return status_; }
  const std::string & reason() const { return reason_; }
  const std::vector<Pose2> & poses() const { return poses_; }  // the last plan checked; the route once Found
  bool smoothed() const { return smoothed_; }
  bool raw_fallback() const { return raw_fallback_; }  // the smoothed plan failed the validation, `poses` is the raw one
  // As the port reports them: `expansions` is its last search's, and stays the one before's for a search that ends
  // before its first iteration.
  const SearchStatistics & statistics() const { return statistics_; }
  std::size_t iterations() const { return iterations_; }  // the Smac iterations run, over all of the leg's searches

  // Smac iterations, then validation cell tests, up to `budget`, which is reduced by the work done.
  void advance(WorkBudget & budget, const std::function<bool()> & canceled)
  {
    if (status_ != SearchStatus::Pending || budget.expansions == 0 || budget.cell_tests == 0) return;
    if (!check_ && !search(budget)) return;

    const auto before = budget.cell_tests;
    const auto status = check_->advance(budget.cell_tests, canceled);
    statistics_.cell_tests += before - budget.cell_tests;
    if (status == CheckStatus::Pending) return;
    if (status == CheckStatus::Canceled) { finish(SearchStatus::Canceled, "search canceled"); return; }
    if (status == CheckStatus::Clear) { accept(); return; }
    note_blocking();
    if (checking_smoothed_) {
      start_check(false);
      raw_fallback_ = true;
      return;
    }
    refuse(planner_->smac->smoothed() ?
           "the smoothed and the raw plan failed the swept validation" : "the plan failed the swept validation");
  }

private:
  void finish(SearchStatus status, std::string reason)
  {
    status_ = status;
    reason_ = std::move(reason);
    check_.reset();
  }

  // Smac's part: true when its plan is ready for the validation.
  bool search(WorkBudget & budget)
  {
    Outcome outcome;
    if (!started_) {
      if (iterations_ >= max_iterations_) {
        finish(SearchStatus::BudgetExhausted, kOverCap);
        return false;
      }
      started_ = true;
      if (!costmap_) costmap_ = planner_->costmap;
      outcome = planner_->smac->begin(costmap_, start_.x, start_.y, start_.yaw, goal_.x, goal_.y, goal_.yaw);
      if (outcome == Outcome::Pending && begin_cost_ > 0) {
        budget.expansions -= std::min(begin_cost_, budget.expansions);
        if (budget.expansions == 0) return false;
      }
    } else {
      outcome = planner_->smac->outcome();
    }
    if (outcome == Outcome::Pending) {
      const auto iterations = static_cast<int>(std::min<std::size_t>(
        {budget.expansions, max_iterations_ - iterations_, std::numeric_limits<int>::max()}));
      if (iterations > 0) {
        const int before = planner_->smac->iterations();
        outcome = planner_->smac->advance(iterations);
        const auto used = static_cast<std::size_t>(std::max(planner_->smac->iterations() - before, 0));
        budget.expansions -= std::min(used, budget.expansions);
        iterations_ = std::min(iterations_ + used, max_iterations_);
      }
      update_statistics();
      if (outcome == Outcome::Pending) {
        if (iterations_ >= max_iterations_) finish(SearchStatus::BudgetExhausted, kOverCap);
        return false;
      }
    }
    update_statistics();
    if (outcome != Outcome::Found && outcome != Outcome::Pending && statistics_.refusal_retries > 0) {
      refuse(std::string("the re-plan ended: ") + smac::to_string(outcome));  // keeps the first refusal's reason
      return false;
    }
    switch (outcome) {
      case Outcome::Found: found(); break;
      case Outcome::StartOutsideMapBounds:
      case Outcome::StartOccupied: finish(SearchStatus::InvalidStart, smac::to_string(outcome)); return false;
      case Outcome::GoalOutsideMapBounds: finish(SearchStatus::InvalidGoal, smac::to_string(outcome)); return false;
      case Outcome::NoValidPathCouldBeFound: finish(SearchStatus::NoPath, smac::to_string(outcome)); return false;
      case Outcome::PlannerTimedOut: finish(SearchStatus::BudgetExhausted, smac::to_string(outcome)); return false;
      case Outcome::Pending: return false;
    }
    return check_.has_value();
  }

  static std::vector<Pose2> poses_of(const smac::Plan & plan)
  {
    std::vector<Pose2> out;
    out.reserve(plan.size());
    for (const auto & p : plan) out.push_back({p.x, p.y, smac::getYaw(p.orientation)});
    return out;
  }

  void note_blocking()
  {
    if (check_ && check_->blocking_cell()) blocking_.push_back(*check_->blocking_cell());
  }

  // After a refusal: true when a re-plan starts (on the next advance), false when the refusal stands
  bool retry()
  {
    if (blocking_.empty() ||
        static_cast<int>(statistics_.refusal_retries) >= planner_->configuration.refusal_retries)
      return false;
    auto marked = std::make_shared<smac::LayeredCostmap>(*costmap_);
    auto & cm = marked->costmap;
    const auto & grid = *planner_->grid;
    struct Mark
    {
      unsigned int x, y;
      unsigned char cost;  // before the mark
    };
    std::vector<Mark> marks;
    // the blocking cell and its 8-neighbours, each below lethal raised to lethal (occupied and no-information cells
    // are left as they are); Smac's obstacle heuristic stays the unmarked costmap's (cached, as upstream)
    for (const auto & cell : blocking_)
      for (int dy = -1; dy <= 1; ++dy)
        for (int dx = -1; dx <= 1; ++dx) {
          if (!grid.contains(cell.x + dx, cell.y + dy)) continue;
          const auto centre = grid.cell_center(cell.x + dx, cell.y + dy);
          unsigned int mx = 0, my = 0;
          if (!cm.worldToMap(centre.x, centre.y, mx, my)) continue;
          if (cm.getCost(mx, my) < smac::kLethalObstacle) {
            marks.push_back({mx, my, cm.getCost(mx, my)});
            cm.setCost(mx, my, smac::kLethalObstacle);
          }
        }
    // A mark that leaves Smac no valid first motion from the start is not made. A cell refused beside the start has
    // neighbours that Smac tests the start's first motions on (at its cell's centre and its collision checker's bins,
    // not at the robot's pose), and the re-plan would end start_occupied, though the robot is clear there. Smac decides
    // it (its first iteration from the start): when the start keeps no valid first motion with all the marks, they are
    // made again one by one, each kept while the start keeps one. That order is the scan's (per blocking cell its 3 x 3
    // block, row by row), not by relevance: a kept mark can block another first motion while the one left out leaves
    // Smac the refused arc; the next refusal then finds that mark alone, leaves it out again, and the leg ends Rejected
    // after one more search. The probes run outside the work budget: per refusal one begin() and first iteration with
    // all the marks and, only when that fails, one per mark (at most 9 per blocking cell).
    if (!marks.empty() && !start_expandable(marked)) {
      for (const auto & m : marks) cm.setCost(m.x, m.y, m.cost);
      std::vector<Mark> kept;
      for (const auto & m : marks) {
        cm.setCost(m.x, m.y, smac::kLethalObstacle);
        if (start_expandable(marked)) kept.push_back(m);
        else cm.setCost(m.x, m.y, m.cost);
      }
      statistics_.start_marks_spared += marks.size() - kept.size();
      marks = std::move(kept);
    }
    if (marks.empty()) return false;  // nothing new to avoid, so a re-plan would repeat the last attempt
    if (!first_end_ && !poses_.empty()) first_end_ = poses_.back();
    costmap_ = std::move(marked);
    blocking_.clear();
    ++statistics_.refusal_retries;
    started_ = false;
    check_.reset();
    poses_.clear();
    smoothed_ = false;
    raw_fallback_ = false;
    return true;
  }

  // Smac's first iteration from the start on `costmap`: false when it ends start_occupied (no valid first motion).
  // It leaves the port begun on `costmap`; the next search begins it again.
  bool start_expandable(const std::shared_ptr<const smac::LayeredCostmap> & costmap)
  {
    auto outcome = planner_->smac->begin(costmap, start_.x, start_.y, start_.yaw, goal_.x, goal_.y, goal_.yaw);
    if (outcome == Outcome::Pending) outcome = planner_->smac->advance(1);
    return outcome != Outcome::StartOccupied;
  }

  void refuse(std::string reason)
  {
    const bool first = refusal_.empty();
    if (first) refusal_ = reason;
    if (retry()) return;
    const auto n = statistics_.refusal_retries;
    // the re-plans and how the last one ended
    finish(SearchStatus::Rejected, n == 0 ? refusal_ : refusal_ + "; re-planned " + std::to_string(n) +
           (n == 1 ? " time" : " times") + " around the refused segments without a validated route (the last: " +
           (first ? refusal_ : reason) + ")");
  }

  void start_check(bool smoothed)
  {
    checking_smoothed_ = smoothed;
    const auto & plan = smoothed ? planner_->smac->plan() : planner_->smac->raw_plan();
    poses_ = poses_of(plan);
    smoothed_ = smoothed;
    if (!checker_) checker_.emplace(planner_->validation_grid, planner_->validation_footprint);
    check_.emplace(checker_->motion(poses_, planner_->configuration.max_point_step_m));
  }

  void found()
  {
    const auto & smac = *planner_->smac;
    const bool replan = statistics_.refusal_retries > 0;  // a re-plan's failure keeps the refusal
    if (smac.plan().empty()) {
      if (replan) refuse("the re-plan returned an empty plan");
      else finish(SearchStatus::NoPath, "the planner returned an empty plan");
      return;
    }
    if (smac.plan().size() > planner_->configuration.max_path_poses) {
      if (replan) refuse("the re-plan exceeds the pose limit");
      else finish(SearchStatus::BudgetExhausted, "the plan exceeds the pose limit");
      return;
    }
    start_check(smac.smoothed());
  }

  void accept()
  {
    if (first_end_ && (std::hypot(poses_.back().x - first_end_->x, poses_.back().y - first_end_->y) > 1e-9 ||
                       std::abs(std::remainder(poses_.back().yaw - first_end_->yaw, 2.0 * M_PI)) > 1e-9)) {
      // the marks made the goal pose invalid for Smac, which returned another node within its tolerance
      refuse("the re-planned route ends elsewhere than the first attempt's");
      return;
    }
    status_ = SearchStatus::Found;
    reason_ = smoothed_ ? "smoothed plan validated" :
      (planner_->smac->smoothed() ? "smoothed plan failed validation; raw plan validated" : "raw plan validated");
    if (statistics_.refusal_retries > 0)
      reason_ += " after " + std::to_string(statistics_.refusal_retries) + " re-plans around refused segments";
    check_.reset();
  }

  void update_statistics()
  {
    statistics_.expansions = static_cast<std::size_t>(std::max(planner_->smac->iterations(), 0));
    statistics_.generated = planner_->smac->graph_size();
    statistics_.peak_queue = std::max(statistics_.peak_queue, planner_->smac->queue_size());
  }

  std::shared_ptr<RoutePlanner> planner_;
  Pose2 start_, goal_;
  std::size_t max_iterations_, begin_cost_, iterations_ = 0;
  SearchStatus status_ = SearchStatus::Pending;
  std::string reason_;
  std::vector<Pose2> poses_;
  bool smoothed_ = false, raw_fallback_ = false;
  SearchStatistics statistics_;
  bool started_ = false;
  std::optional<FootprintChecker> checker_;
  std::optional<MotionCheck> check_;
  bool checking_smoothed_ = false;
  // Route refusal retry: the costmap Smac searches (the planner's, or a copy marked around refusing cells), the cells
  // that blocked this attempt's checks, the first refusal's reason
  std::shared_ptr<const smac::LayeredCostmap> costmap_;
  std::vector<CellIndex> blocking_;
  std::string refusal_;
  std::optional<Pose2> first_end_;  // where the first attempt's route ended: a re-plan must end there too
};
}  // namespace

namespace
{
// Passage approach: the first pass's route planned again as legs through the poses of an ApproachPlan. A failing leg
// changes the plan, and the route is tried again with the legs already searched kept.
class Approach
{
public:
  Approach(std::shared_ptr<RoutePlanner> planner, const SearchRequest & request, const Leg & first_pass,
           std::vector<Passage> crossed)
  : planner_(std::move(planner)), first_pass_length_m_(length_m(first_pass.poses())),
    first_pass_turns_(turn_places(first_pass.poses(), true, true).size()),
    plan_(planner_->configuration.approach, planner_->headings, request.start, request.goal, std::move(crossed)),
    checker_(planner_->validation_grid, planner_->validation_footprint)
  {
    const int cap = planner_->configuration.approach.leg_iterations;
    cap_ = cap > 0 ? static_cast<std::size_t>(cap) : 2 * first_pass.iterations() + kTickIterations;
  }

  bool done() const { return done_; }
  bool canceled() const { return canceled_; }
  const ApproachPlan & plan() const { return plan_; }
  const std::optional<JoinedRoute> & joined() const { return joined_; }  // none: the first pass's route stands

  // The legs' work added to the first pass's statistics.
  void add_to(SearchStatistics & total) const
  {
    total.expansions += work_.expansions;
    total.cell_tests += work_.cell_tests;
    total.generated += work_.generated;
    total.peak_queue = std::max(total.peak_queue, work_.peak_queue);
    total.refusal_retries += work_.refusal_retries;
    total.start_marks_spared += work_.start_marks_spared;
    total.legs += work_.legs;
    if (leg_) add(*leg_, total);
  }

  void advance(WorkBudget & budget, const std::function<bool()> & canceled)
  {
    while (!done_ && budget.expansions > 0 && budget.cell_tests > 0) {
      if (canceled && canceled()) canceled_ = true;
      if (canceled_ || !step(budget, canceled)) return;
    }
  }

private:
  // A pose of the plan, whatever its position in the route.
  using NodeKey = std::array<std::size_t, 3>;
  using LegKey = std::pair<NodeKey, NodeKey>;
  static NodeKey key(const RouteNode & n) { return {static_cast<std::size_t>(n.kind), n.passage, n.step}; }

  static void add(const Leg & leg, SearchStatistics & total)
  {
    total.expansions += leg.iterations();
    total.cell_tests += leg.statistics().cell_tests;
    total.refusal_retries += leg.statistics().refusal_retries;
    total.start_marks_spared += leg.statistics().start_marks_spared;
    if (leg.iterations() == 0) return;  // the port's other counters are the search's before
    total.generated += leg.statistics().generated;
    total.peak_queue = std::max(total.peak_queue, leg.statistics().peak_queue);
  }

  // One piece of work, or one decision. False: the budget (or the cancellation) ends this call.
  bool step(WorkBudget & budget, const std::function<bool()> & canceled)
  {
    if (plan_.applied() == 0) {
      done_ = true;
      return true;
    }
    const auto route = plan_.nodes();
    for (const auto & node : route) {
      if (node.kind != NodeKind::Approach && node.kind != NodeKind::Exit) continue;
      const auto known = sweeps_.find(key(node));
      if (known == sweeps_.end()) return sweep(node, budget, canceled);
      if (known->second) continue;
      plan_.blocked(node);
      return true;
    }
    std::vector<LegResult> legs;
    for (std::size_t k = 0; k + 1 < route.size(); ++k) {
      const auto known = legs_.find({key(route[k]), key(route[k + 1])});
      if (known == legs_.end()) return search(route[k], route[k + 1], budget, canceled);
      if (!plan_.accept(k, known->second)) return true;
      legs.push_back(known->second);
    }
    joined_ = plan_.join(legs, first_pass_length_m_, first_pass_turns_, planner_->configuration.max_path_poses);
    done_ = true;
    return true;
  }

  bool sweep(const RouteNode & node, WorkBudget & budget, const std::function<bool()> & canceled)
  {
    if (!sweep_) sweep_.emplace(checker_.motion(plan_.sweep(node), planner_->configuration.max_point_step_m));
    const auto before = budget.cell_tests;
    const auto status = sweep_->advance(budget.cell_tests, canceled);
    work_.cell_tests += before - budget.cell_tests;
    if (status == CheckStatus::Pending) return false;
    sweep_.reset();
    if (status == CheckStatus::Canceled) canceled_ = true;
    else sweeps_[key(node)] = status == CheckStatus::Clear;
    return !canceled_;
  }

  bool search(const RouteNode & a, const RouteNode & b, WorkBudget & budget, const std::function<bool()> & canceled)
  {
    if (!leg_) leg_.emplace(planner_, a.pose, b.pose, cap_, kTickIterations);
    const auto expansions = budget.expansions, cells = budget.cell_tests;
    leg_->advance(budget, canceled);
    if (leg_->status() == SearchStatus::Pending)  // go on within this call while the leg uses its budget
      return budget.expansions != expansions || budget.cell_tests != cells;
    if (leg_->status() == SearchStatus::Canceled) {
      canceled_ = true;
      return false;
    }
    add(*leg_, work_);
    ++work_.legs;
    const bool found = leg_->status() == SearchStatus::Found;
    legs_[{key(a), key(b)}] = {found, leg_->reason() == kOverCap ? kOverCap : "leg failed: " + leg_->reason(),
                               leg_->poses(), !leg_->raw_fallback(), leg_->status() == SearchStatus::InvalidStart};
    leg_.reset();
    return true;
  }

  std::shared_ptr<RoutePlanner> planner_;
  double first_pass_length_m_;
  std::size_t first_pass_turns_;
  ApproachPlan plan_;
  FootprintChecker checker_;
  std::size_t cap_ = 0;
  std::map<NodeKey, bool> sweeps_;  // whether the pose's sweep is clear
  std::map<LegKey, LegResult> legs_;
  std::optional<MotionCheck> sweep_;  // the work in progress
  std::optional<Leg> leg_;
  SearchStatistics work_;
  bool done_ = false, canceled_ = false;
  std::optional<JoinedRoute> joined_;
};
}  // namespace

struct Search::Impl
{
  std::shared_ptr<RoutePlanner> planner;
  SearchRequest request;
  SearchResult output;
  std::optional<Leg> first_pass;
  std::optional<Approach> approach;

  void finish(SearchStatus status, std::string reason)
  {
    output.status = status;
    output.reason = std::move(reason);
    approach.reset();
    first_pass.reset();
  }

  void accept()
  {
    const auto & poses = output.poses;
    output.resolved_goal = poses.back();
    output.length_m = 0.0;
    bool translating = false;
    for (std::size_t i = 1; i < poses.size(); ++i) {
      const double d = std::hypot(poses[i].x - poses[i - 1].x, poses[i].y - poses[i - 1].y);
      output.length_m += d;
      translating = translating || d > 1e-12;
    }
    output.kind = translating ? PathKind::Translating : PathKind::Stationary;
  }

  void update_statistics()
  {
    output.statistics = first_pass->statistics();
    output.statistics.first_pass_expansions = first_pass->iterations();
    output.statistics.first_pass_cell_tests = output.statistics.cell_tests;
    if (!approach) return;
    output.statistics.expansions = first_pass->iterations();  // all of them, as the legs'
    approach->add_to(output.statistics);
  }

  const SearchResult & advance(WorkBudget budget, const std::function<bool()> & canceled,
                              std::optional<Revisions> current)
  {
    if (output.status != SearchStatus::Pending) return output;
    if (current) {
      if (current->map == 0) current->map = planner->grid->revision();
      if (*current != request.revisions) { finish(SearchStatus::Stale, "input revisions changed"); return output; }
    }
    if (canceled && canceled()) { finish(SearchStatus::Canceled, "search canceled"); return output; }
    if (budget.expansions == 0 || budget.cell_tests == 0) return output;

    if (!first_pass) first_pass.emplace(planner, request.start, request.goal);
    if (!approach) {
      first_pass->advance(budget, canceled);
      update_statistics();
      if (first_pass->status() == SearchStatus::Pending) return output;
      const auto & settings = planner->configuration.approach;
      std::vector<Passage> crossed;
      if (first_pass->status() == SearchStatus::Found && settings.enabled)
        crossed = crossed_passages(first_pass->poses(), settings.given_passages);
      if (crossed.empty()) {
        if (first_pass->status() != SearchStatus::Canceled) {
          output.poses = first_pass->poses();
          output.smoothed = first_pass->smoothed();
        }
        if (first_pass->status() == SearchStatus::Found) accept();
        finish(first_pass->status(), first_pass->reason());
        return output;
      }
      approach.emplace(planner, request, *first_pass, std::move(crossed));
    }

    approach->advance(budget, canceled);
    update_statistics();
    if (approach->canceled()) { finish(SearchStatus::Canceled, "search canceled"); return output; }
    if (!approach->done()) return output;
    const auto & joined = approach->joined();
    output.poses = joined ? joined->poses : first_pass->poses();
    output.smoothed = joined ? joined->smoothed : first_pass->smoothed();
    output.passages = approach->plan().outcomes();
    accept();
    finish(SearchStatus::Found, (joined ? "" : first_pass->reason() + "; ") + "approach applied at " +
           std::to_string(approach->plan().applied()) + " of " + std::to_string(output.passages.size()) + " passages");
    return output;
  }
};

Search::Search(std::shared_ptr<RoutePlanner> planner, SearchRequest request)
: impl_(std::make_unique<Impl>())
{
  if (!planner) throw std::invalid_argument("a search needs a route planner");
  impl_->planner = std::move(planner);
  impl_->request = request;
  auto & output = impl_->output;
  output.requested_goal = request.goal;
  output.resolved_goal = request.goal;
  if (request.revisions.map && request.revisions.map != impl_->planner->grid->revision()) {
    impl_->request.revisions = request.revisions;
    output.revisions = request.revisions;
    impl_->finish(SearchStatus::Stale, "request map revision does not match its snapshot");
    return;
  }
  impl_->request.revisions.map = impl_->planner->grid->revision();
  output.revisions = impl_->request.revisions;
  if (!finite(request.start)) { impl_->finish(SearchStatus::InvalidStart, "nonfinite start pose"); return; }
  if (!finite(request.goal)) { impl_->finish(SearchStatus::InvalidGoal, "nonfinite goal pose"); return; }
}

Search::~Search() = default;
Search::Search(Search &&) noexcept = default;
Search & Search::operator=(Search &&) noexcept = default;

const SearchResult & Search::advance(WorkBudget budget, const std::function<bool()> & canceled,
                                     const std::optional<Revisions> & current_revisions)
{
  return impl_->advance(budget, canceled, current_revisions);
}

const SearchResult & Search::result() const { return impl_->output; }

void Search::cancel()
{
  if (impl_->output.status == SearchStatus::Pending) impl_->finish(SearchStatus::Canceled, "search canceled");
}
}  // namespace wholebody::routing
