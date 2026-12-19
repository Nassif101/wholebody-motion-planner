#include "wholebody/mpc/medium_switch.hpp"

#include <cmath>
#include <limits>

namespace wholebody::mpc
{
std::optional<bool> medium_plan_feasibility(const std::string & status, bool feasible_mpc, MediumFeasibility mode)
{
  if (status == "stale_reused") return std::nullopt;
  return mode == MediumFeasibility::Mpc ? feasible_mpc : status != "infeasible";
}

void MediumSwitch::set_plan(MediumReference plan, uint64_t plan_id, uint64_t route_id, double stamp,
                            std::optional<bool> feasible)
{
  pending_.emplace(Held{std::move(plan), plan_id, route_id, stamp});
  if (!feasible) return;  // unknown (stale_reused)
  if (*feasible) {
    infeasible_since_.reset();
  } else if (!infeasible_since_) {
    infeasible_since_ = stamp;
  }
}

void MediumSwitch::route_changed(Controller & controller)
{
  infeasible_since_.reset();  // a new route's plans start their own run
  controller.set_medium(nullptr);
  following_ = false;
}

double MediumSwitch::plan_age(double now) const
{
  const Held * h = latest();
  return h != nullptr ? now - h->stamp : std::numeric_limits<double>::quiet_NaN();
}

uint64_t MediumSwitch::plan_id() const { return latest() != nullptr ? latest()->plan_id : 0; }
uint64_t MediumSwitch::plan_route_id() const { return latest() != nullptr ? latest()->route_id : 0; }

MediumFallback MediumSwitch::update(Controller & controller, double now, const Eigen::Vector2d & base,
                                    uint64_t active_route, const Route & nav2_route, double nav2_goal_s)
{
  const Held * h = latest();
  double offset = 0.0;
  if (h != nullptr) {
    const Route & r = h->plan.route();
    offset = (r.project_range(base, 0.0, r.length()).point - base).norm();
  }
  MediumFallback reason = medium_fallback(plan_age(now), h != nullptr ? h->route_id : 0, active_route, offset, config_);
  if (reason == MediumFallback::None && config_.medium_max_infeasible_s >= 0.0 && infeasible_since_ &&
      now - *infeasible_since_ > config_.medium_max_infeasible_s)
    reason = MediumFallback::Infeasible;
  if (reason == MediumFallback::None) {
    const bool new_plan = pending_.has_value();
    if (new_plan) {
      active_ = std::move(pending_);
      pending_.reset();
    }
    if (!following_ || new_plan || applied_plan_ != active_->plan_id) {
      const MediumReference & plan = active_->plan;
      controller.replace_route(plan.route(), plan.goal_s(), plan.start_hint(base));
      applied_plan_ = active_->plan_id;
      following_ = true;
    }
    // every cycle: the plan's age moves on (the time-indexed speed reads it)
    controller.set_medium(&active_->plan, now - active_->stamp, config_.medium_speed_index, config_.medium_max_lead_m);
  } else if (following_) {
    // replace_route first: it discards a preparation (rti_split), whose restored inputs still hold the plan
    controller.replace_route(nav2_route, nav2_goal_s, nav2_route.project_range(base, 0.0, nav2_route.length()).s);
    controller.set_medium(nullptr);
    following_ = false;
  }
  return reason;
}
}  // namespace wholebody::mpc
