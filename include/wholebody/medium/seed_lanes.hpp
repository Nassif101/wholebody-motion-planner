#pragma once
// A reproducible run's stand-in for the clock when the medium planner solves its seeds side by side. Each worker has a
// lane: a clock counting the SCP iterations its seeds spent this cycle. A seed may spend what its lane has left of the
// cycle's budget; a round starts every lane at the cycle's longest lane so far (the time the previous round took). It
// depends on the seeds' iteration counts only, never on thread timing; with one worker it is the shared budget of
// the serial loop. Each lane is touched by its own worker during a round; begin_round, elapsed and spent between
// rounds. A budget of 0 is no budget (the time cap only): every lane unbounded, the lanes still traced
// (PlanOutput::round_lanes).
#include <vector>

namespace wholebody::medium
{
class SeedLanes
{
public:
  // std::invalid_argument for workers < 1 or budget < 0 (0: no budget).
  SeedLanes(int workers, int budget);
  // Every lane's clock set to elapsed().
  void begin_round();
  // The lane of a round's seed `index_in_round`: index_in_round % workers.
  int lane(int index_in_round) const;
  // What a seed starting now in `lane` may spend: budget minus that lane's clock, at least 0 (without a budget: the
  // largest int).
  int left(int lane) const;
  // std::invalid_argument for a negative count.
  void spend(int lane, int iterations);
  // The iterations `lane` spent in this round (since begin_round).
  int spent(int lane) const;
  bool bounded() const { return budget_ > 0; }
  // The longest lane's clock.
  int elapsed() const;

private:
  int budget_;
  std::vector<int> clock_;
  int round_start_ = 0;
};
}  // namespace wholebody::medium
