#include "wholebody/medium/seed_lanes.hpp"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace wholebody::medium
{
SeedLanes::SeedLanes(int workers, int budget) : budget_(budget)
{
  if (workers < 1) throw std::invalid_argument("SeedLanes: at least one worker");
  if (budget < 0) throw std::invalid_argument("SeedLanes: a negative budget (0: no budget)");
  clock_.assign(static_cast<size_t>(workers), 0);
}

void SeedLanes::begin_round()
{
  round_start_ = elapsed();
  std::fill(clock_.begin(), clock_.end(), round_start_);
}

int SeedLanes::lane(int index_in_round) const { return index_in_round % static_cast<int>(clock_.size()); }

int SeedLanes::left(int lane) const
{
  if (!bounded()) return std::numeric_limits<int>::max();
  return std::max(0, budget_ - clock_.at(static_cast<size_t>(lane)));
}

void SeedLanes::spend(int lane, int iterations)
{
  if (iterations < 0) throw std::invalid_argument("SeedLanes: a negative spend");
  clock_.at(static_cast<size_t>(lane)) += iterations;
}

int SeedLanes::spent(int lane) const { return clock_.at(static_cast<size_t>(lane)) - round_start_; }

int SeedLanes::elapsed() const { return *std::max_element(clock_.begin(), clock_.end()); }
}  // namespace wholebody::medium
