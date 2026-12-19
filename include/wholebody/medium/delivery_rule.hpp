#pragma once
// When an output made on a thread of its own (the medium planner's plan, the perception's update) takes effect.
// AssumedDelay: at the later of the delay a reproducible run assumes (the medium planner: fixed_latency_s after its
// request, rounded up to the MPC cycle; the perception: its latency after the scan's end) and the first cycle at or
// after it was ready. Ready: at the first cycle at or after it was ready.

namespace wholebody::medium
{
enum class DeliveryRule { AssumedDelay, Ready };
}  // namespace wholebody::medium
