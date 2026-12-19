#pragma once
// The test bed's lidar scans as the planner's observations.
#include <site_testbed/lidar.hpp>

#include "wholebody/routing/observation.hpp"

namespace wholebody::testbed
{
// A scan of the simulated lidar, taken at simulation time `t_received`: its points in the sensor's frame, each cast
// batch with the sensor's pose in the map frame and the robot's configuration at its cast time. A batch without the
// robot's configuration is dropped with its points, never given another time's. The scan's ground-truth labels (what
// each point hit) are left behind. std::invalid_argument when the scan is malformed (its batches do not partition the
// points in order) and when the result fails routing::validate.
routing::LidarObservation adapt_scan(const site_testbed::PlantScan & scan, double t_received);
}  // namespace wholebody::testbed
