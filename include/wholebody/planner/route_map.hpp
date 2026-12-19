#pragma once
// The route planner's map under a robot that perceives. The perceived layer also holds what stands right beside the
// robot, and a search cannot start from cells that are Occupied: the cells the robot stands on, and those its search
// starts through, are left out of the layer. These functions say which cells those are, and how far a route runs
// through the cells its search cleared.
#include <cstddef>
#include <vector>

#include "wholebody/routing/footprint.hpp"
#include "wholebody/routing/grid.hpp"
#include "wholebody/routing/smac/node_lattice.hpp"
#include "wholebody/routing/types.hpp"

namespace wholebody::planner
{
// The index of the tracked route's pose nearest to `here` (xy), searched forward from `from` over `window_m` of route
// length (the next pose is always looked at). The index never moves back, and a later pass of a route that comes near
// itself (out and back through a door, a U-turn) is beyond the window, so the part of the route between the robot and
// that pass stays in the check.
std::size_t route_index_ahead(const std::vector<routing::Pose2> & route, std::size_t from, const routing::Pose2 & here,
                              double window_m);
// The cells of `grid` that `footprint`'s polygon touches at `pose` (closed contact, as the swept validation tests a
// pose), row-major indices in ascending order; none for a pose outside the map. `footprint` is a checker on a grid of
// the same geometry.
std::vector<std::size_t> footprint_cells(const routing::GridSnapshot & grid, const routing::FootprintChecker & footprint,
                                         const routing::Pose2 & pose);
// The same for the polygon turning in place from `pose` to each heading of `turn` in order, each the short way: every
// end and the sweeps between, sampled and dilated as the swept validation samples a motion (a sample every
// `max_point_step_m` of the outermost point's travel at most). A turn of nothing gives the pose's own cells.
std::vector<std::size_t> footprint_cells(const routing::GridSnapshot & grid, const routing::FootprintChecker & footprint,
                                         const routing::Pose2 & pose, const std::vector<double> & turn,
                                         double max_point_step_m);
// The heading the Smac port starts a search from for a robot at `yaw`, as the plan's first pose then carries it (in
// (-pi, pi]): the lattice's nearest heading by the port's own rule (SmacPlannerLattice::begin and
// LatticeMotionTable::getClosestAngularBin), not the robot's. The lattice's headings are not evenly spaced.
double lattice_start_heading(const routing::smac::LatticeMetadata & lattice, double yaw);
// The heading at which the Smac port tests a pose of that start heading for collision, in [0, 2 pi): the port's
// collision checker keeps the footprint at 72 headings of 5 degrees and takes the one whose index is the lattice
// heading's, truncated (NodeLattice::isNodeValid, GridCollisionChecker::inCollision). With a 16-heading lattice that
// is 25 degrees for 26.57 and 60 for 63.43 (and their images in the other quarters); the other eight headings are
// tested as they are.
double lattice_test_heading(const routing::smac::LatticeMetadata & lattice, double yaw);
// The cells a search that starts at `pose` tests there, which the robot itself stands on: those of `footprint`'s
// polygon turning in place from the robot's yaw over the lattice heading the search starts from (the validation's
// first pose, the adoption connector) to the heading Smac tests that at, once at the robot's place and once at
// `cell_centre`, the centre of the robot's cell, where Smac's collision checker puts the footprint (the caller takes
// it from the port's costmap). Row-major indices in ascending order.
std::vector<std::size_t> search_start_cells(const routing::GridSnapshot & grid,
                                            const routing::FootprintChecker & footprint,
                                            const routing::smac::LatticeMetadata & lattice, const routing::Pose2 & pose,
                                            const routing::Point2 & cell_centre, double max_point_step_m);

// How many of `route`'s leading poses are its start part for `cells` (ascending: the cells a search's start cleared):
// the poses before the first motion from one pose to the next whose sweep, as the swept validation samples it with
// `footprint`, touches none of the cells. Every pose of a route that never leaves the cells; none without cells.
std::size_t route_start_part(const routing::GridSnapshot & grid, const routing::FootprintChecker & footprint,
                             const std::vector<routing::Pose2> & route, const std::vector<std::size_t> & cells,
                             double max_point_step_m);

// The cells a search's route keeps cleared on its start part: the cells of the search's band (`band`, ascending,
// row-major on a grid `width` cells wide) that the layer had Occupied when it started (`occupied`, ascending, of the
// band), and the band's cells within `ring` cells of them (8-connected). A cell of the band confirmed later is not
// kept (the route is checked against it), except within the ring: an obstacle whose voxels grow by one (`ring` = the
// voxel over the map's resolution, rounded up) is the obstacle the search cleared, and beside the body the route would
// be re-planned onto the same cells and fail. Ascending.
std::vector<std::size_t> kept_search_cells(const std::vector<std::size_t> & band, const std::vector<std::size_t> & occupied,
                                           int width, int ring);
// The ring kept_search_cells keeps: the cells one voxel of `voxel_m` can cover on a map of `resolution`, rounded up (1
// for 5 cm voxels on a 5 cm route map).
int voxel_ring_cells(double voxel_m, double resolution);
}  // namespace wholebody::planner
