#pragma once
// Linearized distance constraints between the robot's collision primitives (the URDF boxes
// and cylinders and the payload box) and the obstacle world, per predicted stage:
//   distance + gradient * dx >= margin,  gradient = n^T J(p),
// with n the unit normal from the obstacle to the nearest robot point p and J(p) the Jacobian
// of p with respect to the whole state (base pose and all six joints), so the escape
// directions stay consistent along the chain. Distances come from FCL (exact boxes and
// cylinders, GJK).
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <string>
#include <vector>

#include <Eigen/Core>

#include "hull_footprint/robot_model.hpp"
#include "wholebody/mpc/model.hpp"
#include "wholebody/mpc/world.hpp"

namespace wholebody::mpc
{
struct CollisionConfig
{
  double margin_m = 0.05;
  // Rows of base primitives against obstacles: kept outside the collision
  // monitor's wholebody StopZone (wholebody_mpc.yaml collision.base_margin_m); equal to margin_m by default.
  double base_margin_m = 0.05;
  double activation_m = 0.8;  // only pairs closer than this produce rows
  int pairs_per_stage = 8;    // closest pairs kept per stage; the rest are counted as dropped when asked for
  double floor_top_m = 0.15;  // the panel and wrist links stay above this plane
  // Panel-against-arm-link rows: off in the original MPC; when on, the panel against
  // each of self_links, at most self_pairs_per_stage rows per stage on top of pairs_per_stage.
  bool self_rows = false;
  int self_pairs_per_stage = 2;
  std::vector<std::string> self_links;
  // Mid-stage rows: the intervals k -> k+1 of stages 1..K-1, K = ceil(midstage_horizon_s / dt), also get
  // rows at their midpoints (Controller: midstage_rows). Off in the original MPC.
  bool midstage_rows = false;
  double midstage_horizon_s = 1.0;
  // Contact-point rows: every obstacle and floor row also gets one row per point of
  // its robot primitive's hull (box corners, cylinder rim polygon) within contact_band_m of the pair's distance,
  // against the pair's separating plane, so a turn that brings a corner closer is seen; penetration is measured along
  // the other solid's face axes only, which do not turn with the robot. Rows beyond the per-stage budget. Off in the
  // MPC.
  bool contact_points = false;
  double contact_band_m = 0.02;
};

// The rows CollisionModel::rows chooses per stage: pairs_per_stage, plus self_pairs_per_stage with self_rows.
inline int stage_row_budget(const CollisionConfig & c)
{
  return c.pairs_per_stage + (c.self_rows ? c.self_pairs_per_stage : 0);
}
// The collision rows a stage of the QP holds: its own, and as many again at its interval's midpoint with
// midstage_rows (every stage, so the stages stay uniform; unused rows are padded).
inline int row_budget(const CollisionConfig & c) { return stage_row_budget(c) * (c.midstage_rows ? 2 : 1); }

struct DistanceRow
{
  int stage;             // index into the nominal trajectory
  int link;              // link_index() of the robot primitive's link; link_index("panel") for the payload box
  std::string obstacle;  // obstacle name, "self/<base link>" (panel versus base), "self/<arm link>"
                         // (panel versus an arm link, collision.self_rows), or "floor"
  double distance;       // signed: negative when penetrating
  Eigen::Matrix<double, 1, kNx> gradient;  // d distance / d x at the nominal
  int primitive = -1;    // the robot primitive (index in the model's primitives); -1: any of `link`'s
  double margin = 0.05;  // the row's margin: base_margin_m for a base primitive against an obstacle, else margin_m
  bool base = false;     // a base primitive against an obstacle (the row whose margin is base_margin_m)
  // A mid-stage row: at the midpoint of the interval stage -> stage + 1, linearized through the
  // half-step model; `gradient` is d distance / d x_stage and control_gradient d distance / d u_stage.
  bool midstage = false;
  Eigen::Matrix<double, 1, kNu> control_gradient = Eigen::Matrix<double, 1, kNu>::Zero();
  int corner = -1;       // collision.contact_points: the hull point of `primitive` (-1: the pair's closest point)
};

struct CollisionStats
{
  // In: count the pairs beyond the budget. The count needs exact distances for pairs that are not kept; a caller
  // that does not read dropped_pairs sets this false (or passes no stats) and gets the same rows for less work.
  bool count_dropped = true;
  int active_pairs = 0;   // rows returned
  int dropped_pairs = 0;  // pairs within activation_m beyond the per-stage budget (0 when not counted)
  // Exact evaluations of obstacle and panel-base candidates (the work the bounds and count_dropped reduce). A
  // panel-base candidate counts once; the self rows' panel-arm distances and the mid-stage rows are not counted.
  int exact_distances = 0;
  int self_pairs = 0;     // panel-against-arm-link rows among them (collision.self_rows)
  double compute_s = 0.0;
};

// The closest robot primitive and obstacle at one state (CollisionModel::nearest).
struct NearestPair
{
  double distance;       // signed: negative when penetrating
  std::string link;      // link of the robot primitive ("panel" for the payload box)
  std::string obstacle;  // obstacle name
  bool exact = true;     // false: `distance` is a lower bound and `link` empty (nearest_each's exact_below)
};

// The one-sided slopes of a pair's distance with respect to the state: forward (d(x + h e_i) -
// d(x)) / h and backward (d(x) - d(x - h e_i)) / h per component. Where the closest features switch (a box parallel to
// a face, turning) the distance has a kink, the two differ and the central difference is not a slope of either side:
// a motion dx_i > 0 changes the distance by forward_i dx_i, dx_i < 0 by backward_i dx_i.
struct PairGradient
{
  Eigen::Matrix<double, kNx, 1> forward = Eigen::Matrix<double, kNx, 1>::Zero();
  Eigen::Matrix<double, kNx, 1> backward = Eigen::Matrix<double, kNx, 1>::Zero();
  Eigen::Matrix<double, kNx, 1> central() const { return 0.5 * (forward + backward); }
  Eigen::Matrix<double, kNx, 1> kink() const { return forward - backward; }
};

class CollisionModel
{
public:
  // `primitives` from hull_footprint::load_primitives with the payload; every
  // primitive's link must be known to the whole-body model (link_index). Throws
  // std::invalid_argument when a box carried by the last arm joint (the payload) is present but
  // none matches the model's "panel" frame (the payload the model was generated for).
  CollisionModel(const std::vector<hull_footprint::Primitive> & primitives, CollisionConfig config);

  // Rows for stage k = 0..N-1 of `nominal` (state at now + k * dt) against world.at(k * dt, now):
  // every robot primitive versus every obstacle box, the panel versus the base (one row: its
  // closest base primitive), and the panel and wrist links versus the floor plane at
  // floor_top_m. A primitive that only moves in the plane (base, shoulder pan) gets no row for
  // an obstacle it cannot reach in height. Per stage the pairs_per_stage closest pairs within
  // activation_m are returned, ordered by stage then distance; with collision.self_rows each stage then gets the
  // panel against its self_pairs_per_stage closest self_links (own budget, after that stage's other rows).
  // Without `stats`, or with stats->count_dropped false, the pairs beyond the budget are not counted and their
  // exact distances are not computed; the rows are the same.
  std::vector<DistanceRow> rows(const std::vector<State> & nominal, double dt, double now, const World & world,
                                CollisionStats * stats) const;
  // As rows(), with stage k's movers predicted to now + times[k] (one
  // time per state) instead of now + k * dt. The medium planner's speed schedule samples the route by distance: a mover
  // belongs where it is when the robot reaches the sample. std::invalid_argument when the sizes differ.
  std::vector<DistanceRow> rows_at(const std::vector<State> & nominal, const std::vector<double> & times, double now,
                                   const World & world, CollisionStats * stats) const;
  // As rows() against the known and perceived boxes alone, the movers left out (the medium
  // planner's passage logic is about the static geometry a posture must pass; movers are the time-indexed rows').
  std::vector<DistanceRow> static_rows(const std::vector<State> & nominal, const World & world,
                                       CollisionStats * stats) const;

  // The robot primitive closest to any of `obstacles` at state `x`, with no margin and no
  // activation distance: every primitive (including the base's, whatever its height) against
  // every obstacle box, which is the true 3D distance a recording is scored with. Self distances
  // and the floor plane are not obstacles. Empty without obstacles.
  std::optional<NearestPair> nearest(const State & x, const std::vector<ObstacleBox> & obstacles) const;
  // The same distance for EACH obstacle, index for index with `obstacles`
  // (its closest robot primitive's link), the robot placed once. For the check's cost with perceived boxes: an
  // obstacle whose lower bound (the gap to the whole robot's bounding box, else the least over the primitives of their
  // bounding boxes' gap and separating axes) exceeds `exact_below` is not measured: its entry holds that bound, an
  // empty link and exact false; the others are as without it. And the floor as the MPC's rows measure it: the lowest
  // point of the primitives kept above the floor (the panel and the wrist links) above floor_top_m; +infinity without
  // such a primitive.
  std::vector<NearestPair> nearest_each(const State & x, const std::vector<ObstacleBox> & obstacles,
                                        double exact_below = std::numeric_limits<double>::infinity()) const;
  double floor_distance(const State & x) const;

  // The distance of `row`'s pair at state `x` with the obstacles where they are now
  // (world.at(0, now)): the row's robot primitive (every primitive of row.link when it has none)
  // against its obstacle, the panel against that link for a "self/<arm link>" row, the panel against its closest base
  // primitive for a "self/<base link>" row, the lowest point of the primitive above the floor plane for a "floor" row.
  // +infinity when the obstacle is no longer in the world (e.g. a stale mover). The slack gate's current violation.
  double pair_distance(const State & x, const DistanceRow & row, const World & world, double now) const;
  // pair_distance's one-sided slopes at x with step h (m for x, y; rad for yaw and the joints). Diagnostics only.
  PairGradient pair_gradient(const State & x, const DistanceRow & row, const World & world, double now,
                             double h = 1e-6) const;

  // Minimum distance of the arm and panel primitives (everything the arm moves) to the
  // obstacles with the arm set to `joints` at each nominal base pose, capped at activation_m
  // (the tightness input).
  double clearance_with_joints(const std::vector<State> & nominal, const Eigen::Matrix<double, 6, 1> & joints,
                               double dt, double now, const World & world) const;
  // The same per stage (each capped at activation_m): the side picker's probe.
  // Its minimum equals clearance_with_joints.
  std::vector<double> clearance_per_stage(const std::vector<State> & nominal, const Eigen::Matrix<double, 6, 1> & joints,
                                          double dt, double now, const World & world) const;

  // The panel's distance to each link the arm moves (every non-base primitive but the payload, the smallest per
  // link), sorted by link name; empty without a payload: the panel-against-arm-link pairs.
  std::vector<std::pair<std::string, double>> self_distances(const State & x) const;
  // The panel against the closest of collision.self_links at `x` (link "panel", obstacle the arm link); empty without
  // self links or a payload. The arm-link clearance a recording is scored with.
  std::optional<NearestPair> nearest_self(const State & x) const;
  // The panel's exact distance to the closest base body at `x` (the pair the MPC's self row keeps apart); +infinity
  // without a panel. For the stop check; the MPC's rows do not use it.
  double panel_base_distance(const State & x) const;

  const CollisionConfig & config() const;
  // True for a primitive that no arm joint moves (the base's), by index in the model's primitives.
  bool is_base(int primitive) const;

private:
  struct Impl;
  // rows(), rows_at() and static_rows(): stage k's movers predicted to now + times[k], or none without `movers`
  std::vector<DistanceRow> rows_for(const std::vector<State> & nominal, const std::vector<double> & times, bool movers,
                                    double now, const World & world, CollisionStats * stats) const;
  std::shared_ptr<const Impl> impl_;
};
}  // namespace wholebody::mpc
