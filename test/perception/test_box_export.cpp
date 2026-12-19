// The merged-box export.
#include <gtest/gtest.h>

#include <random>
#include <set>

#include "wholebody/perception/box_export.hpp"

namespace mp = wholebody::perception;
using Eigen::Vector3d;
using Eigen::Vector3i;

namespace
{
constexpr double kVoxel = 0.05;

bool contains(const mp::Aabb & box, const Vector3i & voxel)
{
  const Vector3d centre = (voxel.cast<double>() + Vector3d::Constant(0.5)) * kVoxel;
  return (centre.array() > box.lo.array()).all() && (centre.array() < box.hi.array()).all();
}
bool covered(const std::vector<mp::Aabb> & boxes, const std::vector<Vector3i> & voxels)
{
  for (const auto & v : voxels)
    if (std::none_of(boxes.begin(), boxes.end(), [&](const mp::Aabb & b) { return contains(b, v); })) return false;
  return true;
}
double volume(const std::vector<mp::Aabb> & boxes)
{
  double total = 0.0;
  for (const auto & b : boxes) total += (b.hi - b.lo).prod();
  return total;
}
std::vector<Vector3i> block(const Vector3i & lo, const Vector3i & size)
{
  std::vector<Vector3i> voxels;
  for (int x = 0; x < size.x(); ++x)
    for (int y = 0; y < size.y(); ++y)
      for (int z = 0; z < size.z(); ++z) voxels.push_back(lo + Vector3i(x, y, z));
  return voxels;
}

mp::ScanPoints scan_of(const std::vector<Vector3i> & voxels)
{
  mp::ScanPoints s;
  for (const auto & v : voxels) {
    s.points.push_back((v.cast<double>() + Vector3d::Constant(0.5)) * kVoxel);
    s.origins.push_back(Vector3d(0.0, 0.0, 1.0));
    s.t.push_back(0.0);
    s.batch.push_back(0);
  }
  return s;
}
// Confirms `voxels` in the layer by 2.1 s of scans from t0: one scan more than confirm_s takes, so that rounding in
// the scan times does not decide it.
void confirm(mp::VoxelLayer & layer, const std::vector<Vector3i> & voxels, double t0)
{
  const auto s = scan_of(voxels);
  for (int k = 0; k <= 21; ++k) layer.integrate(s, s, t0 + 0.1 * k);
}
}  // namespace

TEST(BoxExport, MergesAWallIntoFewBoxes)
{
  const auto wall = block(Vector3i(40, -2, 1), Vector3i(40, 4, 20));  // 2.0 x 0.2 x 1.0 m
  const auto boxes = mp::merge_boxes(wall, kVoxel, 64);
  ASSERT_LE(boxes.size(), 3u);
  ASSERT_EQ(boxes.size(), 1u);  // a full block is one box
  EXPECT_LT((boxes[0].lo - Vector3d(2.0, -0.1, 0.05)).norm(), 1e-12);
  EXPECT_LT((boxes[0].hi - Vector3d(4.0, 0.1, 1.05)).norm(), 1e-12);
}

TEST(BoxExport, AnLShapeIsTwoBoxesOfItsOwnVolume)
{
  auto voxels = block(Vector3i(0, 0, 2), Vector3i(20, 4, 10));
  const auto leg = block(Vector3i(0, 4, 2), Vector3i(4, 16, 10));
  voxels.insert(voxels.end(), leg.begin(), leg.end());
  const auto boxes = mp::merge_boxes(voxels, kVoxel, 64);
  EXPECT_LE(boxes.size(), 2u);
  EXPECT_TRUE(covered(boxes, voxels));
  EXPECT_NEAR(volume(boxes), voxels.size() * kVoxel * kVoxel * kVoxel, 1e-12);  // exact under the cap
}

TEST(BoxExport, BoxesContainEveryConfirmedVoxel)
{
  std::mt19937 rng(7);
  std::uniform_int_distribution<int> coordinate(-15, 15), height(1, 30);
  std::set<std::tuple<int, int, int>> unique;
  while (unique.size() < 300) unique.insert({coordinate(rng), coordinate(rng), height(rng)});
  std::vector<Vector3i> voxels;
  for (const auto & [x, y, z] : unique) voxels.emplace_back(x, y, z);
  const auto boxes = mp::merge_boxes(voxels, kVoxel, 1000);
  EXPECT_TRUE(covered(boxes, voxels));
  EXPECT_NEAR(volume(boxes), voxels.size() * kVoxel * kVoxel * kVoxel, 1e-9);
  // deterministic and sorted by the low corner
  std::shuffle(voxels.begin(), voxels.end(), rng);
  const auto again = mp::merge_boxes(voxels, kVoxel, 1000);
  ASSERT_EQ(again.size(), boxes.size());
  for (size_t i = 0; i < boxes.size(); ++i) {
    EXPECT_EQ((again[i].lo - boxes[i].lo).norm(), 0.0);
    EXPECT_EQ((again[i].hi - boxes[i].hi).norm(), 0.0);
    if (i > 0) EXPECT_TRUE(std::make_tuple(boxes[i - 1].lo.x(), boxes[i - 1].lo.y(), boxes[i - 1].lo.z()) <=
                           std::make_tuple(boxes[i].lo.x(), boxes[i].lo.y(), boxes[i].lo.z()));
  }
}

TEST(BoxExport, CapNeverDropsOccupiedSpace)
{
  std::mt19937 rng(3);
  std::uniform_int_distribution<int> coordinate(-40, 40), height(1, 40);
  std::set<std::tuple<int, int, int>> unique;
  while (unique.size() < 200) unique.insert({coordinate(rng), coordinate(rng), height(rng)});
  std::vector<Vector3i> voxels;
  for (const auto & [x, y, z] : unique) voxels.emplace_back(x, y, z);
  ASSERT_GT(mp::merge_boxes(voxels, kVoxel, 100000).size(), 16u);  // scattered: far more boxes than the cap
  const auto capped = mp::merge_boxes(voxels, kVoxel, 16);
  EXPECT_LE(capped.size(), 16u);
  EXPECT_GE(capped.size(), 1u);
  EXPECT_TRUE(covered(capped, voxels));
  EXPECT_EQ(mp::merge_boxes(voxels, kVoxel, 1).size(), 1u);  // at the limit: the bounding box
  EXPECT_TRUE(covered(mp::merge_boxes(voxels, kVoxel, 1), voxels));
}

TEST(BoxExport, ClutterInOnePlaceDoesNotInflateBoxesElsewhere)
{
  // over the cap only the cluttered places are coarsened; a clean face far from the clutter (a box beside a door) keeps
  // its exact extent
  std::mt19937 rng(11);
  std::uniform_int_distribution<int> coordinate(0, 25), height(1, 30);
  std::set<std::tuple<int, int, int>> unique;
  while (unique.size() < 150) unique.insert({coordinate(rng), coordinate(rng), height(rng)});
  std::vector<Vector3i> voxels;
  for (const auto & [x, y, z] : unique) voxels.emplace_back(x, y, z);
  const auto face = block(Vector3i(203, -97, 3), Vector3i(1, 9, 17));  // 10 m away, off every coarse lattice
  voxels.insert(voxels.end(), face.begin(), face.end());
  ASSERT_GT(mp::merge_boxes(voxels, kVoxel, 100000).size(), 16u);
  const auto capped = mp::merge_boxes(voxels, kVoxel, 16);
  EXPECT_LE(capped.size(), 16u);
  EXPECT_TRUE(covered(capped, voxels));
  const auto exact = std::find_if(capped.begin(), capped.end(), [](const mp::Aabb & b) {
    return (b.lo - Vector3d(203, -97, 3) * kVoxel).norm() < 1e-12 && (b.hi - Vector3d(204, -88, 20) * kVoxel).norm() < 1e-12;
  });
  EXPECT_NE(exact, capped.end());
}

TEST(BoxExport, SmallGapsAreFilledNotTheOutside)
{
  // range noise leaves a perceived surface ragged: pits and missing voxels inside it. Gaps of at most max_gap voxels
  // between two occupied voxels along an axis are filled (inside the obstacle's own extent: still a superset, and
  // nothing passes through a 10 cm hole); wider gaps and everything outside stay as they are.
  auto face = block(Vector3i(40, 0, 2), Vector3i(1, 12, 10));  // a face 12 x 10 voxels
  const auto full = face;
  const auto missing = [](const Vector3i & v) {
    return (v.y() == 3 && v.z() == 5) || (v.y() == 7 && (v.z() == 6 || v.z() == 7)) || (v.y() == 10 && v.z() == 2);
  };
  face.erase(std::remove_if(face.begin(), face.end(), missing), face.end());
  ASSERT_EQ(face.size(), full.size() - 4);
  ASSERT_GT(mp::merge_boxes(face, kVoxel, 64).size(), 4u);  // the pits fragment it
  const auto filled = mp::fill_gaps(face, 2);
  EXPECT_EQ(filled.size(), full.size());
  EXPECT_EQ(mp::merge_boxes(filled, kVoxel, 64).size(), 1u);
  // a superset that does not grow: the same bounding box, every original voxel kept
  for (const auto & v : face) EXPECT_NE(std::find(filled.begin(), filled.end(), v), filled.end());
  for (const auto & v : filled) {
    EXPECT_EQ(v.x(), 40);
    EXPECT_GE(v.y(), 0);
    EXPECT_LE(v.y(), 11);
    EXPECT_GE(v.z(), 2);
    EXPECT_LE(v.z(), 11);
  }
  // two posts three voxels apart stay two posts (a gap wider than max_gap); two voxels apart they close
  auto posts = block(Vector3i(0, 0, 0), Vector3i(1, 1, 8));
  const auto other = block(Vector3i(0, 4, 0), Vector3i(1, 1, 8));
  posts.insert(posts.end(), other.begin(), other.end());
  EXPECT_EQ(mp::fill_gaps(posts, 2).size(), posts.size());
  EXPECT_EQ(mp::fill_gaps(posts, 3).size(), posts.size() + 3 * 8);
  EXPECT_EQ(mp::fill_gaps(posts, 0).size(), posts.size());
  EXPECT_TRUE(mp::fill_gaps({}, 2).empty());
}

TEST(BoxExport, TheExportFillsSmallGaps)
{
  // BoxExport::update fills gaps of fill_gap_voxels (2) before it merges: a face with a pit is one box
  mp::PerceptionConfig config;
  mp::VoxelLayer layer{config};
  mp::BoxExport exporter{config};
  auto face = block(Vector3i(40, 0, 2), Vector3i(1, 8, 8));
  face.erase(std::remove_if(face.begin(), face.end(), [](const Vector3i & v) { return v.y() == 4 && v.z() == 5; }), face.end());
  confirm(layer, face, 0.0);
  ASSERT_EQ(layer.occupied().size(), 63u);
  const auto boxes = exporter.update(layer);
  ASSERT_EQ(boxes.size(), 1u);
  EXPECT_LT((boxes[0].box.lo - Vector3d(40, 0, 2) * kVoxel).norm(), 1e-12);
  EXPECT_LT((boxes[0].box.hi - Vector3d(41, 8, 10) * kVoxel).norm(), 1e-12);
  // off, the export is the voxels exactly
  mp::PerceptionConfig exact = config;
  exact.fill_gap_voxels = 0;
  EXPECT_GT(mp::BoxExport{exact}.update(layer).size(), 1u);
}

TEST(BoxExport, TheCapHoldsForAnyVoxelSet)
{
  // The cap holds on the boxes as exported, not on per-tile boxes that are merged again afterwards (merging exact
  // tiles does not always give fewer boxes). Whatever the voxels: at most max_boxes
  // boxes, every voxel covered.
  for (unsigned seed = 1; seed <= 300; ++seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> where(-70, 70), height(1, 40), length(1, 30), cap(4, 64), pieces(3, 40), kind(0, 2);
    std::set<std::tuple<int, int, int>> unique;
    const int n = pieces(rng);
    for (int i = 0; i < n; ++i) {  // ragged faces and bars across several tiles, like perceived surfaces
      const int x = where(rng), y = where(rng), z = height(rng), l = length(rng), k = kind(rng);
      std::uniform_int_distribution<int> skip(0, 5);
      for (int a = 0; a < l; ++a)
        for (int b = 0; b < 1 + l / 6; ++b)
          if (skip(rng) != 0) unique.insert(k == 0 ? std::make_tuple(x + a, y + b, z) : k == 1 ? std::make_tuple(x + b, y + a, z)
                                                                                                : std::make_tuple(x, y + a, z + b));
    }
    std::vector<Vector3i> voxels;
    for (const auto & [x, y, z] : unique) voxels.emplace_back(x, y, z);
    const int max_boxes = cap(rng);
    const auto boxes = mp::merge_boxes(voxels, kVoxel, max_boxes);
    ASSERT_LE(static_cast<int>(boxes.size()), max_boxes) << "seed " << seed;
    ASSERT_TRUE(covered(boxes, voxels)) << "seed " << seed;
  }
}

TEST(BoxExport, NoVoxelsNoBoxes)
{
  EXPECT_TRUE(mp::merge_boxes({}, kVoxel, 64).empty());
  EXPECT_THROW(mp::merge_boxes({Vector3i(0, 0, 0)}, kVoxel, 0), std::invalid_argument);
}

TEST(BoxExport, NamesAreStableWhileTheVoxelsStay)
{
  mp::PerceptionConfig config;
  mp::VoxelLayer layer{config};
  mp::BoxExport exporter{config};
  // faces one voxel thick, as a lidar sees an obstacle (returns from inside a solid would be rays through its front)
  const auto pallet = block(Vector3i(40, 0, 2), Vector3i(1, 6, 6));
  confirm(layer, pallet, 0.0);
  const auto first = exporter.update(layer);
  ASSERT_EQ(first.size(), 1u);
  EXPECT_EQ(first[0].name.rfind("perceived/", 0), 0u);
  EXPECT_EQ(exporter.update(layer)[0].name, first[0].name);

  // a second obstacle nearer the origin (it sorts first): the pallet keeps its name, the new box gets another
  auto both = pallet;
  const auto crate = block(Vector3i(-50, 10, 2), Vector3i(1, 4, 4));
  both.insert(both.end(), crate.begin(), crate.end());
  confirm(layer, both, 2.2);
  const auto second = exporter.update(layer);
  ASSERT_EQ(second.size(), 2u);
  const auto & pallet_box = second[0].box.lo.x() > 0.0 ? second[0] : second[1];
  const auto & crate_box = second[0].box.lo.x() > 0.0 ? second[1] : second[0];
  EXPECT_EQ(pallet_box.name, first[0].name);
  EXPECT_NE(crate_box.name, first[0].name);

  // the pallet grows by a layer of voxels: still the same obstacle, the same name
  auto grown = both;
  const auto more = block(Vector3i(40, 6, 2), Vector3i(1, 1, 6));
  grown.insert(grown.end(), more.begin(), more.end());
  confirm(layer, grown, 4.4);
  const auto third = exporter.update(layer);
  ASSERT_EQ(third.size(), 2u);
  for (const auto & box : third)
    EXPECT_EQ(box.name, box.box.lo.x() > 0.0 ? pallet_box.name : crate_box.name);

  exporter.reset();
  layer.clear();
  EXPECT_TRUE(exporter.update(layer).empty());
}
