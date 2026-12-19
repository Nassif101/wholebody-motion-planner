#include <cmath>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "wholebody/routing/approach.hpp"

namespace mr = wholebody::routing;

namespace
{
constexpr double kHalfPi = mr::kPi / 2.0;
// R4's door: the axis x = 7.825, the jambs' faces at y = 13.60 and 13.90, 1.05 m wide.
const mr::GivenPassage kR4{{7.825, 13.60}, {7.825, 13.90}, 1.05};

// The 16 headings of the shipped lattice.
std::vector<double> headings()
{
  nlohmann::json data;
  std::ifstream(std::string(ROUTING_PRIMITIVES)) >> data;
  return data.at("lattice_metadata").at("heading_angles").get<std::vector<double>>();
}

std::vector<mr::Pose2> line(const std::vector<mr::Point2> & points)
{
  std::vector<mr::Pose2> out;
  for (std::size_t i = 0; i < points.size(); ++i) {
    const auto & a = points[i + 1 < points.size() ? i : i - 1];
    const auto & b = points[i + 1 < points.size() ? i + 1 : i];
    out.push_back({points[i].x, points[i].y, std::atan2(b.y - a.y, b.x - a.x)});
  }
  return out;
}

mr::Passage northwards() { return mr::crossed_passages(line({{7.825, 13.0}, {7.825, 15.0}}), {kR4}).at(0); }

void expect_pose(const mr::Pose2 & got, double x, double y, double yaw)
{
  EXPECT_NEAR(got.x, x, 1e-9);
  EXPECT_NEAR(got.y, y, 1e-9);
  EXPECT_NEAR(got.yaw, yaw, 1e-9);
}
}  // namespace

TEST(Approach, PosesForR4)
{
  // The route crosses the gate crooked: the passage's axis is the given one, not the route's.
  const auto found = mr::crossed_passages(line({{6.5, 12.6}, {7.6, 13.4}, {7.9, 14.1}, {7.825, 15.2}}), {kR4});
  ASSERT_EQ(found.size(), 1u);
  EXPECT_NEAR(found[0].entry.x, 7.825, 1e-9);
  EXPECT_NEAR(found[0].entry.y, 13.60, 1e-9);
  EXPECT_NEAR(found[0].far.x, 7.825, 1e-9);
  EXPECT_NEAR(found[0].far.y, 13.90, 1e-9);
  EXPECT_NEAR(found[0].yaw, kHalfPi, 1e-9);
  EXPECT_NEAR(found[0].width_m, 1.05, 1e-12);
  expect_pose(mr::approach_pose(found[0], 0.65, headings()), 7.825, 12.95, kHalfPi);
  expect_pose(mr::exit_pose(found[0], 0.5, headings()), 7.825, 14.40, kHalfPi);
}

TEST(Approach, CrossingAgainstTheAxisSwapsEntryAndFarSide)
{
  const auto found = mr::crossed_passages(line({{7.8, 15.2}, {7.85, 13.0}}), {kR4});
  ASSERT_EQ(found.size(), 1u);
  EXPECT_NEAR(found[0].entry.y, 13.90, 1e-9);
  EXPECT_NEAR(found[0].far.y, 13.60, 1e-9);
  EXPECT_NEAR(found[0].yaw, -kHalfPi, 1e-9);
  expect_pose(mr::approach_pose(found[0], 0.65, headings()), 7.825, 14.55, -kHalfPi);
  expect_pose(mr::exit_pose(found[0], 0.5, headings()), 7.825, 13.10, -kHalfPi);
}

TEST(Approach, ARouteBesideTheGateCrossesNothing)
{
  EXPECT_TRUE(mr::crossed_passages(line({{8.425, 13.0}, {8.425, 15.0}}), {kR4}).empty());   // 0.6 m east of the axis
  EXPECT_TRUE(mr::crossed_passages(line({{7.825, 12.0}, {7.825, 13.65}}), {kR4}).empty());  // ends 0.1 m before the gate
  EXPECT_TRUE(mr::crossed_passages(line({{7.825, 12.0}, {7.825, 15.0}}), {}).empty());
  EXPECT_TRUE(mr::crossed_passages({}, {kR4}).empty());
  EXPECT_THROW(mr::crossed_passages(line({{0.0, 0.0}, {1.0, 0.0}}), {{{0.5, 0.0}, {0.5, 0.0}, 1.0}}), std::invalid_argument);
  EXPECT_THROW(mr::crossed_passages(line({{0.0, 0.0}, {1.0, 0.0}}), {{{0.4, 0.0}, {0.6, 0.0}, 0.0}}), std::invalid_argument);
  EXPECT_TRUE(mr::crossed_passages({{7.825, 13.75, kHalfPi}}, {kR4}).empty());
}

TEST(Approach, APointOnTheGateIsCrossedOnceOrNotAtAll)
{
  EXPECT_EQ(mr::crossed_passages(line({{7.825, 13.0}, {7.825, 13.75}, {7.825, 14.5}}), {kR4}).size(), 1u);
  EXPECT_EQ(mr::crossed_passages(line({{7.825, 14.5}, {7.825, 13.75}, {7.825, 13.0}}), {kR4}).size(), 1u);
  EXPECT_TRUE(mr::crossed_passages(line({{7.825, 13.0}, {7.825, 13.75}, {7.7, 13.0}}), {kR4}).empty());  // turns back
  EXPECT_TRUE(mr::crossed_passages(line({{7.825, 13.0}, {7.825, 13.75}}), {kR4}).empty());  // ends on it
  EXPECT_TRUE(mr::crossed_passages(line({{7.825, 14.5}, {7.825, 13.75}}), {kR4}).empty());
}

TEST(Approach, ARouteAlongTheGateIsCrossedWhereItFirstLiesInIt)
{
  // several poses on the gate's plane (kR4: x from 7.30 to 8.35)
  EXPECT_EQ(mr::crossed_passages(line({{7.825, 13.0}, {7.825, 13.75}, {8.5, 13.75}, {8.5, 14.5}}), {kR4}).size(), 1u);
  EXPECT_EQ(mr::crossed_passages(line({{7.0, 13.0}, {7.0, 13.75}, {8.6, 13.75}, {8.6, 14.5}}), {kR4}).size(), 1u);
  EXPECT_EQ(mr::crossed_passages(line({{8.6, 13.0}, {8.6, 13.75}, {7.8, 13.75}, {7.8, 14.5}}), {kR4}).size(), 1u);
  EXPECT_TRUE(mr::crossed_passages(line({{8.4, 13.0}, {8.4, 13.75}, {9.0, 13.75}, {9.0, 14.5}}), {kR4}).empty());
  // its place in the route is where it first lies in the gate: before an eastward passage crossed on the plane
  const mr::GivenPassage eastward{{8.0, 13.75}, {8.1, 13.75}, 1.0};
  const auto found = mr::crossed_passages(line({{7.825, 13.0}, {7.825, 13.75}, {8.3, 13.75}, {8.3, 14.5}}), {eastward, kR4});
  ASSERT_EQ(found.size(), 2u);
  EXPECT_NEAR(found[0].yaw, kHalfPi, 1e-9);
  EXPECT_NEAR(found[1].yaw, 0.0, 1e-9);
}

TEST(Approach, TheCrossingPointIsInterpolated)
{
  // one segment with an end beside the gate (kR4: x from 7.30 to 8.35, y = 13.75)
  EXPECT_EQ(mr::crossed_passages(line({{6.9, 13.25}, {8.1, 14.25}}), {kR4}).size(), 1u);   // crosses at x = 7.5
  EXPECT_EQ(mr::crossed_passages(line({{8.75, 13.25}, {7.55, 14.25}}), {kR4}).size(), 1u);  // at x = 8.15
  EXPECT_TRUE(mr::crossed_passages(line({{7.4, 13.65}, {6.0, 14.65}}), {kR4}).empty());     // at x = 7.26, from inside
  EXPECT_TRUE(mr::crossed_passages(line({{8.25, 13.65}, {9.65, 14.65}}), {kR4}).empty());   // at x = 8.39
  EXPECT_TRUE(mr::crossed_passages(line({{7.2, 13.0}, {7.2, 15.0}}), {kR4}).empty());       // west of it
  EXPECT_EQ(mr::crossed_passages(line({{7.9, 13.65}, {9.3, 14.65}}), {kR4}).size(), 1u);    // at x = 8.04, ends outside
  EXPECT_TRUE(mr::crossed_passages(line({{7.825, 13.75}, {7.825, 14.5}}), {kR4}).empty());  // starts on it
  EXPECT_TRUE(mr::crossed_passages(line({{7.825, 13.75}, {7.825, 13.0}}), {kR4}).empty());
  // two gates on one segment: in its order, however they are listed
  const mr::GivenPassage later{{7.825, 14.60}, {7.825, 14.90}, 1.05};
  const auto found = mr::crossed_passages(line({{7.825, 13.0}, {7.825, 16.0}}), {later, kR4});
  ASSERT_EQ(found.size(), 2u);
  EXPECT_NEAR(found[0].entry.y, 13.60, 1e-9);
  EXPECT_NEAR(found[1].entry.y, 14.60, 1e-9);
}

TEST(Approach, SameCrossings)
{
  const auto p = northwards();
  auto shifted = p, turned = p, away = p;
  shifted.entry.x += 0.1;  // the same door, its gate found two cells beside
  shifted.far.x += 0.1;
  turned.yaw += 0.6;
  away.entry.x += 0.6;
  away.far.x += 0.6;
  EXPECT_TRUE(mr::same_crossings({}, {}));
  EXPECT_TRUE(mr::same_crossings({p}, {p}));
  EXPECT_TRUE(mr::same_crossings({p}, {shifted}));
  EXPECT_FALSE(mr::same_crossings({p}, {turned}));
  EXPECT_FALSE(mr::same_crossings({p}, {away}));
  EXPECT_FALSE(mr::same_crossings({p}, {p, p}));
  EXPECT_FALSE(mr::same_crossings({p, away}, {away, p}));
  auto other_way = p;
  std::swap(other_way.entry, other_way.far);
  other_way.yaw = -p.yaw;
  EXPECT_FALSE(mr::same_crossings({p}, {other_way}));
}

TEST(Approach, CrossingsAreInRouteOrderAndRepeat)
{
  const mr::GivenPassage second{{9.0, 14.9}, {9.2, 14.9}, 1.0};  // an eastward passage
  const auto found =
    mr::crossed_passages(line({{7.825, 13.0}, {7.825, 14.9}, {10.0, 14.9}, {10.0, 14.8}, {7.825, 14.8}, {7.825, 13.0}}),
                         {second, kR4});
  ASSERT_EQ(found.size(), 4u);
  EXPECT_NEAR(found[0].yaw, kHalfPi, 1e-9);
  EXPECT_NEAR(found[1].yaw, 0.0, 1e-9);
  EXPECT_NEAR(std::abs(found[2].yaw), mr::kPi, 1e-9);
  EXPECT_NEAR(found[3].yaw, -kHalfPi, 1e-9);
}

TEST(Approach, HeadingsSnapToTheLattice)
{
  EXPECT_NEAR(mr::nearest_heading(0.30, headings()), 0.4636476090008061, 1e-12);
  EXPECT_NEAR(mr::nearest_heading(0.20, headings()), 0.0, 1e-12);
  EXPECT_NEAR(mr::nearest_heading(-kHalfPi, headings()), -kHalfPi, 1e-9);
  EXPECT_NEAR(mr::nearest_heading(2.0 * mr::kPi - 0.01, headings()), 0.0, 1e-12);  // across the wrap
  EXPECT_THROW(mr::nearest_heading(0.0, {}), std::invalid_argument);
  EXPECT_THROW(mr::nearest_heading(std::numeric_limits<double>::quiet_NaN(), headings()), std::invalid_argument);
  EXPECT_NEAR(mr::nearest_heading(0.25, {0.5, 0.0}), 0.5, 1e-12);  // a tie: the first
  EXPECT_NEAR(std::abs(mr::nearest_heading(-mr::kPi + 0.01, headings())), mr::kPi, 1e-9);
  // a slanted axis: the positions stay on it, the headings are the lattice's nearest
  const double c = std::cos(0.25), s = std::sin(0.25);
  const auto found = mr::crossed_passages(line({{-1.0 * c, -1.0 * s}, {1.0 * c, 1.0 * s}}),
                                          {{{0.0, 0.0}, {0.3 * c, 0.3 * s}, 1.0}});
  ASSERT_EQ(found.size(), 1u);
  EXPECT_NEAR(found[0].yaw, 0.25, 1e-9);
  expect_pose(mr::approach_pose(found[0], 0.65, headings()), -0.65 * c, -0.65 * s, 0.4636476090008061);
  expect_pose(mr::exit_pose(found[0], 0.5, headings()), 0.8 * c, 0.8 * s, 0.4636476090008061);
}

TEST(Approach, TurnsInPlace)
{
  const std::vector<mr::Pose2> straight{{0.0, 0.0, 0.0}, {0.05, 0.0, 0.0}, {0.1, 0.0, 0.0}, {0.15, 0.0, 0.0}};
  EXPECT_FALSE(mr::turns_in_place(straight, false, false));
  EXPECT_FALSE(mr::turns_in_place({}, false, false));
  auto middle = straight;
  middle.insert(middle.begin() + 2, {0.05, 0.0, 0.2});
  EXPECT_TRUE(mr::turns_in_place(middle, true, true));
  // at the start: two consecutive turning poses at the first position
  const std::vector<mr::Pose2> at_start{{0.0, 0.0, -0.4}, {0.0, 0.0, -0.2}, {0.0, 0.0, 0.0}, {0.05, 0.0, 0.0}};
  EXPECT_TRUE(mr::turns_in_place(at_start, false, true));
  EXPECT_FALSE(mr::turns_in_place(at_start, true, false));
  const std::vector<mr::Pose2> at_end{{0.0, 0.0, 0.0}, {0.05, 0.0, 0.0}, {0.05, 0.0, 0.2}, {0.05, 0.0, 0.4}};
  EXPECT_TRUE(mr::turns_in_place(at_end, true, false));
  EXPECT_FALSE(mr::turns_in_place(at_end, false, true));
  // a position the route comes back to is not its start
  const std::vector<mr::Pose2> back{{0.0, 0.0, 0.0}, {0.05, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 0.3}, {0.05, 0.0, 0.3}};
  EXPECT_TRUE(mr::turns_in_place(back, true, true));
  // a repeated pose, and one whose yaw differs by a whole turn, turn nothing
  EXPECT_FALSE(mr::turns_in_place({{0.0, 0.0, 0.0}, {0.05, 0.0, 0.0}, {0.05, 0.0, 0.0}, {0.05, 0.0, 2.0 * mr::kPi}, {0.1, 0.0, 0.0}},
                                  false, false));
}

TEST(Approach, EndsAtAndStraightBetween)
{
  const mr::Pose2 from{7.825, 12.95, kHalfPi}, to{7.825, 14.40, kHalfPi};
  const auto straight = line({{7.825, 12.95}, {7.825, 13.45}, {7.825, 13.95}, {7.825, 14.40}});
  EXPECT_TRUE(mr::ends_at(straight, to));
  EXPECT_TRUE(mr::straight_between(straight, from, to));
  EXPECT_FALSE(mr::ends_at(straight, {7.845, 14.40, kHalfPi}));       // 2 cm beside
  EXPECT_FALSE(mr::ends_at(straight, {7.825, 14.40, kHalfPi + 0.01}));
  EXPECT_TRUE(mr::ends_at(straight, {7.825, 14.40, kHalfPi - 2.0 * mr::kPi}));
  EXPECT_FALSE(mr::ends_at({}, to));
  // one point 6 cm off the line, over chords that stay within 0.09 rad
  EXPECT_FALSE(mr::straight_between(line({{7.825, 12.95}, {7.885, 13.68}, {7.825, 14.40}}), from, to));
  EXPECT_TRUE(mr::straight_between(line({{7.825, 12.95}, {7.865, 13.68}, {7.825, 14.40}}), from, to));
  // one chord 0.1 rad off, within 5 cm of the line
  EXPECT_FALSE(mr::straight_between(line({{7.825, 12.95}, {7.825, 13.45}, {7.845, 13.65}, {7.845, 14.40}}), from, to));
  // backwards along the line, and nothing to check
  EXPECT_FALSE(mr::straight_between(line({{7.825, 14.40}, {7.825, 12.95}}), from, to));
  EXPECT_FALSE(mr::straight_between({}, from, to));
  // it starts at `from` and stays between the two
  EXPECT_FALSE(mr::straight_between({to}, from, to));
  EXPECT_FALSE(mr::straight_between({from}, from, to));
  EXPECT_FALSE(mr::straight_between(line({{7.825, 10.0}, {7.825, 14.40}}), from, to));
  EXPECT_FALSE(mr::straight_between(line({{7.825, 13.95}, {7.825, 14.40}}), from, to));
  EXPECT_FALSE(mr::straight_between(line({{7.825, 12.95}, {7.825, 14.60}}), from, to));
  EXPECT_FALSE(mr::straight_between(line({{7.825, 12.95}, {7.825, 14.60}, {7.825, 14.40}}), from, to));
  // it moves, and reaches `to`
  EXPECT_FALSE(mr::straight_between({from, from}, from, to));
  EXPECT_FALSE(mr::straight_between(line({{7.825, 12.95}, {7.825, 13.90}}), from, to));
}

TEST(Approach, StraightUpTo)
{
  // a leg to a goal beside the axis behind the passage is straight up to the passage's far side
  const mr::Pose2 from{7.825, 12.95, kHalfPi}, far{7.825, 13.90, kHalfPi};
  EXPECT_TRUE(mr::straight_up_to(line({{7.825, 12.95}, {7.825, 13.95}, {7.4, 14.4}}), from, far));
  EXPECT_TRUE(mr::straight_up_to(line({{7.825, 12.95}, {7.825, 13.90}, {7.4, 13.90}}), from, far));
  EXPECT_FALSE(mr::straight_up_to(line({{7.825, 12.95}, {7.825, 13.85}, {7.6, 14.1}}), from, far));  // turns before it
  // a chord 0.063 rad off, 2.8 cm beside the axis at the far side and 6 cm where it ends
  EXPECT_TRUE(mr::straight_up_to(line({{7.825, 12.95}, {7.825, 13.45}, {7.885, 14.40}}), from, far));
  EXPECT_FALSE(mr::straight_up_to(line({{7.825, 12.95}, {7.91, 13.95}, {7.91, 14.40}}), from, far));  // 8 cm beside
  EXPECT_TRUE(mr::straight_up_to(line({{7.825, 12.95}, {7.825, 13.80}}), from, far));  // a goal before the far side
  EXPECT_FALSE(mr::straight_up_to(line({{7.825, 12.95}, {7.5, 13.80}}), from, far));
  EXPECT_FALSE(mr::straight_up_to(line({{7.825, 12.0}, {7.825, 14.40}}), from, far));  // does not start at `from`
  EXPECT_FALSE(mr::straight_up_to(line({{7.825, 12.95}, {7.825, 12.5}, {7.825, 14.40}}), from, far));  // backs up
  EXPECT_FALSE(mr::straight_up_to({from}, from, far));
  // poses that never move along the line
  EXPECT_FALSE(mr::straight_up_to({from, from}, from, far));
  EXPECT_FALSE(mr::straight_up_to({from, {from.x, from.y, from.yaw + 1.0}}, from, far));
  EXPECT_FALSE(mr::straight_up_to({from, far}, from, from));
}

TEST(Approach, OnAxisAndLength)
{
  const auto p = northwards();
  EXPECT_TRUE(mr::on_axis({7.825, 13.2, kHalfPi}, p));
  EXPECT_TRUE(mr::on_axis({7.865, 12.0, kHalfPi + 0.08}, p));
  EXPECT_FALSE(mr::on_axis({7.885, 13.2, kHalfPi}, p));
  EXPECT_FALSE(mr::on_axis({7.825, 13.2, kHalfPi - 0.1}, p));
  EXPECT_FALSE(mr::on_axis({7.825, 13.2, -kHalfPi}, p));
  EXPECT_NEAR(mr::length_m(line({{0.0, 0.0}, {3.0, 4.0}, {3.0, 5.0}})), 6.0, 1e-12);
  EXPECT_EQ(mr::length_m({}), 0.0);
}

TEST(Approach, ValidateRejects)
{
  const auto with = [](auto change) {
    mr::ApproachSettings s;
    s.given_passages = {kR4};
    change(s);
    return s;
  };
  EXPECT_NO_THROW(mr::validate(with([](auto &) {})));
  EXPECT_NO_THROW(mr::validate(with([](auto & s) { s.run_in_steps_m.clear(); })));
  EXPECT_NO_THROW(mr::validate(with([](auto & s) { s.run_out_steps_m.clear(); })));
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const std::vector<mr::ApproachSettings> bad{
    with([](auto & s) { s.run_in_m = -1.0; }),
    with([](auto & s) { s.run_in_m = 0.0; }),
    with([nan](auto & s) { s.run_in_m = nan; }),
    with([](auto & s) { s.run_out_m = 0.0; }),
    with([](auto & s) { s.narrow_width_m = 0.0; }),
    with([](auto & s) { s.detour_m = -0.1; }),
    with([](auto & s) { s.run_in_steps_m = {0.45, 0.55}; }),
    with([](auto & s) { s.run_in_steps_m = {0.65}; }),
    with([](auto & s) { s.run_in_steps_m = {0.5, 0.5}; }),
    with([](auto & s) { s.run_in_steps_m = {0.5, 0.0}; }),
    with([](auto & s) { s.run_out_steps_m = {0.5}; }),
    with([](auto & s) { s.run_out_steps_m = {0.1, 0.2}; }),
    with([](auto & s) { s.run_out_steps_m = {-0.1}; }),
    with([nan](auto & s) { s.run_out_steps_m = {nan}; }),
    with([](auto & s) { s.max_passages = 0; }),
    with([](auto & s) { s.leg_iterations = -1; }),
    with([](auto & s) { s.given_passages[0].b = s.given_passages[0].a; }),
    with([](auto & s) { s.given_passages[0].width_m = 0.0; }),
    with([nan](auto & s) { s.given_passages[0].a.x = nan; }),
  };
  for (std::size_t i = 0; i < bad.size(); ++i) EXPECT_THROW(mr::validate(bad[i]), std::invalid_argument) << i;
  // the message names what is wrong
  const auto message = [](const mr::ApproachSettings & s) {
    try {
      mr::validate(s);
    } catch (const std::invalid_argument & error) {
      return std::string(error.what());
    }
    return std::string();
  };
  const std::vector<std::pair<mr::ApproachSettings, std::string>> named{
    {with([](auto & s) { s.narrow_width_m = 0.0; }), "narrow_width_m"}, {with([](auto & s) { s.run_in_m = -1.0; }), "run_in_m"},
    {with([](auto & s) { s.run_out_m = 0.0; }), "run_out_m"},           {with([](auto & s) { s.detour_m = -1.0; }), "detour_m"},
    {with([](auto & s) { s.max_passages = 0; }), "max_passages"},       {with([](auto & s) { s.leg_iterations = -1; }), "leg_iterations"},
    {with([](auto & s) { s.run_in_steps_m = {9.0}; }), "run_in_steps_m"},
    {with([](auto & s) { s.run_out_steps_m = {9.0}; }), "run_out_steps_m"},
    {with([](auto & s) { s.given_passages[0].width_m = 0.0; }), "given_passages"}};
  for (const auto & [s, key] : named) EXPECT_NE(message(s).find(key), std::string::npos) << key << ": " << message(s);
  // the exit pose steps no nearer than 0.25 m by default: from the far side itself the base would turn in the passage
  EXPECT_EQ(mr::ApproachSettings{}.run_out_steps_m, std::vector<double>{0.25});
}

namespace
{
// Two doors on two axes: kR4 northwards, then an eastward one far enough on.
const mr::GivenPassage kEast{{10.0, 16.0}, {10.3, 16.0}, 1.05};
const mr::Pose2 kStart{5.0, 12.6, 0.0}, kGoalNorth{7.825, 15.2, kHalfPi}, kGoalEast{12.0, 16.0, 0.0};

mr::ApproachSettings settings()
{
  mr::ApproachSettings s;
  s.enabled = true;
  s.run_out_steps_m = {0.25, 0.0};
  s.given_passages = {kR4, kEast};
  return s;
}
mr::Passage eastwards() { return mr::crossed_passages(line({{9.0, 16.0}, {11.0, 16.0}}), {kEast}).at(0); }

mr::ApproachPlan one(const mr::Pose2 & start = kStart, const mr::Pose2 & goal = kGoalNorth,
                     const mr::ApproachSettings & s = settings())
{
  return mr::ApproachPlan(s, headings(), start, goal, {northwards()});
}
mr::ApproachPlan two(const mr::ApproachSettings & s = settings())
{
  return mr::ApproachPlan(s, headings(), kStart, kGoalEast, {northwards(), eastwards()});
}

mr::LegResult leg(std::vector<mr::Pose2> poses, bool smoothed = true) { return {true, "", std::move(poses), smoothed, false}; }
mr::LegResult not_found() { return {false, "leg failed: no_valid_path", {}, false, false}; }
mr::LegResult start_blocked() { return {false, "leg failed: start_occupied", {}, false, true}; }

// A good leg between nodes k and k + 1: from pose to pose.
mr::LegResult good(const mr::ApproachPlan & plan, std::size_t k)
{
  return leg({plan.nodes().at(k).pose, plan.nodes().at(k + 1).pose});
}
// The same with poses put in at `at`.
mr::LegResult with(const mr::LegResult & from, std::size_t at, const std::vector<mr::Pose2> & more)
{
  auto l = from;
  l.poses.insert(l.poses.begin() + static_cast<std::ptrdiff_t>(at), more.begin(), more.end());
  return l;
}
mr::LegResult turned_at_start(mr::LegResult l)
{
  auto p = l.poses.front();
  p.yaw += 0.4;
  return with(l, 1, {p});
}
mr::LegResult turned_at_end(mr::LegResult l)
{
  auto p = l.poses.back();
  p.yaw += 0.4;
  return with(l, l.poses.size() - 1, {p});
}
// Turned in place `at` metres along a leg of two poses.
mr::LegResult turned_at(const mr::LegResult & l, double at)
{
  const auto & a = l.poses.front(), & b = l.poses.back();
  const double t = at / std::hypot(b.x - a.x, b.y - a.y);
  const mr::Pose2 m{a.x + t * (b.x - a.x), a.y + t * (b.y - a.y), a.yaw};
  return with(l, 1, {m, {m.x, m.y, m.yaw + 0.4}});
}
mr::LegResult ending_beside(mr::LegResult l)
{
  l.poses.back().x += 0.02;
  return l;
}
mr::LegResult starting_beside(mr::LegResult l)
{
  l.poses.front().x += 0.02;
  return l;
}
// A bend of 0.2 m to the side in the middle of the leg.
mr::LegResult crooked(mr::LegResult l)
{
  const auto & a = l.poses.front(), & b = l.poses.back();
  const double d = std::hypot(b.x - a.x, b.y - a.y);
  return with(l, 1, {{0.5 * (a.x + b.x) - 0.2 * (b.y - a.y) / d, 0.5 * (a.y + b.y) + 0.2 * (b.x - a.x) / d, 0.0}});
}

constexpr double kNone = -1.0;  // no exit pose
void expect_outcome(const mr::ApproachPlan & plan, std::size_t i, bool applied, double run_out, double run_in,
                    const std::string & reason)
{
  const auto o = plan.outcomes().at(i);
  EXPECT_EQ(o.applied, applied);
  EXPECT_EQ(o.exit_pose, run_out != kNone);
  EXPECT_EQ(o.run_out_m, run_out != kNone ? run_out : 0.0);
  EXPECT_EQ(o.run_in_m, run_in);
  EXPECT_EQ(o.reason, reason);
}
// The leg is refused and costs this much at passage i.
void expect_costs(mr::ApproachPlan plan, std::size_t k, const mr::LegResult & l, std::size_t i, bool applied, double run_out,
                  double run_in, const std::string & reason)
{
  SCOPED_TRACE("leg " + std::to_string(k) + ", " + reason);
  const auto before = plan.outcomes();
  EXPECT_FALSE(plan.accept(k, l));
  expect_outcome(plan, i, applied, run_out, run_in, reason);
  for (std::size_t other = 0; other < before.size(); ++other)  // and nothing at the others
    if (other != i) expect_outcome(plan, other, before[other].applied, before[other].exit_pose ? before[other].run_out_m : kNone,
                                   before[other].run_in_m, before[other].reason);
}
}  // namespace

TEST(ApproachPlan, ThePosesInRouteOrder)
{
  const auto plan = two();
  const auto n = plan.nodes();
  ASSERT_EQ(n.size(), 6u);
  const std::vector<mr::NodeKind> kinds{mr::NodeKind::Start, mr::NodeKind::Approach, mr::NodeKind::Exit,
                                        mr::NodeKind::Approach, mr::NodeKind::Exit, mr::NodeKind::Goal};
  for (std::size_t i = 0; i < n.size(); ++i) EXPECT_EQ(n[i].kind, kinds[i]) << i;
  expect_pose(n[0].pose, kStart.x, kStart.y, kStart.yaw);
  expect_pose(n[1].pose, 7.825, 12.95, kHalfPi);
  expect_pose(n[2].pose, 7.825, 14.40, kHalfPi);
  expect_pose(n[3].pose, 9.35, 16.0, 0.0);
  expect_pose(n[4].pose, 10.8, 16.0, 0.0);
  expect_pose(n[5].pose, kGoalEast.x, kGoalEast.y, kGoalEast.yaw);
  EXPECT_EQ(n[1].passage, 0u);
  EXPECT_EQ(n[4].passage, 1u);
  EXPECT_EQ(plan.applied(), 2u);
  expect_outcome(plan, 0, true, 0.5, 0.65, "");
  expect_outcome(plan, 1, true, 0.5, 0.65, "");
  // the sweeps: between the pose and the far side, along the axis
  const auto in = plan.sweep(n[1]), out = plan.sweep(n[2]);
  ASSERT_EQ(in.size(), 2u);
  expect_pose(in[0], 7.825, 12.95, kHalfPi);
  expect_pose(in[1], 7.825, 13.90, kHalfPi);
  expect_pose(out[0], 7.825, 13.90, kHalfPi);
  expect_pose(out[1], 7.825, 14.40, kHalfPi);
}

TEST(ApproachPlan, ThePosesThatCannotBe)
{
  // a goal less than 0.1 m past the exit pose: the exit pose nearer, then none (far side 13.90; 0.5, 0.25 and 0 m past
  // it)
  const auto goal_at = [](double y) { return one(kStart, {7.825, y, kHalfPi}); };
  expect_outcome(goal_at(14.51), 0, true, 0.5, 0.65, "");
  expect_outcome(goal_at(14.49), 0, true, 0.25, 0.65, "the goal is too near");
  expect_outcome(goal_at(14.26), 0, true, 0.25, 0.65, "the goal is too near");
  expect_outcome(goal_at(14.24), 0, true, 0.0, 0.65, "the goal is too near");
  expect_outcome(goal_at(14.01), 0, true, 0.0, 0.65, "the goal is too near");
  expect_outcome(goal_at(13.99), 0, true, kNone, 0.65, "the goal is too near");
  expect_outcome(one(kStart, {3.0, 14.2, kHalfPi}), 0, true, 0.0, 0.65, "the goal is too near");
  const mr::ApproachPlan near_second(settings(), headings(), kStart, {10.8, 16.0, 0.0}, {northwards(), eastwards()});
  expect_outcome(near_second, 0, true, 0.5, 0.65, "");
  expect_outcome(near_second, 1, true, 0.25, 0.65, "the goal is too near");
  // a start inside the run-in: beside the axis, along it, beside the passage, before the run-in, past the far side
  expect_outcome(one({7.5, 13.2, kHalfPi}), 0, false, kNone, 0.0, "start inside the run-in");
  expect_outcome(one({7.825, 13.2, kHalfPi - 0.2}), 0, false, kNone, 0.0, "start inside the run-in");
  expect_outcome(one({7.825, 13.2, kHalfPi}), 0, true, 0.5, 0.0, "start inside the run-in");
  expect_outcome(one({7.825, 13.7, kHalfPi}), 0, true, 0.5, 0.0, "start inside the run-in");
  expect_outcome(one({7.2, 13.2, kHalfPi}), 0, true, 0.5, 0.65, "");
  expect_outcome(one({7.825, 12.94, kHalfPi}), 0, true, 0.5, 0.65, "");
  expect_outcome(one({7.825, 13.2, kHalfPi}, {7.825, 14.2, kHalfPi}), 0, true, 0.0, 0.0, "start inside the run-in");
  expect_outcome(one({7.825, 13.2, kHalfPi}, {7.825, 13.95, kHalfPi}), 0, false, kNone, 0.0, "start inside the run-in");
  EXPECT_EQ(one({7.825, 13.2, kHalfPi}).nodes().size(), 3u);  // the exit pose alone
  EXPECT_EQ(one({7.5, 13.2, kHalfPi}).applied(), 0u);
  EXPECT_EQ(one({7.5, 13.2, kHalfPi}).nodes().size(), 2u);
  EXPECT_TRUE(mr::inside_run_in({7.825, 13.89, kHalfPi}, northwards(), 0.65));
  EXPECT_FALSE(mr::inside_run_in({7.825, 13.91, kHalfPi}, northwards(), 0.65));  // past the far side
  // a next passage nearer than run-out plus run-in plus 0.1 m (1.25 m): the exit pose nearer, then none
  for (const auto & [gap, run_out] : std::vector<std::pair<double, double>>{{1.26, 0.5}, {1.24, 0.25}, {1.01, 0.25}, {0.99, 0.0},
                                                                            {0.76, 0.0}, {0.74, kNone}}) {
    SCOPED_TRACE(gap);
    const mr::Passage next{{7.825, 13.90 + gap}, {7.825, 14.2 + gap}, kHalfPi, 1.05};
    const mr::ApproachPlan plan(settings(), headings(), kStart, {7.825, 18.0, kHalfPi}, {northwards(), next});
    expect_outcome(plan, 0, true, run_out, 0.65, run_out == 0.5 ? "" : "the next passage is too near");
    expect_outcome(plan, 1, true, 0.5, 0.65, "");
  }
  // too many
  auto s = settings();
  s.max_passages = 1;
  for (std::size_t i : {0u, 1u}) expect_outcome(two(s), i, false, kNone, 0.0, "more than max_passages");
  EXPECT_EQ(two(s).applied(), 0u);
  EXPECT_EQ(mr::ApproachPlan(settings(), headings(), kStart, kGoalNorth, {}).applied(), 0u);
}

TEST(ApproachPlan, BlockedPosesNarrowTheChoice)
{
  auto plan = two();
  plan.blocked(plan.nodes()[1]);
  expect_outcome(plan, 0, true, 0.5, 0.55, "pose blocked");
  expect_pose(plan.nodes()[1].pose, 7.825, 13.05, kHalfPi);
  plan.blocked(plan.nodes()[2]);
  expect_outcome(plan, 0, true, 0.25, 0.55, "pose blocked");
  expect_pose(plan.nodes()[2].pose, 7.825, 14.15, kHalfPi);
  plan.blocked(plan.nodes()[2]);
  expect_outcome(plan, 0, true, 0.0, 0.55, "pose blocked");
  plan.blocked(plan.nodes()[2]);
  expect_outcome(plan, 0, true, kNone, 0.55, "pose blocked");
  plan.blocked(plan.nodes()[1]);
  expect_outcome(plan, 0, true, kNone, 0.45, "pose blocked");  // the exit pose stays dropped
  plan.blocked(plan.nodes()[1]);
  expect_outcome(plan, 0, false, kNone, 0.0, "pose blocked");
  expect_outcome(plan, 1, true, 0.5, 0.65, "");
  EXPECT_EQ(plan.applied(), 1u);
  EXPECT_EQ(plan.nodes().size(), 4u);
  auto alone = one({7.825, 13.2, kHalfPi});
  alone.blocked(alone.nodes()[1]);
  expect_outcome(alone, 0, true, 0.25, 0.0, "pose blocked");
  alone.blocked(alone.nodes()[1]);
  alone.blocked(alone.nodes()[1]);
  expect_outcome(alone, 0, false, kNone, 0.0, "pose blocked");
}

TEST(ApproachPlan, AcceptsGoodLegs)
{
  auto plan = two();
  for (std::size_t k = 0; k < 5; ++k) EXPECT_TRUE(plan.accept(k, good(plan, k))) << k;
  EXPECT_TRUE(plan.accept(0, turned_at_start(good(plan, 0))));   // the route's own start
  EXPECT_TRUE(plan.accept(4, turned_at_end(good(plan, 4))));     // and goal
  EXPECT_TRUE(plan.accept(4, ending_beside(good(plan, 4))));     // within the goal tolerance
  EXPECT_TRUE(plan.accept(0, starting_beside(good(plan, 0))));   // the start's own rounding
  EXPECT_TRUE(plan.accept(0, crooked(good(plan, 0))));           // straight only through a passage
  EXPECT_TRUE(plan.accept(2, crooked(good(plan, 2))));
  EXPECT_TRUE(plan.accept(4, crooked(good(plan, 4))));
  // a turn in place more than 1 m of route from the poses (legs of 2.85, 2.21 and 1.2 m)
  EXPECT_TRUE(plan.accept(0, turned_at(good(plan, 0), 1.8)));
  EXPECT_TRUE(plan.accept(2, turned_at(good(plan, 2), 1.1)));
  EXPECT_TRUE(plan.accept(4, turned_at(good(plan, 4), 1.05)));
  EXPECT_TRUE(plan.accept(0, turned_at(good(plan, 0), 0.5)));  // near the route's start is near no pose
  // a first and a last leg shorter than 1 m, turning at the route's start and goal
  auto close = one({7.825, 12.4, kHalfPi}, {7.825, 14.9, kHalfPi});
  EXPECT_TRUE(close.accept(0, turned_at_start(good(close, 0))));
  EXPECT_TRUE(close.accept(2, turned_at_end(good(close, 2))));
  for (std::size_t i : {0u, 1u}) expect_outcome(plan, i, true, 0.5, 0.65, "");
}

TEST(ApproachPlan, WhatAFailureCosts)
{
  const auto p = two();  // start, approach 0, exit 0, approach 1, exit 1, goal
  const std::string lost = "leg failed: no_valid_path", turn = "leg turns in place", beside = "leg ends beside its pose",
                    meet = "the legs do not meet", bent = "leg not straight through the passage";
  // a leg to an approach pose: that passage's next run-in
  expect_costs(p, 0, not_found(), 0, true, 0.5, 0.55, lost);
  expect_costs(p, 0, ending_beside(good(p, 0)), 0, true, 0.5, 0.55, beside);
  expect_costs(p, 0, turned_at(good(p, 0), 1.9), 0, true, 0.5, 0.55, turn);
  expect_costs(p, 0, turned_at_end(good(p, 0)), 0, true, 0.5, 0.55, turn);
  expect_costs(p, 2, not_found(), 1, true, 0.5, 0.55, lost);
  expect_costs(p, 2, ending_beside(good(p, 2)), 1, true, 0.5, 0.55, beside);
  expect_costs(p, 2, turned_at(good(p, 2), 1.3), 1, true, 0.5, 0.55, turn);
  expect_costs(p, 2, turned_at_end(good(p, 2)), 1, true, 0.5, 0.55, turn);
  // what is wrong where the leg starts: the pose it starts from
  auto other_heading = good(p, 2);
  other_heading.poses.front().yaw += 0.4;
  expect_costs(p, 2, other_heading, 0, true, 0.25, 0.65, meet);
  expect_costs(p, 2, starting_beside(good(p, 2)), 0, true, 0.25, 0.65, meet);
  expect_costs(p, 2, start_blocked(), 0, true, 0.25, 0.65, "leg failed: start_occupied");
  expect_costs(p, 2, turned_at_start(good(p, 2)), 0, true, 0.25, 0.65, turn);
  expect_costs(p, 2, turned_at(good(p, 2), 0.9), 0, true, 0.25, 0.65, turn);
  expect_costs(p, 4, turned_at_start(good(p, 4)), 1, true, 0.25, 0.65, turn);
  expect_costs(p, 4, turned_at(good(p, 4), 0.9), 1, true, 0.25, 0.65, turn);
  expect_costs(p, 0, start_blocked(), 0, true, 0.5, 0.55, "leg failed: start_occupied");  // the route's start is nobody's
  // a leg to an exit pose: that exit pose nearer
  expect_costs(p, 1, not_found(), 0, true, 0.25, 0.65, lost);
  expect_costs(p, 1, ending_beside(good(p, 1)), 0, true, 0.25, 0.65, beside);
  expect_costs(p, 1, starting_beside(good(p, 1)), 0, true, 0.25, 0.65, meet);
  expect_costs(p, 1, turned_at_start(good(p, 1)), 0, true, 0.25, 0.65, turn);
  expect_costs(p, 1, turned_at(good(p, 1), 0.7), 0, true, 0.25, 0.65, turn);
  expect_costs(p, 1, turned_at_end(good(p, 1)), 0, true, 0.25, 0.65, turn);
  expect_costs(p, 1, crooked(good(p, 1)), 0, true, 0.25, 0.65, bent);
  expect_costs(p, 3, crooked(good(p, 3)), 1, true, 0.25, 0.65, bent);
  // the leg to the goal from an exit pose: that exit pose nearer
  expect_costs(p, 4, not_found(), 1, true, 0.25, 0.65, lost);
  expect_costs(p, 4, starting_beside(good(p, 4)), 1, true, 0.25, 0.65, meet);
  // and at the last run-out: none
  auto last = two();
  for (int n = 0; n < 2; ++n) last.blocked(last.nodes()[2]);
  expect_outcome(last, 0, true, 0.0, 0.65, "pose blocked");
  expect_costs(last, 1, not_found(), 0, true, kNone, 0.65, lost);

  // without the first exit pose: approach 0 to approach 1 (a leg that turns east behind the door)
  auto without = settings();
  without.run_out_steps_m.clear();
  auto q = two(without);
  q.blocked(q.nodes()[2]);
  ASSERT_EQ(q.nodes().size(), 5u);
  const auto through = leg({{7.825, 12.95, kHalfPi}, {7.825, 14.0, kHalfPi}, {8.5, 16.0, 0.0}, {9.35, 16.0, 0.0}});
  EXPECT_TRUE(q.accept(1, through));
  expect_costs(q, 1, not_found(), 1, true, 0.5, 0.55, lost);
  expect_costs(q, 1, start_blocked(), 0, false, kNone, 0.0, "leg failed: start_occupied");
  expect_costs(q, 1, ending_beside(through), 1, true, 0.5, 0.55, beside);
  expect_costs(q, 1, turned_at_end(through), 1, true, 0.5, 0.55, turn);
  expect_costs(q, 1, turned_at_start(through), 0, false, kNone, 0.0, turn);
  expect_costs(q, 1, leg({{7.825, 12.95, kHalfPi}, {7.825, 13.4, kHalfPi}, {8.5, 16.0, 0.0}, {9.35, 16.0, 0.0}}), 0, false, kNone,
               0.0, bent);  // bends in the door

  // the leg to the goal from an approach pose: the passage
  auto r = one(kStart, {7.4, 14.3, kHalfPi}, without);
  ASSERT_EQ(r.nodes().size(), 3u);
  const auto to_goal = leg({{7.825, 12.95, kHalfPi}, {7.825, 13.95, kHalfPi}, {7.4, 14.3, kHalfPi}});
  EXPECT_TRUE(r.accept(1, to_goal));
  EXPECT_TRUE(r.accept(1, turned_at_end(to_goal)));
  expect_costs(r, 1, not_found(), 0, false, kNone, 0.0, lost);
  expect_costs(r, 1, starting_beside(to_goal), 0, false, kNone, 0.0, meet);
  expect_costs(r, 1, turned_at_start(to_goal), 0, false, kNone, 0.0, turn);
  expect_costs(r, 1, with(to_goal, 1, {{7.825, 13.92, kHalfPi}, {7.825, 13.92, kHalfPi + 0.4}}), 0, false, kNone, 0.0, turn);
  EXPECT_TRUE(r.accept(1, with(to_goal, 2, {{7.825, 13.96, kHalfPi}, {7.825, 13.96, kHalfPi + 0.4}})));  // 1.01 m on
  expect_costs(r, 1, leg({{7.825, 12.95, kHalfPi}, {7.825, 13.6, kHalfPi}, {7.4, 14.3, kHalfPi}}), 0, false, kNone, 0.0, bent);

  // an exit pose alone: straight from the start, or the passage
  auto s = one({7.825, 13.2, kHalfPi}, kGoalNorth, without);
  ASSERT_EQ(s.nodes().size(), 3u);
  EXPECT_TRUE(s.accept(0, good(s, 0)));
  EXPECT_TRUE(s.accept(0, turned_at_start(good(s, 0))));
  expect_costs(s, 0, crooked(good(s, 0)), 0, false, kNone, 0.0, bent);
  expect_costs(s, 0, not_found(), 0, false, kNone, 0.0, lost);
  expect_costs(s, 1, turned_at_start(good(s, 1)), 0, false, kNone, 0.0, turn);
}

TEST(ApproachPlan, TheAttemptsAreBounded)
{
  // the worst leg at every place ends with every passage dropped, after at most one failure per run-in, one for the
  // run-out and one more, per passage
  for (std::size_t place = 0; place < 5; ++place) {
    auto plan = two();
    int failures = 0;
    while (plan.applied() > 0 && failures < 100) {
      plan.accept(std::min(place, plan.nodes().size() - 2), not_found());
      ++failures;
    }
    EXPECT_EQ(plan.applied(), 0u);
    EXPECT_LE(failures, 2 * 7) << place;
  }
}

TEST(ApproachPlan, Join)
{
  auto plan = two();
  const std::vector<mr::LegResult> legs{good(plan, 0), good(plan, 1), good(plan, 2), good(plan, 3), good(plan, 4)};
  double length = 0.0;
  for (const auto & l : legs) length += mr::length_m(l.poses);
  const auto joined = plan.join(legs, length, 0, 1000);
  ASSERT_TRUE(joined);
  ASSERT_EQ(joined->poses.size(), 6u);  // each joint once
  for (std::size_t i = 0; i < 6; ++i) expect_pose(joined->poses[i], plan.nodes()[i].pose.x, plan.nodes()[i].pose.y,
                                                   plan.nodes()[i].pose.yaw);
  EXPECT_TRUE(joined->smoothed);
  EXPECT_EQ(plan.applied(), 2u);
  auto one_raw = legs;
  one_raw[3].smoothed = false;
  EXPECT_FALSE(two().join(one_raw, length, 0, 1000)->smoothed);
  // the detour: 1.0 m per passage applied
  EXPECT_TRUE(two().join(legs, length - 1.99, 0, 1000));
  auto far = two();
  EXPECT_FALSE(far.join(legs, length - 2.01, 0, 1000));
  EXPECT_EQ(far.applied(), 0u);
  for (std::size_t i : {0u, 1u}) expect_outcome(far, i, false, kNone, 0.0, "detour");
  // the pose limit
  EXPECT_TRUE(two().join(legs, length, 0, 6));
  auto long_route = two();
  EXPECT_FALSE(long_route.join(legs, length, 0, 5));
  expect_outcome(long_route, 0, false, kNone, 0.0, "the route exceeds the pose limit");
  // no more turns in place inside the route than the first pass makes; those at its ends do not count
  auto turning = legs;
  turning[0] = turned_at(turned_at_start(legs[0]), 0.63);
  turning[4] = turned_at_end(turned_at(legs[4], 1.1));
  EXPECT_TRUE(two().join(turning, length, 2, 1000));
  auto more_turns = two();
  EXPECT_FALSE(more_turns.join(turning, length, 1, 1000));
  for (std::size_t i : {0u, 1u})
    expect_outcome(more_turns, i, false, kNone, 0.0, "more turns in place than the first pass");
  EXPECT_FALSE(two().join(turning, length, 0, 1000));
  EXPECT_TRUE(two().join({turned_at_start(legs[0]), legs[1], legs[2], legs[3], turned_at_end(legs[4])}, length, 0, 1000));
  // a passage dropped before keeps its own reason
  auto partly = two();
  for (int n = 0; n < 3; ++n) partly.blocked(partly.nodes()[1]);
  ASSERT_EQ(partly.applied(), 1u);
  EXPECT_FALSE(partly.join(legs, 0.0, 0, 1000));
  expect_outcome(partly, 0, false, kNone, 0.0, "pose blocked");
  expect_outcome(partly, 1, false, kNone, 0.0, "detour");
  // not the same passages: one missed, one in the other direction
  auto missed = legs;
  missed[1] = leg({plan.nodes()[1].pose, {9.0, 13.0, 0.0}, {9.0, 14.4, kHalfPi}, plan.nodes()[2].pose});
  auto other = two();
  EXPECT_FALSE(other.join(missed, 100.0, 0, 1000));
  for (std::size_t i : {0u, 1u}) expect_outcome(other, i, false, kNone, 0.0, "another passage");
}

TEST(ApproachPlan, TheSamePassageTwice)
{
  // in through the door and out again: two crossings, each with its own poses
  const auto crossed = mr::crossed_passages(line({{7.825, 13.0}, {7.825, 15.0}, {8.2, 15.0}, {8.2, 13.0}}), {kR4});
  ASSERT_EQ(crossed.size(), 2u);
  const mr::ApproachPlan plan(settings(), headings(), kStart, {5.0, 12.6, 0.0}, crossed);
  const auto n = plan.nodes();
  ASSERT_EQ(n.size(), 5u);  // the crossings meet inside: no exit pose after the first
  expect_pose(n[1].pose, 7.825, 12.95, kHalfPi);
  expect_pose(n[2].pose, 7.825, 14.55, -kHalfPi);
  expect_pose(n[3].pose, 7.825, 13.10, -kHalfPi);
  EXPECT_EQ(n[1].passage, 0u);
  EXPECT_EQ(n[2].passage, 1u);
  auto changed = plan;
  changed.blocked(n[2]);
  expect_outcome(changed, 0, true, kNone, 0.65, "the next passage is too near");
  expect_outcome(changed, 1, true, 0.5, 0.55, "pose blocked");
}

TEST(Approach, TurnPlaces)
{
  const std::vector<mr::Pose2> route{{0, 0, 0}, {0, 0, 0.4}, {1, 0, 0.4}, {1, 0, 0.8}, {1, 0, 1.2}, {1.5, 0, 1.2}, {1.5, 0, 1.6}};
  const auto all = mr::turn_places(route, false, false);
  ASSERT_EQ(all.size(), 3u);  // one per place, not per pose
  EXPECT_NEAR(all[0], 0.0, 1e-12);
  EXPECT_NEAR(all[1], 1.0, 1e-12);
  EXPECT_NEAR(all[2], 1.5, 1e-12);
  EXPECT_EQ(mr::turn_places(route, true, true), (std::vector<double>{1.0}));
  EXPECT_TRUE(mr::turn_places({}, false, false).empty());
}
