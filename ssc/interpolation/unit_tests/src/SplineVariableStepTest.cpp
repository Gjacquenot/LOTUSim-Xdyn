#include "ssc/interpolation/unit_tests/inc/SplineVariableStepTest.hpp"

#include <array>

#include "ssc/interpolation/IndexFinder.hpp"
#include "ssc/interpolation/SplineVariableStep.hpp"

constexpr double EPS = 1E-10;

using namespace ssc::interpolation;

SplineVariableStepTest::SplineVariableStepTest()
    : a(ssc::random_data_generator::DataGenerator(7777777))
{
}

TEST_F(SplineVariableStepTest, example)
{
    std::vector<double> x, y;
    x.push_back(1);
    x.push_back(0);
    x.push_back(20);
    x.push_back(2);
    y.push_back(1);
    y.push_back(4);
    y.push_back(9);
    y.push_back(45);
    SplineVariableStep S(x, y);
    ASSERT_NEAR(1, S.f(1), EPS);
    ASSERT_NEAR(4, S.f(0), EPS);
    ASSERT_NEAR(9, S.f(20), EPS);
    ASSERT_NEAR(45, S.f(2), EPS);
}

TEST_F(SplineVariableStepTest, should_throw_if_vectors_are_not_the_same_length)
{
    for (size_t i = 0; i < 100; ++i) {
        const size_t n1 = a.random<size_t>().between(1, 1000);
        const size_t n2 = a.random<size_t>().between(1, 1000).but_not(n1);
        const std::vector<double> v1 = a.random_vector_of<double>().of_size(n1);
        const std::vector<double> v2 = a.random_vector_of<double>().of_size(n2);
        ASSERT_THROW(SplineVariableStep(v1, v2), SplineVariableStepException);
    }
}

TEST_F(SplineVariableStepTest, should_throw_if_any_vector_is_empty)
{
    for (size_t i = 0; i < 1000; ++i) {
        const std::vector<double> v = a.random_vector_of<double>();
        const std::vector<double> empty = std::vector<double>();
        ASSERT_THROW(SplineVariableStep(empty, v), SplineVariableStepException);
        ASSERT_THROW(SplineVariableStep(v, empty), SplineVariableStepException);
        ASSERT_THROW(SplineVariableStep(empty, empty), SplineVariableStepException);
    }
}

TEST_F(SplineVariableStepTest, should_throw_if_the_same_point_is_defined_twice)
{
    for (size_t n = 2; n < 100; ++n) {
        std::vector<double> v = a.random_vector_of<double>().of_size(n);
        const std::vector<double> y = a.random_vector_of<double>().of_size(n);
        const size_t i = a.random<size_t>().between(1, n - 1);
        v[i] = v[i - 1];
        ASSERT_THROW(SplineVariableStep(v, y), IndexFinderException);
    }
}

TEST_F(SplineVariableStepTest, should_throw_if_requesting_a_point_outside_bounds)
{
    std::cout.precision(20);
    for (size_t i = 0; i < 100; ++i) {
        const double a_ = a.random<double>();
        const double b_ = a.random<double>().greater_than(a_);
        const size_t n = a.random<size_t>().between(2, 1000);
        std::vector<double> v1 = a.random_vector_of<double>().between(a_, b_).of_size(n);
        v1.front() = a_;
        v1.back() = b_;
        const std::vector<double> v2 = a.random_vector_of<double>().of_size(n);
        SplineVariableStep S(v1, v2);
        const double x_inside = a.random<double>().between(a_, b_);
        const double x_outside = a.random<double>().outside(a_, b_);
        ASSERT_THROW(S.f(x_outside), IndexFinderException);
        S.f(x_inside);
        ASSERT_NO_THROW(S.f(x_inside));
    }
}

TEST_F(SplineVariableStepTest, derivative_should_be_computed_properly)
{
    std::vector<double> x, y;
    x.push_back(1);
    x.push_back(3);
    x.push_back(5);
    x.push_back(7);
    x.push_back(11);
    x.push_back(13);
    SplineVariableStep S(x, x);
    for (size_t i = 0; i < 1000; ++i) {
        ASSERT_NEAR(1, S.df(a.random<double>().between(1, 13)), EPS);
        ASSERT_NEAR(0, S.df(a.random<double>().between(1, 13), 2), EPS);
        ASSERT_NEAR(0, S.df(a.random<double>().between(1, 13), 3), EPS);
    }
    y.push_back(2);
    y.push_back(6);
    y.push_back(10);
    y.push_back(14);
    y.push_back(22);
    y.push_back(26);
    SplineVariableStep S2(x, y);
    for (size_t i = 0; i < 1000; ++i) {
        ASSERT_NEAR(2, S2.df(a.random<double>().between(1, 13)), EPS);
        ASSERT_NEAR(0, S2.df(a.random<double>().between(1, 13), 2), EPS);
        ASSERT_NEAR(0, S2.df(a.random<double>().between(1, 13), 3), EPS);
    }
}

TEST_F(SplineVariableStepTest, can_query_outside_bounds_if_needed)
{
    std::vector<double> x, y;
    x.push_back(1);
    x.push_back(0);
    x.push_back(20);
    x.push_back(2);
    y.push_back(1);
    y.push_back(4);
    y.push_back(9);
    y.push_back(45);
    bool allow_queries_outside_bounds;
    SplineVariableStep S(x, y, allow_queries_outside_bounds = true);
    ASSERT_NO_THROW(S.f(-1));
    ASSERT_NO_THROW(S.f(21));
}

namespace {
// Uneven on purpose: equal steps would hide a wrong weighting of neighbouring intervals.
constexpr std::array<double, 7> REF_X = {-2.0, -1.5, 0.25, 0.5, 3.0, 3.1, 7.0};
constexpr std::array<double, 7> REF_Y = {4.0, -1.0, 2.0, 2.5, -3.0, 0.5, 1.0};

struct Reference {
    double x;
    double f;
    double df;
    double d2f;
    double d3f;
};

// Computed with scipy.interpolate.CubicSpline(REF_X, REF_Y, bc_type="not-a-knot"), so that the
// expected values do not come from the code under test.
constexpr std::array<Reference, 7> REF_INSIDE = {
    {{-2.0, 4, -14.666079859390862, 20.498012998644555, -11.002161366486632},
     {-1.75, 0.94539147946803448, -9.8853941524324309, 17.747472657022897, -11.002161366486632},
     {-0.5, -1.1275709342599263, 3.7035081012784392, 3.994770948914482, -11.002161366486746},
     {0.4, 2.4349461038076532, 1.8077289745695486, -19.709809311654116, -103.01972823802363},
     {1.7, -9.9711375755822136, -11.81407346210969, 11.452244028250295, 34.553355136422319},
     {3.05, -1.317089164000536, 35.022502287543098, 53.671331200422507, -54.005490103537468},
     {5.0, 102.27874900293793, 37.003660069022644, -51.639374501468964, -54.005490103534001}}};

constexpr double REF_BELOW_X = -3.0;
constexpr double REF_BELOW_F = 30.748779919794245;

constexpr double REF_EPS = 1E-9;

double cubic(const double x)
{
    return ((2 * x - 3) * x + 0.5) * x - 4;
}

SplineVariableStep reference_spline(const bool allow_queries_outside_bounds = false)
{
    return SplineVariableStep(
        {REF_X.begin(), REF_X.end()},
        {REF_Y.begin(), REF_Y.end()},
        allow_queries_outside_bounds);
}

void expect_to_reproduce_cubic(const std::vector<double>& x)
{
    std::vector<double> y;
    y.reserve(x.size());
    for (const double xi : x)
        y.push_back(cubic(xi));
    SplineVariableStep S(x, y);
    for (size_t k = 0; k <= 100; ++k) {
        const double q = x.front() + (x.back() - x.front()) * double(k) / 101.;
        EXPECT_NEAR(cubic(q), S.f(q), REF_EPS) << "q = " << q;
        EXPECT_NEAR(6 * q * q - 6 * q + 0.5, S.df(q), REF_EPS) << "q = " << q;
        EXPECT_NEAR(12 * q - 6, S.df(q, 2), REF_EPS) << "q = " << q;
        EXPECT_NEAR(12, S.df(q, 3), REF_EPS) << "q = " << q;
    }
}
}  // namespace

TEST_F(SplineVariableStepTest, matches_a_not_a_knot_reference)
{
    SplineVariableStep S = reference_spline();
    for (const auto& r : REF_INSIDE) {
        EXPECT_NEAR(r.f, S.f(r.x), REF_EPS) << "x = " << r.x;
        EXPECT_NEAR(r.f, S.df(r.x, 0), REF_EPS) << "x = " << r.x;
        EXPECT_NEAR(r.df, S.df(r.x), REF_EPS) << "x = " << r.x;
        EXPECT_NEAR(r.d2f, S.df(r.x, 2), REF_EPS) << "x = " << r.x;
        EXPECT_NEAR(r.d3f, S.df(r.x, 3), REF_EPS) << "x = " << r.x;
        EXPECT_DOUBLE_EQ(0, S.df(r.x, 4)) << "x = " << r.x;
    }
}

// The index of the previous query is cached, so the order of the queries must not matter.
TEST_F(SplineVariableStepTest, result_does_not_depend_on_previous_queries)
{
    SplineVariableStep S = reference_spline();
    for (const size_t i : {6u, 0u, 5u, 1u, 4u, 2u, 3u, 3u, 0u, 6u}) {
        EXPECT_NEAR(REF_INSIDE.at(i).f, S.f(REF_INSIDE.at(i).x), REF_EPS) << "i = " << i;
    }
}

TEST_F(SplineVariableStepTest, goes_through_every_node_including_both_bounds)
{
    SplineVariableStep S = reference_spline();
    for (size_t i = 0; i < REF_X.size(); ++i) {
        EXPECT_NEAR(REF_Y[i], S.f(REF_X[i]), REF_EPS) << "i = " << i;
    }
}

TEST_F(SplineVariableStepTest, unsorted_input_gives_the_same_spline)
{
    SplineVariableStep S(
        {0.5, 7.0, -2.0, 3.1, 0.25, 3.0, -1.5},
        {2.5, 1.0, 4.0, 0.5, 2.0, -3.0, -1.0});
    for (const auto& r : REF_INSIDE) {
        EXPECT_NEAR(r.f, S.f(r.x), REF_EPS) << "x = " << r.x;
    }
}

TEST_F(SplineVariableStepTest, is_twice_continuously_differentiable_at_the_nodes)
{
    SplineVariableStep S = reference_spline();
    constexpr double H = 1E-9;
    for (size_t i = 1; i + 1 < REF_X.size(); ++i) {
        const double x = REF_X[i];
        EXPECT_NEAR(S.f(x - H), S.f(x + H), 1E-6) << "i = " << i;
        EXPECT_NEAR(S.df(x - H), S.df(x + H), 1E-5) << "i = " << i;
        EXPECT_NEAR(S.df(x - H, 2), S.df(x + H, 2), 1E-5) << "i = " << i;
    }
}

// Not-a-knot: the third derivative does not jump at the second node, nor at the last but one.
TEST_F(SplineVariableStepTest, third_derivative_is_continuous_next_to_both_bounds)
{
    SplineVariableStep S = reference_spline();
    constexpr double H = 1E-9;
    for (const size_t i : {size_t(1), REF_X.size() - 2}) {
        EXPECT_NEAR(S.df(REF_X[i] - H, 3), S.df(REF_X[i] + H, 3), REF_EPS) << "i = " << i;
    }
}

TEST_F(SplineVariableStepTest, two_points_give_a_straight_line)
{
    SplineVariableStep S({1.0, 5.0}, {2.0, -6.0}, true);
    for (const double q : {0.0, 1.0, 2.5, 4.999}) {
        EXPECT_NEAR(2 - 2 * (q - 1), S.f(q), REF_EPS) << "q = " << q;
        EXPECT_NEAR(-2, S.df(q), REF_EPS) << "q = " << q;
        EXPECT_NEAR(0, S.df(q, 2), REF_EPS) << "q = " << q;
        EXPECT_NEAR(0, S.df(q, 3), REF_EPS) << "q = " << q;
    }
}

TEST_F(SplineVariableStepTest, three_points_give_a_parabola)
{
    const auto p = [](const double x) { return (3 * x - 2) * x + 1; };
    SplineVariableStep S({-1.0, 0.5, 4.0}, {p(-1.0), p(0.5), p(4.0)});
    for (const double q : {-1.0, -0.25, 0.5, 2.0, 3.999}) {
        EXPECT_NEAR(p(q), S.f(q), REF_EPS) << "q = " << q;
        EXPECT_NEAR(6 * q - 2, S.df(q), REF_EPS) << "q = " << q;
        EXPECT_NEAR(6, S.df(q, 2), REF_EPS) << "q = " << q;
        EXPECT_NEAR(0, S.df(q, 3), REF_EPS) << "q = " << q;
    }
}

TEST_F(SplineVariableStepTest, four_or_more_points_of_a_cubic_give_back_that_cubic)
{
    expect_to_reproduce_cubic({-1.0, 0.0, 0.5, 2.0});
    expect_to_reproduce_cubic({-1.0, -0.2, 0.0, 0.5, 2.0});
    expect_to_reproduce_cubic({-3.0, -2.9, -1.0, 0.0, 0.01, 1.0, 1.5, 4.0});
}

TEST_F(SplineVariableStepTest, extrapolates_below_the_first_node_with_the_first_cubic)
{
    SplineVariableStep S = reference_spline(true);
    EXPECT_NEAR(REF_BELOW_F, S.f(REF_BELOW_X), REF_EPS);
    EXPECT_NEAR(-40.665173541278733, S.df(REF_BELOW_X), REF_EPS);
    EXPECT_NEAR(31.500174365131187, S.df(REF_BELOW_X, 2), REF_EPS);
}

TEST_F(SplineVariableStepTest, bounds_are_inclusive_and_nothing_beyond_them_is)
{
    SplineVariableStep S = reference_spline();
    EXPECT_NO_THROW(S.f(REF_X.front()));
    EXPECT_NO_THROW(S.f(REF_X.back()));
    EXPECT_THROW(S.f(REF_X.front() - 1E-9), IndexFinderException);
    EXPECT_THROW(S.f(REF_X.back() + 1E-9), IndexFinderException);
    EXPECT_THROW(S.df(REF_X.back() + 1E-9), IndexFinderException);
}

TEST_F(SplineVariableStepTest, extrapolates_above_the_last_node_with_the_last_cubic)
{
    SplineVariableStep S = reference_spline(true);
    EXPECT_NEAR(-470.41384094181683, S.f(8.5), REF_EPS);
    EXPECT_NEAR(-474.51777757026451, S.df(8.5), REF_EPS);
    EXPECT_NEAR(-240.65858986383796, S.df(8.5, 2), REF_EPS);
    EXPECT_NEAR(-54.005490103534001, S.df(8.5, 3), REF_EPS);
}

TEST_F(SplineVariableStepTest, has_derivatives_at_the_last_node)
{
    SplineVariableStep S = reference_spline();
    EXPECT_NEAR(-174.28606914098322, S.df(7.0), REF_EPS);
    EXPECT_NEAR(-159.65035470853695, S.df(7.0, 2), REF_EPS);
    EXPECT_NEAR(-54.005490103534001, S.df(7.0, 3), REF_EPS);
    SplineVariableStep line({1.0, 5.0}, {2.0, -6.0});
    EXPECT_NEAR(-2, line.df(5.0), REF_EPS);
    EXPECT_NEAR(-6, line.f(5.0), REF_EPS);
}

TEST_F(SplineVariableStepTest, a_single_point_gives_a_constant)
{
    SplineVariableStep S({2.0}, {5.0}, true);
    for (const double q : {-10.0, 2.0, 10.0}) {
        EXPECT_DOUBLE_EQ(5, S.f(q)) << "q = " << q;
        EXPECT_DOUBLE_EQ(0, S.df(q)) << "q = " << q;
        EXPECT_DOUBLE_EQ(0, S.df(q, 2)) << "q = " << q;
    }
    SplineVariableStep bounded({2.0}, {5.0});
    EXPECT_DOUBLE_EQ(5, bounded.f(2.0));
    EXPECT_THROW(bounded.f(2.1), IndexFinderException);
}
