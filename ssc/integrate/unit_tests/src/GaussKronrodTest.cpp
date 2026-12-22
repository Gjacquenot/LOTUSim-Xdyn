#include "ssc/integrate/unit_tests/inc/GaussKronrodTest.hpp"

#include <cmath>

#include "ssc/exception_handling/Exception.hpp"
#include "ssc/integrate/GaussKronrod.hpp"
#include "ssc/macros/extra_test_assertions.hpp"

GaussKronrodTest::GaussKronrodTest() : a(ssc::random_data_generator::DataGenerator(2)) {}

TEST_F(GaussKronrodTest, example)
{
    ssc::integrate::GaussKronrod integrator([](double x) { return x * x; });
    for (size_t i = 0; i < 1000; ++i) {
        const double a_ = a.random<double>().between(-10, 0);
        const double b_ = a.random<double>().between(0, 10);
        ASSERT_SMALL_RELATIVE_ERROR(
            (b_ * b_ * b_ - a_ * a_ * a_) / 3.,
            integrator.integrate_f(a_, b_),
            1E-10);
    }
}

TEST_F(GaussKronrodTest, sine_squared_plus_cosine_squared_should_equal_one)
{
    ssc::integrate::GaussKronrod integrator(
        [](double x) { return sin(x) * sin(x) + cos(x) * cos(x); });
    for (size_t i = 0; i < 1000; ++i) {
        const double a_ = a.random<double>().between(-10, 0);
        const double b_ = a.random<double>().between(0, 10);
        ASSERT_DOUBLE_EQ(b_ - a_, integrator.integrate_f(a_, b_));
    }
}

TEST_F(GaussKronrodTest, empty_interval_gives_zero)
{
    ssc::integrate::GaussKronrod integrator([](double x) { return exp(x); });
    ASSERT_DOUBLE_EQ(0, integrator.integrate_f(2, 2));
}

TEST_F(GaussKronrodTest, reversed_bounds_change_the_sign)
{
    ssc::integrate::GaussKronrod integrator([](double x) { return exp(x); });
    ASSERT_NEAR(1 - exp(2.), integrator.integrate_f(2, 0), 1E-9);
}

TEST_F(GaussKronrodTest, integral_of_an_odd_function_over_a_symmetric_interval_is_zero)
{
    ssc::integrate::GaussKronrod integrator([](double x) { return x * x * x + sin(5 * x); });
    ASSERT_NEAR(0, integrator.integrate_f(-3, 3), 1E-9);
}

TEST_F(GaussKronrodTest, can_integrate_across_a_kink_and_a_jump)
{
    ssc::integrate::GaussKronrod kink([](double x) { return std::abs(x - 0.3); });
    ASSERT_NEAR((0.3 * 0.3 + 0.7 * 0.7) / 2, kink.integrate_f(0, 1), 1E-4);
    ssc::integrate::GaussKronrod jump([](double x) { return x < 0.3 ? 1. : 4.; });
    ASSERT_NEAR(0.3 + 4 * 0.7, jump.integrate_f(0, 1), 5E-4);
}

TEST_F(GaussKronrodTest, can_integrate_a_narrow_peak_in_a_wide_interval)
{
    ssc::integrate::GaussKronrod integrator(
        [](double x) { return 0.01 / (0.0001 + (x - 3) * (x - 3)); });
    const double expected = atan((50 - 3) / 0.01) - atan((0 - 3) / 0.01);
    ASSERT_NEAR(expected, integrator.integrate_f(0, 50), 1E-3);
}

TEST_F(GaussKronrodTest, can_integrate_integrable_singularities_at_a_bound)
{
    ssc::integrate::GaussKronrod inverse_sqrt([](double x) { return 1 / sqrt(x); });
    ASSERT_NEAR(2, inverse_sqrt.integrate_f(0, 1), 1E-3);
    ssc::integrate::GaussKronrod logarithm([](double x) { return log(x); });
    ASSERT_NEAR(-1, logarithm.integrate_f(0, 1), 1E-3);
}

TEST_F(GaussKronrodTest, should_throw_if_the_integral_diverges)
{
    ssc::integrate::GaussKronrod integrator([](double x) { return 1 / (x * x); });
    ASSERT_THROW(integrator.integrate_f(0, 1), ssc::exception_handling::Exception);
}
