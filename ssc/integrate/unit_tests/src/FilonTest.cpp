#include "ssc/integrate/unit_tests/inc/FilonTest.hpp"

#include <cmath>

#include "ssc/integrate/Filon.hpp"
#define PI M_PI
constexpr double EPS = 1E-6;

FilonTest::FilonTest() : a(ssc::random_data_generator::DataGenerator(1221)) {}

TEST_F(FilonTest, example)
{
    ssc::integrate::Filon I([](const double omega) { return exp(-omega / 2); }, 100);
    ASSERT_NEAR(4.783810813E-5, I.integrate_f(0, 2 * PI, EPS), EPS);
}

TEST_F(FilonTest, radiation_damping_1)
{
    const auto Br = [](const double omega) {
        return 0.5 * (0.1 / (0.01 + (0.5 - omega) * (0.5 - omega)) +
                      0.1 / (0.01 + (0.5 + omega) * (0.5 + omega)));
    };
    const auto Kr = [](const double tau) { return exp(-0.1 * tau) * cos(0.5 * tau); };

    ssc::integrate::Filon I(Br, 1);

    const std::vector<double> taus = {0.5, 1, 1.5, 2, 1.5, 3};
    for (size_t i = 0; i < taus.size(); ++i) {
        const double tau = taus.at(i);
        ASSERT_NEAR(Kr(tau), 2. / PI * I.compute_for(tau, 0, 50, EPS), 1E-4) << "tau = " << tau;
    }
}

TEST_F(FilonTest, radiation_damping_2)
{
    const auto Br = [](const double omega) {
        return (2 + 5 * omega * omega) /
               ((2 - 6 * omega + 5 * omega * omega) * (2 + 6 * omega + 5 * omega * omega));
    };
    const auto Kr = [](const double tau) { return exp(-0.2 * tau) * cos(0.6 * tau); };

    ssc::integrate::Filon I(Br);

    const std::vector<double> taus = {0.5, 1, 1.5, 2, 1.5, 3};
    for (size_t i = 0; i < taus.size(); ++i) {
        const double tau = taus.at(i);
        ASSERT_NEAR(Kr(tau), 2. / PI * I.compute_for(tau, 0, 50, EPS), 1E-4) << "tau = " << tau;
    }
}

TEST_F(FilonTest, without_oscillation_it_is_a_plain_integral)
{
    ssc::integrate::Filon I([](const double x) { return cos(x); }, 0);
    ASSERT_NEAR(0, I.integrate_f(0, PI, EPS), EPS);
}

TEST_F(FilonTest, constant_function_from_no_oscillation_to_fast_oscillations)
{
    ssc::integrate::Filon I([](const double) { return 3.; }, 0);
    ASSERT_NEAR(6, I.integrate_f(1, 3, EPS), EPS);
    for (const double tau : {0.01, 0.5, -0.5, 4., 50., 1000.}) {
        const double expected = 3 * (sin(tau * 3) - sin(tau * 1)) / tau;
        EXPECT_NEAR(expected, I.compute_for(tau, 1, 3, EPS), EPS) << "tau = " << tau;
    }
}

TEST_F(FilonTest, empty_interval_gives_zero)
{
    ssc::integrate::Filon I([](const double x) { return exp(x); }, 2);
    ASSERT_DOUBLE_EQ(0, I.integrate_f(2, 2, EPS));
}

// The end derivatives of these are not zero, unlike the peaks and decays above.
TEST_F(FilonTest, function_whose_slope_is_not_zero_at_the_bounds)
{
    ssc::integrate::Filon I([](const double x) { return x; }, 0);
    for (const double tau : {0.5, 10., 100.}) {
        const double expected = 2 * sin(2 * tau) / tau + (cos(2 * tau) - 1) / (tau * tau);
        EXPECT_NEAR(expected, I.compute_for(tau, 0, 2, EPS), EPS) << "tau = " << tau;
    }
}

TEST_F(FilonTest, reversed_bounds_change_the_sign)
{
    ssc::integrate::Filon I([](const double) { return 3.; }, 4);
    ASSERT_NEAR(-3 * (sin(12.) - sin(4.)) / 4, I.integrate_f(3, 1, EPS), EPS);
}
