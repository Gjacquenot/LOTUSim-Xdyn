#include "ssc/integrate/unit_tests/inc/ClenshawCurtisTest.hpp"

#include <cmath>

#include "ssc/integrate/ClenshawCurtisCosine.hpp"
#include "ssc/integrate/ClenshawCurtisSine.hpp"
#define PI M_PI
constexpr double EPS = 1E-6;

ClenshawCurtisTest::ClenshawCurtisTest() : a(ssc::random_data_generator::DataGenerator(54212)) {}

TEST_F(ClenshawCurtisTest, example)
{
    ssc::integrate::ClenshawCurtisSine I(
        [](const double omega) { return omega <= 0 ? 0 : log(omega); },
        10 * PI);
    // -(gamma + log(10 pi) - Ci(10 pi)) / (10 pi), with Ci the cosine integral.
    const double expected = -0.128136848399167331946;

    ASSERT_NEAR(expected, I.integrate_f(0, 1, EPS), EPS);
}

TEST_F(ClenshawCurtisTest, sin)
{
    ssc::integrate::ClenshawCurtisSine I([](const double omega) { return sin(omega); }, 1);
    const double expected = 0.2726756432935796;
    ASSERT_NEAR(expected, I.integrate_f(0, 1, 1E-3), EPS);
}

TEST_F(ClenshawCurtisTest, radiation_damping)
{
    //    const auto Br1 = [](const double omega){return
    //    0.5*(0.1/(0.01+(0.5-omega)*(0.5-omega))+0.1/(0.01+(0.5+omega)*(0.5+omega)));}; const auto
    //    Kr1 = [](const double tau){return exp(-0.1*tau)*cos(0.5*tau);};
    const auto Br2 = [](const double omega) {
        return (2 + 5 * omega * omega) /
               ((2 - 6 * omega + 5 * omega * omega) * (2 + 6 * omega + 5 * omega * omega));
    };
    const auto Kr2 = [](const double tau) { return exp(-0.2 * tau) * cos(0.6 * tau); };

    ssc::integrate::ClenshawCurtisCosine I(Br2, 1);

    const std::vector<double> taus = {0, 0.5, 1, 1.5, 2, 1.5, 3};
    for (size_t i = 0; i < taus.size(); ++i) {
        const double tau = taus.at(i);
        ASSERT_NEAR(Kr2(tau), 2. / PI * I.compute_for(tau, 0, 4, EPS), 0.1) << "tau = " << tau;
    }
}

namespace {
// Integrals of exp(-x) cos(tau x) and exp(-x) sin(tau x) from 0 to b.
double damped_cosine(const double tau, const double b)
{
    return (exp(-b) * (tau * sin(tau * b) - cos(tau * b)) + 1) / (1 + tau * tau);
}

double damped_sine(const double tau, const double b)
{
    return (tau - exp(-b) * (sin(tau * b) + tau * cos(tau * b))) / (1 + tau * tau);
}

double damped(const double x)
{
    return exp(-x);
}
}  // namespace

TEST_F(ClenshawCurtisTest, matches_the_closed_form_from_no_oscillation_to_fast_oscillations)
{
    ssc::integrate::ClenshawCurtisCosine C(damped, 0);
    ssc::integrate::ClenshawCurtisSine S(damped, 0);
    for (const double tau : {0., 0.1, 1., -7., 30., 200., 1000.}) {
        EXPECT_NEAR(damped_cosine(tau, 5), C.compute_for(tau, 0, 5, EPS), EPS) << "tau = " << tau;
        EXPECT_NEAR(damped_sine(tau, 5), S.compute_for(tau, 0, 5, EPS), EPS) << "tau = " << tau;
    }
}

TEST_F(ClenshawCurtisTest, empty_interval_gives_zero)
{
    ssc::integrate::ClenshawCurtisCosine C(damped, 3);
    ssc::integrate::ClenshawCurtisSine S(damped, 3);
    ASSERT_NEAR(0, C.integrate_f(2, 2, EPS), EPS);
    ASSERT_NEAR(0, S.integrate_f(2, 2, EPS), EPS);
}

TEST_F(ClenshawCurtisTest, copies_integrate_like_the_original)
{
    const ssc::integrate::ClenshawCurtisCosine original(damped, 3);
    ssc::integrate::ClenshawCurtisCosine copy(original);
    ssc::integrate::ClenshawCurtisCosine assigned(0);
    assigned = original;
    ASSERT_NEAR(damped_cosine(3, 5), copy.integrate_f(0, 5, EPS), EPS);
    ASSERT_NEAR(damped_cosine(3, 5), assigned.integrate_f(0, 5, EPS), EPS);
}
