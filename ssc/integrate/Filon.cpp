#include "ssc/integrate/Filon.hpp"

#include <cmath>
#include <cstddef>

namespace {
struct FilonWeights {
    double alpha;
    double beta;
    double gamma;
};

FilonWeights filon_weights(const double theta)
{
    const double t2 = theta * theta;
    // The closed forms lose their digits to cancellation for a small theta: use their series.
    if (std::abs(theta) <= 0.1) {
        return {
            theta * t2 * (2. / 45 - t2 * (2. / 315 - t2 * 2. / 4725)),
            2. / 3 + t2 * (2. / 15 - t2 * (4. / 105 - t2 * 2. / 567)),
            4. / 3 - t2 * (2. / 15 - t2 * (1. / 210 - t2 / 11340))};
    }
    const double s = std::sin(theta);
    const double c = std::cos(theta);
    const double t3 = theta * t2;
    return {
        (t2 + theta * s * c - 2 * s * s) / t3,
        2 * (theta * (1 + c * c) - 2 * s * c) / t3,
        4 * (s - theta * c) / t3};
}
}  // namespace

ssc::integrate::Filon::Filon() : tau(0) {}

ssc::integrate::Filon::Filon(const Function& f_) : QuadPack(f_), tau(0) {}

ssc::integrate::Filon::Filon(const Function& f_, const double tau_) : QuadPack(f_), tau(tau_) {}

double ssc::integrate::Filon::compute_for(
    const double tau_,
    const double a,
    const double b,
    const double eps)
{
    tau = tau_;
    return integrate_impl(f, a, b, eps);
}

// Filon's quadrature of f(x)cos(tau x): f is replaced by a parabola on each pair of steps and the
// product integrated exactly, so the step depends on how f varies, not on tau. The step is halved,
// keeping the samples, until two results agree.
double ssc::integrate::Filon::integrate_impl(const Function& f_, double a, double b, double eps)
{
    f = f_;
    if (a == b) {
        return 0;
    }
    constexpr std::size_t INITIAL_PAIRS = 32;
    constexpr std::size_t MAX_PAIRS = 1 << 20;

    const double fa = f(a);
    const double fb = f(b);
    const double boundary_sine = fb * std::sin(tau * b) - fa * std::sin(tau * a);
    double even = (fa * std::cos(tau * a) + fb * std::cos(tau * b)) / 2;
    for (std::size_t i = 1; i < INITIAL_PAIRS; ++i) {
        const double x = a + (b - a) * (double)i / INITIAL_PAIRS;
        even += f(x) * std::cos(tau * x);
    }

    double previous = 0;
    for (std::size_t pairs = INITIAL_PAIRS; pairs <= MAX_PAIRS; pairs *= 2) {
        const double h = (b - a) / (double)(2 * pairs);
        double odd = 0;
        for (std::size_t i = 0; i < pairs; ++i) {
            const double x = a + h * (double)(2 * i + 1);
            odd += f(x) * std::cos(tau * x);
        }
        const FilonWeights w = filon_weights(tau * h);
        const double result = h * (w.alpha * boundary_sine + w.beta * even + w.gamma * odd);
        if (pairs > INITIAL_PAIRS && std::abs(result - previous) <= eps * (1 + std::abs(result))) {
            return result;
        }
        previous = result;
        even += odd;
    }
    THROW(
        __PRETTY_FUNCTION__,
        QuadPackException,
        "Filon quadrature does not converge on [" << a << "," << b << "] for tau = " << tau);
}
