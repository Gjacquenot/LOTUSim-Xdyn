#include "ssc/integrate/AdaptiveGaussKronrod.hpp"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <vector>

#include <boost/math/quadrature/gauss_kronrod.hpp>

#include "ssc/integrate/QuadPack.hpp"

namespace {
struct Panel {
    double a;
    double b;
    double integral;
    double error;
    double l1;
};

Panel evaluate_panel(const Function& f, const double a, const double b)
{
    Panel panel{a, b, 0, 0, 0};
    const auto g = [&f](const double x) { return f(x); };
    panel.integral = boost::math::quadrature::gauss_kronrod<double, 21>::integrate(
        g,
        a,
        b,
        0,
        0,
        &panel.error,
        &panel.l1);
    // Boost scales the integral and the L1 norm to [a, b], but leaves the error on [-1, 1].
    panel.error *= (b - a) / 2;
    return panel;
}

bool smaller_error(const Panel& lhs, const Panel& rhs)
{
    return lhs.error < rhs.error;
}
}  // namespace

double ssc::integrate::adaptive_gauss_kronrod(
    const Function& f,
    const double a,
    const double b,
    const double epsabs,
    const double epsrel,
    const std::size_t initial_panels)
{
    if (a == b) {
        return 0;
    }
    if (b < a) {
        return -adaptive_gauss_kronrod(f, b, a, epsabs, epsrel, initial_panels);
    }
    const std::size_t max_panels = std::max<std::size_t>(2500, 2 * initial_panels);

    std::vector<Panel> panels;
    double integral = 0;
    double error = 0;
    double l1 = 0;
    const auto add = [&](const Panel& panel) {
        panels.push_back(panel);
        std::push_heap(panels.begin(), panels.end(), smaller_error);
        integral += panel.integral;
        error += panel.error;
        l1 += panel.l1;
    };
    const double width = (b - a) / (double)initial_panels;
    for (std::size_t i = 0; i < initial_panels; ++i) {
        const double left = a + width * (double)i;
        add(evaluate_panel(f, left, i + 1 == initial_panels ? b : left + width));
    }

    // The last bound is the rounding noise of the sum itself, below which halving changes nothing.
    while (!(error <= std::max({epsabs, epsrel * std::abs(integral), 100 * DBL_EPSILON * l1}))) {
        std::pop_heap(panels.begin(), panels.end(), smaller_error);
        const Panel worst = panels.back();
        panels.pop_back();
        const double middle = (worst.a + worst.b) / 2;
        if (panels.size() + 2 > max_panels || middle <= worst.a || middle >= worst.b ||
            !std::isfinite(integral)) {
            THROW(
                __PRETTY_FUNCTION__,
                QuadPackException,
                "Gauss-Kronrod quadrature does not converge on ["
                    << a << "," << b << "]: the integral is probably divergent, or the integrand "
                    << "too irregular near " << middle);
        }
        integral -= worst.integral;
        error -= worst.error;
        l1 -= worst.l1;
        add(evaluate_panel(f, worst.a, middle));
        add(evaluate_panel(f, middle, worst.b));
    }
    if (!std::isfinite(integral)) {
        THROW(
            __PRETTY_FUNCTION__,
            QuadPackException,
            "Gauss-Kronrod quadrature on [" << a << "," << b << "] is not finite");
    }
    return integral;
}
