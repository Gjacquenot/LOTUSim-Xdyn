#pragma once

#include <cstddef>
#include <vector>

namespace ssc {
namespace interpolation {
/** The cubic on one interval, as its value and derivatives at the interval's left node. */
struct CubicSegment {
    double value;
    double slope;
    double second_derivative;
    double third_derivative;
};

namespace detail {
// The slopes at the nodes, for four nodes or more. Continuity of the second derivative at the
// interior nodes, closed by the two not-a-knot conditions, is a tridiagonal system: Thomas
// algorithm, without pivoting, as de Boor does.
inline std::vector<double> not_a_knot_slopes(
    const std::vector<double>& h,
    const std::vector<double>& delta)
{
    const std::size_t n = h.size() + 1;
    std::vector<double> lower(n), diagonal(n), upper(n), slopes(n);

    diagonal[0] = h[1];
    upper[0] = h[0] + h[1];
    slopes[0] = ((h[0] + 2 * upper[0]) * h[1] * delta[0] + h[0] * h[0] * delta[1]) / upper[0];
    for (std::size_t i = 1; i + 1 < n; ++i) {
        lower[i] = h[i];
        diagonal[i] = 2 * (h[i - 1] + h[i]);
        upper[i] = h[i - 1];
        slopes[i] = 3 * (h[i] * delta[i - 1] + h[i - 1] * delta[i]);
    }
    const double before_last = h[n - 3];
    const double last = h[n - 2];
    lower[n - 1] = before_last + last;
    diagonal[n - 1] = before_last;
    slopes[n - 1] =
        (last * last * delta[n - 3] + (2 * lower[n - 1] + last) * before_last * delta[n - 2]) /
        lower[n - 1];

    for (std::size_t i = 1; i < n; ++i) {
        const double factor = lower[i] / diagonal[i - 1];
        diagonal[i] -= factor * upper[i - 1];
        slopes[i] -= factor * slopes[i - 1];
    }
    slopes[n - 1] /= diagonal[n - 1];
    for (std::size_t i = n - 1; i-- > 0;) {
        slopes[i] = (slopes[i] - upper[i] * slopes[i + 1]) / diagonal[i];
    }
    return slopes;
}
}  // namespace detail

/**
 * Cubic spline through (x, y) with not-a-knot end conditions: segment i covers [x[i], x[i+1]].
 *
 * x must be strictly increasing and y of the same size. Two points give their straight line, three
 * their parabola, and a single point one constant segment.
 */
inline std::vector<CubicSegment> not_a_knot_spline(
    const std::vector<double>& x,
    const std::vector<double>& y)
{
    const std::size_t n = x.size();
    if (n == 1) {
        return {{y[0], 0, 0, 0}};
    }
    std::vector<double> h(n - 1), delta(n - 1);
    for (std::size_t i = 0; i + 1 < n; ++i) {
        h[i] = x[i + 1] - x[i];
        delta[i] = (y[i + 1] - y[i]) / h[i];
    }

    // With three nodes both not-a-knot conditions say the same thing, so the system is singular.
    std::vector<double> slopes;
    if (n == 2) {
        slopes = {delta[0], delta[0]};
    } else if (n == 3) {
        const double middle = (h[1] * delta[0] + h[0] * delta[1]) / (h[0] + h[1]);
        slopes = {2 * delta[0] - middle, middle, 2 * delta[1] - middle};
    } else {
        slopes = detail::not_a_knot_slopes(h, delta);
    }

    std::vector<CubicSegment> segments(n - 1);
    for (std::size_t i = 0; i + 1 < n; ++i) {
        segments[i] = {
            y[i],
            slopes[i],
            2 * (3 * delta[i] - 2 * slopes[i] - slopes[i + 1]) / h[i],
            6 * (slopes[i] + slopes[i + 1] - 2 * delta[i]) / (h[i] * h[i])};
    }
    return segments;
}
}  // namespace interpolation
}  // namespace ssc
