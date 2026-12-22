#pragma once

#include <cstddef>

#include "ssc/integrate/Integrator.hpp"

namespace ssc {
namespace integrate {
/**
 * Integral of f from a to b, by 21-point Gauss-Kronrod on panels of which the one with the largest
 * error is halved, until the errors add up to less than max(epsabs, epsrel*|integral|). Throws a
 * QuadPackException if that cannot be reached.
 *
 * The interval starts as initial_panels equal ones: an integrand that oscillates needs about one
 * per period, or the error estimate can agree with a wrong value.
 */
double adaptive_gauss_kronrod(
    const Function& f,
    const double a,
    const double b,
    const double epsabs,
    const double epsrel,
    const std::size_t initial_panels = 1);
}  // namespace integrate
}  // namespace ssc
