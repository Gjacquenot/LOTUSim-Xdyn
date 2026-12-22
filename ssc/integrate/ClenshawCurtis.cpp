#include "ssc/integrate/ClenshawCurtis.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>

#include "ssc/integrate/AdaptiveGaussKronrod.hpp"

ssc::integrate::ClenshawCurtis::ClenshawCurtis(const double tau_) : tau(tau_) {}

ssc::integrate::ClenshawCurtis::ClenshawCurtis(const Function& f_, const double tau_)
    : QuadPack(f_), tau(tau_)
{
}

double ssc::integrate::ClenshawCurtis::compute_for(
    const double tau_,
    const double a,
    const double b,
    const double eps)
{
    tau = tau_;
    return integrate_impl(f, a, b, eps);
}

double
ssc::integrate::ClenshawCurtis::integrate_impl(const Function& f_, double a, double b, double eps)
{
    f = f_;
    const bool cosine = get_internal_type_number() == 1;  // 2 for sine
    const Function weighted = [this, cosine](const double& x) {
        return f(x) * (cosine ? std::cos(tau * x) : std::sin(tau * x));
    };
    const double periods = std::abs(tau * (b - a)) / (2 * M_PI);
    const std::size_t panels = std::max<std::size_t>(1, (std::size_t)std::ceil(periods));
    return adaptive_gauss_kronrod(weighted, a, b, eps, eps, panels);
}
