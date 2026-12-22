#include "ssc/integrate/GaussKronrod.hpp"

#include "ssc/integrate/AdaptiveGaussKronrod.hpp"

ssc::integrate::GaussKronrod::GaussKronrod(const Function& f_) : QuadPack(f_) {}

double
ssc::integrate::GaussKronrod::integrate_impl(const Function& f_, double a, double b, double eps)
{
    f = f_;
    constexpr double epsrel = 1E-4;
    return adaptive_gauss_kronrod(f, a, b, eps, epsrel);
}
