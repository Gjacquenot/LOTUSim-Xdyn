#include "ssc/integrate/QuadPack.hpp"

ssc::integrate::QuadPack::QuadPack(const Function& f_) : Integrator(f_) {}

double ssc::integrate::QuadPack::op(double* x)
{
    const double ret = f(*x);
    return ret;
}
