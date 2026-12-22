#pragma once

#include "ssc/integrate/QuadPack.hpp"

namespace ssc {
namespace integrate {
// Integrates f(x)cos(tau x) or f(x)sin(tau x). The name is that of the "clenshaw-curtis" YAML
// value: the quadrature is adaptive Gauss-Kronrod, on panels of at most one period of the weight.
class ClenshawCurtis : public QuadPack {
public:
    explicit ClenshawCurtis(const double tau);
    ClenshawCurtis(const Function& f, const double tau);
    double compute_for(const double tau, const double a, const double b, const double eps);

private:
    ClenshawCurtis();
    double integrate_impl(const Function& f, double a, double b, double eps = 1e-6) override;
    virtual int get_internal_type_number() const = 0;
    double tau;
};
}  // namespace integrate
}  // namespace ssc
