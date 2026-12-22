#pragma once

#include "ssc/integrate/QuadPack.hpp"

/**
 *  Responsibility
 *
 */
namespace ssc {
namespace integrate {
class GaussKronrod : public QuadPack {
public:
    GaussKronrod() = default;
    explicit GaussKronrod(const Function& f_);

private:
    double integrate_impl(const Function& f, double a, double b, double eps = 1e-6) override;
};
}  // namespace integrate
}  // namespace ssc
