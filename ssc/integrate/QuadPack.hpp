#pragma once

#include "ssc/exception_handling/Exception.hpp"
#include "ssc/integrate/Integrator.hpp"

/**
 *  Responsibility
 *
 */
namespace ssc {
namespace integrate {
class QuadPackException : public ssc::exception_handling::Exception {
public:
    using Exception::Exception;
};

class QuadPack : public Integrator {
public:
    QuadPack() = default;
    explicit QuadPack(const Function& f_);
    double op(double* x);
};
}  // namespace integrate
}  // namespace ssc
