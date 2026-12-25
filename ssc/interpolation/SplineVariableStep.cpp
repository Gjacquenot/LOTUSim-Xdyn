#include "ssc/interpolation/SplineVariableStep.hpp"

#include <algorithm>
#include <memory>
#include <sstream>

#include "ssc/interpolation/cubspl.h"

using namespace ssc::interpolation;

class VectorsAreTheRightSize {
public:
    VectorsAreTheRightSize() = default;

    VectorsAreTheRightSize(const std::vector<double>& x, const std::vector<double>& y)
    {
        if (x.empty()) {
            THROW(__PRETTY_FUNCTION__, SplineVariableStepException, "x is empty");
        }
        if (x.size() != y.size()) {
            std::stringstream ss;
            ss << "x has size " << x.size() << " and y has size " << y.size();
            THROW(__PRETTY_FUNCTION__, SplineVariableStepException, ss.str());
        }
    }
};

struct Coeff {
    double a;
    double b;
    double c;
    double d;
};

std::vector<Coeff> get_coeffs(const std::vector<double>& x, const std::vector<double>& y);
std::vector<Coeff> get_coeffs(const std::vector<double>& x, const std::vector<double>& y)
{
    (void)y;
    std::vector<Coeff> ret;
    int* n = new int(int(x.size()));
    double* tau = new double[*n];
    double* c = new double[4 * (size_t)*n];
    int* ibcbeg = new int(0);
    int* ibcend = new int(0);
    for (int i = 0; i < *n; ++i) {
        tau[i] = x[(size_t)i];
        c[4 * i + 0] = y[(size_t)i];
        c[4 * i + 1] = 0;
        c[4 * i + 2] = 0;
        c[4 * i + 3] = 0;
    }
    cubspl_(tau, c, n, ibcbeg, ibcend);
    for (int i = 0; i < *n - 1; ++i) {
        Coeff coeff{};
        coeff.a = c[4 * i + 0];
        coeff.b = c[4 * i + 1];
        coeff.c = c[4 * i + 2];
        coeff.d = c[4 * i + 3];
        ret.push_back(coeff);
    }
    delete[] tau;
    delete[] c;
    delete n;
    delete ibcbeg;
    delete ibcend;
    return ret;
}

class SplineVariableStep::Impl {
public:
    Impl() : n(0) {}

    Impl(const std::vector<double>& x_, const std::vector<double>& y_)
        : check_that(VectorsAreTheRightSize(x_, y_)), n(x_.size())
    {
        sort_xs(x_, y_);
        coeffs = get_coeffs(x, y);
        for (size_t i = 0; i < n; ++i) {
            xleft.push_back(x[i]);
        }
    }

    void sort_xs(const std::vector<double>& x_, const std::vector<double>& y_)
    {
        std::vector<size_t> idx;
        idx.reserve(n);
        for (size_t i = 0; i < n; ++i)
            idx.push_back(i);
        std::sort(idx.begin(), idx.end(), [&x_](const size_t i, const size_t j) -> bool {
            return x_[i] < x_[j];
        });
        for (size_t i = 0; i < n; ++i) {
            x.push_back(x_[idx[i]]);
            y.push_back(y_[idx[i]]);
            if (i > 0) {
                h.push_back(x[i] - x[i - 1]);
                if (h.back() == 0) {
                    std::stringstream ss;
                    ss << "Values of x at index " << idx[i - 1] << " and " << idx[i]
                       << " are equal (namely, to " << x[i] << ")";
                    THROW(__PRETTY_FUNCTION__, SplineVariableStepException, ss.str());
                }
            }
        }
    }

private:
    VectorsAreTheRightSize check_that;
    size_t n;

public:
    std::vector<double> x;
    std::vector<double> y;
    std::vector<double> h;
    std::vector<Coeff> coeffs;
    std::vector<double> xleft;
};

std::vector<double> sort(std::vector<double> v);
std::vector<double> sort(std::vector<double> v)
{
    std::sort(v.begin(), v.end());
    return v;
}

SplineVariableStep::SplineVariableStep()
    : VariableStepInterpolation(std::vector<double>()), pimpl(std::make_unique<Impl>())
{
}

SplineVariableStep::~SplineVariableStep() = default;
SplineVariableStep::SplineVariableStep(SplineVariableStep&&) noexcept = default;
SplineVariableStep& SplineVariableStep::operator=(SplineVariableStep&&) noexcept = default;

SplineVariableStep::SplineVariableStep(
    const std::vector<double>& x,
    const std::vector<double>& y,
    const bool allow_queries_outside_bounds)
    : VariableStepInterpolation(sort(x), allow_queries_outside_bounds)
    , pimpl(std::make_unique<Impl>(x, y))
{
}

double SplineVariableStep::get_f() const
{
    // There is one cubic fewer than there are points: the index of the last point, which is also
    // that of any query past it, has none of its own and uses the one before.
    if (pimpl->coeffs.empty() or x0 == pimpl->xleft.back()) {
        return pimpl->y.back();
    }
    const size_t i = std::min((size_t)idx, pimpl->coeffs.size() - 1);
    const Coeff coeff = pimpl->coeffs[i];
    const double x_x0 = x0 - pimpl->xleft[i];
    return x_x0 * (x_x0 * (x_x0 * coeff.d / 3. + coeff.c) / 2. + coeff.b) + coeff.a;
}

double SplineVariableStep::get_df(const size_t derivative_order) const
{
    if (pimpl->coeffs.empty()) {
        return derivative_order == 0 ? get_f() : 0;
    }
    const size_t i = std::min((size_t)idx, pimpl->coeffs.size() - 1);
    const Coeff coeff = pimpl->coeffs[i];
    const double x_x0 = x0 - pimpl->xleft[i];
    switch (derivative_order) {
        case 0:
            return get_f();
            break;
        case 1:
            return x_x0 * (x_x0 * coeff.d / 2 + coeff.c) + coeff.b;
            break;
        case 2:
            return x_x0 * coeff.d + coeff.c;
            break;
        case 3:
            return coeff.d;
            break;
        default:
            return 0;
    }
    return 0;
}
