#include "ssc/interpolation/SplineVariableStep.hpp"

#include <algorithm>
#include <memory>
#include <sstream>

#include "ssc/interpolation/NotAKnotSpline.hpp"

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

class SplineVariableStep::Impl {
public:
    Impl() : n(0) {}

    Impl(const std::vector<double>& x_, const std::vector<double>& y_)
        : check_that(VectorsAreTheRightSize(x_, y_)), n(x_.size())
    {
        sort_xs(x_, y_);
        segments = not_a_knot_spline(x, y);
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
            if (i > 0 && x[i] == x[i - 1]) {
                std::stringstream ss;
                ss << "Values of x at index " << idx[i - 1] << " and " << idx[i]
                   << " are equal (namely, to " << x[i] << ")";
                THROW(__PRETTY_FUNCTION__, SplineVariableStepException, ss.str());
            }
        }
    }

private:
    VectorsAreTheRightSize check_that;
    size_t n;

public:
    std::vector<double> x;
    std::vector<double> y;
    std::vector<CubicSegment> segments;

    // Index of the cubic to evaluate: the last node, and what lies beyond it, take the last one.
    size_t segment(const size_t idx) const
    {
        return std::min(idx, segments.size() - 1);
    }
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
    // The last node is given back exactly, not to within the rounding of the last cubic.
    if (x0 == pimpl->x.back()) {
        return pimpl->y.back();
    }
    const size_t i = pimpl->segment((size_t)idx);
    const CubicSegment& s = pimpl->segments[i];
    const double h = x0 - pimpl->x[i];
    return h * (h * (h * s.third_derivative / 3. + s.second_derivative) / 2. + s.slope) + s.value;
}

double SplineVariableStep::get_df(const size_t derivative_order) const
{
    const size_t i = pimpl->segment((size_t)idx);
    const CubicSegment& s = pimpl->segments[i];
    const double h = x0 - pimpl->x[i];
    switch (derivative_order) {
        case 0:
            return get_f();
        case 1:
            return h * (h * s.third_derivative / 2 + s.second_derivative) + s.slope;
        case 2:
            return h * s.third_derivative + s.second_derivative;
        case 3:
            return s.third_derivative;
        default:
            return 0;
    }
}
