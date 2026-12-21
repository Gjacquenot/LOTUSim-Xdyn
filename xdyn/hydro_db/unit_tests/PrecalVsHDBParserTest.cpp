#include "xdyn/hydro_db/unit_tests/PrecalVsHDBParserTest.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <vector>

#include "xdyn/core/unit_tests/test_data.hpp"
#include "xdyn/hydro_db/HDBParser.hpp"
#include "xdyn/hydro_db/PrecalParser.hpp"

// Each pair holds one database in both formats: same frame, same incidences, only the units
// differ (frequencies for periods, degrees for radians, kN for N). Both parsers must then return
// the same data through the HydroDBParser interface, which is all the force models see.
// precal/test_ship.raodb.ini is tutorials/test_ship.hdb rewritten by
// validation/conventions/hdb_to_precal.py, and hdb/ONRT_SIMMAN.hdb is
// tutorials/ONRT_SIMMAN.raodb.ini rewritten by validation/conventions/precal_to_hdb.py.

struct SameDatabase {
    std::string name;
    std::string hdb;
    std::string precal;
    // True when the PRECAL_R file was written from the .hdb file: its infinite-frequency added
    // mass is then the HDB parser's stand-in, the added mass at the shortest period. The other
    // way round, an .hdb file has nowhere to keep PRECAL_R's infinite-frequency added mass.
    bool precal_infinite_frequency_added_mass_comes_from_hdb;
};

class PrecalVsHDBParserComparison : public ::testing::TestWithParam<SameDatabase> {
protected:
    HDBParser hdb() const
    {
        return HDBParser::from_string(test_data::read(GetParam().hdb));
    }

    PrecalParser precal() const
    {
        return PrecalParser::from_string(test_data::read(GetParam().precal));
    }
};

INSTANTIATE_TEST_SUITE_P(
    SameDatabase,
    PrecalVsHDBParserComparison,
    ::testing::Values(
        SameDatabase{"test_ship", "tutorials/test_ship.hdb", "precal/test_ship.raodb.ini", true},
        SameDatabase{
            "ONRT_SIMMAN",
            "hdb/ONRT_SIMMAN.hdb",
            "tutorials/ONRT_SIMMAN.raodb.ini",
            false}),
    [](const ::testing::TestParamInfo<SameDatabase>& info) { return info.param.name; });

namespace {
HDBParser test_ship_hdb()
{
    return HDBParser::from_string(test_data::read("tutorials/test_ship.hdb"));
}

PrecalParser test_ship_precal()
{
    return PrecalParser::from_string(test_data::read("precal/test_ship.raodb.ini"));
}

// The fixtures hold 10 significant digits and the unit conversions round, so the values agree
// to a few ulps, not bit for bit.
::testing::AssertionResult same(const double expected, const double actual)
{
    const double tolerance = 1e-12 * std::max(1.0, std::abs(expected));
    if (std::abs(expected - actual) <= tolerance) {
        return ::testing::AssertionSuccess();
    }
    return ::testing::AssertionFailure()
           << "HDB gives " << expected << ", PRECAL_R gives " << actual;
}

void expect_same(
    const std::vector<double>& expected,
    const std::vector<double>& actual,
    const std::string& what)
{
    ASSERT_EQ(expected.size(), actual.size()) << what;
    for (size_t k = 0; k < expected.size(); ++k) {
        EXPECT_TRUE(same(expected[k], actual[k])) << what << " at index " << k;
    }
}

void expect_same(
    const std::array<std::vector<std::vector<double>>, 6>& expected,
    const std::array<std::vector<std::vector<double>>, 6>& actual,
    const std::string& what)
{
    for (size_t mode = 0; mode < 6; ++mode) {
        ASSERT_EQ(expected[mode].size(), actual[mode].size()) << what << ", mode " << mode + 1;
        for (size_t period = 0; period < expected[mode].size(); ++period) {
            expect_same(
                expected[mode][period],
                actual[mode][period],
                what + ", mode " + std::to_string(mode + 1) + ", period index " +
                    std::to_string(period));
        }
    }
}
}  // namespace

TEST_P(PrecalVsHDBParserComparison, forward_speed)
{
    EXPECT_DOUBLE_EQ(hdb().get_forward_speed(), precal().get_forward_speed());
}

TEST_P(PrecalVsHDBParserComparison, angular_frequencies)
{
    expect_same(
        hdb().get_angular_frequencies(),
        precal().get_angular_frequencies(),
        "angular frequencies");
}

// An .hdb file has no infinite-frequency added mass: the HDB parser returns the one at the
// shortest period. Where the PRECAL_R file holds that matrix, both parsers must leave the AQUA+
// frame the same way.
TEST_P(PrecalVsHDBParserComparison, infinite_frequency_added_mass)
{
    if (not(GetParam().precal_infinite_frequency_added_mass_comes_from_hdb)) {
        GTEST_SKIP() << "the .hdb file cannot hold PRECAL_R's infinite-frequency added mass";
    }
    const Eigen::Matrix<double, 6, 6> expected = hdb().get_added_mass();
    const Eigen::Matrix<double, 6, 6> actual = precal().get_added_mass();
    for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
            EXPECT_TRUE(same(expected(i, j), actual(i, j))) << "A(" << i + 1 << "," << j + 1 << ")";
        }
    }
}

TEST_P(PrecalVsHDBParserComparison, added_mass_coefficients)
{
    const auto h = hdb();
    const auto p = precal();
    for (size_t i = 0; i < 6; ++i) {
        for (size_t j = 0; j < 6; ++j) {
            expect_same(
                h.get_added_mass_coeff(i, j),
                p.get_added_mass_coeff(i, j),
                "A(" + std::to_string(i + 1) + "," + std::to_string(j + 1) + ")");
        }
    }
}

TEST_P(PrecalVsHDBParserComparison, radiation_damping_coefficients)
{
    const auto h = hdb();
    const auto p = precal();
    for (size_t i = 0; i < 6; ++i) {
        for (size_t j = 0; j < 6; ++j) {
            expect_same(
                h.get_radiation_damping_coeff(i, j),
                p.get_radiation_damping_coeff(i, j),
                "B(" + std::to_string(i + 1) + "," + std::to_string(j + 1) + ")");
        }
    }
}

// The added mass coupling terms are the ones the frame change flips: the fixture holds them
// with the AQUA+ sign, so this fails if only one parser converts them.
TEST_F(PrecalVsHDBParserTest, added_mass_coupling_terms_are_in_xdyn_frame)
{
    const auto h = test_ship_hdb();
    const auto p = test_ship_precal();
    // At 4 s the .hdb file holds A(2,4) = -1.298266E+06, which the rotation by pi about x
    // flips, and A(3,5) = 6.872522E+07, which it keeps.
    EXPECT_TRUE(same(1.298266E+06, h.get_added_mass_coeff(1, 3).back()));
    EXPECT_TRUE(same(1.298266E+06, p.get_added_mass_coeff(1, 3).back()));
    EXPECT_TRUE(same(6.872522E+07, h.get_added_mass_coeff(2, 4).back()));
    EXPECT_TRUE(same(6.872522E+07, p.get_added_mass_coeff(2, 4).back()));
}

TEST_P(PrecalVsHDBParserComparison, diffraction)
{
    const auto h = hdb();
    const auto p = precal();
    expect_same(
        h.get_diffraction_module_periods(),
        p.get_diffraction_module_periods(),
        "diffraction module periods");
    expect_same(
        h.get_diffraction_phase_periods(),
        p.get_diffraction_phase_periods(),
        "diffraction phase periods");
    expect_same(
        h.get_diffraction_module_psis(),
        p.get_diffraction_module_psis(),
        "diffraction module incidences");
    expect_same(
        h.get_diffraction_phase_psis(),
        p.get_diffraction_phase_psis(),
        "diffraction phase incidences");
    expect_same(
        h.get_diffraction_module_tables(),
        p.get_diffraction_module_tables(),
        "diffraction module");
    expect_same(
        h.get_diffraction_phase_tables(),
        p.get_diffraction_phase_tables(),
        "diffraction phase");
}

TEST_P(PrecalVsHDBParserComparison, froude_krylov)
{
    const auto h = hdb();
    const auto p = precal();
    expect_same(
        h.get_froude_krylov_module_periods(),
        p.get_froude_krylov_module_periods(),
        "Froude-Krylov module periods");
    expect_same(
        h.get_froude_krylov_phase_periods(),
        p.get_froude_krylov_phase_periods(),
        "Froude-Krylov phase periods");
    expect_same(
        h.get_froude_krylov_module_psis(),
        p.get_froude_krylov_module_psis(),
        "Froude-Krylov module incidences");
    expect_same(
        h.get_froude_krylov_phase_psis(),
        p.get_froude_krylov_phase_psis(),
        "Froude-Krylov phase incidences");
    expect_same(
        h.get_froude_krylov_module_tables(),
        p.get_froude_krylov_module_tables(),
        "Froude-Krylov module");
    expect_same(
        h.get_froude_krylov_phase_tables(),
        p.get_froude_krylov_phase_tables(),
        "Froude-Krylov phase");
}

TEST_P(PrecalVsHDBParserComparison, wave_drift)
{
    const auto h = hdb();
    const auto p = precal();
    expect_same(h.get_wave_drift_periods(), p.get_wave_drift_periods(), "wave drift periods");
    expect_same(h.get_wave_drift_psis(), p.get_wave_drift_psis(), "wave drift incidences");
    expect_same(h.get_wave_drift_tables(), p.get_wave_drift_tables(), "wave drift");
}

// The fixture lists the incidences in decreasing order, as PRECAL_R does: the PRECAL_R parser
// must sort them and move the values with them, where the HDB parser reads them sorted.
TEST_F(PrecalVsHDBParserTest, incidences_are_sorted_with_their_values)
{
    const auto p = test_ship_precal();
    const auto psis = p.get_diffraction_module_psis();
    ASSERT_EQ(2, psis.size());
    EXPECT_DOUBLE_EQ(0.0, psis[0]);
    EXPECT_DOUBLE_EQ(M_PI / 6, psis[1]);
    // Sway diffraction is zero in head seas and not at 30 degrees.
    const auto sway = p.get_diffraction_module_tables()[1];
    for (const auto& at_period : sway) {
        EXPECT_EQ(0.0, at_period[0]);
        EXPECT_LT(0.0, at_period[1]);
    }
}
