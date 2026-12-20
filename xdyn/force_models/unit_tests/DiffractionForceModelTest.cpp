#include "xdyn/force_models/unit_tests/DiffractionForceModelTest.hpp"

#include <memory>

#include "xdyn/core/unit_tests/test_data.hpp"
#include "xdyn/force_models/DiffractionForceModel.hpp"
#include "xdyn/input/YamlWaveModelInput.hpp"
#include "xdyn/wave_models/Airy.hpp"
#include "xdyn/wave_models/DiracDirectionalSpreading.hpp"
#include "xdyn/wave_models/DiracSpectralDensity.hpp"
#include "xdyn/wave_models/Stretching.hpp"
#include "xdyn/wave_models/SurfaceElevationFromWaves.hpp"
#include "xdyn/wave_models/discretize.hpp"

#define BODY_NAME "TestShip"

DiffractionForceModelTest::DiffractionForceModelTest()
    : a(ssc::random_data_generator::DataGenerator(545454))
{
}

TEST_F(DiffractionForceModelTest, parser_hdb)
{
    const YamlRAO r = DiffractionForceModel::parse(test_data::read("yaml/diffraction.yml"));
    ASSERT_EQ("test_ship.hdb", r.hdb_filename);
    ASSERT_TRUE(r.precal_filename.empty());
    ASSERT_EQ(0.696, r.calculation_point.x);
    ASSERT_EQ(0, r.calculation_point.y);
    ASSERT_EQ(1.418, r.calculation_point.z);
    ASSERT_TRUE(r.mirror);
    ASSERT_TRUE(r.use_encounter_period);
}

TEST_F(DiffractionForceModelTest, parser_precalr)
{
    const YamlRAO r = DiffractionForceModel::parse(test_data::read("yaml/diffraction_precalr.yml"));
    ASSERT_EQ("test_ship.raodb.ini", r.precal_filename);
    ASSERT_TRUE(r.hdb_filename.empty());
    ASSERT_EQ(0, r.calculation_point.x);
    ASSERT_EQ(0, r.calculation_point.y);
    ASSERT_EQ(0, r.calculation_point.z);
    ASSERT_TRUE(r.mirror);
    ASSERT_TRUE(r.use_encounter_period);
}

TEST_F(DiffractionForceModelTest, parser_precalr_ignores_calculation_point)
{
    const YamlRAO r = DiffractionForceModel::parse(
        test_data::read("yaml/diffraction_precalr.yml") + "calculation point in body frame:\n"
                                                          "    x: {value: 0.696, unit: m}\n"
                                                          "    y: {value: 0, unit: m}\n"
                                                          "    z: {value: 1.418, unit: m}\n");
    ASSERT_EQ(0, r.calculation_point.x);
    ASSERT_EQ(0, r.calculation_point.y);
    ASSERT_EQ(0, r.calculation_point.z);
}

std::shared_ptr<WaveModel> DiffractionForceModelTest::get_wave_model(
    const double period,
    const double direction,
    const double height)
{
    const double omega = 2 * M_PI / period;
    YamlStretching ys;
    ys.h = 0;
    ys.delta = 1;
    const Stretching ss(ys);
    const DiscreteDirectionalWaveSpectrum A = discretize(
        DiracSpectralDensity(omega, 2 * height),
        DiracDirectionalSpreading(direction),
        omega,
        omega,
        1,
        1,
        ss,
        false);
    return std::shared_ptr<WaveModel>(new Airy(A, 0.));
}

EnvironmentAndFrames DiffractionForceModelTest::get_waves_env(
    const double period,
    const double direction,
    const double amplitude)
{
    EnvironmentAndFrames env;
    env.g = 9.81;
    env.rho = 1000;
    env.rot = YamlRotation("angle", {"z", "y'", "x''"});
    env.k = std::make_shared<ssc::kinematics::Kinematics>();
    env.k->add(ssc::kinematics::Transform(ssc::kinematics::Point("NED"), BODY_NAME));
    env.w = SurfaceElevationPtr(
        new SurfaceElevationFromWaves(get_wave_model(period, direction, amplitude)));
    return env;
}

BodyStates DiffractionForceModelTest::get_states_with_forward_speed(const double u)
{
    BodyStates states;
    states.name = BODY_NAME;
    states.convention = YamlRotation("angle", {"z", "y'", "x''"});
    states.x.record(0, 0);
    states.y.record(0, 0);
    states.z.record(0, 0);
    states.u.record(0, u);
    states.v.record(0, 0);
    states.w.record(0, 0);
    states.p.record(0, 0);
    states.q.record(0, 0);
    states.r.record(0, 0);
    states.qr.record(0, 1);
    states.qi.record(0, 0);
    states.qj.record(0, 0);
    states.qr.record(0, 0);
    return states;
}

TEST_F(DiffractionForceModelTest, encounter_frequency_example)
{
    EnvironmentAndFrames env = get_waves_env(64., 0.);
    BodyStates states;
    YamlRAO input;
    input.calculation_point = YamlCoordinates(0.696, 0, 1.418);
    input.hdb_filename = test_data::path("tutorials/test_ship.hdb");
    input.mirror = true;
    input.use_encounter_period = true;
    const DiffractionForceModel force_model(input, BODY_NAME, env);
    double T = 64;
    // The wave reaches the calculation point H, 0.696 m forward of the body origin, with phase k.x.
    const double k = (2 * M_PI / T) * (2 * M_PI / T) / 9.81;
    const double kx_0 = k * 0.696;
    const double kx_30 = k * 0.696 * cos(30. * M_PI / 180);

    // Ship heading is always 0 (due North), encounter period varies with U and wave heading
    // Values from the force model are compared to values from the HDB data (amplitude and phase)

    // First battery of tests: wave direction=0° (due North)
    env = get_waves_env(T, 0.);

    // U=0, wave direction=0° -> encounter period = wave period = 64s, incidence = 0°
    states = get_states_with_forward_speed(0.);
    auto F = force_model.get_force(states, 0., env, {});
    ASSERT_NEAR(F.X(), 3.378373e3 * sin(kx_0 + 3.659612), 10);
    ASSERT_NEAR(F.Y(), 0, 10);
    ASSERT_NEAR(F.Z(), -3.282703e5 * sin(kx_0 + 3.207200), 20);
    ASSERT_NEAR(F.K(), 0, 10);
    ASSERT_NEAR(F.M(), -2.267054e6 * sin(kx_0 + 3.360059), 400);
    ASSERT_NEAR(F.N(), 0, 10);

    // U=48.763, wave direction=0°, wave period = 64s -> encounter period = 125s, incidence = 0°
    states = get_states_with_forward_speed(48.762833661758);
    F = force_model.get_force(states, 0., env, {});
    ASSERT_NEAR(F.X(), 9.472648e2 * sin(kx_0 + 3.760160), 10);
    ASSERT_NEAR(F.Y(), 0, 10);
    ASSERT_NEAR(F.Z(), -8.336677e4 * sin(kx_0 + 3.166933), 10);
    ASSERT_NEAR(F.K(), 0, 10);
    ASSERT_NEAR(F.M(), -5.817311e5 * sin(kx_0 + 3.396482), 110);
    ASSERT_NEAR(F.N(), 0, 10);

    // U=-1498.86, wave direction=0°, wave period = 64s -> encounter period = 4s, incidence = 0°
    states = get_states_with_forward_speed(-1498.8575920622336);
    F = force_model.get_force(states, 0., env, {});
    ASSERT_NEAR(F.X(), 5.084407e4 * sin(kx_0 + 0.435673), 20);
    ASSERT_NEAR(F.Y(), 0, 10);
    ASSERT_NEAR(F.Z(), -3.997774e5 * sin(kx_0 + 0.731876), 200);
    ASSERT_NEAR(F.K(), 0, 10);
    ASSERT_NEAR(F.M(), -3.209051e7 * sin(kx_0 + 0.735190), 15000);  // Still a small relative error
    ASSERT_NEAR(F.N(), 0, 10);

    // Second battery of tests: wave direction=-30° (North-West)
    env = get_waves_env(T, -30. * M_PI / 180);

    // U=0, wave direction=-30° -> encounter period = wave period = 64s, incidence = 30°
    states = get_states_with_forward_speed(0.);
    F = force_model.get_force(states, 0., env, {});
    ASSERT_NEAR(F.X(), 3.275670e3 * sin(kx_30 + 3.599672), 10);
    ASSERT_NEAR(F.Y(), -3.409648e4 * sin(kx_30 + -1.559212), 30);
    ASSERT_NEAR(F.Z(), -3.283568e5 * sin(kx_30 + 3.206843), 20);
    ASSERT_NEAR(F.K(), 1.685674e4 * sin(kx_30 + 1.435778), 10);
    ASSERT_NEAR(F.M(), -2.255748e6 * sin(kx_30 + 3.338858), 300);
    ASSERT_NEAR(F.N(), -4.594584e5 * sin(kx_30 + -1.482617), 300);

    // U=56.31, wave direction=-30°, wave period = 64s -> encounter period = 125s, incidence = 30°
    states = get_states_with_forward_speed(56.306470282129844);
    F = force_model.get_force(states, 0., env, {});
    ASSERT_NEAR(F.X(), 9.067188e2 * sin(kx_30 + 3.693859), 10);
    ASSERT_NEAR(F.Y(), -8.953133e3 * sin(kx_30 + -1.567771), 10);
    ASSERT_NEAR(F.Z(), -8.339660e4 * sin(kx_30 + 3.165882), 10);
    ASSERT_NEAR(F.K(), 4.420171e3 * sin(kx_30 + 1.535463), 10);
    ASSERT_NEAR(F.M(), -5.772251e5 * sin(kx_30 + 3.365563), 100);
    ASSERT_NEAR(F.N(), -1.199319e5 * sin(kx_30 + -1.547581), 100);

    // U=-1730.73, wave direction=-30°, wave period = 64s -> encounter period = 4s, incidence = 30°
    states = get_states_with_forward_speed(-1730.7316685080896);
    F = force_model.get_force(states, 0., env, {});
    ASSERT_NEAR(F.X(), 8.567009e4 * sin(kx_30 + 3.648122), 30);
    ASSERT_NEAR(F.Y(), -3.284304e5 * sin(kx_30 + 1.024846), 200);
    ASSERT_NEAR(F.Z(), -5.820626e5 * sin(kx_30 + 3.096606), 20);
    ASSERT_NEAR(F.K(), 1.460688e6 * sin(kx_30 + 0.903731), 700);
    ASSERT_NEAR(F.M(), -3.140660e7 * sin(kx_30 + 2.946067), 4000);   // Still a small relative error
    ASSERT_NEAR(F.N(), -2.301511e7 * sin(kx_30 + 0.986109), 12000);  // Still a small relative error
}

double small_relative_error(const double val);
double small_relative_error(const double val)
{
    const double eps = 1E-4;
    return std::max(eps, std::abs(val * eps));
}

TEST_F(DiffractionForceModelTest, precal_r_example)
{
    EnvironmentAndFrames env = get_waves_env(10.47198, 0.);
    BodyStates states;
    YamlRAO input;
    input.calculation_point = YamlCoordinates(0, 0, 0);
    input.precal_filename = test_data::path("tutorials/ONRT_SIMMAN.raodb.ini");
    input.mirror = true;
    input.use_encounter_period = true;
    const DiffractionForceModel force_model(input, BODY_NAME, env);
    double T = 10.47198;

    // Ship heading is always 0 (due North), encounter period varies with U and wave heading
    // Values from the force model are compared to values from the PRECAL_R data (amplitude and
    // phase)

    // First battery of tests: wave direction=-180° (due South)
    env = get_waves_env(T, -M_PI);

    // U=0, wave direction=-180° -> encounter period = wave period = 10.47198s (frequency = 0.6
    // rad/s => third line), incidence = 180°
    states = get_states_with_forward_speed(0.);
    auto F = force_model.get_force(states, 0., env, {});

    ASSERT_NEAR(
        F.X(),
        0.549354E+03 * 1e3 * sin(-(51.238937) * M_PI / 180.),
        small_relative_error(F.X()));
    ASSERT_NEAR(
        -F.Y(),
        0.187922E-02 * 1e3 * sin(-(-47.399357) * M_PI / 180.),
        small_relative_error(F.Y()));
    ASSERT_NEAR(
        -F.Z(),
        0.414623E+04 * 1e3 * sin(-(117.171936) * M_PI / 180.),
        small_relative_error(F.Z()));
    ASSERT_NEAR(
        F.K(),
        0.688938E-02 * 1e3 * sin(-(-73.747025) * M_PI / 180.),
        small_relative_error(F.K()));
    ASSERT_NEAR(
        -F.M(),
        0.197622E+06 * 1e3 * sin(-(55.770741) * M_PI / 180.),
        small_relative_error(F.M()));
    ASSERT_NEAR(
        -F.N(),
        0.418582E-01 * 1e3 * sin(-(66.399605) * M_PI / 180.),
        small_relative_error(F.N()));

    // U=-5.45, wave direction=-180°, wave period = 10.47198s -> encounter frequency = 0.4 rad/s =>
    // first line, incidence = 180°
    states = get_states_with_forward_speed(-5.45);
    F = force_model.get_force(states, 0., env, {});

    ASSERT_NEAR(
        F.X(),
        0.138050E+03 * 1e3 * sin(-(90.317017) * M_PI / 180.),
        small_relative_error(F.X()));
    ASSERT_NEAR(
        -F.Y(),
        0.117473E-02 * 1e3 * sin(-(-48.947906) * M_PI / 180.),
        small_relative_error(F.Y()));
    ASSERT_NEAR(
        -F.Z(),
        0.444391E+04 * 1e3 * sin(-(140.987823) * M_PI / 180.),
        small_relative_error(F.Z()));
    ASSERT_NEAR(
        F.K(),
        0.121499E-02 * 1e3 * sin(-(-77.528954) * M_PI / 180.),
        small_relative_error(F.K()));
    ASSERT_NEAR(
        -F.M(),
        0.692932E+05 * 1e3 * sin(-(100.971458) * M_PI / 180.),
        small_relative_error(F.M()));
    ASSERT_NEAR(
        -F.N(),
        0.883748E-02 * 1e3 * sin(-(-61.118809) * M_PI / 180.),
        small_relative_error(F.N()));

    // U=10.9, wave direction=-180°, wave period = 10.47198s -> encounter frequency = 1 rad/s =>
    // seventh line, incidence = 180°
    states = get_states_with_forward_speed(10.9);
    F = force_model.get_force(states, 0., env, {});
    ASSERT_NEAR(
        F.X(),
        0.248856E+03 * 1e3 * sin(-(-146.170074) * M_PI / 180.),
        small_relative_error(F.X()));
    ASSERT_NEAR(
        -F.Y(),
        0.205086E-03 * 1e3 * sin(-(-169.398438) * M_PI / 180.),
        small_relative_error(F.Y()));
    ASSERT_NEAR(
        -F.Z(),
        0.127826E+04 * 1e3 * sin(-(-114.645767) * M_PI / 180.),
        small_relative_error(F.Z()));
    ASSERT_NEAR(
        F.K(),
        0.191906E-02 * 1e3 * sin(-(63.095062) * M_PI / 180.),
        small_relative_error(F.K()));
    ASSERT_NEAR(
        -F.M(),
        0.911647E+05 * 1e3 * sin(-(-164.636292) * M_PI / 180.),
        small_relative_error(F.M()));
    ASSERT_NEAR(
        -F.N(),
        0.291656E-01 * 1e3 * sin(-(-50.890854) * M_PI / 180.),
        small_relative_error(F.N()));

    // Second battery of tests: wave direction=-90° (North-West)
    env = get_waves_env(T, -90. * M_PI / 180);

    // U=0, wave direction=-90° -> encounter period = wave period = 10.47198s (frequency = 0.6 rad/s
    // => third line), incidence = 90°
    states = get_states_with_forward_speed(0.);
    F = force_model.get_force(states, 0., env, {});
    // 0.114735E+03     164.462891
    ASSERT_NEAR(
        F.X(),
        0.114735E+03 * 1e3 * sin(-(164.462891) * M_PI / 180.),
        small_relative_error(F.X()));
    ASSERT_NEAR(
        -F.Y(),
        0.250271E+04 * 1e3 * sin(-(78.760712) * M_PI / 180.),
        small_relative_error(F.Y()));
    ASSERT_NEAR(
        -F.Z(),
        0.847017E+04 * 1e3 * sin(-(131.552856) * M_PI / 180.),
        small_relative_error(F.Z()));
    ASSERT_NEAR(
        F.K(),
        0.967723E+03 * 1e3 * sin(-(-128.995148) * M_PI / 180.),
        small_relative_error(F.K()));
    ASSERT_NEAR(
        -F.M(),
        0.611019E+05 * 1e3 * sin(-(138.192886) * M_PI / 180.),
        small_relative_error(F.M()));
    ASSERT_NEAR(
        -F.N(),
        0.400660E+05 * 1e3 * sin(-(84.480057) * M_PI / 180.),
        small_relative_error(F.N()));

    // U=10, wave direction=-90° -> encounter period = wave period = 15.70796s (frequency = 0.4
    // rad/s => first line), incidence = 90°
    env = get_waves_env(15.70796, -90. * M_PI / 180);
    states = get_states_with_forward_speed(10);
    F = force_model.get_force(states, 0., env, {});
    ASSERT_NEAR(
        F.X(),
        0.517219E+02 * 1e3 * sin(-(-175.715546) * M_PI / 180.),
        small_relative_error(F.X()));
    ASSERT_NEAR(
        -F.Y(),
        0.116960E+04 * 1e3 * sin(-(88.327232) * M_PI / 180.),
        small_relative_error(F.Y()));
    ASSERT_NEAR(
        -F.Z(),
        0.516786E+04 * 1e3 * sin(-(146.821213) * M_PI / 180.),
        small_relative_error(F.Z()));
    ASSERT_NEAR(
        F.K(),
        0.554469E+03 * 1e3 * sin(-(-94.531265) * M_PI / 180.),
        small_relative_error(F.K()));
    ASSERT_NEAR(
        -F.M(),
        0.355934E+05 * 1e3 * sin(-(150.882507) * M_PI / 180.),
        small_relative_error(F.M()));
    ASSERT_NEAR(
        -F.N(),
        0.167614E+05 * 1e3 * sin(-(89.216774) * M_PI / 180.),
        small_relative_error(F.N()));

    // U=-10, wave direction=-90° -> encounter period = wave period = 6.28319s (frequency = 1 rad/s
    // => seventh line), incidence = 90°
    env = get_waves_env(6.28319, -90. * M_PI / 180);
    states = get_states_with_forward_speed(-12.586);
    F = force_model.get_force(states, 0., env, {});
    ASSERT_NEAR(
        F.X(),
        0.175932E+03 * 1e3 * sin(-(163.390305) * M_PI / 180.),
        small_relative_error(F.X()));
    ASSERT_NEAR(
        -F.Y(),
        0.261594E+04 * 1e3 * sin(-(53.043697) * M_PI / 180.),
        small_relative_error(F.Y()));
    ASSERT_NEAR(
        -F.Z(),
        0.117765E+05 * 1e3 * sin(-(128.725204) * M_PI / 180.),
        small_relative_error(F.Z()));
    ASSERT_NEAR(
        F.K(),
        0.587610E+04 * 1e3 * sin(-(72.772514) * M_PI / 180.),
        small_relative_error(F.K()));
    ASSERT_NEAR(
        -F.M(),
        0.977144E+05 * 1e3 * sin(-(138.608902) * M_PI / 180.),
        small_relative_error(F.M()));
    ASSERT_NEAR(
        -F.N(),
        0.108441E+06 * 1e3 * sin(-(59.445541) * M_PI / 180.),
        small_relative_error(F.N()));
}
