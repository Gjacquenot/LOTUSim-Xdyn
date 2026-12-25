# Modelling a 10 m planing USV in xdyn

The model is built in four steps, each a scenario you can run:

1. [Manoeuvring](#1-manoeuvring): the hull alone, in calm water.
2. [Seakeeping](#2-seakeeping): the same hull in waves.
3. [Actuators](#3-actuators): a water jet in place of the force that pushed it.
4. [Controller](#4-controller): speed and heading hold.

Nothing here has been compared with trials of a real craft. Each step lists what is assumed.

## The craft

| | |
|---|---|
| Hull | hard chine, `test_data/tutorials/planing_usv.stl` |
| Length | 10 m |
| Beam at the chine, deadrise | 2.5 m, 18° |
| Mass | 4500 kg |
| Radii of gyration (roll, pitch, yaw) | 1.0, 2.5, 2.5 m |
| Centre of gravity | 3.5 m ahead of the transom, 0.7 m above the keel |

Axes are xdyn's: NED for the world, and for the body x forward, y to starboard, z down, with its origin at the centre of gravity. A positive yaw rate turns to starboard, and a positive roll puts the starboard side down.

## Before you start

In `nix develop`, build xdyn and the gRPC stubs, then let [`tools/capytaine_seakeeping.py`](../../../tools/capytaine_seakeeping.py) write the mesh (`hull.stl`) and the hydrodynamic data (`hull.hdb`), from the repository's root:

```bash
mise run zig:build
```

```bash
mise run grpc:stubs
```

```bash
uv run --script tools/capytaine_seakeeping.py build/usv --speeds
```

Save the scenarios below in `build/usv/`. The force models are Python servers that xdyn calls over gRPC. Start the ones a step needs, each in its own terminal, from `xdyn_grpc/`:

```bash
uv run python examples/force/savitsky_planing.py    # port 9002, steps 1 to 4
```

```bash
uv run python examples/force/hull_manoeuvring.py    # port 9005, steps 1 to 4
```

```bash
uv run python examples/force/water_jet.py           # port 9004, steps 3 and 4
```

Then run a scenario from `build/usv/`:

```bash
../x86_64-linux-gnu/bin/xdyn step1.yml --dt 0.05 --tend 60 -o step1.csv
```

## 1. Manoeuvring

The hull runs in calm water. A constant force along its axis pushes it at 20 knots, and a constant yaw moment turns it, so there is nothing to model but the hull.

### What acts on it

| Force | xdyn model |
|---|---|
| Weight and buoyancy | `gravity`, `non-linear hydrostatic (fast)` |
| Planing lift, friction, transom pitch damping | gRPC, [`savitsky_planing.py`](../force/savitsky_planing.py) |
| The rest of the calm-water resistance, and air drag | `resistance curve` |
| Sway force, yaw and roll moments | gRPC, [`hull_manoeuvring.py`](../force/hull_manoeuvring.py) |
| Viscous roll damping | `linear damping` |

**Planing** follows Savitsky (1964): lift and centre of pressure from the running trim, draught and speed. With `lift: dynamic` the buoyancy stays with the mesh and the model adds only the speed-dependent lift. That leaves less drag than Savitsky's full method, and the resistance curve makes up the difference.

**Sway, yaw and roll** depend on the immersed depth `d(x)` along the keel, so they change as the hull rises on the plane or trims. A section moving sideways at `w = v + r x - p z` has the added mass of a flat plate as deep, `a(x) = 2 ρ d² / π`. With the transom at `x_T`:

```text
cross-flow drag     dY = -1/2 ρ Cd d w |w| dx        over the whole keel
transom lift        Y  = -u a_T w_T
surge in a turn     X  =  r ∫ a w dx
yaw, slender body   N  = -u (x_T a_T w_T + ∫ a w dx)
```

The transom lift is what keeps the course. The integral in `N` is the Munk moment, which works against it.

The side force acts where the pressure normal to the V bottom crosses the centre plane, `d / (2 sin² β)` above the keel below the chine. That is above the centre of gravity, so the hull leans into a turn.

The added mass matrix holds the inertia the water adds to the hull. It comes from Capytaine, and xdyn applies it to the accelerations only.

### Scenario

Save as `build/usv/step1.yml`:

```yaml
rotations convention: [psi, theta', phi'']

environmental constants:
    g: {value: 9.81, unit: m/s^2}
    rho: {value: 1025, unit: kg/m^3}
    nu: {value: 1.18e-6, unit: m^2/s}
environment models:
  - model: no waves
    constant sea elevation in NED frame: {value: 0, unit: m}

bodies:
  - name: usv
    mesh: hull.stl
    position of body frame relative to mesh:
        frame: mesh
        x: {value: 3.5, unit: m}
        y: {value: 0, unit: m}
        z: {value: -0.7, unit: m}
        phi: {value: 0, unit: rad}
        theta: {value: 0, unit: rad}
        psi: {value: 0, unit: rad}
    # Under way at 20 knots, at the height and trim the hull settles to.
    initial position of body frame relative to NED:
        frame: NED
        x: {value: 0, unit: m}
        y: {value: 0, unit: m}
        z: {value: -0.3595, unit: m}
        phi: {value: 0, unit: rad}
        theta: {value: 0.05566, unit: rad}
        psi: {value: 1.5707963, unit: rad}
    initial velocity of body frame relative to NED:
        frame: usv
        u: {value: 10.2889, unit: m/s}
        v: {value: 0, unit: m/s}
        w: {value: 0.5733, unit: m/s}    # u tan(trim): no vertical velocity
        p: {value: 0, unit: rad/s}
        q: {value: 0, unit: rad/s}
        r: {value: 0, unit: rad/s}
    dynamics:
        hydrodynamic forces calculation point in body frame:
            x: {value: 0, unit: m}
            y: {value: 0, unit: m}
            z: {value: 0, unit: m}
        centre of inertia:
            frame: usv
            x: {value: 0, unit: m}
            y: {value: 0, unit: m}
            z: {value: 0, unit: m}
        rigid body inertia matrix at the center of gravity and projected in the body frame:
            row 1: [4500, 0, 0, 0, 0, 0]
            row 2: [0, 4500, 0, 0, 0, 0]
            row 3: [0, 0, 4500, 0, 0, 0]
            row 4: [0, 0, 0, 4500, 0, 0]
            row 5: [0, 0, 0, 0, 28125, 0]
            row 6: [0, 0, 0, 0, 0, 28125]
        added mass matrix at the center of gravity and projected in the body frame:
            row 1: [124.762, 0.00791022, 90.1778, 0.0187026, -846.871, -0.0848503]
            row 2: [0.00791022, 878.349, -0.0888693, 1212.91, 0.338245, 176.397]
            row 3: [90.1778, -0.0888693, 15588.4, -0.181853, -5784.7, -0.580053]
            row 4: [0.0187026, 1212.91, -0.181853, 2221.4, 0.677209, 35.5879]
            row 5: [-846.871, 0.338245, -5784.7, 0.677209, 67386.7, 0.193476]
            row 6: [-0.0848503, 176.397, -0.580053, 35.5879, 0.193476, 4141.74]
    external forces:
      - model: gravity
      - model: non-linear hydrostatic (fast)
      - model: linear damping
        damping matrix at the center of gravity projected in the body frame:
            frame: usv
            row 1: [0, 0, 0, 0, 0, 0]
            row 2: [0, 0, 0, 0, 0, 0]
            row 3: [0, 0, 0, 0, 0, 0]
            row 4: [0, 0, 0, 3318.93, 0, 0]
            row 5: [0, 0, 0, 0, 0, 0]
            row 6: [0, 0, 0, 0, 0, 0]
      - model: grpc
        name: planing
        url: localhost:9002
        beam: {value: 2.5, unit: m}
        deadrise: {value: 18, unit: deg}
        transom keel point in body frame:
            x: {value: -3.5, unit: m}
            y: {value: 0, unit: m}
            z: {value: 0.7, unit: m}
        keel inclination: {value: 0, unit: deg}
        maximum wetted length: {value: 10, unit: m}
        lift: dynamic
        water density: {value: 1025, unit: kg/m^3}
        kinematic viscosity: {value: 1.18e-6, unit: m^2/s}
        gravity: {value: 9.81, unit: m/s^2}
      - model: resistance curve
        speed: {unit: m/s, values: [0, 5.1444, 7.7167, 10.2889, 12.8611, 15.4333, 18.0056]}
        resistance: {unit: N, values: [0, 2759, 3201, 2460, 1627, 1060, 756]}
      - model: grpc
        name: manoeuvring
        url: localhost:9005
        keel line in body frame:           # from the transom forwards, as in the mesh
            x: {values: [-3.5, -2.5, -1.5, -0.5, 0.5, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5], unit: m}
            z: {values: [0.7, 0.7, 0.7, 0.7, 0.7, 0.7, 0.699, 0.678, 0.597, 0.418, 0.1], unit: m}
        beam: {value: 2.5, unit: m}
        deadrise: {value: 18, unit: deg}
        cross-flow drag coefficient: 1.0
        water density: {value: 1025, unit: kg/m^3}
      - model: constant force
        frame: usv
        x: {value: 0, unit: m}
        y: {value: 0, unit: m}
        z: {value: 0, unit: m}
        X: {value: 6082, unit: N}          # holds 20 knots going straight, east
        Y: {value: 0, unit: N}
        Z: {value: 0, unit: N}
        K: {value: 0, unit: N*m}
        M: {value: 0, unit: N*m}
        N: {value: 4000, unit: N*m}        # turns to starboard; 0 to run straight
```

Plot `x` against `y` for the path, and `v`, `r`, `phi` and `u` for the drift, the yaw rate, the heel and the speed lost.

### Assumed

- The cross-flow drag coefficient, 1.0. It is the first thing to tune against a turning trial.
- A section is a flat plate for its added mass and drag. Deadrise only sets the height of the side force.
- Both models take the immersed depth along the keel alone, and mean little past some 30° of heel.
- Savitsky's fit covers trims of 2° to 15°. At 10 knots this hull trims less.
- Going astern, only the cross-flow drag acts. Currents are ignored.

## 2. Seakeeping

Waves are added to step 1. The wave forces and the wave-making damping come from linear potential flow, solved by Capytaine for the hull at rest.

| Force | xdyn model | How |
|---|---|---|
| Buoyancy | `non-linear hydrostatic (fast)` | on the wetted mesh of each instant |
| Pressure of the incoming wave | `non-linear Froude-Krylov` | on the wetted mesh of each instant |
| Wave scattered by the hull | `diffraction` | linear, from `hull.hdb` |
| Waves made by the hull's motion | `radiation damping` | memory function of the damping in `hull.hdb` |
| Added resistance | `resistance curve` | Savitsky and Brown (1976), added to the calm-water curve |

The planing and manoeuvring models read the elevation of the water too.

### Changes to the scenario

Copy `step1.yml` to `step2.yml`. Replace `environment models` with a JONSWAP sea state 2, travelling towards -45°:

```yaml
environment models:
  - model: waves
    discretization:
       n: 64
       omega min: {value: 0.9425, unit: rad/s}
       omega max: {value: 6.2832, unit: rad/s}
       energy fraction: 0.999
    spectra:
      - model: airy
        depth: {value: 100, unit: m}
        seed of the random data generator: 1
        stretching:
          delta: 1
          h: {unit: m, value: 0}
        directional spreading:
           type: dirac
           waves propagating to: {value: -45, unit: deg}
        spectral density:
           type: jonswap
           Hs: {value: 0.3, unit: m}
           Tp: {value: 4.0, unit: s}
           gamma: 3.3
```

Replace the `resistance curve` entry with the one that includes the added resistance of this sea:

```yaml
      - model: resistance curve
        speed: {unit: m/s, values: [0, 5.1444, 7.7167, 10.2889, 12.8611, 15.4333, 18.0056]}
        resistance: {unit: N, values: [0, 3537, 4379, 3497, 2757, 2324, 1927]}
```

And add these three entries under `external forces`:

```yaml
      - model: non-linear Froude-Krylov
      - model: diffraction
        hdb: hull.hdb
        calculation point in body frame:
            x: {value: 0, unit: m}
            y: {value: 0, unit: m}
            z: {value: 0, unit: m}
        mirror for 180 to 360: true
      - model: radiation damping
        hdb: hull.hdb
        type of quadrature for cos transform: simpson
        type of quadrature for convolution: simpson
        nb of points for retardation function discretization: 100
        omega min: {value: 0, unit: rad/s}
        omega max: {value: 8.8, unit: rad/s}
        tau min: {value: 0.001, unit: s}
        tau max: {value: 8, unit: s}
        output Br and K: false
        remove constant speed: true    # the coefficients are those of a hull at rest
        calculation point in body frame:
            x: {value: 0, unit: m}
            y: {value: 0, unit: m}
            z: {value: 0, unit: m}
```

`z`, `theta` and `phi` are the heave, pitch and roll. To see the hull's response to the sea alone, set the yaw moment `N` to 0. The constant force then no longer holds 20 knots, and the hull slows to about 13. With nothing steering it, it also loses its heading, by some 90° after a minute.

### Assumed

- Linear potential flow at zero forward speed, used under way. There is no slamming.
- Savitsky's forces are added to it, a sum that nothing has validated. Heave and pitch damping may overlap.
- The added resistance comes from tests in head seas. Leave it out for seas from abaft the beam.
- The orbital velocity of the waves is not seen by the planing and manoeuvring models.
- A hull thrown clear of the water may not come back, as the linear forces keep acting on it.

To check the data of a new hull against the frequency domain, run the script with `--xdyn` and `--check`.

## 3. Actuators

A steerable water jet replaces the constant force. Its model is [`water_jet.py`](../force/water_jet.py).

**Pump and duct.** The impeller follows a straight head-flow curve with the affinity laws, with `n` in revolutions per second and `D` the inlet diameter. The flow `Q` is what this head drives from the inflow speed `V_in`, the hull's surge speed less the wake, to the jet speed `V_jet = Q / A_nozzle`:

```text
pump    g H = head (n D)² - slope Q n / D
duct    g H = (1 + nozzle loss) V_jet² / 2 - (1 - inlet loss) V_in² / 2
```

**Forces.** The hull gets `ρ Q V_jet` against the deflected jet, at the nozzle. At the intake it loses the momentum of the water taken in, along its axis and sideways. So thrust falls with speed, steering comes from the jet alone, and the intake resists drift.

**Response.** The shaft follows its command as a first-order lag, here 1 s, and the nozzle turns at 25°/s at most, up to 27°. Out of the water the intake draws air, and thrust fades to nothing.

| Command | Unit | Meaning |
|---|---|---|
| `water jet(rpm)` | rad/s, despite the name | shaft speed, added to that of the `cruise point` |
| `water jet(nozzle)` | rad | deflection, positive to turn to starboard |

### Changes to the scenario

Copy `step2.yml` to `step3.yml`. Replace the `constant force` entry with the jet:

```yaml
      - model: grpc
        name: water jet
        url: localhost:9004
        inlet diameter: {value: 0.30, unit: m}
        nozzle diameter: {value: 0.18, unit: m}
        pump head coefficient: 4.0
        pump head slope: 2.5
        pump efficiency: 0.85
        wake fraction: 0.05
        inlet loss: 0.2
        nozzle loss: 0.02
        maximum shaft speed: {value: 260, unit: rad/s}
        maximum nozzle angle: {value: 27, unit: deg}
        engine time constant: {value: 1.0, unit: s}
        nozzle rate: {value: 25, unit: deg/s}
        cruise point:                  # an `rpm` of 0 gives this thrust at this speed
            speed: {value: 10.2889, unit: m/s}
            thrust: {value: 6082, unit: N}
        intake position in body frame:
            x: {value: -2.7, unit: m}
            y: {value: 0, unit: m}
            z: {value: 0.7, unit: m}
        nozzle position in body frame:
            x: {value: -3.5, unit: m}
            y: {value: 0, unit: m}
            z: {value: 0.5, unit: m}
        water density: {value: 1025, unit: kg/m^3}
```

Then command it in open loop, at the end of the file: cruise shaft speed, and 10° of nozzle after 10 s.

```yaml
commands:
  - name: water jet
    t: [0, 10, 10.001, 1000]
    rpm: {unit: rad/s, values: [0, 0, 0, 0]}
    nozzle: {unit: deg, values: [0, 0, 10, 10]}
```

The model reports `jet_thrust`, `jet_power`, `jet_shaft_speed`, `jet_nozzle_angle` and `jet_intake_depth`, among others.

### Assumed

- The pump is made up to suit this hull. Take the coefficients, diameters and positions from the maker's figures.
- The engine lag and the steering rate. At 30 knots they shape the zig-zag results.
- No cavitation limit and no engine torque: the shaft does not race when the pump draws air.

## 4. Controller

Two of xdyn's PID controllers drive the jet: the surge speed `u` sets the shaft speed, and the heading `psi` sets the nozzle.

```text
e = setpoint - measure
command = Kp e + Ki ∫ e dt + Kd de/dt        every dt
```

| Loop | Measure | Command | Kp | Ki | Kd |
|---|---|---|---|---|---|
| Speed | `u` | `water jet(rpm)` | 35 | 5 | 0 |
| Heading | `psi` | `water jet(nozzle)` | 0.6 | 0.05 | 0.8 |

### Changes to the scenario

Copy `step3.yml` to `step4.yml`, and replace the whole `commands` block with setpoints and controllers. This holds 20 knots and turns from east to 120°:

```yaml
setpoints:
  - t: [0]
    u_co: {unit: m/s, values: [10.2889]}
    psi_co: {unit: deg, values: [120]}
controllers:
  - type: PID
    name: speed
    dt: 0.1
    setpoint: u_co
    state weights:
        u: 1
    command: water jet(rpm)
    gains: {Kp: 35, Ki: 5, Kd: 0}
  - type: PID
    name: heading
    dt: 0.1
    setpoint: psi_co
    state weights:
        psi: 1
    command: water jet(nozzle)
    gains: {Kp: 0.6, Ki: 0.05, Kd: 0.8}
```

### Zig-zag

For a manoeuvring test the steering comes from [`zigzag.py`](../controller/zigzag.py) a gRPC controller that reverses the nozzle each time the heading has changed by a set angle. Start it with `uv run python examples/controller/zigzag.py` (port 9006). Zig-zags are run in calm water: copy `step1.yml` to `zigzag.yml`, replace the `constant force` entry with the jet of step 3, and end the file with:

```yaml
commands:
  - name: water jet
    t: [0, 1000]
    rpm: {unit: rad/s, values: [0, 0]}
controllers:
  - type: grpc
    name: zig-zag
    url: localhost:9006
    dt: 0.05
    command: water jet(nozzle)
    nozzle angle: {value: 10, unit: deg}
    heading change: {value: 10, unit: deg}
    start: {value: 10, unit: s}
```

One server holds one zig-zag: give each simulation run at the same time its own port.

### Limits

- The gains were tuned on this model, around these speeds. Tune them again for a real craft.
- The PID has no anti-windup, and the jet clips what it asks for.
- It takes the plain difference of the headings, which jumps at ±180°. Keep setpoints within ±150°.

## Running them all

`tools/capytaine_seakeeping.py` does the four steps for a range of speeds and sea states. It tows the hull to get the resistance curves, starts its own servers (stop yours first), and writes the scenarios, their results and summaries:

```bash
uv run --script tools/capytaine_seakeeping.py build/usv --xdyn build/x86_64-linux-gnu/bin/xdyn
```

| Runs | What |
|---|---|
| `sea_state`, `heading_keeping_*` | the hull at zero speed in waves, free or keeping its heading |
| `thrust_*` | constant thrust, in calm water and sea states 2 and 3 |
| `jet_*` | water jet with speed and heading control, same seas |
| `turn_*` | turning circles |
| `zigzag_*` | 10/10 and 20/20 zig-zags, drawn in `zigzags.png` |

`--runs 'turn_*'` picks some of them, and `--help` lists what can be changed: mass, centre of gravity, hull, speeds, sea states, engine lag and nozzle rate. The keel line is read from the mesh.

The models are tested in `xdyn_grpc/tests/`, without xdyn and through it.
