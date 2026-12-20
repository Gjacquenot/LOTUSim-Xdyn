# xdyn seakeeping conventions and frame conversions

## Scope

xdyn works in one frame family, z down, and every external hydrodynamic database is converted into it once, at load time. This page lists each frame, each seakeeping model’s formula, and each conversion applied to AQUA+/PRECAL\_R data, with the source file that does it.

- Code: LOTUSim-Xdyn as of [PR #1](https://github.com/Gjacquenot/LOTUSim-Xdyn/pull/1), which fixes the radiation bugs listed at the end.
- Reference doc: the upstream French user documentation at commit e1389a47; its errors are corrected by `validation/conventions/doc_user_fr.patch`.
- Checks: `uv run --script validation/conventions/check_seakeeping_conventions.py` verifies the statements tagged with a check id (A1, B2…) using sympy, and parses the C++ for the signs the code uses. On the published upstream doc it reports 29 checks, 6 failing, all of them doc checks.

## Frames

Every frame xdyn uses internally is right-handed with z pointing down; only the hydrodynamic databases arrive z up.

| Frame | Origin | Axes | Where it appears |
| --- | --- | --- | --- |
| NED (reference) | fixed, on the mean free surface | x North, y East, z Down | positions, wave fields, current, `linear stiffness` forces |
| Body | chosen by the user, usually G or a hull point | x forward, y starboard, z down | velocities u v w p q r, wrenches, all 6×6 matrices |
| Local NED, NED(body) | body origin | parallel to NED | attitude, `linear hydrostatics` displacement |
| Mesh | the STL file’s origin | the STL file’s axes | placed by `position of body frame relative to mesh` |
| Hydrodynamic calculation point H | `hydrodynamic forces calculation point in body frame` | body axes | where radiation, diffraction and linear FK wrenches are applied |
| AQUA+ / PRECAL\_R database | the database’s reference point | x forward, y port, z up | HDB and PRECAL\_R files only |

The database frame maps to the body frame by a half turn about x, R\_X(π) = diag(1, −1, −1). It is a proper rotation, not a mirror, so cross products and moment signs survive it (check A1).

xdyn never moves a 6×6 matrix from one point to another: a matrix in the YAML or a database is used at the body origin as given, whatever its `frame` key says. The database’s reference point must therefore be the body origin, or the matrix must be transported beforehand (see the transport formula under Converting AQUA+/PRECAL\_R data).

## Attitude, states and the 6-DOF order

xdyn integrates a quaternion and reports Euler angles in the one convention it supports: intrinsic z, y′, x″ (yaw ψ, then pitch θ, then roll φ), ordered by angle.

```math
R_{\text{body}\to\text{NED}} = R_z(\psi)\,R_y(\theta)\,R_x(\phi)
```

- YAML: `rotations convention: [psi, theta', phi'']` (`xdyn/core/yaml2eigen.cpp`); any other entry of the 36-convention table is refused.
- State vector per body: x, y, z (NED), u, v, w, p, q, r (body), qr, qi, qj, qk (body to NED).
- 6-DOF index order everywhere (wrenches, 6×6 matrices, RAO rows): 1 X surge, 2 Y sway, 3 Z heave, 4 K roll, 5 M pitch, 6 N yaw. Code indices are 0 to 5.
- With z down, positive heave is downward, positive pitch is bow up and positive roll is starboard down.
- The upstream doc’s table of the 36 conventions mislabels rows 19–24 and 31–36 as Euler or Cardan; it is a label error only (check E1).

## Waves

The wave direction γ is the direction the waves travel toward, measured in NED from North toward East; the YAML key is `waves propagating to`. A wave with γ = 0 travels North.

For one component of amplitude a, circular frequency ω, wave number k, random phase θ and depth h (z down, `xdyn/wave_models/Airy.cpp`):

```math
S = k\,(x\cos\gamma + y\sin\gamma) - \omega t + \theta
```

```math
\Phi = -\frac{g a}{\omega}\,\frac{\cosh k(h-z)}{\cosh kh}\,\cos S \qquad \omega^2 = g k \tanh kh
```

| Quantity | Formula | Sign convention |
| --- | --- | --- |
| Elevation ζ (code output) | −a sin S | positive downward, like z |
| Elevation η (physical) | a sin S | positive upward: η = −ζ |
| Dynamic pressure | ρ g a cosh k(h−z)/cosh kh · sin S | positive under a crest |
| Orbital velocity u, v | (g k a/ω) cosh k(h−z)/cosh kh · sin S · (cos γ, sin γ) | along γ under a crest |
| Orbital velocity w | (g k a/ω) sinh k(h−z)/cosh kh · cos S | positive downward |

All four are consistent with Φ: ζ = (1/g) ∂Φ/∂t at z = 0, p = −ρ ∂Φ/∂t, and the velocity is ∇Φ (check B1). Crests travel along +γ (check B2). Stretching models change only the depth at which the cosh ratio is taken.

The heading of the waves relative to the ship is μ = γ − ψ, measured in the body frame from x toward starboard:

| μ | Sea state for the ship | Waves come from |
| --- | --- | --- |
| 0 | following seas | astern |
| 90° | beam seas | port |
| 180° | head seas | ahead |
| 270° | beam seas | starboard |

The upstream doc calls γ the direction waves come from and swaps the 90–180° and 270–360° rows of its heading table (checks B2, B3).

## Converting AQUA+/PRECAL\_R data to xdyn

Every database quantity goes through R\_X(π) = diag(1, −1, −1): components 2, 3, 5 and 6 change sign, components 1 and 4 keep theirs.

| Quantity | AQUA+ (x fwd, y port, z up) | xdyn (x fwd, y stbd, z down) | Check |
| --- | --- | --- | --- |
| Vector (point, velocity, force) | (a, b, c) | (a, −b, −c) | A1 |
| Wrench or 6-DOF motion | (X, Y, Z, K, M, N) | (X, −Y, −Z, K, −M, −N) | A1 |
| 6×6 matrix M (added mass, damping, stiffness) | M | Sᵀ M S, S = diag(1, −1, −1, 1, −1, −1) | A2 |
| Wave incidence | β = ψ − γ, from x toward port; 0 following, 180° head | μ = γ − ψ = −β | B4 |

For a 6×6 matrix the conversion flips exactly the 16 coefficients M\_ij where one index is in {1, 4} and the other in {2, 3, 5, 6}; for example A\_13, A\_15, A\_24, A\_34 and A\_46 change sign, and their transposes with them; A\_35, A\_26 and every diagonal term keep their sign.

```math
S = \operatorname{diag}(1,-1,-1,1,-1,-1), \qquad M_{\text{xdyn}} = S^{\mathsf T} M_{\text{AQUA+}}\, S
```

| Source | Where the conversion happens |
| --- | --- |
| YAML matrix with `convention z down: false` | `make_matrix6x6`, `xdyn/core/yaml2eigen.cpp` |
| HDB A(ω), B(ω), A∞ | `convert_matrices_from_aquaplus_to_xdyn_frame`, `xdyn/hydro_db/HDBParser.cpp` |
| PRECAL\_R A∞ | `PrecalParser::get_added_mass` |
| PRECAL\_R A(ω), B(ω) | `z_up_to_z_down_sign` in `PrecalParser.cpp` (added in PR #1; before it these were left z up) |
| RAO forces | `express_aquaplus_wrench_in_xdyn_coordinates`, `PhaseModuleRAOEvaluator.cpp`, at every time step |

### Moving a matrix to another point

xdyn does not do this, so a database computed at another reference point must be transported first. For a matrix known at A and wanted at B, with both frames’ axes related by R (identity when only the point changes) and S(AB) the cross-product matrix of the vector from A to B (check A3):

```math
T = \begin{pmatrix} R & S(\overrightarrow{AB})\,R \\ 0 & R \end{pmatrix}, \qquad M_B = T^{\mathsf T} M_A\, T
```

### Headings above 180°

A database that holds only β in \[0, 180°\] is extended with `mirror for 180 to 360`, using symmetry about the xz plane: RAO(β) = RAO(2π − β) with the moduli of Y, K and N negated, X, Z and M kept (check B5). The upstream doc does not say that Y, K and N flip.

## Hydrostatics and non-linear Froude-Krylov on the mesh

The mesh models need no conversion: they integrate pressure on the body’s own facets, in the body frame, with the facet normal n pointing out of the hull and depths taken along NED z (down).

| Model (YAML) | Elementary force on a wetted facet of area dS | Applied at |
| --- | --- | --- |
| `non-linear hydrostatic (fast)` | −ρ g z\_G n dS | the facet centroid |
| `non-linear hydrostatic (exact)` | −ρ g z\_G n dS | the facet’s centre of pressure |
| `non-linear Froude-Krylov` | −p\_dyn n dS | the facet centroid |

- z\_G is the facet centroid’s NED depth, tz + r31 x + r32 y + r33 z from the body’s pose (`SurfaceForceModel.hpp`); it is positive under the mean surface.
- The wetted part is cut at the wave surface ζ (z down), so a crest wets more of the hull while the hydrostatic pressure stays ρ g z\_G.
- p\_dyn comes from the wave model at the facet centroid, with the facet’s mean elevation for stretching; it is positive under a crest (see Waves).
- With n outward and z down, a submerged hull gets an upward (negative Z) buoyancy, and a crest at the bow pitches the bow up (positive M, since M = z X − x Z).

## Added mass

The added mass M\_A joins the rigid-body inertia in the total inertia matrix, Mrb + M\_A, and must reach it in xdyn’s z-down body frame whichever source supplies it.

| Source (under `added mass matrix at the center of gravity and projected in the body frame`) | Value used | Conversion |
| --- | --- | --- |
| `row 1` … `row 6` | as written | none by default; Sᵀ M S when `convention z down: false` |
| `from hdb: file.hdb` | A(ω) at the lowest period of the file, Tmin | Sᵀ M S, in `HDBParser.cpp` |
| `from raodb: file.raodb.h5` | A∞, `total_added_mass_matrix_inf_freq_U1_mu1` | Sᵀ M S, in `PrecalParser::get_added_mass` |

- The matrix is used as given, in body axes, at the point where xdyn writes the equations of motion; the key names that point the centre of gravity. Nothing transports it (see Frames).
- `added mass matrix at the center of buoyancy …` is an older key read as the same matrix.
- xdyn warns, without stopping, if M\_A is not symmetric or Mrb + M\_A is not positive definite (`BodyBuilder.cpp`).
- The radiation damping model does not reuse this matrix: it reads its own A from its `hdb` or `raodb` file (A at Tmin, or A∞). Point both at the same database so the inertia and the A Ls term agree.

## Radiation damping

The `radiation damping` model applies the memory part of the Cummins equation at the calculation point H, in body axes, from a retardation function computed once from B(ω) of an HDB or PRECAL\_R file (`RadiationDampingForceModel.cpp`).

```math
K_{ij}(t) = \frac{2}{\pi}\int_{\omega_{\min}}^{\omega_{\max}} B_{ij}(\omega)\cos(\omega t)\,d\omega \qquad B_{ij}(\omega) = \int_0^\infty K_{ij}(t)\cos(\omega t)\,dt
```

The pair is consistent (Ogilvie, check D5). With no forward speed correction the model returns:

```math
F_i(t) = -\sum_{j}\int_{\tau_{\min}}^{\tau_{\max}} K_{ij}(\tau)\,\dot X_{b,j}(t-\tau)\,d\tau
```

- Ẋ\_b = (u, v, w, p, q, r), the body velocities of the body origin; with `remove constant speed: true` their mean over τ\_max is subtracted first.
- B(ω) and A(ω) are converted to z down before K is built: HDB in `HDBParser.cpp`, PRECAL\_R by `z_up_to_z_down_sign` since PR #1.
- The wrench is applied at H = `calculation point in body frame` (x, y, z). Before PR #1 the code read y in place of z.

### Forward speed correction

With `forward speed correction: true` and mean speeds U (surge) and V (sway), xdyn uses the Bougis/strip-theory corrections. In z down:

| Column | Added mass A′ | Damping B′ |
| --- | --- | --- |
| 4 (roll) | A\_i4 + V/ω² B\_i3 | B\_i4 − V A\_i3 |
| 5 (pitch) | A\_i5 − U/ω² B\_i3 | B\_i5 + U A\_i3 |
| 6 (yaw) | A\_i6 + U/ω² B\_i2 − V/ω² B\_i1 | B\_i6 − U A\_i2 + V A\_i1 |

In matrix form these are A′ = A + B Ls/ω² and B′ = B − A Ls, with Ls(2,6) = U, Ls(3,5) = −U, Ls(1,6) = −V, Ls(3,4) = V (one-indexed; `get_Ls`). The same formulas hold z up, so they commute with the conversion (check D1).

```math
F = -\int K\,\dot X_b + A\,L_s\,\dot X_b, \qquad K = K_B - K_A L_s
```

K\_A is the retardation function of A(ω), and A is the database’s A at Tmin (HDB) or A∞ (PRECAL\_R). Before PR #1 columns 4 to 6 of K used the wrong signs, so a ship with speed got the wrong heave–pitch coupling (check D2, D4).

The upstream doc prints Ls with the opposite sign, writes B\_r0(V\_s) for B\_r(V\_s), and swaps Ẋ and Ẋ\_b (check D1, matrix form).

## Diffraction and linear Froude-Krylov RAO forces

The `diffraction` and `linear Froude-Krylov` models share one evaluator (`PhaseModuleRAOEvaluator.cpp`): they sum the RAO response of every wave component in the AQUA+ frame, then rotate the wrench into the body frame with R\_X(π).

For each degree of freedom i, with |R\_i| and φ\_i the RAO modulus and phase read from the database at period T and incidence β:

```math
F_i^{\text{AQUA+}}(t) = \sum_{\text{components}} |R_i(T,\beta)|\,a\,\sin\!\big(\mathbf k\cdot\mathbf x_H - \omega t + \theta - \varphi_i(T,\beta)\big)
```

```math
\tau_{\text{xdyn}} = \big(F_1,\,-F_2,\,-F_3,\,F_4,\,-F_5,\,-F_6\big)^{\text{AQUA+}}
```

- The phase φ is a lead on the upward elevation η = a sin(k·x − ωt + θ) at H.
- x\_H is the horizontal NED position of H; k = k (cos γ, sin γ); β = ψ − γ (see Converting AQUA+/PRECAL\_R data).
- The code accumulates w −= |R| a sin(… − φ), then negates X and K. Both steps together are the R\_X(π) above (check C1).
- Physical check on `big.hdb` at T = 125 s, a long wave where FK dominates: β = 0 gives an X phase of +π/2 and a Z phase near 0; β = 180° gives X at −π/2 and Z near 0.

| YAML key | Effect |
| --- | --- |
| `hdb: file.hdb` + `calculation point in body frame` | RAOs from the HDB, wrench applied at that point H |
| `raodb: file.raodb.h5` | RAOs from PRECAL\_R; H is the body origin (0, 0, 0) |
| `mirror for 180 to 360` | fills β in (180°, 360°) from 2π − β, flipping Y, K, N |
| `use encounter period` | interpolate at T\_e = 2π/(ω − V\_s·k) in place of 2π/ω |

V\_s is the ship’s horizontal velocity in NED. A component whose T\_e is negative (a ship overtaking the wave) adds no force and xdyn warns. The time phase stays ωt even with the encounter period, because the wave is evaluated at the moving point x\_H.

The upstream doc writes the RAO sum with a spurious leading minus in two formulas (check C2).

## Linear hydrostatics, stiffness, viscous damping and gRPC data

These models take their matrices from the YAML in xdyn’s z-down convention, but each mixes frames in its own way.

| Model (YAML) | Force | Displacement or velocity | Frame of the result, point |
| --- | --- | --- | --- |
| `linear hydrostatics` | −K (z − z\_eq, φ − φ\_eq, θ − θ\_eq), K 3×3 from `K row 1..3` | NED heave of the body origin and Euler angles | (0, 0, F1) and (F2, F3, 0) in body axes, at G |
| `linear stiffness` | −K X, K 6×6 from `stiffness matrix` | X = NED position and Euler angles, minus the optional `equilibrium position` | forces in NED, moments rotated to body axes, at the body origin |
| `linear damping` | −D W | W = (u, v, w) minus the current in body axes, then p, q, r | body axes, at the hydrodynamic calculation point H |
| `quadratic damping` | −D (\|W\| ∘ W), element-wise | as for linear damping | body axes, at H |

- The damping key reads `damping matrix at the center of gravity projected in the body frame`, yet the wrench is applied at H (`hydrodynamic forces calculation point in body frame`). Set H at G, or give D at H.
- Every YAML 6×6 matrix takes `convention z down: false` to be read z up and converted with Sᵀ M S.
- The linear hydrostatic K is 3×3 over heave, roll and pitch and has no conversion option: give it z down. A heave stiffness K11 > 0 pushes a body sunk too deep (z > z\_eq) upward.

### Potential-flow data sent to gRPC force models

A `grpc` force model given an `hdb` or `raodb` file receives `ResultsFromPotentialTheory` (`proto/force.proto`, filled by `xdyn/grpc/ToGRPC.cpp`). The fields arrive in two different frames:

| Field | Frame | Note |
| --- | --- | --- |
| `Ma` | xdyn, z down | A at Tmin for an HDB, A∞ for PRECAL\_R, although the proto comment says infinite frequency |
| `added_mass_coeff`, `radiation_damping_coeff` | xdyn, z down | PRECAL\_R values converted since PR #1 |
| diffraction and Froude-Krylov module and phase tables | AQUA+, z up | the model must apply R\_X(π) and β = ψ − γ itself |
| wave drift tables | AQUA+, z up | as for the RAO tables |

States in every proto message follow the xdyn state vector: x, y, z in NED, u to r in body axes, quaternion from NED to body.

## Physical checks of a database in xdyn's frame

A database read the way xdyn reads it must meet a few limits that hold whatever code produced it. `check_hydrodb_physics.py` turns an HDB or PRECAL\_R file into xdyn's body frame (R\_X(π), μ = −β) and checks them:

```bash
uv run --script validation/conventions/check_hydrodb_physics.py test_data/tutorials/big.hdb
```

It exits with 1 on a failure. WARN marks limits that good data can miss, such as Haskind at periods too short for the mesh. `--length`, `--depth`, `--rho`, `--g` and `--kl-max` override the defaults: L from √(12 C55/C33), deep water, 1025 kg/m³, 9.81 m/s², kL ≤ 0.1.

Every value below is in xdyn's body frame (x forward, y starboard, z down), per metre of wave amplitude. Phases are φ in |R| a sin(k·x − ωt + θ − φ), so the upward elevation η has φ = 0. μ = γ − ψ is measured from x toward starboard; k = ω²/g in deep water.

### Long waves, ω → 0

These need a period with kL ≪ 1 (the script uses kL ≤ 0.1), and a freely floating body. In a long wave the hull rises and tilts with the surface, and the loads are hydrostatic.

| Quantity | Modulus | Phase φ | Why | Check |
| --- | --- | --- | --- | --- |
| Froude-Krylov Z | C33 = ρ g Awp | 180° | the wave lifts the hull like a sinkage −η | L1 |
| Froude-Krylov M | \|C53\| (+ C55 k) | 180° if C53 > 0 | the same lift acting at the centre of flotation | L2 |
| Froude-Krylov X | m g k \|cos μ\| | +90° if cos μ > 0, else −90° | −ρ g ∇ ∂η/∂x on the displaced volume | L3 |
| Froude-Krylov Y | m g k \|sin μ\| | +90° if sin μ > 0, else −90° | −ρ g ∇ ∂η/∂y | L3 |
| Diffraction Z | → 0 against Froude-Krylov Z | | ω² A33 ≪ C33 | L4 |
| Diffraction X, Y | \|ω² (A ξ)\_i\| | that of −ω² (A ξ)\_i | added-mass reaction to the fluid's acceleration | L5 |
| Surge motion | \|cos μ\| | −90° if cos μ > 0 | the hull follows the orbital motion | L6 |
| Sway motion | \|sin μ\| | −90° if sin μ > 0 | as surge | L6 |
| Heave motion | 1 | 180° | z down follows −η | L6 |
| Roll motion | k \|sin μ\| rad/m | +90° if sin μ > 0 | φ = −∂η/∂y, starboard down | L6 |
| Pitch motion | k \|cos μ\| rad/m | −90° if cos μ > 0 | θ = ∂η/∂x, bow up | L6 |
| Damping B\_ii | → 0 | | no wave is radiated | R9 |

ξ = (i cos μ, i sin μ, −1, −i k sin μ, i k cos μ, 0) is the long-wave motion above, written as complex amplitudes c = \|R\| e^(−iφ). Surge diffraction is not A11/m times the Froude-Krylov force: A13 times the vertical acceleration is as large, and it moves the phase by about 55° on big.hdb.

### Short waves, ω → ∞

| Quantity | Limit | Check |
| --- | --- | --- |
| A(ω) | → A∞ (PRECAL\_R only; an HDB holds no A∞), symmetric, positive diagonal, same units as A(ω) | I1, I2, I3, I6 |
| B(ω) | → 0 | I4 |
| Froude-Krylov, diffraction, excitation | → 0 | I5 |
| Mean drift | along the propagation, F\_x cos μ + F\_y sin μ ≥ 0 | D1 |

### At every frequency

| Relation | Check |
| --- | --- |
| A and B symmetric (zero speed only) | R1, R2 |
| B\_ii ≥ 0 and B positive semi-definite (the hull cannot gain energy) | R3, R4 |
| A11, A22, A44, A66 > 0 | R5 |
| Hull symmetric about xz: no coupling between (X, Z, M) and (Y, K, N) | R6 |
| Excitation = Froude-Krylov + diffraction | E1 |
| Haskind, deep water: B\_jj = ω³/(4π ρ g³) ∫₀^2π \|F\_j(β)\|² dβ | H1 |

Haskind ties the excitation modulus to the damping without any phase or frame convention, so it catches a scale error in either. The script needs headings 0 to 180° and doubles the integral by symmetry.

### Positions to compare with the hull drawing

| Quantity | xdyn formula | Check |
| --- | --- | --- |
| Centre of gravity | x = M26/m, y = M34/m, z = M15/m | G3 |
| Centre of flotation | x = −C35/C33, y = C34/C33 | G5 |
| Metacentric heights | GM\_T = C44/(m g), GM\_L = C55/(m g) | G8 |
| Centre of the sway added mass | x = A26/A22, z = −A24/A22 | R7 |
| Centre of the heave added mass | x = −A35/A33 | R8 |

A sign error between frames moves these points to the wrong side: a z above the waterline, or the centre of flotation and the heave added mass on opposite sides of midship.

### Results on the repository's databases

| File | Long waves | Result |
| --- | --- | --- |
| `test_data/tutorials/big.hdb` | T = 125 s, kL = 0.03 | every limit met within 0.3 % (5 % for FK M); Haskind within 2 % for T ≥ 5.3 s and 10 % for T ≥ 4.9 s, off at 3.5 to 4.7 s |
| `test_data/tutorials/test_ship.hdb` | T = 125 s, kL = 0.03 | every limit met but one: the sway motion at β = 30° has modulus 0.28 where 0.5 is expected (phases fixed in PR #1, see below) |
| `test_data/hdb/*.hdb`, `validation/test_ship.hdb` | none, kL ≥ 0.11 (the `test_ship.hdb` there is a 19 m ship, another hull) | radiation and drift checks pass; long-wave limits not checked |
| `test_data/tutorials/ONRT_SIMMAN.raodb.ini` | none, kL = 2 | radiation, A∞, excitation sum and drift pass; long-wave limits not checked |
| `test_data/precal/precal_with_si_unit.raodb.ini` | none | I6 warns: the fixture relabels kN values as N, so A(ω) is 1000 times smaller than A∞ |

`test_data/tutorials/test_ship.hdb` stored φ\_file = −φ − 90°, that is F = \|R\| a cos(ωt − k·x − θ − φ\_file), while xdyn reads sin(k·x − ωt + θ − φ). Its moduli and its frame were right. PR #1 rewrote its Froude-Krylov, diffraction and motion phases as φ = −φ\_file − π/2, left unwrapped: xdyn interpolates phases linearly, so wrapping would add 2π jumps between neighbouring periods or headings. The sway motion modulus left over does not reach xdyn, which reads no motion RAO.

## Summary and pitfalls

Only data from AQUA+/PRECAL\_R databases, and YAML matrices marked `convention z down: false`, need a frame change; everything else is z down from the start.

| Model | Input frame | Conversion | Applied at |
| --- | --- | --- | --- |
| non-linear hydrostatic, non-linear FK | mesh, NED | none | facets |
| added mass | YAML, HDB, PRECAL\_R | Sᵀ M S for databases | equations-of-motion point |
| radiation damping | HDB, PRECAL\_R | Sᵀ M S on A(ω), B(ω), A | H |
| diffraction, linear FK | HDB, PRECAL\_R RAOs | R\_X(π) on the summed wrench; β = ψ − γ | H (HDB) or body origin (PRECAL\_R) |
| linear and quadratic damping | YAML | optional Sᵀ M S | H |
| linear stiffness | YAML | optional Sᵀ M S | body origin, forces in NED |
| linear hydrostatics | YAML | none | G |
| gRPC potential-flow data | HDB, PRECAL\_R | matrices z down, RAO and drift tables left z up | the gRPC model’s choice |

### Code bugs fixed in PR #1

| File | Bug | Effect |
| --- | --- | --- |
| `RadiationDampingForceModel.cpp` | calculation point z read from y | radiation moments wrong whenever H has y ≠ z |
| `RadiationDampingForceModel.cpp` | signs of K columns 4–6 in the forward speed correction | wrong heave–pitch and roll couplings at speed |
| `PrecalParser.cpp` | A(ω), B(ω) left z up while A∞ was converted | 16 coefficients of each matrix with the wrong sign, in radiation and gRPC |
| `WaveDirectionalSpreading.hpp`, `DiracDirectionalSpreading.hpp`, Python docstring | γ described as coming from | doc only |
| `test_data/tutorials/test_ship.hdb` | phases in a cos(ωt − φ) convention | tutorial 8's diffraction force had the wrong phase |

### Upstream doc errors (corrected by `doc_user_fr.patch`)

- γ called “direction de provenance”; it is the direction waves travel to (B2).
- Heading table: the 90–180° and 270–360° rows swapped (B3).
- Claims the wave potential is the same in xdyn and AQUA+; the z axes differ (B6).
- RAO sum written with a spurious leading minus, twice (C2).
- L\_s printed with the wrong sign, B\_r0(V\_s) typo, Ẋ and Ẋ\_b swapped (D1).
- Mirror for 180–360° does not say Y, K and N flip (B5).
- Euler/Cardan labels wrong on rows 19–24 and 31–36 of the convention table (E1).

### Open questions

- Radiation uses the body-origin velocities while applying its wrench at H; if H is not the origin, the velocities should be transported to H.
