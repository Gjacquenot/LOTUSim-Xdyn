#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.10"
# dependencies = ["sympy>=1.12"]
# ///
"""Symbolic checks of the frame and sign conventions of xdyn's seakeeping models.

xdyn works in NED with a body frame x forward, y starboard, z down. The
hydrodynamic databases (AQUA+ HDB, PRECAL_R) use x forward, y port, z up.
Each check states the convention it relies on, derives the expected result
with sympy, and compares it with what the documentation or the C++ code does.
A check that reads the C++ sources is skipped when the sources are not found.

The documentation checks encode the published documentation of the original
xdyn, doc/user_fr at gitlab.com/sirehna_naval_group/sirehna/xdyn commit
e1389a47, and keep failing until it changes. doc_user_fr.patch, next to this
script, corrects every error they report; it applies with `git apply` at the
root of that repository.

    uv run --script validation/conventions/check_seakeeping_conventions.py

The exit code is the number of failed checks.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import sympy as sp

REPO = Path(__file__).resolve().parents[2]
RESULTS: list[tuple[str, str, str]] = []


def report(name: str, ok: bool | None, detail: str = "") -> None:
    status = {True: "PASS", False: "FAIL", None: "SKIP"}[ok]
    RESULTS.append((status, name, detail))
    print(f"[{status}] {name}")
    for line in detail.strip().splitlines():
        print(f"         {line}")


def is_zero(expr) -> bool:
    if isinstance(expr, sp.MatrixBase):
        return all(is_zero(e) for e in expr)
    return sp.simplify(sp.expand_trig(sp.expand(expr))) == 0


def source(relpath: str) -> str | None:
    p = REPO / relpath
    return p.read_text() if p.exists() else None


# ---------------------------------------------------------------------------
# Elementary rotations, as written in reperes_et_conventions.md
# ---------------------------------------------------------------------------
def Rx(a):
    return sp.Matrix([[1, 0, 0], [0, sp.cos(a), -sp.sin(a)], [0, sp.sin(a), sp.cos(a)]])


def Ry(a):
    return sp.Matrix([[sp.cos(a), 0, sp.sin(a)], [0, 1, 0], [-sp.sin(a), 0, sp.cos(a)]])


def Rz(a):
    return sp.Matrix([[sp.cos(a), -sp.sin(a), 0], [sp.sin(a), sp.cos(a), 0], [0, 0, 1]])


def skew(v):
    return sp.Matrix([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def blockdiag(R):
    Z = sp.zeros(3)
    return sp.Matrix(sp.BlockMatrix([[R, Z], [Z, R]]))


R_AQ = Rx(sp.pi)  # AQUA+ (x fwd, y port, z up) -> xdyn (x fwd, y stbd, z down)
S6 = blockdiag(R_AQ)  # diag(1,-1,-1,1,-1,-1)
SIGNS = [S6[i, i] for i in range(6)]


# ---------------------------------------------------------------------------
# A. Frame changes between AQUA+/PRECAL_R and xdyn
# ---------------------------------------------------------------------------
def check_A1_rx_pi():
    ok = R_AQ.det() == 1 and R_AQ * R_AQ.T == sp.eye(3)
    ok &= R_AQ == sp.diag(1, -1, -1)
    report(
        "A1 R_X(pi) is a proper rotation and maps (x,y_port,z_up) to (x,y_stbd,z_down)",
        ok,
        "A z-up/y-port frame and a z-down/y-starboard frame are both right-handed:\n"
        "a rotation, not a reflection, links them, and moments (pseudo-vectors)\n"
        "transform like forces.",
    )


def flips_expected():
    return {(i, j) for i in range(6) for j in range(6) if SIGNS[i] * SIGNS[j] == -1}


def check_A2_matrix_sign_pattern():
    m = sp.Matrix(6, 6, lambda i, j: sp.Symbol(f"m{i + 1}{j + 1}"))
    md = S6.T * m * S6
    pattern = {(i, j) for i in range(6) for j in range(6) if md[i, j] == -m[i, j]}
    ok = pattern == flips_expected()
    report(
        "A2 6x6 matrices: S^T M S with S = diag(R_X(pi), R_X(pi))",
        ok,
        f"{len(pattern)} coefficients change sign: those where exactly one index is in {{2,3,5,6}}.",
    )
    patterns = {
        "xdyn/hydro_db/HDBParser.cpp": r"second\[(\d)\]\[(\d)\]\s*=\s*-matrices",
        "xdyn/hydro_db/PrecalParser.cpp": r"Ma\((\d), (\d)\)\s*=\s*-Ma",
        "xdyn/core/yaml2eigen.cpp": r"matrix\((\d), (\d)\)\s*=\s*-matrix",
    }
    for path, rx in patterns.items():
        txt = source(path)
        if txt is None:
            report(f"A2 code {path}", None, "source not found")
            continue
        got = {(int(i), int(j)) for i, j in re.findall(rx, txt)}
        report(
            f"A2 code {path} flips the same 16 coefficients",
            got == flips_expected(),
            ""
            if got == flips_expected()
            else f"missing {flips_expected() - got}, extra {got - flips_expected()}",
        )


def check_A3_transport():
    """Generalised 6x6 transport M_B = T^T M_A T, T = [[R, S(AB) R], [0, R]]."""
    ax, ay, az, bx, by, bz = sp.symbols("a_x a_y a_z b_x b_y b_z", real=True)
    A, B = sp.Matrix([ax, ay, az]), sp.Matrix([bx, by, bz])
    w = sp.Matrix(sp.symbols("p q r", real=True))
    vB = sp.Matrix(sp.symbols("u v w", real=True))
    vA = vB + w.cross(A - B)  # rigid body
    T = sp.Matrix(sp.BlockMatrix([[sp.eye(3), skew(B - A)], [sp.zeros(3), sp.eye(3)]]))
    ok = is_zero(sp.Matrix.vstack(vA, w) - T * sp.Matrix.vstack(vB, w))
    # with a change of basis b -> a
    th = sp.Symbol("theta", real=True)
    R = Rz(th)  # aR_b
    wb, vBb = sp.Matrix(sp.symbols("p_b q_b r_b")), sp.Matrix(sp.symbols("u_b v_b w_b"))
    lhs = sp.Matrix.vstack(R * vBb + (R * wb).cross(A - B), R * wb)
    Tr = sp.Matrix(sp.BlockMatrix([[R, skew(B - A) * R], [sp.zeros(3), R]]))
    ok &= is_zero(lhs - Tr * sp.Matrix.vstack(vBb, wb))
    report(
        "A3 doc: transport of a 6x6 inertia/damping matrix from A to B (Huygens generalised)",
        ok,
        "nu_A = T nu_B with T = [[R, S(AB) R],[0, R]], so the energy-preserving\n"
        "transport is M_B = T^T M_A T, as written in the doc.",
    )


# ---------------------------------------------------------------------------
# B. Wave conventions
# ---------------------------------------------------------------------------
x, y, z, t = sp.symbols("x y z t", real=True)
g, h, k, w_, a, th0, gam, rho = sp.symbols(
    "g h k omega a theta gamma rho", positive=True
)
kx = k * (x * sp.cos(gam) + y * sp.sin(gam))
# Potential chosen in modeles_environnementaux.md (z down, NED coordinates)
PHI = -g * a / w_ * sp.cosh(k * (h - z)) / sp.cosh(k * h) * sp.cos(kx - w_ * t + th0)
DISPERSION = {w_: sp.sqrt(g * k * sp.tanh(k * h))}


def check_B1_airy():
    lap = sp.diff(PHI, x, 2) + sp.diff(PHI, y, 2) + sp.diff(PHI, z, 2)
    bottom = sp.diff(PHI, z).subs(z, h)
    # z down: kinematic d(eta)/dt = dphi/dz, dynamic g eta = dphi/dt
    fs = (sp.diff(PHI, t, 2) - g * sp.diff(PHI, z)).subs(z, 0).subs(DISPERSION)
    report(
        "B1 doc: Airy potential (z down) satisfies Laplace, bottom and free-surface conditions",
        is_zero(lap) and is_zero(bottom) and is_zero(sp.simplify(fs)),
    )
    eta_doc = sp.diff(PHI, t).subs(z, 0) / g  # positive downwards
    eta_code = -a * sp.sin(-w_ * t + kx + th0)  # Airy::elevation
    p_code = (
        rho * g * a * sp.cosh(k * (h - z)) / sp.cosh(k * h) * sp.sin(-w_ * t + kx + th0)
    )
    report(
        "B1 code: Airy::elevation equals (1/g) dphi/dt at z=0",
        is_zero(eta_doc - eta_code),
    )
    report(
        "B1 code: Airy::dynamic_pressure equals -rho dphi/dt (without stretching)",
        is_zero(-rho * sp.diff(PHI, t) - p_code),
    )
    # Airy::orbital_velocity, deep-water factor replaced by its finite-depth expression
    th_ = -w_ * t + kx + th0
    akw = a * k / w_
    u_code = g * akw * sp.cosh(k * (h - z)) / sp.cosh(k * h) * sp.sin(th_) * sp.cos(gam)
    v_code = g * akw * sp.cosh(k * (h - z)) / sp.cosh(k * h) * sp.sin(th_) * sp.sin(gam)
    w_code = g * akw * sp.sinh(k * (h - z)) / sp.cosh(k * h) * sp.cos(th_)
    grad = sp.Matrix([sp.diff(PHI, s) for s in (x, y, z)])
    report(
        "B1 code: Airy::orbital_velocity equals grad(phi) (w positive downwards)",
        is_zero(grad - sp.Matrix([u_code, v_code, w_code])),
    )
    # Under a crest the upward elevation is positive, the pressure positive,
    # the horizontal velocity along the propagation direction.
    crest = {t: 0, x: 0, y: 0, th0: sp.pi / 2}
    ok = (-eta_code).subs(crest) == a and sp.simplify(
        p_code.subs(crest).subs(z, 0)
    ) == rho * g * a
    ok &= sp.simplify(u_code.subs(crest).subs({z: 0, gam: 0})) > 0
    report(
        "B1 physics: under a crest, upward elevation, positive pressure, forward velocity",
        ok,
    )


def check_B2_gamma_is_propagation():
    # crest position along the direction (cos gamma, sin gamma): phase constant
    s = sp.Symbol("s")
    phase = (kx - w_ * t).subs({x: s * sp.cos(gam), y: s * sp.sin(gam)})
    ds_dt = sp.solve(
        sp.diff(phase, t) + sp.diff(phase, s) * sp.Symbol("sd"), sp.Symbol("sd")
    )[0]
    ok = sp.simplify(ds_dt - w_ / k) == 0
    report("B2 physics: with the documented potential, crests travel along +gamma", ok)
    report(
        "B2 doc: modeles_environnementaux.md calls gamma 'la direction de provenance'",
        not ok,
        "Under 'Elevation de la houle' gamma is said to be where the waves come from;\n"
        "the formulas, Airy.cpp and reperes_et_conventions.md make it the direction\n"
        "they travel to.",
    )


def check_B3_heading_table():
    """reperes_et_conventions.md, 'Convention de houle'."""
    doc = [  # (gamma - psi in deg, doc text): bâbord = port, tribord = starboard
        (45, ("port", "astern")),
        (135, ("starboard", "astern")),
        (225, ("starboard", "ahead")),
        (315, ("port", "ahead")),
    ]
    bad = []
    for rel, said in doc:
        r = sp.rad(rel)
        # propagation in body frame (x fwd, y stbd): angle measured from x to y
        frm = -sp.Matrix([sp.cos(r), sp.sin(r)])  # waves come from the opposite side
        side = "starboard" if frm[1] > 0 else "port"
        fore = "ahead" if frm[0] > 0 else "astern"
        if (side, fore) != said:
            bad.append(
                f"gamma-psi={rel}deg: doc says from {said[0]} {said[1]}, it is from {side} {fore}"
            )
    report(
        "B3 doc: table of wave headings relative to the ship",
        not bad,
        "\n".join(bad) + "\n(90deg from port and 270deg from starboard are right.)"
        if bad
        else "",
    )


def check_B4_aquaplus_incidence():
    psi = sp.Symbol("psi", real=True)
    prop_ned = sp.Matrix([sp.cos(gam), sp.sin(gam), 0])
    prop_body = Rz(psi).T * prop_ned  # small roll/pitch neglected
    prop_aq = R_AQ.T * prop_body
    beta = psi - gam  # PhaseModuleRAOEvaluator: beta = psi - spectrum.psi
    ok = is_zero(prop_aq - sp.Matrix([sp.cos(beta), sp.sin(beta), 0]))
    report(
        "B4 code: AQUA+ incidence beta = psi - gamma (angle from x towards port, z up)",
        ok,
        "The doc agrees: 0..pi means waves travelling towards port.",
    )


def check_B5_mirror():
    # Symmetry about the xz plane: P = diag(1,-1,1). Forces are vectors, moments pseudo-vectors.
    P = sp.diag(1, -1, 1)
    F = sp.Matrix(sp.symbols("F_x F_y F_z"))
    M = sp.Matrix(sp.symbols("M_x M_y M_z"))
    Fm, Mm = P * F, P.det() * P * M
    flipped = [
        i for i, (o, n) in enumerate(list(zip(F, Fm)) + list(zip(M, Mm))) if n == -o
    ]
    beta = sp.Symbol("beta")
    inc = sp.Matrix([sp.cos(beta), sp.sin(beta), 0])
    ok = flipped == [1, 3, 5] and is_zero(
        P * inc - sp.Matrix([sp.cos(2 * sp.pi - beta), sp.sin(2 * sp.pi - beta), 0])
    )
    report(
        "B5 code: 'mirror for 180 to 360' uses RAO(2pi-beta) and flips Y, K, N",
        ok,
        "RaoInterpolator::interpolate_module does this; the doc never says that Y, K\n"
        "and N change sign, only RAO(beta) = RAO(2pi-beta).",
    )


def check_B6_potential_same_in_both_frames():
    ya, za = sp.symbols("y_a z_a", real=True)  # AQUA+ coordinates: y = -y_a, z = -z_a
    phi_in_aq = PHI.subs({y: -ya, z: -za})
    doc_claim = PHI.subs({y: ya, z: za})
    report(
        "B6 doc: 'the wave potential is the same in xdyn and in AQUA+'",
        is_zero(phi_in_aq - doc_claim),
        "Rewritten in AQUA+ coordinates the potential becomes\n"
        f"  {sp.simplify(phi_in_aq)}\n"
        "i.e. cosh(k(h+z)) and the y term changes sign: the expression is the same\n"
        "only if read in NED coordinates (and the HDB incidence is then psi - gamma).",
    )


# ---------------------------------------------------------------------------
# C. RAO-based forces (diffraction, linear Froude-Krylov)
# ---------------------------------------------------------------------------
def read_big_hdb_long_wave_phases():
    p = REPO / "test_data/tutorials/big.hdb"
    if not p.exists():
        return None
    out, cur = {}, None
    for line in p.read_text().splitlines():
        m = re.match(r"\[INCIDENCE_FKFM_PH_\d+\]\s+([-\d.]+)", line)
        if m:
            cur = float(m.group(1))
            continue
        if line.startswith("["):
            cur = None
        elif cur in (0.0, 180.0) and line.strip():
            out[cur] = [float(v) for v in line.split()]  # last line = longest period
    return out


def check_C_rao_sign():
    """Long-wave Froude-Krylov limit fixes the sign of the RAO formula.

    For a wave long compared with the hull, Froude-Krylov heave (z up) is
    rho g Awp eta_up(x_H) and surge is -rho g V d(eta_up)/dx. AQUA+ gives, at
    the longest period of big.hdb, a heave phase ~0 and a surge phase +pi/2
    (beta = 0) or -pi/2 (beta = 180).
    """
    Awp, V, xH = sp.symbols("A_wp V x_H", positive=True)
    data = read_big_hdb_long_wave_phases()
    if data:
        detail = f"big.hdb, T = {data[0.0][0]:.0f} s: beta=0 -> phase X={data[0.0][1]:+.4f} Z={data[0.0][3]:+.4f}; beta=180 -> X={data[180.0][1]:+.4f} Z={data[180.0][3]:+.4f}"
    else:
        detail = "big.hdb not found; using the expected phases 0 and +-pi/2"
    print("         " + detail)

    def code(mod, ph, kxH):  # PhaseModuleRAOEvaluator::evaluate then the X,K sign flip
        raw = -mod * a * sp.sin(-w_ * t + kxH + th0 + (-ph))
        return raw  # sign of X and K flipped afterwards, Z kept

    def doc(mod, ph, kxH):  # modeles_efforts.md, 'Calcul numerique', then tau_xdyn
        return -mod * a * sp.sin(kxH - w_ * t - ph + th0)

    all_ok_code, all_ok_doc = True, True
    for beta, sgn in ((0, 1), (180, -1)):
        kxH = (
            sgn * k * xH
        )  # propagation along +x (beta=0) or -x (beta=180), ship heading 0
        eta_up = a * sp.sin(kxH - w_ * t + th0)  # minus Airy::elevation
        Fz_down_phys = -rho * g * Awp * eta_up
        Fx_phys = -rho * g * V * sp.diff(eta_up, xH)
        ph_x = sgn * sp.pi / 2
        # code: X -> -raw, Z -> +raw ; doc: X -> +F, Z -> -F
        all_ok_code &= is_zero(-code(rho * g * V * k, ph_x, kxH) - Fx_phys)
        all_ok_code &= is_zero(code(rho * g * Awp, 0, kxH) - Fz_down_phys)
        all_ok_doc &= is_zero(doc(rho * g * V * k, ph_x, kxH) - Fx_phys)
        all_ok_doc &= is_zero(-doc(rho * g * Awp, 0, kxH) - Fz_down_phys)
    report(
        "C1 code: RAO force (sum, then X and K negated) gives the physical long-wave FK force",
        all_ok_code,
        "Negating X and K after 'w -= ...' is -diag(R_X(pi)) applied to the doc's sum:\n"
        "the code is R_X(pi) * (AQUA+ force), with AQUA+ phase = lead on eta_up.",
    )
    report(
        "C2 doc: RAO sum formula + tau_xdyn = [Fx,-Fy,-Fz,Mx,-My,-Mz]",
        all_ok_doc,
        "The documented formula has the opposite sign: a wave crest would push the hull\n"
        "down. Either the leading minus of F_k or the tau_xdyn table is wrong; the code\n"
        "does neither (express_aquaplus_wrench_in_xdyn_coordinates flips X and K).",
    )


# ---------------------------------------------------------------------------
# D. Radiation damping
# ---------------------------------------------------------------------------
U, Vv, om = sp.symbols("U V omega", real=True)
Am = sp.Matrix(6, 6, lambda i, j: sp.Symbol(f"A{i + 1}{j + 1}"))
Bm = sp.Matrix(6, 6, lambda i, j: sp.Symbol(f"B{i + 1}{j + 1}"))


def forward_speed_rule(A, B, W):
    """Body condition with a uniform mean speed W: dphi_j/dn gains m_j = n.(W x e_j).

    m_j = c n_k adds -c/omega^2 B_ik to A_ij and +c A_ik to B_ij (from
    F = -(A xdd + B xd) for a harmonic motion). This reproduces STF's
    A35 = A35 - U/w^2 B33, B35 = B35 + U A33 for W = (U,0,0), and is
    coordinate-free for any right-handed frame.
    """
    A2, B2 = A.copy(), B.copy()
    e = [sp.Matrix([1, 0, 0]), sp.Matrix([0, 1, 0]), sp.Matrix([0, 0, 1])]
    for j in range(3):  # rotations 4,5,6
        c_vec = W.cross(e[j])  # m_{3+j} = n . c_vec = sum_k c_k n_k
        for kk in range(3):
            c = c_vec[kk]
            if c != 0:
                for i in range(6):
                    A2[i, 3 + j] += -c / om**2 * B[i, kk]
                    B2[i, 3 + j] += c * A[i, kk]
    return A2, B2


def check_D1_forward_speed():
    W = sp.Matrix([U, Vv, 0])
    A2, B2 = forward_speed_rule(Am, Bm, W)
    # explicit formulas of diffraction_radiation.md, for every row i
    expl_A = {
        3: lambda r: Am[r, 3] + Vv / om**2 * Bm[r, 2],
        4: lambda r: Am[r, 4] - U / om**2 * Bm[r, 2],
        5: lambda r: Am[r, 5] + U / om**2 * Bm[r, 1] - Vv / om**2 * Bm[r, 0],
    }
    expl_B = {
        3: lambda r: Bm[r, 3] - Vv * Am[r, 2],
        4: lambda r: Bm[r, 4] + U * Am[r, 2],
        5: lambda r: Bm[r, 5] - U * Am[r, 1] + Vv * Am[r, 0],
    }
    ok = all(
        is_zero(A2[r, c] - expl_A[c](r)) and is_zero(B2[r, c] - expl_B[c](r))
        for r in range(6)
        for c in (3, 4, 5)
    )
    report("D1 doc: explicit forward-speed corrections of M_A and B_r (Bougis/STF)", ok)

    Ls_doc = sp.zeros(6)
    Ls_doc[0, 5], Ls_doc[1, 5], Ls_doc[2, 3], Ls_doc[2, 4] = Vv, -U, -Vv, U
    ok_doc = is_zero(Am + Bm * Ls_doc / om**2 - A2) and is_zero(Bm - Am * Ls_doc - B2)
    Ls_code = sp.zeros(6)  # RadiationDampingForceModel::get_Ls
    Ls_code[1, 5], Ls_code[2, 4], Ls_code[0, 5], Ls_code[2, 3] = U, -U, -Vv, Vv
    ok_code = is_zero(Am + Bm * Ls_code / om**2 - A2) and is_zero(
        Bm - Am * Ls_code - B2
    )
    report(
        "D1 doc: matrix form M_A + B_r L_s / w^2, B_r - M_A L_s",
        ok_doc,
        "With the L_s printed in the doc the matrix form contradicts the explicit\n"
        "formulas just above it; L_s needs the opposite sign (as get_Ls has).",
    )
    report("D1 code: get_Ls reproduces the explicit formulas", ok_code)

    # same correction in the AQUA+ frame and in xdyn's frame
    Aaq, Baq = S6.T * Am * S6, S6.T * Bm * S6
    Waq = R_AQ.T * W
    A3, B3 = forward_speed_rule(Aaq, Baq, Waq)
    ok_inv = is_zero(S6 * A3 * S6.T - A2) and is_zero(S6 * B3 * S6.T - B2)
    report(
        "D1 the forward-speed correction commutes with the z-up -> z-down change",
        ok_inv,
        "So applying it in NED body axes to converted HDB matrices is legitimate.",
    )
    return Ls_code


def code_kernel_correction():
    """Matrix L such that RadiationDampingForceModel::get_K returns Kb + Ka.L."""
    txt = source("xdyn/force_models/RadiationDampingForceModel.cpp")
    if txt is None:
        return None
    body = txt[txt.find("get_K(const size_t i") : txt.find("get_Ls(")]
    ubar = {"0": U, "1": Vv}
    L = sp.zeros(6)
    for col, line in zip(
        (3, 4, 5),
        re.findall(
            r"return Kb\[i\]\[j\]((?: [+-] Ubar\[\d\] \* Ka\[i\]\[\d\])+);", body
        ),
    ):
        for sgn, u, kk in re.findall(r"([+-]) Ubar\[(\d)\] \* Ka\[i\]\[(\d)\]", line):
            L[int(kk), col] += (1 if sgn == "+" else -1) * ubar[u]
    return L


def check_D2_time_domain(Ls):
    """Equivalent frequency-domain damping of the code's time-domain force.

    Code: F = -A xdd - int K x_d + A Ls x_d, with K = Kb + Ka L (get_K), where
    Kb, Ka are the cos transforms of B0(w) and Ma0(w) - A. By Ogilvie, a kernel
    K contributes int K cos = (its B) to the damping, so the code's damping is
    B0 + (Ma0 - A) L - A Ls. Expected: B(w, Vs) = B0 - Ma0 Ls, i.e. L = -Ls.
    """
    Ma0 = sp.Matrix(6, 6, lambda i, j: sp.Symbol(f"Ma{i + 1}{j + 1}"))
    A = sp.Matrix(6, 6, lambda i, j: sp.Symbol(f"Ainf{i + 1}{j + 1}"))
    B0 = Bm
    expected = B0 - Ma0 * Ls
    L = code_kernel_correction()
    if L is None:
        report("D2 code: radiation kernel with forward speed", None, "source not found")
        return
    diff = sp.simplify(B0 + (Ma0 - A) * L - A * Ls - expected)
    ok = is_zero(diff)
    report(
        "D2 code: get_K and the A.Ls term give the damping B0 - Ma0.Ls",
        ok,
        "get_K's kernel is Kb - Ka.Ls, consistent with the instantaneous A.Ls term."
        if ok
        else "Frequency-domain damping differs from B0 - Ma0 Ls, e.g. column 5:\n"
        f"  {sp.factor(diff[2, 4])}\n"
        "The kernel correction and the instantaneous A.Ls term use opposite signs.",
    )


def check_D3_precal_unconverted():
    """PRECAL_R: A(w), B(w) must be converted to z down like A_inf."""
    Aup = sp.Matrix(6, 6, lambda i, j: sp.Symbol(f"a{i + 1}{j + 1}"))
    A_inf_xdyn = S6.T * Aup * S6
    Ka_at_inf = Aup - A_inf_xdyn  # Ma(w -> inf) - A if A(w) stays z up
    nonzero = sorted(
        (i + 1, j + 1)
        for i in range(6)
        for j in range(6)
        if not is_zero(Ka_at_inf[i, j])
    )
    txt = source("xdyn/hydro_db/PrecalParser.cpp")
    if txt is None:
        report("D3 code: PRECAL_R A(w), B(w) frame", None, "source not found")
        return
    body = txt[
        txt.find("PrecalParser::get_added_mass_coeff") : txt.find(
            "PrecalParser::get_wave_drift_tables"
        )
    ]
    converted = "z_up_to_z_down_sign" in body or "convert" in body
    report(
        "D3 code: PRECAL_R A(w), B(w) expressed in the same frame as A_inf",
        converted,
        "get_added_mass_coeff and get_radiation_damping_coeff apply the z-down signs."
        if converted
        else "PrecalParser::get_added_mass converts A_inf to z down, but\n"
        "get_added_mass_coeff / get_radiation_damping_coeff do not.\n"
        "Ka = K(Ma(w) - A_inf) then does not vanish at high frequency for\n"
        f"  {nonzero[:8]} ...\n"
        "and the coupling terms B12, B13, B15, B16, B24, B34, B45, B46 (e.g. sway-roll)\n"
        "keep the z-up sign. The HDB path converts all three.",
    )


def check_D4_sources():
    txt = source("xdyn/force_models/RadiationDampingForceModel.cpp")
    if txt is None:
        report("D4 code: radiation calculation point", None, "source not found")
        return
    m = re.search(
        r"H0\(yaml\.calculation_point_in_body_frame\.x,\s*yaml\.calculation_point_in_body_frame\.(\w),\s*yaml\.calculation_point_in_body_frame\.(\w)\)",
        txt,
    )
    ok = m is not None and m.groups() == ("y", "z")
    report(
        "D4 code: RadiationDampingForceModel H0 = (x, y, z) of 'calculation point in body frame'",
        ok if m else None,
        ""
        if ok
        else f"H0 is built from (x, {m.group(1)}, {m.group(2)}): z is replaced by y, so the\n"
        "radiation wrench is applied at z = y (usually 0) instead of the given z.",
    )
    k_lines = re.findall(
        r"return Kb\[i\]\[j\] ([+-]) Ubar\[(\d)\] \* Ka\[i\]\[(\d)\]", txt
    )
    report(
        "D4 code: get_K column 4 is Kb - V Ka(i,3) (= Kb - Ka.Ls)",
        ("-", "1", "2") in k_lines if k_lines else None,
        f"found: {k_lines}",
    )


def check_D5_ogilvie():
    tau = sp.Symbol("tau", positive=True)
    wp = sp.Symbol("omega", positive=True)
    b, c = sp.symbols("b c", positive=True)
    Br = b * c / (c**2 + wp**2)  # a damping whose cos-transform is known
    K = 2 / sp.pi * sp.integrate(Br * sp.cos(wp * tau), (wp, 0, sp.oo))
    back = sp.integrate(K * sp.cos(wp * tau), (tau, 0, sp.oo))
    report(
        "D5 doc: K(t) = 2/pi int B(w) cos(w t) dw inverts B(w) = int K(t) cos(w t) dt",
        is_zero(sp.simplify(back - Br)),
        f"test pair: B = {Br}, K = {sp.simplify(K)}",
    )


# ---------------------------------------------------------------------------
# E. Rotation conventions table
# ---------------------------------------------------------------------------
def check_E_euler_table():
    doc = {
        13: "xyx E",
        14: "xyz C",
        15: "xzx E",
        16: "xzy C",
        17: "yxy E",
        18: "yxz C",
        19: "yzx E",
        20: "yzy C",
        21: "zxy E",
        22: "zxz C",
        23: "zyx E",
        24: "zyz C",
        25: "xyx E",
        26: "xyz C",
        27: "xzx E",
        28: "xzy C",
        29: "yxy E",
        30: "yxz C",
        31: "yzx E",
        32: "yzy C",
        33: "zxy E",
        34: "zxz C",
        35: "zyx E",
        36: "zyz C",
    }
    bad = [
        f"id {i} {s[:3]}: doc '{'Euler' if s[-1] == 'E' else 'Cardan'}'"
        for i, s in doc.items()
        if (s[0] == s[2]) != (s[-1] == "E")
    ]
    report(
        "E1 doc: 'Euler' / 'Cardan - Tait - Bryan' remarks of the 36-convention table",
        not bad,
        "Proper Euler angles repeat the first axis; these rows are mislabelled:\n"
        + ", ".join(bad)
        if bad
        else "",
    )


def main() -> int:
    print("Frame changes AQUA+/PRECAL_R -> xdyn")
    check_A1_rx_pi()
    check_A2_matrix_sign_pattern()
    check_A3_transport()
    print("\nWave conventions")
    check_B1_airy()
    check_B2_gamma_is_propagation()
    check_B3_heading_table()
    check_B4_aquaplus_incidence()
    check_B5_mirror()
    check_B6_potential_same_in_both_frames()
    print("\nRAO forces (diffraction, linear Froude-Krylov)")
    check_C_rao_sign()
    print("\nRadiation damping")
    Ls = check_D1_forward_speed()
    check_D2_time_domain(Ls)
    check_D3_precal_unconverted()
    check_D4_sources()
    check_D5_ogilvie()
    print("\nRotation conventions")
    check_E_euler_table()
    fails = [r for r in RESULTS if r[0] == "FAIL"]
    print(f"\n{len(RESULTS)} checks, {len(fails)} failed:")
    for _, name, _ in fails:
        print(f"  - {name}")
    return len(fails)


if __name__ == "__main__":
    sys.exit(main())
