import numpy as np
import scipy as sp
import scipy.special
from scipy.constants import pi
import matplotlib.pyplot as plt
from scipy.integrate import dblquad


def norm_factor(m, n):
    return np.sqrt((2*n+1)/2 * sp.special.factorial(n-abs(m)) / sp.special.factorial(n+abs(m)))


def get_zn(n, kr, c):
    if c == 1:
        return sp.special.spherical_jn(n, kr)
    elif c == 2:
        return sp.special.spherical_yn(n, kr)
    elif c == 3:
        return sp.special.spherical_jn(n, kr) + 1j * sp.special.spherical_yn(n, kr)
    elif c == 4:
        return sp.special.spherical_jn(n, kr) - 1j * sp.special.spherical_yn(n, kr)
    else:
        print("c must be 1, 2, 3 or 4 — defaulting to c=1")
        return sp.special.spherical_jn(n, kr)


def get_dzn(n, kr, c):
    if c == 1:
        return sp.special.spherical_jn(n, kr, derivative=True)
    elif c == 2:
        return sp.special.spherical_yn(n, kr, derivative=True)
    elif c == 3:
        return sp.special.spherical_jn(n, kr, derivative=True) + 1j * sp.special.spherical_yn(n, kr, derivative=True)
    elif c == 4:
        return sp.special.spherical_jn(n, kr, derivative=True) - 1j * sp.special.spherical_yn(n, kr, derivative=True)
    else:
        print("c must be 1, 2, 3 or 4 — defaulting to c=1")
        return sp.special.spherical_jn(n, kr, derivative=True)


def F1mn(m, n, kr, theta, phi, c=1):
    #Vecteur — [r, theta, phi]
    zn  = get_zn(n, kr, c)
    x   = np.cos(theta)
    Nf  = norm_factor(m, n)
    Pmn = Nf * sp.special.lpmv(abs(m), n, x)

    dx        = 1e-7
    Pp        = Nf * sp.special.lpmv(abs(m), n, x + dx)
    Pm        = Nf * sp.special.lpmv(abs(m), n, x - dx)
    dP_dtheta = (Pp - Pm) / (2*dx) * (-np.sin(theta))

    phase = (-m / abs(m))**m if m != 0 else 1.0
    Beg   = np.sqrt(1 / (2*pi*n*(n+1))) * phase

    T1 = zn * (1j*m*Pmn / np.sin(theta)) * np.exp(1j*m*phi)
    T2 = zn * dP_dtheta                  * np.exp(1j*m*phi)

    return np.array([0.0+0j, Beg*T1, Beg*(-T2)])


def F2mn(m, n, kr, theta, phi, c=1):
    """Vecteur N — [r, theta, phi]"""
    zn_val = get_zn(n, kr, c)
    dzn    = get_dzn(n, kr, c)
    x      = np.cos(theta)
    Nf     = norm_factor(m, n)
    Pmn    = Nf * sp.special.lpmv(abs(m), n, x)

    dx        = 1e-7
    Pp        = Nf * sp.special.lpmv(abs(m), n, x + dx)
    Pm        = Nf * sp.special.lpmv(abs(m), n, x - dx)
    dP_dtheta = (Pp - Pm) / (2*dx) * (-np.sin(theta))

    phase        = (-m / abs(m))**m if m != 0 else 1.0
    Beg          = np.sqrt(1 / (2*pi*n*(n+1))) * phase
    terme_radial = zn_val/kr + dzn

    T1 = (n*(n+1)/kr) * zn_val * Pmn            * np.exp(1j*m*phi)
    T2 = terme_radial * dP_dtheta                * np.exp(1j*m*phi)
    T3 = terme_radial * (1j*m*Pmn/np.sin(theta)) * np.exp(1j*m*phi)

    return np.array([Beg*T1, Beg*T2, Beg*T3])


def Fsmn(s, m, n, kr, theta, phi, c=1):
    """Dispatcher : s=1 → F1mn (M),  s=2 → F2mn (N)"""
    return F1mn(m, n, kr, theta, phi, c) if s == 1 else F2mn(m, n, kr, theta, phi, c)


def radial_integ(theta, phi, s1, m1, n1, s2, m2, n2, kr, c1=1, c2=1):
    F1 = Fsmn(s1, m1, n1, kr, theta, phi, c1)
    F2 = Fsmn(s2, m2, n2, kr, theta, phi, c2)
    return np.real(F1[0] * F2[0]) * np.sin(theta)


def phi_theta_integ(theta, phi, s1, m1, n1, s2, m2, n2, kr, c1=1, c2=1):
    F1 = Fsmn(s1, m1, n1, kr, theta, phi, c1)
    F2 = Fsmn(s2, m2, n2, kr, theta, phi, c2)
    return np.real(F1[1]*F2[1] + F1[2]*F2[2]) * np.sin(theta)


def dirac(a, b):
    return 1 if a == b else 0


def radial_integ_analytique(s1, m1, n1, s2, m2, n2, kr, c1=1, c2=1):
    if not (dirac(s1,s2) and dirac(s1,2) and dirac(m1,-m2) and dirac(n1,n2)):
        return 0.0
    zn_c1 = get_zn(n1, kr, c1)
    zn_c2 = get_zn(n1, kr, c2)
    return complex((-1)**m1 * n1*(n1+1) * (zn_c1/kr) * (zn_c2/kr))


def phi_theta_integ_analytique(s1, m1, n1, s2, m2, n2, kr, c1=1, c2=1):
    if not (dirac(s1,s2) and dirac(m1,-m2) and dirac(n1,n2)):
        return 0.0
    zn_c1  = get_zn(n1,  kr, c1)
    dzn_c1 = get_dzn(n1, kr, c1)
    zn_c2  = get_zn(n1,  kr, c2)
    dzn_c2 = get_dzn(n1, kr, c2)
    Rsn_c1 = zn_c1 if s1 == 1 else zn_c1/kr + dzn_c1
    Rsn_c2 = zn_c2 if s1 == 1 else zn_c2/kr + dzn_c2
    return complex((-1)**m1 * Rsn_c1 * Rsn_c2)


def run_tests(kr, c1=1, c2=1, opts=dict(epsabs=1e-6, epsrel=1e-6), tol=1e-4):
    cas = [
        (2,  1, 1,  2, -1, 1, "NON NULL  s=σ=2, m=-μ, n=ν"),
        (1,  1, 1,  1, -1, 1, "NON NULL  s=σ=1, m=-μ, n=ν"),
        (1,  1, 1,  2, -1, 1, "NULL      s≠σ             "),
        (2,  1, 1,  2,  1, 1, "NULL      m≠-μ            "),
        (2,  1, 1,  2, -1, 2, "NULL      n≠ν             "),
    ]

    print(f"=== Running Tests  c1={c1}, c2={c2}, kr={kr} ===")
    all_pass = True

    for (s1_t, m1_t, n1_t, s2_t, m2_t, n2_t, label) in cas:
        test_args = (s1_t, m1_t, n1_t, s2_t, m2_t, n2_t, kr, c1, c2)

        radial_num,    _ = dblquad(radial_integ,    0, 2*pi, 0, pi, args=test_args, **opts)
        phi_theta_num, _ = dblquad(phi_theta_integ, 0, 2*pi, 0, pi, args=test_args, **opts)

        radial_ana    = radial_integ_analytique(   s1_t, m1_t, n1_t, s2_t, m2_t, n2_t, kr, c1, c2)
        phi_theta_ana = phi_theta_integ_analytique(s1_t, m1_t, n1_t, s2_t, m2_t, n2_t, kr, c1, c2)

        ok_r  = abs(radial_num    - np.real(radial_ana))    < tol
        ok_pt = abs(phi_theta_num - np.real(phi_theta_ana)) < tol
        status = "PASS" if (ok_r and ok_pt) else "FAIL"
        if not (ok_r and ok_pt): all_pass = False

        print(f"\n[{status}] {label}")
        print(f"  -> Radial    : num={radial_num:+.6f}  ana={np.real(radial_ana):+.6f}  diff={abs(radial_num-np.real(radial_ana)):.1e}")
        print(f"  -> Phi/Theta : num={phi_theta_num:+.6f}  ana={np.real(phi_theta_ana):+.6f}  diff={abs(phi_theta_num-np.real(phi_theta_ana)):.1e}")

    result = 1 if all_pass else 0
    print(f"\n=== Result : {result} ({'ALL TESTS PASSED' if result else 'SOME TESTS FAILED'}) ===")
    return result


def plot_integrals(r_start, r_end, r_step, s1, m1, n1, s2, m2, n2, k,
                   c1=1, c2=1, opts=dict(epsabs=1e-7, epsrel=1e-7)):
    r_vals = np.arange(r_start, r_end, r_step)
    Lrn, Lptn, Lra, Lpta = [], [], [], []

    for r in r_vals:
        kr   = k * r
        args = (s1, m1, n1, s2, m2, n2, kr, c1, c2)

        radial_num,    _ = dblquad(radial_integ,    0, 2*pi, 0, pi, args=args, **opts)
        phi_theta_num, _ = dblquad(phi_theta_integ, 0, 2*pi, 0, pi, args=args, **opts)

        Lrn.append(radial_num)
        Lptn.append(phi_theta_num)
        Lra.append(np.real(radial_integ_analytique(   s1, m1, n1, s2, m2, n2, kr, c1, c2)))
        Lpta.append(np.real(phi_theta_integ_analytique(s1, m1, n1, s2, m2, n2, kr, c1, c2)))

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    ax1.plot(r_vals, Lrn, 'b',  lw=2, label='numeric')
    ax1.plot(r_vals, Lra, 'r.', ms=6, label='analytic')
    ax1.set_ylabel('integral value')
    ax1.set_title(f'Radial integral A1.68  —  s={s1}, m={m1}, n={n1}, k={k}, c1={c1}, c2={c2}')
    ax1.legend(); ax1.grid(True, alpha=0.3)

    ax2.plot(r_vals, Lptn, 'b',  lw=2, label='numeric')
    ax2.plot(r_vals, Lpta, 'r.', ms=6, label='analytic')
    ax2.set_ylabel('integral value')
    ax2.set_xlabel('r')
    ax2.set_title(f'Tangential integral A1.69  —  s={s1}, m={m1}, n={n1}, k={k}, c1={c1}, c2={c2}')
    ax2.legend(); ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()