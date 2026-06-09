import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import dblquad
from scipy.constants import pi

# Import the math functions from our new file
import functions as fn

# ── Parameters ──────────────────────────────────────────────
k  = 3.0
r  = 2.0
kr = k * r

s1, m1, n1 = 2,  1, 1
s2, m2, n2 = 2, -1, 1
args = (s1, m1, n1, s2, m2, n2, kr)
opts = dict(epsabs=1e-6, epsrel=1e-6)

# ── Initial Single Calculation ──────────────────────────────
IRad, _ = dblquad(fn.radial_integ, 0, 2*pi, 0, pi, args=args, **opts)
IPhiTheta, _ = dblquad(fn.phi_theta_integ, 0, 2*pi, 0, pi, args=args, **opts)


# ── Tests ───────────────────────────────────────────────────


fn.run_tests(kr)
# ── Plots ───────────────────────────────────────────────────


# integers
fn.plot_integrals(r_start=1, r_end=5, r_step=0.1,
               s1=2, m1=1, n1=2,
               s2=2, m2=-1, n2=2,
               k=3.0,c1=2,c2=1)
