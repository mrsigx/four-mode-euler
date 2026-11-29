"""Validate the D3, D4, and D6 peak enclosures and lifting constants."""

import sys

if sys.flags.optimize:
    raise SystemExit("Higher-dihedral certificate requires Python assertions. Remove -O or -OO.")


from fractions import Fraction as Q
from itertools import product
from math import comb, factorial, prod
from pathlib import Path
import runpy
import unittest


peak = runpy.run_path(str(Path(__file__).with_name("test_peak_sign.py")))
Interval = peak["Interval"]
power = peak["positive_power"]
PANELS = peak["MIDPOINT_PANELS"]
ORDERS = (3, 4, 6)


def point(value):
    value = Q(value)
    return Interval(value, value)


def peak_inputs(k):
    center = 20*k + 4
    q = point(center) - peak["root_bounds"](Q(center**2 - 16*k*k), 1)
    assert q.lo > 0 and q.hi < 3
    # g_k(1)>1/(4k), which is larger than the entire negative lobe.
    assert (4*k-1)**8 > 2**(4*k+9)
    d = point(1) + q
    r_to_k = power(q, k, 1)
    gamma = r_to_k * (point(1) - q.scale(Q(1, 4*k))) * power(d, -4*k-9, 3)
    exp4 = 2*k + 13
    degrees = (2*k+2, 2*k+4, 2*k+6)
    lo = dict.fromkeys(degrees, Q(0))
    hi = dict.fromkeys(degrees, Q(0))
    for i in range(PANELS):
        t = Q(2*i+1, 2*PANELS)
        weight = power(point(1) + q.scale(t*t), -exp4, 2)
        for j in degrees:
            lo[j] += t**j * weight.lo
            hi[j] += t**j * weight.hi
    moments = []
    for j in degrees:
        # q<3, E<=25/4 give |W'|<=38, |W''|<=1670.
        err = Q(j*(j-1) + 76*j + 1670, 24*PANELS**2)
        moments.append(Interval(lo[j]/PANELS - err, hi[j]/PANELS + err))
    i0, i1, i2 = moments
    j1 = power(d, 4-exp4, 2).scale(Q(2, exp4-4))
    j3 = power(d, 8-exp4, 2).scale(Q(2, exp4-8)) - j1
    lam = Q(3*k+22, 4*(2*k+3))
    mu = Q(5, 4) - lam
    degree_k = (q * (i0.scale(1-k) + (q*i1).scale(mu)) +
                j1.scale(1-k) + j3.scale(mu)).scale(Q(1, 2*k+1))
    degree_k2 = (q * (q*i2 + j1)).scale(lam/Q(2*k+5))
    pressure = (r_to_k * (degree_k + degree_k2)).scale(Q(9, 4))
    return q, gamma, pressure


def axial_coefficient(k):
    """Integrate the azimuthal mean of tr(DU_k^2) against the axial kernel."""
    n, s = k-1, Q(4*k+1, 8)
    squared = (n*n, -4*n*s, 4*s*s, 0)
    left = (n, 2*s/k)
    right = (n, -(4+Q(2, k))*s, 4*s*(s+1)/k)
    coeffs = list(squared)
    for i, a in enumerate(left):
        for j, b in enumerate(right):
            coeffs[i+j] += a*b
    result = Q(0)
    for j, coeff in enumerate(coeffs):
        m = k-2+j
        sphere = -Q(2*m, 2*m+3) * prod(Q(2*i, 2*i+1) for i in range(1, m+1))
        radial = Q(factorial(m-1), 2) / prod(2*s+j-i for i in range(1, m+1))
        result += coeff * sphere * radial
    return result


def planar_harmonic(k, x, y):
    """Compute the real and imaginary parts of (x+iy)**k with integers."""
    real = sum((-1)**(j//2)*comb(k, j)*x**(k-j)*y**j for j in range(0, k+1, 2))
    imag = sum((-1)**(j//2)*comb(k, j)*x**(k-j)*y**j for j in range(1, k+1, 2))
    return real, imag


def cross_source_numerator(k, coordinates):
    """Cartesian cross source with the factor D**(-s0-sk-4) removed."""
    x, y, z = coordinates
    d = 1 + x*x + y*y + z*z
    s = Q(4*k+1, 8)
    imag = planar_harmonic(k, x, y)[1]
    re1, im1 = planar_harmonic(k-1, x, y)
    re2, im2 = planar_harmonic(k-2, x, y)
    grad = (k*im1, k*re1, 0)
    a, b = k*(k-1)*im2, k*(k-1)*re2
    hessian = ((a, b, 0), (b, -a, 0), (0, 0, 0))

    def scaled_hessian(i, j):
        return (
            d*d*hessian[i][j]
            - 2*s*d*(coordinates[i]*grad[j] + coordinates[j]*grad[i] + (i == j)*imag)
            + 4*s*(s+1)*coordinates[i]*coordinates[j]*imag
        )

    # U_k = (-partial_y, partial_x, 0)(Im[(x+iy)^k] F_k)/k.
    rows = (tuple(-scaled_hessian(1, j)/k for j in range(3)),
            tuple(scaled_hessian(0, j)/k for j in range(3)), (0, 0, 0))
    base, _ = peak["cartesian_jacobian_numerators"](x, y, z)
    return 2*sum(base[i][j]*rows[j][i] for i, j in product(range(3), repeat=2))


class HigherDihedralTests(unittest.TestCase):
    def test_cartesian_cross_source(self):
        for k in ORDERS:
            with self.subTest(k=k):
                # The cleared polynomial has degree <= k+6 in each variable.
                nodes = range(-(k//2)-3, -(k//2)-3+k+7)
                for x, y, z in product(nodes, repeat=3):
                    rho2 = x*x + y*y + z*z
                    h = planar_harmonic(k, x, y)[0]
                    expected = Q(9, 4)*(1+rho2)**2*h*(
                        1-k + Q(5, 4)*rho2 - Q(3*k+22, 4)*z*z
                    )
                    self.assertEqual(cross_source_numerator(k, (x, y, z)), expected, (x, y, z))

    def test_continuum_peaks(self):
        for k in ORDERS:
            with self.subTest(k=k):
                q, gamma, pressure = peak_inputs(k)
                tau = pressure.scale(-k).divided_by(gamma)
                self.assertGreater(gamma.lo, Q(3, 40))
                self.assertLess(gamma.hi, 1)
                self.assertLess(pressure.hi, 0)
                self.assertGreater(tau.lo, Q(1, 10))
                self.assertLess(tau.hi, Q(4, 25))
                print(f"\nD{k}: r_*^2 {q.display()}, Gamma* {gamma.display()}, "
                      f"P* {pressure.display()}, tau {tau.display()}", flush=True)

    def test_exact_axial_coefficients(self):
        expected = (Q(-17728, 176715), Q(-122368, 2459457), Q(-123207680, 6870903039))
        for k, want in zip(ORDERS, expected):
            actual = axial_coefficient(k)
            self.assertEqual(actual, want)
            self.assertLess(actual, -Q(1, 100))

    def test_common_perturbation_radius(self):
        scale = Q(200_000)
        for k in ORDERS:
            s = Q(4*k+1, 8)
            self.assertLess(2*(k-1) + 4*s + (4*s + 4*s*(s+1))/k, 34)
        divisor = scale*Q(3, 40)
        slope, intercept = 168/divisor, 721/divisor
        self.assertLess(slope, Q(1, 10))
        self.assertLess((Q(1, 9) + intercept)/(Q(1, 10) - slope), 2)
        self.assertLess(intercept, Q(1, 9))
        self.assertGreater(Q(1, 9) - 2*slope - intercept, Q(4, 25)/4)
        self.assertLess(Q(16, 15)*50/scale + Q(8, 45)/scale**2, Q(1, 14))
        self.assertLess(Q(16, 15)*34/scale, Q(1, 100))


if __name__ == "__main__":
    unittest.main(verbosity=2)
