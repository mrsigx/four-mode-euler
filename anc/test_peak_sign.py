"""Reproduce the continuum sign check for Phase 4, section 4.3."""

from dataclasses import dataclass
from fractions import Fraction as Q
from itertools import product
from math import isqrt
import unittest


ROOT_SCALE = 10**24
MIDPOINT_PANELS = 16_384


@dataclass(frozen=True)
class Interval:
    lo: Q
    hi: Q

    def __post_init__(self):
        if self.lo > self.hi:
            raise ValueError("Reversed interval")

    def __add__(self, other):
        return Interval(self.lo + other.lo, self.hi + other.hi)

    def __sub__(self, other):
        return self + other.scale(-1)

    def __mul__(self, other):
        endpoints = [x * y for x, y in product((self.lo, self.hi), (other.lo, other.hi))]
        return Interval(min(endpoints), max(endpoints))

    def scale(self, factor):
        lo, hi = self.lo * factor, self.hi * factor
        return Interval(min(lo, hi), max(lo, hi))

    def divided_by(self, other):
        if other.lo <= 0 <= other.hi:
            raise ZeroDivisionError("Denominator interval contains zero")
        return self * Interval(1 / other.hi, 1 / other.lo)

    def display(self, places=10):
        """Print decimal endpoints rounded away from the interval's interior."""
        scale = 10**places
        lower = self.lo.numerator * scale // self.lo.denominator
        upper = -((-self.hi.numerator * scale) // self.hi.denominator)

        def decimal(units):
            sign = "-" if units < 0 else ""
            whole, fraction = divmod(abs(units), scale)
            return f"{sign}{whole}.{fraction:0{places}d}"

        return f"[{decimal(lower)}, {decimal(upper)}]"


def root_bounds(number, halvings):
    """Bound the 2**halvings-th root on a rational fixed-point grid."""
    degree = 2**halvings
    scaled = number.numerator * ROOT_SCALE**degree // number.denominator
    for _ in range(halvings):
        scaled = isqrt(scaled)
    return Interval(Q(scaled, ROOT_SCALE), Q(scaled + 1, ROOT_SCALE))


def positive_power(base, exponent, halvings):
    """Enclose base**(exponent / 2**halvings) for a positive base interval."""
    ends = sorted((base.lo**exponent, base.hi**exponent))
    return Interval(root_bounds(ends[0], halvings).lo, root_bounds(ends[1], halvings).hi)


def cartesian_jacobian_numerators(x, y, z):
    """Return the two Cartesian Jacobians with the common factor D**(-25/8) removed."""
    coords = (x, y, z)
    s = Q(9, 8)
    d = Q(1 + x*x + y*y + z*z)
    # U_i = coord_i * b_i * D**(-17/8). Differentiate that product.
    poloidal = -d/2 + s*z*z
    b0 = (poloidal, poloidal, d - s*(x*x + y*y))
    b2 = (-d + 2*s*y*y, d - 2*s*x*x, 0)
    poloidal_gradient = (-x, -y, (2*s - 1)*z)
    db0 = (poloidal_gradient, poloidal_gradient, (2*(1-s)*x, 2*(1-s)*y, 2*z))
    db2 = ((-2*x, (4*s-2)*y, -2*z), ((2-4*s)*x, 2*y, 2*z), (0, 0, 0))

    def jacobian(b, db):
        return tuple(
            tuple(
                d*((i == j)*b[i] + coords[i]*db[i][j])
                - 2*(s+1)*coords[j]*coords[i]*b[i]
                for j in range(3)
            )
            for i in range(3)
        )

    return jacobian(b0, db0), jacobian(b2, db2)


def interior_moments(q, panels):
    """Enclose the moments of t**j (1 + q*t*t)**(-17/4) on [0, 1]."""
    degrees = (6, 8, 10)
    lower = dict.fromkeys(degrees, Q(0))
    upper = dict.fromkeys(degrees, Q(0))
    for i in range(panels):
        t = Q(2*i + 1, 2*panels)
        weight = positive_power(Interval(1 + q.lo*t*t, 1 + q.hi*t*t), -17, 2)
        for j in degrees:
            lower[j] += t**j * weight.lo
            upper[j] += t**j * weight.hi
    moments = {}
    for j in degrees:
        # For W=(1+q*t*t)**(-17/4) and q<=3/4, |W|<=1, |W'|<=7, |W''|<=57.
        # The product rule bounds |(t**j W)''| by j*(j-1) + 14*j + 57.
        error = Q(j*(j-1) + 14*j + 57, 24*panels**2)
        moments[j] = Interval(lower[j]/panels - error, upper[j]/panels + error)
    return moments


def peak_pressure(q, panels):
    """Integrate the degree-two and degree-four sources separately."""
    q2 = q*q
    one_plus_q = Interval(1 + q.lo, 1 + q.hi)
    interior = interior_moments(q, panels)
    # J_j = integral_R^infinity t**j (1+t*t)**(-17/4) dt, R=sqrt(q).
    j1 = positive_power(one_plus_q, -13, 2).scale(Q(2, 13))
    j3 = positive_power(one_plus_q, -9, 2).scale(Q(2, 9)) - j1
    h2 = q2.scale(Q(1, 5)) * ((q*interior[8]).scale(Q(1, 4)) - interior[6])
    h2 += q.scale(Q(1, 5)) * (j3.scale(Q(1, 4)) - j1)
    h4 = (q2*q*interior[10] + q2*j1).scale(Q(1, 9))
    return (h2 + h4).scale(Q(9, 4))


class ContinuumPeakSignTests(unittest.TestCase):
    def test_cartesian_source_identity(self):
        # The cleared difference has coordinate degree <=8. Nine distinct nodes
        # per coordinate suffice by polynomial interpolation.
        for x, y, z in product(range(-4, 5), repeat=3):
            m0, m2 = cartesian_jacobian_numerators(x, y, z)
            rho2 = x*x + y*y + z*z
            h2 = x*x - y*y
            h4 = h2*(rho2 - 7*z*z)
            expected = Q(9, 4)*(1 + rho2)**2*((Q(rho2, 4) - 1)*h2 + h4)
            actual = 2*sum(m0[i][j] * m2[j][i] for i, j in product(range(3), repeat=2))
            self.assertEqual(actual, expected, (x, y, z))
            self.assertEqual(sum(m0[i][i] for i in range(3)), 0, (x, y, z))
            self.assertEqual(sum(m2[i][i] for i in range(3)), 0, (x, y, z))

    def test_origin_from_newtonian_moment(self):
        # The degree-four term contributes no Hessian at zero. For H2 the
        # leading coefficient is (9/20) * integral t*w(t)*(-1+t*t/4) dt.
        j1 = Q(2, 13)
        j3 = Q(2, 9) - j1
        h2_coefficient = Q(9, 20)*(-j1 + j3/4)
        half_hessian_difference = 2*h2_coefficient
        self.assertEqual(half_hessian_difference, Q(-8, 65))
        self.assertEqual(1/(1 + half_hessian_difference), Q(65, 57))

    def test_peak_continuum_sign_and_normalization(self):
        sqrt13 = root_bounds(Q(13), 1)
        self.assertLessEqual(sqrt13.lo**2, 13)
        self.assertGreater(sqrt13.hi**2, 13)
        q = Interval(Q(44), Q(44)) - sqrt13.scale(12)
        self.assertGreater(q.lo, 0)
        self.assertLess(q.hi, Q(3, 4))
        # g(1)>1/8 after raising the positive quantities to the eighth power.
        self.assertGreater(7**8, 2**17)
        radius = positive_power(q, 1, 1)
        gamma = q * Interval(1 - q.hi/8, 1 - q.lo/8) * positive_power(
            Interval(1 + q.lo, 1 + q.hi), -17, 3
        )
        self.assertGreater(gamma.lo, 0)
        pressure = peak_pressure(q, MIDPOINT_PANELS)
        self.assertLess(pressure.hi, 0)
        # First enclose P2 itself. The torque is 2*P2 and the circulation
        # damping is gamma/9. Check the scale to catch a factor-of-two error.
        self.assertGreater(pressure.lo, Q(-5500, 10**6))
        self.assertLess(pressure.hi, Q(-5499, 10**6))
        torque = pressure.scale(2)
        peak_c0 = gamma.scale(Q(1, 9)).divided_by(torque)
        self.assertGreater(peak_c0.lo, Q(-20910, 10**4))
        self.assertLess(peak_c0.hi, Q(-20908, 10**4))
        origin_peak_residual = gamma.scale(Q(1, 9)) - torque.scale(Q(65, 57))
        self.assertGreater(origin_peak_residual.lo, 0)
        print("\nCertified intervals (decimal endpoints rounded outward)", flush=True)
        for name, value in (
            ("r_*", radius),
            ("Gamma_2*", gamma),
            ("P_2*", pressure),
            ("2P_2*", torque),
            ("c0 at peak", peak_c0),
            ("peak residual at c0 = 65/57", origin_peak_residual),
        ):
            print(f"{name:28s} {value.display()}", flush=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
