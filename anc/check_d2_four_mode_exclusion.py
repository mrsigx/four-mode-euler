"""Exact local-jet and fourteen-square certificate for the specified four D2 modes."""
import sys

if sys.flags.optimize:
    raise SystemExit("Four-mode certificate requires Python assertions. Remove -O or -OO.")

from fractions import Fraction as F
from pathlib import Path
import runpy
import unittest


HERE = Path(__file__).resolve().parent
three = runpy.run_path(str(HERE / "check_d2_three_mode_perturbation.py"))
witness = runpy.run_path(str(HERE / "independent_matrix_witness.py"))
add, mul, scale, deriv = (three[name] for name in ("add", "mul", "scale", "deriv"))
X = three["X"]
x, y, z = X
D, old_modes = three["modes"]()
S6 = F(25, 8)
# -Im((x+iy)^6)/6.
H6 = add(scale(-1, mul(x, x, x, x, x, y)), scale(F(10, 3), mul(x, x, x, y, y, y)),
         scale(-1, mul(x, y, y, y, y, y)))
P6 = (add(mul(D, deriv(H6, 1)), scale(-2*S6, mul(y, H6))),
      add(scale(-1, mul(D, deriv(H6, 0))), scale(2*S6, mul(x, H6))), {})

# All physical coordinates after the normal-axis index are in quarters.
SQUARES = [(2, 0, -3, 0, -4, -1), (2, 0, -4, -2, -2, 0), (2, 1, 2, 4, -3, -1),
           (1, 4, -3, -1, -4, -2), (1, 4, 0, 4, 0, 4), (0, 0, -3, 0, -4, -1),
           (2, 0, -3, -1, 2, 4), (1, 0, -3, -1, -2, 0), (2, 3, -4, -2, -3, -1),
           (1, 0, -2, 0, -2, 0), (2, 0, 1, 3, -3, -1), (0, 0, 2, 4, 1, 3),
           (1, 0, -4, -2, -4, -2), (1, 2, -3, -1, 1, 3)]
ENTRY_ERROR = F(1, 10**7)


def apply(matrix, vector):
    return tuple(add(*(mul(p, v) for p, v in zip(row, vector))) for row in matrix)


def columns_and_powers():
    # U6=P6 D^(-33/8); the older numerators use D^(-25/8).
    jac6 = [[add(mul(D, deriv(p, j)), scale(-F(33, 4), mul(X[j], p)))
             for j in range(3)] for p in P6]
    linear6 = tuple(add(scale(F(5, 9), mul(D, p)), scale(F(4, 9), dv))
                    for p, dv in zip(P6, apply(jac6, X)))
    mixed6 = []
    for p, jac in zip(old_modes, three["JAC"]):
        mixed6.append(tuple(add(a, b) for a, b in zip(apply(jac, P6), apply(jac6, p))))
    columns = [*three["COLUMNS"], linear6, *mixed6, apply(jac6, P6)]
    powers = (*three["POWERS"], F(41, 8), *(F(66, 8),)*3, F(74, 8))
    return columns, powers


def restrict_to_edge(poly, axis, point):
    coeffs = [F(0)]*16
    for key, coeff in poly.items():
        assert sum(key) <= 15
        for j in range(3):
            if j != axis:
                coeff *= point[j]**key[j]
        coeffs[key[axis]] += coeff
    return coeffs


def matrix_center():
    columns, powers = columns_and_powers()
    assert len(columns) == len(powers) == len(SQUARES) == 14
    for col, power in zip(columns, powers):
        # 1<=D<=4 and |1-D/(5/2)|<=3/5. Factor is the lower endpoint of
        # the enclosure of (5/2)^(-power). Each normalized perimeter equals four.
        _, factor, tail = three["radial_approximation"](power)
        center = three["CENTER"]
        assert power <= 10
        kernel_error = factor*tail + center**10/three["ROOT_SCALE"]
        numerator_bound = max(sum(map(abs, comp.values())) for comp in col)
        assert 4*numerator_bound*kernel_error + F(1, 10**9) <= ENTRY_ERROR
    rows = []
    for normal, *quarters in SQUARES:
        params = [F(q, 4) for q in quarters]
        level, u0, u1, v0, v1 = params
        side = u1-u0
        assert 0 < side == v1-v0 <= 1 and all(abs(q) <= 1 for q in params)
        row = [F(0)]*len(columns)
        for axis, point, a, b in three["edges"]((normal, *params)):
            fixed_norm2 = sum(v*v for v in point)
            for j, (col, power) in enumerate(zip(columns, powers)):
                coeffs = restrict_to_edge(col[axis], axis, point)
                moments = three["integrated_radial_monomials"](power, fixed_norm2, a, b, 15)
                row[j] += sum(c*m for c, m in zip(coeffs, moments))
        rows.append([F(round(value/side*10**9), 10**9) for value in row])
    return rows


class FourModeTests(unittest.TestCase):
    def test_stream_and_jet(self):
        # Independently recover -Im((x+iy)^6)/6 by the binomial theorem.
        from math import comb
        stream = {(6-j, j, 0): F((-1)**((j+1)//2)*comb(6, j), 6) for j in (1, 3, 5)}
        self.assertEqual(H6, stream)
        degrees = {sum(key) for comp in P6 for key in comp}
        self.assertEqual(degrees, {5, 7})
        # Sharp Theorem 2 sum identity R_x + R_y + R_z = -8 s q c_2 = -17 c_2 and attainment point:
        s, q = F(9, 8), 1 + 2*F(4, 9)
        self.assertEqual(8*s*q, 17)
        c0, c2 = F(119, 162), F(595, 324)
        rx = s*(-7*c0 + 2*c2)*(q + c0 + 2*c2)
        ry = s*(7*c0 + 2*c2)*(q + c0 - 2*c2)
        rz = s*(-12*c2)*(q - 2*c0)
        self.assertEqual(rx + ry + rz, -17*c2)
        self.assertEqual((rx, ry, rz), (-F(17, 3)*c2, -F(17, 3)*c2, -F(17, 3)*c2))

    def test_contour_certificate(self):
        center = matrix_center()
        # Row 2, column 2: side-1/2 square, linear U2 circulation from Stokes.
        oracle = F(-278890853953, 10**12)
        self.assertLessEqual(abs(center[1][1] - oracle), ENTRY_ERROR + F(1, 10**12))
        # Every entry again, by floating-point quadrature that shares no code with the exact integrator.
        agreement = witness["require_match"](center, SQUARES)
        n = three["inverse_infinity_norm"](center)
        self.assertLess(n, 279)
        error = 14*ENTRY_ERROR
        self.assertLess(279*error, 1)
        self.assertLess(279/(1-279*error), 280)
        print("Verified 196 entries to 1e-7; inverse norm <279 (center), <280 (true).")
        print(f"Independent float recomputation agrees on all 196 entries (largest difference {agreement:.1e}).")

    def test_four_mode_envelopes(self):
        speed = F(23, 4) + 1 + 2*S6/6
        grad6 = 2*5 + 4*S6 + (4*S6+4*S6*(S6+1))/6
        self.assertLess(speed, 8)
        self.assertLess(8+13+F(1489, 64)+grad6, 78)

    def test_inclusive_endpoints(self):
        # The fixed-jet proof uses eta<=M/24000; beta needs the adverse shift.
        for denominator in (24000, 23999):
            d = F(1, denominator)
            mixed = F(78, 5) + F(8, 4)
            self.assertLess(4*((F(8, 9)+mixed)*d + F(2, 5)*d*d), F(1, 280))
        d = F(1, 55000)
        self.assertLess(4*((F(4, 3)+F(78+8, 2))*d + d*d/2), F(1, 280))


if __name__ == "__main__":
    unittest.main(verbosity=2)
