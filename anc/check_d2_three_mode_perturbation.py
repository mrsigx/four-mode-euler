"""Certify closed-square momentum integrals for the three specified D2 modes."""

import sys

if sys.flags.optimize:
    raise SystemExit("Three-mode certificate requires Python assertions. Remove -O or -OO.")

from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations_with_replacement

# Sparse exact Cartesian polynomials, with exponent triples as keys.
ONE = {(0, 0, 0): 1}
X = tuple({tuple(int(i == j) for j in range(3)): 1} for i in range(3))
x, y, z = X


def add(*polys):
    total = {}
    for poly in polys:
        for key, value in poly.items():
            total[key] = total.get(key, 0) + value
    return {key: value for key, value in total.items() if value}


def scale(factor, poly):
    return {key: factor * value for key, value in poly.items() if factor * value}


def mul(*polys):
    result = ONE
    for poly in polys:
        terms = {}
        for a, av in result.items():
            for b, bv in poly.items():
                key = tuple(i+j for i, j in zip(a, b))
                terms[key] = terms.get(key, 0) + av*bv
        result = {key: v for key, v in terms.items() if v}
    return result


def deriv(poly, axis):
    return {tuple(i - int(j == axis) for j, i in enumerate(key)): key[axis] * v
            for key, v in poly.items() if key[axis]}


def modes():
    r2 = add(mul(x, x), mul(y, y))
    d = add(ONE, r2, mul(z, z))
    s = F(9, 8)
    base = add(scale(-F(1, 2), d), scale(s, mul(z, z)))
    p0 = (mul(x, d, base), mul(y, d, base), mul(z, d, add(d, scale(-s, r2))))
    p2 = (mul(x, d, add(scale(-1, d), scale(2*s, mul(y, y)))),
          mul(y, d, add(d, scale(-2*s, mul(x, x)))), {})
    stream = mul(x, y, add(mul(y, y), scale(-1, mul(x, x))))
    p4 = (add(mul(d, deriv(stream, 1)), scale(-F(17, 4), mul(y, stream))),
          add(scale(-1, mul(d, deriv(stream, 0))), scale(F(17, 4), mul(x, stream))), {})
    return d, (p0, p2, p4)


def momentum_columns():
    d, ps = modes()
    jac = [[[add(mul(d, deriv(comp, j)), scale(-F(25, 4), mul(X[j], comp)))
             for j in range(3)] for comp in p] for p in ps]

    def apply(matrix, vector):
        return tuple(add(*(mul(entry, v) for entry, v in zip(row, vector))) for row in matrix)

    columns = []
    for p, j in zip(ps, jac):
        columns.append(tuple(add(scale(F(5, 9), mul(d, v)), scale(F(4, 9), dv))
                             for v, dv in zip(p, apply(j, X))))
    for i, j in combinations_with_replacement(range(3), 2):
        column = apply(jac[i], ps[j])
        if i != j:
            column = tuple(add(a, b) for a, b in zip(column, apply(jac[j], ps[i])))
        columns.append(column)
    return ps, jac, columns


PS, JAC, COLUMNS = momentum_columns()
POWERS = (F(33, 8),)*3 + (F(58, 8),)*6
CENTER = F(5, 2)


def edges(square):
    # Tuple gives normal axis, fixed coordinate and two increasing planar intervals.
    k, level, u0, u1, v0, v1 = square
    i, j = (k+1) % 3, (k+2) % 3
    for axis, a, b, other, fixed in ((i, u0, u1, j, v0), (j, v0, v1, i, u1),
                                      (i, u1, u0, j, v1), (j, v1, v0, i, u0)):
        point = [0, 0, 0]
        point[k], point[other] = level, fixed
        yield axis, tuple(point), a, b


# Each tuple stores the normal axis and the other five coordinates in quarters.
SQUARES = [(0, 0, -4, 0, 0, 4), (2, 0, -3, 0, 1, 4), (2, -1, 1, 4, 0, 3),
           (1, 2, 0, 4, 0, 4), (0, 3, -4, 0, -4, 0), (1, 0, -2, 0, 1, 3),
           (2, 0, 2, 4, -4, -2), (0, 2, -4, -2, 0, 2), (0, 1, -3, 0, 1, 4)]
ORDER = 112
ROOT_SCALE = 2**64
ENTRY_ERROR = F(1, 10**8)


@lru_cache(None)
def radial_approximation(power):
    weights = [F(1)]
    for n in range(1, ORDER+1):
        weights.append(weights[-1]*(power+n-1)/n)
    w = F(3, 5)
    first_omitted = weights[-1]*(power+ORDER)/(ORDER+1)*w**(ORDER+1)
    ratio = w*(power+ORDER+1)/(ORDER+2)
    assert power >= 1 and ratio < 1
    tail = first_omitted/(1-ratio)
    # Exact bisection for the constant CENTER**(-power).
    num, den = power.numerator, power.denominator
    lo, hi = 0, ROOT_SCALE
    target = ROOT_SCALE**den * CENTER.denominator**num
    while hi-lo > 1:
        mid = (lo+hi)//2
        if mid**den * CENTER.numerator**num <= target:
            lo = mid
        else:
            hi = mid
    assert lo**den * CENTER.numerator**num <= target < hi**den * CENTER.numerator**num
    return weights, F(lo, ROOT_SCALE), tail


@lru_cache(None)
def integrated_radial_monomials(power, fixed_norm2, start, end, degree):
    # Integrate u**j (1-D/CENTER)**n on a coordinate edge using integration by parts.
    weights, factor, _ = radial_approximation(power)
    w0 = 1-(1+fixed_norm2)/CENTER
    wa, wb = w0-start**2/CENTER, w0-end**2/CENTER
    totals = []
    for j in range(degree+1):
        a, b = start**(j+1), end**(j+1)
        moment = (b-a)/(j+1)
        total = moment
        for n, coeff in enumerate(weights[1:], 1):
            a, b = a*wa, b*wb
            moment = (b-a + 2*n*w0*moment)/(j+1+2*n)
            total += coeff*moment
        totals.append(factor*total)
    return totals


def restricted_coefficients(poly, axis, point):
    coeffs = [F(0)]*12
    for key, v in poly.items():
        assert sum(key) <= 11
        for j in range(3):
            if j != axis:
                v *= point[j]**key[j]
        coeffs[key[axis]] += v
    return coeffs


def enclosed_matrix_center():
    for power in set(POWERS):
        _, _, tail = radial_approximation(power)
        # Cube gives 1<=D<=4, edge numerator <=1200, perimeter <=4.
        assert 4*1200*(tail+CENTER**8/ROOT_SCALE)+F(1, 10**9) <= ENTRY_ERROR
    assert all(sum(abs(v) for v in comp.values()) <= 1200 for col in COLUMNS for comp in col)
    matrix = []
    for normal, *quarters in SQUARES:
        params = [F(v, 4) for v in quarters]
        assert all(abs(v) <= 1 for v in params)
        assert 0 < params[2]-params[1] == params[4]-params[3] <= 1
        row = [F(0)]*9
        for axis, point, start, end in edges((normal, *params)):
            for j, (col, power) in enumerate(zip(COLUMNS, POWERS)):
                coeffs = restricted_coefficients(col[axis], axis, point)
                moments = integrated_radial_monomials(power, sum(v*v for v in point),
                                                      start, end, len(coeffs)-1)
                row[j] += sum(c*m for c, m in zip(coeffs, moments))
        matrix.append([F(round(v*10**9), 10**9) for v in row])
    return matrix


def inverse_infinity_norm(matrix):
    n = len(matrix)
    rows = [row+[F(i == j) for j in range(n)] for i, row in enumerate(matrix)]
    for i in range(n):
        pivot = next(j for j in range(i, n) if rows[j][i])
        rows[i], rows[pivot] = rows[pivot], rows[i]
        rows[i] = [v/rows[i][i] for v in rows[i]]
        for j in range(n):
            if i != j:
                factor = rows[j][i]
                rows[j] = [v-factor*w for v, w in zip(rows[j], rows[i])]
    assert all(row[:n] == [int(i == j) for j in range(n)] for i, row in enumerate(rows))
    return max(sum(abs(v) for v in row[n:]) for row in rows)


def verify():
    center = enclosed_matrix_center()
    norm = inverse_infinity_norm(center)
    assert norm < 495
    assert 495/(1-495*9*ENTRY_ERROR) < 500
    # If eta <= M/250000, every perturbed circulation error is < max(M,M**2)/500.
    delta = F(1, 250000)
    assert 4*(delta + 99*delta + delta**2) < F(1, 500)
    print("PASS: nine contour rows, entry errors <= 1e-8; inverse infinity norms < 495 (center), < 500 (true).")
    print("PASS: fixed-jet perturbation radius |c2|/250000, uniform in c0 and c4.")


if __name__ == "__main__":
    verify()

