r"""Independent all-entries witness for the four-mode 14x14 circulation matrix. Standard library only.

Claude Sonnet 5.5 (claude-sonnet-5-5), lane claude-code:e9bf980c-46e2-4d0c-9cfb-e49bac359460, 2026-11-22.

Recomputes every entry of the normalized circulation matrix in floating point and shares no code with the exact
rational integrator: the velocity fields are coded from the proof's formulas, Jacobians come from the complex step,
and the edge integrals use Gauss-Legendre nodes computed here. Compare with the checker's rational centers:

    require_match(center_rows, squares, tolerance=1e-8)

Guards are explicit exceptions, so python -O cannot strip them. A scale error in any row or column changes entries
by far more than the tolerance, so the one-sided inverse-norm bound can no longer hide it. Cost: about a second.
"""
import math

MODES = (0, 2, 4, 6)
PAIRS = [(a, b) for index, a in enumerate(MODES) for b in MODES[index:]]
# My column order is b0,b2,b4,b6 then the pairs (0,0),(0,2),(0,4),(0,6),(2,2),(2,4),(2,6),(4,4),(4,6),(6,6).
# The checker's order is b0,b2,b4, b0^2,b0b2,b0b4,b2^2,b2b4,b4^2, b6, b0b6,b2b6,b4b6, b6^2.
MY_TO_CHECKER = (0, 1, 2, 9, 3, 4, 5, 10, 6, 7, 11, 8, 12, 13)


def gauss_legendre(n):
    nodes, weights = [], []
    for i in range(n):
        x = math.cos(math.pi * (i + 0.75) / (n + 0.5))
        for _ in range(100):
            p0, p1 = 1.0, x
            for k in range(2, n + 1):
                p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
            dp = n * (x * p1 - p0) / (x * x - 1)
            step = p1 / dp
            x -= step
            if abs(step) < 1e-16:
                break
        p0, p1 = 1.0, x
        for k in range(2, n + 1):
            p0, p1 = p1, ((2 * k - 1) * x * p1 - (k - 1) * p0) / k
        dp = n * (x * p1 - p0) / (x * x - 1)
        nodes.append(x)
        weights.append(2 / ((1 - x * x) * dp * dp))
    if abs(sum(weights) - 2) > 1e-12:
        raise ValueError("Gauss-Legendre weights do not sum to 2")
    return nodes, weights


def velocity(k, x, y, z):
    d = 1 + x * x + y * y + z * z
    if k in (0, 2):
        f, fp = d ** -1.125, -1.125 * d ** -2.125
        if k == 0:
            t = f / 2 + z * z * fp
            return (-x * t, -y * t, z * (f + (x * x + y * y) * fp))
        return (-f * x - 2 * fp * x * y * y, f * y + 2 * fp * x * x * y, 0 * x)
    if k == 4:
        h, hx, hy, q = -x**3 * y + x * y**3, -3 * x * x * y + y**3, -x**3 + 3 * x * y * y, 17 / 8
    else:
        h = -x**5 * y + (10 / 3) * x**3 * y**3 - x * y**5
        hx = -5 * x**4 * y + 10 * x * x * y**3 - y**5
        hy = -x**5 + 10 * x**3 * y * y - 5 * x * y**4
        q = 25 / 8
    return (hy * d ** -q - 2 * q * y * h * d ** (-q - 1), -hx * d ** -q + 2 * q * x * h * d ** (-q - 1), 0 * x)


def jacobian(k, point, h=1e-30):
    jac = [[0.0] * 3 for _ in range(3)]
    for j in range(3):
        shifted = list(point)
        shifted[j] = complex(point[j], h)
        out = velocity(k, *shifted)
        for i in range(3):
            jac[i][j] = out[i].imag / h
    return jac


def columns_at(point):
    v = {k: velocity(k, *point) for k in MODES}
    jac = {k: jacobian(k, point) for k in MODES}

    def times(k, vec):
        return [sum(jac[k][i][j] * vec[j] for j in range(3)) for i in range(3)]

    cols = [[5 / 9 * v[k][i] + 4 / 9 * c for i, c in enumerate(times(k, point))] for k in MODES]
    for a, b in PAIRS:
        col = times(a, v[b])
        if a != b:
            col = [u + w for u, w in zip(col, times(b, v[a]))]
        cols.append(col)
    return cols


def independent_matrix(squares, nodes=48):
    xs, ws = gauss_legendre(nodes)
    matrix = []
    for sq in squares:
        n = int(sq[0])
        level, u0, u1, v0, v1 = (value / 4 for value in sq[1:])
        i, j = (n + 1) % 3, (n + 2) % 3
        side = u1 - u0
        corners = [(u0, v0), (u1, v0), (u1, v1), (u0, v1), (u0, v0)]
        row = [0.0] * 14
        for (a0, b0), (a1, b1) in zip(corners, corners[1:]):
            for x, w in zip(xs, ws):
                t = 0.5 * x + 0.5
                point = [0.0, 0.0, 0.0]
                point[n], point[i], point[j] = level, a0 + (a1 - a0) * t, b0 + (b1 - b0) * t
                for c, col in enumerate(columns_at(point)):
                    row[c] += 0.5 * w * ((a1 - a0) * col[i] + (b1 - b0) * col[j])
        mine = [value / side for value in row]
        matrix.append([mine[MY_TO_CHECKER.index(c)] for c in range(14)])
    return matrix


def require_match(center, squares, tolerance=1e-8):
    if len(center) != 14 or any(len(r) != 14 for r in center):
        raise ValueError("expected a 14 x 14 matrix")
    if not math.isfinite(tolerance) or tolerance < 0:
        raise ValueError("expected a finite nonnegative tolerance")
    mine = independent_matrix(squares)
    worst, where = 0.0, None
    for i in range(14):
        for j in range(14):
            reference = float(center[i][j])
            observed = mine[i][j]
            if not math.isfinite(reference):
                raise ValueError(f"non-finite reference at entry {(i, j)}")
            if not math.isfinite(observed):
                raise ValueError(f"non-finite witness value at entry {(i, j)}")
            diff = abs(reference - observed)
            if not math.isfinite(diff):
                raise ValueError(f"non-finite difference at entry {(i, j)}")
            if diff > worst:
                worst, where = diff, (i, j)
    if worst > tolerance:
        raise ValueError(f"entry {where} differs from the independent value by {worst:.3e} (tolerance {tolerance:.0e})")
    return worst
