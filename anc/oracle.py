"""Independent Stokes enclosure for the normalized z=0, row 2 linear-U2 integral."""
from fractions import Fraction as F


def inverse_power_bounds(base, k, bits=80):
    """Bracket base**(-k/8) using integer comparisons; base >= 1."""
    unit = 1 << bits
    target = unit**8 * base.denominator**k
    scale = base.numerator**k
    low, high = 0, unit + 1
    while high - low > 1:
        midpoint = (low + high) // 2
        if midpoint**8 * scale <= target:
            low = midpoint
        else:
            high = midpoint
    return F(low, unit), F(high, unit)


def oracle_bounds():
    s, alpha, side = F(9, 8), F(4, 9), F(1, 2)
    lo = hi = F(0)
    # x^2 ranges from 1 to 1/4 and y^2 from 1/4 to 0. Two reversals cancel.
    corners = [(1, F(1, 4), 1), (F(1, 4), F(1, 4), -1),
               (1, 0, -1), (F(1, 4), 0, 1)]
    for u, v, sign in corners:
        for c, p in [(4*s*(s-2), s+1), (-4*s*(s+1), s+2)]:
            for weight, n in [(c*(1+2*alpha-2*alpha*p), p), (2*alpha*p*c, p+1)]:
                k = 8*(n-2)
                if k.denominator != 1:
                    raise ArithmeticError("Unexpected exponent")
                low, high = inverse_power_bounds(1+u+v, int(k))
                coefficient = sign*weight / ((1-n)*(2-n)*4*side)
                lo += min(coefficient*low, coefficient*high)
                hi += max(coefficient*low, coefficient*high)
    return lo, hi


if __name__ == "__main__":
    lo, hi = oracle_bounds()
    anchor = F(-278890853953, 10**12)
    if not anchor-F(1,10**12) <= lo <= hi <= anchor+F(1,10**12):
        raise ArithmeticError("Published independent reference outside tolerance")
    print("Exact Stokes enclosure:", lo, hi)
