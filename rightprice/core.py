"""Exact small-scale laboratory on the limits of market efficiency.

Model (formalised by this lab from the abstract of Sonntag, arXiv:2612.40434;
the paper's four laws, continuous-trading limit and Lean cores are NOT
reproduced):

- Fundamental value ``v`` with a discrete prior, noise order flow ``u``,
  one strategic insider who knows ``v`` and submits order ``x(v)``
  (possibly randomised), total flow ``y = x + u`` and a competitive
  market maker who posts ``p(y) = E[v | y]`` under the insider's strategy.
- Remaining inefficiency is ``R = E[Var(v | y)] / Var(v)``: the share of
  prior variance the price leaves unresolved.
- A strategy is an equilibrium when every type's order is a best response
  to the price schedule its own strategy induces (off-support prices by
  linear interpolation, clamped to the value range outside the support).

All discrete computations are exact ``Fraction`` arithmetic.  Gaussian
Kyle-style formulas are closed forms evaluated in float.  Standard
library only.
"""

from collections import defaultdict
from fractions import Fraction
from itertools import product
import math
import random

F = Fraction


# --------------------------------------------------------------------------
# Discrete model
# --------------------------------------------------------------------------

def _check_dist(dist, name):
    total = sum(dist.values())
    if total != 1:
        raise ValueError(f"{name} probabilities sum to {total}, not 1")
    if any(p < 0 for p in dist.values()):
        raise ValueError(f"{name} has a negative probability")


def mean(dist):
    return sum(v * p for v, p in dist.items())


def variance(dist):
    m = mean(dist)
    return sum(p * (v - m) ** 2 for v, p in dist.items())


def deterministic(fn, vdist):
    """Strategy dict from a function x(v)."""
    return {v: {fn(v): F(1)} for v in vdist}


def linear_strategy(c, vdist):
    return deterministic(lambda v: c * v, vdist)


def flow_stats(vdist, udist, strat):
    """Price schedule, residual ratio R, insider and noise-trader profit.

    ``strat`` maps each value ``v`` to a distribution over orders ``x``.
    Returns ``(price, R, insider_profit, noise_profit)``; the market
    maker breaks even by construction (``p = E[v|y]``), so insider and
    noise profits sum to zero exactly.
    """
    _check_dist(vdist, "value")
    _check_dist(udist, "noise")
    py = defaultdict(F)
    ev = defaultdict(F)
    ev2 = defaultdict(F)
    for v, pv in vdist.items():
        _check_dist(strat[v], "strategy")
        for x, px in strat[v].items():
            for u, pu in udist.items():
                y = x + u
                w = pv * px * pu
                py[y] += w
                ev[y] += w * v
                ev2[y] += w * v * v
    price = {y: ev[y] / py[y] for y in py}
    resid = sum(py[y] * (ev2[y] / py[y] - price[y] ** 2) for y in py)
    var = variance(vdist)
    insider = sum(
        pv * px * pu * (v - price[x + u]) * x
        for v, pv in vdist.items()
        for x, px in strat[v].items()
        for u, pu in udist.items()
    )
    noise = sum(
        pv * px * pu * (v - price[x + u]) * u
        for v, pv in vdist.items()
        for x, px in strat[v].items()
        for u, pu in udist.items()
    )
    return price, resid / var, insider, noise


def extend_price(price, vdist, y):
    """Off-support price: interpolate inside, clamp to value range outside."""
    if y in price:
        return price[y]
    ys = sorted(price)
    if y < ys[0]:
        return min(vdist)
    if y > ys[-1]:
        return max(vdist)
    lo = max(t for t in ys if t < y)
    hi = min(t for t in ys if t > y)
    return price[lo] + (price[hi] - price[lo]) * (y - lo) / (hi - lo)


def deviation_payoff(v, x, price, vdist, udist):
    """Payoff of type ``v`` submitting ``x`` against a fixed price schedule."""
    return sum(pu * (v - extend_price(price, vdist, x + u)) * x
               for u, pu in udist.items())


def equilibria(vdist, udist, grid):
    """All pure strategies on ``grid`` that are best responses to themselves.

    Returns a list of ``(orders_tuple, R, insider_profit)`` with orders in
    sorted-value order.
    """
    values = sorted(vdist)
    out = []
    for xs in product(grid, repeat=len(values)):
        strat = {v: {x: F(1)} for v, x in zip(values, xs)}
        price, ratio, profit, _ = flow_stats(vdist, udist, strat)
        if all(
            deviation_payoff(v, x, price, vdist, udist)
            >= max(deviation_payoff(v, xx, price, vdist, udist) for xx in grid)
            for v, x in zip(values, xs)
        ):
            out.append((xs, ratio, profit))
    return out


def linear_scan(vdist, udist, cs):
    """(c, R, profit) for x = c*v over the given coefficients."""
    rows = []
    for c in cs:
        _, ratio, profit, _ = flow_stats(vdist, udist, linear_strategy(c, vdist))
        rows.append((c, ratio, profit))
    return rows


def best_linear(vdist, udist, cs):
    """Profit-maximising linear coefficient; ties broken toward larger R
    (the least revealing profit-maximal strategy) and also toward smaller
    R, returned as ``(least_revealing, most_revealing)`` rows."""
    rows = linear_scan(vdist, udist, cs)
    top = max(r[2] for r in rows)
    tied = [r for r in rows if r[2] == top]
    return max(tied, key=lambda r: r[1]), min(tied, key=lambda r: r[1])


def decoy_strategy(a, q, vdist):
    """Trade a*v with probability 1-q and the decoy -a*v with probability q."""
    return {v: {a * v: 1 - q, -a * v: q} for v in vdist}


def capped_strategy(c, cap, vdist):
    return deterministic(lambda v: max(-cap, min(cap, c * v)), vdist)


def signal_residual(vdist, edist):
    """R when a public signal s = v + eps is observed (no strategic trade)."""
    strat = deterministic(lambda v: v, vdist)
    _, ratio, _, _ = flow_stats(vdist, edist, strat)
    return ratio


def quantizer_residual(n, k):
    """Optimal contiguous k-cell partition of v uniform on {0..n-1}.

    Exact DP; returns R = E[Var(v|cell)] / Var(v).
    """
    if k >= n:
        return F(0)
    # cost(i, j): sum of squared deviations of {i..j-1} about its mean
    def cost(i, j):
        m = j - i
        if m == 0:
            return F(0)
        s = sum(range(i, j))
        s2 = sum(t * t for t in range(i, j))
        return F(s2) - F(s * s, m)
    inf = None
    dp = [cost(0, j) for j in range(n + 1)]
    for _ in range(2, k + 1):
        new = [inf] * (n + 1)
        for j in range(n + 1):
            cand = [dp[i] + cost(i, j) for i in range(j) if dp[i] is not None]
            new[j] = min(cand) if cand else None
        dp = new
    resid = dp[n] / n
    var = F(n * n - 1, 12)
    return resid / var


def rounded_price_residual(vdist, udist, strat, tick):
    """E[(v - round_tick(p))^2] / Var(v) and insider profit at rounded prices."""
    price, _, _, _ = flow_stats(vdist, udist, strat)

    def rnd(p):
        sign = F(1) if p >= 0 else F(-1)
        return sign * F(math.floor(abs(p) / tick + F(1, 2))) * tick

    var = variance(vdist)
    mse = F(0)
    profit = F(0)
    for v, pv in vdist.items():
        for x, px in strat[v].items():
            for u, pu in udist.items():
                w = pv * px * pu
                rp = rnd(price[x + u])
                mse += w * (v - rp) ** 2
                profit += w * (v - rp) * x
    return mse / var, profit


def risk_averse_scan(vdist, udist, gammas, cs):
    """Insider maximises E[profit] - gamma/2 * Var(profit) over x = c*v,
    taking the price schedule of each candidate strategy as given (the
    schedule is recomputed per c, as in the linear scan)."""
    rows = []
    for gamma in gammas:
        best = None
        for c in cs:
            strat = linear_strategy(c, vdist)
            price, ratio, profit, _ = flow_stats(vdist, udist, strat)
            second = sum(
                pv * pu * ((v - price[c * v + u]) * c * v) ** 2
                for v, pv in vdist.items() for u, pu in udist.items()
            )
            util = profit - gamma / 2 * (second - profit ** 2)
            if best is None or util > best[3]:
                best = (gamma, c, ratio, util, profit)
        rows.append(best)
    return rows


# --------------------------------------------------------------------------
# Gaussian Kyle-style closed forms (float)
# --------------------------------------------------------------------------

def gaussian_kyle(sigma_v, sigma_u, n_insiders=1):
    """One-shot Kyle equilibrium with N symmetric informed insiders.

    Returns dict with beta (order per unit value, each insider), lam
    (price impact), R = 1/(N+1), profit per insider and in total.
    """
    n = n_insiders
    beta = sigma_u / (math.sqrt(n) * sigma_v)
    lam = math.sqrt(n) / (n + 1) * sigma_v / sigma_u
    profit_each = sigma_v * sigma_u / (math.sqrt(n) * (n + 1))
    return {
        "beta": beta,
        "lam": lam,
        "R": 1.0 / (n + 1),
        "profit_each": profit_each,
        "profit_total": n * profit_each,
    }


def committed_lambda(lam, sigma_v, sigma_u):
    """Market maker commits to p = lam*y; insider best-responds x = v/(2 lam).

    Returns R, insider profit, market-maker expected profit (negative =
    subsidy that committed capacity must fund) and noise-trader profit.
    """
    beta = 1.0 / (2.0 * lam)
    ratio = sigma_u ** 2 / (beta ** 2 * sigma_v ** 2 + sigma_u ** 2)
    insider = sigma_v ** 2 / (4.0 * lam)
    maker = lam * sigma_u ** 2 - sigma_v ** 2 / (4.0 * lam)
    return {
        "beta": beta,
        "R": ratio,
        "insider": insider,
        "maker": maker,
        "noise": -(insider + maker),
    }


def uniform_noise_binary(a):
    """v = +-1, u ~ Uniform[-1, 1], x = a*v with 0 <= a <= 1.

    Overlap region |y| < 1-a leaves the price at 0; outside it the value
    is revealed.  Returns (R, profit) = (1-a, a(1-a)) exactly.
    """
    return 1 - a, a * (1 - a)


def repeated_rounds(rounds, snr=1.0):
    """R after T rounds of fresh noise, each round adding signal-to-noise
    ``snr`` to posterior precision (exogenous splitting, myopic rounds)."""
    return 1.0 / (1.0 + rounds * snr)


def moving_fundamental_floor(q, r):
    """Steady-state posterior variance of a random-walk fundamental
    (innovation variance q per step) observed with noise variance r:
    the Kalman floor (-q + sqrt(q^2 + 4 r q)) / 2, positive even when
    observation is free."""
    return (-q + math.sqrt(q * q + 4.0 * r * q)) / 2.0


def estimate_R_mc(sigma_v, sigma_u, samples, seed=20261226):
    """Monte Carlo estimate of R = E[(v-p)^2]/Var(v) in one-shot Kyle,
    with the naive plug-in estimator a researcher would compute from
    (v, p) pairs.  Returns (estimate, standard error)."""
    eq = gaussian_kyle(sigma_v, sigma_u)
    rng = random.Random(seed)
    errs = []
    for _ in range(samples):
        v = rng.gauss(0.0, sigma_v)
        u = rng.gauss(0.0, sigma_u)
        p = eq["lam"] * (eq["beta"] * v + u)
        errs.append((v - p) ** 2)
    m = sum(errs) / samples
    var = sum((e - m) ** 2 for e in errs) / (samples - 1)
    return m / sigma_v ** 2, math.sqrt(var / samples) / sigma_v ** 2
