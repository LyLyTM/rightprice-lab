"""Benchmark tables for rightprice-lab (exact Fractions unless noted)."""

from fractions import Fraction as F

from rightprice.core import (
    best_linear,
    capped_strategy,
    committed_lambda,
    decoy_strategy,
    equilibria,
    estimate_R_mc,
    flow_stats,
    gaussian_kyle,
    linear_scan,
    linear_strategy,
    moving_fundamental_floor,
    quantizer_residual,
    repeated_rounds,
    risk_averse_scan,
    rounded_price_residual,
    signal_residual,
    uniform_noise_binary,
)

BINARY = {F(-1): F(1, 2), F(1): F(1, 2)}
TERNARY = {F(-1): F(1, 3), F(0): F(1, 3), F(1): F(1, 3)}
U3 = {F(-1): F(1, 3), F(0): F(1, 3), F(1): F(1, 3)}
U2 = {F(-1): F(1, 2), F(1): F(1, 2)}
BINOM = {F(-2): F(1, 4), F(0): F(1, 2), F(2): F(1, 4)}


def show(title, rows):
    print(f"\n== {title} ==")
    for row in rows:
        print("  " + "  ".join(str(c) for c in row))


def main():
    # 1. Equilibrium census, binary value, lattice noise.
    grid = [F(i, 2) for i in range(-4, 5)]
    eqs = equilibria(BINARY, U3, grid)
    show("1. equilibria v=+-1, u uniform{-1,0,1}, orders on half-grid",
         [(xs, f"R={r} ({float(r):.4f})", f"profit={p}") for xs, r, p in eqs]
         + [("count", len(eqs), "of", len(grid) ** 2, "strategies")])
    for name, ud in [("u{-1,1}", U2), ("u binom", BINOM),
                     ("u uniform{-2..2}", {F(i): F(1, 5) for i in range(-2, 3)})]:
        found = equilibria(BINARY, ud, [F(i, 2) for i in range(-6, 7)])
        print(f"  equilibria v=+-1 {name}: {found}")
    grid3 = [F(i, 2) for i in range(-2, 3)]
    eqs3 = equilibria(TERNARY, U3, grid3)
    show("1b. equilibria v in {-1,0,1}",
         [(xs, f"R={r} ({float(r):.4f})", f"profit={p}") for xs, r, p in eqs3])

    # 2. Linear strategies: profit plateau vs revelation (lattice resonance).
    rows = []
    for c in [F(0), F(1, 4), F(1, 2), F(3, 4), F(1), F(5, 4), F(3, 2), F(2)]:
        _, r, p, _ = flow_stats(BINARY, U3, linear_strategy(c, BINARY))
        rows.append((f"c={c}", f"R={r} ({float(r):.4f})", f"profit={p}"))
    show("2. x=c*v, v=+-1, u uniform{-1,0,1}", rows)

    # 3. Noise law matters: same value, different noise.
    rows = []
    for name, ud in [("u{-1,0,1}", U3), ("u{-1,1}", U2), ("u binom(-2,0,2)", BINOM)]:
        for c in [F(1, 2), F(1), F(3, 2), F(2)]:
            _, r, p, _ = flow_stats(BINARY, ud, linear_strategy(c, BINARY))
            rows.append((name, f"c={c}", f"R={r} ({float(r):.4f})", f"profit={p}"))
    show("3. noise distribution changes R at fixed strategy", rows)

    # 4. Continuous uniform noise destroys the lattice point.
    rows = []
    for a in [0.25, 0.5, 0.75, 1.0]:
        r, p = uniform_noise_binary(a)
        rows.append((f"a={a}", f"R={r:.4f}", f"profit={p:.4f}"))
    show("4. v=+-1, u~Uniform[-1,1] continuous: R=1-a, profit=a(1-a)", rows)

    # 5. Value distribution census (best linear coefficient).
    dists = {
        "binary": BINARY,
        "uniform5": {F(i): F(1, 5) for i in range(-2, 3)},
        "triangular5": {F(-2): F(1, 9), F(-1): F(2, 9), F(0): F(1, 3),
                        F(1): F(2, 9), F(2): F(1, 9)},
        "bimodal5": {F(-2): F(2, 5), F(-1): F(1, 10), F(1): F(1, 10), F(2): F(2, 5)},
        "skew(-1,3)": {F(-1): F(3, 4), F(3): F(1, 4)},
        "laplace5": {F(-2): F(1, 12), F(-1): F(1, 6), F(0): F(1, 2),
                     F(1): F(1, 6), F(2): F(1, 12)},
    }
    cs = [F(i, 20) for i in range(0, 41)]
    rows = []
    for name, dist in dists.items():
        least, most = best_linear(dist, U3, cs)
        rows.append((name,
                     f"profit={least[2]} ({float(least[2]):.4f})",
                     f"R range at max profit: {most[1]}..{least[1]}",
                     f"c {most[0]}..{least[0]}"))
    show("5. best linear strategy by value distribution (u uniform{-1,0,1})", rows)

    # 6. Gaussian Kyle: insiders, scale invariance.
    rows = []
    for n in [1, 2, 3, 4, 9]:
        eq = gaussian_kyle(1.0, 1.0, n)
        rows.append((f"N={n}", f"R={eq['R']:.4f}", f"beta={eq['beta']:.4f}",
                     f"lam={eq['lam']:.4f}", f"profit_each={eq['profit_each']:.4f}",
                     f"total={eq['profit_total']:.4f}"))
    for sv, su in [(2.0, 1.0), (1.0, 3.0), (0.5, 0.25)]:
        eq = gaussian_kyle(sv, su, 1)
        rows.append((f"sv={sv} su={su}", f"R={eq['R']:.4f}",
                     f"profit={eq['profit_each']:.4f}"))
    show("6. Gaussian one-shot Kyle (float)", rows)

    # 7. Committed price impact: efficiency vs subsidy vs info-cost cover.
    rows = []
    for lam in [0.1, 0.25, 0.5, 1.0, 2.0]:
        d = committed_lambda(lam, 1.0, 1.0)
        rows.append((f"lam={lam}", f"R={d['R']:.4f}", f"insider={d['insider']:.4f}",
                     f"maker={d['maker']:.4f}", f"noise={d['noise']:.4f}"))
    show("7. committed p=lam*y, sv=su=1 (lam=0.5 is Kyle break-even)", rows)

    # 8. Information cost / fixed charge / capacity: discontinuous entry.
    _, r_eq, p_eq, _ = flow_stats(BINARY, U3, linear_strategy(F(1), BINARY))
    rows = [(f"info cost k<{p_eq}", f"insider enters, R={r_eq}"),
            (f"info cost k>{p_eq}", "no entry, R=1")]
    for cap in [F(1, 4), F(1, 2), F(3, 4), F(1)]:
        _, r, p, _ = flow_stats(BINARY, U3, capped_strategy(F(1), cap, BINARY))
        rows.append((f"capacity cap={cap}", f"R={r} ({float(r):.4f})", f"profit={p}"))
    for q in [F(0), F(1, 10), F(1, 4), F(1, 2)]:
        _, r, p, _ = flow_stats(BINARY, U3, decoy_strategy(F(1), q, BINARY))
        rows.append((f"decoy q={q}", f"R={r} ({float(r):.4f})", f"profit={p}"))
    show("8. entry threshold, capacity cap, randomised decoy orders", rows)

    # 9. Exogenous information has no 1/3 floor; finite capacity does.
    rows = []
    for name, ed in [("eps=0", {F(0): F(1)}),
                     ("eps=+-1/2", {F(-1, 2): F(1, 2), F(1, 2): F(1, 2)}),
                     ("eps uniform{-1,0,1}", U3),
                     ("eps=+-2", {F(-2): F(1, 2), F(2): F(1, 2)})]:
        rows.append((f"public signal {name}", f"R={signal_residual(BINARY, ed)}"))
    for n in [4, 8, 16, 64]:
        for k in [2, 4, 8]:
            if k < n:
                r = quantizer_residual(n, k)
                rows.append((f"quantizer n={n} cells={k}", f"R={r} ({float(r):.4f})"))
    for q in [0.01, 0.1, 1.0]:
        rows.append((f"moving fundamental q={q} r=1",
                     f"floor={moving_fundamental_floor(q, 1.0):.4f}"))
    show("9. exogenous signal / finite-capacity channel / moving fundamental", rows)

    # 10. Rounds, tick size, risk aversion, estimation.
    rows = [(f"rounds T={t}", f"R={repeated_rounds(t):.4f}") for t in [1, 2, 3, 7, 15]]
    strat = linear_strategy(F(1), BINARY)
    for tick in [F(1, 2), F(3, 2), F(5, 2)]:
        mse, p = rounded_price_residual(BINARY, U3, strat, tick)
        rows.append((f"tick={tick}", f"MSE ratio={mse} ({float(mse):.4f})",
                     f"insider profit={p}"))
    for gamma, c, r, util, p in risk_averse_scan(
            BINARY, U3, [F(0), F(1), F(2), F(4)], [F(i, 20) for i in range(0, 41)]):
        rows.append((f"risk aversion gamma={gamma}", f"best c={c}",
                     f"R={r} ({float(r):.4f})", f"profit={p}"))
    for samples in [100, 1000, 10000]:
        est, se = estimate_R_mc(1.0, 1.0, samples)
        rows.append((f"MC estimate T={samples}", f"R_hat={est:.4f} +- {se:.4f}",
                     "true R=0.5"))
    show("10. repeated rounds / tick rounding / risk aversion / estimation", rows)


if __name__ == "__main__":
    main()
