"""Print the 10 exact benchmark tables for ecovideo-lab.

Run:  python3 -m benchmarks.run
"""

from fractions import Fraction as F

from ecovideo.core import (
    STRATEGIES, alloc_dp, alloc_dp_seam, census, concentration,
    evaluate, fusion_mse, marginal_shares, min_budget_for_share,
    optimal_alpha, overhead_adjusted_gain, regret_under_estimation,
    seam_count, shift_regret, shrunk_estimates, speedup_at_share,
    total_gain, variance_decomposition,
)

BUDGETS = [F(35 * i) for i in range(1, 9)]


def fmt(x):
    return f"{float(x):.4f}"


def table(title, header, rows):
    print(f"\n## {title}\n")
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for row in rows:
        print("| " + " | ".join(str(c) for c in row) + " |")


def main():
    print(f"total gain {fmt(total_gain())} over 48 cells")

    shares = marginal_shares()
    table("1. Marginal gain share per dimension level",
          ["dimension", "level shares"],
          [[k, ", ".join(fmt(x) for x in v)] for k, v in shares.items()])

    vd = variance_decomposition()
    table("2. Variance decomposition of cell gain",
          ["component", "share"],
          [[k, fmt(v)] for k, v in vd.items() if k != "total_variance"])

    conc = concentration()
    table("3. Concentration: cumulative gain share of top-k cells",
          ["k", "share"],
          [[k, fmt(conc[k - 1])] for k in (2, 4, 8, 12, 16, 24, 32, 48)])

    rows = []
    for b in BUDGETS:
        rows.append([fmt(b)] + [fmt(evaluate(fn(b))[0])
                                for fn in STRATEGIES.values()])
    table("4. Gain by strategy and extra-compute budget",
          ["budget"] + list(STRATEGIES), rows)

    rows = [[fmt(s), fmt(min_budget_for_share(s)), fmt(speedup_at_share(s))]
            for s in (F(1, 2), F(3, 4), F(9, 10), F(19, 20), F(99, 100))]
    table("5. Speedup vs large-only at gain-share targets (DP)",
          ["gain share", "min extra budget", "speedup"], rows)

    rows = []
    for seam in (F(0), F(1, 16), F(1, 8), F(1, 4), F(1, 2)):
        plain = alloc_dp(F(140))
        aware = alloc_dp_seam(F(140), seam)
        rows.append([fmt(seam), fmt(evaluate(plain, seam=seam)[0]),
                     seam_count(plain),
                     fmt(evaluate(aware, seam=seam)[0]),
                     seam_count(aware), len(aware)])
    table("6. Seam penalty at budget 140: seam-blind DP vs seam-aware DP",
          ["seam", "blind gain", "blind seams", "aware gain",
           "aware seams", "aware cells"], rows)

    rows = []
    for delta in (F(0), F(1, 8), F(1, 4), F(1, 2), F(3, 4)):
        row = [fmt(delta), fmt(regret_under_estimation(F(140), delta))]
        for shrink in (F(1, 4), F(1, 2)):
            sel = alloc_dp(F(140),
                           gains=shrunk_estimates(delta, shrink, dim=2))
            row.append(fmt(evaluate(sel)[0]))
        for shrink in (F(1, 4), F(1, 2)):
            sel = alloc_dp(F(140),
                           gains=shrunk_estimates(delta, shrink, dim=0))
            row.append(fmt(evaluate(sel)[0]))
        rows.append(row)
    table("7. Estimation error delta: regret, and true gain after shrinkage",
          ["delta", "regret", "region-shrink 1/4", "region-shrink 1/2",
           "step-shrink 1/4", "step-shrink 1/2"], rows)

    rows = []
    for corr in (F(0), F(1, 32), F(1, 16), F(1, 8), F(1, 4)):
        a = optimal_alpha(F(1), F(1, 16), corr)
        rows.append([fmt(corr), fmt(a), fmt(fusion_mse(a, F(1), F(1, 16), corr)),
                     fmt(fusion_mse(F(1), F(1), F(1, 16), corr))])
    table("8. Smooth fusion: optimal alpha (err_small=1, err_large=1/16)",
          ["error corr", "alpha*", "MSE(alpha*)", "MSE(alpha=1)"], rows)

    rows = []
    for oh in (F(0), F(1, 16), F(1, 8), F(1, 4)):
        rows.append([fmt(oh)] + [fmt(overhead_adjusted_gain(fn(F(140)), oh))
                                 for fn in STRATEGIES.values()])
    table("9. Per-cell orchestration overhead at budget 140",
          ["overhead/cell"] + list(STRATEGIES), rows)

    regret, old, new = shift_regret(F(140))
    wins, total = census(BUDGETS, [F(0), F(1, 16), F(1, 8), F(1, 4), F(1, 2)])
    table("10. Census wins (budget x seam) and hotspot-shift regret",
          ["strategy", "wins"],
          [[k, f"{v}/{total}"] for k, v in wins.items()]
          + [["shift regret @140", fmt(regret)],
             ["old-layout gain under shift", fmt(old)],
             ["re-optimised gain", fmt(new)]])


if __name__ == "__main__":
    main()
