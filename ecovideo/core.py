"""Exact rational model of tri-dimensional large/small DiT allocation.

Inspired by EcoVideo++ (arXiv:2612.41193): the capability gap between a
large and a small diffusion transformer is non-uniform across denoising
steps, temporal segments and spatial regions, so large-model compute is
allocated progressively along those three dimensions while the small model
predicts globally and predictions are fused smoothly.

This lab formalises that question on the smallest grid that still has all
three dimensions: 4 steps x 3 temporal segments x 4 spatial regions = 48
cells.  Every quantity is a ``fractions.Fraction``; every optimiser is
exact (knapsack DP, or subset DP when seam penalties couple neighbours).
Standard library only.
"""

from fractions import Fraction
from itertools import product

F = Fraction

STEPS = 4
SEGMENTS = 3
REGIONS = 4

# Capability-gap profile along each dimension (relative units).
STEP_W = (F(1, 2), F(1), F(3, 4), F(1, 4))       # middle steps hardest
SEG_W = (F(1, 2), F(1), F(3, 4))                 # middle segment hardest
REG_W = (F(1), F(1, 2), F(1, 4), F(1, 8))        # one busy region, calm rest

# Spatial regions hold different token counts, so refining a cell costs
# different amounts of large-model compute.
REG_TOKENS = (16, 8, 4, 4)
SMALL_RATE = F(1, 8)   # small-model cost per token
LARGE_RATE = F(1)      # large-model cost per token


def cells():
    """All 48 cells as (step, segment, region) triples."""
    return list(product(range(STEPS), range(SEGMENTS), range(REGIONS)))


def gain(cell, hotspot=True):
    """Quality gained by refining ``cell`` with the large model.

    Product of the three dimensional profiles, times an interaction: a
    moving subject makes region == segment (mod regions) twice as hard,
    and the hardest step amplifies the busiest region further.  The
    interaction is what a purely per-dimension allocation cannot see.
    """
    s, t, r = cell
    g = STEP_W[s] * SEG_W[t] * REG_W[r]
    if hotspot and r == t:
        g *= 2
    if hotspot and s == 1 and r == 0:
        g *= F(3, 2)
    return g


def cost(cell):
    """Extra compute to refine a cell (large instead of small tokens)."""
    return F(REG_TOKENS[cell[2]]) * (LARGE_RATE - SMALL_RATE)


def small_cost():
    return sum(F(REG_TOKENS[r]) * SMALL_RATE
               for _s, _t, r in cells())


def large_cost():
    return sum(F(REG_TOKENS[r]) * LARGE_RATE
               for _s, _t, r in cells())


def total_gain(hotspot=True):
    return sum(gain(c, hotspot) for c in cells())


def evaluate(selection, hotspot=True, seam=F(0)):
    """(gain, extra_cost) of a set of refined cells, seam penalty applied.

    A seam is an adjacent pair in the *output video* -- spatial neighbours
    within a slice, or the same region in neighbouring temporal segments
    -- where exactly one side is refined: the fusion boundary.  Different
    denoising steps do not seam against each other in the output, so step
    adjacency is not charged.  Each seam subtracts ``seam`` from the
    realised gain.
    """
    sel = set(selection)
    g = sum(gain(c, hotspot) for c in sel)
    if seam:
        g -= seam * seam_count(sel)
    return g, sum(cost(c) for c in sel)


def seam_count(selection):
    sel = set(selection)
    n = 0
    for s, t, r in cells():
        for nb in ((s, t, r + 1), (s, t + 1, r)):
            if nb[0] < STEPS and nb[1] < SEGMENTS and nb[2] < REGIONS:
                if ((s, t, r) in sel) != (nb in sel):
                    n += 1
    return n


# --------------------------------------------------------------------------
# Allocation strategies.  Each takes an extra-compute budget and returns a
# set of cells whose total extra cost does not exceed it.
# --------------------------------------------------------------------------

def alloc_step_uniform(budget, hotspot=True):
    """Existing practice: whole denoising steps go to the large model.

    Steps are taken in order of total gain until the budget runs out;
    within a step every segment/region is refined uniformly.
    """
    order = sorted(range(STEPS),
                   key=lambda s: -sum(gain((s, t, r), hotspot)
                                      for t in range(SEGMENTS)
                                      for r in range(REGIONS)))
    sel, spent = set(), F(0)
    for s in order:
        layer = {(s, t, r) for t in range(SEGMENTS) for r in range(REGIONS)}
        c = sum(cost(x) for x in layer)
        if spent + c <= budget:
            sel |= layer
            spent += c
    return sel


def alloc_greedy(budget, key, hotspot=True, gains=None):
    """Greedy by ``key(cell, gain)`` descending, skipping what doesn't fit."""
    g = gains or {c: gain(c, hotspot) for c in cells()}
    order = sorted(cells(), key=lambda c: -key(c, g[c]))
    sel, spent = set(), F(0)
    for c in order:
        if spent + cost(c) <= budget:
            sel.add(c)
            spent += cost(c)
    return sel


def alloc_greedy_gain(budget, hotspot=True, gains=None):
    return alloc_greedy(budget, lambda c, g: g, hotspot, gains)


def alloc_greedy_density(budget, hotspot=True, gains=None):
    return alloc_greedy(budget, lambda c, g: g / cost(c), hotspot, gains)


def alloc_hierarchical(budget, hotspot=True):
    """Progressive step -> segment -> region allocation (EcoVideo++ shape).

    The budget is first split across steps in proportion to step gain,
    then within a step across segments in proportion to segment gain,
    then cells inside a (step, segment) slice are taken greedily by
    density.  Unspent budget from rounding down is redistributed by a
    final global density pass.
    """
    step_gain = [sum(gain((s, t, r), hotspot)
                     for t in range(SEGMENTS) for r in range(REGIONS))
                 for s in range(STEPS)]
    sel, spent = set(), F(0)
    for s in range(STEPS):
        step_budget = budget * step_gain[s] / sum(step_gain)
        seg_gain = [sum(gain((s, t, r), hotspot) for r in range(REGIONS))
                    for t in range(SEGMENTS)]
        for t in range(SEGMENTS):
            slice_budget = step_budget * seg_gain[t] / sum(seg_gain)
            order = sorted(range(REGIONS),
                           key=lambda r: -gain((s, t, r), hotspot)
                           / cost((s, t, r)))
            slice_spent = F(0)
            for r in order:
                c = (s, t, r)
                if slice_spent + cost(c) <= slice_budget:
                    sel.add(c)
                    slice_spent += cost(c)
                    spent += cost(c)
    # redistribute leftovers globally
    rest = [c for c in cells() if c not in sel]
    for c in sorted(rest, key=lambda c: -gain(c, hotspot) / cost(c)):
        if spent + cost(c) <= budget:
            sel.add(c)
            spent += cost(c)
    return sel


def _scale(budget):
    """Costs are multiples of 7/2; scale budget to integer DP units."""
    unit = F(7, 2)
    return int(budget / unit), unit


def alloc_dp(budget, hotspot=True, gains=None):
    """Exact knapsack: maximum gain under the extra-compute budget."""
    g = gains or {c: gain(c, hotspot) for c in cells()}
    cap, unit = _scale(budget)
    items = [(int(cost(c) / unit), g[c], c) for c in cells()]
    # dp[w] = (gain, frozenset)
    dp = [(F(0), frozenset())] * (cap + 1)
    for w, val, c in items:
        for cap_w in range(cap, w - 1, -1):
            cand = (dp[cap_w - w][0] + val, dp[cap_w - w][1] | {c})
            if cand[0] > dp[cap_w][0]:
                dp[cap_w] = cand
    return set(max(dp, key=lambda x: x[0])[1])


def alloc_dp_seam(budget, seam, hotspot=True):
    """Exact optimum including seam penalties, via subset DP.

    Slices are (step, segment) pairs in order; the state is the 4-bit
    mask of refined regions in the current slice plus the previous
    slice's mask (for temporal/step seams) and spent budget.  Spatial
    seams inside a slice are charged when the mask is chosen.
    """
    slices = [(s, t) for s in range(STEPS) for t in range(SEGMENTS)]
    cap, unit = _scale(budget)
    # Precompute per-slice mask data: (mask, weight, value, chosen)
    slice_data = []
    for s, t in slices:
        masks = []
        for mask in range(1 << REGIONS):
            chosen = frozenset((s, t, r) for r in range(REGIONS)
                               if mask >> r & 1)
            w = sum(int(cost(c) / unit) for c in chosen)
            v = sum(gain(c, hotspot) for c in chosen)
            v -= seam * sum(1 for r in range(REGIONS - 1)
                            if (mask >> r & 1) != (mask >> (r + 1) & 1))
            masks.append((mask, w, v, chosen))
        slice_data.append(masks)
    # state: (prev_mask, spent) -> (value, selection)
    states = {(0, 0): (F(0), frozenset())}
    for idx, (s, t) in enumerate(slices):
        adjacent = idx > 0 and slices[idx - 1][0] == s
        new = {}
        for (prev_mask, spent), (val, sel) in states.items():
            for mask, w, v, chosen in slice_data[idx]:
                if spent + w > cap:
                    continue
                nv = val + v
                if adjacent:
                    nv -= seam * bin(mask ^ prev_mask).count("1")
                key = (mask, spent + w)
                if key not in new or nv > new[key][0]:
                    new[key] = (nv, sel | chosen)
        # Pareto-prune: same mask, more spent and no more value is dead.
        by_mask = {}
        for (mask, spent), (val, sel) in new.items():
            by_mask.setdefault(mask, []).append((spent, val, sel))
        states = {}
        for mask, lst in by_mask.items():
            best_val = None
            for spent, val, sel in sorted(lst):
                if best_val is None or val > best_val:
                    states[(mask, spent)] = (val, sel)
                    best_val = val
    return set(max(states.values(), key=lambda x: x[0])[1])


STRATEGIES = {
    "step_uniform": alloc_step_uniform,
    "greedy_gain": alloc_greedy_gain,
    "greedy_density": alloc_greedy_density,
    "hierarchical": alloc_hierarchical,
    "dp": alloc_dp,
}


# --------------------------------------------------------------------------
# Characterisation: where does the capability gap live?
# --------------------------------------------------------------------------

def marginal_shares(hotspot=True):
    """Share of total gain carried by each level of each dimension."""
    tot = total_gain(hotspot)
    out = {}
    for name, idx, levels in (("step", 0, STEPS), ("segment", 1, SEGMENTS),
                              ("region", 2, REGIONS)):
        out[name] = [sum(gain(c, hotspot) for c in cells() if c[idx] == lv)
                     / tot for lv in range(levels)]
    return out


def concentration(hotspot=True):
    """Sorted cell gains: cumulative share of the top-k cells."""
    gs = sorted((gain(c, hotspot) for c in cells()), reverse=True)
    tot = sum(gs)
    run, out = F(0), []
    for g in gs:
        run += g
        out.append(run / tot)
    return out


def variance_decomposition(hotspot=True):
    """Exact ANOVA-style split of gain variance: main effects vs interaction.

    Returns dict with total variance and the fraction explained by step,
    segment, region main effects and the residual interaction.
    """
    gs = {c: gain(c, hotspot) for c in cells()}
    mean = sum(gs.values()) / len(gs)
    total = sum((g - mean) ** 2 for g in gs.values()) / len(gs)
    parts = {}
    for name, idx, levels in (("step", 0, STEPS), ("segment", 1, SEGMENTS),
                              ("region", 2, REGIONS)):
        ss = F(0)
        for lv in range(levels):
            grp = [g for c, g in gs.items() if c[idx] == lv]
            ss += len(grp) * (sum(grp) / len(grp) - mean) ** 2
        parts[name] = (ss / len(gs)) / total
    parts["interaction"] = 1 - sum(parts.values())
    parts["total_variance"] = total
    return parts


# --------------------------------------------------------------------------
# Speedup at a quality target, estimation error, fusion, overhead, shift.
# --------------------------------------------------------------------------

def min_budget_for_share(share, hotspot=True):
    """Smallest extra budget whose DP allocation reaches ``share`` of gain."""
    target = share * total_gain(hotspot)
    full = sum(cost(c) for c in cells())
    unit = F(7, 2)
    for w in range(int(full / unit) + 1):
        sel = alloc_dp(unit * w, hotspot)
        if evaluate(sel, hotspot)[0] >= target:
            return unit * w
    return full


def speedup_at_share(share, hotspot=True):
    """Large-only cost / hybrid cost at the given gain share (DP)."""
    hybrid = small_cost() + min_budget_for_share(share, hotspot)
    return large_cost() / hybrid


def estimated_gains(delta, hotspot=True):
    """Gain estimates with deterministic multiplicative error +-delta.

    The sign pattern alternates by cell index parity in a fixed scrambled
    order, so estimates are unbiased in aggregate but wrong per cell --
    the realistic case for a capability-boundary probe.
    """
    out = {}
    for i, c in enumerate(cells()):
        sign = 1 if (i * 7 + 3) % 5 < 2 else -1
        out[c] = gain(c, hotspot) * (1 + sign * delta)
    return out


def regret_under_estimation(budget, delta, hotspot=True):
    """True gain lost by DP-allocating on estimated instead of true gains."""
    est = estimated_gains(delta, hotspot)
    sel_est = alloc_dp(budget, hotspot, gains=est)
    sel_true = alloc_dp(budget, hotspot)
    return (evaluate(sel_true, hotspot)[0]
            - evaluate(sel_est, hotspot)[0])


def shrunk_estimates(delta, shrink, hotspot=True, dim=0):
    """Estimates shrunk toward their mean along dimension ``dim``.

    dim=0 shrinks toward the step mean (keeping only step information at
    shrink=1), dim=2 toward the region mean, dim=1 toward segment mean.
    """
    est = estimated_gains(delta, hotspot)
    levels = (STEPS, SEGMENTS, REGIONS)[dim]
    means = {}
    for lv in range(levels):
        grp = [est[c] for c in cells() if c[dim] == lv]
        means[lv] = sum(grp) / len(grp)
    return {c: (1 - shrink) * est[c] + shrink * means[c[dim]]
            for c in cells()}


def fusion_mse(alpha, err_small, err_large, corr=F(0)):
    """MSE of alpha*large + (1-alpha)*small prediction errors (variances)."""
    return (alpha ** 2 * err_large + (1 - alpha) ** 2 * err_small
            + 2 * alpha * (1 - alpha) * corr)


def optimal_alpha(err_small, err_large, corr=F(0)):
    """Closed-form MSE-optimal fusion weight on the large prediction."""
    denom = err_small + err_large - 2 * corr
    if denom == 0:
        return F(1, 2)
    a = (err_small - corr) / denom
    return max(F(0), min(F(1), a))


def overhead_adjusted_gain(selection, overhead, hotspot=True):
    """Gain minus a fixed orchestration cost per refined cell, in gain units."""
    return evaluate(selection, hotspot)[0] - overhead * len(selection)


def shifted_gain(cell):
    """Gain after the moving subject shifts one region over (distribution shift)."""
    s, t, r = cell
    g = STEP_W[s] * SEG_W[t] * REG_W[r]
    if r == (t + 1) % REGIONS:
        g *= 2
    if s == 1 and r == 0:
        g *= F(3, 2)
    return g


def shift_regret(budget):
    """Gain lost (under shifted truth) by allocating for the old layout."""
    sel_old = alloc_dp(budget)
    sel_new = alloc_dp(budget, gains={c: shifted_gain(c) for c in cells()})
    old = sum(shifted_gain(c) for c in sel_old)
    new = sum(shifted_gain(c) for c in sel_new)
    return new - old, old, new


def census(budgets, seams, hotspot=True):
    """Win counts of each strategy over a budget x seam grid.

    Every strategy is scored on realised gain including seam penalty;
    ``dp_seam`` is the exact seam-aware optimum.  Ties go to the simpler
    strategy in STRATEGIES order.
    """
    wins = {name: 0 for name in list(STRATEGIES) + ["dp_seam"]}
    total = 0
    for budget in budgets:
        sels = {name: fn(budget, hotspot) for name, fn in STRATEGIES.items()}
        for seam in seams:
            sels["dp_seam"] = alloc_dp_seam(budget, seam, hotspot)
            scores = {name: evaluate(sel, hotspot, seam)[0]
                      for name, sel in sels.items()}
            best = max(scores.values())
            for name in wins:
                if scores[name] == best:
                    wins[name] += 1
                    break
            total += 1
    return wins, total
