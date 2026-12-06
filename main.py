#!/usr/bin/env python3
"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} from a .in file
in MAKEFUN_INPUT_DIR (default /input) and writes {"label", "onset_time"}
to the matching .out file in MAKEFUN_OUTPUT_DIR (default /output).

Labels: sustained_rise / step_stable / spike_recovery / no_change /
insufficient_data.  Standard library only, deterministic.
"""

import json
import math
import os


# ---------------------------------------------------------------- utilities

def med(xs):
    """Median of a non-empty sequence (0.0 for empty)."""
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    if n % 2:
        return s[m]
    return 0.5 * (s[m - 1] + s[m])


def smooth(y, w=2):
    """Running median with radius w (kills isolated glitches/transients)."""
    n = len(y)
    out = [0.0] * n
    for i in range(n):
        a = i - w
        if a < 0:
            a = 0
        b = i + w + 1
        if b > n:
            b = n
        out[i] = med(y[a:b])
    return out


def frac_near(level, ys, tol=0.10):
    """Fraction of ys within +/-tol (log units) of level."""
    if not ys:
        return 0.0
    c = 0
    for v in ys:
        if abs(v - level) <= tol:
            c += 1
    return c / len(ys)


# ---------------------------------------------------------------- floor split

def floor_split(v):
    """Return indices of active readings (low inactive floor removed).

    The floor is a cluster of clearly lower values separated from the bulk
    by the largest log-gap.  A candidate split is accepted only when the
    upper cluster is the majority, the lower cluster is much lower, and
    either the low readings interleave with the high ones in time (floor
    readings sprinkled through the series) or the ratio is extreme (a
    floor-only prefix, as in a series that only becomes active late).
    This keeps genuine steps/spikes (whose low cluster is a contiguous
    pre-change block at a comparable level) intact.
    """
    n = len(v)
    active = list(range(n))
    for _ in range(3):
        vals = sorted(v[i] for i in active)
        m = len(vals)
        if m < 6:
            break
        gaps = []
        for j in range(m - 1):
            if vals[j] > 0.0 and vals[j + 1] > 0.0:
                gaps.append((vals[j + 1] / vals[j], j))
        gaps.sort(reverse=True)
        split_done = False
        for ratio, j in gaps:
            if ratio < 1.35:
                break
            lo = vals[:j + 1]
            hi = vals[j + 1:]
            if len(lo) < 3 or 2 * len(hi) <= m:
                continue
            lo_med = med(lo)
            hi_med = med(hi)
            if hi_med <= 0.0 or lo_med / hi_med > 0.35:
                continue
            thr = vals[j]
            runs = 1
            prev = None
            for i in active:
                lab = 1 if v[i] > thr else 0
                if prev is not None and lab != prev:
                    runs += 1
                prev = lab
            if runs < 3 and lo_med / hi_med > 0.05:
                continue
            active = [i for i in active if v[i] > thr]
            split_done = True
            break
        if not split_done:
            break
    return active


# ---------------------------------------------------------------- glitches

def glitch_flags(y):
    """Flag isolated single-point excursions (both neighbours agree and
    the point deviates strongly from both of them)."""
    n = len(y)
    flags = [False] * n
    for i in range(n):
        if i == 0 or i == n - 1:
            continue
        d1 = y[i] - y[i - 1]
        d2 = y[i] - y[i + 1]
        if d1 * d2 > 0.0 and abs(d1) > 0.5 and abs(d2) > 0.5 \
                and abs(y[i - 1] - y[i + 1]) < 0.3:
            flags[i] = True
    # endpoints: compare against the two neighbours on the inside
    if n >= 3:
        if abs(y[0] - y[1]) > 0.5 and abs(y[0] - y[2]) > 0.5 \
                and abs(y[1] - y[2]) < 0.3:
            flags[0] = True
        if abs(y[-1] - y[-2]) > 0.5 and abs(y[-1] - y[-3]) > 0.5 \
                and abs(y[-2] - y[-3]) < 0.3:
            flags[-1] = True
    return flags


# ---------------------------------------------------------------- change scan

def scan_change(T, Y):
    """Best two-level (flat/flat) and flat/linear splits by least squares
    on log-values, using prefix sums.  Only splits satisfying the
    confirmation counts/spans are considered.  Returns
    (sse0, (k2, sse2), (kr, sser)) with None entries when no valid split.
    """
    n = len(Y)
    t0 = T[0]
    p1 = [0.0] * (n + 1)
    p2 = [0.0] * (n + 1)
    pt = [0.0] * (n + 1)
    ptt = [0.0] * (n + 1)
    pty = [0.0] * (n + 1)
    for i in range(n):
        tau = T[i] - t0
        y = Y[i]
        p1[i + 1] = p1[i] + y
        p2[i + 1] = p2[i] + y * y
        pt[i + 1] = pt[i] + tau
        ptt[i + 1] = ptt[i] + tau * tau
        pty[i + 1] = pty[i] + tau * y

    def sse_flat(a, b):
        m = b - a
        if m <= 0:
            return 0.0
        s = p1[b] - p1[a]
        q = p2[b] - p2[a]
        r = q - s * s / m
        return r if r > 0.0 else 0.0

    def sse_lin(a, b):
        m = b - a
        if m <= 1:
            return 0.0
        st = pt[b] - pt[a]
        stt = ptt[b] - ptt[a]
        sty = pty[b] - pty[a]
        sy = p1[b] - p1[a]
        syy = p2[b] - p2[a]
        den = m * stt - st * st
        base = syy - sy * sy / m
        if den <= 1e-12:
            return base if base > 0.0 else 0.0
        coef = (m * sty - st * sy) / den
        r = base - coef * (sty - st * sy / m)
        return r if r > 0.0 else 0.0

    sse0 = sse_flat(0, n)
    best2 = None
    bestr = None
    for k in range(6, n - 6):
        if T[k - 1] - T[0] < 10.0:
            continue
        if T[n - 1] - T[k] < 14.0:
            continue
        s2 = sse_flat(0, k) + sse_flat(k, n)
        sr = sse_flat(0, k) + sse_lin(k, n)
        if best2 is None or s2 < best2[1]:
            best2 = (k, s2)
        if bestr is None or sr < bestr[1]:
            bestr = (k, sr)
    return sse0, best2, bestr


def post_stats(T, Y, k):
    """Robust shape of the post-onset segment at split k.

    Returns (L0, Lfirst, Lmid, Llast, Lpeak) in log units: pre level,
    medians of the first / middle / last time-thirds of the post segment,
    and the smoothed peak.
    """
    n = len(Y)
    L0 = med(Y[:k])
    span = T[n - 1] - T[k]
    b1 = T[k] + span / 3.0
    b2 = T[k] + 2.0 * span / 3.0
    first = [Y[i] for i in range(k, n) if T[i] < b1]
    mid = [Y[i] for i in range(k, n) if b1 <= T[i] < b2]
    last = [Y[i] for i in range(k, n) if T[i] >= b2]
    if not first:
        first = Y[k:k + 1]
    if not mid:
        mid = first
    if not last:
        last = Y[n - 1:]
    return L0, med(first), med(mid), med(last), \
        max(smooth(Y[k:])) if n > k else L0


def step_onset(T, Y, k, L0):
    """Onset of a step: the earliest clear upward jump near the scan
    split that stays up, then a short walk back along the ramp."""
    n = len(Y)
    lo = T[k] - 7.0
    hi = T[k] + 7.0
    jumps = []
    for i in range(1, n):
        if lo <= T[i] <= hi and Y[i] - Y[i - 1] >= 0.15:
            jumps.append(i)
    if not jumps:
        best = None
        for i in range(1, n):
            if lo <= T[i] <= hi:
                d = Y[i] - Y[i - 1]
                if best is None or d > best[0]:
                    best = (d, i)
        jumps = [best[1]] if best else [k]
    for i in jumps:
        nxt = Y[i:i + 3]
        if len(nxt) >= 2 and med(nxt) > L0 + 0.18:
            j = i
            while j - 1 >= 0 and T[j - 1] >= T[i] - 5.0 \
                    and Y[j - 1] > L0 + 0.18:
                j -= 1
            return j
    return k


def _day_bins(T, S):
    """Median of the smoothed series per whole day since T[0]."""
    bins = {}
    for t, s in zip(T, S):
        d = int(math.floor(t - T[0]))
        bins.setdefault(d, []).append(s)
    return {d: med(v) for d, v in bins.items()}


def slope_onset(T, S, lo_t, hi_t):
    """First day in [lo_t, hi_t] whose 5-day forward slope on the
    day-binned smoothed series is clearly positive for two windows in
    a row.  Returns the first reading time at/after that day, or None."""
    bins = _day_bins(T, S)
    if not bins:
        return None
    days = sorted(bins)
    for d in days:
        t_d = T[0] + d
        if t_d < lo_t or t_d > hi_t:
            continue
        f1 = [bins[x] for x in range(d + 1, d + 6) if x in bins]
        f2 = [bins[x] for x in range(d + 6, d + 11) if x in bins]
        if len(f1) < 3 or len(f2) < 3:
            continue
        m1 = med(f1)
        m2 = med(f2)
        if (m1 - bins[d]) / 5.0 > 0.02 and (m2 - m1) / 5.0 > 0.02:
            for t in T:
                if t >= t_d:
                    return t
            return None
    return None


def _linfit(xs, ys):
    """Least-squares line; returns (intercept, slope)."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    den = sum((x - mx) ** 2 for x in xs)
    if den <= 0.0:
        return my, 0.0
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / den
    return my - b * mx, b


def _resid(xs, ys, a, b):
    return math.sqrt(sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys))
                     / len(xs))


def rise_onset(T, Y, S, k, L0, Llast):
    """Onset of a sustained rise.  Returns an index into T.

    Anchor on the first smoothed reading halfway to the end level, then
    walk back on the smoothed series until it returns to the pre-change
    band (75th percentile of the pre-split smoothed levels).  Reconcile
    with a forward-slope test: if the two disagree by more than a week,
    trust the slope test.  The walk-back lands late when the rise is
    slow, so also try extrapolating a straight-line fit (in log space
    and in value space) back to the pre level -- but only when the fit
    is clean, i.e. its residual is no bigger than twice the short-scale
    noise, which a curved rise fails.
    """
    n = len(Y)
    half = L0 + 0.5 * (Llast - L0)
    anchor = k
    for i in range(k, n):
        if S[i] > half:
            anchor = i
            break
    pre = sorted(S[:k]) if k > 0 else [S[0]]
    q75 = pre[int(0.75 * (len(pre) - 1))]
    q90 = pre[int(0.90 * (len(pre) - 1))]
    # Just above the upper pre-change level: the 75th percentile scaled
    # up, or the 90th percentile (the upper operating level itself).
    # Either alone is fragile -- the 75th sits below a recurring upper
    # level, the 90th can be lifted by a brief transient -- so take the
    # larger of the two.
    thr = max(q75 + math.log(1.10), q90 + math.log(1.02))
    j = anchor
    limit = T[k] - 10.0
    while j - 1 >= 0 and T[j - 1] >= limit and S[j - 1] > thr:
        j -= 1
    js = slope_onset(T, S, T[k] - 25.0, T[k] + 25.0)
    if js is not None and abs(js - T[j]) > 7.0:
        for i in range(n):
            if T[i] >= js:
                j = i
                break
    # --- straight-line extrapolation from the scan split ---
    # The walk-back lands late when the rise is slow, so also try
    # extrapolating a straight-line fit (in log space and in value
    # space, on the smoothed series) back to the pre level.  Trust it
    # only when the fit is clean -- residual no bigger than twice the
    # short-scale noise, which a curved rise fails -- and, among the
    # fits that pass, take the one closest to the walk-back onset.
    diffs = sorted(abs(Y[i + 1] - Y[i]) for i in range(len(Y) - 1))
    sig = (med(diffs) / 1.414) if diffs else 0.05
    sig = max(sig, 0.02)
    xs = T[k:]
    if len(xs) >= 8:
        base_val = math.exp(L0)
        cands = []
        a, b = _linfit(xs, S[k:])
        if b > 0.0:
            cands.append((_resid(xs, S[k:], a, b), (L0 - a) / b))
        sv = [math.exp(s) for s in S[k:]]
        av, bv = _linfit(xs, sv)
        if bv > 0.0:
            cands.append((_resid(xs, sv, av, bv) / base_val,
                          (base_val - av) / bv))
        good = [(r, t_star) for r, t_star in cands
                if r <= 2.0 * sig and T[k] - 15.0 <= t_star <= T[k] + 15.0
                and t_star <= T[j] + 2.0]
        if good:
            _r, t_star = min(good, key=lambda c: abs(c[1] - T[j]))
            for i in range(n):
                if T[i] >= t_star:
                    return i
    return j


def onset_time(T, j):
    """Midpoint of the bracket around the first departed reading j."""
    if j <= 0:
        return T[0]
    return 0.5 * (T[j - 1] + T[j])


# ---------------------------------------------------------------- tail (rule C)

def tail_check(T, Y, gl):
    """Rule C: a clear upward departure only at the very end, with 2-5
    elevated active readings (glitches excluded) inside 7 days, is
    insufficient_data.  A lone glitch, a decaying restart transient, or
    a return to an earlier high regime does not trigger it."""
    n = len(Y)
    if n < 8:
        return "no_change"
    L0 = med(Y[:max(1, n - 5)])
    thr = L0 + 0.18
    tail = list(range(max(0, n - 10), n))
    elev = [i for i in tail if Y[i] > thr and not gl[i]]
    if not elev:
        return "no_change"
    first_e = min(elev)
    # the departure must run to the end: no plain baseline reading after it
    for i in range(first_e, n):
        if Y[i] <= thr and not gl[i]:
            return "no_change"
    cnt = len([i for i in range(first_e, n) if Y[i] > thr and not gl[i]])
    if cnt <= 1:
        return "no_change"
    # decaying restart transient: tail falls back toward the baseline
    e_vals = [Y[i] for i in range(first_e, n) if Y[i] > thr and not gl[i]]
    if len(e_vals) >= 2 and e_vals[-1] < e_vals[0] - 0.20:
        return "no_change"
    # return to an earlier high regime: the tail level was seen before
    tail_level = med(e_vals)
    if frac_near(tail_level, Y[:first_e]) > 0.30:
        return "no_change"
    if first_e == 0:
        return "no_change"
    mid = 0.5 * (T[first_e - 1] + T[first_e])
    if cnt <= 5:
        if T[n - 1] - mid < 7.0:
            return "insufficient_data"
        return "insufficient_data"  # unconfirmed end departure (grey zone)
    # 6+ elevated tail readings
    if T[n - 1] - T[first_e] < 14.0:
        return "insufficient_data"
    return "no_change"


# ---------------------------------------------------------------- classify

def classify(t, v):
    active = floor_split(v)
    T = [t[i] for i in active]
    V = [v[i] for i in active]
    n = len(T)
    if n < 15 or T[-1] - T[0] < 14.0:
        return "insufficient_data", None
    Y = [math.log(x) for x in V]
    S = smooth(Y)
    gl = glitch_flags(Y)

    # ---- spike check (independent of the scan) ----
    ipeak = max(range(n), key=lambda i: (S[i], -i))
    P = S[ipeak]
    pre_pk = [i for i in range(n) if T[i] < T[ipeak] - 7.0]
    if len(pre_pk) >= 6 and pre_pk and T[pre_pk[-1]] - T[pre_pk[0]] >= 10.0 \
            and T[n - 1] - T[ipeak] >= 14.0 and n - 1 - ipeak >= 6:
        L0pk = med([Y[i] for i in pre_pk])
        end_vals = Y[int(0.75 * n):]
        Lend = med(end_vals)
        if P - L0pk >= math.log(1.5) and Lend - L0pk <= math.log(1.45) \
                and P - Lend >= 0.30:
            # multi-reading, multi-day elevation around the peak
            lo_thr = L0pk + 0.25
            cluster = [i for i in range(n)
                       if abs(T[i] - T[ipeak]) <= 21.0 and Y[i] > lo_thr]
            # contiguous cluster around the peak (allow one gap reading)
            if cluster:
                lo_i = min(cluster)
                hi_i = max(cluster)
                near = [i for i in range(lo_i, hi_i + 1)
                        if Y[i] > lo_thr]
                if len(near) >= 3 and T[hi_i] - T[lo_i] >= 2.0:
                    # onset: first persistent departure before the peak
                    j = ipeak
                    while j - 1 >= 0 and S[j - 1] > L0pk + 0.15:
                        j -= 1
                    if j >= 6 and T[j - 1] - T[0] >= 10.0 \
                            and T[n - 1] - T[j] >= 14.0 and n - j >= 7:
                        return "spike_recovery", onset_time(T, j)

    # ---- change scan ----
    sse0, best2, bestr = scan_change(T, Y)
    if best2 is None or bestr is None or sse0 <= 0.0:
        return tail_check(T, Y, gl), None
    i2 = 1.0 - best2[1] / sse0
    ir = 1.0 - bestr[1] / sse0
    if max(i2, ir) < 0.20:
        return tail_check(T, Y, gl), None

    # Shape at each candidate split.  A rise must climb in BOTH halves
    # of its post segment (a step seen through the linear model climbs
    # only in the second half); a step must reach a level not already
    # present before it (a recurring operating level is not a step).
    def shape(k):
        L0, Lf, Lm, Ll, _Lp = post_stats(T, Y, k)
        trend = Ll - Lf
        rise = trend >= 0.15 and math.exp(Ll - L0) >= 1.20 \
            and Lm - Lf >= 0.3 * trend and Ll - Lm >= 0.3 * trend
        # A step's plateau must already be present in the first third
        # of the post segment; a tail-only elevation (rule C) is not.
        step = math.exp(Ll - L0) >= 1.18 \
            and math.exp(Lf - L0) >= 1.08 \
            and frac_near(Ll, Y[:k]) <= 0.30
        return rise, step, L0, Ll

    rise_r, step_r, L0r, Llr = shape(bestr[0])
    rise_2, step_2, L02, _Ll2 = shape(best2[0])
    if rise_r:
        j = rise_onset(T, Y, S, bestr[0], L0r, Llr)
        return "sustained_rise", onset_time(T, j)
    if step_2:
        j = step_onset(T, Y, best2[0], L02)
        return "step_stable", onset_time(T, j)
    if rise_2:
        L0b, _Lfb, _Lmb, Llb, _Lpb = post_stats(T, Y, best2[0])
        j = rise_onset(T, Y, S, best2[0], L0b, Llb)
        return "sustained_rise", onset_time(T, j)
    if step_r:
        j = step_onset(T, Y, bestr[0], L0r)
        return "step_stable", onset_time(T, j)
    return tail_check(T, Y, gl), None


# ---------------------------------------------------------------- entry

def solve_one(data):
    try:
        t = [float(x) for x in data["timestamps"]]
        v = [float(x) for x in data["values"]]
    except (KeyError, TypeError, ValueError):
        return {"label": "insufficient_data", "onset_time": None}
    if len(t) != len(v) or len(t) < 4:
        return {"label": "insufficient_data", "onset_time": None}
    try:
        label, onset = classify(t, v)
    except Exception:
        return {"label": "insufficient_data", "onset_time": None}
    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        if onset is None:
            return {"label": "insufficient_data", "onset_time": None}
        onset = min(max(onset, t[0]), t[-1])
        return {"label": label, "onset_time": round(onset, 4)}
    return {"label": label, "onset_time": None}


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        if not name.endswith(".in"):
            continue
        try:
            with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
                data = json.load(fh)
        except (OSError, ValueError):
            continue
        result = solve_one(data)
        stem = name[:-3]
        with open(os.path.join(out_dir, stem + ".out"), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
