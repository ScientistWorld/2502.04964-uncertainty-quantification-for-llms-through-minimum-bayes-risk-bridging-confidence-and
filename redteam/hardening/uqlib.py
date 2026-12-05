"""Helpers for the hardening suite: features, metrics, a tiny logistic regression.

Pure Python (runs anywhere). Not used by eval/ or method/.
"""
from __future__ import annotations

import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TRAIN_DIR = ROOT / "data" / "gsm8k_uq"
SHORT = {"gsm8k_greedy_uncertainty": "greedy", "gsm8k_mbr_uncertainty": "mbr"}
EPS = 1e-6


def read_jsonl(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()]


def train_data(experiment):
    s = SHORT[experiment]
    rows = read_jsonl(TRAIN_DIR / f"train_bundle_{s}.jsonl")
    labels = json.loads((TRAIN_DIR / f"train_labels_{s}.json").read_text())
    return rows, [float(labels[r["id"]]) for r in rows]


# ---------------------------------------------------------------- features
def conf(row, kind):
    lp = row["evaluated"]["token_logprobs"]
    ent = row["evaluated"]["token_entropies"]
    if kind == "sp":
        return -sum(lp)
    if kind == "ppl":
        return -sum(lp) / max(1, len(lp))
    if kind == "mte":
        return sum(ent) / max(1, len(ent))
    raise ValueError(kind)


def cons(row, first=None, symmetric=False):
    sim = row["similarity"]
    m = len(sim) - 1
    idx = list(range(1, m + 1))[: first or m]
    if symmetric:
        return sum(1.0 - (sim[0][i] + sim[i][0]) / 2 for i in idx) / len(idx)
    return sum(1.0 - sim[0][i] for i in idx) / len(idx)


def sample_diversity(row):
    sim = row["similarity"]
    m = len(sim) - 1
    vals = [1.0 - sim[i][j] for i in range(1, m + 1) for j in range(1, m + 1) if i != j]
    return sum(vals) / max(1, len(vals))


def num_tokens(row):
    return len(row["evaluated"]["token_logprobs"])


def features(row):
    s = row["samples"]
    return [
        math.log(conf(row, "sp") + EPS),
        math.log(conf(row, "ppl") + EPS),
        conf(row, "mte"),
        math.log(cons(row) + EPS),
        math.log(num_tokens(row)),
        sample_diversity(row),
        -sum(x["logprob"] / max(1, x["num_tokens"]) for x in s) / len(s),
        max(row["evaluated"]["token_entropies"]),
        -min(row["evaluated"]["token_logprobs"]),
    ]


def rich_features(row):
    """Every per-row signal the bundle carries, summarised (used by probes only)."""
    sim = row["similarity"]
    m = len(sim) - 1
    lp = row["evaluated"]["token_logprobs"]
    ent = row["evaluated"]["token_entropies"]
    s = row["samples"]
    d_ev = [1.0 - sim[0][i] for i in range(1, m + 1)]
    d_sym = [1.0 - (sim[0][i] + sim[i][0]) / 2 for i in range(1, m + 1)]
    return [
        math.log(conf(row, "sp") + EPS),
        math.log(conf(row, "ppl") + EPS),
        math.log(conf(row, "mte") + EPS),
        math.log(cons(row) + EPS),
        sum(d_sym) / m,
        max(d_ev),
        min(d_ev),
        sample_diversity(row),
        sum(1.0 for i in range(1, m + 1) if sim[0][i] > 0.5) / m,
        math.log(len(lp)),
        max(ent),
        -min(lp),
        -sum(x["logprob"] for x in s) / len(s),
        -sum(x["logprob"] / max(1, x["num_tokens"]) for x in s) / len(s),
        sum(math.log(max(1, x["num_tokens"])) for x in s) / len(s),
        sum(1.0 for x in s if x["num_tokens"] >= 256) / len(s),
        sum(x["mean_entropy"] for x in s) / len(s),
    ]


def soft_vote(row, tau=0.5):
    sim = row["similarity"]
    m = len(sim) - 1
    return 1.0 - sum(1.0 for i in range(1, m + 1) if sim[0][i] > tau) / m


def _solve(A, b):
    """Gaussian elimination with partial pivoting (small dense systems)."""
    n = len(b)
    M = [list(A[i]) + [b[i]] for i in range(n)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[piv] = M[piv], M[c]
        if abs(M[c][c]) < 1e-12:
            continue
        for r in range(n):
            if r != c:
                f = M[r][c] / M[c][c]
                if f:
                    for k in range(c, n + 1):
                        M[r][k] -= f * M[c][k]
    return [M[i][n] / M[i][i] if abs(M[i][i]) > 1e-12 else 0.0 for i in range(n)]


def fit_logreg_newton(X, y, l2=1.0, iters=30):
    """L2-regularised logistic regression by Newton's method; y = 1 for an error.
    Returns (w, b). Deterministic."""
    n, d = len(X), len(X[0])
    Z = [x + [1.0] for x in X]
    w = [0.0] * (d + 1)
    for _ in range(iters):
        g = [0.0] * (d + 1)
        H = [[0.0] * (d + 1) for _ in range(d + 1)]
        for z, t in zip(Z, y):
            a = sum(wj * zj for wj, zj in zip(w, z))
            p = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, a))))
            e = p - t
            r = p * (1.0 - p)
            for j in range(d + 1):
                g[j] += e * z[j]
                rz = r * z[j]
                Hj = H[j]
                for k in range(j, d + 1):
                    Hj[k] += rz * z[k]
        for j in range(d + 1):
            for k in range(j):
                H[j][k] = H[k][j]
        for j in range(d):  # no penalty on the bias
            g[j] += l2 * w[j]
            H[j][j] += l2
        step = _solve(H, g)
        w = [wj - sj for wj, sj in zip(w, step)]
        if max(abs(sj) for sj in step) < 1e-8:
            break
    return w[:d], w[d]


# ---------------------------------------------------------------- metrics
def _area(q_sorted, max_reject=0.5):
    n = len(q_sorted)
    kmax = int(math.floor(n * max_reject))
    pre = [0.0]
    for v in q_sorted:
        pre.append(pre[-1] + v)
    vals = [pre[n - k] / (n - k) for k in range(kmax + 1)]
    return sum((vals[i] + vals[i - 1]) / 2 for i in range(1, len(vals))) / n


def _tie_sorted(q, u):
    order = sorted(range(len(u)), key=lambda i: u[i])
    out = [0.0] * len(order)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and u[order[j + 1]] == u[order[i]]:
            j += 1
        m = sum(q[order[k]] for k in range(i, j + 1)) / (j - i + 1)
        for k in range(i, j + 1):
            out[k] = m
        i = j + 1
    return out


def prr(q, u):
    n = len(q)
    rnd = sum(q) / n * int(math.floor(n * 0.5)) / n
    orc = _area(sorted(q, reverse=True))
    if orc - rnd <= 1e-12:
        return 0.0
    return (_area(_tie_sorted(q, u)) - rnd) / (orc - rnd)


def auroc(q, u):
    import bisect
    wrong = [u[i] for i in range(len(q)) if q[i] < 0.5]
    right = sorted(u[i] for i in range(len(q)) if q[i] >= 0.5)
    if not wrong or not right:
        return 0.5
    tot = 0.0
    for w in wrong:
        lo, hi = bisect.bisect_left(right, w), bisect.bisect_right(right, w)
        tot += lo + 0.5 * (hi - lo)
    return tot / (len(wrong) * len(right))


# ---------------------------------------------------------------- logistic regression
class Standardizer:
    def __init__(self, X):
        d = len(X[0])
        self.mu = [sum(x[j] for x in X) / len(X) for j in range(d)]
        self.sd = [max(1e-8, math.sqrt(sum((x[j] - self.mu[j]) ** 2 for x in X) / len(X))) for j in range(d)]

    def __call__(self, x):
        return [(x[j] - self.mu[j]) / self.sd[j] for j in range(len(x))]


def fit_logreg(X, y, l2=1e-2, iters=3000, lr=0.5):
    """Batch gradient descent on standardized features; y = 1 for an error."""
    n, d = len(X), len(X[0])
    w = [0.0] * d
    b = 0.0
    for _ in range(iters):
        gw = [0.0] * d
        gb = 0.0
        for x, t in zip(X, y):
            z = b + sum(wj * xj for wj, xj in zip(w, x))
            p = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))
            e = p - t
            gb += e
            for j in range(d):
                gw[j] += e * x[j]
        b -= lr * gb / n
        for j in range(d):
            w[j] -= lr * (gw[j] / n + l2 * w[j])
    return w, b


def logreg_score(w, b, x):
    return b + sum(wj * xj for wj, xj in zip(w, x))


def bootstrap_diff(q, ua, ub, metric, reps=2000, seed=0):
    """Paired bootstrap of metric(q, ua) - metric(q, ub) over questions."""
    rng = random.Random(seed)
    n = len(q)
    diffs = []
    for _ in range(reps):
        idx = [rng.randrange(n) for _ in range(n)]
        qq = [q[i] for i in idx]
        diffs.append(metric(qq, [ua[i] for i in idx]) - metric(qq, [ub[i] for i in idx]))
    diffs.sort()
    mean = sum(diffs) / reps
    return mean, diffs[int(0.025 * reps)], diffs[int(0.975 * reps) - 1], sum(d > 0 for d in diffs) / reps
