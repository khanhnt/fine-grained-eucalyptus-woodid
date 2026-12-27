"""Exact McNemar tests between architectures on the same test set and seed, with Holm correction.
Output: outputs/tables/mcnemar_pairs.csv"""

import itertools
import numpy as np, pandas as pd
from scipy.stats import binomtest
from common import OUT, MODELS

T = OUT / "outputs/tables"
P = {}
for m in MODELS:
    for s in (42, 2025, 3407):
        z = np.load(OUT / "cache" / f"pred_{m}_s{s}_test.npz")
        P[(m, s)] = z["logits"].argmax(1)
y = z["labels"]
mc = []
for s in (42, 2025, 3407):
    for a, b in itertools.combinations(MODELS, 2):
        ca, cb = P[(a, s)] == y, P[(b, s)] == y
        n01 = int((ca & ~cb).sum())
        n10 = int((~ca & cb).sum())
        p = binomtest(min(n01, n10), n01 + n10, 0.5).pvalue if n01 + n10 else 1.0
        mc.append(dict(seed=s, model_a=a, model_b=b, a_right_b_wrong=n01, a_wrong_b_right=n10, p_exact=p))
M = pd.DataFrame(mc)
for s in (42, 2025, 3407):  # Holm within seed
    k = M.seed == s
    p = M.loc[k, "p_exact"].values
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0
    for r, i in enumerate(o):
        run = max(run, (len(p) - r) * p[i])
        adj[i] = min(run, 1)
    M.loc[k, "p_holm"] = adj
M.round(5).to_csv(T / "mcnemar_pairs.csv", index=False)
print()
print(M.round(4).to_string(index=False))
