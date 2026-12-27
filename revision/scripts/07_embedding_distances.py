"""Cosine distances between class centroids and mean silhouette in the original embedding space
(L2-normalized penultimate layer, ConvNeXt-Tiny, three seeds).
Outputs (outputs/tables): centroid_distances.csv, silhouette.csv"""

import numpy as np, pandas as pd, itertools
from sklearn.metrics import silhouette_samples
from common import OUT, CLASSES

sh = [c.replace("Eucalyptus_", "E. ").replace("Syzygium_", "S. ") for c in CLASSES]
rows = []
sil = []
for s in (42, 2025, 3407):
    z = np.load(OUT / f"cache/pred_convnext_tiny_s{s}_test.npz")
    e = z["emb"].reshape(len(z["labels"]), -1)
    e = e / np.linalg.norm(e, axis=1, keepdims=True)
    y = z["labels"]
    p = z["logits"].argmax(1)
    C = np.stack([e[y == k].mean(0) for k in range(8)])
    C /= np.linalg.norm(C, axis=1, keepdims=True)
    for a, b in itertools.combinations(range(8), 2):
        rows.append(dict(seed=s, a=sh[a], b=sh[b], cos_dist=1 - C[a] @ C[b]))
    sc = silhouette_samples(e, y, metric="cosine")
    for k in range(8):
        sil.append(dict(seed=s, cls=sh[k], silhouette=sc[y == k].mean()))
    k = (y == 5) & (p == 4)
    if k.any():
        print(
            s,
            "microcorys->grandis errors: dist to own / grandis centroid",
            (1 - e[k] @ C[5]).round(3),
            (1 - e[k] @ C[4]).round(3),
        )
D = pd.DataFrame(rows)
D["rank"] = D.groupby("seed").cos_dist.rank().astype(int)
D.round(4).to_csv(OUT / "outputs/tables/centroid_distances.csv", index=False)
S = pd.DataFrame(sil).pivot(index="cls", columns="seed", values="silhouette").round(3)
S.to_csv(OUT / "outputs/tables/silhouette.csv")
for s, g in D.groupby("seed"):
    print(g.nsmallest(5, "cos_dist").round(3).to_string(index=False))
print(D[(D.a == "E. grandis") & (D.b == "E. microcorys")].round(3).to_string(index=False))
print(S)
