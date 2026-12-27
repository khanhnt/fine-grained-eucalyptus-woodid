"""Comparison of pHash with SSIM on all same-class cross-partition pairs of Split A.
Output: outputs/tables/phash_vs_ssim_splitA.csv"""

import numpy as np
import pandas as pd
import cv2
import torch
import torch.nn.functional as F
from common import CLASSES, IMG_CACHE, NFC, OUT, cache_file, list_split, load_split_a

T = OUT / "outputs/tables"
N = 96
al = [(p, l) for s in ("train", "val", "test") for p, l in list_split(s)]
fn = [NFC(p.name) for p, _ in al]
y = np.array([l for _, l in al])
f = IMG_CACHE / "gray96.npy"
G = (
    np.load(f)
    if f.exists()
    else np.stack(
        [
            cv2.resize(
                cv2.cvtColor(np.load(cache_file(p, 224)), cv2.COLOR_RGB2GRAY),
                (N, N),
                interpolation=cv2.INTER_AREA,
            )
            for p, _ in al
        ]
    )
)
np.save(f, G)
H = np.load(IMG_CACHE / "phash_all.npy").astype(np.int16)
A = load_split_a()
m = {(c, n): s for c, n, s in zip(A.cls, A.fn, A.split)}
sp = np.array([m[(CLASSES[l], n)] for l, n in zip(y, fn)])
X = torch.tensor(G, dtype=torch.float32)[:, None]
pool = lambda a: F.avg_pool2d(a, 7, stride=3)
mu = pool(X)
va = pool(X * X) - mu * mu
C1, C2 = 6.5025, 58.5225
I, J = [], []
for c in range(8):
    ix = np.where(y == c)[0]
    a, b = np.triu_indices(len(ix), 1)
    k = sp[ix[a]] != sp[ix[b]]
    I.append(ix[a[k]])
    J.append(ix[b[k]])
I, J = np.concatenate(I), np.concatenate(J)
S = np.empty(len(I), np.float32)
for s in range(0, len(I), 1500):
    i, j = I[s : s + 1500], J[s : s + 1500]
    co = pool(X[i] * X[j]) - mu[i] * mu[j]
    S[s : s + 1500] = (
        (((2 * mu[i] * mu[j] + C1) * (2 * co + C2)) / ((mu[i] ** 2 + mu[j] ** 2 + C1) * (va[i] + va[j] + C2)))
        .mean((1, 2, 3))
        .numpy()
    )
h = (H[I] != H[J]).sum(1)
rk = (-S).argsort().argsort() + 1
print("cross pairs", len(I))
hit = h <= 10
for t in np.where(hit)[0]:
    print(h[t], fn[I[t]][:34], "|", fn[J[t]][:34], "SSIM %.3f rank %d" % (S[t], rk[t]))
print("SSIM quantiles all", np.quantile(S, [0.5, 0.99, 0.999, 0.9999, 1]).round(3))
o = np.argsort(-S)[:20]
print("top20 SSIM hamming", h[o], S[o].round(3))
print("top-15 SSIM ∩ pHash≤10:", hit[np.argsort(-S)[:15]].sum(), "top-100:", hit[np.argsort(-S)[:100]].sum())
pd.DataFrame(
    dict(
        hamming=h[hit],
        a=[fn[i] for i in I[hit]],
        b=[fn[j] for j in J[hit]],
        split_a=sp[I[hit]],
        split_b=sp[J[hit]],
        ssim=S[hit].round(4),
        ssim_rank=rk[hit],
    )
).sort_values("hamming").to_csv(T / "phash_vs_ssim_splitA.csv", index=False)
r = pd.read_csv(T / "phash_vs_ssim_splitA.csv")
print(r[["hamming", "split_a", "split_b"]].to_string())
