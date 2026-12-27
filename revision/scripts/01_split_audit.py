"""Components of Split B (filename rule and pHash distance) and sensitivity to the pHash threshold.
Outputs (outputs/tables): phash_threshold_sensitivity.csv, component_summary.csv, splitA_pairs_le10.csv"""

from pathlib import Path
import numpy as np, pandas as pd, imagehash
from PIL import Image
from common import NFC, OUT, IMG_CACHE, CLASSES, filename_group, list_split, load_split_a

T = OUT / "outputs/tables"


items = [(p, l, sp) for sp in ("train", "val", "test") for p, l in list_split(sp)]
f = IMG_CACHE / "phash_all.npy"
if f.exists():
    H = np.load(f)
else:
    H = np.stack([imagehash.phash(Image.open(p).convert("RGB")).hash.ravel() for p, _, _ in items])
    np.save(f, H)
D = pd.DataFrame(
    dict(
        cls=[CLASSES[l] for _, l, _ in items], fn=[NFC(p.name) for p, _, _ in items], B=[s for *_, s in items]
    )
)
A = load_split_a()
D = D.merge(
    A[["cls", "fn", "split"]].rename(columns={"split": "A"}), on=["cls", "fn"], how="left", validate="1:1"
)
D["base"] = [filename_group(Path(x).stem) for x in D.fn]


def comps(n, edges):
    p = list(range(n))

    def fd(x):
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    for a, b in edges:
        p[fd(b)] = fd(a)
    return np.array([fd(i) for i in range(n)])


sens, summ, pairs = [], [], []
for c, g in D.groupby("cls"):
    ix = g.index.values
    h = H[ix].astype(np.int16)
    d = (h[:, None, :] != h[None, :, :]).sum(2)
    iu = np.triu_indices(len(ix), 1)
    dd = d[iu]
    for t in range(0, 17, 2):
        k = dd <= t
        a, b = ix[iu[0][k]], ix[iu[1][k]]
        sens.append(
            dict(
                cls=c,
                threshold=t,
                pairs=int(k.sum()),
                cross_A=int((D.A.values[a] != D.A.values[b]).sum()),
                cross_B=int((D.B.values[a] != D.B.values[b]).sum()),
            )
        )
    k = dd <= 10
    for i, j, q in zip(iu[0][k], iu[1][k], dd[k]):
        if D.A[ix[i]] != D.A[ix[j]]:
            pairs.append(dict(cls=c, a=D.fn[ix[i]], b=D.fn[ix[j]], hamming=int(q)))
    pe = list(zip(iu[0][k], iu[1][k]))
    be = [(v[0], w) for v in g.reset_index().groupby("base").indices.values() for w in v[1:]]
    r = dict(cls=c, n=len(g))
    for nm, e in (("phash_only", pe), ("filename_rule", be), ("combined", be + pe)):
        q = pd.Series(comps(len(ix), e))
        s = q.value_counts()
        r[nm + "_ncomp"] = len(s)
        r[nm + "_largest"] = int(s.max())
        r[nm + "_split_in_B"] = int((pd.Series(g.B.values).groupby(q.values).nunique() > 1).sum())
    summ.append(r)
S = pd.DataFrame(sens)
S.to_csv(T / "phash_threshold_sensitivity.csv", index=False)
C = pd.DataFrame(summ)
C.to_csv(T / "component_summary.csv", index=False)
P = pd.DataFrame(pairs).sort_values("hamming")
P.to_csv(T / "splitA_pairs_le10.csv", index=False)
print(S.groupby("threshold")[["pairs", "cross_A", "cross_B"]].sum())
print(C.to_string(index=False))
print("Split A cross pairs:", len(P), "distances", sorted(P.hamming))
D["code"] = D.fn.str.extract(r"(?<!\d)(\d{4})(?=[.\s])", expand=False).where(
    ~D.fn.str.match(r"^A\d{3} - "), "dated"
)
print("\n4-digit codes in filenames x Split B:")
print(D.groupby(["cls", "code"], dropna=False).B.value_counts().unstack(fill_value=0).to_string())
