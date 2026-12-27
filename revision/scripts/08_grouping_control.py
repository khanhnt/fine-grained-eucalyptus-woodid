"""Control classifier: how grouping and allocation change the score on the same images.
Multi-scale LBP and colour statistics with an RBF support vector machine, fixed settings.
1. Split A, Split A without the training image of each near-duplicate pair, and Split B.
2. Six split designs (grouping rule, pHash merging, allocation) with 20 split seeds each.
Outputs (outputs/tables): control_paper_splits.csv, splitA_pair_exposure.csv, control_grouping_factorial.csv
"""

import random
from pathlib import Path
import numpy as np, pandas as pd, cv2
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score, accuracy_score
from common import NFC, OUT, IMG_CACHE, CLASSES, cache_file, filename_group, list_split, load_split_a

T = OUT / "outputs/tables"


def lbp_hist(g, R, P=8):
    g = g.astype(np.float32)
    h, w = g.shape
    X, Y = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    bits = []
    for k in range(P):
        a = 2 * np.pi * k / P
        bits.append(
            cv2.remap(
                g,
                X + R * np.cos(a).astype(np.float32),
                Y - R * np.sin(a).astype(np.float32),
                cv2.INTER_LINEAR,
            )
            >= g - 1e-3
        )
    b = np.stack(bits).astype(np.uint8)[:, 8:-8, 8:-8]
    tr = (b != np.roll(b, 1, 0)).sum(0)
    s = b.sum(0)
    code = np.where(tr <= 2, s, P + 1)
    v = (g - cv2.blur(g, (3, 3))) ** 2
    return np.bincount(code.ravel(), minlength=P + 2) / code.size


def feat(p):
    im = np.load(cache_file(p, 224))
    g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)
    f = [lbp_hist(g, r) for r in (1, 2, 4, 8)]
    g2 = cv2.resize(g, (112, 112), interpolation=cv2.INTER_AREA)
    f += [lbp_hist(g2, r) for r in (1, 2, 4)]
    lab = cv2.cvtColor(im, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
    return np.concatenate(f + [lab.mean(0) / 255, lab.std(0) / 255])


items = [(p, l, s) for s in ("train", "val", "test") for p, l in list_split(s)]
ff = IMG_CACHE / "lbp.npy"
X = np.load(ff) if ff.exists() else np.stack([feat(p) for p, _, _ in items])
np.save(ff, X)
y = np.array([l for _, l, _ in items])
D = pd.DataFrame(
    dict(cls=[CLASSES[l] for l in y], fn=[NFC(p.name) for p, _, _ in items], B=[s for *_, s in items])
)
A = load_split_a()
D = D.merge(
    A[["cls", "fn", "split", "folder"]].rename(columns={"split": "A"}),
    on=["cls", "fn"],
    how="left",
    validate="1:1",
)
D["code"] = [filename_group(Path(f).stem) for f in D.fn]
H = np.load(IMG_CACHE / "phash_all.npy").astype(np.int16)
edges = []
for c, g in D.groupby("cls"):
    ix = g.index.values
    d = (H[ix][:, None] != H[ix][None]).sum(2)
    a, b = np.where(np.triu(d <= 10, 1))
    edges += [(ix[i], ix[j]) for i, j in zip(a, b)]


def comps(col, ph):
    p = list(range(len(D)))

    def fd(x):
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    for v in D.groupby(["cls", col]).indices.values():
        for w in v[1:]:
            p[fd(w)] = fd(v[0])
    if ph:
        for a, b in edges:
            p[fd(b)] = fd(a)
    return np.array([fd(i) for i in range(len(D))])


def run(tr, te):
    m = make_pipeline(StandardScaler(), SVC(C=10, gamma="scale")).fit(X[tr], y[tr])
    q = m.predict(X[te])
    return (
        f1_score(y[te], q, average="macro", labels=np.arange(8), zero_division=0) * 100,
        accuracy_score(y[te], q) * 100,
    )


# 1. the two splits of the paper
a, b = np.array(edges).T
x = D.A.values[a] != D.A.values[b]
cp = [(i, j) for i, j, k in zip(a, b, x) if k]
drop = {i for pr in cp for i in pr if D.A[i] == "train"}
te_hit = {k for i, j in cp for k, o in ((i, j), (j, i)) if D.A[k] == "test" and D.A[o] == "train"}
vt = {k for pr in cp for k in pr if D.A[k] == "test"}
trA = (D.A == "train").values
teA = (D.A == "test").values
keep = trA.copy()
keep[list(drop)] = False
R = [
    ("Split A", *run(trA, teA), trA.sum()),
    ("Split A, paired train images removed", *run(keep, teA), keep.sum()),
    ("Split B", *run((D.B == "train").values, (D.B == "test").values), (D.B == "train").sum()),
]
R = pd.DataFrame(R, columns=["setting", "f1", "acc", "n_train"]).round(2)
R.to_csv(T / "control_paper_splits.csv", index=False)
print(R.to_string(index=False))
E = dict(
    cross_pairs=len(cp),
    train_images_involved=len(drop),
    test_images_with_train_partner=len(te_hit),
    test_images_in_any_cross_pair=len(vt),
    n_test=int(teA.sum()),
    max_acc_loss_points=len(te_hit) / teA.sum() * 100,
)
pd.DataFrame([E]).round(3).to_csv(T / "splitA_pair_exposure.csv", index=False)
print(E)
# 2. six designs, 20 split seeds each
from sklearn.model_selection import GroupShuffleSplit

D["dated"] = D.fn.str.match(r"^A\d{3} - |^\d{5,}\.png$").values


def balanced(
    comp, seed
):  # rebalance_strict_components.assign_components: largest group first, fill the partition with the largest deficit
    rng = random.Random(seed)
    out = np.empty(len(D), dtype=object)
    for c, g in D.groupby("cls"):
        cs = [
            (k, list(v))
            for k, v in pd.Series(comp[g.index], index=g.index).groupby(comp[g.index]).groups.items()
        ]
        rng.shuffle(cs)
        cs.sort(key=lambda t: len(t[1]), reverse=True)
        n = len(g)
        tg = dict(train=0.7 * n, val=0.15 * n, test=0.15 * n)
        ct = dict(train=0, val=0, test=0)
        for i, (k, v) in enumerate(cs):
            q = ("train", "val", "test")[i] if i < 3 else max(tg, key=lambda t: tg[t] - ct[t])
            out[v] = q
            ct[q] += len(v)
    return out


def shuffled(comp, seed):  # random allocation of groups per class, 70/15/15
    out = np.empty(len(D), dtype=object)
    for c, g in D.groupby("cls"):
        ix = g.index.values
        tr, re_ = next(GroupShuffleSplit(1, test_size=0.30, random_state=seed).split(ix, groups=comp[ix]))
        r = ix[re_]
        va, te = next(GroupShuffleSplit(1, test_size=0.5, random_state=seed + 1000).split(r, groups=comp[r]))
        out[ix[tr]] = "train"
        out[r[va]] = "val"
        out[r[te]] = "test"
    return out


rows = []
ea = np.array(edges)
for gr, ph, al, cm in [
    ("folder", "no", "random", comps("folder", 0)),
    ("folder", "yes", "random", comps("folder", 1)),
    ("folder", "no", "size-balanced", comps("folder", 0)),
    ("folder", "yes", "size-balanced", comps("folder", 1)),
    ("species code", "no", "size-balanced", comps("code", 0)),
    ("species code", "yes", "size-balanced", comps("code", 1)),
]:
    for s_ in range(20):
        S = (shuffled if al == "random" else balanced)(cm, s_)
        f, ac = run(S == "train", S == "test")
        dt = D.dated.values
        rows.append(
            dict(
                grouping=gr,
                phash_merge=ph,
                allocation=al,
                split_seed=s_,
                f1=f,
                acc=ac,
                cross_pairs=int((S[ea[:, 0]] != S[ea[:, 1]]).sum()),
                n_test=int((S == "test").sum()),
                pct_test_dated=dt[S == "test"].mean() * 100,
                pct_dated_in_train=(S[dt] == "train").mean() * 100,
            )
        )
W = pd.DataFrame(rows)
W.round(3).to_csv(T / "control_grouping_factorial.csv", index=False)
k = ["grouping", "phash_merge", "allocation"]
print(
    W.groupby(k)
    .agg(
        f1=("f1", "mean"),
        sd=("f1", "std"),
        lo=("f1", "min"),
        hi=("f1", "max"),
        cross=("cross_pairs", "mean"),
        n_test=("n_test", "mean"),
        test_dated=("pct_test_dated", "mean"),
        dated_in_train=("pct_dated_in_train", "mean"),
    )
    .round(2)
    .to_string()
)
for n in "AB":
    S = D[n].values
    dt = D.dated.values
    print(
        "paper split",
        n,
        "test dated %.1f%%, dated images in train %.1f%%"
        % (dt[S == "test"].mean() * 100, (S[dt] == "train").mean() * 100),
    )
P = W.pivot(index="split_seed", columns=k, values="f1")


def eff(a, b, t):
    d = P[a] - P[b]
    print("%-45s %+.2f (SD %.2f)" % (t, d.mean(), d.std()))


eff(("folder", "no", "random"), ("folder", "yes", "random"), "pHash merge, folder/random")
eff(("folder", "no", "size-balanced"), ("folder", "yes", "size-balanced"), "pHash merge, folder/balanced")
eff(
    ("species code", "no", "size-balanced"),
    ("species code", "yes", "size-balanced"),
    "pHash merge, code/balanced",
)
eff(("folder", "yes", "size-balanced"), ("species code", "yes", "size-balanced"), "folder vs code, balanced")
eff(("folder", "yes", "random"), ("folder", "yes", "size-balanced"), "random vs size-balanced, folder")
# within Split A: accuracy by series
for n in "AB":
    S = D[n].values
    m = make_pipeline(StandardScaler(), SVC(C=10, gamma="scale")).fit(X[S == "train"], y[S == "train"])
    te = S == "test"
    q = m.predict(X[te])
    dt = D.dated.values[te]
    print(
        "Split",
        n,
        "acc folder-series %.1f (n=%d) dated-series %.1f (n=%d)"
        % ((q == y[te])[~dt].mean() * 100, (~dt).sum(), (q == y[te])[dt].mean() * 100, dt.sum()),
    )
