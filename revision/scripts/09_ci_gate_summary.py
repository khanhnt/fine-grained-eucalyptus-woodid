"""Component-level bootstrap intervals for F1-macro, a confidence gate chosen on the validation set,
and temperatures fitted with and without the 40 number-named E. grandis validation images.
Outputs (outputs/tables): cluster_bootstrap_ci.csv, gate_val95_and_temperature.csv"""

import numpy as np, pandas as pd, os, re
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax
from sklearn.metrics import f1_score
from common import IMG_CACHE, MODELS, OUT, ece_bins, filename_group, list_split, softmax

T = OUT / "outputs/tables"
rng = np.random.default_rng(0)


al = [(p, l, s) for s in ("train", "val", "test") for p, l in list_split(s)]
H = np.load(IMG_CACHE / "phash_all.npy").astype(np.int16)
te = [i for i, a in enumerate(al) if a[2] == "test"]
y = np.array([al[i][1] for i in te])
p = list(range(len(te)))


def fd(x):
    while p[x] != x:
        x = p[x]
    return x


for a in range(len(te)):
    for b in range(a + 1, len(te)):
        if y[a] == y[b] and (
            filename_group(al[te[a]][0].stem) == filename_group(al[te[b]][0].stem)
            or (H[te[a]] != H[te[b]]).sum() <= 10
        ):
            p[fd(b)] = fd(a)
g = np.array([fd(i) for i in range(len(te))])
print("test clusters", len(set(g)), "per class", [len(set(g[y == k])) for k in range(8)])
by = [[np.where(g == c)[0] for c in sorted(set(g[y == k]))] for k in range(8)]
P = {}
for m in MODELS:
    for s in (42, 2025, 3407):
        z = np.load(OUT / f"cache/pred_{m}_s{s}_test.npz")
        assert (z["labels"] == y).all()
        P[m, s] = z["logits"].argmax(1)
B = 2000
idx = [
    np.concatenate([np.concatenate([cl[i] for i in rng.integers(0, len(cl), len(cl))]) for cl in by])
    for _ in range(B)
]


def F(q, i):
    return f1_score(y[i], q[i], average="macro", labels=np.arange(8), zero_division=0) * 100


rows = []
BS = {}
for k, q in P.items():
    b = np.array([F(q, i) for i in idx])
    BS[k] = b
    rows.append(
        dict(
            model=k[0],
            seed=k[1],
            f1=F(q, np.arange(len(y))),
            lo=np.percentile(b, 2.5),
            hi=np.percentile(b, 97.5),
        )
    )
R = pd.DataFrame(rows).round(2)
R.to_csv(T / "cluster_bootstrap_ci.csv", index=False)
print(R.to_string(index=False))
for m in MODELS:
    b = np.mean([BS[m, s] for s in (42, 2025, 3407)], 0)
    print(
        "seed-mean F1 CI",
        m,
        round(np.mean([F(P[m, s], np.arange(len(y))) for s in (42, 2025, 3407)]), 2),
        np.percentile(b, [2.5, 97.5]).round(2),
    )
nll = lambda z, y, t: -log_softmax(z / t, axis=1)[np.arange(len(y)), y].mean()
gr = []
for m in MODELS:
    for s in (42, 2025, 3407):
        L = {sp: np.load(OUT / f"cache/pred_{m}_s{s}_{sp}.npz") for sp in ("val", "test", "ood")}
        zv, yv = L["val"]["logits"].astype(float), L["val"]["labels"]
        zt = L["test"]["logits"].astype(float)
        zo = L["ood"]["logits"].astype(float)
        nm = np.array([os.path.basename(str(q)) for q in L["val"]["paths"]])
        blk = (yv == 4) & np.array([bool(re.fullmatch(r"\d{5,6}\.png", k)) for k in nm])
        fit = lambda k: minimize_scalar(lambda t: nll(zv[k], yv[k], t), bounds=(0.05, 10), method="bounded").x
        T1 = fit(np.ones(len(yv), bool))
        T2 = fit(~blk)
        e = lambda t: ece_bins(softmax(zt / t).max(1), (zt.argmax(1) == y).astype(int))[0]
        cv = softmax(zv).max(1)
        ok = zv.argmax(1) == yv
        th = np.quantile(cv[ok], 0.05)
        ct = softmax(zt).max(1)
        okt = zt.argmax(1) == y
        co = softmax(zo).max(1)
        gr.append(
            dict(
                model=m,
                seed=s,
                T_val=T1,
                ece_raw=e(1),
                ece_T=e(T1),
                T_noblock=T2,
                ece_Tnoblock=e(T2),
                gate95=th,
                val_err_flagged=(cv[~ok] < th).mean() * 100,
                test_ok_kept=(ct[okt] >= th).mean() * 100,
                test_err_flagged=(ct[~okt] < th).mean() * 100,
                n_err=(~okt).sum(),
                ood_flagged=(co < th).mean() * 100,
            )
        )
G = pd.DataFrame(gr).round(3)
G.to_csv(T / "gate_val95_and_temperature.csv", index=False)
print(G.to_string(index=False))
c = pd.read_csv(T / "calibration_all.csv")
print(
    c.groupby(["model", "setting"], sort=False)[["acc", "mean_conf", "ece", "mce", "nll", "brier", "T"]]
    .agg(["mean", "std"])
    .round(4)
    .to_string()
)
o = pd.read_csv(T / "ood_all.csv")
print(
    (
        o.groupby(["model", "setting", "score"], sort=False)[["auroc", "aupr_in", "aupr_out", "fpr95"]].agg(
            ["mean", "std"]
        )
        * 100
    )
    .round(2)
    .to_string()
)
t = pd.read_csv(T / "threshold_rejection_all.csv")
t = t[t.model == "convnext_tiny"]
print(
    t.groupby(["setting", "threshold"], sort=False)[["known_accepted_pct", "ood_rejected_pct"]]
    .agg(["mean", "std"])
    .round(2)
    .to_string()
)
