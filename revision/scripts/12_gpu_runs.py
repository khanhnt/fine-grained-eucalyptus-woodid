"""Analysis of the additional training runs in gpu/results.
A, A_clean: Split A with and without the 15 near-duplicate pairs (four models, three seeds)
B_noLS:     ConvNeXt-Tiny on Split B without label smoothing (three seeds), compared with the
            label-smoothed checkpoints
Outputs (outputs/tables): gpu_splitA_runs.csv, gpu_splitA_paired.csv, gpu_splitA_pair_images.csv,
nols_calibration.csv, nols_bins.csv, nols_ood.csv, nols_thresholds.csv, nols_gate.csv, nols_errors.csv"""

import numpy as np, pandas as pd, os, re
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, log_softmax
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve, f1_score, accuracy_score
from common import CLASSES, MODELS, NFC, OUT, ece_bins, list_split, load_split_a, softmax

T = OUT / "outputs/tables"
G = OUT / "gpu/results"
SEEDS = (42, 2025, 3407)
F1 = lambda y, q: f1_score(y, q, average="macro") * 100
strip = lambda a: [NFC(str(n))[:-4] for n in a]  # saved names end in ".png.png"
Z = lambda v, m, s: np.load(G / f"{v}_{m}_s{s}.npz")
isd = lambda n: bool(re.match(r"^A\d{3} - ", n))
isn = lambda n: bool(re.fullmatch(r"\d{5,}\.png", n))
kind = lambda n: "dated" if isd(n) else "numeric" if isn(n) else "folder"

# Split A with and without the pairs
A = load_split_a()
A = {(c, n): s for c, n, s in zip(A.cls, A.fn, A.split)}
pairs = pd.read_csv(T / "splitA_pairs_le10.csv")
exposed, inpair = set(), set()
for r in pairs.itertuples():
    a, b = (r.cls, NFC(r.a)), (r.cls, NFC(r.b))
    s = {A[a], A[b]}
    for k in (a, b):
        if A[k] == "test":
            inpair.add(k)
            exposed |= {k} if "train" in s else set()
rows, pr, img, OK = [], [], [], {}
for m in MODELS:
    for s in SEEDS:
        for v in ("A", "A_clean"):
            z = Z(v, m, s)
            y, q = z["test_y"], z["test_logits"].argmax(1)
            keys = [(CLASSES[i], n) for i, n in zip(y, strip(z["test_files"]))]
            assert list(z["classes"]) == CLASSES and all(A[k] == "test" for k in keys) and len(keys) == 387
            OK[v, m, s] = dict(zip(keys, q == y))
            bad = [k for k, o in zip(keys, q == y) if not o]
            rows.append(
                dict(
                    variant=v,
                    model=m,
                    seed=s,
                    acc=accuracy_score(y, q) * 100,
                    f1=F1(y, q),
                    errors=len(bad),
                    best_epoch=int(z["best_epoch"]),
                    best_val_f1=float(z["best_val_f1"]),
                    err_exposed=sum(k in exposed for k in bad),
                    err_folder=sum(kind(k[1]) == "folder" for k in bad),
                    err_dated=sum(kind(k[1]) == "dated" for k in bad),
                    err_numeric=sum(kind(k[1]) == "numeric" for k in bad),
                )
            )
            for k, t in zip(keys, zip(q, softmax(z["test_logits"]).max(1))):
                if k in inpair:
                    img.append(
                        dict(
                            variant=v,
                            model=m,
                            seed=s,
                            cls=k[0],
                            file=k[1],
                            partner_in_train=k in exposed,
                            pred=CLASSES[t[0]],
                            conf=t[1],
                            ok=CLASSES[t[0]] == k[0],
                        )
                    )
R = pd.DataFrame(rows)
R.round(4).to_csv(T / "gpu_splitA_runs.csv", index=False)
print(R.round(3).to_string(index=False))
print(
    R.groupby(["variant", "model"], sort=False)[["f1", "acc", "errors"]]
    .agg(["mean", "std", "min", "max"])
    .round(3)
    .to_string()
)
for m in MODELS:
    for s in SEEDS:
        a, b = OK["A", m, s], OK["A_clean", m, s]
        f = R.set_index(["variant", "model", "seed"]).f1
        n1, n2 = sum(a[k] and not b[k] for k in a), sum(b[k] and not a[k] for k in a)
        pr.append(
            dict(
                model=m,
                seed=s,
                f1_A=f["A", m, s],
                f1_clean=f["A_clean", m, s],
                diff=f["A_clean", m, s] - f["A", m, s],
                only_A_correct=n1,
                only_clean_correct=n2,
                p=binomtest(n1, n1 + n2, 0.5).pvalue if n1 + n2 else 1.0,
            )
        )
D = pd.DataFrame(pr)
D.round(4).to_csv(T / "gpu_splitA_paired.csv", index=False)
print(D.round(4).to_string(index=False))
print(
    "mean diff per model",
    D.groupby("model", sort=False)["diff"].mean().round(3).to_dict(),
    "overall %.3f sd %.3f" % (D["diff"].mean(), D["diff"].std()),
    "discordant",
    D.only_A_correct.sum(),
    D.only_clean_correct.sum(),
)
I = pd.DataFrame(img)
I.round(4).to_csv(T / "gpu_splitA_pair_images.csv", index=False)
print(len(exposed), len(inpair))
print(I.groupby(["variant", "partner_in_train"]).ok.agg(["sum", "count"]))
print(I[~I.ok].to_string(index=False))
print(I.groupby(["variant", "partner_in_train"]).conf.mean())
e = {}
for (v, m, s), d in OK.items():
    for k, o in d.items():
        if not o:
            e.setdefault((k, kind(k[1])), []).append(f"{v}/{m}/{s}")
for k, w in sorted(e.items(), key=lambda t: -len(t[1])):
    print(len(w), k, k[0] in exposed)


# Split B without label smoothing
def nll(z, y, t):
    return -log_softmax(z / t, axis=1)[np.arange(len(y)), y].mean()


def fitT(z, y):
    return minimize_scalar(lambda t: nll(z, y, t), bounds=(0.05, 10), method="bounded").x


def brier(p, y):
    return ((p - np.eye(8)[y]) ** 2).sum(1).mean()


def ood(sk, so):
    yt = np.r_[np.ones(len(sk)), np.zeros(len(so))]
    sc = np.r_[sk, so]
    fpr, tpr, _ = roc_curve(yt, sc)
    return dict(
        auroc=roc_auc_score(yt, sc) * 100,
        aupr_in=average_precision_score(yt, sc) * 100,
        aupr_out=average_precision_score(1 - yt, -sc) * 100,
        fpr95=fpr[np.where(tpr >= 0.95)[0][0]] * 100,
    )


def load(v, s):
    if v == "LS":
        L = {k: np.load(OUT / f"cache/pred_convnext_tiny_s{s}_{k}.npz") for k in ("val", "test", "ood")}
        return {
            k: (
                L[k]["logits"].astype(float),
                L[k]["labels"],
                [NFC(os.path.basename(str(p))) for p in L[k]["paths"]],
            )
            for k in L
        }
    z = Z("B_noLS", "convnext_tiny", s)
    return {
        "val": (z["val_logits"].astype(float), z["val_y"], strip(z["val_files"])),
        "test": (z["test_logits"].astype(float), z["test_y"], strip(z["test_files"])),
        "ood": (z["ood_logits"].astype(float), None, None),
    }


tr = {
    (CLASSES[l], (re.search(r"- (\d{8})_", NFC(p.name)) or [0, 0])[1])
    for p, l in list_split("train")
    if isd(NFC(p.name))
}
C, B, O, H, W, E = [], [], [], [], [], []
for v in ("LS", "noLS"):
    for s in SEEDS:
        L = load(v, s)
        zv, yv, nv = L["val"]
        zt, yt, nt = L["test"]
        zo = L["ood"][0]
        qt = zt.argmax(1)
        Tv = fitT(zv, yv)
        blk = np.array([y == 4 and isn(n) for y, n in zip(yv, nv)])
        assert blk.sum() == 40 and len(yt) == 395 and len(zo) == 607
        ex = [
            (
                "folder"
                if not isd(n)
                else "seen" if (CLASSES[y], re.search(r"- (\d{8})_", n)[1]) in tr else "unseen"
            )
            for y, n in zip(yt, nt)
        ]
        bad = qt != yt
        conf = (
            pd.Series([f"{CLASSES[a]}>{CLASSES[b]}" for a, b in zip(yt[bad], qt[bad])])
            .value_counts()
            .to_dict()
        )
        E.append(
            dict(
                variant=v,
                seed=s,
                acc=(~bad).mean() * 100,
                f1=F1(yt, qt),
                errors=int(bad.sum()),
                **{
                    f"err_{k}": int(sum(b and x == k for b, x in zip(bad, ex)))
                    for k in ("folder", "seen", "unseen")
                },
                val_f1=F1(yv, zv.argmax(1)),
                block_errors=int((zv.argmax(1) != yv)[blk].sum()),
                pairs=str(conf),
                T=Tv,
                T_noblock=fitT(zv[~blk], yv[~blk]),
                clado=(zo.argmax(1) == 1).mean() * 100,
                ood_conf=softmax(zo).max(1).mean(),
            )
        )
        cv = softmax(zv).max(1)
        okv = zv.argmax(1) == yv
        g = np.quantile(cv[okv], 0.05)
        ct, co = softmax(zt).max(1), softmax(zo).max(1)
        W.append(
            dict(
                variant=v,
                seed=s,
                gate=g,
                val_err_flagged=(cv[~okv] < g).mean() * 100,
                test_ok_kept=(ct[~bad] >= g).mean() * 100,
                test_err_flagged=int((ct[bad] < g).sum()),
                errors=int(bad.sum()),
                ood_flagged=(co < g).mean() * 100,
                err_conf_median=np.median(ct[bad]),
                ok_conf_median=np.median(ct[~bad]),
            )
        )
        for tag, t in (("raw", 1.0), ("scaled", Tv)):
            p, po = softmax(zt / t), softmax(zo / t)
            ece, mce, rr = ece_bins(p.max(1), (~bad).astype(int))
            ent = lambda p: -(p * np.log(np.clip(p, 1e-12, 1))).sum(1)
            C.append(
                dict(
                    variant=v,
                    setting=tag,
                    seed=s,
                    T=t,
                    acc=(~bad).mean(),
                    conf=p.max(1).mean(),
                    brier=brier(p, yt),
                    nll=nll(zt, yt, t),
                    ece=ece,
                    mce=mce,
                )
            )
            B += [dict(variant=v, setting=tag, seed=s, **r) for r in rr if r["n"]]
            for n, (a, b) in {
                "max_softmax": (p.max(1), po.max(1)),
                "neg_entropy": (-ent(p), -ent(po)),
                "neg_energy": (t * logsumexp(zt / t, 1), t * logsumexp(zo / t, 1)),
            }.items():
                O.append(dict(variant=v, setting=tag, seed=s, score=n, **ood(a, b)))
            for th in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99):
                H.append(
                    dict(
                        variant=v,
                        setting=tag,
                        seed=s,
                        threshold=th,
                        known=(p.max(1) >= th).mean() * 100,
                        ood=(po.max(1) < th).mean() * 100,
                    )
                )
pd.set_option("display.width", 250)
K = ["variant", "setting"]
for n, r in dict(
    nols_calibration=C, nols_bins=B, nols_ood=O, nols_thresholds=H, nols_gate=W, nols_errors=E
).items():
    pd.DataFrame(r).round(4).to_csv(T / f"{n}.csv", index=False)
print(pd.DataFrame(E).round(3).to_string(index=False))
print(pd.DataFrame(W).round(3).to_string(index=False))
C = pd.DataFrame(C)
print(C.round(4).to_string(index=False))
print(
    C.groupby(K, sort=False)[["acc", "conf", "brier", "nll", "ece", "mce", "T"]]
    .agg(["mean", "std"])
    .round(4)
    .to_string()
)
O = pd.DataFrame(O)
print(O.round(2).to_string(index=False))
print(
    O.groupby(K + ["score"], sort=False)[["auroc", "aupr_in", "aupr_out", "fpr95"]]
    .agg(["mean", "std"])
    .round(2)
    .to_string()
)
print(
    pd.DataFrame(H)
    .groupby(K + ["threshold"], sort=False)[["known", "ood"]]
    .agg(["mean", "std"])
    .round(2)
    .to_string()
)
b = pd.DataFrame(B)
print(b[b.variant == "noLS"].round(3).to_string(index=False))
