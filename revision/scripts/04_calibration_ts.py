"""Calibration, OOD detection, and threshold rejection for all 12 checkpoints, before and after
temperature scaling. The temperature is fitted on the validation set by minimizing NLL.
Outputs (outputs/tables): calibration_all.csv, calibration_bins_all.csv, ood_all.csv,
threshold_rejection_all.csv, gate_from_val.csv"""

import numpy as np, pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, log_softmax
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve
from common import OUT, MODELS, softmax, ece_bins

T = OUT / "outputs/tables"


def nll(z, y, t):
    return -log_softmax(z / t, axis=1)[np.arange(len(y)), y].mean()


def fit_T(z, y):
    return minimize_scalar(lambda t: nll(z, y, t), bounds=(0.05, 10), method="bounded").x


def brier(p, y):
    oh = np.eye(p.shape[1])[y]
    return ((p - oh) ** 2).sum(1).mean()


def ood_metrics(sk, so):
    yt = np.r_[np.ones(len(sk)), np.zeros(len(so))]
    sc = np.r_[sk, so]
    fpr, tpr, _ = roc_curve(yt, sc)
    fpr95 = fpr[np.where(tpr >= 0.95)[0][0]]
    return dict(
        auroc=roc_auc_score(yt, sc),
        aupr_in=average_precision_score(yt, sc),
        aupr_out=average_precision_score(1 - yt, -sc),
        fpr95=fpr95,
    )


cal, bins, ood, thr, gate = [], [], [], [], []
for m in MODELS:
    for s in (42, 2025, 3407):
        L = {sp: np.load(OUT / "cache" / f"pred_{m}_s{s}_{sp}.npz") for sp in ("val", "test", "ood")}
        zv, yv = L["val"]["logits"].astype(np.float64), L["val"]["labels"]
        zt, yt = L["test"]["logits"].astype(np.float64), L["test"]["labels"]
        zo = L["ood"]["logits"].astype(np.float64)
        Tv = fit_T(zv, yv)
        for tag, t in (("uncalibrated", 1.0), ("temp_scaled", Tv)):
            pt, pv, po = softmax(zt / t), softmax(zv / t), softmax(zo / t)
            correct = (pt.argmax(1) == yt).astype(int)
            ece, mce, rows = ece_bins(pt.max(1), correct)
            cal.append(
                dict(
                    model=m,
                    seed=s,
                    setting=tag,
                    T=round(t, 4),
                    acc=correct.mean(),
                    mean_conf=pt.max(1).mean(),
                    mean_conf_correct=pt.max(1)[correct == 1].mean(),
                    ece=ece,
                    mce=mce,
                    nll=nll(zt, yt, t),
                    brier=brier(pt, yt),
                )
            )
            for r in rows:
                bins.append(dict(model=m, seed=s, setting=tag, **r))
            ent = lambda p: -(p * np.log(np.clip(p, 1e-12, 1))).sum(1)
            scores = {
                "max_softmax": (pt.max(1), po.max(1)),
                "neg_entropy": (-ent(pt), -ent(po)),
                "neg_energy": (t * logsumexp(zt / t, 1), t * logsumexp(zo / t, 1)),
            }
            for name, (sk, so) in scores.items():
                ood.append(dict(model=m, seed=s, setting=tag, score=name, **ood_metrics(sk, so)))
            for th in (0.5, 0.6, 0.7, 0.8, 0.9, 0.95):
                acc_known = pt.max(1) >= th
                thr.append(
                    dict(
                        model=m,
                        seed=s,
                        setting=tag,
                        threshold=th,
                        known_accepted_pct=acc_known.mean() * 100,
                        known_correct_accepted_pct=(acc_known & (correct == 1)).sum()
                        / max(correct.sum(), 1)
                        * 100,
                        ood_rejected_pct=(po.max(1) < th).mean() * 100,
                    )
                )
            # lowest threshold that rejects every validation error
            cv = pv.max(1)
            okv = pv.argmax(1) == yv
            g = cv[~okv].max() + 1e-6 if (~okv).any() else 0.5
            gate.append(
                dict(
                    model=m,
                    seed=s,
                    setting=tag,
                    gate_from_val=g,
                    val_correct_accepted_pct=(cv[okv] >= g).mean() * 100,
                    val_errors_rejected_pct=100.0,
                    test_correct_accepted_pct=(pt.max(1)[correct == 1] >= g).mean() * 100,
                    test_errors_rejected_pct=(
                        (pt.max(1)[correct == 0] < g).mean() * 100 if (correct == 0).any() else np.nan
                    ),
                    ood_rejected_pct=(po.max(1) < g).mean() * 100,
                )
            )
for name, rows in (
    ("calibration_all", cal),
    ("calibration_bins_all", bins),
    ("ood_all", ood),
    ("threshold_rejection_all", thr),
    ("gate_from_val", gate),
):
    pd.DataFrame(rows).round(4).to_csv(T / f"{name}.csv", index=False)
c = pd.DataFrame(cal)
print(c.round(4).to_string(index=False))
o = pd.DataFrame(ood)
print()
print(o[o.score == "neg_energy"].round(4).to_string(index=False))
