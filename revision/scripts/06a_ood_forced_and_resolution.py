"""Forced predictions for E. globulus per checkpoint, and image size per class.
Outputs (outputs/tables): ood_forced_all.csv, resolution_by_class.csv, cladocalyx_by_resolution.csv"""

import numpy as np, pandas as pd
from PIL import Image
from collections import Counter
from common import OUT, MODELS, CLASSES, softmax, list_split

T = OUT / "outputs/tables"
short = [c.replace("Eucalyptus_", "E. ").replace("Syzygium_", "S. ") for c in CLASSES]


def size(p):
    with Image.open(p) as im:
        return f"{im.size[0]}x{im.size[1]}"


res_rows = []
for sp in ("train", "val", "test"):
    for p, l in list_split(sp):
        res_rows.append(dict(split=sp, cls=short[l], res=size(p)))
for p, _ in list_split("ood"):
    res_rows.append(dict(split="ood", cls="E. globulus (external)", res=size(p)))
R = pd.DataFrame(res_rows)
tab = pd.crosstab(R.cls, R.res)
tab.to_csv(T / "resolution_by_class.csv")
print(tab, "\n")
forced = []
for m in MODELS:
    for s in (42, 2025, 3407):
        z = np.load(OUT / "cache" / f"pred_{m}_s{s}_ood.npz")
        p = softmax(z["logits"])
        pr = p.argmax(1)
        c = Counter(pr)
        top, n = c.most_common(1)[0]
        forced.append(
            dict(
                model=m,
                seed=s,
                top_class=short[top],
                top_pct=round(n / len(pr) * 100, 2),
                cladocalyx_pct=round(c.get(1, 0) / len(pr) * 100, 2),
                mean_conf=round(p.max(1).mean(), 3),
                distribution="; ".join(f"{short[k]} {v}" for k, v in c.most_common()),
            )
        )
F = pd.DataFrame(forced)
F.to_csv(T / "ood_forced_all.csv", index=False)
print(F.drop(columns="distribution").to_string(index=False), "\n")
test = list_split("test")
tres = np.array([size(p) for p, _ in test])
y = np.array([l for _, l in test])
rows = []
for m in MODELS:
    for s in (42, 2025, 3407):
        z = np.load(OUT / "cache" / f"pred_{m}_s{s}_test.npz")
        p = softmax(z["logits"])
        for r in sorted(set(tres[y == 1])):
            k = (y == 1) & (tres == r)
            rows.append(
                dict(
                    model=m,
                    seed=s,
                    cladocalyx_res=r,
                    n=int(k.sum()),
                    acc=round((p[k].argmax(1) == 1).mean(), 3),
                    mean_p_cladocalyx=round(p[k, 1].mean(), 3),
                )
            )
C = pd.DataFrame(rows)
C.to_csv(T / "cladocalyx_by_resolution.csv", index=False)
print(C.to_string(index=False))
