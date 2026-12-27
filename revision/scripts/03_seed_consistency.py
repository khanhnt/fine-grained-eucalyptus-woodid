"""Errors and confused species pairs per model and seed, and agreement between seeds.
Outputs (outputs/tables): errors_by_seed.csv, error_pairs_by_seed.csv, seed_agreement.csv"""

import numpy as np, pandas as pd, os
from sklearn.metrics import f1_score
from common import OUT, CLASSES, MODELS

short = {c: c.replace("Eucalyptus_", "E. ").replace("Syzygium_", "S. ") for c in CLASSES}
T = OUT / "outputs/tables"
rows, pairs, agree = [], [], []
pred = {}
for m in MODELS:
    for s in (42, 2025, 3407):
        z = np.load(OUT / "cache" / f"pred_{m}_s{s}_test.npz")
        y = z["labels"]
        p = z["logits"].argmax(1)
        pred[(m, s)] = (p, y, z["paths"])
        err = p != y
        rows.append(
            dict(
                model=m,
                seed=s,
                n_errors=int(err.sum()),
                f1_macro=round(f1_score(y, p, average="macro") * 100, 2),
                n_confusion_pairs=len({(a, b) for a, b in zip(y[err], p[err])}),
            )
        )
        for (a, b), n in pd.Series(list(zip(y[err], p[err]))).value_counts().items():
            pairs.append(dict(model=m, seed=s, true=short[CLASSES[a]], predicted=short[CLASSES[b]], n=int(n)))
for m in MODELS:
    for s1, s2 in ((42, 2025), (42, 3407), (2025, 3407)):
        p1, y, paths = pred[(m, s1)]
        p2, _, _ = pred[(m, s2)]
        e1, e2 = set(np.where(p1 != y)[0]), set(np.where(p2 != y)[0])
        agree.append(
            dict(
                model=m,
                seeds=f"{s1} vs {s2}",
                prediction_agreement=round((p1 == p2).mean() * 100, 2),
                errors_a=len(e1),
                errors_b=len(e2),
                shared_errors=len(e1 & e2),
            )
        )
pd.DataFrame(rows).to_csv(T / "errors_by_seed.csv", index=False)
pd.DataFrame(pairs).sort_values(["model", "seed", "n"], ascending=[True, True, False]).to_csv(
    T / "error_pairs_by_seed.csv", index=False
)
pd.DataFrame(agree).to_csv(T / "seed_agreement.csv", index=False)
print(pd.DataFrame(rows).to_string(index=False))
print()
print(pd.DataFrame(agree).to_string(index=False))
pp = pd.DataFrame(pairs)
print()
print(pp[pp.model == "convnext_tiny"].to_string(index=False))
p42, y, paths = pred[("convnext_tiny", 42)]
e = np.where(p42 != y)[0]
print("\nConvNeXt seed 42 errors:", [os.path.basename(str(paths[i])) for i in e])
p3407 = pred[("convnext_tiny", 3407)][0]
e3 = np.where(p3407 != y)[0]
print("ConvNeXt seed 3407 errors:", [os.path.basename(str(paths[i])) for i in e3])
