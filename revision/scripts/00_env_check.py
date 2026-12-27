"""Check that the cached predictions reproduce the reported test F1-macro of all 12 checkpoints
and the calibration of ConvNeXt-Tiny (seed 3407). Output: outputs/tables/repro_check.csv"""

import numpy as np, pandas as pd
from sklearn.metrics import f1_score, accuracy_score
from common import OUT, softmax, ece_bins

PAPER_F1 = {  # results_summary/test_results_splitB_4models_3seeds.csv
    ("resnet50", 42): 0.8646885521885521,
    ("resnet50", 2025): 0.977930293907755,
    ("resnet50", 3407): 0.9273033067238918,
    ("efficientnet_b4", 42): 0.7901481700728008,
    ("efficientnet_b4", 2025): 0.8084568127096088,
    ("efficientnet_b4", 3407): 0.7813266540138537,
    ("convnext_tiny", 42): 0.9865056818181819,
    ("convnext_tiny", 2025): 0.9104915666569103,
    ("convnext_tiny", 3407): 0.9865056818181819,
    ("vit_b16", 42): 0.8190230550348879,
    ("vit_b16", 2025): 0.9283625356125356,
    ("vit_b16", 3407): 0.8421363042351555,
}
rows = []
for (m, s), ref in PAPER_F1.items():
    f = OUT / "cache" / f"pred_{m}_s{s}_test.npz"
    if not f.exists():
        rows.append(dict(model=m, seed=s, status="missing"))
        continue
    z = np.load(f)
    y = z["labels"]
    pr = z["logits"].argmax(1)
    f1 = f1_score(y, pr, average="macro")
    rows.append(
        dict(
            model=m,
            seed=s,
            f1_repro=round(f1, 4),
            f1_paper=round(ref, 4),
            acc_repro=round(accuracy_score(y, pr), 4),
            errors=int((pr != y).sum()),
            status="OK" if abs(f1 - ref) < 0.005 else "MISMATCH",
        )
    )
df = pd.DataFrame(rows)
print(df.to_string(index=False))
z = np.load(OUT / "cache/pred_convnext_tiny_s3407_test.npz")
p = softmax(z["logits"])
pr = p.argmax(1)
ece, mce, _ = ece_bins(p.max(1), (pr == z["labels"]).astype(int))
print(f"ConvNeXt s3407 ECE={ece:.4f} (paper 0.0988)  MCE={mce:.4f} (paper 0.6233)")
(OUT / "outputs/tables").mkdir(parents=True, exist_ok=True)
df.to_csv(OUT / "outputs/tables/repro_check.csv", index=False)
