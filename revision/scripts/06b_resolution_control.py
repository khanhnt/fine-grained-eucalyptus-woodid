"""Does pixel size alone drive the assignment of E. globulus to E. cladocalyx?
as_640x480:   test images are reduced to 640 pixels in width and cropped to 640x480, the size of
              the E. globulus images, before the usual preprocessing.
globulus_5x4: E. globulus images are cropped to 5:4 and enlarged to 1280x1024.
Outputs (outputs/tables): resolution_control.csv, resolution_control_by_class.csv"""

import argparse, time, numpy as np, pandas as pd, torch
from PIL import Image
from common import (
    OUT,
    IMG_CACHE,
    MODELS,
    CLASSES,
    list_split,
    load_model,
    softmax,
    IMAGENET_MEAN,
    IMAGENET_STD,
    _key,
)

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", default=["convnext_tiny", "resnet50", "efficientnet_b4"])
ap.add_argument("--budget", type=float, default=1e9)
a = ap.parse_args()
short = [c.replace("Eucalyptus_", "E. ").replace("Syzygium_", "S. ") for c in CLASSES]


def as_640x480(im):
    w, h = im.size
    im = im.resize((640, round(h * 640 / w)), Image.BILINEAR)
    W, H = im.size
    top = (H - 480) // 2
    return im.crop((0, top, 640, top + 480)) if H >= 480 else im.resize((640, 480), Image.BILINEAR)


def glob_5x4(im):
    w, h = im.size
    nw = round(h * 5 / 4)
    left = (w - nw) // 2
    return im.crop((left, 0, left + nw, h)).resize((1280, 1024), Image.BILINEAR)


VAR = {"as_640x480": ("test", as_640x480), "globulus_5x4": ("ood", glob_5x4)}
t0 = time.time()
torch.set_num_threads(4)


def arr(variant, path, s):
    f = IMG_CACHE / "variants" / variant / str(s) / f"{_key(path)}.npy"
    if f.exists():
        return np.load(f)
    f.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(path) as im:
        x = np.asarray(VAR[variant][1](im.convert("RGB")).resize((s, s), Image.BILINEAR), dtype=np.uint8)
    np.save(f, x)
    return x


out = OUT / "cache" / "resolution_control_raw.csv"
done = (
    pd.read_csv(out)
    if out.exists()
    else pd.DataFrame(columns=["model", "seed", "variant", "idx", "label", "pred", "p_clad"])
)
rows = done.to_dict("records")
have = {(r["model"], int(r["seed"]), r["variant"]) for r in rows}
pending = False
for m in a.models:
    s_in = MODELS[m][1]
    for seed in (42, 2025, 3407):
        for v, (split, _) in VAR.items():
            if (m, seed, v) in have:
                continue
            if time.time() - t0 > a.budget:
                pending = True
                continue
            items = list_split(split)
            X = np.stack([arr(v, p, s_in) for p, _ in items])
            if time.time() - t0 > a.budget:
                pending = True
                continue
            model, _, _ = load_model(m, seed)
            x = torch.from_numpy(
                ((X.astype(np.float32) / 255 - IMAGENET_MEAN) / IMAGENET_STD).transpose(0, 3, 1, 2).copy()
            )
            with torch.no_grad():
                lg = torch.cat([model(x[i : i + 32]) for i in range(0, len(x), 32)]).numpy()
            p = softmax(lg)
            rows += [
                dict(
                    model=m,
                    seed=seed,
                    variant=v,
                    idx=i,
                    label=l,
                    pred=int(p[i].argmax()),
                    p_clad=float(p[i, 1]),
                )
                for i, (_, l) in enumerate(items)
            ]
            pd.DataFrame(rows).to_csv(out, index=False)
            del model
            print(f"{m} s{seed} {v} done ({time.time()-t0:.0f}s)")
D = pd.DataFrame(rows)
if len(D):
    base = []
    for m in D.model.unique():
        for seed in (42, 2025, 3407):
            for sp, v in (("test", "as_640x480"), ("ood", "globulus_5x4")):
                z = np.load(OUT / "cache" / f"pred_{m}_s{seed}_{sp}.npz")
                pr = z["logits"].argmax(1)
                d = D[(D.model == m) & (D.seed == seed) & (D.variant == v)]
                if not len(d):
                    continue
                lab = z["labels"]
                if v == "as_640x480":
                    k = lab != 1
                    base.append(
                        dict(
                            model=m,
                            seed=seed,
                            test="non-cladocalyx test images re-rendered as 640x480",
                            pct_pred_cladocalyx_original=round((pr[k] == 1).mean() * 100, 1),
                            pct_pred_cladocalyx_variant=round((d.pred.values[k] == 1).mean() * 100, 1),
                            acc_original=round((pr[k] == lab[k]).mean() * 100, 1),
                            acc_variant=round((d.pred.values[k] == lab[k]).mean() * 100, 1),
                        )
                    )
                else:
                    base.append(
                        dict(
                            model=m,
                            seed=seed,
                            test="E. globulus cropped to 5:4 and upsampled to 1280x1024",
                            pct_pred_cladocalyx_original=round((pr == 1).mean() * 100, 1),
                            pct_pred_cladocalyx_variant=round((d.pred.values == 1).mean() * 100, 1),
                        )
                    )
    B = pd.DataFrame(base)
    B.to_csv(OUT / "outputs/tables/resolution_control.csv", index=False)
    print(B.to_string(index=False))
    t = D[D.variant == "as_640x480"].copy()
    t["true"] = t.label.map(lambda l: short[l])
    bc = t.groupby(["model", "true"]).apply(lambda g: round((g.pred == 1).mean() * 100, 1)).unstack(0)
    bc.to_csv(OUT / "outputs/tables/resolution_control_by_class.csv")
    print("\n% predicted E. cladocalyx after re-rendering as 640x480 (pooled seeds):\n", bc)
print("PENDING" if pending else "ALL DONE")
