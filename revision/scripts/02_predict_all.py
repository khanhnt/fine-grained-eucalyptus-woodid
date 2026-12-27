"""Run each checkpoint once per split and save logits and penultimate-layer embeddings.
Output: cache/pred_{model}_s{seed}_{split}.npz (can be interrupted and resumed)
Usage: python 02_predict_all.py --models convnext_tiny --seeds 3407 --splits test val ood"""

import argparse, time, numpy as np, torch
from common import MODELS, OUT, IMG_CACHE, list_split, load_batch, load_model

ap = argparse.ArgumentParser()
ap.add_argument("--models", nargs="+", default=list(MODELS))
ap.add_argument("--seeds", nargs="+", type=int, default=[42, 2025, 3407])
ap.add_argument("--splits", nargs="+", default=["test", "val", "ood"])
ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--budget", type=float, default=1e9)
a = ap.parse_args()
torch.set_num_threads(4)
t0 = time.time()
(OUT / "cache").mkdir(exist_ok=True)
pending = 0
for mk in a.models:
    size = MODELS[mk][1]
    for seed in a.seeds:
        todo = [s for s in a.splits if not (OUT / "cache" / f"pred_{mk}_s{seed}_{s}.npz").exists()]
        if not todo:
            continue
        if time.time() - t0 > a.budget:
            pending += len(todo)
            continue
        model, head, meta = load_model(mk, seed)
        feats = {}
        h = head.register_forward_hook(lambda mod, inp, out: feats.__setitem__("x", inp[0].detach()))
        for split in todo:
            final = OUT / "cache" / f"pred_{mk}_s{seed}_{split}.npz"
            part = IMG_CACHE / f"part_{mk}_s{seed}_{split}.npz"  # partial results
            items = list_split(split)
            L, E, start = [], [], 0
            if part.exists():
                z = np.load(part)
                L, E, start = [z["logits"]], [z["emb"]], int(z["n"])
            i = start
            with torch.no_grad():
                while i < len(items):
                    if time.time() - t0 > a.budget:
                        break
                    paths = [p for p, _ in items[i : i + a.bs]]
                    logits = model(load_batch(paths, size)).numpy()
                    L.append(logits)
                    E.append(feats["x"].numpy())
                    i += len(paths)
            if not L:  # time budget used up
                pending += 1
                break
            logits, emb = np.concatenate(L), np.concatenate(E)
            if i < len(items):
                np.savez(part, logits=logits, emb=emb, n=i)
                pending += 1
                print(f"{mk} s{seed} {split}: {i}/{len(items)} (partial)")
                break
            np.savez(
                final,
                logits=logits,
                emb=emb.astype(np.float32),
                labels=np.array([l for _, l in items]),
                paths=np.array([str(p) for p, _ in items]),
                meta=str(meta),
            )
            part.unlink(missing_ok=True)
            print(f"{mk} s{seed} {split}: done {len(items)} imgs  ({time.time()-t0:.0f}s)")
        h.remove()
        del model
print("PENDING" if pending else "ALL DONE")
