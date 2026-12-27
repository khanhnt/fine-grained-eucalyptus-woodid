#!/usr/bin/env python3
"""Additional training runs of the revision, with the recipe of train_benchmark.py.

Variants
  A        Split A
  A_clean  Split A without one image of each of the 15 near-duplicate pairs (same test set)
  B_noLS   Split B without label smoothing (ConvNeXt-Tiny)

Stages: core  = A and A_clean, four models, three seeds (24 runs)
        nols  = B_noLS, three seeds (3 runs)
Finished runs are skipped, so the command can be repeated after an interruption.

Usage: python run_additional_training.py --images ../../data --ood /path/to/Eucalyptus_globulus_external
"""

import argparse, importlib.util, json, os, shutil, sys, unicodedata
from pathlib import Path
import numpy as np, pandas as pd

SEEDS = (42, 2025, 3407)
MODELS = ("convnext_tiny", "resnet50", "efficientnet_b4", "vit_b16")
BATCH = dict(convnext_tiny=64, resnet50=64, efficientnet_b4=64, vit_b16=24)  # as in the paper
NFC = lambda s: unicodedata.normalize("NFC", s)


def load_images(root):
    """all images of the ImageFolder tree root/{train,val,test}/class, keyed by (class, file name)"""
    out = {}
    for sp in ("train", "val", "test"):
        for p in sorted((root / sp).rglob("*")):
            if p.suffix.lower() in (".png", ".jpg", ".jpeg"):
                k = (p.parent.name, NFC(p.name))
                assert k not in out, f"duplicate {k}"
                out[k] = (p, sp)
    return out


def make_splits(images, split_a_csv, pairs_csv):
    a = pd.read_csv(split_a_csv)
    A = {
        (c.replace(" ", "_"), NFC(os.path.basename(p))): s
        for c, p, s in zip(a.class_name, a.relative_path, a.split)
    }
    assert set(A) == set(images), f"Split A and image folder differ: {len(set(A) ^ set(images))} files"
    drop = set()
    for r in pd.read_csv(pairs_csv).itertuples():
        k = [(r.cls, NFC(r.a)), (r.cls, NFC(r.b))]
        s = [A[x] for x in k]
        assert s[0] != s[1], k
        drop.add(k[s.index("train")] if "train" in s else k[s.index("val")])  # never the test image
    clean = {k: v for k, v in A.items() if k not in drop}
    B = {k: v[1] for k, v in images.items()}
    return dict(A=A, A_clean=clean, B_noLS=B), drop


def prepare(images, split, out, size):
    """write losslessly pre-resized images; identical pixels to Resize((s, s)) on the fly"""
    from PIL import Image
    from torchvision import transforms

    done = out / "DONE"
    if done.exists():
        return
    cache, rs = out.parent / f"resized_{size}", transforms.Resize((size, size))
    for (c, n), sp in split.items():
        src, stem = images[(c, n)][0], cache / c / (n + ".png")
        if not stem.exists():
            stem.parent.mkdir(parents=True, exist_ok=True)
            with Image.open(src) as im:
                tmp = stem.with_suffix(".tmp")
                rs(im.convert("RGB")).save(tmp, "PNG", compress_level=1)
                tmp.rename(stem)
        d = out / sp / c
        d.mkdir(parents=True, exist_ok=True)
        if not (d / stem.name).exists():
            (d / stem.name).symlink_to(stem.resolve())
    done.write_text(str(len(split)))


def import_trainer(path):
    spec = importlib.util.spec_from_file_location("train_benchmark", path)
    tb = importlib.util.module_from_spec(spec)
    sys.modules["train_benchmark"] = tb
    spec.loader.exec_module(tb)
    return tb


def one_run(tb, variant, model_key, seed, data, rd, ood, epochs, device):
    import torch

    done = rd / f"{variant}_{model_key}_s{seed}.npz"
    if done.exists():
        print("skip", done.name, flush=True)
        return
    cfg = tb.MODEL_CONFIGS[model_key]
    tb.DATA_DIR, tb.RESULTS_DIR, tb.LOG_DIR, tb.CKPT_DIR = (
        data,
        rd / "raw" / variant,
        rd / "logs" / variant,
        rd / "ckpt" / variant,
    )
    tb.CURRENT_SEED = seed
    tb.ensure_dirs()
    tb.set_seed(seed)
    CE, save = torch.nn.CrossEntropyLoss, tb.save_checkpoint
    if variant.endswith("noLS"):
        tb.nn.CrossEntropyLoss = lambda **kw: CE(label_smoothing=0.0)
    tb.save_checkpoint = lambda p, *a, **k: (
        None if "_epoch" in p.name else save(p, *a, **k)
    )  # keep only the best one
    try:
        row = tb.train_model_once(cfg, epochs, BATCH[model_key], False, device)
    finally:
        tb.nn.CrossEntropyLoss, tb.save_checkpoint = CE, save
    # logits of the best checkpoint, FP32
    ck = tb.checkpoint_path(cfg, "best")
    state = torch.load(ck, map_location="cpu", weights_only=False)
    _, tf = tb.build_transforms(cfg.image_size)
    classes = sorted(d.name for d in (data / "train").iterdir())
    m = tb.build_model(cfg, len(classes))
    m.load_state_dict(state["model_state"])
    m.to(device).eval()
    out = dict(classes=np.array(classes), best_epoch=state["epoch"], best_val_f1=state["best_f1"])
    from PIL import Image

    def logits(files):
        z = []
        with torch.no_grad():
            for i in range(0, len(files), 32):
                x = torch.stack([tf(Image.open(f).convert("RGB")) for f in files[i : i + 32]])
                z.append(m(x.to(device)).float().cpu().numpy())
        return np.concatenate(z)

    for sp in ("val", "test"):
        f = [(p, i) for i, c in enumerate(classes) for p in sorted((data / sp / c).glob("*"))]
        out[f"{sp}_logits"], out[f"{sp}_y"], out[f"{sp}_files"] = (
            logits([p for p, _ in f]),
            np.array([i for _, i in f]),
            np.array([p.name for p, _ in f]),
        )
    if ood:
        f = sorted(p for p in ood.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
        out["ood_logits"], out["ood_files"] = logits(f), np.array([p.name for p in f])
    torch.save({k: state[k] for k in ("epoch", "best_f1", "model_state")}, ck)  # drop optimizer state
    tmp = rd / (done.stem + ".part.npz")
    np.savez_compressed(tmp, **out)
    tmp.rename(done)
    print("DONE", variant, model_key, seed, "test F1 %.4f" % row["Test F1"], flush=True)
    del m
    tb.clear_cuda()


def summarize(rd):
    from sklearn.metrics import accuracy_score, f1_score

    rows, P = [], {}
    for f in sorted(rd.glob("*_s*.npz")):
        if ".part" in f.name:
            continue
        z = np.load(f)
        v, s = f.stem.rsplit("_s", 1)
        var = next(x for x in ("A_clean", "B_noLS", "A") if v.startswith(x + "_"))
        m = v[len(var) + 1 :]
        y, q = z["test_y"], z["test_logits"].argmax(1)
        P[var, m, int(s)] = dict(zip(zip(y.tolist(), z["test_files"].tolist()), (q == y).tolist()))
        rows.append(
            dict(
                variant=var,
                model=m,
                seed=int(s),
                n_test=len(y),
                errors=int((q != y).sum()),
                acc=accuracy_score(y, q) * 100,
                f1=f1_score(y, q, average="macro") * 100,
                best_epoch=int(z["best_epoch"]),
            )
        )
    if not rows:
        print("no finished runs")
        return
    R = pd.DataFrame(rows)
    R.round(3).to_csv(rd / "summary_runs.csv", index=False)
    S = R.groupby(["variant", "model"]).f1.agg(["count", "mean", "std"]).round(2)
    S.to_csv(rd / "summary_mean_sd.csv")
    print(S)
    d = []
    for (var, m, s), a in P.items():
        b = P.get(("A_clean", m, s))
        if var == "A" and b:
            assert set(a) == set(b)
            d.append(
                dict(
                    model=m,
                    seed=s,
                    only_A_correct=sum(a[k] and not b[k] for k in a),
                    only_A_clean_correct=sum(b[k] and not a[k] for k in a),
                )
            )
    if d:
        D = pd.DataFrame(d)
        D.to_csv(rd / "paired_A_vs_A_clean.csv", index=False)
        print(D.to_string(index=False))


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--trainer", type=Path, default=here.parents[1] / "train_benchmark.py")
    ap.add_argument("--images", type=Path, required=True, help="Split B folder with train/ val/ test/")
    ap.add_argument("--ood", type=Path, help="folder with the 607 E. globulus images")
    ap.add_argument("--work", type=Path, default=here / "work")
    ap.add_argument("--stage", choices=("core", "nols", "all", "summary"), default="all")
    ap.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    ap.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    ap.add_argument("--results", default="results", help="results folder below --work")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--check", action="store_true", help="check the inputs and print the plan, no training")
    a = ap.parse_args()
    a.work = a.work.resolve()
    rd = a.work / a.results
    rd.mkdir(parents=True, exist_ok=True)
    if a.stage == "summary":
        return summarize(rd)
    images = load_images(a.images.resolve())
    splits, drop = make_splits(
        images,
        here.parents[1] / "manifests/split_A_reference.csv",
        here.parent / "outputs/tables/splitA_pairs_le10.csv",
    )
    for v, s in splits.items():
        print(v, {k: sum(x == k for x in s.values()) for k in ("train", "val", "test")})
    print("removed from Split A:", len(drop))
    plan = []
    if a.stage in ("core", "all"):
        plan += [(v, m, s) for m in a.models for s in a.seeds for v in ("A", "A_clean")]
    if a.stage in ("nols", "all") and "convnext_tiny" in a.models:
        plan += [("B_noLS", "convnext_tiny", s) for s in a.seeds]
    print(len(plan), "runs")
    if a.check:
        return
    tb = import_trainer(a.trainer)
    device = tb.print_gpu_info()
    shm = shutil.disk_usage("/dev/shm").total / 1e9 if os.path.exists("/dev/shm") else 0
    tb.NUM_WORKERS = min(8, os.cpu_count() or 1) if shm >= 2 else 0  # loader workers need shared memory
    print(f"/dev/shm {shm:.1f} GB, loader workers {tb.NUM_WORKERS}")
    import torch, torchvision, timm, platform

    env = dict(
        python=platform.python_version(),
        os=platform.platform(),
        cpu_count=os.cpu_count(),
        torch=torch.__version__,
        torchvision=torchvision.__version__,
        timm=timm.__version__,
        cuda=torch.version.cuda,
        cudnn=torch.backends.cudnn.version(),
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    )
    (rd / "environment.json").write_text(json.dumps(env, indent=1))
    print(env)
    for v, m, s in plan:
        size = tb.MODEL_CONFIGS[m].image_size
        data = a.work / f"{v}_{size}"
        prepare(images, splits[v], data, size)
        one_run(tb, v, m, s, data, rd, a.ood.resolve() if a.ood else None, a.epochs, device)
    summarize(rd)


if __name__ == "__main__":
    main()
