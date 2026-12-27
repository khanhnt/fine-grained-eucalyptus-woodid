"""Test errors by image series, and whether the same class has images of that series in training.
Output: outputs/tables/test_errors_by_exposure.csv"""

import numpy as np, pandas as pd, os, re
from common import CLASSES, MODELS, NFC, OUT, list_split, load_split_a

T = OUT / "outputs/tables"
isd = lambda n: bool(re.match(r"^A\d{3} - ", n))
num = lambda n: bool(re.fullmatch(r"\d{5,}\.png", n))
al = [(NFC(p.name), l, s) for s in ("train", "val", "test") for p, l in list_split(s)]
D = pd.DataFrame(al, columns=["fn", "y", "split"])
D["cls"] = [CLASSES[l] for l in D.y]
D["kind"] = np.where(D.fn.map(isd), "dated", np.where(D.fn.map(num), "numeric", "folder"))
D["date"] = D.fn.str.extract(r"- (\d{8})_")[0]
D["hour"] = pd.to_numeric(D.fn.str.extract(r"_(\d{2})\d{4}")[0])
D["folder"] = (
    D.fn.str.replace(r"[ .]*\(\d+\)\.png$", "", regex=True)
    .str.replace(r"\.png$", "", regex=True)
    .str.rstrip(". ")
)
print(
    D.pivot_table(
        index="cls", columns=["kind", "split"], values="fn", aggfunc="count", fill_value=0
    ).to_string()
)
f = D[D.kind == "folder"]
print(f.groupby("cls").folder.nunique())
for c, g in f.groupby("cls"):
    print(c, sorted(g.folder.unique())[:14])
d = D[D.kind == "dated"]
print(
    d.groupby(["cls", "date"]).agg(
        n=("fn", "count"),
        h0=("hour", "min"),
        h1=("hour", "max"),
        tr=("split", lambda s: (s == "train").sum()),
        te=("split", lambda s: (s == "test").sum()),
    )
)
tr = d[d.split == "train"]
seen = {c: set(g.date) for c, g in tr.groupby("cls")}
seenc = set(tr.cls)
rows = []
for m in MODELS:
    for s in (42, 2025, 3407):
        z = np.load(OUT / f"cache/pred_{m}_s{s}_test.npz")
        q = z["logits"].argmax(1)
        for p, y, k in zip(z["paths"], z["labels"], q):
            n = NFC(os.path.basename(str(p)))
            c = CLASSES[y]
            kd = "dated" if isd(n) else "folder"
            dt = (re.search(r"- (\d{8})_", n) or [None, None])[1]
            rows.append(
                (
                    m,
                    s,
                    c,
                    (
                        "folder"
                        if kd == "folder"
                        else (
                            "dated, same class+date in train"
                            if dt in seen.get(c, ())
                            else "dated, not in train"
                        )
                    ),
                    int(k != y),
                )
            )
R = pd.DataFrame(rows, columns=["model", "seed", "cls", "exposure", "err"])
G = R.groupby(["model", "seed", "exposure"]).err.agg(["sum", "count"]).reset_index()
G.to_csv(T / "test_errors_by_exposure.csv", index=False)
print(R.groupby(["model", "exposure"]).err.agg(["sum", "count", "mean"]).round(3))
print(R.groupby(["exposure", "cls"]).err.agg(["sum", "count", "mean"]).round(3))
print(G.pivot_table(index=["model", "seed"], columns="exposure", values="sum"))
A = load_split_a()
A["dated"] = A.fn.map(isd)
A["num"] = A.fn.map(num)
A["date"] = A.fn.str.extract(r"- (\d{8})_")[0]
print("A:", A.groupby(["split", "dated", "num"]).size())
t = A[(A.split == "train")]
k = set(zip(t.cls, t.date))
u = A[(A.split == "test") & A.dated]
print(
    "A dated test with same class+date in train",
    sum((a, b) in k for a, b in zip(u.cls, u.date)),
    len(u),
)
u = A[(A.split == "test") & A.num]
print("A numeric test", len(u), "numeric train", ((A.split == "train") & A.num).sum())
