"""Decode every image once and cache the resized uint8 arrays (can be interrupted and resumed).
Usage: python build_image_cache.py --splits train val test ood --sizes 224 384"""

import argparse, sys
from common import list_split, build_image_cache

ap = argparse.ArgumentParser()
ap.add_argument("--splits", nargs="+", default=["train", "val", "test", "ood"])
ap.add_argument("--sizes", nargs="+", type=int, default=[224, 384])
ap.add_argument("--budget", type=float, default=1e9)
a = ap.parse_args()
items = [it for s in a.splits for it in list_split(s)]
done, todo = build_image_cache(items, tuple(a.sizes), a.budget)
print(f"cached {done}/{len(items)} images at sizes {a.sizes}; remaining {todo}")
sys.exit(0 if todo == 0 else 3)
