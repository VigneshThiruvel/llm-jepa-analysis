"""Block F (LOGBOOK 2026-11-30): nested per-seed training subsets.
For each seed, one permutation of the train file (random.Random(seed)); the first n rows of it form each
subset, so the smaller subset of a seed is contained in the larger one. Writes
datasets/subsets/<ds>_train_f<pct>_s<seed>.jsonl.

  python3 diagnostics/make_subsets.py --ds=turk --sizes=400,2000 --seeds=82,23,37,84,4
"""
import argparse
import os
import random


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ds", default="turk")
    p.add_argument("--sizes", default="400,2000")
    p.add_argument("--seeds", default="82,23,37,84,4")
    a = p.parse_args()
    rows = open(f"datasets/{a.ds}_train.jsonl").read().splitlines()
    os.makedirs("datasets/subsets", exist_ok=True)
    for s in map(int, a.seeds.split(",")):
        perm = list(range(len(rows)))
        random.Random(s).shuffle(perm)
        for n in map(int, a.sizes.split(",")):
            pct = round(100 * n / len(rows))
            path = f"datasets/subsets/{a.ds}_train_f{pct:02d}_s{s}.jsonl"
            with open(path, "w") as f:
                f.writelines(rows[i] + "\n" for i in sorted(perm[:n]))
            print(path, n)


if __name__ == "__main__":
    main()
