"""Block A report: per dataset x pool x model, seed means (min-max) of ridge R^2, retrieval after
the map, raw retrieval and CKA vs base at selected layers. Reads <root>/redundancy.*.jsonl.

  python3 diagnostics/redundancy_report.py --root diag_runs/jepa_null/blockA
"""
import argparse
import glob
import json
from collections import defaultdict

LAYERS = (4, 8, 12, 14, 16)
COLS = ("r2_0.001", "r2_0.1", "r1map_0.001", "r1map_0.1", "r1_raw", "cka_t", "cka_c")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="diag_runs/jepa_null/blockA")
    a = p.parse_args()
    acc = defaultdict(list)
    for f in sorted(glob.glob(f"{a.root}/redundancy.*.jsonl")):
        for r in map(json.loads, open(f)):
            if r["layer"] in LAYERS:
                acc[(r["dataset"], r["pool"], r["model"], r["layer"])].append(r)
    for ds in sorted({k[0] for k in acc}):
        for pool in sorted({k[1] for k in acc if k[0] == ds}):
            print(f"\n=== {ds} / pool={pool}  (mean over seeds; [min,max] for r2_0.1) ===")
            print(f"{'model':11s} {'L':>3s} {'n':>2s} " + " ".join(f"{c:>11s}" for c in COLS) + "   r2_0.1 range")
            for model in ("pretrained", "base", "nce1"):
                for L in LAYERS:
                    rs = acc.get((ds, pool, model, L))
                    if not rs:
                        continue
                    m = {c: sum(r.get(c, float("nan")) for r in rs) / len(rs) for c in COLS}
                    v = [r["r2_0.1"] for r in rs]
                    print(f"{model:11s} {L:3d} {len(rs):2d} " + " ".join(f"{m[c]:11.4f}" for c in COLS)
                          + f"   [{min(v):.3f},{max(v):.3f}]")
    print("\nRule (LOGBOOK 2026-11-30): base r2 >= 0.5 and r1map >= 0.5 at L12-16 => code info already linearly"
          " present in the text state (JEPA redundant; explains no gain, not harm).")


if __name__ == "__main__":
    main()
