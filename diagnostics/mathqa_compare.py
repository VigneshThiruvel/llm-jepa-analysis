"""Arm table for the MathQA runs (diagnostics/run_mathqa.sh): every metric per arm and split,
plus a paired comparison of each JEPA arm vs the same-seed base on per-example exec match
(discordant counts b/c and an exact two-sided McNemar binomial p).

  python3 diagnostics/mathqa_compare.py --root diag_runs/mathqa
"""

import argparse
import glob
import json
import math
import os


def mcnemar_p(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * p)


def load(cell, split):
    d = f"{cell}/eval_{split}"
    if not os.path.exists(f"{d}/metrics.json"):
        return None, None
    m = json.load(open(f"{d}/metrics.json"))
    ex = {r["idx"]: r["outcome"] in ("exact", "exec_correct") for r in map(json.loads, open(f"{d}/exec.jsonl"))}
    return m, ex


def final_losses(cell):
    try:
        h = json.load(open(f"{cell}/trainer_state.json"))["log_history"]
    except (OSError, KeyError):
        return {}
    out = {}
    for key in ("lm_loss", "jepa_loss", "jepa_pos", "jepa_gap", "jepa_r1", "loss"):
        v = [x[key] for x in h if key in x]
        if v:
            out[key] = v[-1]
    return out


T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447}  # two-sided 95% t quantiles


def across_seeds(bases, deltas):
    """Paired over seeds: per-arm d_exec per seed, mean, paired t, 95% CI, vs the base seed spread."""
    if len(bases) < 2:
        return
    bx = [m["exec_acc"] for m, _ in bases.values()]
    per_base = ", ".join("%s:%.4f" % (s, m["exec_acc"]) for s, (m, _) in sorted(bases.items()))
    print(f"  across seeds: base exec {per_base}  spread (max-min) {max(bx) - min(bx):.4f}")
    for arm, d in sorted(deltas.items()):
        v = [d[s] for s in sorted(d)]
        n = len(v)
        mean = sum(v) / n
        per = " / ".join(f"{s}:{d[s]:+.4f}" for s in sorted(d))
        if n < 2:
            print(f"  {arm:10s} n=1 d_exec {per}")
            continue
        sd = math.sqrt(sum((x - mean) ** 2 for x in v) / (n - 1))
        se = sd / math.sqrt(n)
        t = mean / se if se > 0 else float("inf")
        hw = T975.get(n - 1, 1.96) * se
        print(f"  {arm:10s} n={n} d_exec {per}  mean {mean:+.4f}  paired t={t:.2f} (df {n - 1})  "
              f"95% CI [{mean - hw:+.4f}, {mean + hw:+.4f}]  sign {sum(x > 0 for x in v)}+/{sum(x < 0 for x in v)}-")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", default="diag_runs/mathqa")
    a = p.parse_args()
    cells = sorted(glob.glob(f"{a.root}/*/*_*_*"))
    for split in ("test", "challenge"):
        print(f"\n=== {split} ===")
        print(f"{'arm/cell':24s} {'n':>5s} {'exec':>7s} {'exact':>7s} {'prefix':>7s} {'cap':>6s} "
              f"{'run_err':>7s} {'tfNLL':>7s} {'short':>6s} {'mid':>6s} {'long':>6s}  final losses")
        res = {}
        for c in cells:
            m, ex = load(c, split)
            name = "/".join(c.split("/")[-2:])
            if m is None:
                print(f"{name:24s} (no metrics)")
                continue
            res[name] = (m, ex)
            o, t = m["outcomes"], m["exec_acc_by_gold_length"]
            run_err = (o["run_error"] + o["no_answer"] + o["timeout"]) / m["n"]
            print(f"{name:24s} {m['n']:5d} {m['exec_acc']:7.4f} {m['exact_acc']:7.4f} {m['prefix_acc']:7.4f} "
                  f"{m['cap_rate']:6.3f} {run_err:7.4f} {m['gen_tf_gold_nll_mean']:7.4f} "
                  f"{t['short']['exec_acc']:6.3f} {t['mid']['exec_acc']:6.3f} {t['long']['exec_acc']:6.3f}  "
                  f"{ {k: round(v, 4) for k, v in final_losses(c).items()} }")
        bases = {k.split("/")[1].rsplit("_", 1)[1]: v for k, v in res.items() if k.startswith("base/")}
        deltas = {}  # arm -> {seed: d_exec}
        for name, (m, ex) in res.items():
            if name.startswith("base/"):
                continue
            seed = name.split("/")[1].rsplit("_", 1)[1]
            if seed not in bases:
                continue
            bm, bex = bases[seed]
            b = sum(1 for i in ex if bex[i] and not ex[i])   # base right, jepa wrong
            c_ = sum(1 for i in ex if ex[i] and not bex[i])  # jepa right, base wrong
            print(f"  {name} vs base: d_exec {m['exec_acc'] - bm['exec_acc']:+.4f}  "
                  f"d_exact {m['exact_acc'] - bm['exact_acc']:+.4f}  base-only {b}  jepa-only {c_}  "
                  f"McNemar p={mcnemar_p(b, c_):.3g}")
            deltas.setdefault(name.split("/")[0], {})[seed] = m["exec_acc"] - bm["exec_acc"]
        across_seeds(bases, deltas)
    print("\nper-cell details: <cell>/eval_<split>/{metrics.json,exec.jsonl,examples.md,generations.jsonl}, "
          "<cell>/results_<split>.txt, <cell>/embed.{last,mean}.jsonl")


if __name__ == "__main__":
    main()
