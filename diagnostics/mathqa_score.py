"""Execution accuracy + full metrics for MathQA-Python, scored from eval_generations output.

eval_generations.py scores mathqa by exact string match (evaluate.eval's default branch:
the basename matches no special case) and already writes per-example rows + summary.json
(prefix match, stop reasons, teacher-forced gold NLL / token acc, EOS ranks, traces).
This adds the task's real metric -- run the generated program, compare its `answer` to
the gold answer (rel 1e-4 / abs 1e-6) -- and writes, next to generations.jsonl:

  metrics.json       eval_generations summary + exec_acc, outcome buckets, error types,
                     gold-program ceiling, exec acc by gold-length tercile
  exec.jsonl         per example: idx, outcome, value, gold answer, error
  examples.md        a few examples per outcome bucket (prompt, gold, response, value)

Outcome buckets (exclusive, in this order): exact (code string == gold), exec_correct
(different code, right answer), wrong_value, run_error, no_answer, timeout, cap (hit
max_new_tokens -- recorded alongside whichever bucket the truncated program lands in).

Execution: one forked child per program (timeout) with math/numpy/scipy imported in the
parent, so forks are cheap. The `scipy` shim restores scipy.gcd / scipy.lcm, which gold
programs call (old SciPy re-exported them; 1.x removed them). A single globals dict is
used so `import math` is visible inside lambdas/comprehensions.

  python3 diagnostics/mathqa_score.py --eval_dir <cell>/eval --meta datasets/mathqa_test_meta.jsonl
"""

import argparse
import collections
import json
import math
import multiprocessing as mp
import os
import types

import numpy as np  # noqa: F401 -- imported in the parent so forked children inherit it

try:
    import scipy
except ImportError:
    scipy = types.ModuleType("scipy")
if not hasattr(scipy, "gcd"):
    scipy.gcd = math.gcd
if not hasattr(scipy, "lcm"):
    scipy.lcm = math.lcm

BASE_GLOBALS = {"__name__": "__mathqa__", "math": math, "np": np, "numpy": np, "scipy": scipy}


def _child(code, q):
    g = dict(BASE_GLOBALS)
    try:
        exec(code, g)
        if "answer" not in g:
            q.put((False, "NoAnswer"))
            return
        q.put((True, float(g["answer"])))
    except BaseException as e:  # noqa: BLE001 -- any failure is a wrong answer
        q.put((False, f"{type(e).__name__}: {str(e)[:100]}"))


def run_program(code, timeout=5.0):
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    p = ctx.Process(target=_child, args=(code, q))
    p.start()
    p.join(timeout)
    if p.is_alive():
        p.kill()
        p.join()
        return False, "Timeout"
    try:
        return q.get(timeout=1)
    except Exception:  # noqa: BLE001
        return False, "Crashed"


def answers_match(pred, gold):
    try:
        pred = float(pred)
    except (TypeError, ValueError):
        return False
    return math.isfinite(pred) and math.isclose(pred, gold, rel_tol=1e-4, abs_tol=1e-6)


def classify(r, ok, val, gold):
    if r["match"]:
        return "exact"
    if ok:
        return "exec_correct" if answers_match(val, gold) else "wrong_value"
    if val == "Timeout":
        return "timeout"
    if val == "NoAnswer":
        return "no_answer"
    return "run_error"


def write_examples(path, rows, ex, outcomes, prompts, k):
    with open(path, "w") as f:
        f.write(f"# MathQA examples ({os.path.dirname(path)})\n\n")
        for b in ["exact", "exec_correct", "wrong_value", "run_error", "no_answer", "timeout", "cap"]:
            idxs = [i for i, o in enumerate(outcomes) if (o == b if b != "cap" else rows[i]["stop"] == "cap")]
            f.write(f"## {b}  (n={len(idxs)})\n\n")
            for i in idxs[:k]:
                r, e = rows[i], ex[i]
                f.write(f"### idx {r['idx']}  stop={r['stop']} n_gen={r['n_gen']} "
                        f"tf_gold_nll={r['tf']['gold_nll']:.4f}\n\n")
                f.write(f"problem: {prompts[i]}\n\n")
                f.write(f"gold answer {e['gold_answer']} | generated value {e['value']} | error {e['error']}\n\n")
                f.write("gold:\n```python\n" + r["gold"] + "\n```\n")
                f.write("response:\n```python\n" + r["response"] + "\n```\n\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval_dir", required=True, help="dir holding generations.jsonl + summary.json")
    p.add_argument("--meta", required=True)
    p.add_argument("--input_file", default=None, help="the jsonl evaluated (for prompts in examples.md)")
    p.add_argument("--n_examples", type=int, default=5, help="examples per bucket in examples.md")
    a = p.parse_args()
    meta = [json.loads(line) for line in open(a.meta)]
    rows = [json.loads(line) for line in open(f"{a.eval_dir}/generations.jsonl")]
    summary = json.load(open(f"{a.eval_dir}/summary.json"))
    assert len(rows) == len(meta), (len(rows), len(meta))
    prompts = ([json.loads(line)["messages"][1]["content"] for line in open(a.input_file)]
               if a.input_file else [""] * len(rows))

    ex, outcomes, errors, gold_ok = [], [], collections.Counter(), 0
    for r in rows:
        gold = meta[r["idx"]]["answer"]
        ok, val = run_program(r["response"])
        g_ok, g_val = run_program(r["gold"])
        gold_ok += g_ok and answers_match(g_val, gold)
        o = classify(r, ok, val, gold)
        outcomes.append(o)
        if not ok:
            errors[val.split(":")[0]] += 1
        ex.append({"idx": r["idx"], "outcome": o, "stop": r["stop"], "gold_answer": gold,
                   "value": val if ok else None, "error": None if ok else val})

    n = len(rows)
    cnt = collections.Counter(outcomes)
    n_exec = cnt["exact"] + cnt["exec_correct"]
    ng = sorted(range(n), key=lambda i: rows[i]["n_gold_tokens"])
    terciles = {}
    for t, sl in zip(["short", "mid", "long"], [ng[: n // 3], ng[n // 3: 2 * n // 3], ng[2 * n // 3:]]):
        terciles[t] = {"n": len(sl),
                       "gold_tokens_range": [rows[sl[0]]["n_gold_tokens"], rows[sl[-1]]["n_gold_tokens"]],
                       "exec_acc": sum(outcomes[i] in ("exact", "exec_correct") for i in sl) / len(sl)}
    cap = [o for o, r in zip(outcomes, rows) if r["stop"] == "cap"]
    m = {
        "exec_acc": n_exec / n,
        "exact_acc": summary["accuracy"],
        "prefix_acc": summary["accuracy_prefix"],
        "n": n,
        "outcomes": {k: cnt[k] for k in ["exact", "exec_correct", "wrong_value", "run_error", "no_answer", "timeout"]},
        "error_types": dict(errors.most_common()),
        "cap_rate": summary["frac_cap"],
        "cap_outcomes": dict(collections.Counter(cap)),
        "gold_program_ceiling": gold_ok / n,
        "exec_acc_by_gold_length": terciles,
        **{f"gen_{k}": v for k, v in summary.items() if k not in ("accuracy", "accuracy_prefix")},
    }
    json.dump(m, open(f"{a.eval_dir}/metrics.json", "w"), indent=1)
    with open(f"{a.eval_dir}/exec.jsonl", "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in ex)
    write_examples(f"{a.eval_dir}/examples.md", rows, ex, outcomes, prompts, a.n_examples)

    print(f"Execution Accuracy: {summary['model_name']}, {m['exec_acc']}")
    print(f"exact {m['exact_acc']:.4f} | prefix {m['prefix_acc']:.4f} | exec {m['exec_acc']:.4f} | "
          f"gold ceiling {m['gold_program_ceiling']:.4f} | cap {m['cap_rate']:.4f}")
    print(f"outcomes {m['outcomes']}  errors {m['error_types']}")
    print("by gold length: " + " | ".join(f"{t} {v['gold_tokens_range']} {v['exec_acc']:.4f}"
                                          for t, v in terciles.items()))


if __name__ == "__main__":
    main()
