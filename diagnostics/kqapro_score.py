"""Execution accuracy for KQA Pro (Block G, LOGBOOK 2026-11-30), scored from eval_generations output.

Each generated response is parsed back into a KoPL program (make_kqapro.parse_program), executed
with the KoPL engine over kb.json, and its answer compared with the gold answer by KQA Pro's
whether_equal (float truncation, date/year equality). Writes next to generations.jsonl the same
files and fields as mathqa_score.py, so diagnostics/mathqa_compare.py builds the arm table:

  metrics.json   eval_generations summary (gen_*) + exec_acc, exec_acc_official, outcome buckets,
                 gold-program ceiling, exec acc by gold-length tercile and by question type
  exec.jsonl     per example: idx, outcome, qtype, pred answer, gold answer
  examples.md    a few examples per outcome bucket

Outcomes (exclusive, in order): exact (program string == gold), exec_correct, wrong_value,
run_error (unparsable / engine error), no_answer (empty response). exec_acc counts exact +
exec_correct. exec_acc_official also applies the BART-KoPL baseline's convention that a failed
execution answers "no" (it inflates Verify questions; reported for comparison with the literature only).

  python3 diagnostics/kqapro_score.py --eval_dir <cell>/eval_test --meta datasets/kqapro_test_meta.jsonl
"""

import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from make_kqapro import TraceEngine, normalize_answer, parse_program, pin_hashseed, whether_equal  # noqa: E402

BUCKETS = ["exact", "exec_correct", "wrong_value", "run_error", "no_answer"]


def load_engine(raw):
    kb = json.load(open(f"{raw}/kb.json"))
    for c in kb["concepts"].values():
        if "subclassOf" not in c:
            c["subclassOf"] = c.pop("instanceOf", [])
    for e in kb["entities"].values():
        for r in e["relations"]:
            if "relation" not in r:
                r["relation"] = r.pop("predicate")
    return TraceEngine(kb)


def execute(engine, text):
    if not text.strip():
        return None, "empty"
    try:
        funcs, inputs = parse_program(text)
        ans, _ = engine.trace(funcs, inputs)
    except Exception as e:  # noqa: BLE001
        return None, f"{type(e).__name__}"
    pred = normalize_answer(ans)
    return pred, None if pred is not None else "engine_error"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--eval_dir", required=True)
    p.add_argument("--meta", required=True)
    p.add_argument("--input_file", default=None)
    p.add_argument("--raw", default="datasets/kqapro_raw")
    p.add_argument("--n_examples", type=int, default=5)
    a = p.parse_args()
    pin_hashseed()
    meta = [json.loads(line) for line in open(a.meta)]
    rows = [json.loads(line) for line in open(f"{a.eval_dir}/generations.jsonl")]
    summary = json.load(open(f"{a.eval_dir}/summary.json"))
    assert len(rows) == len(meta), (len(rows), len(meta))
    prompts = ([json.loads(line)["messages"][1]["content"] for line in open(a.input_file)]
               if a.input_file else [""] * len(rows))
    engine = load_engine(a.raw)

    ex, outcomes, errors = [], [], collections.Counter()
    official = 0
    for r in rows:
        m = meta[r["idx"]]
        pred, err = execute(engine, r["response"])
        good = pred is not None and whether_equal(m["answer"], pred)
        official += good or (pred is None and whether_equal(m["answer"], "no"))
        if not r["response"].strip():
            o = "no_answer"
        elif r["response"].strip() == r["gold"].strip():
            o = "exact"
        elif good:
            o = "exec_correct"
        elif pred is None:
            o = "run_error"
            errors[err] += 1
        else:
            o = "wrong_value"
        outcomes.append(o)
        ex.append({"idx": r["idx"], "outcome": o, "qtype": m["qtype"], "stop": r["stop"],
                   "gold_answer": m["answer"], "pred": pred, "error": err})

    n = len(rows)
    cnt = collections.Counter(outcomes)
    correct = [o in ("exact", "exec_correct") for o in outcomes]
    ng = sorted(range(n), key=lambda i: rows[i]["n_gold_tokens"])
    terciles = {}
    for t, sl in zip(["short", "mid", "long"], [ng[: n // 3], ng[n // 3: 2 * n // 3], ng[2 * n // 3:]]):
        terciles[t] = {"n": len(sl), "gold_tokens_range": [rows[sl[0]]["n_gold_tokens"], rows[sl[-1]]["n_gold_tokens"]],
                       "exec_acc": sum(correct[i] for i in sl) / len(sl)}
    by_q = collections.defaultdict(list)
    for e, c in zip(ex, correct):
        by_q[e["qtype"]].append(c)
    out = {
        "exec_acc": sum(correct) / n,
        "exec_acc_official": official / n,
        "exact_acc": summary["accuracy"],
        "prefix_acc": summary["accuracy_prefix"],
        "n": n,
        "outcomes": {**{k: cnt[k] for k in BUCKETS}, "timeout": 0},
        "error_types": dict(errors.most_common()),
        "cap_rate": summary["frac_cap"],
        "cap_outcomes": dict(collections.Counter(o for o, r in zip(outcomes, rows) if r["stop"] == "cap")),
        "gold_program_ceiling": sum(m["gold_exec_ok"] for m in meta) / n,
        "exec_acc_by_gold_length": terciles,
        "exec_acc_by_qtype": {q: {"n": len(v), "exec_acc": sum(v) / len(v)} for q, v in sorted(by_q.items())},
        **{f"gen_{k}": v for k, v in summary.items() if k not in ("accuracy", "accuracy_prefix")},
    }
    json.dump(out, open(f"{a.eval_dir}/metrics.json", "w"), indent=1)
    with open(f"{a.eval_dir}/exec.jsonl", "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in ex)
    with open(f"{a.eval_dir}/examples.md", "w") as f:
        for b in BUCKETS:
            idx = [i for i, o in enumerate(outcomes) if o == b][: a.n_examples]
            f.write(f"\n## {b} ({cnt[b]})\n")
            for i in idx:
                r = rows[i]
                f.write(f"\n- idx {r['idx']} [{ex[i]['qtype']}] Q: {prompts[r['idx']] if prompts[0] else ''}\n"
                        f"  gold: `{r['gold']}` -> {ex[i]['gold_answer']}\n"
                        f"  resp: `{r['response']}` -> {ex[i]['pred']} ({ex[i]['error']})\n")

    print(f"Execution Accuracy: {summary['model_name']}, {out['exec_acc']}")
    print(f"exact {out['exact_acc']:.4f} | prefix {out['prefix_acc']:.4f} | exec {out['exec_acc']:.4f} | "
          f"official {out['exec_acc_official']:.4f} | gold ceiling {out['gold_program_ceiling']:.4f} | "
          f"cap {out['cap_rate']:.4f}")
    print(f"outcomes {out['outcomes']}  errors {out['error_types']}")
    print("by qtype: " + " | ".join(f"{q} {v['exec_acc']:.3f}" for q, v in out["exec_acc_by_qtype"].items()))


if __name__ == "__main__":
    main()
