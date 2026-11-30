"""Convert the MathQA-Python parquet files into the repo's `messages` JSONL schema.

Input  (datasets/, HF export): {train,test,challenge_test}-00000-of-00001.parquet
       columns text (problem, a '# ...' comment ending in 'n0 = ... n1 = ...'),
       code (Python program that sets `answer`), dsl_code, reasoning, answer, task_id.
Output datasets/mathqa_{train,test,challenge}.jsonl
       {"messages": [system, user=text, assistant=code]}  -- same schema as synth/gsm8k,
       so finetune.py / eval_generations.py / jepa_probe.py read it unchanged.
       datasets/mathqa_{split}_meta.jsonl  {task_id, answer} per line, line-aligned,
       for diagnostics/mathqa_score.py (execution accuracy).

Text and code are copied verbatim. Train rows whose packed JEPA sequence (user view +
k_max predictors + assistant view, as build_with_additive_mask packs it) or full chat
exceeds --max_length are dropped, so no arm trains on truncated code and the
additive-mask clamp never fires. Test/challenge are kept whole (official splits).
--n_train subsamples train (fixed seed) after that filter.

  python3 diagnostics/make_mathqa.py [--n_train N] [--dry_run]
"""

import argparse
import json
import os
import random
import sys

import pyarrow.parquet as pq

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from diagnostics.mathqa_score import run_program, answers_match  # noqa: E402

SYSTEM = "Write a Python program that solves the math problem. Store the result in `answer`."
SPLITS = {"train": "train", "test": "test", "challenge": "challenge_test"}
DATE = "22 Sep 2026"  # date the phase-C runs pin; only affects the length count by 0 tokens


def lengths(tok, msgs, k):
    # tokenize=False then tok(): finetune.py's path (and tokenize=True returns a dict in tf 5.x)
    ct = lambda m: len(tok(tok.apply_chat_template(m, tokenize=False, add_generation_prompt=False,  # noqa: E731
                                                   date_string=DATE))["input_ids"])
    user = [dict(msgs[1])]
    user[0]["content"] += "".join(f"<|predictor_{i}|>" for i in range(k, 0, -1))
    full = ct(msgs)
    packed = ct(user) + ct(msgs[2:3])
    return full, packed


def q(xs):
    xs = sorted(xs)
    n = len(xs)
    return f"mean {sum(xs)/n:.0f}  p50 {xs[n//2]}  p95 {xs[int(.95*n)]}  p99 {xs[int(.99*n)]}  max {xs[-1]}"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--src", default=f"{REPO}/datasets")
    p.add_argument("--out", default=f"{REPO}/datasets")
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--k_max", type=int, default=32, help="predictor budget reserved when filtering train")
    p.add_argument("--n_train", type=int, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--no_verify", action="store_true",
                   help="skip executing gold programs (verified 2026-11-18: all 21495 reproduce `answer`)")
    a = p.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-1B-Instruct")
    tok.add_special_tokens({"additional_special_tokens": [f"<|predictor_{i}|>" for i in range(1, 33)]})

    for name, src in SPLITS.items():
        rows = pq.read_table(f"{a.src}/{src}-00000-of-00001.parquet").to_pylist()
        out, meta, dropped, fulls, packs = [], [], 0, [], []
        for r in rows:
            if not a.no_verify:
                ok, val = run_program(r["code"])
                assert ok and answers_match(val, r["answer"]), (r["task_id"], val, r["answer"])
            msgs = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": r["text"]},
                    {"role": "assistant", "content": r["code"]}]
            full, packed = lengths(tok, msgs, a.k_max)
            fulls.append(full)
            packs.append(packed)
            if name == "train" and max(full, packed) > a.max_length:
                dropped += 1
                continue
            out.append({"messages": msgs})
            meta.append({"task_id": r["task_id"], "answer": r["answer"]})
        if name == "train" and a.n_train:
            idx = sorted(random.Random(a.seed).sample(range(len(out)), a.n_train))
            out, meta = [out[i] for i in idx], [meta[i] for i in idx]
        print(f"{name:9s} src {len(rows):5d}  kept {len(out):5d}  dropped(>{a.max_length}) {dropped}")
        print(f"          full chat  {q(fulls)}")
        print(f"          packed k={a.k_max} {q(packs)}")
        if a.dry_run:
            continue
        with open(f"{a.out}/mathqa_{name}.jsonl", "w") as f:
            f.writelines(json.dumps(m) + "\n" for m in out)
        with open(f"{a.out}/mathqa_{name}_meta.jsonl", "w") as f:
            f.writelines(json.dumps(m) + "\n" for m in meta)


if __name__ == "__main__":
    main()
