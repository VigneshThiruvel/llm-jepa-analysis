"""Block G feasibility step 1 (LOGBOOK 2026-11-30): Llama-template token lengths for KQA Pro.
full = system+user+assistant chat (what the LM loss sees); packed_code / packed_view = Text branch
(user + k predictor markers) + Code branch (assistant = program / = subgraph view), each through the
chat template with the date pinned and add_special_tokens=True, as finetune.py packs them.

  python3 diagnostics/kqapro_lengths.py --k=1 --max_length=1024
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jepa_probe as jp  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402


def stats(name, xs, cap):
    xs = sorted(xs)
    n = len(xs)
    print(f"{name:12s} n={n} mean {sum(xs) / n:6.1f} p50 {xs[n // 2]:4d} p99 {xs[int(n * .99)]:4d} "
          f"max {xs[-1]:4d}  >{cap}: {sum(x > cap for x in xs)}  >512: {sum(x > 512 for x in xs)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--k", type=int, default=1)
    p.add_argument("--max_length", type=int, default=1024)
    a = p.parse_args()
    tok = AutoTokenizer.from_pretrained(jp.MODEL)
    for split in ("train", "test"):
        rows = jp.load_rows(f"datasets/kqapro_{split}.jsonl")
        full = [len(tok(tok.apply_chat_template(r["messages"], tokenize=False, date_string=jp.DATE),
                        add_special_tokens=True)["input_ids"]) for r in rows]
        text = [len(jp.branch_ids(tok, r["messages"], a.k, "text")) for r in rows]
        code = [len(jp.branch_ids(tok, r["messages"], a.k, "code")) for r in rows]
        print(f"=== {split} ===")
        stats("full", full, a.max_length)
        stats("text", text, a.max_length)
        stats("code", code, a.max_length)
        stats("packed_code", [t + c for t, c in zip(text, code)], a.max_length)
        if split == "train":
            views = [json.loads(l)["view"] for l in open("datasets/kqapro_train_view.jsonl")]
            vmsgs = [r["messages"][:2] + [{"role": "assistant", "content": v}] for r, v in zip(rows, views)]
            vlen = [len(jp.branch_ids(tok, m, a.k, "code")) for m in vmsgs]
            stats("view", vlen, a.max_length)
            stats("packed_view", [t + v for t, v in zip(text, vlen)], a.max_length)


if __name__ == "__main__":
    main()
