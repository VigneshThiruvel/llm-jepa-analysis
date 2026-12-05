"""Block B (2026-11-30): finetune_jepa_obj.py with per-loss gradients — conflict logging, PCGrad,
and a per-layer mask on the JEPA gradient. Everything else (data, packing, LM loss, JEPA objective,
optimizer, schedule) is finetune_jepa_obj's / finetune.py's; neither is modified by this file.

On a "surgery" step, training_step computes, inside DDP no_sync,
    g_lm = d(gamma * lm_loss)/d theta     g_j = d(lambda_eff * jepa_loss)/d theta
with torch.autograd.grad (non-reentrant checkpointing, the transformers 5.3 default, supports it),
averages each over ranks by hand (what DDP would do), optionally edits g_j, and sets
p.grad = g_lm + g_j. Clipping and the optimizer step then run as usual.

Extra flags (popped before finetune's parser):
  --grad_log_every=N   surgery + log on every N-th optimizer step (default 10); other steps take
                       the stock training_step unless --pcgrad or --jepa_layers needs every step
  --pcgrad=0|global|layer
                       one-sided PCGrad that protects the LM: where <g_j, g_lm> < 0, remove from g_j
                       its component along g_lm (global: one projection over the whole parameter
                       vector; layer: per parameter group). Logs the removed fraction ||dg|| / ||g_j||.
  --jepa_layers=a-b    keep g_j only in decoder layers a..b (0-based); zero it in the embeddings,
                       the final norm and every other layer (Block D)
Log: <output_dir>/grad_log.jsonl (rank 0), one row per surgery-and-log step:
  step, lbd_eff, cos / |g_lm| / |g_j| per group (emb, L0..L15, norm) and global, pc_removed.
Trainer logs gain grad_cos (global) and pc_removed.

  torchrun --nproc_per_node=4 diagnostics/finetune_jepa_grad.py [finetune_jepa_obj args] --pcgrad=global
"""

import contextlib
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import finetune_jepa_obj as fjo  # noqa: E402 — pops its flags, patches finetune.RepresentationTrainer
from finetune_padfix import _pop_arg  # noqa: E402

GRAD_LOG_EVERY = int(_pop_arg("grad_log_every", "10"))
PCGRAD = _pop_arg("pcgrad", "0")
JEPA_LAYERS = _pop_arg("jepa_layers", "")
assert PCGRAD in ("0", "global", "layer"), PCGRAD
LAYER_RANGE = tuple(int(x) for x in JEPA_LAYERS.split("-")) if JEPA_LAYERS else None
EVERY_STEP = PCGRAD != "0" or LAYER_RANGE is not None

import torch  # noqa: E402
import torch.distributed as dist  # noqa: E402

finetune = fjo.finetune
_stock_training_step = finetune.RepresentationTrainer.training_step


def group_of(name):
    m = re.search(r"layers\.(\d+)\.", name)
    if m:
        return f"L{int(m.group(1))}"
    if "embed_tokens" in name or "lm_head" in name:
        return "emb"
    if name.endswith("norm.weight"):
        return "norm"
    return "other"  # jepa heads etc.


def allreduce_mean(grads):
    if not (dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1):
        return
    w = dist.get_world_size()
    works = [dist.all_reduce(g, async_op=True) for g in grads]
    for wk in works:
        wk.wait()
    for g in grads:
        g.div_(w)


def dots(gl, gj, groups):
    """Per group fp32 sums of <gl,gj>, |gl|^2, |gj|^2 -> dict group -> [dot, nl, nj]."""
    out = {}
    for a, b, g in zip(gl, gj, groups):
        a32, b32 = a.float(), b.float()
        s = out.setdefault(g, [0.0, 0.0, 0.0])
        s[0] += float((a32 * b32).sum())
        s[1] += float((a32 * a32).sum())
        s[2] += float((b32 * b32).sum())
    return out


def summarize(st):
    tot = [sum(v[i] for v in st.values()) for i in range(3)]
    row = {}
    for g, (d, nl, nj) in list(st.items()) + [("global", tot)]:
        row[g] = {"cos": d / max((nl * nj) ** 0.5, 1e-30), "g_lm": nl ** 0.5, "g_j": nj ** 0.5}
    return row, tot


def training_step(self, model, inputs, num_items_in_batch=None):
    step = self.state.global_step
    if not EVERY_STEP and step % GRAD_LOG_EVERY != 0:
        return _stock_training_step(self, model, inputs, num_items_in_batch)
    assert self.args.gradient_accumulation_steps == 1, "finetune_jepa_grad assumes grad_accum 1"
    model.train()
    inputs = self._prepare_inputs(inputs)
    sync_off = model.no_sync() if hasattr(model, "no_sync") else contextlib.nullcontext()
    unwrapped = self.accelerator.unwrap_model(model)
    named = [(n, p) for n, p in unwrapped.named_parameters() if p.requires_grad]
    params = [p for _, p in named]
    groups = [group_of(n) for n, _ in named]
    with sync_off:
        with self.compute_loss_context_manager():
            loss = self.compute_loss(model, inputs, num_items_in_batch=num_items_in_batch)
        lm, jl, lbd = self._lm_t, self._jepa_t, self._lbd_eff
        has_j = torch.is_tensor(jl) and jl.requires_grad and lbd != 0
        g_lm = torch.autograd.grad(self.gamma * lm, params, retain_graph=has_j, allow_unused=True)
        g_j = torch.autograd.grad(lbd * jl, params, allow_unused=True) if has_j else [None] * len(params)
    del inputs
    g_lm = [torch.zeros_like(p) if g is None else g for g, p in zip(g_lm, params)]
    g_j = [torch.zeros_like(p) if g is None else g for g, p in zip(g_j, params)]
    allreduce_mean(g_lm + g_j)

    st = dots(g_lm, g_j, groups)
    pc_removed = 0.0
    if PCGRAD != "0" and has_j:
        if PCGRAD == "global":
            d, nl, nj = [sum(v[i] for v in st.values()) for i in range(3)]
            if d < 0 and nl > 0:
                c = d / nl
                for a, b in zip(g_lm, g_j):
                    b.sub_(c * a)
                pc_removed = abs(d) / nl ** 0.5 / max(nj ** 0.5, 1e-30)
        else:
            removed2 = 0.0
            for a, b, g in zip(g_lm, g_j, groups):
                d, nl, _ = st[g]
                if d < 0 and nl > 0:
                    b.sub_((d / nl) * a)
            for g, (d, nl, _) in st.items():
                if d < 0 and nl > 0:
                    removed2 += d * d / nl
            nj = sum(v[2] for v in st.values())
            pc_removed = removed2 ** 0.5 / max(nj ** 0.5, 1e-30)
    if LAYER_RANGE is not None:
        lo, hi = LAYER_RANGE
        for b, g in zip(g_j, groups):
            if not (g.startswith("L") and lo <= int(g[1:]) <= hi):
                b.zero_()

    for p, a, b in zip(params, g_lm, g_j):
        g = a.add_(b)
        p.grad = g if p.grad is None else p.grad.add_(g)

    if step % GRAD_LOG_EVERY == 0:
        row, _ = summarize(st)  # pre-surgery geometry
        diag = getattr(self, "_diag", None)
        if isinstance(diag, dict):
            diag["grad_cos"] = row["global"]["cos"]
            diag["grad_ratio"] = row["global"]["g_j"] / max(row["global"]["g_lm"], 1e-30)
            diag["pc_removed"] = pc_removed
        if int(os.environ.get("RANK", "0")) == 0:
            rec = {"step": step, "lbd_eff": lbd, "pcgrad": PCGRAD, "jepa_layers": JEPA_LAYERS,
                   "pc_removed": pc_removed, "lm_loss": float(lm.detach()),
                   "jepa_loss": float(jl.detach()) if torch.is_tensor(jl) else float(jl), "groups": row}
            with open(os.path.join(self.args.output_dir, "grad_log.jsonl"), "a") as f:
                f.write(json.dumps(rec) + "\n")
    return loss.detach()


finetune.RepresentationTrainer.training_step = training_step

if __name__ == "__main__":
    if int(os.environ.get("LOCAL_RANK", "0")) == 0:
        print(f"[jepa_grad] log_every={GRAD_LOG_EVERY} pcgrad={PCGRAD} jepa_layers={JEPA_LAYERS or 'all'}",
              flush=True)
        print(f"[jepa_obj] obj={fjo.JEPA_OBJ} tau={fjo.JEPA_TAU} layer={fjo.JEPA_LAYER} pool={fjo.JEPA_POOL} "
              f"until={fjo.JEPA_UNTIL} from={fjo.JEPA_FROM} sched={fjo.JEPA_SCHED} detach={fjo.JEPA_DETACH}",
              flush=True)
    finetune.main()
