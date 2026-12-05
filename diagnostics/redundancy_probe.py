"""Block A (2026-11-30): is the Code embedding already linearly predictable from the Text embedding
in the baseline? If so, a JEPA term that asks for Text -> Code prediction has nothing to teach
(this can explain a missing gain, not a drop). Read-only over Phase C checkpoints.

Per (dataset, seed) group, for each model in [pretrained Llama, Phase C base, Phase C nce1]:
  - embed Text and Code exactly as jepa_probe.py does (raw view, k=0 for every model so all are
    comparable; training date pinned; last-token or content-mean pooling; all layers),
    on the first --n_fit train rows and the first --n_eval test rows;
  - fit ridge T -> C on train (centered with train means, alpha = rel_alpha * tr(X'X) / d, as
    geometry.linear_r2) and score on test:
      r2_<a>      1 - SS_res / SS_tot over all output dims (multi-output R^2)
      r1map_<a>   top-1 retrieval of C_i among all test C by cos(T_i W, C_j), both centered
  - r1_raw: retrieval with no map (cos of centered T_i vs C_j), the Phase A/C number
  - cka_t / cka_c: linear CKA of this model's test T (resp. C) vs the Phase C base's, same layer
    (1.0 for base itself; measures how far training with/without JEPA moved each side).

  python3 diagnostics/redundancy_probe.py --dataset=turk --seed=23 --out=<jsonl>

Driver: diagnostics/run_redundancy.sh. Nothing here trains or touches sweep code.
"""

import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import jepa_probe as jp  # noqa: E402  (also puts the repo on sys.path, patches cuda gate)

PHASEC = "diag_runs/jepa_null/phaseC"
ALPHAS = (1e-3, 1e-1)


def embed(model, tok, rows, pool):
    T = jp.pooled_states(model, tok, [jp.branch_ids(tok, r["messages"], 0, "text") for r in rows], pool=pool)[0]
    C = jp.pooled_states(model, tok, [jp.branch_ids(tok, r["messages"], 0, "code") for r in rows], pool=pool)[0]
    return T, C  # [N, L+1, D] float32 cpu


def r1(P, Y):
    S = F.normalize(P, dim=-1) @ F.normalize(Y, dim=-1).T
    return float((S.argmax(1) == torch.arange(len(P), device=P.device)).float().mean())


def ridge_scores(Xtr, Ytr, Xte, Yte):
    out = {}
    xm, ym = Xtr.mean(0), Ytr.mean(0)
    Xtr, Ytr, Xte, Yte = Xtr - xm, Ytr - ym, Xte - xm, Yte - ym
    gram = Xtr.T @ Xtr
    tr = float(torch.trace(gram))
    ss_tot = float((Yte ** 2).sum())
    d = Xtr.shape[1]
    for a in ALPHAS:
        if tr <= 0 or ss_tot <= 0:
            out[f"r2_{a:g}"] = out[f"r1map_{a:g}"] = float("nan")
            continue
        W = torch.linalg.solve(gram + max(a * tr / d, 1e-10) * torch.eye(d, dtype=gram.dtype, device=gram.device),
                               Xtr.T @ Ytr)
        P = Xte @ W
        out[f"r2_{a:g}"] = 1.0 - float(((Yte - P) ** 2).sum()) / ss_tot
        out[f"r1map_{a:g}"] = r1(P, Yte)
    out["r1_raw"] = r1(Xte, Yte)
    return out


def cka(X, Y):
    X, Y = X - X.mean(0), Y - Y.mean(0)
    hsic = (X.T @ Y).pow(2).sum()
    return float(hsic / ((X.T @ X).pow(2).sum().sqrt() * (Y.T @ Y).pow(2).sum().sqrt()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--arms", default="base,nce1", help="Phase C arms; 'base' must come first")
    p.add_argument("--n_fit", type=int, default=4000)
    p.add_argument("--n_eval", type=int, default=1000)
    p.add_argument("--pools", default="last,mean")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--out", required=True)
    a = p.parse_args()

    train = jp.load_rows(f"datasets/{a.dataset}_train.jsonl", a.n_fit)
    test = jp.load_rows(f"datasets/{a.dataset}_test.jsonl", a.n_eval)
    models = []  # Phase C base first (the CKA reference), pretrained last
    for arm in a.arms.split(","):
        lbd, k = ("0.0", 0) if arm == "base" else ("1.0", 1)
        cell = f"{PHASEC}/{a.dataset}/{arm}/{lbd}_{k}_{a.seed}"
        assert os.path.exists(f"{cell}/checkpoints/model.safetensors"), cell
        models.append((arm, cell, float(lbd)))
    assert models[0][0] == "base", "--arms must start with base"
    models.append(("pretrained", "base", 0.0))

    ref = {}  # pool -> (T_test, C_test) of the Phase C base, for CKA
    with open(a.out, "a") as f:
        for name, cell, lbd in models:
            model, tok = jp.load(cell, a.device)
            emb = {pool: (embed(model, tok, train, pool), embed(model, tok, test, pool)) for pool in a.pools.split(",")}
            del model
            torch.cuda.empty_cache()
            if name == "base":
                ref = {pool: te for pool, (_, te) in emb.items()}
            for pool, ((Ttr, Ctr), (Tte, Cte)) in emb.items():
                for layer in range(1, Ttr.shape[1]):
                    g = lambda Z: Z[:, layer].to(a.device, torch.float64)  # noqa: E731
                    row = {"dataset": a.dataset, "seed": a.seed, "model": name, "lbd": lbd, "pool": pool,
                           "layer": layer, "n_fit": len(train), "n_eval": len(test),
                           **ridge_scores(g(Ttr), g(Ctr), g(Tte), g(Cte))}
                    if pool in ref:
                        row["cka_t"] = cka(g(Tte), g(ref[pool][0]))
                        row["cka_c"] = cka(g(Cte), g(ref[pool][1]))
                    f.write(json.dumps(row) + "\n")
                f.flush()
            print(f"[redundancy] {a.dataset} seed {a.seed} {name}: done", flush=True)


if __name__ == "__main__":
    main()
