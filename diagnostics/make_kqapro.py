"""KQA Pro -> the messages format used by finetune.py / eval_generations.py, plus a privileged
"subgraph" JEPA view (Block G, LOGBOOK 2026-11-30).

Source: datasets/kqapro_raw/{train,val,kb}.json (HF drt/kqa_pro; its concepts carry their parent list as
"instanceOf" and a relation's label as "predicate", renamed to the "subclassOf" / "relation" KoPL 0.0.5
expects; nothing else differs). Test answers are hidden, so
the official val split is our test set. KoPL engine: pip package KoPL 0.0.5 in .kopl_pkgs/.

Target: the gold KoPL program, linearised as in the KQA Pro BART-KoPL baseline:
    Find <arg> Georgia national football team <func> Relate <arg> reviewer <arg> forward <func> What
(functions joined by " <func> ", each function's inputs appended with " <arg> "). parse_program()
inverts it; KoPL infers dependencies from the function sequence.

Subgraph view (training-only, privileged): the KB facts the gold program visits when executed, as
"head | relation | tail" lines in execution order, deduplicated, then "answer | <gold answer>":
  Relate          (subject, relation, object) for each fact, when the step returns <= K facts
  Filter*/QFilter* (entity, key, value) of the matching attribute fact, when <= K entities pass
  FilterConcept   (entity, instance of, concept), when <= K entities pass
  QueryAttr*      (entity, key, value) for each returned value (<= K)
  QueryRelation*  (subject, relation, object) for each returned relation (<= K)
It contains the answer: that is the point of a privileged view (it is never seen at test time).
The shuffled control assigns each train row the view of another row (a fixed derangement).

Outputs (datasets/):
  kqapro_train.jsonl, kqapro_test.jsonl              messages: system / user question / assistant program
  kqapro_{train,test}_meta.jsonl                     {idx, answer, qtype, n_func}, line-aligned
  kqapro_train_view.jsonl, kqapro_train_view_shuf.jsonl
                                                     {user, assistant, view}: --jepa_view_file input
  kqapro_view_{train,test}.jsonl                     messages with assistant = view (probe only:
                                                     jepa_probe.py embed --dataset=kqapro_view)
  kqapro_build_report.txt                            gold-execution check, view stats

  python3 diagnostics/make_kqapro.py --n_train=30000 --seed=0
"""

import argparse
import json
import os
import random
import sys
from collections import Counter
from datetime import date

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, ".kopl_pkgs"))

from kopl.kopl import KoPLEngine  # noqa: E402

SYSTEM = "Translate the question into a KoPL program over the knowledge base."
FUNC_SEP, ARG_SEP = " <func> ", " <arg> "
K = 5  # max facts per step in the view
MAX_VIEW_LINES = 40


def pin_hashseed():
    """KoPL builds entity sets with set() over string ids, so fact order in the view and the element a
    list answer reduces to (ans[0]) depend on str hashing. Re-exec once with PYTHONHASHSEED=0."""
    if os.environ.get("PYTHONHASHSEED") != "0":
        os.environ["PYTHONHASHSEED"] = "0"
        os.execv(sys.executable, [sys.executable] + sys.argv)


def linearize(program):
    return FUNC_SEP.join(ARG_SEP.join([p["function"]] + list(p["inputs"])) for p in program)


def parse_program(text):
    funcs, inputs = [], []
    for part in text.strip().split(FUNC_SEP.strip()):
        toks = [t.strip() for t in part.split(ARG_SEP.strip())]
        if not toks[0]:
            continue
        funcs.append(toks[0])
        inputs.append(toks[1:])
    return funcs, inputs


def normalize_answer(ans):
    """Engine output -> one string (KQA Pro BART-KoPL convention for lists)."""
    if ans is None:
        return None
    if isinstance(ans, list):
        return ans[0] if ans else "None"
    return str(ans)


def whether_equal(answer, pred):
    """KQA Pro's answer comparison: float truncation ('100.0 metre' == '100 metre'), date/year equality."""
    def truncate_float(x):
        try:
            v, *u = x.split()
            v = float(v)
            if v - int(v) < 1e-5:
                v = int(v)
            x = str(v) if not u else "{} {}".format(v, " ".join(u))
        except Exception:
            pass
        return x

    def as_date(x):
        s = x.split("-")
        return date(int(s[0]), int(s[1]), int(s[2])) if len(s) == 3 else int(x)

    def equal_as_date(x, y):
        try:
            x, y = as_date(x), as_date(y)
            if isinstance(x, date) and isinstance(y, date):
                return x == y
            x = x.year if isinstance(x, date) else x
            y = y.year if isinstance(y, date) else y
            return x == y
        except Exception:
            return False

    if pred is None:
        return False
    a, p = truncate_float(answer), truncate_float(pred)
    return equal_as_date(a, p) or a == p


class TraceEngine(KoPLEngine):
    """KoPLEngine that records the KB facts each step touches (see module docstring)."""

    def name(self, i):
        return self.kb.entities[i]["name"]

    def trace(self, funcs, inputs):
        self._facts = []
        ans = self.forward(funcs, inputs, ignore_error=True)
        return ans, self._facts

    def _add(self, h, r, t):
        self._facts.append(f"{h} | {r} | {t}")

    def Relate(self, entities, relation, direction):
        entity_ids, _ = entities
        res_ids, res_facts, subj = [], [], []
        entity_ids = set(entity_ids) & set(self.kb.relation_inv_index[(relation, direction)].keys())
        for ent_id in entity_ids:
            for idx in self.kb.relation_inv_index[(relation, direction)][ent_id]:
                rel_info = self.kb.entities[ent_id]["relations"][idx]
                res_ids.append(rel_info["object"])
                res_facts.append(rel_info)
                subj.append(ent_id)
        if len(res_ids) <= K:
            for s, o in zip(subj, res_ids):
                h, t = (self.name(s), self.name(o)) if direction == "forward" else (self.name(o), self.name(s))
                self._add(h, relation, t)
        return (res_ids, res_facts)

    def _filter_attribute(self, entity_ids, tgt_key, tgt_value, op, typ):
        ids, facts = super()._filter_attribute(entity_ids, tgt_key, tgt_value, op, typ)
        if len(ids) <= K:
            for i, f in zip(ids, facts):
                self._add(self.name(i), f["key"], f["value"])
        return ids, facts

    def _filter_qualifier(self, entity_ids, facts, tgt_key, tgt_value, op, typ):
        ids, fs = super()._filter_qualifier(entity_ids, facts, tgt_key, tgt_value, op, typ)
        if len(ids) <= K:
            for i in ids:
                self._add(self.name(i), tgt_key, tgt_value)
        return ids, fs

    def FilterConcept(self, entities, concept_name):
        ids, x = super().FilterConcept(entities, concept_name)
        if len(ids) <= K:
            for i in ids:
                self._add(self.name(i), "instance of", concept_name)
        return ids, x

    def QueryAttr(self, entities, key):
        res = super().QueryAttr(entities, key)
        if len(entities[0]) <= K:
            for i in entities[0]:
                for idx in self.kb.attribute_inv_index[key].get(i, []):
                    self._add(self.name(i), key, self.kb.entities[i]["attributes"][idx]["value"])
        return res

    def QueryAttrUnderCondition(self, entities, key, qkey, qvalue):
        res = super().QueryAttrUnderCondition(entities, key, qkey, qvalue)
        if len(entities[0]) <= K:
            for i in entities[0]:
                for v in res[:K]:
                    self._add(self.name(i), f"{key} ({qkey} {qvalue})", v)
        return res

    def Find(self, name):
        ids, x = super().Find(name)
        if len(ids) <= K:
            for i in ids:
                for c in self.kb.entities[i].get("isA", [])[:2]:
                    self._add(self.name(i), "instance of", self.name(c))
        return ids, x

    def _values(self, ids, key, cap=2 * K):
        for i in list(ids)[:cap]:
            for idx in self.kb.attribute_inv_index[key].get(i, []):
                self._add(self.name(i), key, self.kb.entities[i]["attributes"][idx]["value"])

    def SelectBetween(self, l_entities, r_entities, key, op):
        res = super().SelectBetween(l_entities, r_entities, key, op)
        if len(l_entities[0]) + len(r_entities[0]) <= 2 * K:
            self._values(list(l_entities[0]) + list(r_entities[0]), key)
        return res

    def SelectAmong(self, entities, key, op):
        res = super().SelectAmong(entities, key, op)
        if len(entities[0]) <= 2 * K:
            self._values(entities[0], key)
        return res

    def QueryAttrQualifier(self, entities, key, value, qkey):
        res = super().QueryAttrQualifier(entities, key, value, qkey)
        if len(entities[0]) <= K:
            for i in entities[0]:
                for v in res[:K]:
                    self._add(f"{self.name(i)} | {key} | {value}", qkey, v)
        return res

    def QueryRelationQualifier(self, s_entities, t_entities, relation, qkey):
        res = super().QueryRelationQualifier(s_entities, t_entities, relation, qkey)
        if len(s_entities[0]) * len(t_entities[0]) <= K:
            for a in s_entities[0]:
                for b in t_entities[0]:
                    if any(self.kb.entities[a]["relations"][idx]["relation"] == relation
                           for idx in self.kb.forward_relation_index[(a, b)]):
                        self._add(self.name(a), relation, self.name(b))
                        for v in res[:K]:
                            self._add(f"{self.name(a)} | {relation} | {self.name(b)}", qkey, v)
        return res

    def QueryRelation(self, s_entities, t_entities):
        res = super().QueryRelation(s_entities, t_entities)
        if len(s_entities[0]) * len(t_entities[0]) <= K:
            for a in s_entities[0]:
                for b in t_entities[0]:
                    for idx in self.kb.forward_relation_index[(a, b)]:
                        self._add(self.name(a), self.kb.entities[a]["relations"][idx]["relation"], self.name(b))
        return res


def build_view(facts, answer):
    seen, lines = set(), []
    for f in facts:
        if f not in seen:
            seen.add(f)
            lines.append(f)
    return "\n".join(lines[:MAX_VIEW_LINES] + [f"answer | {answer}"])


def convert(rows, engine, tag, report):
    out, meta, views = [], [], []
    ok = Counter()
    for i, r in enumerate(rows):
        funcs = [p["function"] for p in r["program"]]
        inputs = [list(p["inputs"]) for p in r["program"]]
        prog = linearize(r["program"])
        assert parse_program(prog) == (funcs, inputs), (i, prog)
        ans, facts = engine.trace(funcs, inputs)
        pred = normalize_answer(ans)
        good = whether_equal(r["answer"], pred) if pred is not None else False
        ok["gold_exec_ok" if good else ("gold_exec_error" if pred is None else "gold_exec_wrong")] += 1
        out.append({"messages": [{"role": "system", "content": SYSTEM},
                                 {"role": "user", "content": r["question"]},
                                 {"role": "assistant", "content": prog}]})
        meta.append({"idx": i, "answer": r["answer"], "qtype": funcs[-1], "n_func": len(funcs),
                     "gold_exec_ok": good})
        views.append(build_view(facts, r["answer"]))
    n = len(rows)
    report.append(f"[{tag}] n={n} " + " ".join(f"{k}={v} ({v / n:.4f})" for k, v in sorted(ok.items())))
    vl = sorted(v.count("\n") + 1 for v in views)
    report.append(f"[{tag}] view lines: mean {sum(vl) / n:.1f}  p50 {vl[n // 2]}  p99 {vl[int(n * .99)]}  "
                  f"max {vl[-1]}  answer-only views {sum(1 for x in vl if x == 1)}")
    report.append(f"[{tag}] qtype: " + ", ".join(f"{k}:{v}" for k, v in Counter(m['qtype'] for m in meta).most_common()))
    return out, meta, views


def write(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default="datasets/kqapro_raw")
    p.add_argument("--out", default="datasets")
    p.add_argument("--n_train", type=int, default=30000)
    p.add_argument("--n_test", type=int, default=0, help="0 = all of val")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    pin_hashseed()

    kb = json.load(open(f"{a.raw}/kb.json"))
    for c in kb["concepts"].values():  # HF kb.json names a concept's parents instanceOf; KoPL 0.0.5 wants subclassOf
        if "subclassOf" not in c:
            c["subclassOf"] = c.pop("instanceOf", [])
    for e in kb["entities"].values():  # ... and a relation's label "predicate"; KoPL wants "relation"
        for r in e["relations"]:
            if "relation" not in r:
                r["relation"] = r.pop("predicate")
    engine = TraceEngine(kb)
    train = json.load(open(f"{a.raw}/train.json"))
    val = json.load(open(f"{a.raw}/val.json"))
    rng = random.Random(a.seed)
    train = [train[i] for i in sorted(rng.sample(range(len(train)), a.n_train))]
    test = val[:a.n_test] if a.n_test else val
    report = [f"source train {len(json.load(open(f'{a.raw}/train.json')))} -> sample {len(train)} (seed {a.seed}); "
              f"test = official val ({len(test)})"]
    overlap = len({r["question"] for r in train} & {r["question"] for r in test})
    report.append(f"question overlap train/test: {overlap}")

    tr, trm, trv = convert(train, engine, "train", report)
    te, tem, tev = convert(test, engine, "test", report)
    write(f"{a.out}/kqapro_train.jsonl", tr)
    write(f"{a.out}/kqapro_train_meta.jsonl", trm)
    write(f"{a.out}/kqapro_test.jsonl", te)
    write(f"{a.out}/kqapro_test_meta.jsonl", tem)

    key = lambda r: (r["messages"][1]["content"], r["messages"][2]["content"])  # noqa: E731
    write(f"{a.out}/kqapro_train_view.jsonl",
          [{"user": key(r)[0], "assistant": key(r)[1], "view": v} for r, v in zip(tr, trv)])
    perm = list(range(len(trv)))
    rng2 = random.Random(a.seed + 1)
    while True:  # derangement: no row keeps its own view
        rng2.shuffle(perm)
        if all(i != j for i, j in enumerate(perm)):
            break
    write(f"{a.out}/kqapro_train_view_shuf.jsonl",
          [{"user": key(r)[0], "assistant": key(r)[1], "view": trv[j]} for r, j in zip(tr, perm)])
    for split, rows_, views_ in (("train", tr, trv), ("test", te, tev)):
        write(f"{a.out}/kqapro_view_{split}.jsonl",
              [{"messages": r["messages"][:2] + [{"role": "assistant", "content": v}]} for r, v in zip(rows_, views_)])
    keys = Counter(key(r) for r in tr)
    report.append(f"duplicate (question, program) keys in train: {sum(c - 1 for c in keys.values() if c > 1)}")
    report.append("example view:\n" + trv[0] + "\nexample program: " + tr[0]["messages"][2]["content"])
    open(f"{a.out}/kqapro_build_report.txt", "w").write("\n".join(report) + "\n")
    print("\n".join(report))


if __name__ == "__main__":
    main()
