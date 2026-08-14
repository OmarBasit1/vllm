#!/usr/bin/env python
"""Global (not per-layer) LRU stack-distance distribution over the canonical
decode trace, to test one claim: does the cache capacity under study sit at a
KNEE of the reuse-distance distribution?

Batched-reference semantics match analyze/layer_miss_curves.py -- a pass's
`needed` keys are required simultaneously, so all are scored against the
recency state as it stood BEFORE the step, then promoted together.
"""
import json
import sys

import numpy as np

TRACE = sys.argv[1] if len(sys.argv) > 1 else (
    "/export3/obasit/ClusterMoE/experiments/exp53_capacity_batch_sweep/"
    "cap1843/cap30_B_batch4/trace.jsonl")
NE = 128


class BIT:
    def __init__(self, n):
        self.n = n
        self.t = np.zeros(n + 1, dtype=np.int64)

    def add(self, i, v):
        i += 1
        while i <= self.n:
            self.t[i] += v
            i += i & (-i)

    def pre(self, i):  # sum of [0, i]
        i += 1
        s = 0
        while i > 0:
            s += self.t[i]
            i -= i & (-i)
        return s


steps = []
n_ref = 0
with open(TRACE) as fh:
    for line in fh:
        r = json.loads(line)
        if r.get("type") != "step":
            continue
        if r.get("btype") not in (None, "decode_only"):
            continue
        L = r["layer_idx"]
        ks = [L * NE + e for e in r["needed"]]
        steps.append(ks)
        n_ref += len(ks)

print(f"decode steps: {len(steps)}  references: {n_ref}  "
      f"passes~{len(steps)//48}  experts/step {n_ref/len(steps):.2f}")

T = n_ref + 10
bit = BIT(T)
last = {}
pos = 0
dists = []
cold = 0
for ks in steps:
    # score all against pre-step state
    for k in ks:
        p = last.get(k)
        if p is None:
            cold += 1
        else:
            dists.append(bit.pre(T - 1) - bit.pre(p))  # distinct after p
    # then promote all
    for k in ks:
        p = last.get(k)
        if p is not None:
            bit.add(p, -1)
        bit.add(pos, 1)
        last[k] = pos
        pos += 1

d = np.array(dists, dtype=np.int64)
print(f"cold (compulsory) refs: {cold}  ({cold/n_ref*100:.3f}% of refs)")
print(f"distinct keys touched: {len(last)}")
print(f"reuse distance: median {np.median(d):.0f}  mean {d.mean():.0f}  "
      f"p90 {np.percentile(d,90):.0f}  p99 {np.percentile(d,99):.0f}")
print("\n  cap | P(reuse dist < cap) = LRU hit rate | marginal per +100 slots")
prev = None
for c in (256, 512, 768, 1024, 1280, 1536, 1843, 2048, 2458, 2764, 3072,
          3500, 4096, 5120, 6144):
    hr = float((d < c).mean()) * (len(d) / n_ref)
    line = f"{c:>5} | {hr:.4f}"
    if prev is not None:
        pc, ph = prev
        line += f" | {(hr-ph)/(c-pc)*100*100:+.3f}pp/100slots"
    print(line)
    prev = (c, hr)
