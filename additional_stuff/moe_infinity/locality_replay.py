"""Why LRU does well: reuse statistics of the decode routing (24 validation
requests, same trace as Gate 2) and Belady (offline optimal) hit rates."""
import heapq
import json
import sys

import numpy as np

sys.path.insert(0, "/export2/obasit/ClusterMoE/vllm-MoE/additional_stuff/moe_infinity")
import gate2_replay as g2  # noqa: E402

L, E, K = 40, 256, 8
reqs = [json.loads(x) for x in open(g2.MANIFEST)][:24]
routes = g2.decode_routing(reqs)  # per request [T, L, K]
ntok = sum(r.shape[0] for r in routes)
print(f"{len(routes)} requests, {ntok} decode tokens")

# 1. tokens since this (layer, expert) was last used by the same request
gaps = []
first = 0
for tok in routes:
    last: np.ndarray = np.full((L, E), -1, np.int64)
    for t in range(tok.shape[0]):
        for layer in range(L):
            ids = tok[t, layer]
            prev = last[layer, ids]
            gaps.extend(np.where(prev < 0, -1, t - prev).tolist())
            last[layer, ids] = t
gaps = np.array(gaps)
n = gaps.size
print("share of expert uses whose same-request previous use was <= k tokens ago:")
for k in (1, 2, 4, 8, 16, 32, 64):
    print(f"  k={k:3d}: {np.mean((gaps > 0) & (gaps <= k)):.3f}")
print(f"  first use in the request: {np.mean(gaps < 0):.3f}")

# 2. per-request concentration: top-N experts per layer cover what share of uses
for cap_per_layer in (77, 26):
    cov = []
    for tok in routes:
        for layer in range(L):
            c = np.bincount(tok[:, layer].ravel(), minlength=E)
            cov.append(np.sort(c)[::-1][:cap_per_layer].sum() / c.sum())
    print(f"request's own top-{cap_per_layer} experts per layer cover {np.mean(cov):.3f} of its uses")


# 3. global LRU vs Belady over the concatenated trace (cache persists across requests)
def keys_trace():
    for tok in routes:
        for t in range(tok.shape[0]):
            for layer in range(L):
                yield [layer * E + int(g) for g in tok[t, layer]]


steps = list(keys_trace())
S = len(steps)
nxt_of_step = []  # per step: next step index each key is used again
nxt: dict[int, int] = {}
for s in range(S - 1, -1, -1):
    nxt_of_step.append([nxt.get(k, 1 << 60) for k in steps[s]])
    for k in steps[s]:
        nxt[k] = s
nxt_of_step.reverse()


def belady(cap):
    res: dict[int, int] = {}
    heap: list[tuple[int, int]] = []
    hits = 0
    for s in range(S):
        cur = steps[s]
        miss = [k for k in cur if k not in res]
        hits += len(cur) - len(miss)
        for k, nu in zip(cur, nxt_of_step[s]):
            res[k] = nu
            heapq.heappush(heap, (-nu, k))
        over = len(res) - cap
        held = []
        while over > 0:
            nu, k = heapq.heappop(heap)
            if res.get(k) != -nu:
                continue  # stale entry
            if k in cur:
                held.append((nu, k))
                continue
            del res[k]
            over -= 1
        for h in held:
            heapq.heappush(heap, h)
    return hits / (S * K)


def lru(cap):
    from collections import OrderedDict
    od: OrderedDict[int, None] = OrderedDict()
    hits = 0
    for cur in steps:
        for k in cur:
            if k in od:
                hits += 1
                od.move_to_end(k)
            else:
                od[k] = None
        cs = set(cur)
        while len(od) > cap:
            for k in od:
                if k not in cs:
                    del od[k]
                    break
    return hits / (S * K)


for cap in (3072, 1024):
    print(f"capacity {cap}: plain LRU {lru(cap):.3f}  Belady (optimal) {belady(cap):.3f}")
