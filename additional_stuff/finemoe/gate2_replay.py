#!/usr/bin/env python3
"""FineMoE PLAN Gate 2: offline replay of captured decode steps, FineMoE vs
LRU expert-cache hit rate (bs = 1, requests one after another). Catches
implementation errors; no pass/fail threshold on the method.

Replay model (mine, untimed; PLAN M5):
* only decode steps access the cache (prompt steps are not captured in
  full); a request's prompt-end row only goes into the store (C7);
* per layer: the routed top-k are looked up; misses load at once, evicting
  by the policy (never the layer's own routed experts); `freq` +1 per routed
  expert (C1);
* FineMoE: semantic search at step start (D7), trajectory search after each
  layer; predictions set `p` (C2) and fill the prefetch queue; after each
  layer boundary at most `budget - misses of that layer` prefetches are
  issued in priority order (`p / (l - l_now)`; misses use the copy engine:
  "pause on a miss", S7); a prefetch may only evict unshielded experts, and
  stays shielded until its layer has run (C3); ties go to the lower key id
  (C6); the step's map is inserted into the store after the step (D3, D9).

    python gate2_replay.py --capture <dir> --store <npz> --manifest <jsonl>
"""

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
sys.path.insert(0, str(HERE))
from build_store import MEASURED, load_embedding_table  # noqa: E402

from vllm.model_executor.offloader import finemoe as fm  # noqa: E402
from vllm.model_executor.offloader.finemoe_runtime import load_capture  # noqa: E402

L, J = fm.NUM_LAYERS, fm.NUM_EXPERTS


def load_requests(capture: Path) -> dict[int, list[tuple[int, int, int, np.ndarray, np.ndarray]]]:
    """manifest index -> [(kind, position, token, probs (L, J), topk (L, k))]."""
    cap = load_capture(capture)
    out: dict[int, list] = defaultdict(list)
    for i, rid in enumerate(cap.req_id):
        m = MEASURED.match(str(rid))
        if m is None:
            continue
        out[int(m.group(1))].append(
            (int(cap.kind[i]), int(cap.position[i]), int(cap.token_id[i]),
             np.asarray(cap.probs[i]), np.asarray(cap.topk[i]).astype(np.int64)))
    for rows in out.values():
        rows.sort(key=lambda r: r[1])
    return out


class Cache:
    def __init__(self, cap: int, policy: str) -> None:
        self.cap, self.policy = cap, policy
        self.res: np.ndarray = np.zeros(L * J, bool)
        self.n = 0
        self.freq: np.ndarray = np.zeros(L * J, np.float64)
        self.last: np.ndarray = np.zeros(L * J, np.float64)
        self.p: np.ndarray = np.ones(L * J, np.float64)
        self.shield: np.ndarray = np.zeros(L * J, bool)
        self.tick = 0
        self.s: defaultdict[str, int] = defaultdict(int)

    def _keep(self) -> np.ndarray:
        if self.policy == "finemoe":
            return self.p * self.freq
        return self.freq if self.policy == "lfu" else self.last

    def _evict(self, k: int, exclude: np.ndarray) -> int:
        cand = np.flatnonzero(self.res & ~exclude)
        if cand.size == 0:
            return 0
        if k >= cand.size:
            victims = cand
        else:
            # the k lowest keep-scores; ties at the boundary go to the lower
            # key (`cand` is ascending), same set as a lexsort, O(n)
            keep = self._keep()[cand]
            v = np.partition(keep, k - 1)[k - 1]
            lt = cand[keep < v]
            victims = np.concatenate([lt, cand[keep == v][: k - lt.size]])
        self.res[victims] = False
        self.n -= victims.size
        wasted = victims[self.shield[victims]]
        self.s["prefetch_evicted_unused"] += wasted.size
        self.shield[victims] = False
        self.s["evictions"] += victims.size
        return int(victims.size)

    def access(self, layer: int, ids: np.ndarray) -> int:
        self.tick += 1
        keys = layer * J + np.unique(ids)
        miss = keys[~self.res[keys]]
        hit = keys[self.res[keys]]
        self.s["hits"] += hit.size
        self.s["misses"] += miss.size
        self.s["prefetch_used"] += int(self.shield[hit].sum())
        over = self.n + miss.size - self.cap
        if over > 0:
            ex: np.ndarray = np.zeros(L * J, bool)
            ex[keys] = True
            self._evict(over, ex)
        self.res[miss] = True
        self.n += miss.size
        self.freq[keys] += 1
        self.last[keys] = self.tick
        self.shield[layer * J:(layer + 1) * J] = False
        return int(miss.size)

    def prefetch(self, keys: np.ndarray) -> np.ndarray:
        """Load `keys` (priority order, none resident). One batched eviction
        equals evicting one victim per key in turn: scores do not change in
        between and new prefetches are shielded. Keys without a victim are
        dropped from the tail. Returns the keys loaded."""
        keys = np.asarray(keys, dtype=np.int64)
        need = self.n + keys.size - self.cap
        if need > 0:
            got = self._evict(need, self.shield)
            if got < need:
                self.s["prefetch_blocked"] += need - got
                keys = keys[: keys.size - (need - got)]
        self.res[keys] = True
        self.shield[keys] = True
        self.n += keys.size
        self.s["prefetch_issued"] += keys.size
        return keys


def replay(reqs, order, emb, store_path, cap, policy, budget, update) -> dict:
    """`policy` = eviction (finemoe | lfu | lru); the search runs (and sets
    `p`, fills the prefetch queue) when the policy is finemoe or budget > 0."""
    cache = Cache(cap, policy)
    searching = policy == "finemoe" or budget > 0
    store = fm.ExpertMapStore.load(store_path) if searching else None
    pred = fm.FineMoEPredictor(store) if store is not None else None
    queue = fm.PrefetchQueue(L, J)
    t0 = time.time()
    steps = 0
    for ri in order:
        for kind, _pos, tok, probs, topk in reqs[ri]:
            if kind == 0 and tok >= 0:
                steps += 1
                if pred is not None:
                    queue.reset()
                    for lp in pred.begin(emb[tok][None]):
                        cache.p[lp.layer * J:(lp.layer + 1) * J] = lp.p
                        queue.add(lp)
                    keys = cache.prefetch(queue.ordered(-1, cache.res)[:budget])
                    queue.discard(keys)
                for m in range(L):
                    n_miss = cache.access(m, topk[m])
                    if pred is None:
                        continue
                    tp = pred.observe(m, probs[m])
                    if tp is not None:
                        cache.p[tp.layer * J:(tp.layer + 1) * J] = tp.p
                        queue.add(tp)
                    room = budget - n_miss
                    if room > 0:
                        keys = cache.prefetch(queue.ordered(m, cache.res)[:room])
                        queue.discard(keys)
            if store is not None and update and tok >= 0:
                store.insert(emb[tok], probs)
    s = dict(cache.s)
    acc = s.get("hits", 0) + s.get("misses", 0)
    return {"policy": policy, "budget": budget if budget < 10**9 else "inf",
            "decode_steps": steps, "hit_rate": s.get("hits", 0) / max(1, acc),
            "seconds": round(time.time() - t0, 1), **s}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--capture", type=Path, required=True)
    ap.add_argument("--store", required=True, help=".npz from build_store.py")
    ap.add_argument("--cap", type=int, default=3072)
    ap.add_argument("--budgets", default="4,8,inf", help="prefetches per layer boundary")
    ap.add_argument("--no-update", action="store_true", help="freeze the store")
    ap.add_argument("--no-lru", action="store_true", help="skip the LRU baseline")
    ap.add_argument("--evict", default="finemoe", choices=["finemoe", "lfu", "lru"],
                    help="eviction for the --budgets arms (diagnostics: lfu, lru)")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    reqs = load_requests(a.capture)
    order = sorted(reqs)
    emb = load_embedding_table()
    results = []
    if not a.no_lru:
        results.append(replay(reqs, order, emb, a.store, a.cap, "lru", 0, False))
        print(json.dumps(results[-1]), flush=True)
    for b in filter(None, a.budgets.split(",")):
        budget = 10**9 if b == "inf" else int(b)
        results.append(replay(reqs, order, emb, a.store, a.cap, a.evict, budget,
                              not a.no_update))
        print(json.dumps(results[-1]), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"capture": str(a.capture), "store": a.store,
                                 "cap": a.cap, "requests": len(order),
                                 "results": results}, indent=2))


if __name__ == "__main__":
    main()
