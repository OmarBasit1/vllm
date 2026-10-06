#!/usr/bin/env python3
"""agents_horizon_opt_MTP 7E: host->GPU time for one routed expert (w13 + w2,
6.29 MB) from pinned memory, as the expert cache loads it; the per-miss cost
the latency payoff scales with. Copies n experts back to back per round.

    python p7e_h2d_bw.py --out x.json
"""

import argparse
import json
import socket
import time

import torch

EXPERT_BYTES = 6_291_456  # 3 x 2048 x 512 x bf16 (w13 [1024 x 2048] + w2 [2048 x 512])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, nargs="+", default=[1, 8, 64])
    ap.add_argument("--rounds", type=int, default=50)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = torch.device("cuda:0")
    n_max = max(a.n)
    host = [torch.empty(EXPERT_BYTES, dtype=torch.uint8).pin_memory() for _ in range(n_max)]
    gpu = [torch.empty(EXPERT_BYTES, dtype=torch.uint8, device=dev) for _ in range(n_max)]
    s = torch.cuda.Stream()
    res = {"host": socket.gethostname(), "gpu": torch.cuda.get_device_name(0), "expert_bytes": EXPERT_BYTES}
    for n in a.n:
        ts = []
        for r in range(a.rounds + 5):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.cuda.stream(s):
                for i in range(n):
                    gpu[i].copy_(host[i], non_blocking=True)
            s.synchronize()
            if r >= 5:
                ts.append(time.perf_counter() - t0)
        ts.sort()
        med = ts[len(ts) // 2]
        res[f"n{n}"] = {"ms_per_expert": 1e3 * med / n, "GBps": n * EXPERT_BYTES / med / 1e9,
                         "p10_ms_per_expert": 1e3 * ts[len(ts) // 10] / n}
    print(json.dumps(res, indent=1))
    open(a.out, "w").write(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
