"""Stage 9 request-count cap: build the fixed request lists actually used
for the full collection, on top of prepare_workloads_stage9.py's dedup'd
fresh/reissued splits.

User instruction (2026-09-16): verify mode captures 1000 requests/dataset;
draft_only captures only a limited subset of those SAME requests (not an
independently-sampled set), mirroring how Stage 8 only re-collected a
subset of Stage 5's requests under force_zero_accept rather than the whole
corpus. Concretely:
  - verify_<workload>.jsonl  = first VERIFY_N rows of fresh+reissued
    (fresh first, since it's the primary split; reissued fills the rest),
    deterministic file-order truncation.
  - draft_only_<workload>.jsonl = first DRAFT_ONLY_N rows of the SAME file
    above, i.e. a strict prefix -- every draft_only request is also a
    verify request, same prompt, same order.

Usage: python prepare_workloads_stage9_capped.py
"""
from __future__ import annotations

import json
from pathlib import Path

SRC_DIR = Path("/export3/obasit/ClusterMoE/mtp_pred/workloads/stage9")
DST_DIR = Path("/export3/obasit/ClusterMoE/mtp_pred/workloads/stage9_capped")

WORKLOADS = ("codegen", "sharegpt", "wildchat")
VERIFY_N = 1000
DRAFT_ONLY_N = 200


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()]


def write_rows(rows: list[dict], path: Path) -> None:
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def main() -> None:
    DST_DIR.mkdir(parents=True, exist_ok=True)
    for wl in WORKLOADS:
        fresh = load_rows(SRC_DIR / f"{wl}_fresh.jsonl")
        reissued = load_rows(SRC_DIR / f"{wl}_reissued.jsonl")
        combined = fresh + reissued

        verify_rows = combined[:VERIFY_N]
        draft_only_rows = verify_rows[:DRAFT_ONLY_N]

        write_rows(verify_rows, DST_DIR / f"{wl}_verify.jsonl")
        write_rows(draft_only_rows, DST_DIR / f"{wl}_draft_only.jsonl")

        assert draft_only_rows == verify_rows[: len(draft_only_rows)]
        print(
            f"{wl}: available={len(combined)} (fresh={len(fresh)} "
            f"reissued={len(reissued)}) -> verify={len(verify_rows)} "
            f"draft_only={len(draft_only_rows)} (strict prefix of verify)"
        )


if __name__ == "__main__":
    main()
