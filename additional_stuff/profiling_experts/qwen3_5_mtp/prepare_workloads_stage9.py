"""Stage 9 workload prep: reuse Stage 5's workload files, but dedup the
`_reissued` splits by prompt TEXT (not index) so no prompt appears twice
across a workload's fresh+reissued rows. See COLLECTION_PLAN_K8.md S5.2:
13 prompts (5 sharegpt + ... wildchat) show up 18 extra times in Stage 5's
reissued sets; under greedy decoding their traces are identical under
different request ids, so copies can land on both sides of a request-grouped
train/test split. Fresh splits have zero internal duplicates already
(verified separately) and are copied through unchanged.

Usage: python prepare_workloads_stage9.py
"""
from __future__ import annotations

import json
from pathlib import Path

SRC_DIR = Path("/export3/obasit/ClusterMoE/mtp_pred/workloads/stage5")
DST_DIR = Path("/export3/obasit/ClusterMoE/mtp_pred/workloads/stage9")

WORKLOADS = ("codegen", "sharegpt", "wildchat")


def load_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open()]


def write_rows(rows: list[dict], path: Path) -> None:
    with path.open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def dedup_reissued(fresh_rows: list[dict], reissued_rows: list[dict]) -> list[dict]:
    """Drop reissued rows whose prompt text already appeared (in fresh, or
    earlier in reissued itself), keeping the first occurrence."""
    seen = {r["prompt"] for r in fresh_rows}
    out = []
    dropped = 0
    for row in reissued_rows:
        if row["prompt"] in seen:
            dropped += 1
            continue
        seen.add(row["prompt"])
        out.append(row)
    return out, dropped


def main() -> None:
    DST_DIR.mkdir(parents=True, exist_ok=True)
    for wl in WORKLOADS:
        fresh = load_rows(SRC_DIR / f"{wl}_fresh.jsonl")
        reissued = load_rows(SRC_DIR / f"{wl}_reissued.jsonl")
        deduped, dropped = dedup_reissued(fresh, reissued)

        write_rows(fresh, DST_DIR / f"{wl}_fresh.jsonl")
        write_rows(deduped, DST_DIR / f"{wl}_reissued.jsonl")
        print(
            f"{wl}: fresh={len(fresh)} (unchanged) "
            f"reissued={len(reissued)} -> {len(deduped)} ({dropped} dup-prompt rows dropped)"
        )


if __name__ == "__main__":
    main()
