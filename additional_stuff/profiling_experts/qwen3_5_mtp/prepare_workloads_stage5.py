"""Build the Stage 5 workload files: chat-path, EOS-terminated, bs=1-only
re-collection that REPLACES Stage 3's corpus (per PLAN.md's 2026-09-09
addendum).

For each of {sharegpt, codegen, wildchat}, writes two JSONL files under
/export3/obasit/ClusterMoE/mtp_pred/workloads/stage5/:

  <name>_reissued.jsonl - the same 700 requests Stage 3 used (Stage 3's bs=1
                           phase only ever ran the first 150 of these at
                           bs=1; the collection driver will process the full
                           700 here).
  <name>_fresh.jsonl     - up to 500 requests never used in Stage 3, drawn
                           from further into the same shuffle (sharegpt,
                           codegen) or from local file tail + optional
                           gated HF download (wildchat).

Every row is {"prompt": str, "max_tokens": 2048, "phase": "fresh"|"reissued",
"source": str, "source_index": int}. max_tokens=2048 is a runaway SAFETY
GUARD, not a length target -- collect_traces.py's --endpoint chat
--no-thinking run is expected to terminate at EOS well before that.

Run once: `python prepare_workloads_stage5.py`.
"""
from __future__ import annotations

import json
import os
import random
import signal

os.environ.setdefault("HF_HOME", "/export3/obasit/hf_home")

from transformers import AutoTokenizer  # noqa: E402

SEED = 0
OUT_DIR = "/export3/obasit/ClusterMoE/mtp_pred/workloads/stage5"
MODEL = "Qwen/Qwen3.5-35B-A3B"

SHAREGPT_PATH = "/export3/obasit/ClusterMoE/qwen3_coder/traffic_raw/ShareGPT_V3_unfiltered_cleaned_split.json"
WILDCHAT_PATH = "/export3/obasit/ClusterMoE/experiments/exp1_chunk_interference/dataset/wildchat_1k.jsonl"

N_REISSUED = 700  # matches Stage 3's per-workload count exactly
N_FRESH = 500
MAX_PROMPT_TOKENS = 3000
SAFETY_MAX_TOKENS = 2048


def write_jsonl(path: str, rows: list[dict]) -> None:
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"wrote {len(rows)} rows -> {path}")


# Extra candidates gathered beyond N_REISSUED + N_FRESH, as backfill supply
# for text-level dedup (the source datasets contain some duplicate prompt
# text at different indices -- index-disjoint is not the same as
# text-disjoint, and text is what the disjointness check and the served
# request actually care about).
BACKFILL = 300


def build_sharegpt_all(tok) -> list[dict]:
    """Replays Stage 3's exact shuffle+filter (prepare_workloads.py's
    build_sharegpt, seed=0) but does not stop at 700 -- returns every
    passing row in shuffle order, so index [0:700] is byte-identical to
    Stage 3's set and [700:] is candidate fresh material (deduped by text
    against the reissued set in main(), with this pool as backfill supply).
    """
    data = json.load(open(SHAREGPT_PATH))
    rng = random.Random(SEED)
    idx = list(range(len(data)))
    rng.shuffle(idx)
    rows = []
    for i in idx:
        conv = data[i].get("conversations") or []
        if not conv or conv[0].get("from") != "human":
            continue
        prompt = (conv[0].get("value") or "").strip()
        if not (20 <= len(prompt) <= 4000):
            continue
        n_toks = len(tok(prompt).input_ids)
        if n_toks > MAX_PROMPT_TOKENS or n_toks < 4:
            continue
        rows.append({"prompt": prompt, "source": "sharegpt", "source_index": i})
        if len(rows) >= N_REISSUED + N_FRESH + BACKFILL:
            break
    return rows


def build_codegen_all() -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("iamtarun/python_code_instructions_18k_alpaca", split="train")
    rng = random.Random(SEED)
    idx = list(range(len(ds)))
    rng.shuffle(idx)
    rows = []
    for i in idx:
        row = ds[i]
        instr = (row.get("instruction") or "").strip()
        inp = (row.get("input") or "").strip()
        if not instr:
            continue
        prompt = instr if not inp else f"{instr}\n\n{inp}"
        rows.append({"prompt": prompt, "source": "codegen", "source_index": i})
        if len(rows) >= N_REISSUED + N_FRESH + BACKFILL:
            break
    return rows


def build_wildchat_local() -> list[dict]:
    """Sequential read of the local 1000-line file, exactly as Stage 3's
    build_wildchat did -- so index [0:700] matches Stage 3's set.
    """
    rows = []
    with open(WILDCHAT_PATH) as f:
        for i, line in enumerate(f):
            d = json.loads(line)
            prompt = (d.get("prompt") or "").strip()
            if not prompt:
                continue
            rows.append({"prompt": prompt, "source": "wildchat_local", "source_index": i})
    return rows


def try_download_wildchat_extra(n_needed: int, exclude_prompts: set[str]) -> list[dict]:
    """Best-effort gated download of allenai/WildChat-1M to fill the
    remainder of the fresh-500 quota beyond the 300 available locally.
    Returns [] (and prints why) on any failure -- gating, auth, network,
    schema surprise -- rather than raising, since a shortfall is an
    accepted, reportable outcome per PLAN.md Decision 5d.
    """
    if n_needed <= 0:
        return []

    class _TimeoutError(Exception):
        pass

    def _on_alarm(signum, frame):
        raise _TimeoutError("gated download attempt exceeded time budget")

    timeout_s = 180  # observed to hang (no socket activity) rather than error
    # out promptly when gating/auth resolution stalls -- bound it hard so a
    # real Stage 5 run never blocks on this.
    old_handler = signal.signal(signal.SIGALRM, _on_alarm)
    signal.alarm(timeout_s)
    try:
        from datasets import load_dataset

        ds = load_dataset("allenai/WildChat-1M", split="train", streaming=True)
        rows = []
        seen = 0
        for row in ds:
            seen += 1
            conv = row.get("conversation") or []
            if not conv or conv[0].get("role") != "user":
                continue
            prompt = (conv[0].get("content") or "").strip()
            if not prompt or prompt in exclude_prompts:
                continue
            if not (20 <= len(prompt) <= 4000):
                continue
            rows.append({"prompt": prompt, "source": "wildchat_hf", "source_index": seen - 1})
            exclude_prompts.add(prompt)
            if len(rows) >= n_needed:
                break
            if seen >= 200_000:  # bail out rather than stream the full 1M
                break
        return rows
    except Exception as e:  # noqa: BLE001
        print(f"[wildchat] gated HF download unavailable ({type(e).__name__}: {str(e)[:200]}) -- "
              f"falling back to the {300} locally-available fresh prompts only.")
        return []
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_handler)


def pick_fresh(candidates: list[dict], reissued: list[dict], n_fresh: int) -> list[dict]:
    """Text-level dedup: pick the first n_fresh candidates whose prompt text
    is neither in `reissued` nor already picked. `candidates` should include
    a backfill margin beyond n_fresh since some will be dropped as dupes.
    """
    reissued_prompts = {r["prompt"] for r in reissued}
    picked: list[dict] = []
    picked_prompts: set[str] = set()
    for r in candidates:
        if r["prompt"] in reissued_prompts or r["prompt"] in picked_prompts:
            continue
        picked.append(r)
        picked_prompts.add(r["prompt"])
        if len(picked) >= n_fresh:
            break
    return picked


def tag_phase(rows: list[dict], phase: str, max_tokens: int) -> list[dict]:
    out = []
    for r in rows:
        rr = dict(r)
        rr["phase"] = phase
        rr["max_tokens"] = max_tokens
        rr["arrival_offset_s"] = None
        out.append(rr)
    return out


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(MODEL)

    # ---- ShareGPT ----
    sg_all = build_sharegpt_all(tok)
    if len(sg_all) < N_REISSUED + N_FRESH:
        print(f"[sharegpt] WARNING: only {len(sg_all)} passing rows available, "
              f"wanted {N_REISSUED + N_FRESH}")
    sg_reissued_raw = sg_all[:N_REISSUED]
    sg_fresh_raw = pick_fresh(sg_all[N_REISSUED:], sg_reissued_raw, N_FRESH)
    if len(sg_fresh_raw) < N_FRESH:
        print(f"[sharegpt] WARNING: only {len(sg_fresh_raw)}/{N_FRESH} fresh prompts survived "
              f"text-dedup against the reissued set (increase BACKFILL if this recurs)")
    sg_reissued = tag_phase(sg_reissued_raw, "reissued", SAFETY_MAX_TOKENS)
    sg_fresh = tag_phase(sg_fresh_raw, "fresh", SAFETY_MAX_TOKENS)
    write_jsonl(os.path.join(OUT_DIR, "sharegpt_reissued.jsonl"), sg_reissued)
    write_jsonl(os.path.join(OUT_DIR, "sharegpt_fresh.jsonl"), sg_fresh)

    # ---- code-gen ----
    cg_all = build_codegen_all()
    if len(cg_all) < N_REISSUED + N_FRESH:
        print(f"[codegen] WARNING: only {len(cg_all)} passing rows available, "
              f"wanted {N_REISSUED + N_FRESH}")
    cg_reissued_raw = cg_all[:N_REISSUED]
    cg_fresh_raw = pick_fresh(cg_all[N_REISSUED:], cg_reissued_raw, N_FRESH)
    if len(cg_fresh_raw) < N_FRESH:
        print(f"[codegen] WARNING: only {len(cg_fresh_raw)}/{N_FRESH} fresh prompts survived "
              f"text-dedup against the reissued set (increase BACKFILL if this recurs)")
    cg_reissued = tag_phase(cg_reissued_raw, "reissued", SAFETY_MAX_TOKENS)
    cg_fresh = tag_phase(cg_fresh_raw, "fresh", SAFETY_MAX_TOKENS)
    write_jsonl(os.path.join(OUT_DIR, "codegen_reissued.jsonl"), cg_reissued)
    write_jsonl(os.path.join(OUT_DIR, "codegen_fresh.jsonl"), cg_fresh)

    # ---- WildChat ----
    wc_local = build_wildchat_local()
    wc_reissued_raw = wc_local[:N_REISSUED]
    # The local file itself carries a handful of duplicate prompts between
    # its first 700 lines and its last 300 (confirmed: 9 of 300) -- dedup by
    # text against the reissued set exactly like sharegpt/codegen, not just
    # index-slice.
    wc_fresh_local_raw = pick_fresh(wc_local[N_REISSUED:], wc_reissued_raw, N_FRESH)
    n_local_fresh = len(wc_fresh_local_raw)
    print(f"[wildchat] {n_local_fresh} fresh prompts available locally after text-dedup "
          f"(wildchat_1k.jsonl has {len(wc_local)} total, {N_REISSUED} reissued)")
    exclude = {r["prompt"] for r in wc_local}
    n_extra_needed = max(0, N_FRESH - n_local_fresh)
    wc_extra_raw = try_download_wildchat_extra(n_extra_needed, exclude)
    if n_extra_needed > 0 and not wc_extra_raw:
        print(f"[wildchat] SHORTFALL: collecting only {n_local_fresh}/{N_FRESH} fresh prompts "
              f"(gated allenai/WildChat-1M download unavailable). Not padding with reused "
              f"or substitute-dataset prompts -- see PLAN.md Decision 5d.")
    elif wc_extra_raw:
        print(f"[wildchat] gated download succeeded: +{len(wc_extra_raw)} extra fresh prompts "
              f"({n_local_fresh + len(wc_extra_raw)}/{N_FRESH} total)")

    wc_reissued = tag_phase(wc_reissued_raw, "reissued", SAFETY_MAX_TOKENS)
    wc_fresh_raw = pick_fresh(wc_fresh_local_raw + wc_extra_raw, wc_reissued_raw, N_FRESH)
    wc_fresh = tag_phase(wc_fresh_raw, "fresh", SAFETY_MAX_TOKENS)
    write_jsonl(os.path.join(OUT_DIR, "wildchat_reissued.jsonl"), wc_reissued)
    write_jsonl(os.path.join(OUT_DIR, "wildchat_fresh.jsonl"), wc_fresh)

    # ---- Disjointness audit: fresh must never overlap reissued, per workload ----
    for name, reissued, fresh in (
        ("sharegpt", sg_reissued, sg_fresh),
        ("codegen", cg_reissued, cg_fresh),
        ("wildchat", wc_reissued, wc_fresh),
    ):
        overlap = {r["prompt"] for r in reissued} & {r["prompt"] for r in fresh}
        status = "OK, disjoint" if not overlap else f"FAIL, {len(overlap)} overlapping prompts"
        print(f"[{name}] disjointness check: {status}")
        if overlap:
            raise SystemExit(f"{name}: fresh/reissued overlap detected, refusing to proceed")

    print("done")


if __name__ == "__main__":
    main()
