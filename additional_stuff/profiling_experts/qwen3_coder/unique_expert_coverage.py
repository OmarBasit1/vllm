#!/usr/bin/env python
"""Unique-expert coverage vs. tokens-processed, for qwen3_coder MoE logs.

Consumes the corpus built by extract_expert_ids.py:
  expert_ids.u8.npy  (N_total_tokens, num_layers, top_k) uint8
  request_index.npz  per-request request_id/workload/pid/session_ts/
                      first_iter_no/row_start/row_end/prompt_len/n_decode

For a window of N consecutive tokens, coverage(N) = the fraction of the
model's (layer, expert) slots (48 * 128 = 6144) touched by at least one of
those tokens, averaged in two stages: mean per layer over all windows of a
given size, then mean/percentile of those 48 per-layer means. That two-stage
average is what the "aggregate + per-layer spread band" plot shows.

Prefill: windows are tiled (non-overlapping) within each request's prompt
segment (rows [row_start, row_start+prompt_len)).

Decode: requests are ordered by (session_ts, first_iter_no) -- i.e.
approximate serving order -- and their decode segments
(rows [row_start+prompt_len, row_end)) are concatenated into one stream,
which is then tiled the same way. For N below the median decode length
(~127) most tiles fall inside a single request; above that, tiles
increasingly span multiple (temporally adjacent) requests -- the plot
shades and labels that region.
"""
from __future__ import annotations

import argparse
import csv
import os

import numpy as np

NUM_LAYERS = 48
NUM_EXPERTS = 128
TOP_K = 8
TOTAL_SLOTS = NUM_LAYERS * NUM_EXPERTS

POPCOUNT_TABLE = np.array([bin(x).count("1") for x in range(256)], dtype=np.uint16)


def pack_segment(ids_seg: np.ndarray) -> np.ndarray:
    """(S, L, K) uint8 expert ids -> (S, L, 16) uint8 bitmask over 128 experts."""
    S = ids_seg.shape[0]
    if S == 0:
        return np.zeros((0, NUM_LAYERS, NUM_EXPERTS // 8), dtype=np.uint8)
    onehot = np.zeros((S, NUM_LAYERS, NUM_EXPERTS), dtype=bool)
    onehot[
        np.arange(S)[:, None, None],
        np.arange(NUM_LAYERS)[None, :, None],
        ids_seg,
    ] = True
    return np.packbits(onehot, axis=-1)


def tile_unique_counts(packed: np.ndarray, N: int) -> np.ndarray | None:
    """packed: (S, L, 16) uint8 -> (n_tiles, L) uint16 unique-expert counts."""
    S = packed.shape[0]
    n = S // N
    if n == 0:
        return None
    view = packed[: n * N].reshape(n, N, NUM_LAYERS, NUM_EXPERTS // 8)
    reduced = np.bitwise_or.reduce(view, axis=1)  # (n, L, 16)
    return POPCOUNT_TABLE[reduced].sum(axis=-1)  # (n, L)


def summarize(counts_by_layer: np.ndarray, N: int) -> dict:
    """counts_by_layer: (n_windows, L) uint16 -> summary dict for one N."""
    n_windows = counts_by_layer.shape[0]
    layer_mean_pct = counts_by_layer.mean(axis=0) / NUM_EXPERTS * 100.0  # (L,)
    mean_pct = float(layer_mean_pct.mean())
    p10 = float(np.percentile(layer_mean_pct, 10))
    p50 = float(np.percentile(layer_mean_pct, 50))
    p90 = float(np.percentile(layer_mean_pct, 90))
    total_pairs_per_window = counts_by_layer.sum(axis=1).astype(np.float64)  # (n,)
    unique_per_token = float(total_pairs_per_window.mean() / (TOP_K * NUM_LAYERS * N))
    return {
        "N": N,
        "n_windows": n_windows,
        "mean_pct": mean_pct,
        "p10_pct": p10,
        "p50_pct": p50,
        "p90_pct": p90,
        "unique_per_token": unique_per_token,
        "layer_mean_pct": layer_mean_pct,
    }


def compute_series(packed_all, segments, Ns):
    """segments: list of (start, end) row ranges (already in the desired
    concatenation order). Returns {N: summary_dict}, n_requests_used."""
    results = {N: [] for N in Ns}
    n_requests_used = {N: 0 for N in Ns}
    for start, end in segments:
        seg = packed_all[start:end]
        for N in Ns:
            counts = tile_unique_counts(seg, N)
            if counts is not None:
                results[N].append(counts)
                n_requests_used[N] += 1
    summaries = {}
    for N in Ns:
        if results[N]:
            counts_by_layer = np.concatenate(results[N], axis=0)
            summaries[N] = summarize(counts_by_layer, N)
            summaries[N]["n_requests"] = n_requests_used[N]
    return summaries


def random_routing_baseline(N: int) -> float:
    """Expected coverage % per layer if each token picks 8/128 experts uniformly
    at random, independent across tokens: 1 - (1 - 8/128)^N."""
    p_miss_one_token = 1.0 - TOP_K / NUM_EXPERTS
    return 100.0 * (1.0 - p_miss_one_token**N)


def write_csv(path, summaries, Ns):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["N", "n_windows", "n_requests", "mean_pct", "p10_pct", "p50_pct",
             "p90_pct", "unique_per_token", "random_baseline_pct"]
        )
        for N in Ns:
            s = summaries.get(N)
            if s is None:
                continue
            w.writerow(
                [N, s["n_windows"], s["n_requests"], f"{s['mean_pct']:.4f}",
                 f"{s['p10_pct']:.4f}", f"{s['p50_pct']:.4f}", f"{s['p90_pct']:.4f}",
                 f"{s['unique_per_token']:.6f}", f"{random_routing_baseline(N):.4f}"]
            )


def write_per_layer_csv(path, summaries, Ns):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["N", "layer", "mean_pct"])
        for N in Ns:
            s = summaries.get(N)
            if s is None:
                continue
            for layer, pct in enumerate(s["layer_mean_pct"]):
                w.writerow([N, layer, f"{pct:.4f}"])


def make_plot(summaries, Ns, title, out_png, out_pdf, shade_from=None):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as mticker

    xs = [N for N in Ns if N in summaries]
    means = [summaries[N]["mean_pct"] for N in xs]
    p10 = [summaries[N]["p10_pct"] for N in xs]
    p90 = [summaries[N]["p90_pct"] for N in xs]
    baseline = [random_routing_baseline(N) for N in xs]
    nwins = [summaries[N]["n_windows"] for N in xs]

    # Reference palette (dataviz skill): categorical slot 1 = blue.
    color_line = "#2a78d6"
    color_band = "#b7d3f6"
    color_ref = "#898781"  # muted ink
    color_text_secondary = "#52514e"
    color_grid = "#e1e0d9"

    fig, ax = plt.subplots(figsize=(8, 5.5), dpi=200)
    ax.set_facecolor("#fcfcfb")
    fig.patch.set_facecolor("#fcfcfb")

    if shade_from is not None:
        ax.axvspan(shade_from, max(xs), color="#f0efec", zorder=0)

    ax.fill_between(xs, p10, p90, color=color_band, alpha=0.6, linewidth=0,
                     label="p10-p90 across 48 layers", zorder=2)
    ax.plot(xs, means, color=color_line, linewidth=2, marker="o", markersize=4,
             label="measured mean coverage", zorder=3)
    ax.plot(xs, baseline, color=color_ref, linewidth=1.5, linestyle="--",
             label="uniform-random routing (1-(1-8/128)^N)", zorder=3)

    ax.set_xscale("log", base=2)
    ax.set_xticks(xs)
    ax.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax.set_ylim(0, 100)
    ax.set_xlabel("tokens in window (N)", color=color_text_secondary)
    ax.set_ylabel("% of experts touched (unique (layer, expert) / 6144)",
                   color=color_text_secondary)
    ax.set_title(title, color="#0b0b0b", fontsize=13, fontweight="bold")
    ax.grid(True, which="both", color=color_grid, linewidth=0.6, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#c3c2b7")
    ax.tick_params(colors=color_text_secondary)
    ax.legend(loc="lower right", frameon=False, fontsize=9)

    for x, y, n in zip(xs, means, nwins):
        ax.annotate(f"n={n}", (x, y), textcoords="offset points", xytext=(0, 8),
                    fontsize=6.5, color=color_text_secondary, ha="center")

    if shade_from is not None:
        ax.annotate("pooled across requests", xy=(shade_from, 96),
                    fontsize=8, color=color_text_secondary, ha="left")

    fig.tight_layout()
    fig.savefig(out_png, facecolor=fig.get_facecolor())
    fig.savefig(out_pdf, facecolor=fig.get_facecolor())
    plt.close(fig)


def make_heatmap(summaries, Ns, title, out_png):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xs = [N for N in Ns if N in summaries]
    mat = np.stack([summaries[N]["layer_mean_pct"] for N in xs], axis=0)  # (len(xs), 48)

    fig, ax = plt.subplots(figsize=(8, 6), dpi=200)
    im = ax.imshow(mat.T, aspect="auto", origin="lower", cmap="Blues",
                    vmin=0, vmax=100,
                    extent=(-0.5, len(xs) - 0.5, -0.5, NUM_LAYERS - 0.5))
    ax.set_xticks(range(len(xs)))
    ax.set_xticklabels(xs)
    ax.set_xlabel("tokens in window (N)")
    ax.set_ylabel("MoE layer")
    ax.set_title(title, fontsize=12, fontweight="bold")
    cbar = fig.colorbar(im, ax=ax)
    cbar.set_label("% experts touched")
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def verify(packed_all, index, prefill_summaries, decode_summaries):
    print("[verify] running sanity checks...")

    # 1. geometry
    assert packed_all.dtype == np.uint8
    total_rows = int(index["row_end"][-1])
    assert packed_all.shape[0] == total_rows, (packed_all.shape[0], total_rows)
    total_prefill = int(index["prompt_len"].sum())
    total_decode = int(index["n_decode"].sum())
    assert total_prefill + total_decode == total_rows
    print(f"  geometry OK: {total_rows} rows = {total_prefill} prefill + "
          f"{total_decode} decode")

    # 2. anchor at N=1: exactly 6.25%, zero variance
    for name, summaries in [("prefill", prefill_summaries), ("decode", decode_summaries)]:
        s1 = summaries.get(1)
        if s1 is None:
            print(f"  [WARN] no N=1 windows for {name}")
            continue
        lm = s1["layer_mean_pct"]
        assert np.allclose(lm, 6.25, atol=1e-6), (name, lm.min(), lm.max())
        print(f"  {name} N=1 anchor OK: mean={s1['mean_pct']:.4f}% "
              f"(expect 6.25%, exactly TOP_K/NUM_EXPERTS)")

    # 3. monotonicity in N
    for name, summaries in [("prefill", prefill_summaries), ("decode", decode_summaries)]:
        Ns_sorted = sorted(summaries.keys())
        means = [summaries[N]["mean_pct"] for N in Ns_sorted]
        non_decreasing = all(b >= a - 1e-9 for a, b in zip(means, means[1:]))
        assert non_decreasing, (name, list(zip(Ns_sorted, means)))
        print(f"  {name} monotonic in N: OK ({Ns_sorted[0]}->{Ns_sorted[-1]}, "
              f"{means[0]:.2f}%->{means[-1]:.2f}%)")

    # 4. cross-check bitmask/popcount vs plain python set() on one mid-size request
    mid = np.argsort(np.abs(index["prompt_len"] - np.median(index["prompt_len"])))[0]
    row = index[mid]
    start, plen = int(row["row_start"]), int(row["prompt_len"])
    ids_slice_path = _global_ids_path[0]
    ids_all = np.load(ids_slice_path, mmap_mode="r")
    seg = np.asarray(ids_all[start:start + plen])
    N_check = min(16, plen)
    n_tiles = plen // N_check
    packed_seg = pack_segment(seg)
    fast_counts = tile_unique_counts(packed_seg, N_check)
    ok = True
    for t in range(min(n_tiles, 20)):
        tile = seg[t * N_check:(t + 1) * N_check]
        for layer in range(NUM_LAYERS):
            ref = len(set(tile[:, layer, :].ravel().tolist()))
            if ref != int(fast_counts[t, layer]):
                ok = False
                print(f"  [FAIL] tile {t} layer {layer}: set()={ref} "
                      f"popcount={fast_counts[t, layer]}")
    assert ok
    print(f"  bitmask/popcount cross-check vs set() OK "
          f"(request {row['request_id']}, prompt_len={plen}, N={N_check}, "
          f"{min(n_tiles, 20)} tiles x {NUM_LAYERS} layers)")

    # 5. split sanity: has_dup_iterno files still have consistent row accounting
    dup_rows = index[index["has_dup_iterno"] == 1]
    print(f"  {len(dup_rows)} requests flagged has_dup_iterno=1; "
          f"row accounting already verified globally in check 1")

    print("[verify] all checks passed.")


_global_ids_path = [None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--data-dir",
        default="/export3/obasit/ClusterMoE/qwen3_coder/analysis/expert_coverage",
    )
    ap.add_argument("--skip-verify", action="store_true")
    args = ap.parse_args()

    ids_path = os.path.join(args.data_dir, "expert_ids.u8.npy")
    idx_path = os.path.join(args.data_dir, "request_index.npz")
    _global_ids_path[0] = ids_path

    print(f"[coverage] loading {ids_path} (mmap) and {idx_path}")
    ids = np.load(ids_path, mmap_mode="r")
    index = np.load(idx_path)["index"]
    print(f"[coverage] {ids.shape[0]} tokens, {len(index)} requests")

    Ns_full = [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
    Ns_plot = [2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]

    print("[coverage] packing one-hot bitmasks per request...")
    packed_all = np.zeros((ids.shape[0], NUM_LAYERS, NUM_EXPERTS // 8), dtype=np.uint8)
    for row in index:
        start, end = int(row["row_start"]), int(row["row_end"])
        packed_all[start:end] = pack_segment(np.asarray(ids[start:end]))
    print(f"[coverage] packed_all: {packed_all.shape}, "
          f"{packed_all.nbytes / 1e6:.1f} MB")

    # --- Prefill: per-request tiling ---
    print("[coverage] computing prefill series...")
    prefill_segments = [
        (int(r["row_start"]), int(r["row_start"]) + int(r["prompt_len"]))
        for r in index if r["prompt_len"] > 0
    ]
    prefill_summaries = compute_series(packed_all, prefill_segments, Ns_full)

    # --- Decode: pooled, ordered by (session_ts, first_iter_no) ---
    print("[coverage] computing decode series (pooled, serving-order)...")
    decode_rows = [r for r in index if r["n_decode"] > 0]
    decode_rows.sort(key=lambda r: (str(r["session_ts"]), int(r["first_iter_no"])))
    decode_segments_src = [
        (int(r["row_start"]) + int(r["prompt_len"]), int(r["row_end"]))
        for r in decode_rows
    ]
    pooled_chunks = [packed_all[s:e] for s, e in decode_segments_src]
    pooled_decode = np.concatenate(pooled_chunks, axis=0) if pooled_chunks else \
        np.zeros((0, NUM_LAYERS, NUM_EXPERTS // 8), dtype=np.uint8)
    print(f"[coverage] pooled decode stream: {pooled_decode.shape[0]} tokens "
          f"from {len(decode_rows)} requests")
    # pooled_decode is a freshly concatenated array (not a packed_all slice),
    # so tile it directly instead of going through compute_series.
    decode_summaries = {}
    for N in Ns_full:
        counts = tile_unique_counts(pooled_decode, N)
        if counts is not None:
            s = summarize(counts, N)
            # n_requests: how many distinct requests contributed to the tokens
            # actually used (n*N of them)
            used = (pooled_decode.shape[0] // N) * N
            cum = np.cumsum([e - s2 for s2, e in decode_segments_src])
            n_req_used = int(np.searchsorted(cum, used, side="right")) + 1 if used > 0 else 0
            s["n_requests"] = min(n_req_used, len(decode_rows))
            decode_summaries[N] = s

    median_decode_len = int(np.median(index[index["n_decode"] > 0]["n_decode"])) \
        if (index["n_decode"] > 0).any() else None

    out_dir = args.data_dir
    write_csv(os.path.join(out_dir, "coverage_prefill.csv"), prefill_summaries, Ns_full)
    write_csv(os.path.join(out_dir, "coverage_decode.csv"), decode_summaries, Ns_full)
    write_per_layer_csv(os.path.join(out_dir, "coverage_per_layer_prefill.csv"),
                         prefill_summaries, Ns_full)
    write_per_layer_csv(os.path.join(out_dir, "coverage_per_layer_decode.csv"),
                         decode_summaries, Ns_full)
    print(f"[coverage] wrote CSVs to {out_dir}")

    make_plot(
        prefill_summaries, Ns_plot,
        "Unique expert coverage vs. tokens processed -- PREFILL\n"
        "Qwen3-Coder-30B-A3B, 48 layers x 128 experts, top-8",
        os.path.join(out_dir, "coverage_prefill.png"),
        os.path.join(out_dir, "coverage_prefill.pdf"),
    )
    make_plot(
        decode_summaries, Ns_plot,
        "Unique expert coverage vs. tokens processed -- DECODE (pooled)\n"
        "Qwen3-Coder-30B-A3B, 48 layers x 128 experts, top-8",
        os.path.join(out_dir, "coverage_decode.png"),
        os.path.join(out_dir, "coverage_decode.pdf"),
        shade_from=median_decode_len,
    )
    make_heatmap(prefill_summaries, Ns_plot, "Per-layer expert coverage -- PREFILL",
                 os.path.join(out_dir, "coverage_prefill_heatmap.png"))
    make_heatmap(decode_summaries, Ns_plot, "Per-layer expert coverage -- DECODE (pooled)",
                 os.path.join(out_dir, "coverage_decode_heatmap.png"))
    print(f"[coverage] wrote plots to {out_dir}")

    if not args.skip_verify:
        verify(packed_all, index, prefill_summaries, decode_summaries)


if __name__ == "__main__":
    main()
