#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""Build a tiny (8-layer, 8-expert) Qwen3-MoE checkpoint directory for fast
Phase-1 correctness testing of LayeredPrefillExecutor (see
equivalence_check.py). Reuses the real Qwen3-Coder-30B-A3B tokenizer files
(cheap, small) so vLLM's tokenizer loading path is untouched; only the
model config is shrunk. Loaded with `load_format="dummy"` (random weights,
no safetensors needed) so this never downloads or reads the real 30B
checkpoint.

Usage:
    python additional_stuff/layered_prefill/make_tiny_qwen3_moe.py \
        --tokenizer-source-dir /path/to/cached/Qwen3-Coder-30B-A3B/snapshot \
        --out-dir /tmp/tiny_qwen3_moe
"""

import argparse
import json
import shutil
from pathlib import Path

TINY_CONFIG = {
    "architectures": ["Qwen3MoeForCausalLM"],
    "attention_bias": False,
    "attention_dropout": 0.0,
    "bos_token_id": 151643,
    "decoder_sparse_step": 1,
    "eos_token_id": 151645,
    "head_dim": 32,
    "hidden_act": "silu",
    "hidden_size": 128,
    "initializer_range": 0.02,
    "intermediate_size": 256,
    "max_position_embeddings": 8192,
    "max_window_layers": 8,
    "mlp_only_layers": [],
    "model_type": "qwen3_moe",
    "moe_intermediate_size": 128,
    "norm_topk_prob": True,
    "num_attention_heads": 8,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "num_hidden_layers": 8,
    "num_key_value_heads": 2,
    "output_router_logits": False,
    "rms_norm_eps": 1e-06,
    "rope_scaling": None,
    "rope_theta": 10000000,
    "router_aux_loss_coef": 0.001,
    "sliding_window": None,
    "tie_word_embeddings": False,
    "torch_dtype": "bfloat16",
    "transformers_version": "4.57.6",
    "use_cache": True,
    "use_sliding_window": False,
    "vocab_size": 151936,
}

TOKENIZER_FILES = [
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.json",
    "merges.txt",
    "generation_config.json",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--tokenizer-source-dir",
        required=True,
        help="Directory containing the real Qwen3-Coder-30B-A3B tokenizer "
        "files (e.g. the HF hub cache snapshot dir).",
    )
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    src = Path(args.tokenizer_source_dir)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    for fname in TOKENIZER_FILES:
        src_file = src / fname
        if src_file.exists():
            shutil.copy(src_file, out / fname)
        else:
            print(f"warning: {src_file} not found, skipping")

    (out / "config.json").write_text(json.dumps(TINY_CONFIG, indent=2) + "\n")
    print(f"wrote tiny Qwen3-MoE config + tokenizer to {out}")


if __name__ == "__main__":
    main()
