# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""agents_horizon_opt_MTP 7H N1: build and load `ec_core.cpp`, the native
decode layer-step path of the expert cache (`VLLM_EC_NATIVE=1`).

Compiled on first use with the host C++ compiler against torch's bundled
pybind11 headers and the CUDA runtime torch itself loads (same soname, so one
runtime instance), and cached by source hash under `VLLM_EC_NATIVE_BUILD_DIR`
(default `~/.cache/vllm_ec_core`).
"""

from __future__ import annotations

import hashlib
import importlib.machinery
import importlib.util
import os
import subprocess
import sysconfig
from pathlib import Path
from types import ModuleType

_SRC = Path(__file__).with_name("ec_core.cpp")
_MODULE: ModuleType | None = None


def _cuda_runtime() -> tuple[Path, Path, str]:
    """(include dir, lib dir, linker arg) of the CUDA runtime torch uses."""
    import torch

    major = (torch.version.cuda or "").split(".")[0]
    import nvidia  # pip CUDA runtime (namespace package)

    for base in map(Path, nvidia.__path__):
        for sub in (f"cu{major}", "cuda_runtime"):
            inc, lib = base / sub / "include", base / sub / "lib"
            if (inc / "cuda_runtime_api.h").exists():
                so = sorted(lib.glob("libcudart.so*"))
                if so:
                    return inc, lib, f"-l:{so[0].name}"
    raise RuntimeError("ec_native: no CUDA runtime headers found next to torch")


def load() -> ModuleType:
    global _MODULE
    if _MODULE is not None:
        return _MODULE
    import torch

    inc, lib, link = _cuda_runtime()
    torch_inc = Path(torch.__file__).parent / "include"
    py_inc = sysconfig.get_paths()["include"]
    flags = ["-O3", "-std=c++17", "-shared", "-fPIC", "-fvisibility=hidden", "-ffp-contract=off",
             f"-I{torch_inc}", f"-I{py_inc}", f"-I{inc}"]
    tag = hashlib.sha256(
        _SRC.read_bytes() + " ".join(flags + [link]).encode()
    ).hexdigest()[:16]
    out_dir = Path(os.environ.get("VLLM_EC_NATIVE_BUILD_DIR",
                                  Path.home() / ".cache" / "vllm_ec_core"))
    out_dir.mkdir(parents=True, exist_ok=True)
    so = out_dir / f"_ec_core_{tag}{sysconfig.get_config_var('EXT_SUFFIX')}"
    if not so.exists():
        tmp = so.with_suffix(f".{os.getpid()}.tmp")
        cmd = [os.environ.get("CXX", "g++"), *flags, str(_SRC), "-o", str(tmp),
               f"-L{lib}", link, f"-Wl,-rpath,{lib}"]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        os.replace(tmp, so)
    loader = importlib.machinery.ExtensionFileLoader("_ec_core", str(so))
    spec = importlib.util.spec_from_file_location("_ec_core", so, loader=loader)
    assert spec is not None
    mod = importlib.util.module_from_spec(spec)
    loader.exec_module(mod)
    _MODULE = mod
    return mod
