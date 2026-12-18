#!/bin/bash
# Compile the standalone SM80 CUDA extension (native/sm80_nemochonk_ops.so)
# inside nemochonk-vllm:sm80 (~60s, zero vLLM recompilation).
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMG="${NEMOCHONK_IMAGE:-nemochonk-vllm:sm80}"

docker run --rm -i --entrypoint "" -v "$SCRIPT_DIR:/native" "$IMG" python3 - <<'EOF'
import subprocess, time
import torch.utils.cpp_extension as ext

inc = ext.include_paths(device_type="cuda")
lib = ext.library_paths(device_type="cuda")
py_inc = subprocess.check_output(["python3-config", "--includes"]).decode().split()
cmd = [
    "nvcc", "-O3", "-std=c++20", "--use_fast_math", "--expt-relaxed-constexpr",
    "-gencode=arch=compute_80,code=sm_80",
    "-Xcompiler", "-fPIC", "-shared",
    "-DTORCH_EXTENSION_NAME=sm80_nemochonk_ops",
    "-DTORCH_API_INCLUDE_EXTENSION_H",
    *[f"-I{p}" for p in inc],
    *py_inc,
    "/native/sm80_nemochonk_ops.cu",
    *[f"-L{p}" for p in lib],
    "-lc10", "-lc10_cuda", "-ltorch", "-ltorch_cpu", "-ltorch_cuda", "-ltorch_python",
    "-o", "/native/sm80_nemochonk_ops.so",
]
t0 = time.perf_counter()
subprocess.check_call(cmd)
print(f"Built /native/sm80_nemochonk_ops.so in {time.perf_counter()-t0:.2f}s")
EOF
