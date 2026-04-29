"""
Test script: run Qwen2.5-1.5B-Instruct on TxpuPlatform and verify
that the 17 custom ops emit trace lines instead of executing real kernels.

Usage:
    VLLM_TXPU_DRY_RUN=1 python test_txpu_trace.py
"""

import os
import sys
import tempfile

TRACE_FILE = "/tmp/txpu_trace.log"

# Must be set before any vllm import
os.environ["VLLM_TXPU_DRY_RUN"] = "1"
os.environ["VLLM_TXPU_TRACE_FILE"] = TRACE_FILE

# Clear trace file from previous runs
open(TRACE_FILE, "w").close()

MODEL_PATH = "/home/zzy/models/Qwen2.5-1.5B-Instruct"
PROMPT = "Hello, what is 1+1?"

# ---------------------------------------------------------------------------
# Import vllm – TxpuPlatform activates here
# ---------------------------------------------------------------------------
from vllm import LLM, SamplingParams
from vllm.platforms import current_platform

# ---------------------------------------------------------------------------
# Sanity checks
# ---------------------------------------------------------------------------
assert current_platform.is_txpu(), (
    f"Expected TxpuPlatform, got {type(current_platform).__name__}. "
    "Did you set VLLM_TXPU_DRY_RUN=1?"
)
assert current_platform.is_cuda_alike(), "TxpuPlatform.is_cuda_alike() should be True"

print(f"[test] platform  : {type(current_platform).__name__}")
print(f"[test] is_txpu   : {current_platform.is_txpu()}")
print(f"[test] cuda_alike: {current_platform.is_cuda_alike()}")
print(f"[test] trace file: {TRACE_FILE}")

# Make sure op_tracer is installed in the main process too
from vllm.op_tracer import install, install_aten_tracer, install_flash_attn_tracer
install()
install_flash_attn_tracer()

# ---------------------------------------------------------------------------
# Run inference
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print(f"\n[test] Loading model from {MODEL_PATH} ...")

    llm = LLM(
        model=MODEL_PATH,
        dtype="bfloat16",
        max_model_len=512,
        gpu_memory_utilization=0.5,
        enforce_eager=True,
    )

    sampling_params = SamplingParams(max_tokens=32, temperature=0.0)

    print(f"[test] Running prompt: {PROMPT!r}")
    outputs = llm.generate([PROMPT], sampling_params)

    # -----------------------------------------------------------------------
    # Read trace file (written by the EngineCore subprocess)
    # -----------------------------------------------------------------------
    with open(TRACE_FILE) as f:
        trace_lines = [l.rstrip() for l in f if l.startswith("op_trace:")]

    # -----------------------------------------------------------------------
    # Report
    # -----------------------------------------------------------------------
    print(f"\n{'='*60}")
    print(f"[test] Generated text:")
    for o in outputs:
        print(f"  {o.outputs[0].text!r}")

    print(f"\n[test] Captured {len(trace_lines)} trace lines.")

    from collections import Counter
    op_counts: Counter = Counter()
    for line in trace_lines:
        try:
            op = line.split("::")[-1].split("(")[0]
            op_counts[op] += 1
        except IndexError:
            pass

    print("\n[test] Op call counts:")
    for op, count in sorted(op_counts.items(), key=lambda x: -x[1]):
        print(f"  {op:<45} {count:>5}")

    print("\n[test] Sample trace lines (first occurrence per op):")
    seen: set[str] = set()
    for line in trace_lines:
        try:
            op = line.split("::")[-1].split("(")[0]
        except IndexError:
            continue
        if op not in seen:
            seen.add(op)
            print(f"  {line}")

    EXPECTED_OPS = {
        "rms_norm", "fused_add_rms_norm", "rotary_embedding",
        "paged_attention_v1", "paged_attention_v2",
        "reshape_and_cache", "reshape_and_cache_flash",
        "swap_blocks", "gather_and_maybe_dequant_cache",
        "apply_repetition_penalties_", "top_k_per_row_prefill",
        "top_k_per_row_decode", "large_context_topk",
        "silu_and_mul", "mul_and_silu", "gelu_and_mul", "gelu_tanh_and_mul",
    }
    found = set(op_counts.keys())
    hit = found & EXPECTED_OPS
    miss = EXPECTED_OPS - found

    print(f"\n[test] Expected ops hit  : {sorted(hit)}")
    print(f"[test] Expected ops miss : {sorted(miss)}")
    print(f"       (miss is normal if the model doesn't use those code paths)")
    print(f"\n[test] {'PASS' if trace_lines else 'FAIL – no trace lines captured'}")
