"""
用一个简单的两层 MLP 测试 op_tracer 的 trace 效果。
不依赖 vLLM 模型加载，直接手动调用 vLLM 自定义算子。

Usage:
    conda run -n vllm_env python test_simple_trace.py
"""

import os
import torch

TRACE_FILE = "/tmp/simple_trace.log"
os.environ["VLLM_TXPU_TRACE_FILE"] = TRACE_FILE
open(TRACE_FILE, "w").close()

# 安装 tracer → 注册假算子到 torch.ops._C / torch.ops._C_cache_ops
from vllm.op_tracer import install, install_aten_tracer
install()
install_aten_tracer()

# 通过 torch.ops 调用（不需要 import vllm._C）
_C = torch.ops._C
_C_cache_ops = torch.ops._C_cache_ops

# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------

def print_section(title: str):
    print(f"\n{'='*50}")
    print(f"  {title}")
    print('='*50)


def read_trace():
    with open(TRACE_FILE) as f:
        return [l.rstrip() for l in f if l.startswith("op_trace:")]


# ---------------------------------------------------------------------------
# 1. rms_norm
# ---------------------------------------------------------------------------
print_section("1. rms_norm")

seq_len, hidden = 4, 8
x = torch.randn(seq_len, hidden, dtype=torch.float16, device="cuda")
weight = torch.ones(hidden, dtype=torch.float16, device="cuda")
out = torch.empty_like(x)

_C.rms_norm(out, x, weight, 1e-6)
print(f"  input : {x.shape}  {x.dtype}")
print(f"  output: {out.shape}  {out.dtype}")

# ---------------------------------------------------------------------------
# 2. fused_add_rms_norm
# ---------------------------------------------------------------------------
print_section("2. fused_add_rms_norm")

residual = torch.randn(seq_len, hidden, dtype=torch.float16, device="cuda")
x2 = torch.randn(seq_len, hidden, dtype=torch.float16, device="cuda")
weight2 = torch.ones(hidden, dtype=torch.float16, device="cuda")

_C.fused_add_rms_norm(x2, residual, weight2, 1e-6)
print(f"  x2 (in-place): {x2.shape}")

# ---------------------------------------------------------------------------
# 3. rotary_embedding
# ---------------------------------------------------------------------------
print_section("3. rotary_embedding")

positions = torch.arange(seq_len, dtype=torch.long, device="cuda")
num_heads, num_kv_heads, head_dim = 2, 2, 8
qkv = torch.randn(seq_len, (num_heads + num_kv_heads) * head_dim,
                  dtype=torch.float16, device="cuda")
cos_sin_cache = torch.randn(32, head_dim, dtype=torch.float16, device="cuda")

_C.rotary_embedding(positions, qkv, qkv, head_dim, cos_sin_cache, True)
print(f"  qkv (in-place): {qkv.shape}")

# ---------------------------------------------------------------------------
# 4. silu_and_mul
# ---------------------------------------------------------------------------
print_section("4. silu_and_mul")

gate_up = torch.randn(seq_len, hidden * 2, dtype=torch.float16, device="cuda")
out_silu = torch.empty(seq_len, hidden, dtype=torch.float16, device="cuda")
_C.silu_and_mul(out_silu, gate_up)
print(f"  gate_up: {gate_up.shape}  →  out: {out_silu.shape}")

# ---------------------------------------------------------------------------
# 5. reshape_and_cache_flash
# ---------------------------------------------------------------------------
print_section("5. reshape_and_cache_flash")

num_blocks, block_size, num_kv_h, hd = 8, 16, 2, 8
key   = torch.randn(seq_len, num_kv_h, hd, dtype=torch.float16, device="cuda")
value = torch.randn(seq_len, num_kv_h, hd, dtype=torch.float16, device="cuda")
key_cache   = torch.zeros(num_blocks, block_size, num_kv_h, hd, dtype=torch.float16, device="cuda")
value_cache = torch.zeros(num_blocks, block_size, num_kv_h, hd, dtype=torch.float16, device="cuda")
slot_mapping = torch.arange(seq_len, dtype=torch.long, device="cuda")
k_scale = torch.tensor(1.0, device="cuda")
v_scale = torch.tensor(1.0, device="cuda")

_C_cache_ops.reshape_and_cache_flash(key, value, key_cache, value_cache,
                                      slot_mapping, "auto", k_scale, v_scale)
print(f"  key_cache shape: {key_cache.shape}")

# ---------------------------------------------------------------------------
# 5. ATen ops via AtenTraceMode (linear + view + add)
# ---------------------------------------------------------------------------
print_section("5. ATen ops (linear / view / add)")

W = torch.randn(16, 8, dtype=torch.float16, device="cuda")
b = torch.randn(16, dtype=torch.float16, device="cuda")
inp = torch.randn(4, 8, dtype=torch.float16, device="cuda")

y = torch.nn.functional.linear(inp, W, b)   # aten::linear
y2 = y.view(2, 2, 16)                        # aten::view
y3 = y2 + 1.0                                # aten::add
print(f"  linear: {inp.shape} → {y.shape}")
print(f"  view  : {y.shape} → {y2.shape}")
print(f"  add   : {y2.shape} → {y3.shape}")

# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
print_section("Trace summary")

lines = read_trace()
print(f"  Total trace lines: {len(lines)}")

from collections import Counter
op_counts: Counter = Counter()
for line in lines:
    op = line.split("::")[-1].split("(")[0]
    op_counts[op] += 1

print("\n  Op counts:")
for op, cnt in sorted(op_counts.items(), key=lambda x: -x[1]):
    print(f"    {op:<40} {cnt:>4}")

print("\n  All trace lines:")
for line in lines:
    print(f"    {line}")
