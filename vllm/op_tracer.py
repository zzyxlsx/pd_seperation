"""
Intercept the 17 vLLM custom ops listed in VLLM_17_OPS_LOCATIONS.md and emit
trace lines in the optrace / pytorch-dry-run format:

  op_trace: A{pid}:{device_id}:{stream} {out} = torch.{ver}.{ns}::{op}({args})

Usage:
    from vllm.op_tracer import install, uninstall
    install()   # replaces CUDA dispatch – kernels do NOT execute
    ...
    uninstall() # restores original dispatch
"""

import os
import weakref
import torch

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

_pid = os.getpid()
_OPTRACE_VERSION = "A"

_DTYPE_MAP = {
    torch.float32:  "f32",
    torch.float:    "f32",
    torch.float16:  "f16",
    torch.half:     "f16",
    torch.bfloat16: "bf16",
    torch.uint8:    "u8",
    torch.int8:     "i8",
    torch.int16:    "i16",
    torch.int32:    "i32",
    torch.int:      "i32",
    torch.int64:    "i64",
    torch.long:     "i64",
    torch.bool:     "bool",
}

# Maps Python object id → stable integer id.
# Entries are removed when the tensor is GC'd, so a new tensor at the same
# address gets a fresh (higher) id rather than inheriting the old one.
_objid2idx: dict[int, int] = {}
_id_counter: list[int] = [0]


def _tensor_id(t: torch.Tensor) -> int:
    """Return a stable id tied to this Python object's lifetime.

    Same object  → same id (guaranteed by id(t) being stable while alive)
    New object at same address after GC → different id (weakref cleans up old entry)
    """
    ptr = id(t)
    if ptr in _objid2idx:
        return _objid2idx[ptr]
    new_id = _id_counter[0]
    _id_counter[0] += 1
    _objid2idx[ptr] = new_id
    # Remove the entry when t is garbage-collected so the address can't be reused
    try:
        weakref.finalize(t, _objid2idx.pop, ptr, None)
    except TypeError:
        # Some tensor subclasses are not weakly referenceable; leave entry as-is
        pass
    return new_id


def _fmt_dtype(dtype: torch.dtype) -> str:
    return _DTYPE_MAP.get(dtype, "custom")


def _fmt_tensor(t: torch.Tensor) -> str:
    """  %{id}:<{shape}x{dtype}>{strides}[+{offset}]  """
    tid = _tensor_id(t)
    shape_str = "x".join(str(d) for d in t.shape) if t.shape else ""
    dtype_str = _fmt_dtype(t.dtype)
    full_shape = f"{shape_str}x{dtype_str}" if shape_str else dtype_str
    strides_str = ", ".join(str(s) for s in t.stride())
    offset = t.storage_offset()
    suffix = f"+{offset}" if offset else ""
    return f"%{tid}:<{full_shape}>{{{strides_str}}}{suffix}"


def _fmt_arg(arg) -> str:
    if isinstance(arg, torch.Tensor):
        return _fmt_tensor(arg)
    if arg is None:
        return "None:NoneType"
    if isinstance(arg, bool):
        return f"{str(arg).lower()}:bool"
    if isinstance(arg, int):
        return f"{arg}:int"
    if isinstance(arg, float):
        return f"{arg}:float"
    if isinstance(arg, str):
        return f"{arg}:str"
    # fallback – sanitise special chars that confuse the optrace parser
    val = str(arg)
    for ch in (":", " ", "<", ">", "{", "}", ".", "x"):
        val = val.replace(ch, "_")
    return f"{val}:{type(arg).__name__}"


def _pt_version() -> str:
    parts = torch.__version__.split(".")
    major, minor = parts[0], parts[1]
    patch = parts[2].split("+")[0]
    digits = ""
    for c in patch:
        if c.isdigit():
            digits += c
        else:
            break
    return f"{major}_{minor}_{digits}"


_PT_VER = _pt_version()


_trace_file = os.environ.get("VLLM_TXPU_TRACE_FILE", "")
_trace_fh = None  # opened lazily on first emit


def _get_trace_fh():
    global _trace_fh
    if _trace_fh is None and _trace_file:
        _trace_fh = open(_trace_file, "a", buffering=1)  # line-buffered
    return _trace_fh


def _device_and_stream(*tensors) -> tuple[int, int]:
    device_id = 100
    for t in tensors:
        if isinstance(t, torch.Tensor) and t.device.type == "cuda":
            device_id = t.device.index or 0
            break
    stream = 0
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        try:
            stream = torch.cuda.current_stream().cuda_stream
        except Exception:
            pass
    return device_id, stream


def _collect_tensors(args: list) -> list[torch.Tensor]:
    """Recursively collect all tensors from args (handles nested lists)."""
    result = []
    for a in args:
        if isinstance(a, torch.Tensor):
            result.append(a)
        elif isinstance(a, (list, tuple)):
            result.extend(_collect_tensors(list(a)))
    return result


def _emit(ns: str, op: str, out_tensor: torch.Tensor, args: list) -> None:
    # Pre-assign IDs in a deterministic order: out first, then args left-to-right.
    # This ensures the output tensor always gets the lowest ID among new tensors
    # in this call, and args are numbered in the order they appear.
    _tensor_id(out_tensor)
    for t in _collect_tensors(args):
        _tensor_id(t)

    device_id, stream = _device_and_stream(out_tensor, *args)
    out_str = _fmt_tensor(out_tensor)
    args_str = ", ".join(_fmt_arg(a) for a in args)
    line = (
        f"op_trace: {_OPTRACE_VERSION}{_pid}:{device_id}:{stream} "
        f"{out_str} = torch.{_PT_VER}.{ns}::{op}({args_str}) \n"
    )
    fh = _get_trace_fh()
    if fh:
        fh.write(line)
    else:
        print(line, end="")


# ---------------------------------------------------------------------------
# fake kernels – one per op
# The first tensor argument that receives the result is used as "out".
# For in-place ops (rms_norm, fused_add_rms_norm, etc.) that is the first arg.
# ---------------------------------------------------------------------------

# --- _C namespace ---

def _fake_paged_attention_v1(out, query, key_cache, value_cache,
                              num_kv_heads, scale, block_tables, seq_lens,
                              block_size, max_seq_len, alibi_slopes,
                              kv_cache_dtype, k_scale, v_scale, tp_rank,
                              blocksparse_local_blocks, blocksparse_vert_stride,
                              blocksparse_block_size, blocksparse_head_sliding_step):
    _emit("_C", "paged_attention_v1", out,
          [out, query, key_cache, value_cache, num_kv_heads, scale,
           block_tables, seq_lens, block_size, max_seq_len, alibi_slopes,
           kv_cache_dtype, k_scale, v_scale, tp_rank,
           blocksparse_local_blocks, blocksparse_vert_stride,
           blocksparse_block_size, blocksparse_head_sliding_step])


def _fake_paged_attention_v2(out, exp_sums, max_logits, tmp_out,
                              query, key_cache, value_cache,
                              num_kv_heads, scale, block_tables, seq_lens,
                              block_size, max_seq_len, alibi_slopes,
                              kv_cache_dtype, k_scale, v_scale, tp_rank,
                              blocksparse_local_blocks, blocksparse_vert_stride,
                              blocksparse_block_size, blocksparse_head_sliding_step):
    _emit("_C", "paged_attention_v2", out,
          [out, exp_sums, max_logits, tmp_out, query, key_cache, value_cache,
           num_kv_heads, scale, block_tables, seq_lens, block_size, max_seq_len,
           alibi_slopes, kv_cache_dtype, k_scale, v_scale, tp_rank,
           blocksparse_local_blocks, blocksparse_vert_stride,
           blocksparse_block_size, blocksparse_head_sliding_step])


def _fake_rms_norm(out, input, weight, epsilon):
    _emit("_C", "rms_norm", out, [out, input, weight, epsilon])


def _fake_fused_add_rms_norm(input, residual, weight, epsilon):
    # in-place: result written into input
    _emit("_C", "fused_add_rms_norm", input, [input, residual, weight, epsilon])


def _fake_rotary_embedding(positions, query, key, head_size, cos_sin_cache, is_neox):
    # in-place on query
    _emit("_C", "rotary_embedding", query,
          [positions, query, key, head_size, cos_sin_cache, is_neox])


def _fake_silu_and_mul(out, input):
    _emit("_C", "silu_and_mul", out, [out, input])


def _fake_mul_and_silu(out, input):
    _emit("_C", "mul_and_silu", out, [out, input])


def _fake_gelu_and_mul(out, input):
    _emit("_C", "gelu_and_mul", out, [out, input])


def _fake_gelu_tanh_and_mul(out, input):
    _emit("_C", "gelu_tanh_and_mul", out, [out, input])


def _fake_apply_repetition_penalties_(logits, prompt_mask, output_mask,
                                       repetition_penalties):
    # in-place on logits
    _emit("_C", "apply_repetition_penalties_", logits,
          [logits, prompt_mask, output_mask, repetition_penalties])


def _fake_top_k_per_row_prefill(logits, cu_seqlen_ks, cu_seqlen_ke,
                                 topk_indices, num_rows,
                                 stride0, stride1, topk_tokens):
    _emit("_C", "top_k_per_row_prefill", topk_indices,
          [logits, cu_seqlen_ks, cu_seqlen_ke, topk_indices,
           num_rows, stride0, stride1, topk_tokens])


def _fake_top_k_per_row_decode(logits, next_n, seq_lens, topk_indices,
                                num_rows, stride0, stride1, topk_tokens):
    _emit("_C", "top_k_per_row_decode", topk_indices,
          [logits, next_n, seq_lens, topk_indices,
           num_rows, stride0, stride1, topk_tokens])


def _fake_large_context_topk(logits, topk_indices, lengths, row_starts):
    _emit("_C", "large_context_topk", topk_indices,
          [logits, topk_indices, lengths, row_starts])


# --- _C_cache_ops namespace ---

def _fake_reshape_and_cache(key, value, key_cache, value_cache,
                             slot_mapping, kv_cache_dtype, k_scale, v_scale):
    _emit("_C_cache_ops", "reshape_and_cache", key_cache,
          [key, value, key_cache, value_cache,
           slot_mapping, kv_cache_dtype, k_scale, v_scale])


def _fake_reshape_and_cache_flash(key, value, key_cache, value_cache,
                                   slot_mapping, kv_cache_dtype, k_scale, v_scale):
    _emit("_C_cache_ops", "reshape_and_cache_flash", key_cache,
          [key, value, key_cache, value_cache,
           slot_mapping, kv_cache_dtype, k_scale, v_scale])


def _fake_swap_blocks(src, dst, block_size_in_bytes, block_mapping):
    _emit("_C_cache_ops", "swap_blocks", dst,
          [src, dst, block_size_in_bytes, block_mapping])


def _fake_gather_and_maybe_dequant_cache(src_cache, dst, block_table,
                                          cu_seq_lens, token_to_seq,
                                          num_tokens, kv_cache_dtype, scale,
                                          seq_starts=None):
    _emit("_C_cache_ops", "gather_and_maybe_dequant_cache", dst,
          [src_cache, dst, block_table, cu_seq_lens, token_to_seq,
           num_tokens, kv_cache_dtype, scale, seq_starts])


# ---------------------------------------------------------------------------
# install / uninstall
#
# Strategy: if _C.so loaded successfully, use "IMPL" to override existing
# CUDA dispatch.  If _C.so is unavailable (e.g. symbol mismatch), use "DEF"
# to register the schema ourselves, then "IMPL" to bind the fake kernel.
# This makes the tracer work even without a compiled vllm._C.
# ---------------------------------------------------------------------------

_libs: list[torch.library.Library] = []

# (namespace, schema_str, op_name, fake_fn)
# schema_str is the full ATen schema used when we need to DEF it ourselves.
_OPS = [
    ("_C",
     "paged_attention_v1(Tensor! out, Tensor query, Tensor key_cache,"
     " Tensor value_cache, int num_kv_heads, float scale,"
     " Tensor block_tables, Tensor seq_lens, int block_size,"
     " int max_seq_len, Tensor? alibi_slopes,"
     " str kv_cache_dtype, Tensor k_scale, Tensor v_scale,"
     " int tp_rank, int blocksparse_local_blocks,"
     " int blocksparse_vert_stride, int blocksparse_block_size,"
     " int blocksparse_head_sliding_step) -> ()",
     _fake_paged_attention_v1),

    ("_C",
     "paged_attention_v2(Tensor! out, Tensor! exp_sums, Tensor! max_logits,"
     " Tensor! tmp_out, Tensor query, Tensor key_cache,"
     " Tensor value_cache, int num_kv_heads, float scale,"
     " Tensor block_tables, Tensor seq_lens, int block_size,"
     " int max_seq_len, Tensor? alibi_slopes,"
     " str kv_cache_dtype, Tensor k_scale, Tensor v_scale,"
     " int tp_rank, int blocksparse_local_blocks,"
     " int blocksparse_vert_stride, int blocksparse_block_size,"
     " int blocksparse_head_sliding_step) -> ()",
     _fake_paged_attention_v2),

    ("_C",
     "rms_norm(Tensor! result, Tensor input, Tensor weight, float epsilon) -> ()",
     _fake_rms_norm),

    ("_C",
     "fused_add_rms_norm(Tensor! input, Tensor! residual, Tensor weight, float epsilon) -> ()",
     _fake_fused_add_rms_norm),

    ("_C",
     "rotary_embedding(Tensor positions, Tensor! query, Tensor? key,"
     " int head_size, Tensor cos_sin_cache, bool is_neox) -> ()",
     _fake_rotary_embedding),

    ("_C",
     "silu_and_mul(Tensor! result, Tensor input) -> ()",
     _fake_silu_and_mul),

    ("_C",
     "mul_and_silu(Tensor! out, Tensor input) -> ()",
     _fake_mul_and_silu),

    ("_C",
     "gelu_and_mul(Tensor! out, Tensor input) -> ()",
     _fake_gelu_and_mul),

    ("_C",
     "gelu_tanh_and_mul(Tensor! out, Tensor input) -> ()",
     _fake_gelu_tanh_and_mul),

    ("_C",
     "apply_repetition_penalties_(Tensor! logits, Tensor prompt_mask,"
     " Tensor output_mask, Tensor repetition_penalties) -> ()",
     _fake_apply_repetition_penalties_),

    ("_C",
     "top_k_per_row_prefill(Tensor logits, Tensor rowStarts, Tensor rowEnds,"
     " Tensor! indices, int numRows, int stride0, int stride1, int topK) -> ()",
     _fake_top_k_per_row_prefill),

    ("_C",
     "top_k_per_row_decode(Tensor logits, int next_n,"
     " Tensor seq_lens, Tensor! indices,"
     " int numRows, int stride0, int stride1, int topK) -> ()",
     _fake_top_k_per_row_decode),

    ("_C",
     "large_context_topk(Tensor score, Tensor indices, Tensor lengths,"
     " Tensor? row_starts_opt) -> ()",
     _fake_large_context_topk),

    ("_C_cache_ops",
     "reshape_and_cache(Tensor key, Tensor value,"
     " Tensor! key_cache, Tensor! value_cache,"
     " Tensor slot_mapping, str kv_cache_dtype,"
     " Tensor k_scale, Tensor v_scale) -> ()",
     _fake_reshape_and_cache),

    ("_C_cache_ops",
     "reshape_and_cache_flash(Tensor key, Tensor value,"
     " Tensor! key_cache, Tensor! value_cache,"
     " Tensor slot_mapping, str kv_cache_dtype,"
     " Tensor k_scale, Tensor v_scale) -> ()",
     _fake_reshape_and_cache_flash),

    ("_C_cache_ops",
     "swap_blocks(Tensor src, Tensor! dst,"
     " int block_size_in_bytes, Tensor block_mapping) -> ()",
     _fake_swap_blocks),

    ("_C_cache_ops",
     "gather_and_maybe_dequant_cache(Tensor src_cache, Tensor! dst,"
     " Tensor block_table, Tensor cu_seq_lens,"
     " Tensor token_to_seq, int num_tokens,"
     " str kv_cache_dtype, Tensor scale, Tensor? seq_starts) -> ()",
     _fake_gather_and_maybe_dequant_cache),
]


def _op_already_registered(ns: str, op_name: str) -> bool:
    """Check if the op schema is already in the torch registry."""
    try:
        ns_obj = getattr(torch.ops, ns)
        return hasattr(ns_obj, op_name)
    except Exception:
        return False


def install() -> None:
    """Register schema (if needed) and bind fake CUDA kernels for all 17 ops."""
    if _libs:
        return

    # One DEF lib per namespace (PyTorch only allows one DEF per namespace)
    def_libs: dict[str, torch.library.Library] = {}

    for ns, schema, fn in _OPS:
        op_name = schema.split("(")[0]

        if _op_already_registered(ns, op_name):
            # Schema exists (real .so loaded) – override CUDA dispatch
            impl_lib = torch.library.Library(ns, "IMPL")
            impl_lib.impl(op_name, fn, "CUDA")
            _libs.append(impl_lib)
        else:
            # Schema missing (e.g. _C.so failed to load on txpu dry-run).
            # Register with CompositeExplicitAutograd so the fake kernel fires
            # regardless of device/dispatch-key (CUDA, CPU, Meta, etc.).
            if ns not in def_libs:
                def_libs[ns] = torch.library.Library(ns, "DEF")
                _libs.append(def_libs[ns])
            def_libs[ns].define(schema)
            impl_lib = torch.library.Library(ns, "IMPL")
            impl_lib.impl(op_name, fn, "CompositeExplicitAutograd")
            _libs.append(impl_lib)

    print(f"[op_tracer] installed {len(_OPS)} ops (pid={_pid})")


def uninstall() -> None:
    """Restore original dispatch by releasing all Library objects."""
    if not _libs:
        return
    _libs.clear()
    print("[op_tracer] uninstalled")


# ---------------------------------------------------------------------------
# ATen-level tracer via TorchDispatchMode
#
# Intercepts PyTorch native ops (embedding, add, linear, view, etc.) that
# don't go through torch.ops._C.  Only ops in ATEN_OPS_FILTER are recorded
# to avoid flooding the trace with every internal ATen call.
# ---------------------------------------------------------------------------

# Op name suffixes to capture (matched against func._schema.name, e.g.
# "aten::embedding", "aten::addmm", ...).
# Use the overload-stripped name (before the dot).
_ATEN_OPS_FILTER: set[str] = {
    # Embedding
    "aten::embedding",
    # Residual add
    "aten::add",
    "aten::add_",
    # Linear / GEMM  (F.linear lowers to addmm or mm)
    "aten::mm",
    "aten::addmm",
    "aten::linear",
    # View / reshape / layout ops
    "aten::view",
    "aten::reshape",
    "aten::transpose",
    "aten::permute",
    "aten::contiguous",
    # Index / gather
    "aten::index_select",
    "aten::gather",
    # Copy / cast
    "aten::copy_",
    "aten::to",
    # Softmax (attention score normalisation)
    "aten::softmax",
    "_softmax",
    # topk / sort (sampling)
    "aten::topk",
    "aten::sort",
}


def _aten_op_name(func) -> str:
    """Return 'aten::foo' stripping the overload suffix (e.g. '.Tensor')."""
    full = func._schema.name          # e.g. "aten::add.Tensor"
    return full.split(".")[0]         # → "aten::add"


def _fmt_aten_arg(arg) -> str:
    """Format a single ATen op argument in optrace style."""
    if isinstance(arg, torch.Tensor):
        return _fmt_tensor(arg)
    if arg is None:
        return "None:NoneType"
    if isinstance(arg, bool):
        return f"{str(arg).lower()}:bool"
    if isinstance(arg, int):
        return f"{arg}:int"
    if isinstance(arg, float):
        return f"{arg}:float"
    if isinstance(arg, str):
        return f"{arg}:str"
    if isinstance(arg, (list, tuple)):
        inner = ", ".join(_fmt_aten_arg(x) for x in arg)
        kind = "list" if isinstance(arg, list) else "tuple"
        return f"{kind}{{{inner}}}"
    val = str(arg)
    for ch in (":", " ", "<", ">", "{", "}", ".", "x"):
        val = val.replace(ch, "_")
    return f"{val}:{type(arg).__name__}"


def _emit_aten(func, outs, args, kwargs) -> None:
    """Emit one trace line for an ATen op."""
    # Pick the primary output tensor for the LHS
    if isinstance(outs, torch.Tensor):
        out_tensor = outs
    elif isinstance(outs, (list, tuple)):
        out_tensor = next((t for t in outs if isinstance(t, torch.Tensor)), None)
    else:
        out_tensor = None

    if out_tensor is None:
        # No tensor output – use first input tensor as anchor for device/stream
        out_tensor = next((a for a in args if isinstance(a, torch.Tensor)), None)
    if out_tensor is None:
        return  # nothing to anchor on, skip

    device_id, stream = _device_and_stream(out_tensor, *args)

    # Format LHS
    if isinstance(outs, torch.Tensor):
        lhs = _fmt_tensor(outs)
    elif isinstance(outs, (list, tuple)):
        parts = [_fmt_aten_arg(o) for o in outs]
        lhs = f"tuple{{{', '.join(parts)}}}"
    else:
        lhs = _fmt_aten_arg(outs)

    # Format args + kwargs
    all_args = list(args) + list((kwargs or {}).values())
    args_str = ", ".join(_fmt_aten_arg(a) for a in all_args)

    op_name = func._schema.name   # keep full name with overload
    line = (
        f"op_trace: {_OPTRACE_VERSION}{_pid}:{device_id}:{stream} "
        f"{lhs} = torch.{_PT_VER}.{op_name}({args_str}) \n"
    )
    fh = _get_trace_fh()
    if fh:
        fh.write(line)
    else:
        print(line, end="")


class AtenTraceMode(torch.utils._python_dispatch.TorchDispatchMode):
    """
    TorchDispatchMode that records ATen-level ops in optrace format.

    Only ops listed in _ATEN_OPS_FILTER are emitted; all ops are executed
    normally (this mode is observe-only, not a dry-run).

    Usage:
        mode = AtenTraceMode()
        mode.__enter__()
        # ... run model ...
        mode.__exit__(None, None, None)

    Or as a context manager:
        with AtenTraceMode():
            outputs = model(inputs)
    """

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        outs = func(*args, **kwargs)   # execute the real op

        op_name = _aten_op_name(func)
        if op_name in _ATEN_OPS_FILTER:
            _emit_aten(func, outs, args, kwargs)

        return outs


_aten_mode: AtenTraceMode | None = None


def install_aten_tracer() -> None:
    """Enter AtenTraceMode so ATen ops are traced alongside the _C ops."""
    global _aten_mode
    if _aten_mode is not None:
        return
    _aten_mode = AtenTraceMode()
    _aten_mode.__enter__()
    print(f"[op_tracer] AtenTraceMode installed (pid={_pid})")


def uninstall_aten_tracer() -> None:
    global _aten_mode
    if _aten_mode is None:
        return
    _aten_mode.__exit__(None, None, None)
    _aten_mode = None
    print("[op_tracer] AtenTraceMode uninstalled")


# ---------------------------------------------------------------------------
# flash_attn_varlen_func monkey-patch
#
# FlashAttention is a third-party package; its CUDA kernel bypasses both
# torch.ops._C and TorchDispatchMode.  We patch the function reference
# inside vllm.v1.attention.backends.flash_attn so every call is traced.
# The real kernel still executes (observe-only, same as AtenTraceMode).
# ---------------------------------------------------------------------------

_orig_flash_attn_varlen_func = None


def _traced_flash_attn_varlen_func(*args, **kwargs):
    import vllm.v1.attention.backends.flash_attn as _fa_mod
    real_fn = _orig_flash_attn_varlen_func
    out = real_fn(*args, **kwargs)

    # Build a representative tensor for device/stream info: prefer 'q' kwarg
    q = kwargs.get("q", args[0] if args else None)
    device_id, stream = _device_and_stream(q) if q is not None else (0, 0)

    # Format output
    if isinstance(out, torch.Tensor):
        lhs = _fmt_tensor(out)
    elif isinstance(out, (list, tuple)):
        lhs = "tuple{" + ", ".join(
            _fmt_tensor(t) if isinstance(t, torch.Tensor) else str(t)
            for t in out
        ) + "}"
    else:
        lhs = str(out)

    # Format key args: q, k, v shapes + a few scalar params
    def _fa(name, default=None):
        v = kwargs.get(name, default)
        if isinstance(v, torch.Tensor):
            return f"{name}={_fmt_tensor(v)}"
        if v is None:
            return f"{name}=None:NoneType"
        return f"{name}={v}:{type(v).__name__}"

    arg_parts = []
    for pos_name, pos_idx in [("q", 0), ("k", 1), ("v", 2)]:
        val = kwargs.get(pos_name, args[pos_idx] if len(args) > pos_idx else None)
        if isinstance(val, torch.Tensor):
            arg_parts.append(f"{pos_name}={_fmt_tensor(val)}")
        elif val is not None:
            arg_parts.append(f"{pos_name}={val}")
    for name in ("max_seqlen_q", "max_seqlen_k", "softmax_scale", "causal",
                 "fa_version"):
        arg_parts.append(_fa(name))

    # Annotate prefill vs decode based on max_seqlen_q
    max_seqlen_q = kwargs.get("max_seqlen_q", args[3] if len(args) > 3 else None)
    phase = "prefill" if (max_seqlen_q is not None and max_seqlen_q > 1) else "decode"

    args_str = ", ".join(arg_parts)
    line = (
        f"op_trace: {_OPTRACE_VERSION}{_pid}:{device_id}:{stream} "
        f"{lhs} = torch.{_PT_VER}.flash_attn::flash_attn_varlen_func({args_str})"
        f"  # {phase}\n"
    )
    fh = _get_trace_fh()
    if fh:
        fh.write(line)
    else:
        print(line, end="")

    return out


def install_flash_attn_tracer() -> None:
    """Monkey-patch flash_attn_varlen_func inside the vllm flash_attn backend."""
    global _orig_flash_attn_varlen_func
    if _orig_flash_attn_varlen_func is not None:
        return  # already installed

    try:
        import vllm.v1.attention.backends.flash_attn as _fa_mod
        if not hasattr(_fa_mod, "flash_attn_varlen_func"):
            print("[op_tracer] flash_attn_varlen_func not found in backend, skipping")
            return
        _orig_flash_attn_varlen_func = _fa_mod.flash_attn_varlen_func
        _fa_mod.flash_attn_varlen_func = _traced_flash_attn_varlen_func
        print(f"[op_tracer] flash_attn_varlen_func patched (pid={_pid})")
    except Exception as e:
        print(f"[op_tracer] flash_attn patch failed: {e}")


def uninstall_flash_attn_tracer() -> None:
    global _orig_flash_attn_varlen_func
    if _orig_flash_attn_varlen_func is None:
        return
    try:
        import vllm.v1.attention.backends.flash_attn as _fa_mod
        _fa_mod.flash_attn_varlen_func = _orig_flash_attn_varlen_func
    except Exception:
        pass
    _orig_flash_attn_varlen_func = None
    print("[op_tracer] flash_attn_varlen_func unpatched")
