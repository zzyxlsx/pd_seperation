# vLLM：17 个算子声明 & 定义位置一览（对应推理流水线）


| #   | 算子名（op）                          | 语义（对应你列表）                           | 声明/注册位置                                             | C++声明位置             | 定义/实现位置                                     |
| --- | -------------------------------- | ----------------------------------- | --------------------------------------------------- | ------------------- | ------------------------------------------- |
| 1   | `rms_norm`                       | RMSNorm                             | `vllm\csrc\torch_bindings.cpp`                      | `vllm\csrc\ops.h`   | `vllm\csrc\layernorm_kernels.cu`            |
| 2   | `fused_add_rms_norm`             | Residual Add + RMSNorm（融合）          | `vllm\csrc\torch_bindings.cpp`                      | `vllm\csrc\ops.h`   | `vllm\csrc\layernorm_kernels.cu`            |
| 3   | `rotary_embedding`               | RoPE                                | `vllm\csrc\torch_bindings.cpp`                      | `vllm\csrc\ops.h`   | `vllm\csrc\pos_encoding_kernels.cu`         |
| 4   | `paged_attention_v1`             | Attention（PagedAttention v1）        | `vllm\csrc\torch_bindings.cpp`                      | `vllm\csrc\ops.h`   | `vllm\csrc\attention\paged_attention_v1.cu` |
| 5   | `paged_attention_v2`             | Attention（PagedAttention v2）        | `vllm\csrc\torch_bindings.cpp`                      | `vllm\csrc\ops.h`   | `vllm\csrc\attention\paged_attention_v2.cu` |
| 6   | `reshape_and_cache`              | KV Cache 写入（reshape + cache）        | `vllm\csrc\torch_bindings.cpp`（在 `*_cache_ops` 子库里） | `vllm\csrc\cache.h` | `vllm\csrc\cache_kernels.cu`                |
| 7   | `reshape_and_cache_flash`        | KV Cache 写入（Flash/不同 layout）        | `vllm\csrc\torch_bindings.cpp`（`*_cache_ops`）       | `vllm\csrc\cache.h` | `vllm\csrc\cache_kernels.cu`                |
| 8   | `swap_blocks`                    | KV Cache block 交换/搬运（swap）          | `vllm\csrc\torch_bindings.cpp`（`*_cache_ops`）       | `vllm\csrc\cache.h` | `vllm\csrc\cache_kernels.cu`                |
| 9   | `gather_and_maybe_dequant_cache` | KV Cache gather +（可选）反量化            | `vllm\csrc\torch_bindings.cpp`（`*_cache_ops`）       | `vllm\csrc\cache.h` | `vllm\csrc\cache_kernels.cu`                |
| 10  | `apply_repetition_penalties_`    | Sampler：重复惩罚（in-place）              | `vllm\csrc\torch_bindings.cpp`                      | `vllm\csrc\ops.h`   | `vllm\csrc\sampler.cu`                      |
| 11  | `top_k_per_row_prefill`          | Sampler/TopK（prefill 场景）            | `vllm\csrc\torch_bindings.cpp`                      | `vllm\csrc\ops.h`   | `vllm\csrc\topk.cu`                         |
| 12  | `top_k_per_row_decode`           | Sampler/TopK（decode 场景）             | `vllm\csrc\torch_bindings.cpp`                      | `vllm\csrc\ops.h`   | `vllm\csrc\topk.cu`                         |
| 13  | `large_context_topk`             | 大上下文 topk（辅助 topk）                  | `vllm\csrc\torch_bindings.cpp`                      | `vllm\csrc\ops.h`   | `vllm\csrc\topk.cu`                         |
| 14  | `silu_and_mul`                   | MLP 激活：SiLU(x) * y（SwiGLU gating）   | `vllm\csrc\torch_bindings.cpp`                      | `vllm\csrc\ops.h`   | `vllm\csrc\activation_kernels.cu`           |
| 15  | `mul_and_silu`                   | MLP 激活：x * SiLU(y)（另一半做 SiLU）       | `vllm\csrc\torch_bindings.cpp`                      | `vllm\csrc\ops.h`   | `vllm\csrc\activation_kernels.cu`           |
| 16  | `gelu_and_mul`                   | MLP 激活：GELU(x) * y（GeGLU none）      | `vllm\csrc\torch_bindings.cpp`                      | `vllm\csrc\ops.h`   | `vllm\csrc\activation_kernels.cu`           |
| 17  | `gelu_tanh_and_mul`              | MLP 激活：GELU-tanh(x) * y（GeGLU tanh） | `vllm\csrc\torch_bindings.cpp`                      | `vllm\csrc\ops.h`   | `vllm\csrc\activation_kernels.cu`           |


## 其他推理链路常见算子


| 算子/模块                                                                                         | 语义                                       | 声明/入口位置                                            | 定义/实现位置                                                                                              |
| --------------------------------------------------------------------------------------------- | ---------------------------------------- | -------------------------------------------------- | ---------------------------------------------------------------------------------------------------- |
| `embedding`                                                                                   | Embedding lookup                         | PyTorch API：`torch.nn.functional.embedding`        | PyTorch/ATen 内置实现；vLLM 调用点：`vllm/vllm/model_executor/layers/vocab_parallel_embedding.py`             |
| `add` / `add_`                                                                                | Add / Residual connection                | PyTorch API：`torch.add` / `Tensor.add_`            | PyTorch/ATen 内置实现（vLLM 常见融合版本见 `fused_add_rms_norm`）                                                 |
| `bias_add`                                                                                    | Bias Add：`y = x + b`                     | PyTorch 张量广播加法                                     | PyTorch/ATen 内置实现                                                                                    |
| `linear`                                                                                      | Linear / GEMM                            | PyTorch API：`torch.nn.functional.linear`           | PyTorch/ATen 内置实现；vLLM 也有量化/优化 GEMM 自定义 op（见 `vllm/csrc/ops.h` 与 `vllm/csrc/torch_bindings.cpp`）     |
| `view` / `reshape` / `transpose` / `permute`                                                  | View/Reshape（不拷贝）/ 转置                    | PyTorch Tensor API                                 | PyTorch/ATen 内置实现                                                                                    |
| `index_select` / `gather`                                                                     | Index Select / Gather                    | PyTorch API：`torch.index_select` / `torch.gather`  | PyTorch/ATen 内置实现                                                                                    |
| `copy_` / `to` / `contiguous`                                                                 | Copy / dtype 转换 / contiguous             | PyTorch Tensor API                                 | PyTorch/ATen 内置实现                                                                                    |
| `fused_qk_norm_rope`                                                                          | QK Norm + RoPE（可选）                       | `vllm/csrc/torch_bindings.cpp` + `vllm/csrc/ops.h` | CUDA 实现：`vllm/csrc/layernorm_kernels.cu` + `vllm/csrc/pos_encoding_kernels.cu`（融合 kernel 逻辑集中在 csrc） |
| `static_scaled_fp8_quant` / `dynamic_scaled_fp8_quant` / `dynamic_per_token_scaled_fp8_quant` | FP8 quant（常用于 query_quant / kv_scale 相关） | `vllm/csrc/torch_bindings.cpp` + `vllm/csrc/ops.h` | CUDA 实现：`vllm/csrc/quantization/`*（入口与 kernel 分布于多个 .cu）                                             |
| `topk+topp`                                                                                   | top_k / top_p 采样（部分实现为 Triton）           | `vllm/vllm/v1/sample/ops/topk_topp_triton.py`      | Triton kernel / Python 调度：`vllm/vllm/v1/sample/ops/topk_topp_sampler.py`                             |
| `gumbel`                                                                                      | gumbel 采样（multinomial 相关）                | `vllm/vllm/v1/worker/gpu/sample/gumbel.py`         | Python 实现（GPU 张量运算）                                                                                  |


