# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
TxpuPlatform: a fake/simulated device that routes all custom-op dispatch
to the CUDA kernels, exactly like a real GPU would.

Activate by setting the environment variable:
    VLLM_TXPU_DRY_RUN=1

The platform also installs the op_tracer so every kernel call is logged
in the optrace format instead of actually executing.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from vllm.logger import init_logger

from .interface import DeviceCapability, Platform, PlatformEnum

if TYPE_CHECKING:
    from vllm.config import VllmConfig

logger = init_logger(__name__)


class TxpuPlatform(Platform):
    _enum = PlatformEnum.TXPU

    # Pretend to be a CUDA device so PyTorch dispatch resolves to CUDA kernels
    device_name: str = "txpu"
    device_type: str = "cuda"
    dispatch_key: str = "CUDA"

    # Reuse CUDA dist/ray settings so multi-process setups still work
    ray_device_key: str = "GPU"
    dist_backend: str = "nccl"
    device_control_env_var: str = "CUDA_VISIBLE_DEVICES"

    # ------------------------------------------------------------------ #
    # Platform identity – make is_cuda_alike() return True so that
    # CustomOp.dispatch_forward() picks forward_cuda for every op.
    # ------------------------------------------------------------------ #
    def is_cuda(self) -> bool:
        return False

    def is_cuda_alike(self) -> bool:
        return True

    def is_txpu(self) -> bool:
        return True

    # ------------------------------------------------------------------ #
    # Device capability – report SM 8.0 (Ampere) so capability checks pass
    # ------------------------------------------------------------------ #
    @classmethod
    def get_device_capability(cls, device_id: int = 0) -> DeviceCapability:
        return DeviceCapability(major=8, minor=0)

    @classmethod
    def has_device_capability(
        cls,
        capability: tuple[int, int] | int,
        device_id: int = 0,
    ) -> bool:
        cap = cls.get_device_capability(device_id)
        if isinstance(capability, int):
            return cap.major * 10 + cap.minor >= capability
        return (cap.major, cap.minor) >= capability

    @classmethod
    def get_device_name(cls, device_id: int = 0) -> str:
        return "TXPU Simulated Device"

    @classmethod
    def get_device_total_memory(cls, device_id: int = 0) -> int:
        # Report the real GPU memory if CUDA is available, else 80 GB
        if torch.cuda.is_available():
            return torch.cuda.get_device_properties(device_id).total_memory
        return 80 * 1024 ** 3

    @classmethod
    def device_count(cls) -> int:
        if torch.cuda.is_available():
            return torch.cuda.device_count()
        return 1

    @classmethod
    def get_current_memory_usage(
        cls, device: torch.types.Device | None = None
    ) -> float:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            return torch.cuda.max_memory_allocated(device)
        return 0.0

    @classmethod
    def check_if_supports_dtype(cls, dtype: torch.dtype) -> None:
        if dtype == torch.bfloat16 and not cls.has_device_capability(80):
            raise ValueError(
                "Bfloat16 is only supported on devices with compute capability >= 8.0."
            )

    # ------------------------------------------------------------------ #
    # Worker / config – reuse the standard GPU worker
    # ------------------------------------------------------------------ #
    @classmethod
    def check_and_update_config(cls, vllm_config: VllmConfig) -> None:
        parallel_config = vllm_config.parallel_config
        if parallel_config.worker_cls == "auto":
            parallel_config.worker_cls = "vllm.v1.worker.gpu_worker.Worker"

    @classmethod
    def get_punica_wrapper(cls) -> str:
        return "vllm.lora.punica_wrapper.punica_gpu.PunicaWrapperGPU"

    @classmethod
    def get_device_communicator_cls(cls) -> str:
        return (
            "vllm.distributed.device_communicators"
            ".cuda_communicator.CudaCommunicator"
        )

    @classmethod
    def get_attn_backend_cls(
        cls,
        selected_backend,
        attn_selector_config,
        num_heads=None,
    ) -> str:
        # Inline CUDA backend selection to avoid importing cuda.py
        # (which does `import vllm._C` at module level)
        from vllm.v1.attention.backends.registry import AttentionBackendEnum
        from vllm.utils.torch_utils import is_quantized_kv_cache

        device_capability = cls.get_device_capability()
        assert device_capability is not None

        if selected_backend is not None:
            try:
                backend_class = selected_backend.get_class()
                invalid_reasons = backend_class.validate_configuration(
                    device_capability=device_capability,
                    **attn_selector_config._asdict(),
                )
            except ImportError:
                invalid_reasons = ["ImportError"]
            if invalid_reasons:
                raise ValueError(
                    f"Selected backend {selected_backend} is not valid: {invalid_reasons}"
                )
            return selected_backend.get_path()

        # Default priority list (same as CudaPlatformBase for SM 8.x)
        use_mla = attn_selector_config.use_mla
        if use_mla:
            backend_priorities = [
                AttentionBackendEnum.FLASH_ATTN_MLA,
                AttentionBackendEnum.FLASHMLA,
                AttentionBackendEnum.FLASHINFER_MLA,
                AttentionBackendEnum.TRITON_MLA,
                AttentionBackendEnum.FLASHMLA_SPARSE,
            ]
        else:
            backend_priorities = [
                AttentionBackendEnum.FLASH_ATTN,
                AttentionBackendEnum.FLASHINFER,
                AttentionBackendEnum.TRITON_ATTN,
                AttentionBackendEnum.FLEX_ATTENTION,
            ]

        for backend in backend_priorities:
            try:
                backend_class = backend.get_class()
                invalid_reasons = backend_class.validate_configuration(
                    device_capability=device_capability,
                    **attn_selector_config._asdict(),
                )
            except ImportError:
                invalid_reasons = ["ImportError"]
            if not invalid_reasons:
                return backend.get_path()

        raise ValueError("No valid attention backend found for TxpuPlatform.")

    @classmethod
    def num_compute_units(cls, device_id: int = 0) -> int:
        if torch.cuda.is_available():
            return torch.cuda.get_device_properties(device_id).multi_processor_count
        return 108  # A100 default

    @classmethod
    def get_device_uuid(cls, device_id: int = 0) -> str:
        if torch.cuda.is_available():
            return torch.cuda.get_device_properties(device_id).uuid.hex
        return "txpu-0000-0000-0000-000000000000"

    @classmethod
    def is_fully_connected(cls, device_ids: list[int]) -> bool:
        return True

    @classmethod
    def supports_fp8(cls) -> bool:
        return cls.has_device_capability(89)

    @classmethod
    def import_kernels(cls) -> None:
        # Import CUDA custom ops – same as CudaPlatform
        try:
            import vllm._C  # noqa: F401
        except ImportError as e:
            logger.warning("Failed to import vllm._C: %r", e)
        try:
            import vllm._C_stable_libtorch  # noqa: F401
        except ImportError:
            pass

        # Install the op tracer so kernels emit trace lines instead of running
        try:
            from vllm.op_tracer import install, install_aten_tracer, install_flash_attn_tracer
            install()
            install_aten_tracer()
            install_flash_attn_tracer()
        except Exception as e:
            logger.warning("op_tracer install failed: %r", e)
