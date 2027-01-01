"""Gemma 4 Emma — Triple-compressed edge Gemma 4 (Pruning + LastKV + TurboQuant+ QAT)."""

from .inference import EmmaInferenceCache, EmmaInferenceEngine, GenerationResult, load_emma_bundle
from .lastkv import (
    DeepChunkKLDistillLoss,
    DualSubspaceAdapter,
    EmmaLastKVCausalLM,
    EmmaLastKVConfig,
    detect_global_attention_layers,
    merge_lse_2way,
    retrofit_emma_lastkv,
    sdpa_with_lse,
)
from .turboquant import TurboQuantConfig, TurboQuantDonorQuantizer, fwht_last_dim

__all__ = [
    "DeepChunkKLDistillLoss",
    "DualSubspaceAdapter",
    "EmmaInferenceCache",
    "EmmaInferenceEngine",
    "EmmaLastKVCausalLM",
    "EmmaLastKVConfig",
    "GenerationResult",
    "TurboQuantConfig",
    "TurboQuantDonorQuantizer",
    "detect_global_attention_layers",
    "fwht_last_dim",
    "load_emma_bundle",
    "merge_lse_2way",
    "retrofit_emma_lastkv",
    "sdpa_with_lse",
]
