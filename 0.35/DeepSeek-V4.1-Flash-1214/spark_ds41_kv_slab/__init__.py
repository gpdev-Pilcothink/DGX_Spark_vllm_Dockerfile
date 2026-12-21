# SPDX-License-Identifier: Apache-2.0
"""DGX Spark O_DIRECT NVMe KV-Cache Slab package for vLLM 0.35.0 + spark_ds41."""

from .codec import (
    CodecKind,
    KvPageCodec,
    RawPassThroughCodec,
    register_kv_codec,
    resolve_kv_codec,
)
from .spec import (
    FrameRef,
    SlabLoadStoreSpec,
    SparkNvmeSlabManager,
    SparkNvmeSlabOffloadingSpec,
    SparkNvmeSlabWorker,
    compute_num_frames,
    compute_slot_stride,
)

__all__ = [
    "CodecKind",
    "FrameRef",
    "KvPageCodec",
    "RawPassThroughCodec",
    "SlabLoadStoreSpec",
    "SparkNvmeSlabManager",
    "SparkNvmeSlabOffloadingSpec",
    "SparkNvmeSlabWorker",
    "compute_num_frames",
    "compute_slot_stride",
    "register_kv_codec",
    "resolve_kv_codec",
]
