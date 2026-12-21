# SPDX-License-Identifier: Apache-2.0
"""Pluggable KV-page codec VTable for DGX Spark O_DIRECT NVMe KV-Tier."""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import IntEnum


class CodecKind(IntEnum):
    """On-disk SlotHeader.codec identifiers."""

    RAW = 0              # Phase 1: lossless pass-through (DS4.1 already in-memory FP4/MXFP8)
    MLA_BLOCK_FP4 = 1    # Reserved for external non-FP4 engines
    CUSTOM_TEST = 250    # Reserved for VTable round-trip unit tests


class KvPageCodec(ABC):
    """Pluggable codec interface for SparkNvmeSlabOffloadingSpec."""

    kind: CodecKind

    @abstractmethod
    def max_encoded_bytes(self, raw_bytes: int) -> int:
        """Upper bound on encoded payload size for `raw_bytes` input."""

    @abstractmethod
    def encode(self, raw_page: bytes | memoryview, resource_class: int = 0) -> bytes | memoryview:
        """Encode `raw_page` into payload bytes stored after the 64B SlotHeader."""

    @abstractmethod
    def decode(
        self,
        payload: bytes | memoryview,
        raw_bytes: int,
        resource_class: int = 0,
    ) -> bytes | memoryview:
        """Decode payload bytes back into an exact `raw_bytes` buffer."""


class RawPassThroughCodec(KvPageCodec):
    """Zero-overhead lossless pass-through codec (uses fast C zero-GIL batch DMA path)."""

    kind = CodecKind.RAW

    def max_encoded_bytes(self, raw_bytes: int) -> int:
        return int(raw_bytes)

    def encode(self, raw_page: bytes | memoryview, resource_class: int = 0) -> bytes | memoryview:
        del resource_class
        return raw_page

    def decode(
        self,
        payload: bytes | memoryview,
        raw_bytes: int,
        resource_class: int = 0,
    ) -> bytes | memoryview:
        del resource_class
        if len(payload) != raw_bytes:
            raise ValueError(
                f"RawPassThroughCodec payload length mismatch: expected {raw_bytes}, got {len(payload)}"
            )
        return payload


_CODEC_REGISTRY: dict[str, type[KvPageCodec]] = {
    "raw": RawPassThroughCodec,
}


def register_kv_codec(name: str, codec_cls: type[KvPageCodec]) -> None:
    _CODEC_REGISTRY[name.lower()] = codec_cls


def resolve_kv_codec(name: str) -> KvPageCodec:
    key = (name or "raw").strip().lower()
    cls = _CODEC_REGISTRY.get(key)
    if cls is None:
        raise ValueError(
            f"Unknown KV slab codec {name!r}; registered codecs: {sorted(_CODEC_REGISTRY)}"
        )
    return cls()
