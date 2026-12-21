# SPDX-License-Identifier: Apache-2.0
"""SparkNvmeSlabOffloadingSpec: O_DIRECT NVMe KV-Cache Slab for vLLM 0.35.0 on DGX Spark."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Collection, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import os
import threading
import time
from typing import Any

import numpy as np
import torch
from typing_extensions import override

from vllm.logger import init_logger
from vllm.v1.kv_offload.base import (
    CanonicalKVCaches,
    ConfigInfoMapping,
    DevicePointers,
    LoadStoreSpec,
    LookupResult,
    Medium,
    OffloadingConfig,
    OffloadingManager,
    OffloadingSpec,
    OffloadingWorker,
    OffloadKey,
    PrepareStoreOutput,
    ReqContext,
    RequestOffloadingContext,
    StoreTrigger,
    TransferResult,
    get_offload_group_idx,
)
from vllm.v1.kv_offload.pointer_utils import iter_pointer_groups
from vllm.v1.metrics.cache_hit_source import CacheHitSource

from . import _slab_io
from .codec import CodecKind, KvPageCodec, resolve_kv_codec

logger = init_logger(__name__)

BLOCK_ALIGN = 4096
SLOT_HEADER_BYTES = 64


def compute_slot_stride(max_encoded_bytes: int) -> int:
    total = SLOT_HEADER_BYTES + int(max_encoded_bytes)
    return (total + (BLOCK_ALIGN - 1)) & ~(BLOCK_ALIGN - 1)


def compute_num_frames(total_bytes: int, slot_stride: int) -> int:
    if total_bytes < 2 * slot_stride:
        raise ValueError(
            f"KV slab total_bytes ({total_bytes}) must hold at least superblock + 1 frame "
            f"({2 * slot_stride} bytes)"
        )
    return int((total_bytes // slot_stride) - 1)


@dataclass(frozen=True, slots=True)
class FrameRef:
    """Serialized frame descriptor sent from Scheduler to TP Workers."""

    frame_id: int
    generation: int
    resource_class: int
    key_digest: int


class SlabLoadStoreSpec(LoadStoreSpec):
    """Frame list corresponding 1-to-1 with offloaded chunks in a transfer job."""

    __slots__ = ("frames",)

    def __init__(self, frames: list[FrameRef]):
        self.frames = frames

    def __repr__(self) -> str:
        return f"SlabLoadStoreSpec(num_frames={len(self.frames)})"


@dataclass(slots=True)
class _FrameMeta:
    frame_id: int
    generation: int
    key: OffloadKey
    key_digest: int
    resource_class: int
    ready: bool = False
    load_pins: int = 0
    store_pin: bool = False

    @property
    def pinned(self) -> bool:
        return self.store_pin or self.load_pins > 0

    def to_ref(self) -> FrameRef:
        return FrameRef(
            frame_id=self.frame_id,
            generation=self.generation,
            resource_class=self.resource_class,
            key_digest=self.key_digest,
        )


class SparkNvmeSlabManager(OffloadingManager):
    """Scheduler-side bounded O(1) LRU frame allocator for O_DIRECT NVMe Slab.

    Runs deterministically in the single vLLM scheduler process and broadcasts
    identical `(frame_id, generation)` assignments to all TP ranks (`Shape.agree`).
    """

    def __init__(
        self,
        *,
        num_frames: int,
        slab_total_bytes: int,
        slot_stride: int,
        codec_name: str,
        max_inflight_store_frames: int = 512,
    ):
        assert num_frames > 0
        self.medium = Medium.STORAGE
        self._num_frames = int(num_frames)
        self._slab_total_bytes = int(slab_total_bytes)
        self._slot_stride = int(slot_stride)
        self._codec_name = codec_name
        self._max_inflight_store_frames = max(1, int(max_inflight_store_frames))

        # Monotonic generation per physical frame_id (starts at 1 on first use).
        self._frame_generations = np.zeros(self._num_frames, dtype=np.uint64)
        self._next_fresh_frame: int = 0
        self._free_recycled_frames: list[int] = []

        # OrderedDict in LRU -> MRU order mapping OffloadKey -> _FrameMeta.
        self._entries: OrderedDict[OffloadKey, _FrameMeta] = OrderedDict()
        self._inflight_store_frames: int = 0

        # Stats counters
        self.hits: int = 0
        self.misses: int = 0
        self.stores_committed: int = 0
        self.evictions: int = 0
        self.backpressure_skips: int = 0

    def _alloc_frame(self) -> tuple[int, int, OffloadKey | None] | None:
        if self._free_recycled_frames:
            fid = self._free_recycled_frames.pop()
            self._frame_generations[fid] += 1
            return fid, int(self._frame_generations[fid]), None

        if self._next_fresh_frame < self._num_frames:
            fid = self._next_fresh_frame
            self._next_fresh_frame += 1
            self._frame_generations[fid] += 1
            return fid, int(self._frame_generations[fid]), None

        # Slab is full: evict oldest unpinned entry from LRU head.
        for victim_key, meta in self._entries.items():
            if not meta.pinned:
                del self._entries[victim_key]
                fid = meta.frame_id
                self._frame_generations[fid] += 1
                self.evictions += 1
                return fid, int(self._frame_generations[fid]), victim_key

        return None

    @override
    def on_new_request(self, req_context: ReqContext) -> RequestOffloadingContext:
        del req_context
        return RequestOffloadingContext()

    @override
    def lookup(self, key: OffloadKey, req_context: ReqContext) -> LookupResult:
        del req_context
        meta = self._entries.get(key)
        if meta is None:
            self.misses += 1
            return LookupResult.MISS
        self._entries.move_to_end(key)
        if not meta.ready:
            return LookupResult.HIT_PENDING
        self.hits += 1
        return LookupResult.HIT

    @override
    def get_load_source(
        self, key: OffloadKey, req_context: ReqContext
    ) -> CacheHitSource:
        del key, req_context
        return CacheHitSource.DISK

    @override
    def prepare_load(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
    ) -> LoadStoreSpec:
        del req_context
        key_list = list(keys)
        # Increment load_pins once per unique key (matching complete_load's deduplicated keys).
        for uk in dict.fromkeys(key_list):
            meta = self._entries.get(uk)
            if meta is None or not meta.ready:
                raise RuntimeError("prepare_load called on missing or unready slab key")
            meta.load_pins += 1
            self._entries.move_to_end(uk)

        frames = [self._entries[k].to_ref() for k in key_list]
        return SlabLoadStoreSpec(frames)

    @override
    def complete_load(
        self, keys: Collection[OffloadKey], req_context: ReqContext
    ) -> None:
        del req_context
        for uk in dict.fromkeys(keys):
            meta = self._entries.get(uk)
            if meta is not None and meta.load_pins > 0:
                meta.load_pins -= 1

    @override
    def prepare_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        *,
        trigger: StoreTrigger,
    ) -> PrepareStoreOutput | None:
        del req_context, trigger
        key_list = list(keys)
        if not key_list:
            return PrepareStoreOutput(
                keys_to_store=[],
                store_spec=SlabLoadStoreSpec([]),
                evicted_keys=[],
            )

        # Backpressure guard: protect active decode expert_offload / engram NVMe reads.
        avail_budget = self._max_inflight_store_frames - self._inflight_store_frames
        if avail_budget <= 0:
            self.backpressure_skips += len(key_list)
            return PrepareStoreOutput(
                keys_to_store=[],
                store_spec=SlabLoadStoreSpec([]),
                evicted_keys=[],
            )

        selected: dict[OffloadKey, _FrameMeta] = {}
        evicted_keys: list[OffloadKey] = []

        for k in key_list:
            if k in self._entries or k in selected:
                continue
            if len(selected) >= avail_budget:
                self.backpressure_skips += 1
                continue
            alloc = self._alloc_frame()
            if alloc is None:
                # All frames currently pinned by active transfers; skip cleanly.
                self.backpressure_skips += 1
                break
            fid, gen, evicted_key = alloc
            if evicted_key is not None:
                evicted_keys.append(evicted_key)
            key_digest = _slab_io.xxh64(bytes(k))
            res_class = get_offload_group_idx(k) & 0xFF
            meta = _FrameMeta(
                frame_id=fid,
                generation=gen,
                key=k,
                key_digest=key_digest,
                resource_class=res_class,
                ready=False,
                load_pins=0,
                store_pin=True,
            )
            self._entries[k] = meta
            selected[k] = meta
            self._inflight_store_frames += 1

        if not selected:
            return PrepareStoreOutput(
                keys_to_store=[],
                store_spec=SlabLoadStoreSpec([]),
                evicted_keys=evicted_keys,
            )

        # Match OnComputeStoreHandler's order & multiplicity (`if offload_key in keys_to_store`).
        frames = [selected[k].to_ref() for k in key_list if k in selected]
        return PrepareStoreOutput(
            keys_to_store=list(selected.keys()),
            store_spec=SlabLoadStoreSpec(frames),
            evicted_keys=evicted_keys,
        )

    @override
    def complete_store(
        self,
        keys: Collection[OffloadKey],
        req_context: ReqContext,
        *,
        trigger: StoreTrigger,
        success: bool = True,
    ) -> None:
        del req_context, trigger
        for uk in dict.fromkeys(keys):
            meta = self._entries.get(uk)
            if meta is None:
                continue
            if meta.store_pin:
                meta.store_pin = False
                self._inflight_store_frames = max(0, self._inflight_store_frames - 1)
            if success:
                meta.ready = True
                self._entries.move_to_end(uk)
                self.stores_committed += 1
            else:
                del self._entries[uk]
                if not meta.pinned:
                    self._free_recycled_frames.append(meta.frame_id)

    @override
    def reset_cache(self) -> None:
        self._entries.clear()
        self._free_recycled_frames.clear()
        self._next_fresh_frame = 0
        self._inflight_store_frames = 0

    @override
    def config_info(self) -> Sequence[ConfigInfoMapping]:
        return [
            {
                "tier": "spark_nvme_o_direct_slab",
                "num_frames": self._num_frames,
                "slot_stride": self._slot_stride,
                "slab_bytes": self._slab_total_bytes,
                "codec": self._codec_name,
            }
        ]


@dataclass(slots=True)
class _InflightJob:
    job_id: int
    futures: list[Future[int]]
    start_time: float


class SparkNvmeSlabWorker(OffloadingWorker):
    """Worker-side O_DIRECT NVMe Slab transfer engine with dedicated non-blocking CUDA streams.

    - Store path: 1 throttled write worker thread (`QD=1`) so background KV writes
      never starve active MoE `expert_offload` or `engram` NVMe reads.
    - Load path: `read_threads` (default 4) parallel C batch readers (`QD=4`) for
      high-bandwidth sub-second prefix restoration.
    """

    def __init__(
        self,
        *,
        slab_path: str,
        raw_page_bytes: int,
        slab_total_bytes: int,
        blocks_per_chunk: int,
        device: torch.device,
        codec: KvPageCodec,
        num_staging_slots: int = 48,
        read_threads: int = 4,
        write_threads: int = 1,
        require_o_direct: bool = True,
    ):
        self._slab_path = slab_path
        self._raw_page_bytes = int(raw_page_bytes)
        self._blocks_per_chunk = int(blocks_per_chunk)
        self._device = device
        self._codec = codec
        self._max_encoded_bytes = codec.max_encoded_bytes(self._raw_page_bytes)

        os.makedirs(os.path.dirname(os.path.abspath(slab_path)), exist_ok=True)
        with torch.cuda.device(self._device):
            self._slab = _slab_io.open_slab(
                path=slab_path,
                raw_page_bytes=self._raw_page_bytes,
                max_encoded_bytes=self._max_encoded_bytes,
                total_bytes=int(slab_total_bytes),
                num_staging_slots=int(num_staging_slots),
                default_codec=int(codec.kind),
                register_cuda=True,
                require_o_direct=bool(require_o_direct),
            )

        info = _slab_io.slab_info(self._slab)
        logger.info(
            "SparkNvmeSlabWorker initialized: path=%s frames=%d slot_stride=%d "
            "staging=%.2fMiB (%d slots) o_direct=%s codec=%s",
            slab_path,
            info["num_frames"],
            info["slot_stride"],
            info["staging_total_bytes"] / (1024 * 1024),
            info["num_staging_slots"],
            info["use_o_direct"],
            codec.kind.name,
        )

        self._tls = threading.local()
        self._read_threads = max(1, int(read_threads))
        self._write_threads = max(1, int(write_threads))
        self._read_pool = ThreadPoolExecutor(
            max_workers=self._read_threads,
            thread_name_prefix="kv-slab-read",
        )
        self._write_pool = ThreadPoolExecutor(
            max_workers=self._write_threads,
            thread_name_prefix="kv-slab-write",
        )
        self._jobs: dict[int, _InflightJob] = {}
        self._closed = False

    def _thread_stream(self) -> torch.cuda.Stream:
        stream = getattr(self._tls, "copy_stream", None)
        if stream is None:
            torch.cuda.set_device(self._device)
            stream = torch.cuda.Stream(device=self._device)
            self._tls.copy_stream = stream
        return stream

    def _extract_flat_chunks(
        self, device_ptrs: DevicePointers, frames: list[FrameRef]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Flatten 1-ref-per-chunk DevicePointers into contiguous numpy arrays."""
        n = len(frames)
        if (
            self._blocks_per_chunk == 1
            and len(device_ptrs.ptrs) == n
            and all(r == 1 for r in device_ptrs.group_data_ref_counts)
        ):
            ptrs = np.ascontiguousarray(device_ptrs.ptrs, dtype=np.uint64)
            sizes = np.ascontiguousarray(device_ptrs.sizes, dtype=np.uint64)
        else:
            # General fallback for blocks_per_chunk == 1 with single ref per group
            ptrs_list: list[int] = []
            sizes_list: list[int] = []
            for g in iter_pointer_groups(device_ptrs, self._blocks_per_chunk):
                if g.n_data_refs != 1 or self._blocks_per_chunk != 1:
                    raise NotImplementedError(
                        "SparkNvmeSlabWorker expects single packed data_ref and blocks_per_chunk=1"
                    )
                for b in range(g.group_size):
                    idx = g.dev_ptr_offset + b
                    ptrs_list.append(int(device_ptrs.ptrs[idx]))
                    sizes_list.append(int(device_ptrs.sizes[idx]))
            if len(ptrs_list) != n:
                raise ValueError(
                    f"DevicePointers chunk count ({len(ptrs_list)}) != frame count ({n})"
                )
            ptrs = np.array(ptrs_list, dtype=np.uint64)
            sizes = np.array(sizes_list, dtype=np.uint64)

        fids = np.fromiter((f.frame_id for f in frames), dtype=np.uint32, count=n)
        gens = np.fromiter((f.generation for f in frames), dtype=np.uint64, count=n)
        rcls = np.fromiter((f.resource_class for f in frames), dtype=np.uint8, count=n)
        keys = np.fromiter((f.key_digest for f in frames), dtype=np.uint64, count=n)
        return ptrs, sizes, fids, gens, rcls, keys

    def _run_store_slice(
        self,
        ready_event: torch.cuda.Event,
        ptrs: np.ndarray,
        sizes: np.ndarray,
        fids: np.ndarray,
        gens: np.ndarray,
        rcls: np.ndarray,
        keys: np.ndarray,
    ) -> int:
        stream = self._thread_stream()
        stream.wait_event(ready_event)
        if self._codec.kind == CodecKind.RAW:
            return int(
                _slab_io.store_batch_raw(
                    self._slab,
                    int(stream.cuda_stream),
                    ptrs,
                    sizes,
                    fids,
                    gens,
                    rcls,
                    keys,
                    8,
                )
            )

        # Pluggable non-RAW KvPageCodec VTable path
        total = 0
        with torch.cuda.device(self._device), torch.cuda.stream(stream):
            for i in range(len(fids)):
                sz = int(sizes[i])
                host_buf = torch.empty(sz, dtype=torch.uint8, pin_memory=True)
                dev_tensor = torch.empty(0, dtype=torch.uint8, device=self._device)
                # Copy from raw device_ptr via temporary untyped view
                ctypes_copy_d2h(int(ptrs[i]), host_buf.data_ptr(), sz, int(stream.cuda_stream))
                stream.synchronize()
                del dev_tensor
                raw_bytes = host_buf.numpy().tobytes()
                encoded = self._codec.encode(raw_bytes, int(rcls[i]))
                written = _slab_io.write_encoded_slot(
                    self._slab,
                    int(fids[i]),
                    int(gens[i]),
                    int(rcls[i]),
                    int(self._codec.kind),
                    sz,
                    int(keys[i]),
                    bytes(encoded),
                )
                total += int(written)
        return total

    def _run_load_slice(
        self,
        ready_event: torch.cuda.Event,
        ptrs: np.ndarray,
        sizes: np.ndarray,
        fids: np.ndarray,
        gens: np.ndarray,
        keys: np.ndarray,
    ) -> int:
        stream = self._thread_stream()
        stream.wait_event(ready_event)
        if self._codec.kind == CodecKind.RAW:
            return int(
                _slab_io.load_batch_raw(
                    self._slab,
                    int(stream.cuda_stream),
                    ptrs,
                    sizes,
                    fids,
                    gens,
                    keys,
                    8,
                )
            )

        # Pluggable non-RAW KvPageCodec VTable path
        total = 0
        with torch.cuda.device(self._device), torch.cuda.stream(stream):
            for i in range(len(fids)):
                expected_sz = int(sizes[i])
                codec_id, res_cls, raw_sz, payload = _slab_io.read_encoded_slot(
                    self._slab,
                    int(fids[i]),
                    int(gens[i]),
                    int(keys[i]),
                )
                if codec_id != int(self._codec.kind) or raw_sz != expected_sz:
                    raise RuntimeError("CodecMismatch")
                decoded = bytes(self._codec.decode(payload, expected_sz, int(res_cls)))
                if len(decoded) != expected_sz:
                    raise RuntimeError("DecodedSizeMismatch")
                host_buf = torch.frombuffer(bytearray(decoded), dtype=torch.uint8).pin_memory()
                ctypes_copy_h2d(int(ptrs[i]), host_buf.data_ptr(), expected_sz, int(stream.cuda_stream))
                stream.synchronize()
                total += len(payload)
        return total

    @override
    def submit_store(
        self, job_id: int, device_ptrs: DevicePointers, dst_spec: LoadStoreSpec
    ) -> bool:
        assert isinstance(dst_spec, SlabLoadStoreSpec)
        frames = dst_spec.frames
        t0 = time.perf_counter()
        if not frames:
            fut: Future[int] = Future()
            fut.set_result(0)
            self._jobs[job_id] = _InflightJob(job_id, [fut], t0)
            return True

        ptrs, sizes, fids, gens, rcls, keys = self._extract_flat_chunks(
            device_ptrs, frames
        )
        ready_event = torch.cuda.Event()
        ready_event.record(torch.cuda.current_stream(self._device))

        fut = self._write_pool.submit(
            self._run_store_slice, ready_event, ptrs, sizes, fids, gens, rcls, keys
        )
        self._jobs[job_id] = _InflightJob(job_id, [fut], t0)
        return True

    @override
    def submit_load(
        self,
        job_id: int,
        src_spec: LoadStoreSpec,
        device_ptrs: DevicePointers,
        expedited: bool = False,
    ) -> bool:
        del expedited
        assert isinstance(src_spec, SlabLoadStoreSpec)
        frames = src_spec.frames
        t0 = time.perf_counter()
        if not frames:
            fut: Future[int] = Future()
            fut.set_result(0)
            self._jobs[job_id] = _InflightJob(job_id, [fut], t0)
            return True

        ptrs, sizes, fids, gens, _, keys = self._extract_flat_chunks(
            device_ptrs, frames
        )
        ready_event = torch.cuda.Event()
        ready_event.record(torch.cuda.current_stream(self._device))

        n = len(frames)
        # Split multi-chunk loads across parallel read threads (min 8 frames per shard)
        shards = min(self._read_threads, max(1, (n + 7) // 8))
        futures: list[Future[int]] = []
        for s in range(shards):
            start = (n * s) // shards
            stop = (n * (s + 1)) // shards
            if start >= stop:
                continue
            futures.append(
                self._read_pool.submit(
                    self._run_load_slice,
                    ready_event,
                    ptrs[start:stop],
                    sizes[start:stop],
                    fids[start:stop],
                    gens[start:stop],
                    keys[start:stop],
                )
            )
        self._jobs[job_id] = _InflightJob(job_id, futures, t0)
        return True

    @override
    def get_finished(self) -> list[TransferResult]:
        results: list[TransferResult] = []
        done_ids: list[int] = []
        for job_id, job in self._jobs.items():
            if all(f.done() for f in job.futures):
                success = True
                total_bytes = 0
                for f in job.futures:
                    try:
                        total_bytes += int(f.result())
                    except Exception:
                        logger.exception("SparkNvmeSlabWorker transfer failed for job %d", job_id)
                        success = False
                elapsed = time.perf_counter() - job.start_time
                results.append(
                    TransferResult(
                        job_id=job_id,
                        success=success,
                        transfer_size=total_bytes if success else None,
                        transfer_time=elapsed if success else None,
                    )
                )
                done_ids.append(job_id)
        for jid in done_ids:
            del self._jobs[jid]
        return results

    @override
    def wait(self, job_ids: set[int]) -> None:
        for jid in job_ids:
            job = self._jobs.get(jid)
            if job is not None:
                for f in job.futures:
                    f.result()

    def slab_info(self) -> dict[str, Any]:
        return _slab_io.slab_info(self._slab)

    @override
    def shutdown(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            for job in list(self._jobs.values()):
                for f in job.futures:
                    try:
                        f.result()
                    except Exception:
                        pass
        finally:
            self._jobs.clear()
            self._read_pool.shutdown(wait=True)
            self._write_pool.shutdown(wait=True)
            _slab_io.close_slab(self._slab)


def _get_cudart():
    import ctypes

    lib = getattr(_get_cudart, "_lib", None)
    if lib is None:
        lib = ctypes.CDLL("libcudart.so")
        lib.cudaMemcpyAsync.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_void_p,
        ]
        lib.cudaMemcpyAsync.restype = ctypes.c_int
        _get_cudart._lib = lib
    return lib


def ctypes_copy_d2h(dev_ptr: int, host_ptr: int, size: int, stream_ptr: int) -> None:
    rc = _get_cudart().cudaMemcpyAsync(host_ptr, dev_ptr, size, 2, stream_ptr)
    if rc != 0:
        raise RuntimeError(f"cudaMemcpyAsync D2H failed with error {rc}")


def ctypes_copy_h2d(dev_ptr: int, host_ptr: int, size: int, stream_ptr: int) -> None:
    rc = _get_cudart().cudaMemcpyAsync(dev_ptr, host_ptr, size, 1, stream_ptr)
    if rc != 0:
        raise RuntimeError(f"cudaMemcpyAsync H2D failed with error {rc}")


class SparkNvmeSlabOffloadingSpec(OffloadingSpec):
    """Out-of-tree OffloadingSpec binding SparkNvmeSlabManager & SparkNvmeSlabWorker.

    Supported `kv_connector_extra_config` parameters:
      - `root_dir` (str, required): Host-mounted NVMe directory (e.g. `/kv_slab`).
      - `slab_gib` (float, default 32.0): Pre-allocated slab size per rank in GiB.
      - `slab_bytes` (int, optional): Exact byte override (for small unit-test slabs).
      - `codec` (str, default `"raw"`): Codec name registered in `codec.py`.
      - `staging_slots` (int, default 48): 4KiB-aligned pinned staging slots (<= 64).
      - `read_threads` (int, default 4): Parallel O_DIRECT pread threads.
      - `write_threads` (int, default 1): Throttled O_DIRECT pwrite threads.
      - `max_inflight_store_frames` (int, default 512): Backpressure cap on queued writes.
      - `offload_prompt_only` (bool, default False): Offload both prompt and committed decode blocks.
      - `require_o_direct` (bool, default True): Fail closed if O_DIRECT is unsupported.
    """

    def __init__(self, config: OffloadingConfig):
        super().__init__(config)
        # Default offload_prompt_only to False unless explicitly overridden so multi-turn
        # generated assistant spans (>256 tokens) are also preserved across evictions.
        self.offload_prompt_only = bool(
            self.extra_config.get("offload_prompt_only", False)
        )
        if self.blocks_per_chunk != 1:
            raise ValueError(
                f"SparkNvmeSlabOffloadingSpec requires blocks_per_chunk=1, got {self.blocks_per_chunk}"
            )

        root_dir = self.extra_config.get("root_dir")
        if not root_dir:
            raise ValueError("root_dir must be specified in kv_connector_extra_config")
        self.root_dir = str(root_dir)

        slab_bytes_cfg = self.extra_config.get("slab_bytes")
        if slab_bytes_cfg is not None:
            self.slab_total_bytes = int(slab_bytes_cfg)
        else:
            slab_gib = float(self.extra_config.get("slab_gib", 32.0))
            if slab_gib <= 0:
                raise ValueError(f"slab_gib must be > 0, got {slab_gib}")
            self.slab_total_bytes = int(slab_gib * (1 << 30))

        self.codec_name = str(self.extra_config.get("codec", "raw"))
        self.codec = resolve_kv_codec(self.codec_name)

        self.raw_page_bytes = int(config.worker_kv_bytes_per_block)
        if self.raw_page_bytes <= 0:
            raise ValueError(
                f"Invalid worker_kv_bytes_per_block={self.raw_page_bytes} for SparkNvmeSlabOffloadingSpec"
            )
        self.slot_stride = compute_slot_stride(
            self.codec.max_encoded_bytes(self.raw_page_bytes)
        )
        self.num_frames = compute_num_frames(self.slab_total_bytes, self.slot_stride)

        self.num_staging_slots = int(self.extra_config.get("staging_slots", 48))
        self.read_threads = int(self.extra_config.get("read_threads", 4))
        self.write_threads = int(self.extra_config.get("write_threads", 1))
        self.max_inflight_store_frames = int(
            self.extra_config.get("max_inflight_store_frames", 512)
        )
        self.require_o_direct = bool(self.extra_config.get("require_o_direct", True))

        self._manager: SparkNvmeSlabManager | None = None
        self._worker: SparkNvmeSlabWorker | None = None

    @override
    def get_manager(self) -> OffloadingManager:
        if self._manager is None:
            logger.info(
                "SparkNvmeSlabManager: frames=%d slot_stride=%d raw_page=%d slab=%.2fGiB codec=%s",
                self.num_frames,
                self.slot_stride,
                self.raw_page_bytes,
                self.slab_total_bytes / (1 << 30),
                self.codec_name,
            )
            self._manager = SparkNvmeSlabManager(
                num_frames=self.num_frames,
                slab_total_bytes=self.slab_total_bytes,
                slot_stride=self.slot_stride,
                codec_name=self.codec_name,
                max_inflight_store_frames=self.max_inflight_store_frames,
            )
        return self._manager

    @override
    def get_worker(self, kv_caches: CanonicalKVCaches) -> OffloadingWorker:
        if self._worker is None:
            if not kv_caches.tensors:
                raise ValueError("CanonicalKVCaches has no tensors")
            actual_page_bytes = int(kv_caches.tensors[0].page_size_bytes)
            if actual_page_bytes != self.raw_page_bytes:
                raise ValueError(
                    f"Worker page_size_bytes ({actual_page_bytes}) != planned raw_page_bytes ({self.raw_page_bytes})"
                )
            rank = int(self.config.parallel.rank)
            engine_id = str(self.config.engine_id or "ds41").replace("/", "_")
            slab_path = os.path.join(
                self.root_dir, f"kv_slab_{engine_id}_rank{rank}.slab"
            )
            device = kv_caches.tensors[0].tensor.device
            self._worker = SparkNvmeSlabWorker(
                slab_path=slab_path,
                raw_page_bytes=self.raw_page_bytes,
                slab_total_bytes=self.slab_total_bytes,
                blocks_per_chunk=self.blocks_per_chunk,
                device=device,
                codec=self.codec,
                num_staging_slots=self.num_staging_slots,
                read_threads=self.read_threads,
                write_threads=self.write_threads,
                require_o_direct=self.require_o_direct,
            )
        return self._worker
