#!/usr/bin/env python3
"""Gate 1 Verification Suite for SparkNvmeSlabOffloadingSpec (O_DIRECT NVMe KV-Tier)."""

from __future__ import annotations

import json
import mmap
import os
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import numpy as np
import torch

from spark_ds41_kv_slab import (
    CodecKind,
    FrameRef,
    KvPageCodec,
    SlabLoadStoreSpec,
    SparkNvmeSlabManager,
    SparkNvmeSlabWorker,
    compute_slot_stride,
    register_kv_codec,
)
from spark_ds41_kv_slab import _slab_io
from vllm.v1.kv_offload.base import (
    DevicePointers,
    GPULoadStoreSpec,
    LookupResult,
    ReqContext,
    StoreTrigger,
    make_offload_key,
)

RAW_PAGE_BYTES = 227_840  # Exact DeepSeek-V4.1-Flash packed BLHNC block stride


def _read_meminfo_cached_kib() -> int:
    with open("/proc/meminfo", "r", encoding="utf-8") as f:
        for line in f:
            if line.startswith("Cached:"):
                return int(line.split()[1])
    return 0


def _make_dev_ptrs(blocks_tensor: torch.Tensor, block_ids: list[int]) -> DevicePointers:
    n = len(block_ids)
    base = int(blocks_tensor.data_ptr())
    stride = int(blocks_tensor.stride(0)) * blocks_tensor.element_size()
    ptrs = np.array([base + bid * stride for bid in block_ids], dtype=np.uint64)
    sizes = np.full(n, RAW_PAGE_BYTES, dtype=np.uint64)
    return DevicePointers(
        ptrs=ptrs,
        sizes=sizes,
        group_block_counts=(n,),
        group_data_ref_counts=(1,),
        block_indices=(0,),
    )


def test_1_unaligned_odirect_roundtrip(test_dir: Path, device: torch.device) -> None:
    print("[Gate 1.1] Unaligned 227,840B O_DIRECT round-trip test...")
    stride = compute_slot_stride(RAW_PAGE_BYTES)
    assert stride == 229_376, f"Expected slot_stride 229376 (56*4096), got {stride}"

    slab_path = str(test_dir / "gate1_roundtrip.slab")
    worker = SparkNvmeSlabWorker(
        slab_path=slab_path,
        raw_page_bytes=RAW_PAGE_BYTES,
        slab_total_bytes=32 * stride,
        blocks_per_chunk=1,
        device=device,
        codec=SparkNvmeSlabWorker.__init__.__annotations__ and __import__("spark_ds41_kv_slab").resolve_kv_codec("raw"),
        num_staging_slots=16,
        read_threads=4,
        write_threads=1,
        require_o_direct=True,
    )
    try:
        info = worker.slab_info()
        assert info["use_o_direct"] is True, "Must open with real O_DIRECT on NVMe"
        assert info["slot_stride"] == 229_376
        assert info["num_frames"] == 31

        torch.manual_seed(20261219)
        src_gpu = torch.randint(0, 256, (16, RAW_PAGE_BYTES), dtype=torch.uint8, device=device)
        expected = src_gpu.clone()

        frames = [
            FrameRef(frame_id=i, generation=1, resource_class=7, key_digest=0xABCDEF0000 + i)
            for i in range(16)
        ]
        spec = SlabLoadStoreSpec(frames)
        ptrs = _make_dev_ptrs(src_gpu, list(range(16)))

        assert worker.submit_store(1, ptrs, spec)
        worker.wait({1})
        res = worker.get_finished()
        assert len(res) == 1 and res[0].success and res[0].transfer_size == 16 * RAW_PAGE_BYTES

        # Wipe GPU buffer completely, then restore from O_DIRECT slab
        src_gpu.zero_()
        assert int(src_gpu.sum().item()) == 0

        assert worker.submit_load(2, spec, ptrs)
        worker.wait({2})
        res_load = worker.get_finished()
        assert len(res_load) == 1 and res_load[0].success

        assert torch.equal(src_gpu, expected), "Bit-exact GPU restoration mismatch!"
    finally:
        worker.shutdown()
        Path(slab_path).unlink(missing_ok=True)
    print("  -> PASS")


def test_2_corruption_and_stale_generation(test_dir: Path, device: torch.device) -> None:
    print("[Gate 1.2] GenerationMismatch, KeyMismatch, and 1-byte DigestMismatch test...")
    stride = compute_slot_stride(RAW_PAGE_BYTES)
    slab_path = str(test_dir / "gate1_corrupt.slab")
    from spark_ds41_kv_slab import resolve_kv_codec

    worker = SparkNvmeSlabWorker(
        slab_path=slab_path,
        raw_page_bytes=RAW_PAGE_BYTES,
        slab_total_bytes=8 * stride,
        blocks_per_chunk=1,
        device=device,
        codec=resolve_kv_codec("raw"),
        num_staging_slots=8,
        require_o_direct=True,
    )
    try:
        buf = torch.randint(1, 255, (2, RAW_PAGE_BYTES), dtype=torch.uint8, device=device)
        ref_ok = FrameRef(frame_id=0, generation=7, resource_class=7, key_digest=0x123456789ABCDEF0)
        ptrs = _make_dev_ptrs(buf, [0])

        worker.submit_store(10, ptrs, SlabLoadStoreSpec([ref_ok]))
        worker.wait({10})
        worker.get_finished()

        # 1) Stale generation must fail
        ref_bad_gen = FrameRef(frame_id=0, generation=8, resource_class=7, key_digest=0x123456789ABCDEF0)
        worker.submit_load(11, SlabLoadStoreSpec([ref_bad_gen]), _make_dev_ptrs(buf, [1]))
        try:
            worker.wait({11})
            raise AssertionError("Expected GenerationMismatch")
        except RuntimeError as e:
            assert "GenerationMismatch" in str(e), f"Unexpected error: {e}"
        res = worker.get_finished()
        assert len(res) == 1 and not res[0].success

        # 2) Wrong key digest must fail
        ref_bad_key = FrameRef(frame_id=0, generation=7, resource_class=7, key_digest=0x99999999)
        worker.submit_load(12, SlabLoadStoreSpec([ref_bad_key]), _make_dev_ptrs(buf, [1]))
        try:
            worker.wait({12})
            raise AssertionError("Expected KeyDigestMismatch")
        except RuntimeError as e:
            assert "KeyDigestMismatch" in str(e), f"Unexpected error: {e}"
        worker.get_finished()

        # 3) Flip 1 byte on disk inside frame 0 payload via aligned O_DIRECT read-modify-write
        fd = os.open(slab_path, os.O_RDWR | os.O_DIRECT)
        try:
            mm = mmap.mmap(-1, 4096, prot=mmap.PROT_READ | mmap.PROT_WRITE)
            # Frame 0 starts at offset `stride`; byte 100 is inside first 4KiB page after 64B header
            os.preadv(fd, [mm], stride)
            mm[100] ^= 0x01
            os.pwritev(fd, [mm], stride)
            mm.close()
        finally:
            os.close(fd)

        worker.submit_load(13, SlabLoadStoreSpec([ref_ok]), _make_dev_ptrs(buf, [1]))
        try:
            worker.wait({13})
            raise AssertionError("Expected DigestMismatch")
        except RuntimeError as e:
            assert "DigestMismatch" in str(e), f"Unexpected error: {e}"
        res = worker.get_finished()
        assert len(res) == 1 and not res[0].success
        assert worker.slab_info()["digest_errors"] == 1
        assert worker.slab_info()["gen_errors"] == 1
    finally:
        worker.shutdown()
        Path(slab_path).unlink(missing_ok=True)
    print("  -> PASS")


class _XorTestCodec(KvPageCodec):
    kind = CodecKind.CUSTOM_TEST

    def max_encoded_bytes(self, raw_bytes: int) -> int:
        return raw_bytes

    def encode(self, raw_page: bytes | memoryview, resource_class: int = 0) -> bytes:
        arr = np.frombuffer(raw_page, dtype=np.uint8) ^ np.uint8(0x5A ^ (resource_class & 0xFF))
        return arr.tobytes()

    def decode(self, payload: bytes | memoryview, raw_bytes: int, resource_class: int = 0) -> bytes:
        assert len(payload) == raw_bytes
        arr = np.frombuffer(payload, dtype=np.uint8) ^ np.uint8(0x5A ^ (resource_class & 0xFF))
        return arr.tobytes()


def test_3_custom_vtable_codec(test_dir: Path, device: torch.device) -> None:
    print("[Gate 1.3] Pluggable KvPageCodec VTable (XOR codec) end-to-end test...")
    register_kv_codec("xor_test", _XorTestCodec)
    from spark_ds41_kv_slab import resolve_kv_codec

    stride = compute_slot_stride(RAW_PAGE_BYTES)
    slab_path = str(test_dir / "gate1_xor.slab")
    worker = SparkNvmeSlabWorker(
        slab_path=slab_path,
        raw_page_bytes=RAW_PAGE_BYTES,
        slab_total_bytes=8 * stride,
        blocks_per_chunk=1,
        device=device,
        codec=resolve_kv_codec("xor_test"),
        num_staging_slots=8,
        require_o_direct=True,
    )
    try:
        src = torch.randint(0, 256, (3, RAW_PAGE_BYTES), dtype=torch.uint8, device=device)
        expected = src.clone()
        frames = [
            FrameRef(frame_id=i, generation=1, resource_class=i, key_digest=0x7770 + i)
            for i in range(3)
        ]
        ptrs = _make_dev_ptrs(src, [0, 1, 2])
        worker.submit_store(20, ptrs, SlabLoadStoreSpec(frames))
        worker.wait({20})
        assert worker.get_finished()[0].success

        src.zero_()
        worker.submit_load(21, SlabLoadStoreSpec(frames), ptrs)
        worker.wait({21})
        assert worker.get_finished()[0].success
        assert torch.equal(src, expected)
    finally:
        worker.shutdown()
        Path(slab_path).unlink(missing_ok=True)
    print("  -> PASS")


def test_4_concurrency_lru_backpressure_and_pagecache(
    test_dir: Path, device: torch.device
) -> None:
    print("[Gate 1.4] Concurrency stress, LRU eviction, backpressure & O_DIRECT page-cache isolation...")
    stride = compute_slot_stride(RAW_PAGE_BYTES)
    # Manager test: 8 frames LRU + backpressure cap 4
    mgr = SparkNvmeSlabManager(
        num_frames=8,
        slab_total_bytes=9 * stride,
        slot_stride=stride,
        codec_name="raw",
        max_inflight_store_frames=4,
    )
    rc = ReqContext(req_id="r1")
    keys12 = [make_offload_key(f"hash_{i:04d}".encode().ljust(32, b"0"), 7) for i in range(12)]

    # First store offers 6 keys, capped at 4 by backpressure
    out1 = mgr.prepare_store(keys12[:6], rc, trigger=StoreTrigger.ON_COMPUTE)
    assert out1 is not None
    assert len(out1.keys_to_store) == 4
    assert mgr.backpressure_skips == 2
    assert mgr.lookup(keys12[0], rc) is LookupResult.HIT_PENDING
    mgr.complete_store(out1.keys_to_store, rc, trigger=StoreTrigger.ON_COMPUTE, success=True)
    assert mgr.lookup(keys12[0], rc) is LookupResult.HIT

    # Store remaining 8 keys -> fills 8-frame slab and evicts oldest 4 keys
    out2 = mgr.prepare_store(keys12[4:8], rc, trigger=StoreTrigger.ON_COMPUTE)
    assert out2 is not None and len(out2.keys_to_store) == 4 and len(out2.evicted_keys) == 0
    mgr.complete_store(out2.keys_to_store, rc, trigger=StoreTrigger.ON_COMPUTE, success=True)

    # Touch key 0 so it moves to MRU; evict should take keys 1, 2, 3, 4 instead!
    assert mgr.lookup(keys12[0], rc) is LookupResult.HIT
    out3 = mgr.prepare_store(keys12[8:12], rc, trigger=StoreTrigger.ON_COMPUTE)
    assert out3 is not None and len(out3.keys_to_store) == 4
    assert out3.evicted_keys == [keys12[1], keys12[2], keys12[3], keys12[4]]
    mgr.complete_store(out3.keys_to_store, rc, trigger=StoreTrigger.ON_COMPUTE, success=True)
    assert mgr.lookup(keys12[0], rc) is LookupResult.HIT
    assert mgr.lookup(keys12[1], rc) is LookupResult.MISS

    # O_DIRECT page-cache isolation + multi-thread stress (write ~140 MiB = 640 frames)
    slab_path = str(test_dir / "gate1_stress.slab")
    from spark_ds41_kv_slab import resolve_kv_codec

    num_stress_frames = 640  # ~142.4 MiB payload
    worker = SparkNvmeSlabWorker(
        slab_path=slab_path,
        raw_page_bytes=RAW_PAGE_BYTES,
        slab_total_bytes=(num_stress_frames + 1) * stride,
        blocks_per_chunk=1,
        device=device,
        codec=resolve_kv_codec("raw"),
        num_staging_slots=16,
        read_threads=4,
        write_threads=2,
        require_o_direct=True,
    )
    try:
        cached_before_kib = _read_meminfo_cached_kib()
        gpu_pages = torch.randint(0, 256, (64, RAW_PAGE_BYTES), dtype=torch.uint8, device=device)

        # Parallel write + read stress across 4 client threads against 16-slot staging pool
        errors: list[Exception] = []

        def _stress_writer(tid: int) -> None:
            try:
                base_fid = tid * 160
                for batch in range(10):
                    fids = [
                        FrameRef(
                            frame_id=base_fid + batch * 16 + j,
                            generation=1,
                            resource_class=7,
                            key_digest=0x100000 + base_fid + batch * 16 + j,
                        )
                        for j in range(16)
                    ]
                    bids = [(tid * 16 + j) % 64 for j in range(16)]
                    raw_res = _slab_io.store_batch_raw(
                        worker._slab,
                        int(torch.cuda.default_stream(device).cuda_stream),
                        _make_dev_ptrs(gpu_pages, bids).ptrs,
                        _make_dev_ptrs(gpu_pages, bids).sizes,
                        np.array([f.frame_id for f in fids], dtype=np.uint32),
                        np.array([f.generation for f in fids], dtype=np.uint64),
                        np.array([f.resource_class for f in fids], dtype=np.uint8),
                        np.array([f.key_digest for f in fids], dtype=np.uint64),
                        4,
                    )
                    assert raw_res == 16 * RAW_PAGE_BYTES
            except Exception as exc:
                errors.append(exc)

        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        threads = [threading.Thread(target=_stress_writer, args=(t,)) for t in range(4)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        assert not errors, f"Concurrency errors: {errors}"
        write_s = time.perf_counter() - t0

        # Now load all 640 frames (~142.4 MiB) via worker's 4-thread load sharding
        dst_gpu = torch.zeros((64, RAW_PAGE_BYTES), dtype=torch.uint8, device=device)
        t1 = time.perf_counter()
        for chunk in range(10):
            base_f = chunk * 64
            refs = [
                FrameRef(
                    frame_id=base_f + j,
                    generation=1,
                    resource_class=7,
                    key_digest=0x100000 + base_f + j,
                )
                for j in range(64)
            ]
            worker.submit_load(100 + chunk, SlabLoadStoreSpec(refs), _make_dev_ptrs(dst_gpu, list(range(64))))
        worker.wait({100 + c for c in range(10)})
        fin = worker.get_finished()
        assert len(fin) == 10 and all(r.success for r in fin)
        read_s = time.perf_counter() - t1

        cached_after_kib = _read_meminfo_cached_kib()
        delta_cached_mib = (cached_after_kib - cached_before_kib) / 1024.0
        written_mib = (num_stress_frames * stride) / (1024 * 1024)
        print(
            f"  -> 640 frames ({written_mib:.1f} MiB): write={written_mib/write_s:.0f} MiB/s, "
            f"read={written_mib/read_s:.0f} MiB/s, OS Cached delta={delta_cached_mib:+.2f} MiB"
        )
        # O_DIRECT proof: OS page cache must NOT absorb the 142 MiB slab writes/reads
        assert delta_cached_mib < 32.0, f"O_DIRECT leak detected! Cached grew by {delta_cached_mib:.2f} MiB"
    finally:
        worker.shutdown()
        Path(slab_path).unlink(missing_ok=True)
    print("  -> PASS")


def test_5_vllm_offloading_connector_and_sink_patch(
    test_dir: Path, model_cfg_path: Path, device: torch.device
) -> None:
    print("[Gate 1.5] End-to-end vLLM OffloadingConnector (1M context DS4.1) & SinkSampler patch check...")
    from spark_ds41.model import ced
    from spark_ds41.model.ced_cache import CEDWindowManager
    from spark_ds41.model.compressor import CompressorRingManager
    from spark_ds41.runner.mixin import SparkModelRunnerMixin
    import inspect

    # Verify patch in SparkModelRunnerMixin._init_sink
    sink_src = inspect.getsource(SparkModelRunnerMixin._init_sink)
    assert '!= "OffloadingConnector"' in sink_src, "SparkModelRunnerMixin._init_sink patch missing!"

    from vllm.distributed.kv_transfer.kv_connector.v1 import KVConnectorRole
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
        OffloadingConnectorMetadata,
        TransferJob,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading_connector import (
        OffloadingConnector,
    )
    from vllm.v1.core.kv_cache_planning import (
        get_kv_cache_config_from_groups,
        get_kv_cache_groups,
    )
    from vllm.v1.core.single_type_kv_cache_manager import (
        FullAttentionManager,
        SlidingWindowManager,
    )
    from vllm.v1.kv_cache_interface import (
        AttentionSpec,
        KVCacheLayout,
        MLAAttentionSpec,
    )

    raw = json.loads(model_cfg_path.read_text(encoding="utf-8"))
    hf = SimpleNamespace(**raw["text_config"])
    boundary = ced.ced_decoder_start(hf)
    layer_configs = {}
    for lid in range(hf.num_hidden_layers + hf.num_nextn_predict_layers):
        is_draft = lid >= hf.num_hidden_layers
        ratio = hf.compress_ratios[lid] if lid < len(hf.compress_ratios) else 0
        is_kv_src = (not is_draft) and (lid in hf.kv_source_layer_ids)
        swa_spec = MLAAttentionSpec(
            block_size=128,
            num_kv_heads=1,
            max_tp_shards=1,
            head_size=512,
            state_content_bytes=528,
            dtype=torch.uint8,
            tokens_per_state=1,
            cache_dtype_str="dsv41",
            alignment=None,
            uses_only_written_slots=True,
        )
        bounded = is_draft or (boundary is not None and lid >= boundary)
        if not bounded:
            layer_configs[f"layers.{lid}.swa_cache"] = SlidingWindowManager.layer_config(
                swa_spec, sliding_window=128
            )
        else:
            layer_configs[f"layers.{lid}.swa_cache"] = CEDWindowManager.layer_config(
                swa_spec,
                sliding_window=128,
                extra_retained_tokens=int(is_draft),
                bounded_replay=True,
                replay_tokens=128,
            )
        if is_kv_src:
            main_spec = MLAAttentionSpec(
                block_size=256,
                num_kv_heads=1,
                max_tp_shards=1,
                head_size=512,
                state_content_bytes=288,
                dtype=torch.uint8,
                tokens_per_state=ratio,
                cache_dtype_str="dsv41",
                alignment=None,
                uses_only_written_slots=True,
            )
            layer_configs[f"layers.{lid}.attn"] = FullAttentionManager.layer_config(main_spec)
            idx_spec = MLAAttentionSpec(
                block_size=256,
                num_kv_heads=1,
                max_tp_shards=1,
                head_size=68,
                state_content_bytes=68,
                dtype=torch.uint8,
                tokens_per_state=ratio,
                cache_dtype_str="dsv41",
                alignment=None,
                uses_only_written_slots=True,
            )
            layer_configs[f"layers.{lid}.indexer.k_cache"] = FullAttentionManager.layer_config(
                idx_spec
            )
            if ratio == 2:
                st_spec = AttentionSpec(
                    block_size=8,
                    num_kv_heads=1,
                    max_tp_shards=1,
                    head_size=1024,
                    head_size_v=0,
                    dtype=torch.float32,
                    dcp_sharded=False,
                    uses_only_written_slots=True,
                )
                layer_configs[f"layers.{lid}.compressor.state"] = CompressorRingManager.layer_config(
                    st_spec
                )

    slab_dir = test_dir / "connector_e2e"
    slab_dir.mkdir(parents=True, exist_ok=True)
    vllm_cfg = SimpleNamespace(
        num_hash_lookahead_tokens=0,
        scheduler_config=SimpleNamespace(
            disable_hybrid_kv_cache_manager=False, max_num_seqs=4, max_num_batched_tokens=4096
        ),
        attention_config=SimpleNamespace(hisparse_config=None),
        parallel_config=SimpleNamespace(
            decode_context_parallel_size=1,
            prefill_context_parallel_size=1,
            pipeline_parallel_size=1,
            tensor_parallel_size=2,
            world_size=2,
            local_world_size=1,
            nnodes_within_dp=2,
            distributed_executor_backend="mp",
            rank=0,
            data_parallel_size=1,
            data_parallel_index=0,
            data_parallel_rank=0,
            data_parallel_rank_local=0,
            cp_kv_cache_interleave_size=1,
        ),
        model_config=SimpleNamespace(
            use_mla=True,
            dtype=torch.bfloat16,
            model="deepseek-v4.1-flash",
            max_model_len=1048576,
            get_total_num_kv_heads=lambda: 1,
        ),
        cache_config=SimpleNamespace(
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.BLHNC,
            kv_cache_layout="BLHNC",
            prefix_cache_retention_interval=8192,
            enable_prefix_caching=True,
            cache_dtype="auto",
            prefix_caching_hash_algo="sha256",
            prefix_match_unit=None,
            block_size=256,
        ),
        speculative_config=SimpleNamespace(num_speculative_tokens=4),
        kv_events_config=SimpleNamespace(enable_kv_cache_events=False),
        kv_transfer_config=SimpleNamespace(
            engine_id="gate1_ds41",
            kv_connector="OffloadingConnector",
            kv_role="kv_both",
            kv_connector_extra_config={
                "spec_name": "SparkNvmeSlabOffloadingSpec",
                "spec_module_path": "spark_ds41_kv_slab",
                "root_dir": str(slab_dir),
                "slab_bytes": 64 * 229_376,
                "staging_slots": 16,
            },
        ),
    )

    groups = get_kv_cache_groups(vllm_cfg, layer_configs)
    kv_cfg = get_kv_cache_config_from_groups(vllm_cfg, groups, num_blocks=32)

    sched_conn = OffloadingConnector(vllm_cfg, KVConnectorRole.SCHEDULER, kv_cfg)
    worker_conn = OffloadingConnector(vllm_cfg, KVConnectorRole.WORKER, kv_cfg)
    try:
        backing = torch.randint(
            0, 256, (kv_cfg.kv_cache_tensors[0].size,), dtype=torch.uint8, device=device
        )
        kv_views = {}
        for t in kv_cfg.kv_cache_tensors:
            for idx, lname in enumerate(t.layers):
                spec = layer_configs[lname].spec
                off = t.offset + idx * spec.page_size_bytes
                kv_views[lname] = torch.as_strided(
                    backing, (32, spec.page_size_bytes), (t.block_stride, 1), storage_offset=off
                )
        worker_conn.register_kv_caches(kv_views)

        # Save blocks 5, 6, 7 of FullAttention group (group_idx=7 in selected_groups)
        mgr = sched_conn.scheduler.manager
        rc = ReqContext(req_id="e2e_req")
        keys = [make_offload_key(f"e2e_blk_{i}".encode().ljust(32, b"x"), 7) for i in range(3)]
        prep = mgr.prepare_store(keys, rc, trigger=StoreTrigger.ON_COMPUTE)
        assert prep is not None and len(prep.keys_to_store) == 3

        gpu_src = GPULoadStoreSpec(
            block_ids=[5, 6, 7],
            group_sizes=[0, 0, 0, 0, 0, 0, 0, 3],
            block_indices=[0, 0, 0, 0, 0, 0, 0, 0],
        )
        saved_snapshot = backing[5 * RAW_PAGE_BYTES : 8 * RAW_PAGE_BYTES].clone()

        meta_store = OffloadingConnectorMetadata(
            store_jobs={
                1: TransferJob(req_id="e2e_req", src_spec=gpu_src, dst_spec=prep.store_spec)
            },
            load_jobs={},
            jobs_to_flush={1},
        )
        worker_conn.handle_preemptions(meta_store)
        worker_conn.get_finished(set())
        mgr.complete_store(keys, rc, trigger=StoreTrigger.ON_COMPUTE, success=True)

        # Wipe blocks 10, 11, 12 and load from NVMe into blocks 10, 11, 12
        backing[10 * RAW_PAGE_BYTES : 13 * RAW_PAGE_BYTES].zero_()
        load_spec = mgr.prepare_load(keys, rc)
        gpu_dst = GPULoadStoreSpec(
            block_ids=[10, 11, 12],
            group_sizes=[0, 0, 0, 0, 0, 0, 0, 3],
            block_indices=[0, 0, 0, 0, 0, 0, 0, 0],
        )
        meta_load = OffloadingConnectorMetadata(
            store_jobs={},
            load_jobs={
                2: TransferJob(req_id="e2e_req", src_spec=load_spec, dst_spec=gpu_dst, sync=True)
            },
            jobs_to_flush=set(),
        )
        worker_conn.bind_connector_metadata(meta_load)
        worker_conn.start_load_kv(None)  # type: ignore[arg-type]
        mgr.complete_load(keys, rc)

        restored_snapshot = backing[10 * RAW_PAGE_BYTES : 13 * RAW_PAGE_BYTES]
        assert torch.equal(saved_snapshot, restored_snapshot), "OffloadingConnector E2E mismatch!"
    finally:
        sched_conn.shutdown()
        worker_conn.shutdown()
        for f in slab_dir.glob("*.slab"):
            f.unlink(missing_ok=True)
        slab_dir.rmdir()
    print("  -> PASS")


def main() -> None:
    test_dir = Path(os.environ.get("KV_SLAB_TEST_DIR", "/kv_slab"))
    model_cfg = Path(os.environ.get("MODEL_CFG_PATH", "/model/config.json"))
    test_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")

    test_1_unaligned_odirect_roundtrip(test_dir, device)
    test_2_corruption_and_stale_generation(test_dir, device)
    test_3_custom_vtable_codec(test_dir, device)
    test_4_concurrency_lru_backpressure_and_pagecache(test_dir, device)
    test_5_vllm_offloading_connector_and_sink_patch(test_dir, model_cfg, device)
    print("\nALL GATE 1 TESTS PASSED (5/5)!")


if __name__ == "__main__":
    main()
