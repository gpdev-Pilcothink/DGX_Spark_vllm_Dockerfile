# 1M Context, 8 Concurrent Slots & Zero-GIL `O_DIRECT` NVMe KV-Cache Slab Overlay (`vLLM 0.35.0` on 2x DGX Spark GB10)

This extension builds a lightweight overlay image (`pilcothink/vllm_spark:0.35.0-ds41-1214-f1-top2-multi-kvtier`) on top of the upstream `pilcothink/vllm_spark:0.35.0-ds41-1214-f1-top2-multi` container to enable:

* **`1,048,576` (`1M`) Max Context Length** (`4x` over the `256K` baseline)
* **`8` Concurrent Serving Slots (`--max-num-seqs 8`)** (`2x` over the `4`-slot baseline) with `~4.9 GiB` free Unified Memory headroom
* **Zero-Page-Cache `O_DIRECT` NVMe KV-Cache Slab (`SparkNvmeSlabOffloadingSpec`)**: Pre-allocated `32 GiB`/rank (`149,770` frames ≈ `34M+` tokens) local NVMe 2nd-tier prefix cache using only `10.50 MiB`/rank of `4 KiB`-aligned pinned staging memory, **zero Linux OS page-cache pollution**, and **zero RoCEv2 restore contention**.

> See [README.md](README.md) for the upstream `pilcothink/vllm_spark:0.35.0-ds41-1214-f1-top2-multi` base image documentation and dual-node RoCEv2 prerequisites.

---

## Directory Layout

```text
0.35/DeepSeek-V4.1-Flash-1214/
├── README.md                     # Upstream base image & TP=2 documentation (unchanged)
├── README_KV_NVME_TIER.md        # Documentation for 1M context + 8 slots + O_DIRECT NVMe KV-Tier
├── Dockerfile.kvtier             # Overlay Dockerfile building *-multi-kvtier
├── patch_spark_ds41.py           # Compatibility patcher (SinkSampler, short-prefill lookup, DSpark UMA)
├── start_ds41_1m_kvtier.sh       # Portable dual-node launcher wrapping ../../run_cluster_dual.sh
├── spark_ds41_kv_slab/           # Out-of-tree vLLM OffloadingSpec package
│   ├── __init__.py
│   ├── _slab_io.c                # Zero-GIL POSIX O_DIRECT slab + XXH64 + cudaHostRegister C extension
│   ├── codec.py                  # Pluggable KvPageCodec VTable (default: lossless RAW pass-through)
│   └── spec.py                   # SparkNvmeSlabOffloadingSpec, LRU Manager & CUDA-stream Worker
├── test_gate1_kv_slab.py         # Standalone 5-part GPU + O_DIRECT NVMe Slab verification suite
├── verify_gate3_live_cluster.py  # Live cluster needle, eviction/restore & /proc/meminfo Cached test
└── bench_sessions_ttft.py        # Barrier-synchronized 4/8-session TTFT & parallel decode benchmark
```

---

## Why `O_DIRECT` Pre-Allocated Slab on GB10 Unified Memory?

1. **No Spare Host RAM for `/dev/shm` KV Tiers**: GB10 shares a single 128 GB LPDDR5x Unified Memory pool across CPU, GPU, and the Linux kernel. With `~103 GiB` used by MoE `expert_offload` slots + Engram and `~15.4 GiB` by Torch weights/KV/workspaces, host-RAM KV offloading directly cannibalizes Unified Memory.
2. **No `nvidia_fs` / GDS, and Buffered File I/O Pollutes OS Page Cache**: `cuFileDriverOpen()` returns `err=5001` on DGX Spark, while buffered POSIX file writes grow Linux `Cached` pages inside Unified Memory and trigger `kswapd` reclaim stalls.
3. **`4 KiB` Alignment for `227,840 B` Packed Pages**: `spark_ds41` already packs 4-bit `E2M1` Sparse-MLA KV (`288 B/state`) + `MXFP4` Indexer `k_cache` (`68 B/state`) into `227,840 B` per `256`-token block (`227,840 % 4096 = 2560`, unaligned). Adding a `64 B` `SlotHeader` (`frame_id`, monotonic `generation`, `XXH64` key & payload digests) aligns each frame to **`229,376 B` (`56 × 4096 B`, `0.67%` padding)** for pure `O_DIRECT` DMA.
4. **MoE `expert_offload` Read-Protection QoS**: Background KV Slab writes are throttled to `write_threads=1` (`QD=1`, `max_inflight_store_frames=512`) so active decode MoE/Engram NVMe reads are never starved, while foreground prefix restores run across `read_threads=4` (`QD=4`) on dedicated non-blocking CUDA streams.

---

## Quick Start (2x DGX Spark `TP=2`)

### 1. Host Sysctl & Overlay Image Build (Run on Both Head and Worker Nodes)
Ensure `pilcothink/vllm_spark:0.35.0-ds41-1214-f1-top2-multi` is already loaded on both nodes, then apply UMA memory settings and build the overlay image on **both** nodes:

```bash
sudo sysctl -w vm.swappiness=150 vm.compaction_proactiveness=20

cd DGX_Spark_vllm_Dockerfile/0.35/DeepSeek-V4.1-Flash-1214
docker build -f Dockerfile.kvtier -t pilcothink/vllm_spark:0.35.0-ds41-1214-f1-top2-multi-kvtier .
```

### 2. (Optional) Run Standalone GPU + `O_DIRECT` NVMe Slab Unit Tests
```bash
mkdir -p "$HOME/AI/ds41-kv-slab"
docker run --rm --gpus all \
  -v "$HOME/AI/ds41-kv-slab:/kv_slab" \
  -e KV_SLAB_TEST_DIR=/kv_slab \
  --entrypoint /opt/venv/bin/python3 \
  pilcothink/vllm_spark:0.35.0-ds41-1214-f1-top2-multi-kvtier \
  /opt/ds41/test_gate1_kv_slab.py
```

### 3. Launch the `1M` Context + `8` Slots + `32 GiB` NVMe Slab Cluster (Run on Head Node)
```bash
# Override WORKER_NODE_IP / MODEL_DIR / MN_IF_NAME / NCCL_HCA as needed for your fabric
MODEL_DIR="$HOME/models/DeepSeek-V4.1-Flash-1214" \
WORKER_NODE_IP="10.100.32.2" \
./start_ds41_1m_kvtier.sh
```

Common environment variable overrides in `start_ds41_1m_kvtier.sh`:
* `MAX_MODEL_LEN` (default `1048576`)
* `MAX_NUM_SEQS` (default `8`)
* `KV_CACHE_BYTES` (default `3221225472` = `3.0 GiB`/rank GPU KV pool)
* `GLOBAL_EXPERT_SLOTS` (default `10650`)
* `LONG_PREFILL_THRESHOLD` (default `3840` = `15 × 256`, satisfying `3840 + 40 <= 4096` for 8-slot `DSpark K4`)
* `KV_SLAB_GIB` (default `32` GiB/rank; set `KV_SLAB_GIB=0` to cleanly disable NVMe offloading)

### 4. Verify & Benchmark Live Cluster
```bash
# Single-session smoke, long-context passkey needle, warm cache hit & /proc/meminfo Cached check
python3 verify_gate3_live_cluster.py --context-tokens 65536

# 8-session barrier-synchronized cold prefill, multi-turn follow-up TTFT & parallel decode tok/s
python3 bench_sessions_ttft.py --num-sessions 8 --context-tokens 32768 --decode-tokens 128
```

---

## Measured Benchmarks on 2x DGX Spark (`GB10`, `TP=2`)

### 1. Standalone GPU ↔ `O_DIRECT` NVMe Slab Microbenchmark
* **Head Node (Rank 0)**: Write **`4,834 MiB/s`**, Read **`1,953 MiB/s`**, Host `Cached` delta **`+0.38 MiB`** (`5/5` integrity tests passed)
* **Worker Node (Rank 1)**: Write **`5,280 MiB/s`**, Read **`2,098 MiB/s`**, Host `Cached` delta **`+0.67 MiB`** (`5/5` integrity tests passed)

### 2. Forced 100% GPU Eviction → Pure `O_DIRECT` NVMe Slab Restore
 (`45,874`-token session evicted completely from GPU memory by 10 subsequent `~45.9K`-token sessions; verified `vllm:prefix_cache_hits_total = 0.0`):
* **Restored Tokens**: **`45,824` tokens (`179 × 256`)** via `external_kv_transfer`
* **Pure NVMe → GPU Transfer Time**: **`23.59 ms`** (`84.76 MiB` cluster-wide = **`3,426 MiB/s` aggregate / `1,713 MiB/s` per rank**)
* **TTFT Improvement**: **`14.584 s` (Cold) → `0.599 s` (NVMe Restored) (`24.4x` speedup)**, 100% bit-exact passkey match
* **Host OS Page Cache (`Cached`) Delta**: **`-2.1 MiB`** after `1.03 GiB`/rank (`2.06 GiB` total) slab writes & reads

### 3. Production `1M` Context + `8` Concurrent Agent Sessions (`t = 0` Barrier Release)
* **Post-Capture Memory Headroom (`Rank 0`)**: **`free_memory = 4.91 GiB`**, `Swap = 36 MiB`, `vllm:num_preemptions_total = 0`
* **Single-Stream `DSpark K=4` Decode**: **`29.14 tok/s`**
* **8 Simultaneous Agent Multi-Turn Follow-Ups (`~30.2K` tokens × 8 sessions)**: All 8 sessions receive first token in **`3.05 s – 4.97 s`** (`8/8` exact passkey match)
* **8 Simultaneous Sustained Parallel Decodes (`128` generated tokens × 8 sessions = `1,024` tokens)**: TTFT **`2.03 – 4.22 s`**, **`9.50 – 11.21 tok/s` per session**, **`74.79 tok/s` aggregate cluster decode throughput** (`2.57x` over single-stream).
