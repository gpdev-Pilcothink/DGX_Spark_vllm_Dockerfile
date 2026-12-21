#!/bin/bash
#
# start_ds41_1m_kvtier.sh
# Launch DeepSeek-V4.1-Flash-1214 (TP=2, DSpark K4, 1M Context, 8 Slots)
# with O_DIRECT NVMe KV-Cache Slab on 2x NVIDIA DGX Spark (GB10).
#
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -z "${LAUNCHER_DIR:-}" ]]; then
  if [[ -f "$SCRIPT_DIR/../../run_cluster_dual.sh" ]]; then
    LAUNCHER_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
  elif [[ -f "$SCRIPT_DIR/../../../run_cluster_dual.sh" ]]; then
    LAUNCHER_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"
  else
    LAUNCHER_DIR="$HOME/DGX_Spark_vllm_Dockerfile"
  fi
fi

VLLM_IMAGE="${VLLM_IMAGE:-pilcothink/vllm_spark:0.35.0-ds41-1214-f1-top2-multi-kvtier}"

MODEL_DIR="${MODEL_DIR:-$HOME/models/DeepSeek-V4.1-Flash-1214}"
HOST_AI_DIR="${HOST_AI_DIR:-$HOME/AI}"
HF_CACHE_DIR="${HF_CACHE_DIR:-$HOST_AI_DIR/vllm/hf_cache}"
CACHE_DIR="${CACHE_DIR:-$HOST_AI_DIR/ds41-1214-tp2}"
KV_SLAB_DIR="${KV_SLAB_DIR:-$HOST_AI_DIR/ds41-kv-slab}"

MN_IF_NAME="${MN_IF_NAME:-enp1s0f1np1}"
NCCL_HCA="${NCCL_HCA:-rocep1s0f1,roceP2p1s0f1}"
WORKER_NODE_IP="${WORKER_NODE_IP:-10.100.32.2}"
CONTAINER_NAME="${CONTAINER_NAME:-ds41-1214-kvtier}"
API_PORT="${API_PORT:-8000}"
MASTER_PORT="${MASTER_PORT:-29501}"

# Production Profile: 1M context + 8 concurrent slots + 3.0 GiB GPU KV Pool + 32 GiB O_DIRECT NVMe Slab
MAX_MODEL_LEN="${MAX_MODEL_LEN:-1048576}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-8}"
KV_CACHE_BYTES="${KV_CACHE_BYTES:-3221225472}"
GLOBAL_EXPERT_SLOTS="${GLOBAL_EXPERT_SLOTS:-10650}"
CUDAGRAPH_CAPTURE_SIZES="${CUDAGRAPH_CAPTURE_SIZES:-[1,2,3,4,6,8,12,16,20,24,32,40]}"
MAX_CUDAGRAPH_CAPTURE_SIZE="${MAX_CUDAGRAPH_CAPTURE_SIZE:-40}"
LONG_PREFILL_THRESHOLD="${LONG_PREFILL_THRESHOLD:-3840}"

# NVMe KV-Tier parameters (set KV_SLAB_GIB=0 to disable NVMe offloading cleanly)
KV_SLAB_GIB="${KV_SLAB_GIB:-32}"
KV_SLAB_CODEC="${KV_SLAB_CODEC:-raw}"
KV_SLAB_STAGING_SLOTS="${KV_SLAB_STAGING_SLOTS:-48}"
KV_SLAB_READ_THREADS="${KV_SLAB_READ_THREADS:-4}"
KV_SLAB_WRITE_THREADS="${KV_SLAB_WRITE_THREADS:-1}"
KV_SLAB_MAX_INFLIGHT="${KV_SLAB_MAX_INFLIGHT:-512}"

mkdir -p "$HF_CACHE_DIR" "$CACHE_DIR" "$KV_SLAB_DIR"
rm -f "$KV_SLAB_DIR"/kv_slab_*.slab
ssh -o BatchMode=yes "$WORKER_NODE_IP" "mkdir -p '$HF_CACHE_DIR' '$CACHE_DIR' '$KV_SLAB_DIR' && rm -f '$KV_SLAB_DIR'/kv_slab_*.slab"

VLLM_HOST_IP=$(ip -4 -o addr show "$MN_IF_NAME" | awk 'NR==1 {split($4,a,"/"); print a[1]}')

echo "=================================================================="
echo " DeepSeek-V4.1-Flash-1214 TP2 + O_DIRECT NVMe KV-Tier Launcher"
echo " Image         : $VLLM_IMAGE"
echo " Launcher Dir  : $LAUNCHER_DIR"
echo " Head / Worker : $VLLM_HOST_IP / $WORKER_NODE_IP ($NCCL_HCA)"
echo " Max Context   : $MAX_MODEL_LEN tokens | Slots: $MAX_NUM_SEQS"
echo " GPU KV Pool   : $KV_CACHE_BYTES bytes | MoE Global Slots: $GLOBAL_EXPERT_SLOTS"
echo " NVMe KV Slab  : ${KV_SLAB_GIB} GiB/rank @ $KV_SLAB_DIR (codec=$KV_SLAB_CODEC)"
echo "=================================================================="

KV_TRANSFER_ARGS=()
if awk "BEGIN {exit !($KV_SLAB_GIB > 0)}"; then
  KV_TRANSFER_JSON=$(printf '{"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_connector_extra_config":{"spec_name":"SparkNvmeSlabOffloadingSpec","spec_module_path":"spark_ds41_kv_slab","root_dir":"/kv_slab","slab_gib":%s,"codec":"%s","staging_slots":%d,"read_threads":%d,"write_threads":%d,"max_inflight_store_frames":%d,"offload_prompt_only":false}}' \
    "$KV_SLAB_GIB" "$KV_SLAB_CODEC" "$KV_SLAB_STAGING_SLOTS" "$KV_SLAB_READ_THREADS" "$KV_SLAB_WRITE_THREADS" "$KV_SLAB_MAX_INFLIGHT")
  KV_TRANSFER_ARGS=(--kv-transfer-config "$KV_TRANSFER_JSON")
fi

ADDITIONAL_CFG_JSON=$(printf '{"ced":{"prefix_extend":false,"replay_window":128},"display_carveout_weights":true,"expert_offload":{"cache_dir":"/cache/ds41_expert_slots","global_pool":true,"global_slots":%d,"half_life":32,"hotlist":"multidomain","hotlist_mode":"pure","lookahead":true,"lookahead_cap":2,"lookahead_topk":6,"lru_window_frac":0.5,"prefill_protect_rows":24,"slots":240,"static_slots":0},"l2_prefetch":{"enabled":true,"ffn_mb":12,"grid":2,"next_mb":12,"wo_bands":"17-32=12","wo_mb":15},"sink":{"enabled":true}}' \
  "$GLOBAL_EXPERT_SLOTS")

cd "$LAUNCHER_DIR"

exec bash run_cluster_dual.sh "$VLLM_IMAGE" "$VLLM_HOST_IP" \
  --head "$HF_CACHE_DIR" \
  --no-ray \
  --workers "$WORKER_NODE_IP" \
  --master-port "$MASTER_PORT" \
  --container-name "$CONTAINER_NAME" \
  --ipc=host \
  --device=/dev/infiniband \
  --cap-add=IPC_LOCK \
  --security-opt seccomp=unconfined \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  --ulimit core=0 \
  --cpuset-cpus=0-9,15-19 \
  -v "$MODEL_DIR:/model:ro" \
  -v "$CACHE_DIR:/cache" \
  -v "$KV_SLAB_DIR:/kv_slab" \
  -e NCCL_SOCKET_IFNAME="$MN_IF_NAME" \
  -e NCCL_IB_HCA="$NCCL_HCA" \
  -e NCCL_IB_DISABLE=0 \
  -e NCCL_IGNORE_CPU_AFFINITY=1 \
  -e GLOO_SOCKET_IFNAME="$MN_IF_NAME" \
  -e SPARKNET_ROCE_HCA="$NCCL_HCA" \
  -- \
  vllm serve /model \
    --served-model-name deepseek-v4.1-flash \
    --host 0.0.0.0 \
    --port "$API_PORT" \
    --distributed-executor-backend mp \
    --tensor-parallel-size 2 \
    --load-format direct \
    --dtype bfloat16 \
    --attention-backend TILELANG \
    --linear-backend tilelang \
    --moe-backend tilelang \
    --engram-config '{"table_memory":"disk","disk_resident_scales":false,"projection_tp":true}' \
    --additional-config "$ADDITIONAL_CFG_JSON" \
    --gpu-memory-utilization 0.82 \
    --kv-cache-memory-bytes "$KV_CACHE_BYTES" \
    --mm-processor-cache-gb 0 \
    --block-size 256 \
    --enable-prefix-caching \
    --prefix-cache-retention-interval 8192 \
    --enable-chunked-prefill \
    --max-model-len "$MAX_MODEL_LEN" \
    --max-num-seqs "$MAX_NUM_SEQS" \
    --max-num-batched-tokens 4096 \
    --long-prefill-token-threshold "$LONG_PREFILL_THRESHOLD" \
    --compilation-config "{\"cudagraph_mode\":\"PIECEWISE\",\"custom_ops\":[\"all\"],\"cudagraph_capture_sizes\":${CUDAGRAPH_CAPTURE_SIZES}}" \
    --max-cudagraph-capture-size "$MAX_CUDAGRAPH_CAPTURE_SIZE" \
    --no-enable-flashinfer-autotune \
    --tokenizer-mode deepseek_v41 \
    --reasoning-parser deepseek_v41 \
    --tool-call-parser deepseek_v41 \
    --enable-auto-tool-choice \
    --speculative-config '{"method":"dspark","num_speculative_tokens":4,"draft_tensor_parallel_size":2,"attention_backend":"TILELANG","draft_sample_method":"greedy","rejection_sample_method":"block","enable_adaptive_verification":true}' \
    "${KV_TRANSFER_ARGS[@]}"
