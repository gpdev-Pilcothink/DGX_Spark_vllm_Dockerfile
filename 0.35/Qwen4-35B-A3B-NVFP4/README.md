# Qwen4-35B-A3B NVFP4 on DGX Spark

Serve the NVFP4 checkpoint on one or two NVIDIA DGX Spark systems with vLLM. Both options use B12X QSA, B12X Linear and MoE, FP8 KV cache, two MTP draft tokens per step, and a GPU-resident BF16 N-gram table. This release fixes Claude Code Tool Search requests containing `tool_reference` blocks on `POST /v1/messages` through the Python frontend.

> [!IMPORTANT]
> Before using Option B, complete the [Multi-Node Cluster Setup](https://github.com/gpdev-Pilcothink/DGX_Spark_vllm_Dockerfile#multi-node-cluster-setup) and verify communication between both Sparks with the NVIDIA [connection](https://build.nvidia.com/spark/connect-multiple-sparks) and [NCCL](https://build.nvidia.com/spark/nccl/stacked-sparks) playbooks.

> [!WARNING]
> **`run_cluster_dual.sh` must be present on the head DGX Spark for Option B.** Pulling the Docker image does not install the launcher. [Download `run_cluster_dual.sh`](https://github.com/gpdev-Pilcothink/DGX_Spark_vllm_Dockerfile/blob/b13f064cb3e6e04c2969e981f07717b220005db3/run_cluster_dual.sh) separately and run the dual launch command from its directory.

## Prerequisites

- One DGX Spark for Option A, or two for Option B. Each node needs Docker and NVIDIA GPU container support.
- The Hugging Face CLI (`hf`) and local storage for the checkpoint.
- For Option B, the head needs passwordless SSH and permission to run Docker on the worker.

## Download the Model

The [Pilcothink NVFP4 checkpoint](https://huggingface.co/Pilcothink/Qwen4-35B-A3B-NVFP4-spark) applies W4A4 NVFP4 to the routed experts in both the main model and its built-in MTP layer.

| Checkpoint tensor weights | Original BF16 | NVFP4 | Reduction |
|---|---:|---:|---:|
| Excluding the N-gram embedding table | 72.69 GB | 23.22 GB | 49.47 GB (68.05%) |
| Full checkpoint | 113.65 GB | 64.18 GB | 49.47 GB (43.53%) |

The BF16 N-gram embedding table is 40.96 GB in both checkpoints. These sizes use the Safetensors tensor payload. For Option B, download the same checkpoint revision to matching absolute host paths on both nodes and use the same absolute HF cache path.

```bash
HOST_AI_DIR="$HOME/AI"
MODEL_ROOT="$HOST_AI_DIR/Model"
MODEL_NAME=Qwen4-35B-A3B-NVFP4-spark
HF_CACHE_DIR="$HOST_AI_DIR/vllm/hf_cache"

mkdir -p "$MODEL_ROOT" "$HF_CACHE_DIR"

hf download Pilcothink/Qwen4-35B-A3B-NVFP4-spark \
  --local-dir "$MODEL_ROOT/$MODEL_NAME"
```

## Pull the Docker Image

Set `pilcothink/vllm_spark:0.35-qwen4-b12x` to the published B12X image reference. For Option B, pull the image on both nodes and use the same image digest.

```bash
VLLM_IMAGE='pilcothink/vllm_spark:0.35-qwen4-b12x'

docker pull "$VLLM_IMAGE"
```

## Option A. Single DGX Spark (TP1)

Run on the Spark where you downloaded the model and pulled the image.

```bash
docker run --rm \
  --gpus all \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -p 8000:8000 \
  -v "$MODEL_ROOT:/models:ro" \
  -v "$HF_CACHE_DIR:/root/.cache/huggingface" \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e QWEN4_B12X_QSA=1 \
  "$VLLM_IMAGE" "/models/$MODEL_NAME" \
  --served-model-name "$MODEL_NAME" \
  --host 0.0.0.0 \
  --port 8000 \
  --tensor-parallel-size 1 \
  --trust-remote-code \
  --load-format safetensors \
  --dtype bfloat16 \
  --quantization modelopt_mixed \
  --linear-backend b12x \
  --moe-backend b12x \
  --engram-config '{"cpu_offload":false,"disk_offload":false}' \
  --gpu-memory-utilization 0.85 \
  --kv-cache-memory-bytes 12500000000 \
  --kv-cache-dtype fp8 \
  --attention-config.indexer_kv_dtype fp8 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --max-model-len 262144 \
  --max-num-seqs 50 \
  --max-num-batched-tokens 4096 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,3,4,5,6,7,8,12,16,20,24,28,32,36,40,44,48,50]}' \
  --reasoning-parser qwen4 \
  --tool-call-parser qwen4 \
  --enable-auto-tool-choice \
  --speculative-config '{"method":"mtp","quantization":"modelopt_mixed","num_speculative_tokens":2,"moe_backend":"b12x","index_share_for_mtp_iteration":true}'
```

Use the API at `http://<SPARK_HOST>:8000/v1` and the model ID `Qwen4-35B-A3B-NVFP4-spark`.

## Option B. Dual DGX Spark (TP2)

### Download the launcher on the head

```bash
mkdir -p "$HOME/dgx-spark-vllm"
cd "$HOME/dgx-spark-vllm"

curl -fL \
  https://raw.githubusercontent.com/gpdev-Pilcothink/DGX_Spark_vllm_Dockerfile/b13f064cb3e6e04c2969e981f07717b220005db3/run_cluster_dual.sh \
  -o run_cluster_dual.sh
```

### Start from the head

Run from the launcher directory in the shell where you set the image and model variables. Set the fabric interface, RDMA HCA, and worker fabric IP from your tested cluster. This example assumes the same interface and HCA names on both nodes. Stop any single-node serving instance before starting the cluster.

```bash
cd "$HOME/dgx-spark-vllm"

MN_IF_NAME="<FABRIC_INTERFACE>"
NCCL_HCA="<RDMA_HCA>"
WORKER_NODE_IP="<WORKER_FABRIC_IP>"
VLLM_HOST_IP=$(ip -4 -o addr show "$MN_IF_NAME" | awk 'NR==1 {split($4,a,"/"); print a[1]}')

echo "Head IP: $VLLM_HOST_IP"
echo "Worker IP: $WORKER_NODE_IP"

bash run_cluster_dual.sh "$VLLM_IMAGE" "$VLLM_HOST_IP" \
  --head "$HF_CACHE_DIR" \
  --no-ray \
  --workers "$WORKER_NODE_IP" \
  --master-port 29501 \
  --ipc=host \
  --privileged \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -v "$MODEL_ROOT:/models:ro" \
  -e NCCL_SOCKET_IFNAME="$MN_IF_NAME" \
  -e NCCL_IB_HCA="$NCCL_HCA" \
  -e NCCL_IB_DISABLE=0 \
  -e NCCL_IGNORE_CPU_AFFINITY=1 \
  -e GLOO_SOCKET_IFNAME="$MN_IF_NAME" \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e QWEN4_B12X_QSA=1 \
  -- \
  vllm serve "/models/$MODEL_NAME" \
    --served-model-name "$MODEL_NAME" \
    --host 0.0.0.0 \
    --port 8000 \
    --distributed-executor-backend mp \
    --tensor-parallel-size 2 \
    --mm-encoder-tp-mode data \
    --trust-remote-code \
    --load-format safetensors \
    --dtype bfloat16 \
    --quantization modelopt_mixed \
    --linear-backend b12x \
    --moe-backend b12x \
    --engram-config '{"cpu_offload":false,"disk_offload":false}' \
    --gpu-memory-utilization 0.85 \
    --kv-cache-memory-bytes 50000000000 \
    --kv-cache-dtype fp8 \
    --attention-config.indexer_kv_dtype fp8 \
    --enable-prefix-caching \
    --enable-chunked-prefill \
    --max-model-len 262144 \
    --max-num-seqs 50 \
    --max-num-batched-tokens 4096 \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,3,4,5,6,7,8,12,16,20,24,28,32,36,40,44,48,50]}' \
    --reasoning-parser qwen4 \
    --tool-call-parser qwen4 \
    --enable-auto-tool-choice \
    --speculative-config '{"method":"mtp","quantization":"modelopt_mixed","num_speculative_tokens":2,"moe_backend":"b12x","index_share_for_mtp_iteration":true}'
```

The launcher starts the worker rank over SSH. Clients use `http://<HEAD_LAN_IP>:8000/v1` and the same API model ID as Option A.

## Test Results

### Inference speed on one DGX Spark

`llama-benchy` ran one request at a time with a 2,048-token prefill and a 256-token generation target. Across the five matched context depths, the measured NVFP4 B12X/MTP 2 setup delivered **2.48–3.03× prefill throughput** and **1.86–1.98× decode throughput** compared with the previously published BF16 setup. [Original DGX Spark measurements](https://github.com/gpdev-Pilcothink/DGX_Spark_vllm_Dockerfile/blob/main/0.34/Qwen4-35B-A3B/README.md#inference-speed-on-one-dgx-spark).

**Original Qwen4-35B-A3B (BF16)**

| Test | Throughput (tok/s) | Peak (tok/s) | TTFR (ms) | Estimated prefill time (ms) | End-to-end TTFT (ms) |
|---|---:|---:|---:|---:|---:|
| pp2048 | 1858.30 ± 37.98 | | 935.81 ± 30.83 | 930.83 ± 30.83 | 935.81 ± 30.83 |
| tg256 | 34.64 ± 1.38 | 42.33 ± 2.87 | | | |
| pp2048 @ d1024 | 1706.04 ± 46.26 | | 1508.80 ± 88.46 | 1503.82 ± 88.46 | 1508.80 ± 88.46 |
| tg256 @ d1024 | 30.61 ± 1.80 | 42.00 ± 0.82 | | | |
| pp2048 @ d4096 | 1834.20 ± 33.28 | | 2836.43 ± 23.45 | 2831.46 ± 23.45 | 2836.43 ± 23.45 |
| tg256 @ d4096 | 30.96 ± 1.92 | 41.33 ± 0.94 | | | |
| pp2048 @ d8192 | 1899.87 ± 121.05 | | 4595.67 ± 320.21 | 4590.70 ± 320.21 | 4595.67 ± 320.21 |
| tg256 @ d8192 | 32.67 ± 2.84 | 41.33 ± 1.89 | | | |
| pp2048 @ d16384 | 1868.65 ± 87.63 | | 8449.03 ± 362.26 | 8444.06 ± 362.26 | 8449.03 ± 362.26 |
| tg256 @ d16384 | 32.90 ± 0.69 | 41.00 ± 2.16 | | | |

**Qwen4-35B-A3B-NVFP4-spark (B12X, MTP 2)**

| Test | Throughput (tok/s) | Peak (tok/s) | TTFR (ms) | Estimated prefill time (ms) | End-to-end TTFT (ms) |
|---|---:|---:|---:|---:|---:|
| pp2048 | 4,606.07 ± 273.99 |  | 389.29 ± 30.60 | 382.16 ± 30.60 | 389.29 ± 30.60 |
| tg256 | 66.14 ± 3.18 | 73.00 ± 2.16 |  |  |  |
| pp2048 @ d1024 | 5,174.46 ± 47.12 |  | 522.14 ± 5.71 | 515.02 ± 5.71 | 522.14 ± 5.71 |
| tg256 @ d1024 | 60.49 ± 1.12 | 68.67 ± 0.47 |  |  |  |
| pp2048 @ d4096 | 5,360.58 ± 6.04 |  | 996.50 ± 8.66 | 989.37 ± 8.66 | 996.50 ± 8.66 |
| tg256 @ d4096 | 60.61 ± 2.46 | 74.33 ± 1.70 |  |  |  |
| pp2048 @ d8192 | 5,166.41 ± 20.78 |  | 1,727.89 ± 7.43 | 1,720.76 ± 7.43 | 1,727.89 ± 7.43 |
| tg256 @ d8192 | 60.64 ± 3.87 | 74.33 ± 4.03 |  |  |  |
| pp2048 @ d16384 | 5,125.03 ± 27.29 |  | 3,060.22 ± 18.47 | 3,053.09 ± 18.47 | 3,060.22 ± 18.47 |
| tg256 @ d16384 | 63.78 ± 1.12 | 72.00 ± 0.82 |  |  |  |
| pp2048 @ d131072 | 4,947.30 ± 12.49 |  | 22,950.82 ± 51.06 | 22,943.70 ± 51.06 | 22,950.82 ± 51.06 |
| tg256 @ d131072 | 64.77 ± 1.75 | 74.33 ± 1.70 |  |  |  |

### Tool calling

| Metric | Original BF16 | NVFP4 |
|---|---:|---:|
| Score | 91/100 | 92/100 |
| Points earned | 189/208 | 192/208 |
| Passed / partial / failed | 90 / 9 / 5 | 90 / 12 / 2 |

The NVFP4 run used tool-eval-bench `v3.1.1.dev12+g559045414` and vLLM `0.35.0rc0.post0.dev375+g185893da.cu132.qwen4.b12x`. It recorded one tenant-isolation warning (TC-92).

## Sources

- [Qwen4-35B-A3B base model](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/c06f0c1)
- [Pilcothink NVFP4 model card](https://huggingface.co/Pilcothink/Qwen4-35B-A3B-NVFP4-spark)
- [Previously published BF16 speed and tool-calling baseline](https://huggingface.co/Pilcothink/Qwen4-35B-A3B-int4-AutoRound#evaluation)
- [eugr/spark-vllm-docker](https://github.com/eugr/spark-vllm-docker) — DGX Spark Docker and cluster launch reference
- [Local Inference Lab FlashInfer](https://github.com/local-inference-lab/flashinfer)
