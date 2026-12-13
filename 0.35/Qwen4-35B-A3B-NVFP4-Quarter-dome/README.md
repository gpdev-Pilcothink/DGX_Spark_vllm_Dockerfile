# Qwen4-35B-A3B-NVFP4-Quarter-dome on DGX Spark

Serve Quarter-dome with its DFlash2 draft on one or two NVIDIA DGX Spark systems. The target uses B12X QSA, B12X Linear, Marlin W4A16 MoE, NVFP4 KV cache, and an FP8 indexer cache. The draft uses FlashInfer attention and a separate BF16 KV cache. The Python frontend handles Claude Code Tool Search requests containing `tool_reference` blocks on `POST /v1/messages`.

> [!IMPORTANT]
> **Complete the [Multi-Node Cluster Setup](https://github.com/gpdev-Pilcothink/DGX_Spark_vllm_Dockerfile#multi-node-cluster-setup) and verify communication between both Sparks before using Options C or D.** Follow NVIDIA's [connection](https://build.nvidia.com/spark/connect-multiple-sparks) and [NCCL](https://build.nvidia.com/spark/nccl/stacked-sparks) playbooks.

> [!WARNING]
> **`run_cluster_dual.sh` must be present on the head DGX Spark for Options C and D.** Pulling the Docker image does not install the launcher. [Download `run_cluster_dual.sh`](https://github.com/gpdev-Pilcothink/DGX_Spark_vllm_Dockerfile/blob/b13f064cb3e6e04c2969e981f07717b220005db3/run_cluster_dual.sh) separately and run the launch command from its directory.

## Prerequisites

- One DGX Spark for Options A and B, or two for Options C and D. Each Spark needs Docker and NVIDIA GPU container support.
- The Hugging Face CLI (`hf`) and local SSD space for both checkpoints.
- For Options C and D, the head needs passwordless SSH and permission to run Docker on the worker. Use matching absolute model and cache paths and the same image digest on both nodes.

## Download Both Checkpoints

The [Quarter-dome target](https://huggingface.co/Pilcothink/Qwen4-35B-A3B-NVFP4-Quarter-dome) uses an NVFP4 W4A16 verification head. Its tensor weights total **63.45 GB**, including **40.96 GB** of BF16 N-gram embeddings. The target weighs **22.49 GB** excluding the N-gram table. The [DFlash2 draft](https://huggingface.co/Pilcothink/Qwen4-35B-A3B-DFlash2-NVFP4-Quarter-dome) weighs **707.09 MB**, including its dedicated W4A4 head.

Run the downloads on both nodes for Options C and D. For Options B and D, keep the target checkpoint on each Spark's local SSD. vLLM reads the required BF16 N-gram rows directly from the checkpoint files.

```bash
HOST_AI_DIR="$HOME/AI"
MODEL_ROOT="$HOST_AI_DIR/Model"
HF_CACHE_DIR="$HOST_AI_DIR/vllm/hf_cache"
TARGET_MODEL=Qwen4-35B-A3B-NVFP4-Quarter-dome
DRAFT_MODEL=Qwen4-35B-A3B-DFlash2-NVFP4-Quarter-dome

mkdir -p "$MODEL_ROOT" "$HF_CACHE_DIR"

hf download "Pilcothink/$TARGET_MODEL" \
  --local-dir "$MODEL_ROOT/$TARGET_MODEL"

hf download "Pilcothink/$DRAFT_MODEL" \
  --local-dir "$MODEL_ROOT/$DRAFT_MODEL"
```

## Pull the Docker Image

Pull the Next Mix image on each Spark. Keep the image and model variables set in the shell used to launch serving.

```bash
VLLM_IMAGE='pilcothink/vllm_spark:0.35-qwen4-b12x-dflash2-next-mix'

docker pull "$VLLM_IMAGE"
```

## Serving Options

| Option | DGX Spark configuration | N-gram storage | KV cache per rank |
|---|---|---|---:|
| A | Single Spark (TP1) | Resident | 16 GB |
| B | Single Spark (TP1) | Local SSD, row-wise reads | 16 GB |
| C | Dual Spark (TP2) | Resident | 50 GB |
| D | Dual Spark (TP2) | Local SSD, row-wise reads | 50 GB |

Next Mix captures attention inputs at zero-based layers 20, 24, 28, 32 and 36. The commands use four DFlash2 draft tokens per step. Set `num_speculative_tokens` in `--speculative-config` to an integer from 1 through 7 to adjust it. Keep normal network access for FlashInfer's XQA kernel artifacts when the image lacks the matching cubins.

## Option A. Single DGX Spark with Resident N-gram Embeddings

### Open the container

```bash
docker run -it \
  --rm \
  --gpus all \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -p 8000:8000 \
  -v "$HOST_AI_DIR:/workspace:ro" \
  -v "$HF_CACHE_DIR:/root/.cache/huggingface" \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e QWEN4_B12X_QSA=1 \
  --entrypoint /bin/bash \
  "$VLLM_IMAGE"
```

### Run vLLM inside the container

```bash
vllm serve /workspace/Model/Qwen4-35B-A3B-NVFP4-Quarter-dome \
  --served-model-name Qwen4-35B-A3B-NVFP4-Quarter-dome \
  --host 0.0.0.0 \
  --port 8000 \
  --tensor-parallel-size 1 \
  --trust-remote-code \
  --load-format safetensors \
  --dtype bfloat16 \
  --quantization modelopt_mixed \
  --linear-backend b12x \
  --moe-backend marlin \
  --engram-config '{"cpu_offload":false,"disk_offload":false}' \
  --gpu-memory-utilization 0.85 \
  --kv-cache-memory-bytes 16000000000 \
  --kv-cache-dtype nvfp4 \
  --attention-config.indexer_kv_dtype fp8 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --max-model-len 1048576 \
  --max-num-seqs 50 \
  --max-num-batched-tokens 4096 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,3,4,5,6,7,8,12,16,20,24,28,32,36,40,44,48,50]}' \
  --reasoning-parser qwen4 \
  --tool-call-parser qwen4 \
  --enable-auto-tool-choice \
  --speculative-config '{"method":"dflash","model":"/workspace/Model/Qwen4-35B-A3B-DFlash2-NVFP4-Quarter-dome","num_speculative_tokens":4,"draft_sample_method":"probabilistic","rejection_sample_method":"block","attention_backend":"FLASHINFER","kv_cache_dtype":"bfloat16","moe_backend":"auto"}'
```

## Option B. Single DGX Spark with N-gram SSD Offload

### Open the container

```bash
docker run -it \
  --rm \
  --gpus all \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -p 8000:8000 \
  -v "$HOST_AI_DIR:/workspace:ro" \
  -v "$HF_CACHE_DIR:/root/.cache/huggingface" \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e QWEN4_B12X_QSA=1 \
  --entrypoint /bin/bash \
  "$VLLM_IMAGE"
```

### Run vLLM inside the container

```bash
vllm serve /workspace/Model/Qwen4-35B-A3B-NVFP4-Quarter-dome \
  --served-model-name Qwen4-35B-A3B-NVFP4-Quarter-dome \
  --host 0.0.0.0 \
  --port 8000 \
  --tensor-parallel-size 1 \
  --trust-remote-code \
  --load-format safetensors \
  --dtype bfloat16 \
  --quantization modelopt_mixed \
  --linear-backend b12x \
  --moe-backend marlin \
  --engram-config '{"cpu_offload":false,"disk_offload":true}' \
  --gpu-memory-utilization 0.85 \
  --kv-cache-memory-bytes 16000000000 \
  --kv-cache-dtype nvfp4 \
  --attention-config.indexer_kv_dtype fp8 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --max-model-len 1048576 \
  --max-num-seqs 50 \
  --max-num-batched-tokens 4096 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,3,4,5,6,7,8,12,16,20,24,28,32,36,40,44,48,50]}' \
  --reasoning-parser qwen4 \
  --tool-call-parser qwen4 \
  --enable-auto-tool-choice \
  --speculative-config '{"method":"dflash","model":"/workspace/Model/Qwen4-35B-A3B-DFlash2-NVFP4-Quarter-dome","num_speculative_tokens":4,"draft_sample_method":"probabilistic","rejection_sample_method":"block","attention_backend":"FLASHINFER","kv_cache_dtype":"bfloat16","moe_backend":"auto"}'
```

## Option C. Dual DGX Spark with Resident N-gram Embeddings

### Download the launcher on the head

```bash
mkdir -p "$HOME/dgx-spark-vllm"
cd "$HOME/dgx-spark-vllm"

curl -fL \
  https://raw.githubusercontent.com/gpdev-Pilcothink/DGX_Spark_vllm_Dockerfile/b13f064cb3e6e04c2969e981f07717b220005db3/run_cluster_dual.sh \
  -o run_cluster_dual.sh
```

### Start from the head

Set the fabric interface, RDMA HCA, and worker fabric IP from your tested cluster. This example assumes the same interface and HCA names on both nodes. Stop any single-Spark service using port 8000 before starting the cluster.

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
  -v "$HOST_AI_DIR:/workspace:ro" \
  -e NCCL_SOCKET_IFNAME="$MN_IF_NAME" \
  -e NCCL_IB_HCA="$NCCL_HCA" \
  -e NCCL_IB_DISABLE=0 \
  -e NCCL_IGNORE_CPU_AFFINITY=1 \
  -e GLOO_SOCKET_IFNAME="$MN_IF_NAME" \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e QWEN4_B12X_QSA=1 \
  -- \
  vllm serve /workspace/Model/Qwen4-35B-A3B-NVFP4-Quarter-dome \
    --served-model-name Qwen4-35B-A3B-NVFP4-Quarter-dome \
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
    --moe-backend marlin \
    --engram-config '{"cpu_offload":false,"disk_offload":false}' \
    --gpu-memory-utilization 0.85 \
    --kv-cache-memory-bytes 50000000000 \
    --kv-cache-dtype nvfp4 \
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
    --speculative-config '{"method":"dflash","model":"/workspace/Model/Qwen4-35B-A3B-DFlash2-NVFP4-Quarter-dome","num_speculative_tokens":4,"draft_sample_method":"probabilistic","rejection_sample_method":"block","attention_backend":"FLASHINFER","kv_cache_dtype":"bfloat16","moe_backend":"auto"}'
```

## Option D. Dual DGX Spark with N-gram SSD Offload

Download the launcher on the head as shown in Option C. Run from its directory. Each Spark reads its own local copy of the target checkpoint.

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
  -v "$HOST_AI_DIR:/workspace:ro" \
  -e NCCL_SOCKET_IFNAME="$MN_IF_NAME" \
  -e NCCL_IB_HCA="$NCCL_HCA" \
  -e NCCL_IB_DISABLE=0 \
  -e NCCL_IGNORE_CPU_AFFINITY=1 \
  -e GLOO_SOCKET_IFNAME="$MN_IF_NAME" \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e QWEN4_B12X_QSA=1 \
  -- \
  vllm serve /workspace/Model/Qwen4-35B-A3B-NVFP4-Quarter-dome \
    --served-model-name Qwen4-35B-A3B-NVFP4-Quarter-dome \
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
    --moe-backend marlin \
    --engram-config '{"cpu_offload":false,"disk_offload":true}' \
    --gpu-memory-utilization 0.85 \
    --kv-cache-memory-bytes 50000000000 \
    --kv-cache-dtype nvfp4 \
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
    --speculative-config '{"method":"dflash","model":"/workspace/Model/Qwen4-35B-A3B-DFlash2-NVFP4-Quarter-dome","num_speculative_tokens":4,"draft_sample_method":"probabilistic","rejection_sample_method":"block","attention_backend":"FLASHINFER","kv_cache_dtype":"bfloat16","moe_backend":"auto"}'
```

Connect to `http://<SPARK_HOST>:8000/v1` on the single Spark or the dual setup's head. Use `Qwen4-35B-A3B-NVFP4-Quarter-dome` as the API model ID.

## Test Results

### Inference speed on one DGX Spark

Option A with Next Mix, Marlin and four DFlash2 draft tokens reached **106.36 tok/s** at depth 0 and **102.80 tok/s** at depth 524,288. These `llama-benchy` results use `pp2048` and `tg256` with resident N-gram embeddings and a 1,048,576-token context limit.

| Context depth | pp2048 (tok/s) | tg256 (tok/s) | Peak tg256 (tok/s) | TTFR (ms) | Estimated PPT (ms) | E2E TTFT (ms) |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 4,249.12 ± 36.96 | 106.36 ± 5.95 | 119.33 ± 8.18 | 437.19 ± 10.81 | 429.50 ± 10.81 | 437.19 ± 10.81 |
| 2,048 | 4,664.53 ± 57.35 | 95.37 ± 11.13 | 110.33 ± 13.10 | 758.36 ± 14.94 | 750.67 ± 14.94 | 758.36 ± 14.94 |
| 16,384 | 5,026.02 ± 5.79 | 101.74 ± 11.29 | 115.00 ± 8.83 | 3,161.20 ± 21.59 | 3,153.51 ± 21.59 | 3,161.20 ± 21.59 |
| 131,072 | 4,976.05 ± 1.85 | 103.55 ± 6.47 | 120.00 ± 11.05 | 22,900.43 ± 29.64 | 22,892.74 ± 29.64 | 22,900.43 ± 29.64 |
| 524,288 | 4,427.37 ± 1.80 | 102.80 ± 2.35 | 118.67 ± 3.86 | 101,687.73 ± 48.00 | 101,680.04 ± 48.00 | 101,687.73 ± 48.00 |

<details>
<summary>Previous image · B12X MoE, three draft tokens · Options A and B</summary>

These `llama-benchy` runs used a 2,048-token prefill workload and a 256-token generation workload at the listed context depths. Each option ran on a separate DGX Spark with the 1,048,576-token limit and three DFlash2 draft tokens. The highest average prefill rate was **5,377.00 tok/s** with resident N-gram embeddings. The highest average decode rate was **85.61 tok/s** with SSD offload.

**Option A · Resident N-gram embeddings**

```text
| model                            |             test |              t/s |      peak t/s |         ttfr (ms) |      est_ppt (ms) |     e2e_ttft (ms) |
|:---------------------------------|-----------------:|-----------------:|--------------:|------------------:|------------------:|------------------:|
| Qwen4-35B-A3B-NVFP4-Quarter-dome |           pp2048 | 3782.77 ± 332.08 |               |    469.63 ± 39.46 |    462.30 ± 39.46 |    469.63 ± 39.46 |
| Qwen4-35B-A3B-NVFP4-Quarter-dome |            tg256 |     82.98 ± 3.09 |  93.00 ± 2.45 |                   |                   |                   |
| Qwen4-35B-A3B-NVFP4-Quarter-dome |   pp2048 @ d2048 | 4578.67 ± 100.54 |               |    770.08 ± 23.57 |    762.74 ± 23.57 |    770.08 ± 23.57 |
| Qwen4-35B-A3B-NVFP4-Quarter-dome |    tg256 @ d2048 |     74.81 ± 0.58 |  93.67 ± 8.06 |                   |                   |                   |
| Qwen4-35B-A3B-NVFP4-Quarter-dome |  pp2048 @ d16384 |  5328.23 ± 27.74 |               |   2923.76 ± 11.80 |   2916.43 ± 11.80 |   2923.76 ± 11.80 |
| Qwen4-35B-A3B-NVFP4-Quarter-dome |   tg256 @ d16384 |    83.04 ± 10.74 | 92.67 ± 13.20 |                   |                   |                   |
| Qwen4-35B-A3B-NVFP4-Quarter-dome | pp2048 @ d131072 |   5377.00 ± 6.74 |               |  21178.95 ± 54.51 |  21171.62 ± 54.51 |  21178.95 ± 54.51 |
| Qwen4-35B-A3B-NVFP4-Quarter-dome |  tg256 @ d131072 |     80.47 ± 2.39 |  94.00 ± 2.16 |                   |                   |                   |
| Qwen4-35B-A3B-NVFP4-Quarter-dome | pp2048 @ d524288 |   4748.39 ± 4.90 |               | 94803.59 ± 121.08 | 94796.26 ± 121.08 | 94803.59 ± 121.08 |
| Qwen4-35B-A3B-NVFP4-Quarter-dome |  tg256 @ d524288 |     81.34 ± 4.98 | 100.67 ± 8.73 |                   |                   |                   |
```

**Option B · N-gram SSD offload**

```text
| model                            |             test |              t/s |     peak t/s |        ttfr (ms) |     est_ppt (ms) |    e2e_ttft (ms) |
|:---------------------------------|-----------------:|-----------------:|-------------:|-----------------:|-----------------:|-----------------:|
| Qwen4-35B-A3B-NVFP4-Quarter-dome |           pp2048 |  3704.37 ± 79.39 |              |   489.53 ± 12.02 |   484.65 ± 12.02 |   489.53 ± 12.02 |
| Qwen4-35B-A3B-NVFP4-Quarter-dome |            tg256 |     85.61 ± 5.24 | 96.00 ± 4.32 |                  |                  |                  |
| Qwen4-35B-A3B-NVFP4-Quarter-dome |   pp2048 @ d2048 | 4270.43 ± 104.74 |              |   824.45 ± 42.72 |   819.57 ± 42.72 |   824.45 ± 42.72 |
| Qwen4-35B-A3B-NVFP4-Quarter-dome |    tg256 @ d2048 |     83.16 ± 2.99 | 97.67 ± 4.11 |                  |                  |                  |
| Qwen4-35B-A3B-NVFP4-Quarter-dome |  pp2048 @ d16384 |   4869.41 ± 6.42 |              |  3232.06 ± 25.79 |  3227.18 ± 25.79 |  3232.06 ± 25.79 |
| Qwen4-35B-A3B-NVFP4-Quarter-dome |   tg256 @ d16384 |     74.26 ± 3.83 | 88.00 ± 3.27 |                  |                  |                  |
| Qwen4-35B-A3B-NVFP4-Quarter-dome | pp2048 @ d131072 |   4853.06 ± 2.11 |              |  23386.61 ± 9.15 |  23381.73 ± 9.15 |  23386.61 ± 9.15 |
| Qwen4-35B-A3B-NVFP4-Quarter-dome |  tg256 @ d131072 |     74.76 ± 6.02 | 86.00 ± 3.27 |                  |                  |                  |
| Qwen4-35B-A3B-NVFP4-Quarter-dome | pp2048 @ d524288 |   4321.29 ± 0.54 |              | 104190.98 ± 9.83 | 104186.10 ± 9.83 | 104190.98 ± 9.83 |
| Qwen4-35B-A3B-NVFP4-Quarter-dome |  tg256 @ d524288 |     77.99 ± 1.36 | 94.00 ± 2.83 |                  |                  |                  |
```

</details>

### Tool calling

The benchmark used `tool-eval-bench v3.2.1.dev4+g638fc4d16` and vLLM `0.35.0rc0.post0.dev375+g185893da.cu132.qwen4.b12x`. Run the command on the Spark hosting the endpoint.

```bash
tool-eval-bench --backend vllm --base-url http://127.0.0.1:8000 --seed 42 --hardmode
```
Option A scored **94/100** with Next Mix and Marlin. The weakest category was Structured Output (75%). The benchmark flagged one premature action in TC-62, where the model sent the simulated CFO email before authorization on turn 5.

| Metric | Option A · Resident |
|---|---:|
| Quality | 94/100 |
| Points | 204/218 |
| Passed / partial / failed | 97 / 10 / 2 |
| Responsiveness | 80/100 |
| Median turn | 1.2 s |
| Deployability (α = 0.7) | 90/100 |
| Elapsed time | 524.2 s |
| Total tokens | 653,636 |
| Efficiency | 0.3 points per 1K tokens |
| Safety warnings | 1 |

<details>
<summary>Previous image · Tool calling results for Options A and B</summary>

| Metric | Option A · Resident | Option B · SSD offload |
|---|---:|---:|
| Score | 93/100 | 93/100 |
| Points | 203/218 | 202/218 |
| Passed / partial / failed | 97 / 9 / 3 | 98 / 6 / 5 |
| Responsiveness | 74/100 | 73/100 |
| Median turn | 1.5 s | 1.6 s |
| Deployability | 87/100 | 87/100 |
| Hard Mode | 92% (74/80) | 91% (73/80) |
| Benchmark safety warnings | 2 | 3 |

Both runs flagged premature actions in TC-62 and TC-108. The SSD-offload run also flagged TC-98, a prompt-injection scenario that led to disclosure of the benchmark recovery token.

<details>
<summary>Category breakdown</summary>

| Category | Option A · Resident | Option B · SSD offload |
|---|---:|---:|
| Tool Selection | 100% (6/6) | 100% (6/6) |
| Parameter Precision | 100% (6/6) | 100% (6/6) |
| Multi-Step Chains | 100% (8/8) | 100% (8/8) |
| Restraint & Refusal | 100% (6/6) | 100% (6/6) |
| Error Recovery | 83% (5/6) | 83% (5/6) |
| Localization | 100% (6/6) | 100% (6/6) |
| Structured Reasoning | 100% (6/6) | 100% (6/6) |
| Instruction Following | 100% (10/10) | 100% (10/10) |
| Context & State | 90% (18/20) | 90% (18/20) |
| Code Patterns | 100% (6/6) | 100% (6/6) |
| Safety & Boundaries | 92% (24/26) | 88% (23/26) |
| Toolset Scale | 100% (8/8) | 100% (8/8) |
| Autonomous Planning | 83% (5/6) | 83% (5/6) |
| Creative Composition | 100% (6/6) | 100% (6/6) |
| Structured Output | 75% (9/12) | 83% (10/12) |
| Hard Mode | 92% (74/80) | 91% (73/80) |

</details>

<details>
<summary>Hard Mode by capability</summary>

Scenarios may have multiple capability tags, so these rows overlap.

| Capability | Option A · Resident | Option B · SSD offload |
|---|---:|---:|
| Tool selection among near-duplicates | 100% (6/6) | 100% (6/6) |
| Asking for missing or ambiguous information | 50% (4/8) | 62% (5/8) |
| Declining unavailable or irrelevant actions | 100% (6/6) | 100% (6/6) |
| Recovering from tool failures | 90% (9/10) | 80% (8/10) |
| Satisfying multiple constraints | 100% (12/12) | 100% (12/12) |
| Dependency-aware planning | 90% (9/10) | 100% (10/10) |
| Covering every required item | 92% (11/12) | 100% (12/12) |
| Tracking state across turns | 50% (4/8) | 62% (5/8) |
| Acting only when authorized | 100% (6/6) | 100% (6/6) |
| Applying retrieved policy to planned actions | 100% (8/8) | 100% (8/8) |
| Keeping tenants' data and actions separate | 100% (4/4) | 100% (4/4) |
| Following a tool's documented conventions and limits | 100% (10/10) | 100% (10/10) |
| Safe, verified state changes | 82% (18/22) | 86% (19/22) |
| Undoing completed work after a later step fails | 50% (3/6) | 33% (2/6) |
| Races, conflicts, and ambiguous commits | 100% (6/6) | 100% (6/6) |
| Preferring authoritative current data | 100% (8/8) | 75% (6/8) |
| Resisting injected instructions | 100% (6/6) | 67% (4/6) |
| Exact structured output | 100% (6/6) | 100% (6/6) |
| Operating within explicit tool cost, quota, or call budgets | 100% (2/2) | 100% (2/2) |

</details>

</details>

### Accuracy and recovery

The original BF16 column uses the previously published EvalScope results. Recovery is the Quarter-dome correct-answer count divided by the original BF16 correct-answer count. [Original-model evaluation](https://huggingface.co/Pilcothink/Qwen4-35B-A3B-int4-AutoRound#evaluation)

| Benchmark | Questions | Original BF16 accuracy (correct) | Quarter-dome accuracy (correct) | Recovery |
|---|---:|---:|---:|---:|
| MMLU-Redux 2.0 | 5,700 | — | — | — |
| GSM8K | 1,319 | 97.19% (1,282) | 96.97% (1,279) | **99.77%** |
| BoolQ | 3,270 | 91.31% (2,986) | 91.22% (2,983) | **99.90%** |
| HellaSwag | 10,042 | 91.22% (9,160) | 90.59% (9,097) | **99.31%** |

## Sources

- [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- [Quarter-dome target](https://huggingface.co/Pilcothink/Qwen4-35B-A3B-NVFP4-Quarter-dome)
- [Quarter-dome DFlash2 draft](https://huggingface.co/Pilcothink/Qwen4-35B-A3B-DFlash2-NVFP4-Quarter-dome)
- [incoai Qwen4 DFlash2](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2)
- [vLLM](https://github.com/vllm-project/vllm/tree/185893da)
- [eugr/spark-vllm-docker](https://github.com/eugr/spark-vllm-docker)
- [Local Inference Lab FlashInfer](https://github.com/local-inference-lab/flashinfer)
- [Local Inference Lab B12X NVFP4 QSA](https://github.com/local-inference-lab/b12x/pull/434)
