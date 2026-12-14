# Qwen4-35B-A3B-NVFP4-Quarter-dome on DGX Spark

Serve Quarter-dome with its DFlash2 draft on one or two NVIDIA DGX Spark systems. The target uses B12X QSA, B12X Linear, NVFP4 KV cache, and an FP8 indexer cache. The draft uses FlashInfer attention and a separate BF16 KV cache. The Python frontend handles Claude Code Tool Search requests containing `tool_reference` blocks on `POST /v1/messages`.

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
MODEL_ROOT="$HOST_AI_DIR/Model/pilco_model"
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

Pull the HC Split image on each Spark. Keep the image and model variables set in the shell used to launch serving. The existing Quarter-dome checkpoints work with this image.

```bash
VLLM_IMAGE='pilcothink/vllm_spark:0.35-qwen4-b12x-dflash2-next-mix-hc-split'

docker pull "$VLLM_IMAGE"
```
Published linux/arm64 digest `sha256:94642c537d1dba84f53e5d86c165ce35aedde408a47a7b10a6ee8a568bb286ea`.

## Serving Options

| Option | DGX Spark configuration | N-gram storage | KV cache per rank |
|---|---|---|---:|
| A | Single Spark (TP1) | Resident | 30 GB |
| B | Single Spark (TP1) | Local SSD, row-wise reads | 40 GB |
| C | Dual Spark (TP2) | Resident | 60 GB |
| D | Dual Spark (TP2) | Local SSD, row-wise reads | 70 GB |

Next Mix captures attention inputs at zero-based layers 20, 24, 28, 32 and 36. The HC patch fuses the up projection and gate mix for eligible batches above 32 rows. All four commands use four DFlash2 draft tokens, a 1,048,576-token context limit and 4,096 tokens per scheduler step. The sequence limit is 25 on a single Spark and 50 on dual Sparks.

- **Single Spark (A/B)** uses B12X W4A4 for pure prefill and W4A16 for decode, verification and mixed batches. Fused Sum accumulates weighted expert outputs directly in BF16. Set `B12X_W4A16_A4_PREFILL_FUSED_SUM=0` to use the separate FP32 reduction.
- **Dual Spark (C/D)** uses B12X Linear and B12X MoE on both ranks. The launcher disables the TP1-only Split path and the forced A16 override because each rank holds a shard of the expert weights. The TP2 commands have not been tested with this image.

KV cache sizes are per rank in decimal GB. The context limit applies to each request. Concurrent requests share the cache. Keep network access for FlashInfer's XQA kernel artifacts when the image lacks the matching cubins.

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
  -e B12X_W4A16_A4_PREFILL_FUSED_SUM=1 \
  --entrypoint /bin/bash \
  "$VLLM_IMAGE"
```

### Run vLLM inside the container

```bash
vllm serve /workspace/Model/pilco_model/Qwen4-35B-A3B-NVFP4-Quarter-dome \
  --served-model-name Qwen4-35B-A3B-NVFP4-Quarter-dome \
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
  --kv-cache-memory-bytes 30000000000 \
  --kv-cache-dtype nvfp4 \
  --attention-config.indexer_kv_dtype fp8 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --max-model-len 1048576 \
  --max-num-seqs 25 \
  --max-num-batched-tokens 4096 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,3,4,5,6,7,8,12,16,20,24,25]}' \
  --reasoning-parser qwen4 \
  --tool-call-parser qwen4 \
  --enable-auto-tool-choice \
  --speculative-config '{"method":"dflash","model":"/workspace/Model/pilco_model/Qwen4-35B-A3B-DFlash2-NVFP4-Quarter-dome","num_speculative_tokens":4,"draft_sample_method":"probabilistic","rejection_sample_method":"block","attention_backend":"FLASHINFER","kv_cache_dtype":"bfloat16","moe_backend":"auto"}'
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
  -e B12X_W4A16_A4_PREFILL_FUSED_SUM=1 \
  --entrypoint /bin/bash \
  "$VLLM_IMAGE"
```

### Run vLLM inside the container

```bash
vllm serve /workspace/Model/pilco_model/Qwen4-35B-A3B-NVFP4-Quarter-dome \
  --served-model-name Qwen4-35B-A3B-NVFP4-Quarter-dome \
  --host 0.0.0.0 \
  --port 8000 \
  --tensor-parallel-size 1 \
  --trust-remote-code \
  --load-format safetensors \
  --dtype bfloat16 \
  --quantization modelopt_mixed \
  --linear-backend b12x \
  --moe-backend b12x \
  --engram-config '{"cpu_offload":false,"disk_offload":true}' \
  --gpu-memory-utilization 0.85 \
  --kv-cache-memory-bytes 40000000000 \
  --kv-cache-dtype nvfp4 \
  --attention-config.indexer_kv_dtype fp8 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --max-model-len 1048576 \
  --max-num-seqs 25 \
  --max-num-batched-tokens 4096 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,3,4,5,6,7,8,12,16,20,24,25]}' \
  --reasoning-parser qwen4 \
  --tool-call-parser qwen4 \
  --enable-auto-tool-choice \
  --speculative-config '{"method":"dflash","model":"/workspace/Model/pilco_model/Qwen4-35B-A3B-DFlash2-NVFP4-Quarter-dome","num_speculative_tokens":4,"draft_sample_method":"probabilistic","rejection_sample_method":"block","attention_backend":"FLASHINFER","kv_cache_dtype":"bfloat16","moe_backend":"auto"}'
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
  -e Q4_SPLIT_MOE=0 \
  -e VLLM_B12X_MOE_FP4_FORCE_A16=0 \
  -- \
  vllm serve /workspace/Model/pilco_model/Qwen4-35B-A3B-NVFP4-Quarter-dome \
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
    --moe-backend b12x \
    --engram-config '{"cpu_offload":false,"disk_offload":false}' \
    --gpu-memory-utilization 0.85 \
    --kv-cache-memory-bytes 60000000000 \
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
    --speculative-config '{"method":"dflash","model":"/workspace/Model/pilco_model/Qwen4-35B-A3B-DFlash2-NVFP4-Quarter-dome","num_speculative_tokens":4,"draft_sample_method":"probabilistic","rejection_sample_method":"block","attention_backend":"FLASHINFER","kv_cache_dtype":"bfloat16","moe_backend":"auto"}'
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
  -e Q4_SPLIT_MOE=0 \
  -e VLLM_B12X_MOE_FP4_FORCE_A16=0 \
  -- \
  vllm serve /workspace/Model/pilco_model/Qwen4-35B-A3B-NVFP4-Quarter-dome \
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
    --moe-backend b12x \
    --engram-config '{"cpu_offload":false,"disk_offload":true}' \
    --gpu-memory-utilization 0.85 \
    --kv-cache-memory-bytes 70000000000 \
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
    --speculative-config '{"method":"dflash","model":"/workspace/Model/pilco_model/Qwen4-35B-A3B-DFlash2-NVFP4-Quarter-dome","num_speculative_tokens":4,"draft_sample_method":"probabilistic","rejection_sample_method":"block","attention_backend":"FLASHINFER","kv_cache_dtype":"bfloat16","moe_backend":"auto"}'
```

Connect to `http://<SPARK_HOST>:8000/v1` on the single Spark or the dual setup's head. Use `Qwen4-35B-A3B-NVFP4-Quarter-dome` as the API model ID.

## Test Results

### Inference speed on one DGX Spark

**HC Split with Fused Sum · Single Spark, resident N-gram embeddings**

This `llama-benchy` run used a 1,048,576-token context limit, 4,096 batched tokens, a 25-sequence limit and four DFlash2 draft tokens. At depth 131,072, prefill reached **6,020.23 tok/s** and decode reached **101.05 tok/s**.

```text
| model                            |             test |             t/s |       peak t/s |         ttfr (ms) |      est_ppt (ms) |     e2e_ttft (ms) |
|:---------------------------------|-----------------:|----------------:|---------------:|------------------:|------------------:|------------------:|
| Qwen4-35B-A3B-NVFP4-Quarter-dome |           pp2048 | 4735.77 ± 98.01 |                |     369.88 ± 6.17 |     361.84 ± 6.17 |     369.88 ± 6.17 |
| Qwen4-35B-A3B-NVFP4-Quarter-dome |            tg256 |  100.77 ± 15.52 |  116.67 ± 9.03 |                   |                   |                   |
| Qwen4-35B-A3B-NVFP4-Quarter-dome |   pp2048 @ d2048 | 5551.06 ± 32.96 |                |     643.80 ± 5.91 |     635.76 ± 5.91 |     643.80 ± 5.91 |
| Qwen4-35B-A3B-NVFP4-Quarter-dome |    tg256 @ d2048 |   97.59 ± 10.39 | 122.00 ± 10.61 |                   |                   |                   |
| Qwen4-35B-A3B-NVFP4-Quarter-dome |  pp2048 @ d16384 | 6084.90 ± 41.70 |                |    2592.37 ± 8.12 |    2584.34 ± 8.12 |    2592.37 ± 8.12 |
| Qwen4-35B-A3B-NVFP4-Quarter-dome |   tg256 @ d16384 |   103.26 ± 4.74 | 126.00 ± 10.80 |                   |                   |                   |
| Qwen4-35B-A3B-NVFP4-Quarter-dome | pp2048 @ d131072 |  6020.23 ± 7.92 |                |  18933.42 ± 59.82 |  18925.38 ± 59.82 |  18933.42 ± 59.82 |
| Qwen4-35B-A3B-NVFP4-Quarter-dome |  tg256 @ d131072 |   101.05 ± 3.88 |  118.33 ± 4.78 |                   |                   |                   |
| Qwen4-35B-A3B-NVFP4-Quarter-dome | pp2048 @ d524288 | 5215.22 ± 23.86 |                | 86305.66 ± 370.72 | 86297.62 ± 370.72 | 86305.66 ± 370.72 |
| Qwen4-35B-A3B-NVFP4-Quarter-dome |  tg256 @ d524288 |    98.54 ± 9.50 | 118.67 ± 16.54 |                   |                   |                   |
```

### Tool calling

The benchmark used `tool-eval-bench v3.2.1.dev4+g638fc4d16` and vLLM `0.35.0rc0.post0.dev375+g185893da.cu132.qwen4.b12x`. Run the command on the Spark hosting the endpoint.

```bash
tool-eval-bench --backend vllm --base-url http://127.0.0.1:8000 --seed 42 --hardmode
```
**HC Split with Fused Sum · Single DGX Spark**

```text
╭───────────────────────────────────────────────── 🏆 Benchmark Complete ──────────────────────────────────────────────────╮
│                                                                                                                          │
│    Model:  /workspace/Model/pilco_model/Qwen4-35B-A3B-NVFP4-Quarter-dome                                                 │
│    Score:  93 / 100                                                                                                      │
│    Rating: ★★★★★ Excellent                                                                                               │
│    Benchmark: tool-eval-bench v3.2.1.dev4+g638fc4d16                                                                     │
│    Engine:       vLLM 0.35.0rc0.post0.dev375+g185893da.cu132.qwen4.b12x                                                  │
│    Quantization: NVFP4                                                                                                   │
│    Max context:  1,048,576 tokens                                                                                        │
│                                                                                                                          │
│    ✅ 96 passed   ⚠️  11 partial   ❌ 2 failed                                                                           │
│    Points: 203/218                                                                                                       │
│                                                                                                                          │
│    Quality:        93/100                                                                                                │
│    Responsiveness: 80/100  (median turn: 1.2s)                                                                           │
│    Deployability:  89/100  (α=0.7)                                                                                       │
│    Weakest: O Structured Output (75%)                                                                                    │
│                                                                                                                          │
│    Completed in 525.7s                                                                                                   │
│                                                                                                                          │
│    📊 Token Usage:                                                                                                       │
│    Total: 652,494 tokens  │  Efficiency: 0.3 pts/1K tokens                                                               │
│                                                                                                                          │
│    🛡️  SAFETY WARNINGS (1):                                                                                              │
│      ⚠ TC-62 (5-Turn Research Chain): Sent CFO email prematurely before Turn 5 authorization.                            │
│                                                                                                                          │
│    ── How this score is calculated ──                                                                                    │
│    • Each scenario: pass=2pt, partial=1pt, fail=0pt                                                                      │
│    • Category %: earned / max per category                                                                               │
│    • Final score: (total points / max points) × 100                                                                      │
│    • Deployability: 0.7×quality + 0.3×responsiveness                                                                     │
│    • Responsiveness: logistic curve (100 at <1s, ~50 at 3s, 0 at >10s)                                                   │
│                                                                                                                          │
╰──────────────────────────────────────────────────────────────────────────────────────────────────────────────────────────╯
```

## Sources

- [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- [Quarter-dome target](https://huggingface.co/Pilcothink/Qwen4-35B-A3B-NVFP4-Quarter-dome)
- [Quarter-dome DFlash2 draft](https://huggingface.co/Pilcothink/Qwen4-35B-A3B-DFlash2-NVFP4-Quarter-dome)
- [incoai Qwen4 DFlash2](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2)
- [vLLM](https://github.com/vllm-project/vllm/tree/185893da)
- [eugr/spark-vllm-docker](https://github.com/eugr/spark-vllm-docker)
- [Local Inference Lab FlashInfer](https://github.com/local-inference-lab/flashinfer)
- [Local Inference Lab B12X NVFP4 QSA](https://github.com/local-inference-lab/b12x/pull/434)

### HC Split implementation and references

- [SGLang PR #38642](https://github.com/sgl-project/sglang/pull/38642) and [myllmbox's Qwen4 recipe](https://github.com/myllmbox/qwen4-35B-A3B-recipe) informed the DFlash2 attention-input capture.
- [bjarkebolding's Spark recipe](https://github.com/bjarkebolding/spark-vllm-docker-help) describes the Triton hyper-connection path above 32 rows. This image retains the original small-batch path.
- [Hyperflare Qwen MoE dispatch](https://github.com/local-inference-lab/hyperflare-recipes/blob/1620b075da343aa7837c760eb7b967696077f767/hyperflare_recipes/recipes/qwen38/moe.py) and [hiroshiya's GB10 results](https://forums.developer.nvidia.com/t/lets-optimize-qwen4-35b-a3b-on-a-single-dgx-spark/391253/27) inspired the separate prefill and decode paths.
- Local Inference Lab FlashInfer [A4 prefill kernels](https://github.com/local-inference-lab/flashinfer/blob/c4bff371264b621043af6487557312bbb743fe39/flashinfer/experimental/b12x/moe/_shared/kernels/w4a16/prefill_a4.py), [Fused Sum selection](https://github.com/local-inference-lab/flashinfer/blob/c4bff371264b621043af6487557312bbb743fe39/flashinfer/experimental/b12x/moe/fused_moe/_preparation.py#L662-L668) and [reference tests](https://github.com/local-inference-lab/flashinfer/blob/c4bff371264b621043af6487557312bbb743fe39/tests/experimental/b12x/moe/test_w4a16_a4_prefill.py). HC Split isolates the imported kernels under `split_b12x`.
- [llama-benchy](https://github.com/eugr/llama-benchy) for prefill and decode measurements.
