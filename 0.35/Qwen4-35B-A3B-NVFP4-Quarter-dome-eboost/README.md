# Qwen4-35B-A3B-NVFP4-Quarter-dome · eBoost

[PaPaSpec · Parallel-Parallel Speculative Decoding](https://arxiv.org/abs/2611.37439) · [Stock Quarter-dome guide](../Qwen4-35B-A3B-NVFP4-Quarter-dome/README.md) · [Quick start](#setup)

**English** · [한국어](README.ko.md) · [Overview](01-Overview/README.md) · [Design](02-Architecture/README.md) · [Training](03-Training/README.md) · [Results](04-Benchmarks/README.md) · [Serving](05-Serving/README.md)

<a id="downloads"></a>

## Models and Docker images

| Public artifact | DGX Spark | Linux PC |
|---|:---:|:---:|
| [Hugging Face · Quarter-dome NVFP4 target](https://huggingface.co/Pilcothink/Qwen4-35B-A3B-NVFP4-Quarter-dome) | ✓ | — |
| [Hugging Face · PaPaSpec C11000 INT4 drafter](https://huggingface.co/Pilcothink/Qwen4-35B-A3B-PaPaSpec-INT4-W4A16) | ✓ | ✓ |
| [Docker Hub · pilcothink/vllm_spark:qwen4-35b-a3b-eboost-verifier](https://hub.docker.com/r/pilcothink/vllm_spark/tags?name=qwen4-35b-a3b-eboost-verifier) | Linux arm64 | — |
| [Docker Hub · pilcothink/vllm_pc:qwen4-35b-a3b-eboost-drafter](https://hub.docker.com/r/pilcothink/vllm_pc/tags?name=qwen4-35b-a3b-eboost-drafter) | — | Linux amd64 |

Both hosts load the same INT4 drafter. The Spark also loads the target. No separate BF16 draft checkpoint is required.

**Does adding a PC GPU make a DGX Spark faster?** One RTX 3090 Ti prepared the next drafts over 2.5GbE while the Spark verified the current block.

## December 29 experiment · llama-benchy

**The fastest complete runs averaged 104.78 tok/s for stock DFlash2 and 113.74 tok/s for eBoost.** Comparing the best of six runs for each configuration gives a 8.54% gain. Across all six runs, the average rose from 103.07 to 106.94 tok/s (+3.75%).

These results come from the final experimental build with per-cycle timing probes. The current release omits those probes. We used temperature 0, concurrency 1, seed 42 and prefix caching off. Each row averages the three tg256 mean t/s values at depths 0, 1,024 and 2,048.

| Run | Stock DFlash2 (tok/s) | eBoost (tok/s) |
|---|---:|---:|
| 1 | 103.29 | **113.74** |
| 2 | **104.78** | 107.06 |
| 3 | 103.74 | 108.05 |
| 4 | 103.24 | 102.55 |
| 5 | 99.60 | 106.28 |
| 6 | 103.77 | 103.97 |
| **Six-run mean** | 103.07 | 106.94 |

**Responses still took longer to finish.** In the same study, SpeedBench estimated 122.15 → 128.16 tok/s for decoding, but time to first token rose from 349 to 737 ms and completion time from 2.30 to 2.62 seconds. At temperature 1 in an earlier test, llama-benchy decoding was 3.94% slower than stock. [Detailed results and limitations](04-Benchmarks/README.md#earlier)

> [!IMPORTANT]
> **Pull both images again if you used the old tags.** The tags now point to RC2. The images include the CPU handoff and F64 recovery code, with per-cycle timing instrumentation removed. No external patches or separate BF16 checkpoint are required. [Check the RC2 digests](05-Serving/README.md#images)

<a id="setup"></a>

## Run with the public images

Use Docker, NVIDIA GPU container support and the Hugging Face CLI (`hf`) on both Linux hosts. Use a trusted private network. Traffic between hosts is unencrypted.

### 1. Download the target and INT4 drafter on the DGX Spark

```sh
hf download Pilcothink/Qwen4-35B-A3B-NVFP4-Quarter-dome \
  --revision 54797739d9ef443cbcf073b5d2f61f0f4b75284c \
  --local-dir "$HOME/AI/Model/Qwen4-35B-A3B-NVFP4-Quarter-dome"

hf download Pilcothink/Qwen4-35B-A3B-PaPaSpec-INT4-W4A16 \
  --revision ab588d5488ef90f9d4d418526a06592c83b5f8f7 \
  --local-dir "$HOME/AI/Model/Qwen4-35B-A3B-PaPaSpec-INT4-W4A16"
```

### 2. Download the same INT4 drafter on the Linux PC

```sh
hf download Pilcothink/Qwen4-35B-A3B-PaPaSpec-INT4-W4A16 \
  --revision ab588d5488ef90f9d4d418526a06592c83b5f8f7 \
  --local-dir "$HOME/AI/Model/Qwen4-35B-A3B-PaPaSpec-INT4-W4A16"
```

### 3. Pull the Docker image for each host

**DGX Spark**

```sh
docker pull pilcothink/vllm_spark:qwen4-35b-a3b-eboost-verifier
```

**Linux PC**

```sh
docker pull pilcothink/vllm_pc:qwen4-35b-a3b-eboost-drafter
```

**Start the PC first, then connect the Spark.** Run `ip -br -4 addr` on each host. Replace the placeholders with the same pair of IPv4 addresses on both hosts. Set `NIC` to the local interface that reaches the other host. On the PC, `GPU=0` selects the first GPU.

<a id="pc"></a>

### 4. Open the drafter container on the Linux PC

```sh
SPARK_IP="<SPARK_IPV4>"
PC_IP="<PC_IPV4>"
NIC="<PC_INTERFACE>"
GPU=0
HOST_AI_DIR="$HOME/AI"
VLLM_IMAGE="pilcothink/vllm_pc:qwen4-35b-a3b-eboost-drafter"

docker run -it --rm \
  --pull=never \
  --name eboost-drafter \
  --gpus "device=$GPU" \
  --network host \
  --shm-size 2g \
  --ulimit memlock=-1 \
  -e PP_VERIFIER_IP="$SPARK_IP" \
  -e PP_DRAFTER_IP="$PC_IP" \
  -e PP_DRAFT_PORT=29578 \
  -e NCCL_SOCKET_IFNAME="=$NIC" \
  -e NCCL_SOCKET_FAMILY=AF_INET \
  -e NCCL_IB_DISABLE=1 \
  -e PP_PROFILE=overlap \
  -v "$HOST_AI_DIR/Model/Qwen4-35B-A3B-PaPaSpec-INT4-W4A16:/draft:ro" \
  --entrypoint /bin/sh \
  "$VLLM_IMAGE"
```

### 5. Run the drafter inside the PC container

```sh
python3 -B -u /recovery/fused_peer.py
```

When `READY` appears, **leave this terminal open** and switch to the Spark. Pressing `Ctrl+C` here stops the drafter.

### 6. Open the verifier container on the DGX Spark

```sh
SPARK_IP="<SPARK_IPV4>"
PC_IP="<PC_IPV4>"
NIC="<SPARK_INTERFACE>"
HOST_AI_DIR="$HOME/AI"
VLLM_IMAGE="pilcothink/vllm_spark:qwen4-35b-a3b-eboost-verifier"

mkdir -p "$HOST_AI_DIR/flashinfer-cache"

docker run -it --rm \
  --pull=never \
  --name eboost-verifier \
  --gpus all \
  --network host \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -e PP_VERIFIER_IP="$SPARK_IP" \
  -e PP_DRAFTER_IP="$PC_IP" \
  -e PP_DRAFT_PORT=29578 \
  -e NCCL_SOCKET_IFNAME="=$NIC" \
  -e NCCL_SOCKET_FAMILY=AF_INET \
  -e NCCL_IB_DISABLE=1 \
  -e QWEN4_PAPASEC_K=4 \
  -e QWEN4_PAPASEC_BRANCHES=16 \
  -e QWEN4_PAPASEC_LOOPS=1 \
  -e QWEN4_PAPASEC_BONUS=1 \
  -e QWEN4_PAPASEC_POLICY=dynamic \
  -e QWEN4_PAPASEC_RECOVERY=full \
  -e QWEN4_PAPASEC_CHECKPOINT=/draft/quantization.json \
  -e PP_DEFAULT_MODE=int4-nccl \
  -e VLLM_USE_RUST_FRONTEND=0 \
  -e QWEN4_B12X_QSA=1 \
  -e B12X_W4A16_A4_PREFILL_FUSED_SUM=1 \
  -v "$HOST_AI_DIR/Model/Qwen4-35B-A3B-NVFP4-Quarter-dome:/target:ro" \
  -v "$HOST_AI_DIR/flashinfer-cache:/root/.cache/flashinfer" \
  -v "$HOST_AI_DIR/Model/Qwen4-35B-A3B-PaPaSpec-INT4-W4A16:/draft:ro" \
  --entrypoint /bin/sh \
  "$VLLM_IMAGE"
```

### 7. Run vLLM inside the Spark container

The tested defaults are K4, 16 branches and one loop. This command disables prefix caching to match the experiment. Set temperature in each API request. [Tuning options](05-Serving/README.md#launch)

```sh
vllm serve /target \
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
  --no-enable-prefix-caching \
  --enable-chunked-prefill \
  --max-model-len 1048576 \
  --max-num-seqs 25 \
  --max-num-batched-tokens 4096 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,3,4,5,6,7,8,12,16,20,24,25]}' \
  --reasoning-parser qwen4 \
  --tool-call-parser qwen4 \
  --enable-auto-tool-choice \
  --scheduler-cls ready_scheduler.ReadyScheduler \
  --worker-cls opt_worker.Optimized \
  --speculative-config '{"method":"dflash","model":"/draft","num_speculative_tokens":'"$QWEN4_PAPASEC_K"',"draft_sample_method":"probabilistic","rejection_sample_method":"block","attention_backend":"FLASHINFER","kv_cache_dtype":"bfloat16","moe_backend":"auto"}'
```

### 8. Check the connection and send a request

Leave both terminals running. When the API is ready, run the following in another Spark terminal. Check the API response and the [RC2 startup messages on both hosts](05-Serving/README.md#reproduction).

```sh
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-NVFP4-Quarter-dome","messages":[{"role":"user","content":"Explain speculative decoding in one sentence."}],"temperature":0,"seed":42,"max_tokens":256}'
```

[Serving settings and logs](05-Serving/README.md#launch) · [Model revisions and GPU coverage](05-Serving/README.md#gpu) · [Results and experiment history](04-Benchmarks/README.md)
