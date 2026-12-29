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

**Decoding sped up at T=0 and failed to improve at T=1.** With one active request, all three benchmarks reported higher mean decode rates at T=0, gaining 2.16–4.92% over stock DFlash2. At T=1, llama-benchy measured a 3.94% drop.

**We missed our goal of delivering answers sooner.** Even at T=0, SpeedBench mean time to first token rose from 349 to 737 ms and mean completion time rose from 2.30 to 2.62 seconds.

## Two remaining priorities

1. **Reduce prefill and initial context transfer time.** Mean llama-benchy prefill throughput at T=0 fell 39.73%, from 6,071.52 to 3,659.42 tok/s.
2. **Restore draft token acceptance at T=1 to the stock DFlash2 level.** Stock reached 40.85% and eBoost reached 37.18%. The T=0 llama-benchy rates were close at 41.60% and 41.97%, respectively. [Acceptance and verification counts](04-Benchmarks/README.md#acceptance)

## Decode results

| Test · concurrency 1 | Stock DFlash2 | eBoost | Change |
|---|---:|---:|---:|
| llama-benchy · T=0 · tg256 | 103.07 | 106.94 | +3.75% |
| HTTP · T=0 · 128 prompts | 129.26 | 132.06 | +2.16% |
| SpeedBench · T=0 · estimated decode | 122.15 | 128.16 | +4.92% |
| llama-benchy · T=1 · earlier run | 99.62 | 95.70 | −3.94% |

All rates are in tok/s. Compare within rows. The earlier 17.73% gain used sequential BF16 C11000 as the reference. The control here uses the original Quarter-dome NVFP4 DFlash2 on HC Split + Fused Sum.

> [!IMPORTANT]
> The quick start runs `vllm serve` directly with prefix caching enabled. The reported benchmarks also used extra CPU scheduling and F64 recovery modules with prefix caching disabled. These results do not describe the image-only configuration. [Extra files for the measured configuration](05-Serving/README.md#reproduction)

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
  -v "$HOST_AI_DIR/Model/Qwen4-35B-A3B-PaPaSpec-INT4-W4A16:/draft:ro" \
  --entrypoint /bin/sh \
  "$VLLM_IMAGE"
```

### 5. Run the drafter inside the PC container

```sh
python3 -B -u /opt/pp/worker.py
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

This uses K4, 16 branches and one loop from step 6. Set temperature in the API request.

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
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --max-model-len 1048576 \
  --max-num-seqs 25 \
  --max-num-batched-tokens 4096 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,3,4,5,6,7,8,12,16,20,24,25]}' \
  --reasoning-parser qwen4 \
  --tool-call-parser qwen4 \
  --enable-auto-tool-choice \
  --scheduler-cls ready_scheduler.ReadyScheduler \
  --worker-cls ready_worker.ReadyWorker \
  --speculative-config '{"method":"dflash","model":"/draft","num_speculative_tokens":'"$QWEN4_PAPASEC_K"',"draft_sample_method":"probabilistic","rejection_sample_method":"block","attention_backend":"FLASHINFER","kv_cache_dtype":"bfloat16","moe_backend":"auto"}'
```

### 8. Check the connection and send a request

Leave both terminals running. When the API is ready, run the following in another Spark terminal. Check the PC log for `CONNECT` and `PROFILE_READY`, and confirm that the API returns a response.

```sh
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-NVFP4-Quarter-dome","messages":[{"role":"user","content":"Explain speculative decoding in one sentence."}],"temperature":0,"seed":42,"max_tokens":256}'
```

[Serving settings and logs](05-Serving/README.md#launch) · [Model revisions and GPU coverage](05-Serving/README.md#gpu) · [Results and experiment history](04-Benchmarks/README.md)
