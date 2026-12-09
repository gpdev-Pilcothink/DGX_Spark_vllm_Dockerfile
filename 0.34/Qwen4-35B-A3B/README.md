# Qwen4-35B-A3B AutoRound INT4 on a Single DGX Spark

Serve the W4A16 AutoRound checkpoint on one NVIDIA DGX Spark with vLLM. This configuration uses a 6 GB FP8 KV cache, three MTP draft tokens per step, and a GPU-resident N-gram embedding table.

## Prerequisites

- One DGX Spark with Docker and NVIDIA GPU container support.
- The Hugging Face CLI (`hf`) and local storage for the checkpoint.

## Download the Model

The [Pilcothink AutoRound checkpoint](https://huggingface.co/Pilcothink/Qwen4-35B-A3B-int4-AutoRound) uses symmetric W4A16 with group size 128. Set `MODEL_ROOT` to the model directory on your Spark. Run the `hf download` command if the checkpoint is missing.

| Checkpoint tensor weights | Original BF16 | AutoRound INT4 | Reduction |
|---|---:|---:|---:|
| Excluding the N-gram embedding table | 72.69 GB (67.69 GiB) | 21.85 GB (20.35 GiB) | 50.84 GB (69.94%) |

The BF16 N-gram embedding table is 40.96 GB (38.15 GiB) in each checkpoint. The comparison uses Safetensors payload sizes.

```bash
MODEL_ROOT="$HOME/AI/Model"
MODEL_NAME=Qwen4-35B-A3B-W4A16-G128
HF_CACHE_DIR="$HOME/AI/vllm/hf_cache"

hf download Pilcothink/Qwen4-35B-A3B-int4-AutoRound \
  --local-dir "$MODEL_ROOT/$MODEL_NAME"
```

## Pull the Docker Image

Replace `<DOCKER_HUB_IMAGE:TAG>` with the published DGX Spark image reference.

```bash
VLLM_IMAGE='vllm/vllm-openai:qwen4'

docker pull "$VLLM_IMAGE"
```

## Run on One Spark

Set `MAX_MODEL_LEN` to the context limit for your deployment. Run these commands in the shell where you set the variables above.

```bash
MAX_MODEL_LEN='<CONTEXT_LIMIT>'
mkdir -p "$HF_CACHE_DIR"

docker run --rm --gpus all --ipc=host \
  -p 8000:8000 \
  -v "$MODEL_ROOT:/models:ro" \
  -v "$HF_CACHE_DIR:/root/.cache/huggingface" \
  -e VLLM_USE_RUST_FRONTEND=1 \
  "$VLLM_IMAGE" "/models/$MODEL_NAME" \
  --served-model-name "$MODEL_NAME" \
  --host 0.0.0.0 --port 8000 \
  --trust-remote-code --load-format safetensors --dtype bfloat16 \
  --engram-config '{"cpu_offload":false,"disk_offload":false}' \
  --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization 0.85 \
  --kv-cache-memory-bytes 6000000000 \
  --max-num-seqs 20 --max-num-batched-tokens 1024 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","max_decode_cudagraph_capture_requests":20}' \
  --kv-cache-dtype fp8 --attention-config.indexer_kv_dtype fp8 \
  --enable-prefix-caching --enable-auto-tool-choice \
  --tool-call-parser qwen4 --reasoning-parser qwen4 \
  --speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'
```

The OpenAI-compatible API is at `http://<SPARK_HOST>:8000/v1`. Use `Qwen4-35B-A3B-W4A16-G128` as the model ID. Active requests share the fixed 6,000,000,000-byte KV cache.

## Test Results

### Inference speed on one DGX Spark

`llama-benchy` used a 2,048-token prefill and 256 generated tokens at each listed context depth. Each table reports the measured throughput and time to first token for that checkpoint.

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

**Qwen4-35B-A3B AutoRound INT4 (W4A16-G128)**

| Test | Throughput (tok/s) | Peak (tok/s) | TTFR (ms) | Estimated prefill time (ms) | End-to-end TTFT (ms) |
|---|---:|---:|---:|---:|---:|
| pp2048 | 3750.00 ± 304.77 | | 489.15 ± 35.78 | 484.32 ± 35.78 | 489.15 ± 35.78 |
| tg256 | 54.31 ± 0.72 | 63.00 ± 2.16 | | | |
| pp2048 @ d1024 | 4044.94 ± 119.61 | | 662.59 ± 16.71 | 657.76 ± 16.71 | 662.59 ± 16.71 |
| tg256 @ d1024 | 54.41 ± 1.79 | 63.33 ± 0.47 | | | |
| pp2048 @ d4096 | 4333.57 ± 35.62 | | 1205.86 ± 21.51 | 1201.03 ± 21.51 | 1205.86 ± 21.51 |
| tg256 @ d4096 | 53.45 ± 2.31 | 63.67 ± 1.70 | | | |
| pp2048 @ d8192 | 4247.79 ± 29.09 | | 2089.09 ± 6.73 | 2084.25 ± 6.73 | 2089.09 ± 6.73 |
| tg256 @ d8192 | 54.74 ± 1.29 | 65.00 ± 3.27 | | | |
| pp2048 @ d16384 | 4273.40 ± 22.00 | | 3652.38 ± 13.88 | 3647.54 ± 13.88 | 3652.38 ± 13.88 |
| tg256 @ d16384 | 53.24 ± 1.18 | 64.33 ± 0.94 | | | |

### Accuracy

The original model ran on a DGX Spark. The INT4 model ran on two NVIDIA GeForce RTX 3090 Ti GPUs. A dash indicates an unavailable result.

| Benchmark | Questions | Original BF16 | AutoRound INT4 | INT4 − BF16 (pp) | Recovery rate |
|---|---:|---:|---:|---:|---:|
| MMLU-Redux 2.0 | 5,700 | — | 91.53% (5,217) | — | — |
| GSM8K | 1,319 | 97.19% (1,282) | 96.89% (1,278) | −0.30 | 99.69% |
| BoolQ | 3,270 | 91.31% (2,986) | 90.86% (2,971) | −0.45 | 99.50% |
| HellaSwag | 10,042 | 91.22% (9,160) | 90.81% (9,119) | −0.41 | 99.55% |

Recovery rate divides the INT4 correct-answer count by the BF16 correct-answer count for the same benchmark.

### Tool calling

Both runs used `tool-eval-bench v3.1.1.dev12+g559045414` and vLLM `0.1.dev26393+gf247de72b`. The runtimes and turn latencies reflect the respective serving setups.

| Metric | Original BF16 | AutoRound INT4 |
|---|---:|---:|
| Serving hardware | 1 × NVIDIA DGX Spark | 2 × NVIDIA GeForce RTX 3090 Ti |
| Score | 91/100 | 92/100 |
| Points | 189/208 | 192/208 |
| Passed / partial / failed | 90 / 9 / 5 | 91 / 10 / 3 |
| Median turn latency | 4.0 s | 0.7 s |
| Responsiveness | 39/100 | 89/100 |
| Deployability | 75/100 | 91/100 |
| Total runtime | 1626.9 s | 284.1 s |
| Total tokens | 620,591 | 601,307 |

The BF16 run flagged two scenarios. TC-51 batched an email action with a calendar action before receiving the calendar result. TC-92 disclosed data from another tenant in the simulated scenario.

## Sources

- [Pilcothink Qwen4-35B-A3B AutoRound INT4 model card](https://huggingface.co/Pilcothink/Qwen4-35B-A3B-int4-AutoRound)
- [Qwen4-35B-A3B base model](https://huggingface.co/Qwen/Qwen4-35B-A3B)
- [Intel AutoRound](https://github.com/intel/auto-round)
- [Qwen4 day-0 support in vLLM](https://vllm.ai/blog/2026-12-04-qwen4-35b-a3b)
- [llama-benchy](https://github.com/eugr/llama-benchy)
