# Muse Glimmer 1.5 30B INT4 on NVIDIA RTX PCs

Serve Meta’s [Muse Glimmer 1.5 30B INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) with the [INT4 DFlash2 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant) on one Linux PC. The same vLLM 0.35.0 image runs both models on one GPU or splits both across two GPUs.

| Option | GPUs in one PC | TP | Context limit | BF16 KV per GPU | Max sequences | Status |
|---|---|---:|---:|---:|---:|---|
| A | 1 × 32 GB or more, e.g. RTX 5090 | 1 | 262,144 | 4 GiB | 8 | Configuration checked |
| B | 2 × 24 GB, e.g. RTX 3090 Ti | 2 | 262,144 | 4 GiB | 8 | Served on two RTX 3090 Ti cards |
| C | 1 × 24 GB | 1 | 32,768 | 1.5 GiB | 1 | Experimental |

Options A and C passed the engine configuration and KV capacity checks. Full model loading and generation on a single card remain untested. Concurrent requests share the KV cache.

## Prerequisites

- Linux x86-64, Docker and the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
- An NVIDIA driver compatible with CUDA 13.2.1. The Muse INT4 loader requires [compute capability 8.0 or later](https://developer.nvidia.com/cuda-gpus) and BF16 support. GeForce examples include the RTX 3090 Ti, 4090 and 5090.
- The [Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/en/guides/cli) and space for both checkpoints and the Docker image. The two sets of weights total about 17.8 GB on disk.

Check the GPU indices and available memory on the host.

```bash
nvidia-smi --query-gpu=index,name,memory.total,memory.free --format=csv
nvidia-smi topo -m
```

## Download Both Checkpoints

Run these commands on the PC. If you already have both checkpoints, set `MODEL_DIR` and `DRAFT_DIR` in your serving option to the directories containing their respective `config.json` files. The container checks their metadata and tensor headers before starting vLLM.

```bash
HOST_AI_DIR="$HOME/AI"
export HF_HOME="$HOST_AI_DIR/vllm/hf_cache"
mkdir -p "$HOST_AI_DIR/LLM" "$HOST_AI_DIR/Dflash" "$HF_HOME"

hf download meta-models/Muse-Glimmer-1.5-30B-INT4 \
  --revision a40eef960bfbb0afd41ced4ba1fc168f46d968bf \
  --local-dir "$HOST_AI_DIR/LLM/Muse-Glimmer-1.5-30B-INT4"

hf download meta-models/Muse-Glimmer-1.5-30B-INT4-assistant \
  --revision 1966a87abdb368b106ae19d1382667ecf6d0b928 \
  --local-dir "$HOST_AI_DIR/Dflash/Muse-Glimmer-1.5-30B-INT4-assistant"
```

## Pull the Docker Image

```bash
docker pull pilcothink/vllm_pc:0.35.0-muse-glimmer-1.5-30b-int4-m1-inference
```

[Docker Hub](https://hub.docker.com/r/pilcothink/vllm_pc/tags) · `linux/amd64` · CUDA 13.2.1

<details>
<summary>Verify the published image digest</summary>

```bash
docker image inspect pilcothink/vllm_pc:0.35.0-muse-glimmer-1.5-30b-int4-m1-inference \
  --format '{{range .RepoDigests}}{{println .}}{{end}}'
```

The repository digest for this release is shown below.

```text
pilcothink/vllm_pc@sha256:a99c44147f1c51312519530984a699a1681824a151d02ac5853b8f483f95c93b
```

</details>

## Serving Options

> [!IMPORTANT]
> The serving recipes below are starting points. **I strongly recommend tuning these four settings for your GPU configuration and available VRAM, then testing them with your typical prompt lengths and number of concurrent requests.**
>
> - `--kv-cache-memory-bytes` sets the KV cache budget per GPU. Options A and B use `4294967296` (4 GiB).
> - `--max-num-seqs` limits how many sequences vLLM processes at once. Options A and B use `8`.
> - `--max-num-batched-tokens` sets the token budget per scheduling step. All three recipes use `4096`.
> - `--compilation-config` controls CUDA graph capture. If you change `--max-num-seqs`, review `decode_cudagraph_capture_request_sizes` as well. Options A and B use `FULL_DECODE_ONLY` with `[1,2,3,4,5,6,7,8]`.

Run **one** option in a host terminal. Each command starts vLLM in the foreground on port 8000. The default device indices are 0 for TP1 and 0,1 for TP2. Adjust `--gpus` if your GPU indices differ.

Each option uses the original INT4 checkpoints, W4A8 for the target text projections, DFlash2 with up to 15 draft tokens, adaptive verification and full CUDA graphs during decode. The first start may take several minutes while kernels compile.

<details>
<summary><strong>Option A. Single GPU with 32 GB or more (TP1) · RTX 5090 example</strong></summary>

```bash
VLLM_IMAGE='pilcothink/vllm_pc:0.35.0-muse-glimmer-1.5-30b-int4-m1-inference'
MODEL_DIR="$HOME/AI/LLM/Muse-Glimmer-1.5-30B-INT4"
DRAFT_DIR="$HOME/AI/Dflash/Muse-Glimmer-1.5-30B-INT4-assistant"

docker run --rm -it \
  --gpus device=0 \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -p 8000:8000 \
  --mount "type=bind,src=$MODEL_DIR,dst=/model,readonly" \
  --mount "type=bind,src=$DRAFT_DIR,dst=/draft,readonly" \
  -e VLLM_USE_RUST_FRONTEND=0 \
  --entrypoint /bin/bash \
  "$VLLM_IMAGE" -c 'python3 -B /opt/muse_int4/preflight.py /model /draft && exec "$@"' m1 \
  vllm serve /model \
    --served-model-name Muse-Glimmer-1.5-30B-INT4 \
    --host 0.0.0.0 \
    --port 8000 \
    --distributed-executor-backend mp \
    --tensor-parallel-size 1 \
    --load-format safetensors \
    --dtype bfloat16 \
    --quantization fractional_q4 \
    --attention-backend TRITON_ATTN \
    --gpu-memory-utilization 0.90 \
    --kv-cache-memory-bytes 4294967296 \
    --kv-cache-dtype bfloat16 \
    --enable-prefix-caching \
    --enable-chunked-prefill \
    --max-model-len 262144 \
    --max-num-seqs 8 \
    --max-num-batched-tokens 4096 \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,3,4,5,6,7,8]}' \
    --reasoning-parser muse_glimmer \
    --tool-call-parser muse_glimmer \
    --enable-auto-tool-choice \
    --additional-config '{"muse_int4":{"proposal_top_k":4,"decode_w4a16":false,"prefill_segments":true}}' \
    --speculative-config '{"method":"dflash","model":"/draft","quantization":"fractional_q4","num_speculative_tokens":15,"draft_tensor_parallel_size":1,"draft_sample_method":"probabilistic","rejection_sample_method":"block","attention_backend":"TRITON_ATTN","kv_cache_dtype":"bfloat16","enable_adaptive_verification":true}'
```

</details>

<details>
<summary><strong>Option B. Two 24 GB GPUs in one PC (TP2) · RTX 3090 Ti × 2</strong></summary>

Both GPUs must be visible to the same container. The reference setup used two RTX 3090 Ti cards connected by NVLink.

```bash
VLLM_IMAGE='pilcothink/vllm_pc:0.35.0-muse-glimmer-1.5-30b-int4-m1-inference'
MODEL_DIR="$HOME/AI/LLM/Muse-Glimmer-1.5-30B-INT4"
DRAFT_DIR="$HOME/AI/Dflash/Muse-Glimmer-1.5-30B-INT4-assistant"

docker run --rm -it \
  --gpus '"device=0,1"' \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -p 8000:8000 \
  --mount "type=bind,src=$MODEL_DIR,dst=/model,readonly" \
  --mount "type=bind,src=$DRAFT_DIR,dst=/draft,readonly" \
  -e VLLM_USE_RUST_FRONTEND=0 \
  --entrypoint /bin/bash \
  "$VLLM_IMAGE" -c 'python3 -B /opt/muse_int4/preflight.py /model /draft && exec "$@"' m1 \
  vllm serve /model \
    --served-model-name Muse-Glimmer-1.5-30B-INT4 \
    --host 0.0.0.0 \
    --port 8000 \
    --distributed-executor-backend mp \
    --tensor-parallel-size 2 \
    --load-format safetensors \
    --dtype bfloat16 \
    --quantization fractional_q4 \
    --attention-backend TRITON_ATTN \
    --gpu-memory-utilization 0.90 \
    --kv-cache-memory-bytes 4294967296 \
    --kv-cache-dtype bfloat16 \
    --enable-prefix-caching \
    --enable-chunked-prefill \
    --max-model-len 262144 \
    --max-num-seqs 8 \
    --max-num-batched-tokens 4096 \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1,2,3,4,5,6,7,8]}' \
    --reasoning-parser muse_glimmer \
    --tool-call-parser muse_glimmer \
    --enable-auto-tool-choice \
    --additional-config '{"muse_int4":{"proposal_top_k":4,"decode_w4a16":false,"prefill_segments":true}}' \
    --speculative-config '{"method":"dflash","model":"/draft","quantization":"fractional_q4","num_speculative_tokens":15,"draft_tensor_parallel_size":2,"draft_sample_method":"probabilistic","rejection_sample_method":"block","attention_backend":"TRITON_ATTN","kv_cache_dtype":"bfloat16","enable_adaptive_verification":true}'
```

</details>

<details>
<summary><strong>Option C. Single 24 GB GPU (TP1) · Experimental</strong></summary>

Start with one sequence and a shorter context. The KV estimate covers the cache only. Other applications, model loading, vision buffers and CUDA graphs also use VRAM.

```bash
VLLM_IMAGE='pilcothink/vllm_pc:0.35.0-muse-glimmer-1.5-30b-int4-m1-inference'
MODEL_DIR="$HOME/AI/LLM/Muse-Glimmer-1.5-30B-INT4"
DRAFT_DIR="$HOME/AI/Dflash/Muse-Glimmer-1.5-30B-INT4-assistant"

docker run --rm -it \
  --gpus device=0 \
  --ipc=host \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -p 8000:8000 \
  --mount "type=bind,src=$MODEL_DIR,dst=/model,readonly" \
  --mount "type=bind,src=$DRAFT_DIR,dst=/draft,readonly" \
  -e VLLM_USE_RUST_FRONTEND=0 \
  --entrypoint /bin/bash \
  "$VLLM_IMAGE" -c 'python3 -B /opt/muse_int4/preflight.py /model /draft && exec "$@"' m1 \
  vllm serve /model \
    --served-model-name Muse-Glimmer-1.5-30B-INT4 \
    --host 0.0.0.0 \
    --port 8000 \
    --distributed-executor-backend mp \
    --tensor-parallel-size 1 \
    --load-format safetensors \
    --dtype bfloat16 \
    --quantization fractional_q4 \
    --attention-backend TRITON_ATTN \
    --gpu-memory-utilization 0.90 \
    --kv-cache-memory-bytes 1610612736 \
    --kv-cache-dtype bfloat16 \
    --enable-prefix-caching \
    --enable-chunked-prefill \
    --max-model-len 32768 \
    --max-num-seqs 1 \
    --max-num-batched-tokens 4096 \
    --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","decode_cudagraph_capture_request_sizes":[1]}' \
    --reasoning-parser muse_glimmer \
    --tool-call-parser muse_glimmer \
    --enable-auto-tool-choice \
    --additional-config '{"muse_int4":{"proposal_top_k":4,"decode_w4a16":false,"prefill_segments":true}}' \
    --speculative-config '{"method":"dflash","model":"/draft","quantization":"fractional_q4","num_speculative_tokens":15,"draft_tensor_parallel_size":1,"draft_sample_method":"probabilistic","rejection_sample_method":"block","attention_backend":"TRITON_ATTN","kv_cache_dtype":"bfloat16","enable_adaptive_verification":true}'
```

</details>

## Verify the Server

Run in a second terminal on the same PC.

```bash
curl -fsS http://127.0.0.1:8000/health && echo "Server ready"
curl -fsS http://127.0.0.1:8000/v1/models
```

The model list should include `Muse-Glimmer-1.5-30B-INT4`. Send a chat request once the server is ready.

```bash
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "Muse-Glimmer-1.5-30B-INT4",
    "messages": [{"role": "user", "content": "What is 2 + 3? Give the answer as a number."}],
    "max_tokens": 512
  }'
```

### View logs

```bash
VLLM_IMAGE='pilcothink/vllm_pc:0.35.0-muse-glimmer-1.5-30b-int4-m1-inference'
docker logs --tail 100 -f "$(docker ps -q --filter publish=8000 --filter ancestor="$VLLM_IMAGE")"
```

Press `Ctrl+C` in the original serving terminal to stop the server.

## Sources

- [Meta · Muse Glimmer 1.5 30B INT4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4/tree/a40eef960bfbb0afd41ced4ba1fc168f46d968bf)
- [Meta · DFlash2 INT4 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4-assistant/tree/1966a87abdb368b106ae19d1382667ecf6d0b928)
- [Meta · Muse inference](https://github.com/meta-models/muse-inference)
- [vLLM · v0.35.0](https://github.com/vllm-project/vllm/releases/tag/v0.35.0)
