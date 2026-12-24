# Hy4.1-flash-INT4 on DGX Spark

Serve [Tencent Hy4.1-flash-INT4](https://huggingface.co/tencent/Hy4.1-flash-INT4) with the built-in DFly drafter on one or two DGX Sparks. One Spark reads four Engram embedding tables from local NVMe. Two Sparks split the tables across memory. Both configurations keep all MoE experts in memory.

> [!IMPORTANT]
> **Complete the [Multi-Node Cluster Setup](https://github.com/gpdev-Pilcothink/DGX_Spark_vllm_Dockerfile#multi-node-cluster-setup) and verify communication between both Sparks before running TP2.** Follow NVIDIA's [Connect Multiple DGX Sparks](https://build.nvidia.com/spark/connect-multiple-sparks) and [Set Up NCCL](https://build.nvidia.com/spark/nccl/stacked-sparks) instructions.

> [!WARNING]
> **The head DGX Spark needs `run_cluster_dual.sh`.** Download the [cluster launcher](https://github.com/gpdev-Pilcothink/DGX_Spark_vllm_Dockerfile/blob/b13f064cb3e6e04c2969e981f07717b220005db3/run_cluster_dual.sh) separately. Pulling the image does not install it. Start the cluster from the directory containing the script.

## Prerequisites

- One or two 128 GB DGX Sparks with Docker, NVIDIA GPU support and the Hugging Face CLI.
- Local NVMe on each Spark. Allow about 216 GB for the checkpoint and 29 GB for the image, plus space for caches and kernel compilation.
- For TP2, use the same absolute paths on both hosts. The head needs passwordless SSH access to the worker and permission to run Docker there.
- The test hosts used `vm.swappiness=150` and `vm.compaction_proactiveness=5`. See [optional memory settings](../../README.md#simple-memory-settings-optional).

## Download the Model

Run on the single Spark or on **both** TP2 hosts. The checkpoint includes the drafter and Engram tables. Keep all 132 safetensors shards in the same directory.

```bash
HOST_AI_DIR="$HOME/AI"
MODEL_ROOT="$HOST_AI_DIR/Model"
HF_CACHE_DIR="$HOST_AI_DIR/vllm/hf_cache"
MODEL_ID="tencent/Hy4.1-flash-INT4"
MODEL_NAME="Hy4.1-flash-INT4"
MODEL_REVISION="2e1120e7a523a05f1092f066e565e0b55c6e887b"

mkdir -p "$MODEL_ROOT" "$HF_CACHE_DIR"
hf download "$MODEL_ID" --revision "$MODEL_REVISION" \
  --local-dir "$MODEL_ROOT/$MODEL_NAME"
```

## Pull the Docker Image

Run on each host. This Linux ARM64 image uses the HY4.1 development build of vLLM (`0.36.0.dev0+cu132.hy41.g0e21a53a`).

```bash
VLLM_IMAGE='pilcothink/vllm_spark:hy41-flash-int4'

docker pull "$VLLM_IMAGE"
docker image inspect "$VLLM_IMAGE" --format '{{range .RepoDigests}}{{println .}}{{end}}'
```

For TP2, verify that both hosts report the same image digest.

## Serving Options

| Option | DGX Spark configuration | Engram tables | KV cache per GPU | Default context | Max sequences |
| --- | --- | --- | ---: | ---: | ---: |
| A | Single (TP1) | Local SSD | 3 GiB | 262,144 | 6 |
| B | Dual (TP2) | Sharded in memory | 3 GiB | 262,144 | 6 |

> [!NOTE]
> **262,144 tokens is a conservative default chosen to accommodate differences in available memory across DGX Spark deployments.** The model supports up to **1,048,576 tokens (1M)**, including input and output. Serving at 1M requires enough free memory and a larger KV cache on every GPU.
>
> To target 1M, replace `--max-model-len 262144` with `--max-model-len 1048576` and increase `--kv-cache-memory-bytes` to match the memory available on each host. The 3 GiB setting below is too small for 1M. Both configurations were tested with a 262,144-token limit. Full 1M serving has not been tested here.

Choose one option. Both serve `hy4.1-flash` on port 8000 with DFly K5 and 4,096 batched tokens. The measured KV capacity was 305,954 tokens per engine, enough for one full-length request at a time.

## Option A. Single DGX Spark (TP1)

<details>
<summary>Show serving commands</summary>

### Open the container

Run on the Spark that holds the local checkpoint.

```bash
VLLM_IMAGE='pilcothink/vllm_spark:hy41-flash-int4'
HOST_AI_DIR="$HOME/AI"
HF_CACHE_DIR="$HOST_AI_DIR/vllm/hf_cache"

docker run -it \
  --rm \
  --gpus all \
  --ipc=host \
  --cap-add=IPC_LOCK \
  --security-opt seccomp=unconfined \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  --ulimit core=0 \
  -p 8000:8000 \
  -v "$HOST_AI_DIR/Model/Hy4.1-flash-INT4:/model:ro" \
  -v "$HF_CACHE_DIR:/root/.cache/huggingface" \
  --entrypoint /bin/bash \
  "$VLLM_IMAGE"
```

### Run vLLM inside the container

```bash
vllm serve /model \
  --served-model-name hy4.1-flash \
  --host 0.0.0.0 \
  --port 8000 \
  --distributed-executor-backend uni \
  --tensor-parallel-size 1 \
  --dtype bfloat16 \
  --load-format safetensors \
  --safetensors-load-strategy lazy \
  --engram-config '{"cpu_offload":false,"disk_offload":true}' \
  --gpu-memory-utilization 0.85 \
  --kv-cache-memory-bytes 3221225472 \
  --kv-cache-dtype fp8_ds_mla \
  --mm-processor-cache-gb 0 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --max-model-len 262144 \
  --max-num-seqs 6 \
  --max-num-batched-tokens 4096 \
  --reasoning-parser hy_v4 \
  --tool-call-parser hy_v4 \
  --enable-auto-tool-choice \
  --speculative-config '{"method":"dfly","num_speculative_tokens":5}'
```

The startup log should list Engram layers 2, 12, 22 and 32 with BF16 rows on disk.

</details>

## Option B. Dual DGX Spark (TP2)

<details>
<summary>Show serving commands</summary>

### Download the launcher on the head

```bash
mkdir -p "$HOME/dgx-spark-vllm"
cd "$HOME/dgx-spark-vllm"

curl -fL \
  https://raw.githubusercontent.com/gpdev-Pilcothink/DGX_Spark_vllm_Dockerfile/b13f064cb3e6e04c2969e981f07717b220005db3/run_cluster_dual.sh \
  -o run_cluster_dual.sh

echo 'ad3a7bfc8a47989fa4c74e4f8c6d77acf44a60c36b523ef84dbd6d211267be83  run_cluster_dual.sh' | sha256sum -c -
```

### Start from the head

Run `ip -br -4 addr` and `ibdev2netdev` on both hosts. Replace `<FABRIC_INTERFACE>`, `<RDMA_HCA>` and `<WORKER_FABRIC_IP>`. The example assumes matching interface and HCA names and distinct fabric IP addresses.

Start the following command **on the head only**. The launcher uses host networking and starts both ranks. Keep port 29501 available for the distributed master and port 8000 for the API.

```bash
cd "$HOME/dgx-spark-vllm"

VLLM_IMAGE='pilcothink/vllm_spark:hy41-flash-int4'
HOST_AI_DIR="$HOME/AI"
HF_CACHE_DIR="$HOST_AI_DIR/vllm/hf_cache"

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
  --device=/dev/infiniband \
  --cap-add=IPC_LOCK \
  --security-opt seccomp=unconfined \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  --ulimit core=0 \
  -v "$HOST_AI_DIR/Model/Hy4.1-flash-INT4:/model:ro" \
  -e NCCL_SOCKET_IFNAME="$MN_IF_NAME" \
  -e NCCL_IB_HCA="$NCCL_HCA" \
  -e NCCL_IB_DISABLE=0 \
  -e NCCL_IGNORE_CPU_AFFINITY=1 \
  -e GLOO_SOCKET_IFNAME="$MN_IF_NAME" \
  -- \
  vllm serve /model \
    --served-model-name hy4.1-flash \
    --host 0.0.0.0 \
    --port 8000 \
    --distributed-executor-backend mp \
    --tensor-parallel-size 2 \
    --dtype bfloat16 \
    --load-format safetensors \
    --safetensors-load-strategy lazy \
    --engram-config '{"cpu_offload":false,"disk_offload":false}' \
    --gpu-memory-utilization 0.85 \
    --kv-cache-memory-bytes 3221225472 \
    --kv-cache-dtype fp8_ds_mla \
    --mm-processor-cache-gb 0 \
    --enable-prefix-caching \
    --enable-chunked-prefill \
    --max-model-len 262144 \
    --max-num-seqs 6 \
    --max-num-batched-tokens 4096 \
    --reasoning-parser hy_v4 \
    --tool-call-parser hy_v4 \
    --enable-auto-tool-choice \
    --speculative-config '{"method":"dfly","num_speculative_tokens":5}'
```

The head logs appear in this terminal. To follow the worker logs, run `docker logs --tail 100 -f <CONTAINER_NAME>` on the worker using the name printed by the launcher.

</details>

## Verify the Server

Open a second terminal on the single Spark or the head. The first startup compiles kernels. Wait for `Application startup complete` before sending requests.

```bash
MODEL_NAME="hy4.1-flash"
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/models
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d "{\"model\":\"$MODEL_NAME\",\"messages\":[{\"role\":\"user\",\"content\":\"What is the capital of France?\"}],\"max_tokens\":1024,\"temperature\":0}"
```

From another machine, use `http://<HEAD_API_HOST>:8000/v1` with the serving host's LAN address.

## Test Results

### Inference speed

[SpeedBench 1.0.0](https://github.com/gpdev-Pilcothink/SpeedBench/tree/ac80b02cf4d37ff9a2a8f5fb9fd1860a8299f250) · 2026-12-24 UTC · concurrency 1 · three rounds · 256 output tokens · model defaults for sampling. The benchmark used the checkpoint tokenizer and the same inference files as the release build. Hard targeted 131,072 input tokens and vLLM reported 131,093 after chat formatting.

| Mode | Test | Requests | Decode (tok/s) | Prefill (tok/s) | TTFT (s) |
| --- | --- | ---: | ---: | ---: | ---: |
| TP1 | Standard | 24/24 | 25.00 | 1,537.22 | 1.52 |
| TP1 | Hard 131K | 3/3 | 23.47 | 1,406.36 | 93.80 |
| TP2 | Standard | 24/24 | 45.49 | 2,329.58 | 1.01 |
| TP2 | Hard 131K | 3/3 | 46.21 | 2,471.63 | 53.17 |

SpeedBench estimates decode and prefill rates. All timed requests used the full 256-token allowance for reasoning. The separate fixed-answer checks allowed up to 8,192 output tokens and passed 12/12 in each run.

<details>
<summary><strong>Run SpeedBench</strong></summary>

Install [SpeedBench](https://github.com/gpdev-Pilcothink/SpeedBench) on the benchmark client. Set `TOKENIZER` to the local copy of the model's `tokenizer.json`. For a remote client, replace `127.0.0.1` with the serving host’s LAN address.

```bash
TOKENIZER="$HOME/AI/Model/Hy4.1-flash-INT4/tokenizer.json"

speedbench run --url http://127.0.0.1:8000/v1 --model hy4.1-flash \
  --workload all --input-tokens 2048 --concurrency 1 \
  --tokenizer "$TOKENIZER" --png

speedbench run --url http://127.0.0.1:8000/v1 --model hy4.1-flash \
  --hard --input-tokens 131072 --concurrency 1 \
  --tokenizer "$TOKENIZER" --png
```

</details>

<details>
<summary><strong>TP1 · Single DGX Spark · Standard and Hard</strong></summary>

![TP1 Standard results for all eight workloads](results/TP1-K5-Standard.png)

![TP1 Hard results with 131,072 input tokens requested](results/TP1-K5-Hard-131072.png)

</details>

#### TP2 · Dual DGX Spark

![TP2 Standard results for all eight workloads](results/TP2-K5-Standard.png)

![TP2 Hard results with 131,072 input tokens requested](results/TP2-K5-Hard-131072.png)

## Sources

- [Tencent Hy4.1-flash-INT4](https://huggingface.co/tencent/Hy4.1-flash-INT4/tree/2e1120e7a523a05f1092f066e565e0b55c6e887b)
- [vLLM · HY4.1 Flash support](https://github.com/vllm-project/vllm/pull/77374)
- [FlashInfer 0.7.7](https://github.com/flashinfer-ai/flashinfer/tree/7ac8e6a88583dbb9ca027ba25e1787a8305cfd08)
