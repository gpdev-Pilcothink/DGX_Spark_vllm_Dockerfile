# 05 · Serve on two hosts and compare

**English** · [한국어](README.ko.md) · [Home](../README.md) · [Overview](../01-Overview/README.md) · [Design](../02-Architecture/README.md) · [Training](../03-Training/README.md) · [Results](../04-Benchmarks/README.md) · **Serving**

[PaPaSpec · Parallel-Parallel Speculative Decoding](https://arxiv.org/abs/2611.37439) · [Quick start](../README.md#setup) · [Measured configuration](#reproduction)

<a id="gpu"></a>

## PC GPU coverage

Use one Linux arm64 GB10 Spark and one Linux x86-64 PC with one selected NVIDIA GPU. The table lists kernel targets. End-to-end execution with the extra recovery modules was verified only on the RTX 3090 Ti.

| Architecture | SM | Evidence |
|---|---|---|
| Ampere | 80 | Offline kernel checks |
| Ampere | 86 | **RTX 3090 Ti measured on one card** |
| Ada Lovelace | 89 | Offline kernel checks |
| Hopper | 90 | Offline kernel checks |
| Blackwell | 100, 120 | Offline kernel checks |

Both machines require Docker with NVIDIA GPU access. Limit the Spark API on port 8000, the PC control port 29578 and NCCL peer traffic to a trusted private network. Embeddings, tokens and hidden states cross the network unencrypted.

<a id="files"></a>

<a id="models"></a>

## Download the public checkpoints and images

| Public artifact | DGX Spark | Linux PC |
|---|:---:|:---:|
| [Hugging Face · Quarter-dome NVFP4 target](https://huggingface.co/Pilcothink/Qwen4-35B-A3B-NVFP4-Quarter-dome) | ✓ | — |
| [Hugging Face · PaPaSpec C11000 INT4 drafter](https://huggingface.co/Pilcothink/Qwen4-35B-A3B-PaPaSpec-INT4-W4A16) | ✓ | ✓ |
| [Docker Hub · pilcothink/vllm_spark:qwen4-35b-a3b-eboost-verifier](https://hub.docker.com/r/pilcothink/vllm_spark/tags?name=qwen4-35b-a3b-eboost-verifier) | Linux arm64 | — |
| [Docker Hub · pilcothink/vllm_pc:qwen4-35b-a3b-eboost-drafter](https://hub.docker.com/r/pilcothink/vllm_pc/tags?name=qwen4-35b-a3b-eboost-drafter) | — | Linux amd64 |

Only the Spark needs the target. On both machines, mount the same INT4 folder with `config.json`, `quantization.json` and `model.safetensors`. It includes the proposal head. The Spark sends the input embeddings at connection time, so the BF16 checkpoint is unnecessary.

The eBoost drafter is the GPTQ INT4 W4A16 export of C11000, fine-tuned from [incoai DFlash2](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) for PaPaSpec. The original Quarter-dome NVFP4 DFlash2 is used in the stock control.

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

<a id="images"></a>

### Published revisions and digests

| Artifact | Pinned identifier |
|---|---|
| [Target](https://huggingface.co/Pilcothink/Qwen4-35B-A3B-NVFP4-Quarter-dome/tree/54797739d9ef443cbcf073b5d2f61f0f4b75284c) | `54797739d9ef443cbcf073b5d2f61f0f4b75284c` |
| [INT4 drafter](https://huggingface.co/Pilcothink/Qwen4-35B-A3B-PaPaSpec-INT4-W4A16/tree/ab588d5488ef90f9d4d418526a06592c83b5f8f7) | `ab588d5488ef90f9d4d418526a06592c83b5f8f7` |
| [Docker Hub · Spark](https://hub.docker.com/r/pilcothink/vllm_spark/tags?name=qwen4-35b-a3b-eboost-verifier) | `sha256:c3b569cab2ed8562e61b50b1fa07360eb4804677e94dd0350fb0af3abd5b5216` |
| [Docker Hub · PC](https://hub.docker.com/r/pilcothink/vllm_pc/tags?name=qwen4-35b-a3b-eboost-drafter) | `sha256:5bd7a26723d99419cc2d56134219780063b4e29b3f3c2ebd4629238254a422ff` |

Check the INT4 SHA-256 on both hosts. Compare the registry digest of the image on each host against the corresponding row above.

```sh
cd "$HOME/AI/Model/Qwen4-35B-A3B-PaPaSpec-INT4-W4A16" && \
  echo "7402cf5d467ed2eb06b283839a20bf8971fb45afdf62a841ea00d7967450217b  model.safetensors" | sha256sum -c -
```

On the Spark.

```sh
docker image inspect --format '{{json .RepoDigests}}' pilcothink/vllm_spark:qwen4-35b-a3b-eboost-verifier
```

On the PC.

```sh
docker image inspect --format '{{json .RepoDigests}}' pilcothink/vllm_pc:qwen4-35b-a3b-eboost-drafter
```

#### Optional file and image checks

If startup fails, check the model files on each host. The commands print only missing or empty files. The INT4 drafter includes its quantization metadata in `quantization.json`. On the Spark, `QWEN4_PAPASEC_CHECKPOINT` points to this file.

On both hosts.

```sh
DRAFT="$HOME/AI/Model/Qwen4-35B-A3B-PaPaSpec-INT4-W4A16"
for file in config.json quantization.json model.safetensors; do
  test -s "$DRAFT/$file" || echo "Missing or empty: $DRAFT/$file"
done
```

On the Spark only.

```sh
INDEX="$HOME/AI/Model/Qwen4-35B-A3B-NVFP4-Quarter-dome/model.safetensors.index.json"
test -s "$INDEX" || echo "Missing or empty: $INDEX"
```

In the host shell where you set `VLLM_IMAGE`, check the communication protocol. Both images should report `12`.

```sh
docker image inspect --format '{{index .Config.Labels "io.pilcothink.eboost.protocol"}}' "$VLLM_IMAGE"
```

<a id="launch"></a>

## Serve directly with the public images

Follow [steps 4–8 in the main guide](../README.md#pc). Start the PC worker first, then run `vllm serve` on the Spark. Both images use protocol 12.

| Spark setting | Example | Purpose |
|---|---|---|
| `QWEN4_PAPASEC_K` | 4 | Draft length. The same value sets `num_speculative_tokens`. |
| `QWEN4_PAPASEC_BRANCHES` | 16 | Number of candidates prepared during verification |
| `QWEN4_PAPASEC_LOOPS` | 1 | Number of middle-layer passes |
| `QWEN4_PAPASEC_BONUS` | 1 | Allow bonus-token candidates after full acceptance |
| `QWEN4_PAPASEC_POLICY` | `dynamic` | Allocate candidates by probability |
| `QWEN4_PAPASEC_RECOVERY` | `full` | Recover with all hidden states after a miss |

The image defaults to K5, 20 branches and three loops. Change these values in the Spark container command. The PC receives the settings when the Spark connects. The public example uses `ready_scheduler.ReadyScheduler` and `ready_worker.ReadyWorker` with prefix caching enabled.

<a id="verify"></a>

## Temperature-zero request in another Spark shell

```sh
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-NVFP4-Quarter-dome","messages":[{"role":"user","content":"Explain speculative decoding in one sentence."}],"temperature":0,"seed":42,"max_tokens":256}'
```

Logs appear in the two foreground terminals. To view recent lines from another terminal, run these commands on the Spark and PC, respectively.

```sh
docker logs --tail 80 eboost-verifier
```

```sh
docker logs --tail 80 eboost-drafter
```

<a id="reproduction"></a>

## Extra files used in the final benchmark

**The following steps require the additional experimental files.** The models and Docker images are public. The CPU scheduling and F64 recovery files are not included with this guide. To reproduce the experiment with those files, use the following launch sequence instead of the quick start.

```text
$HOME/AI/
├── Model/
│   ├── Qwen4-35B-A3B-NVFP4-Quarter-dome/       (Spark)
│   └── Qwen4-35B-A3B-PaPaSpec-INT4-W4A16/     (Spark + PC)
└── eboost-runtime/
    ├── spark/                                 (Spark)
    │   ├── opt_worker.py
    │   ├── cycle_probe.py
    │   ├── qd_profile.py
    │   └── notify_pair.so
    └── pc/                                    (PC)
        ├── decode_experiments.py
        ├── fused_peer.py
        ├── extended.py
        ├── extended_worker.py
        ├── conditional.py
        └── conv_recovery.py
```

`notify_pair.so` is a Linux arm64 callback library for the Spark. It must be built from the matching `notify_pair.c`. The PC module `decode_experiments.py` verifies four in-image modules by hash. Use the matching files and images together.

**Start the PC first, then connect the Spark.** Run `ip -br -4 addr` on each host. Replace the placeholders with the same pair of IPv4 addresses on both hosts. Set `NIC` to the local interface that reaches the other host. On the PC, `GPU=0` selects the first GPU.

<a id="pc"></a>

Complete steps 1–3 above, then follow steps 4–8 below.

### 4. Open the drafter container on the Linux PC

```sh
SPARK_IP="<SPARK_IPV4>"
PC_IP="<PC_IPV4>"
NIC="<PC_INTERFACE>"
GPU=0
HOST_AI_DIR="$HOME/AI"
VLLM_IMAGE="pilcothink/vllm_pc:qwen4-35b-a3b-eboost-drafter"
RT="$HOST_AI_DIR/eboost-runtime"

job=$(mktemp -d) &&
  printf '%s\n' '{"mode":"fused","recovery":"F64","planning":64}' > "$job/trial" &&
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
  -e PP_PROFILE=overlap \
  -e PYTHONPATH=/opt/pp:/verified:/recovery:/trialdata \
  -v "$RT/pc:/recovery:ro" \
  -v "$job:/job:ro" \
  -v "$RT/pc/decode_experiments.py:/verified/decode_experiments.py:ro" \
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
RT="$HOST_AI_DIR/eboost-runtime"

mkdir -p "$HOST_AI_DIR/flashinfer-cache"
logs=$(mktemp -d) &&
  echo "Log directory $logs" &&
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
  -e PYTHONPATH=/opt/nextmix:/diag \
  -v "$RT/spark:/diag:ro" \
  -v "$logs:/diagdata" \
  --entrypoint /bin/sh \
  "$VLLM_IMAGE"
```

### 7. Run vLLM inside the Spark container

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

In a separate Spark terminal, [check readiness and send the temperature-zero request](#verify).

The Spark command selects `opt_worker.Optimized` and disables prefix caching. After a request, check `RECOVERY_TRIAL` on the PC for `mode=fused`, `recovery=F64` and `planning=64`. The measured runs used a prepopulated FlashInfer cache and XQA, with 13 graphs for each model.

<a id="tuning"></a>

## Comparison settings

The control used [Quarter-dome](https://huggingface.co/Pilcothink/Qwen4-35B-A3B-NVFP4-Quarter-dome) and [its original DFlash2](https://huggingface.co/Pilcothink/Qwen4-35B-A3B-DFlash2-NVFP4-Quarter-dome) on the same Spark. The HC Split image ID starts with `48c9f1ea48f0`. Both arms used `QWEN4_B12X_QSA=1`, `B12X_W4A16_A4_PREFILL_FUSED_SUM=1`, B12X Linear and MoE, 30,000,000,000 bytes of NVFP4 KV, FP8 indexing, resident N-grams, context 1,048,576, 25 sequence slots, 4,096 batched tokens, `FULL_DECODE_ONLY` and prefix caching off.

Compare the stock and eBoost configurations one at a time. Keep both hosts running for eBoost. Replace `<SPARK_IPV4>` with the Spark address in each client command.

```sh
SPARK_IP="<SPARK_IPV4>"
llama-benchy \
  --base-url "http://$SPARK_IP:8000/v1" \
  --model Qwen4-35B-A3B-NVFP4-Quarter-dome \
  --tg 256 --depth 0 1024 2048 --concurrency 1 --exact-tg \
  --extra-body seed=42 --extra-body temperature=0
```

```sh
SPARK_IP="<SPARK_IPV4>"
speedbench run --url "http://$SPARK_IP:8000/v1" \
  --model Qwen4-35B-A3B-NVFP4-Quarter-dome \
  --workload all --input-tokens 2048 --max-output-tokens 256 \
  --concurrency 1 --requests 3 --warmup 3 --seed 42 --temperature 0 --skip-checks --png
```

We also set NumPy input seed 42 before llama-benchy sampling. SpeedBench v1.0.1 applies `--seed` to inputs, so we added `seed=42` to generation JSON separately. These plain CLIs alone do not guarantee identical hashes. The private 128-prompt HTTP set is excluded.

Keep 4/16/1 for the reference run. For follow-up experiments, vary the branch count first at fixed K and then change only the loop count. Record verification counts and cycle times on hits and misses. Other combinations with these extra modules are unqualified.
