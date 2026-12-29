# 05 · Serve on two hosts and compare

**English** · [한국어](README.ko.md) · [Home](../README.md) · [Overview](../01-Overview/README.md) · [Design](../02-Architecture/README.md) · [Training](../03-Training/README.md) · [Results](../04-Benchmarks/README.md) · **Serving**

[PaPaSpec · Parallel-Parallel Speculative Decoding](https://arxiv.org/abs/2611.37439) · [Quick start](../README.md#setup) · [Measured configuration](#reproduction)

<a id="gpu"></a>

## PC GPU coverage

Use one Linux arm64 GB10 Spark and one Linux x86-64 PC with one selected NVIDIA GPU. The table lists kernel targets. We verified end-to-end RC2 serving and benchmarks on a single RTX 3090 Ti.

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

### RC2 model revisions and image digests

| Artifact | Pinned identifier |
|---|---|
| [Target](https://huggingface.co/Pilcothink/Qwen4-35B-A3B-NVFP4-Quarter-dome/tree/54797739d9ef443cbcf073b5d2f61f0f4b75284c) | `54797739d9ef443cbcf073b5d2f61f0f4b75284c` |
| [INT4 drafter](https://huggingface.co/Pilcothink/Qwen4-35B-A3B-PaPaSpec-INT4-W4A16/tree/ab588d5488ef90f9d4d418526a06592c83b5f8f7) | `ab588d5488ef90f9d4d418526a06592c83b5f8f7` |
| [Docker Hub · Spark](https://hub.docker.com/r/pilcothink/vllm_spark/tags?name=qwen4-35b-a3b-eboost-verifier) | `sha256:a275337a3f12bee4a9d611dc5f5079de51c292bd0e791290ceddd17631c2b213` |
| [Docker Hub · PC](https://hub.docker.com/r/pilcothink/vllm_pc/tags?name=qwen4-35b-a3b-eboost-drafter) | `sha256:49f5ff5644c6a37cfdc2aef57ca4fba9920b469ef9581caac2c5dea9a305c105` |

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

After setting `VLLM_IMAGE` on each host, run this check before entering the container. Both images should report protocol `12`.

```sh
docker image inspect --format '{{index .Config.Labels "io.pilcothink.eboost.protocol"}}' "$VLLM_IMAGE"
```

The previous images also used protocol 12. Use the digests above to identify RC2.

<a id="launch"></a>

## Spark settings

Follow [steps 4–8 in the main guide](../README.md#pc). Start the PC drafter first and run `vllm serve` on the Spark. Use the matching RC2 images. The Spark passes the following settings from step 6 to the PC at connection time.

| Variable | Default | Accepted values | Purpose |
|---|---|---|---|
| `QWEN4_PAPASEC_K` | 4 | 1–7 | Draft length. The serving command passes the same value to `num_speculative_tokens`. |
| `QWEN4_PAPASEC_BRANCHES` | 16 | 1–15 × K | Parallel branches. K4 allows up to 60. |
| `QWEN4_PAPASEC_LOOPS` | 1 | 1–3 | Middle-layer passes during parallel drafting |
| `QWEN4_PAPASEC_BONUS` | 1 | 0 or 1 | Allow bonus-token candidates after full acceptance |
| `QWEN4_PAPASEC_POLICY` | `dynamic` | `dynamic`, `uniform` | Allocate branches by probability or evenly |
| `QWEN4_PAPASEC_RECOVERY` | `full` | `full` only | Use all committed context features on a miss |

**We tested K4, 16 branches, one loop, bonus enabled, dynamic allocation and NCCL.** The table gives input validation limits. VRAM and CUDA Graph constraints can restrict which combinations run. Check the branch limit when changing K. To enable prefix caching, replace `--no-enable-prefix-caching` with `--enable-prefix-caching` in step 7. Benchmarks used caching off.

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

<a id="pc"></a>

## Confirm RC2 is running

On the PC, run `python3 -B -u /recovery/fused_peer.py`. On the Spark, pass both `--scheduler-cls ready_scheduler.ReadyScheduler` and `--worker-cls opt_worker.Optimized` to `vllm serve`. Mount only the model directories and FlashInfer cache. Old experimental mounts can hide the packaged files.

| Host | Log entry | What to check |
|---|---|---|
| PC | `READY` | Listening for the Spark |
| PC | `PROFILE_READY` | K4, 16 branches, one loop |
| Both | `PP_NCCL_READY` | NCCL connected |
| Spark | `EBOOST_HANDOFF` | CPU handoff initialized |
| PC | `RECOVERY_TRIAL` | `mode=fused`, `recovery=F64`, `planning=64` |

F64 rescores 64 candidates for the first recovery position after a miss and retains 16. Drafter precision remains INT4 W4A16. The planning budget of 64 per position produces 16 parallel branches by default. The CPU handoff and F64 recovery apply to eligible single-request steps.

The main guide shows the arguments used by the default RC2 entrypoints. FlashInfer kernels and graph preparation can take time on the first launch. RC2 omits the earlier per-cycle timing probes.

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

In the December 29 experiment, each configuration ran llama-benchy six times and SpeedBench once. To explore other settings, change branch count and loop count one at a time and compare the same inputs at the same temperature.
