# Qwen4-35B-A3B-NVFP4-Quarter-dome · eBoost

[PaPaSpec · Parallel-Parallel Speculative Decoding](https://arxiv.org/abs/2611.37439) · [순정 Quarter-dome 가이드](../Qwen4-35B-A3B-NVFP4-Quarter-dome/README.md) · [실행 명령](#setup)

[English](README.md) · **한국어** · [개요](01-Overview/README.ko.md) · [구조](02-Architecture/README.ko.md) · [학습](03-Training/README.ko.md) · [실험 결과](04-Benchmarks/README.ko.md) · [상세 서빙](05-Serving/README.ko.md)

<a id="downloads"></a>

## 모델과 Docker 이미지

| 공개 파일 | DGX Spark | Linux PC |
|---|:---:|:---:|
| [Hugging Face · Quarter-dome NVFP4 본모델](https://huggingface.co/Pilcothink/Qwen4-35B-A3B-NVFP4-Quarter-dome) | ✓ | — |
| [Hugging Face · PaPaSpec C11000 INT4 드래프터](https://huggingface.co/Pilcothink/Qwen4-35B-A3B-PaPaSpec-INT4-W4A16) | ✓ | ✓ |
| [Docker Hub · pilcothink/vllm_spark:qwen4-35b-a3b-eboost-verifier](https://hub.docker.com/r/pilcothink/vllm_spark/tags?name=qwen4-35b-a3b-eboost-verifier) | Linux arm64 | — |
| [Docker Hub · pilcothink/vllm_pc:qwen4-35b-a3b-eboost-drafter](https://hub.docker.com/r/pilcothink/vllm_pc/tags?name=qwen4-35b-a3b-eboost-drafter) | — | Linux amd64 |

두 장비에 같은 INT4 드래프터를 둔다. Spark는 본모델도 로드한다. 별도 BF16 드래프터는 필요 없다.

**DGX Spark에 다른 PC의 GPU 한 장을 보태면 빨라질까?** Spark가 현재 초안을 검증하는 동안 2.5GbE로 연결한 RTX 3090 Ti가 다음 초안을 만들었다.

## 12월 29일 최종 실험 · llama-benchy

**최고 회차 평균은 순정 DFlash2 104.78 tok/s, eBoost 113.74 tok/s**였다. 각각 6회 중 가장 빨랐던 회차끼리 비교하면 eBoost가 8.54% 빨랐다. 6회 전체 평균은 103.07 → 106.94 tok/s로 3.75% 높았다.

아래는 회차별 시간 계측을 사용한 최종 실험판의 기록이다. 현재 배포 이미지에서 계측을 제거했다. 온도 0, 동시성 1, 시드 42, 프리픽스 캐시 OFF로 측정했다. 각 값은 깊이 0·1,024·2,048에서 얻은 tg256 평균 t/s 세 값의 산술평균이다.

| 회차 | 순정 DFlash2 (tok/s) | eBoost (tok/s) |
|---|---:|---:|
| 1 | 103.29 | **113.74** |
| 2 | **104.78** | 107.06 |
| 3 | 103.74 | 108.05 |
| 4 | 103.24 | 102.55 |
| 5 | 99.60 | 106.28 |
| 6 | 103.77 | 103.97 |
| **6회 평균** | 103.07 | 106.94 |

**답변 완료 시간은 줄지 않았다.** 같은 실험의 SpeedBench에서 디코딩 추정치는 122.15 → 128.16 tok/s로 높아졌지만, 첫 토큰 대기는 349 → 737ms, 응답 완료 시간은 2.30 → 2.62초로 늘었다. 이전 온도 1 실험에서 llama-benchy 디코딩은 순정보다 3.94% 낮았다. [상세 결과와 한계](04-Benchmarks/README.ko.md#earlier)

> [!IMPORTANT]
> **기존 사용자도 두 장비에서 이미지를 다시 받아야 한다.** 같은 태그를 RC2로 갱신했다. CPU 대기 개선과 F64 복구 코드를 두 이미지에 포함했고 회차별 시간 계측을 제거했다. 외부 패치나 별도 BF16 가중치가 필요 없다. [RC2 다이제스트 확인](05-Serving/README.ko.md#images)

<a id="setup"></a>

## 공개 이미지로 실행하기

두 Linux 장비에서 Docker와 NVIDIA GPU 컨테이너 지원, Hugging Face CLI(`hf`)를 준비한다. 신뢰하는 사설망에서만 실행한다. 두 장비 사이의 통신은 암호화되지 않는다.

### 1. DGX Spark에서 본모델과 INT4 드래프터 다운로드

```sh
hf download Pilcothink/Qwen4-35B-A3B-NVFP4-Quarter-dome \
  --revision 54797739d9ef443cbcf073b5d2f61f0f4b75284c \
  --local-dir "$HOME/AI/Model/Qwen4-35B-A3B-NVFP4-Quarter-dome"

hf download Pilcothink/Qwen4-35B-A3B-PaPaSpec-INT4-W4A16 \
  --revision ab588d5488ef90f9d4d418526a06592c83b5f8f7 \
  --local-dir "$HOME/AI/Model/Qwen4-35B-A3B-PaPaSpec-INT4-W4A16"
```

### 2. Linux PC에서 같은 INT4 드래프터 다운로드

```sh
hf download Pilcothink/Qwen4-35B-A3B-PaPaSpec-INT4-W4A16 \
  --revision ab588d5488ef90f9d4d418526a06592c83b5f8f7 \
  --local-dir "$HOME/AI/Model/Qwen4-35B-A3B-PaPaSpec-INT4-W4A16"
```

### 3. 장비별 Docker 이미지 다운로드

**DGX Spark**

```sh
docker pull pilcothink/vllm_spark:qwen4-35b-a3b-eboost-verifier
```

**Linux PC**

```sh
docker pull pilcothink/vllm_pc:qwen4-35b-a3b-eboost-drafter
```

**PC를 먼저 실행하고 Spark를 연결한다.** 두 장비에서 `ip -br -4 addr`로 IPv4 주소와 인터페이스 이름을 확인한다. 아래 두 명령의 `SPARK_IP`와 `PC_IP`에는 같은 주소 쌍을 넣고, `NIC`에는 각 장비에서 상대 장비와 통신하는 인터페이스 이름을 넣는다. PC의 `GPU=0`은 첫 번째 GPU 한 장을 사용한다.

<a id="pc"></a>

### 4. Linux PC에서 드래프터 컨테이너 진입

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

### 5. PC 컨테이너 안에서 드래프터 실행

```sh
python3 -B -u /recovery/fused_peer.py
```

`READY`가 뜨면 **이 터미널을 열어 둔 채** Spark로 이동한다. 여기서 `Ctrl+C`를 누르면 드래프터가 중지된다.

### 6. DGX Spark에서 검증기 컨테이너 진입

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

### 7. Spark 컨테이너 안에서 vLLM 실행

권장 기본값은 K4·후보 16개·Loop 1이다. 아래 명령은 실험 조건에 맞춰 프리픽스 캐시를 끈다. 온도는 API 요청에서 지정한다. [조절 가능한 옵션](05-Serving/README.ko.md#launch)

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

### 8. 연결 확인 및 추론 테스트

PC와 Spark의 실행 터미널은 열어 둔다. Spark에서 새 터미널을 열고 API가 준비되면 아래 명령을 실행한다. API 응답과 두 장비의 [RC2 시작 로그](05-Serving/README.ko.md#reproduction)를 확인한다.

```sh
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-NVFP4-Quarter-dome","messages":[{"role":"user","content":"Explain speculative decoding in one sentence."}],"temperature":0,"seed":42,"max_tokens":256}'
```

[서빙 설정과 로그 확인](05-Serving/README.ko.md#launch) · [모델 버전과 GPU 지원 범위](05-Serving/README.ko.md#gpu) · [최종 비교와 실험 기록](04-Benchmarks/README.ko.md)
