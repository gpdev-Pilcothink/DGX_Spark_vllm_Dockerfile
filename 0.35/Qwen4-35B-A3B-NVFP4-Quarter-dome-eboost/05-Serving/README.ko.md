# 05 · 두 장비에서 서빙하고 비교하기

[English](README.md) · **한국어** · [홈](../README.ko.md) · [개요](../01-Overview/README.ko.md) · [구조](../02-Architecture/README.ko.md) · [학습](../03-Training/README.ko.md) · [실험 결과](../04-Benchmarks/README.ko.md) · **상세 서빙**

[PaPaSpec · Parallel-Parallel Speculative Decoding](https://arxiv.org/abs/2611.37439) · [메인 실행 예시](../README.ko.md#setup) · [최종 실측 구성](#reproduction)

<a id="gpu"></a>

## 드래프터 GPU 지원 범위

Spark는 Linux arm64 GB10 한 대, PC는 Linux x86-64 한 대다. PC는 NVIDIA GPU 한 장을 지정한다. 아래는 이미지가 포함하는 커널 대상이다. 실험용 복구 모듈까지 포함한 전체 실행은 RTX 3090 Ti에서만 확인했다.

| 아키텍처 | SM | 확인 범위 |
|---|---|---|
| Ampere | 80 | 오프라인 커널 검사 |
| Ampere | 86 | **RTX 3090 Ti 한 장에서 실측** |
| Ada Lovelace | 89 | 오프라인 커널 검사 |
| Hopper | 90 | 오프라인 커널 검사 |
| Blackwell | 100, 120 | 오프라인 커널 검사 |

Docker와 NVIDIA GPU 컨테이너 지원이 양쪽에 필요하다. 신뢰하는 사설망에서만 사용한다. Spark API 8000, PC 제어 포트 29578 및 NCCL 피어 연결을 공용 인터넷에 노출하지 않는다. 입력 임베딩, 토큰 및 중간값이 두 장비 사이에서 암호화 없이 전송된다.

<a id="files"></a>

<a id="models"></a>

## 공개 모델과 이미지 받기

| 공개 파일 | DGX Spark | Linux PC |
|---|:---:|:---:|
| [Hugging Face · Quarter-dome NVFP4 본모델](https://huggingface.co/Pilcothink/Qwen4-35B-A3B-NVFP4-Quarter-dome) | ✓ | — |
| [Hugging Face · PaPaSpec C11000 INT4 드래프터](https://huggingface.co/Pilcothink/Qwen4-35B-A3B-PaPaSpec-INT4-W4A16) | ✓ | ✓ |
| [Docker Hub · pilcothink/vllm_spark:qwen4-35b-a3b-eboost-verifier](https://hub.docker.com/r/pilcothink/vllm_spark/tags?name=qwen4-35b-a3b-eboost-verifier) | Linux arm64 | — |
| [Docker Hub · pilcothink/vllm_pc:qwen4-35b-a3b-eboost-drafter](https://hub.docker.com/r/pilcothink/vllm_pc/tags?name=qwen4-35b-a3b-eboost-drafter) | — | Linux amd64 |

본모델은 Spark에만 둔다. 두 장비에서 동일한 INT4 폴더의 `config.json`, `quantization.json`, `model.safetensors`를 읽는다. 드래프트 전용 출력 헤드를 포함하고 입력 임베딩은 연결할 때 Spark에서 한 번 전송하므로 BF16 체크포인트는 필요 없다.

드래프터는 [incoai DFlash2](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2)를 PaPaSpec용으로 추가 학습한 C11000의 GPTQ INT4 W4A16 버전이다. 원래 Quarter-dome NVFP4 DFlash2는 순정 비교용이다.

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

<a id="images"></a>

### 게시된 리비전과 다이제스트

| 항목 | 고정 식별자 |
|---|---|
| [본모델](https://huggingface.co/Pilcothink/Qwen4-35B-A3B-NVFP4-Quarter-dome/tree/54797739d9ef443cbcf073b5d2f61f0f4b75284c) | `54797739d9ef443cbcf073b5d2f61f0f4b75284c` |
| [INT4 드래프터](https://huggingface.co/Pilcothink/Qwen4-35B-A3B-PaPaSpec-INT4-W4A16/tree/ab588d5488ef90f9d4d418526a06592c83b5f8f7) | `ab588d5488ef90f9d4d418526a06592c83b5f8f7` |
| [Docker Hub · Spark](https://hub.docker.com/r/pilcothink/vllm_spark/tags?name=qwen4-35b-a3b-eboost-verifier) | `sha256:c3b569cab2ed8562e61b50b1fa07360eb4804677e94dd0350fb0af3abd5b5216` |
| [Docker Hub · PC](https://hub.docker.com/r/pilcothink/vllm_pc/tags?name=qwen4-35b-a3b-eboost-drafter) | `sha256:5bd7a26723d99419cc2d56134219780063b4e29b3f3c2ebd4629238254a422ff` |

다운로드한 INT4 파일은 두 장비에서 같은 SHA-256이 나와야 한다. 각 장비에서 자신의 이미지에 해당하는 저장소 다이제스트를 위 표와 대조한다.

```sh
cd "$HOME/AI/Model/Qwen4-35B-A3B-PaPaSpec-INT4-W4A16" && \
  echo "7402cf5d467ed2eb06b283839a20bf8971fb45afdf62a841ea00d7967450217b  model.safetensors" | sha256sum -c -
```

Spark에서 실행한다.

```sh
docker image inspect --format '{{json .RepoDigests}}' pilcothink/vllm_spark:qwen4-35b-a3b-eboost-verifier
```

PC에서 실행한다.

```sh
docker image inspect --format '{{json .RepoDigests}}' pilcothink/vllm_pc:qwen4-35b-a3b-eboost-drafter
```

#### 선택 사항 · 파일과 이미지 확인

실행 중 오류가 나면 각 장비의 호스트에서 모델 파일을 확인한다. 아래 명령은 누락되거나 비어 있는 파일만 표시한다. `quantization.json`은 INT4 드래프터에 포함된 양자화 정보다. Spark 컨테이너에서 `QWEN4_PAPASEC_CHECKPOINT`가 이 파일을 가리킨다.

두 장비에서 실행한다.

```sh
DRAFT="$HOME/AI/Model/Qwen4-35B-A3B-PaPaSpec-INT4-W4A16"
for file in config.json quantization.json model.safetensors; do
  test -s "$DRAFT/$file" || echo "Missing or empty: $DRAFT/$file"
done
```

Spark에서만 실행한다.

```sh
INDEX="$HOME/AI/Model/Qwen4-35B-A3B-NVFP4-Quarter-dome/model.safetensors.index.json"
test -s "$INDEX" || echo "Missing or empty: $INDEX"
```

컨테이너 진입에 사용한 호스트 셸에서 아래 명령으로 이미지의 통신 프로토콜을 확인한다. 양쪽 모두 `12`가 나와야 한다.

```sh
docker image inspect --format '{{index .Config.Labels "io.pilcothink.eboost.protocol"}}' "$VLLM_IMAGE"
```

<a id="launch"></a>

## 공개 이미지에서 직접 서빙

[메인 가이드 4~8단계](../README.ko.md#pc)에서 PC 워커를 먼저 시작하고 Spark에서 `vllm serve`를 실행한다. 양쪽 이미지의 통신 프로토콜은 12다.

| Spark 설정 | 예시 | 용도 |
|---|---|---|
| `QWEN4_PAPASEC_K` | 4 | 검증할 초안 길이. 같은 값을 `num_speculative_tokens`에 전달한다. |
| `QWEN4_PAPASEC_BRANCHES` | 16 | 검증 도중 준비할 후보 수 |
| `QWEN4_PAPASEC_LOOPS` | 1 | 중간층 반복 횟수 |
| `QWEN4_PAPASEC_BONUS` | 1 | 전체 채택 뒤 보너스 토큰 후보 허용 |
| `QWEN4_PAPASEC_POLICY` | `dynamic` | 후보를 확률에 따라 배분 |
| `QWEN4_PAPASEC_RECOVERY` | `full` | 미적중 시 전체 중간값으로 복구 |

이미지 기본값은 K5·후보 20개·Loop 3이다. 예시의 세 값은 Spark의 컨테이너 진입 명령에서 변경한다. PC는 연결할 때 Spark에서 설정을 받는다. 기본 예시는 `ready_scheduler.ReadyScheduler`와 `ready_worker.ReadyWorker`를 사용하고 프리픽스 캐시를 켠다.

<a id="verify"></a>

## Spark의 별도 셸에서 온도 0 요청

```sh
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen4-35B-A3B-NVFP4-Quarter-dome","messages":[{"role":"user","content":"Explain speculative decoding in one sentence."}],"temperature":0,"seed":42,"max_tokens":256}'
```

실행한 터미널에 로그가 바로 표시된다. 다른 터미널에서 최근 로그를 확인하려면 Spark와 PC에서 각각 다음 명령을 실행한다.

```sh
docker logs --tail 80 eboost-verifier
```

```sh
docker logs --tail 80 eboost-drafter
```

<a id="reproduction"></a>

## 최종 실측에 사용한 추가 파일

**아래 명령은 실험용 추가 파일 보유자용이다.** 공개 이미지와 모델은 내려받을 수 있다. 이 문서에는 CPU 대기 개선과 F64 복구를 위한 별도 파일이 포함되어 있지 않다. 실험을 재현할 때는 위의 기본 실행 대신 두 장비에서 다음 순서로 실행한다.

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

`notify_pair.so`는 Spark용 Linux arm64 콜백 라이브러리다. 배포 시 동일한 `notify_pair.c`에서 빌드한 파일을 사용한다. PC의 `decode_experiments.py`는 이미지 안의 네 모듈을 해시로 확인한다. 이미지와 추가 파일을 다른 버전과 섞지 않는다.

**PC를 먼저 실행하고 Spark를 연결한다.** 두 장비에서 `ip -br -4 addr`로 IPv4 주소와 인터페이스 이름을 확인한다. 아래 두 명령의 `SPARK_IP`와 `PC_IP`에는 같은 주소 쌍을 넣고, `NIC`에는 각 장비에서 상대 장비와 통신하는 인터페이스 이름을 넣는다. PC의 `GPU=0`은 첫 번째 GPU 한 장을 사용한다.

<a id="pc"></a>

앞의 1~3단계를 마친 뒤 아래 4~8단계를 실행한다.

### 4. Linux PC에서 드래프터 컨테이너 진입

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

### 7. Spark 컨테이너 안에서 vLLM 실행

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

Spark의 별도 터미널에서 [상태 확인과 온도 0 요청](#verify)을 실행한다.

Spark 명령은 `opt_worker.Optimized`를 사용하고 프리픽스 캐시를 끈다. PC에서 요청 처리 후 `RECOVERY_TRIAL`의 `mode=fused`, `recovery=F64`, `planning=64`를 확인한다. 실측은 미리 준비한 FlashInfer 캐시를 사용했고 XQA가 선택됐다. 검증기와 드래프터의 그래프는 각각 13개였다.

<a id="tuning"></a>

## 비교할 때 고정할 것

순정 대조군은 동일한 Spark에서 [Quarter-dome 모델](https://huggingface.co/Pilcothink/Qwen4-35B-A3B-NVFP4-Quarter-dome)과 [원래 DFlash2](https://huggingface.co/Pilcothink/Qwen4-35B-A3B-DFlash2-NVFP4-Quarter-dome)를 사용했다. HC Split 이미지 ID는 `48c9f1ea48f0`으로, `QWEN4_B12X_QSA=1`과 `B12X_W4A16_A4_PREFILL_FUSED_SUM=1`을 적용했다. 양쪽 모두 B12X Linear와 MoE, NVFP4 KV 30,000,000,000바이트, FP8 인덱서, 상주 N-gram, 최대 문맥 1,048,576, 최대 요청 25, 배치 4,096, `FULL_DECODE_ONLY`, 프리픽스 캐시 OFF다.

순정과 eBoost를 한 구성씩 비교한다. eBoost는 PC와 Spark 양쪽을 켜 둔다. 아래 클라이언트 명령의 `<SPARK_IPV4>`를 Spark 주소로 바꾼다.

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

실측에서는 llama-benchy 호출 전에 NumPy 입력 시드도 42로 지정했고, SpeedBench v1.0.1은 `--seed`가 입력에만 적용돼 생성 JSON에 `seed=42`를 별도로 넣었다. 위 CLI만으로 요청 해시까지 동일하다고 보장할 수 없다. 사설 개발 데이터 128문항은 이 문서에 포함하지 않는다.

이번 표를 재현할 때는 4/16/1을 유지한다. 다른 실험에서는 K를 유지한 채 후보 수를 먼저 바꾸고, 이후 Loop만 바꿔 본다. 검증 횟수와 적중·미적중 회차 시간을 함께 기록한다. 실험용 추가 모듈에서 다른 조합의 정상 동작이나 속도 향상은 검증하지 않았다.
