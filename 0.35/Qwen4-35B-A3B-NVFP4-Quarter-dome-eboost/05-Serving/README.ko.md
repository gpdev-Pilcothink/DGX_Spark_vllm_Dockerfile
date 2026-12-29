# 05 · 두 장비에서 서빙하고 비교하기

[English](README.md) · **한국어** · [홈](../README.ko.md) · [개요](../01-Overview/README.ko.md) · [구조](../02-Architecture/README.ko.md) · [학습](../03-Training/README.ko.md) · [실험 결과](../04-Benchmarks/README.ko.md) · **상세 서빙**

[PaPaSpec · Parallel-Parallel Speculative Decoding](https://arxiv.org/abs/2611.37439) · [메인 실행 예시](../README.ko.md#setup) · [최종 실측 구성](#reproduction)

<a id="gpu"></a>

## 드래프터 GPU 지원 범위

Spark는 Linux arm64 GB10 한 대, PC는 Linux x86-64 한 대다. PC는 NVIDIA GPU 한 장을 지정한다. 아래는 이미지가 포함하는 커널 대상이다. RC2의 전체 서빙과 벤치마크는 RTX 3090 Ti 한 장에서만 확인했다.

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

### RC2 모델 리비전과 이미지 다이제스트

| 항목 | 고정 식별자 |
|---|---|
| [본모델](https://huggingface.co/Pilcothink/Qwen4-35B-A3B-NVFP4-Quarter-dome/tree/54797739d9ef443cbcf073b5d2f61f0f4b75284c) | `54797739d9ef443cbcf073b5d2f61f0f4b75284c` |
| [INT4 드래프터](https://huggingface.co/Pilcothink/Qwen4-35B-A3B-PaPaSpec-INT4-W4A16/tree/ab588d5488ef90f9d4d418526a06592c83b5f8f7) | `ab588d5488ef90f9d4d418526a06592c83b5f8f7` |
| [Docker Hub · Spark](https://hub.docker.com/r/pilcothink/vllm_spark/tags?name=qwen4-35b-a3b-eboost-verifier) | `sha256:a275337a3f12bee4a9d611dc5f5079de51c292bd0e791290ceddd17631c2b213` |
| [Docker Hub · PC](https://hub.docker.com/r/pilcothink/vllm_pc/tags?name=qwen4-35b-a3b-eboost-drafter) | `sha256:49f5ff5644c6a37cfdc2aef57ca4fba9920b469ef9581caac2c5dea9a305c105` |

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

각 장비에서 `VLLM_IMAGE`를 설정한 뒤 컨테이너에 진입하기 전에 아래 명령을 실행하면 프로토콜을 확인할 수 있다. 양쪽 모두 `12`가 나와야 한다.

```sh
docker image inspect --format '{{index .Config.Labels "io.pilcothink.eboost.protocol"}}' "$VLLM_IMAGE"
```

이전 이미지도 프로토콜 12를 사용했다. RC2 여부는 위의 다이제스트로 확인한다.

<a id="launch"></a>

## Spark에서 조절할 설정

[메인 가이드 4~8단계](../README.ko.md#pc)를 따라 PC 드래프터를 먼저 실행한 뒤 Spark에서 `vllm serve`를 실행한다. 두 장비에 같은 버전의 이미지를 사용한다. 아래 값은 Spark의 6단계 명령에서 설정하며 연결할 때 PC로 전달된다.

| 환경변수 | 기본값 | 코드 허용 범위 | 역할 |
|---|---|---|---|
| `QWEN4_PAPASEC_K` | 4 | 1~7 | 검증할 토큰 수. 서빙 명령이 같은 값을 `num_speculative_tokens`에 전달한다. |
| `QWEN4_PAPASEC_BRANCHES` | 16 | 1~15×K | 동시에 준비할 분기 수. K4의 상한은 60개다. |
| `QWEN4_PAPASEC_LOOPS` | 1 | 1~3 | 병렬 드래프트의 중간층 반복 횟수 |
| `QWEN4_PAPASEC_BONUS` | 1 | 0 또는 1 | 전체 채택 후 보너스 토큰도 시작점 후보로 허용 |
| `QWEN4_PAPASEC_POLICY` | `dynamic` | `dynamic`, `uniform` | 후보를 확률에 따라 배분하거나 균등 배분 |
| `QWEN4_PAPASEC_RECOVERY` | `full` | `full`만 지원 | 미적중 시 확정 문맥의 전체 중간값 사용 |

**검증한 조합은 K4·16분기·Loop 1, 보너스 ON, 동적 배분, NCCL이다.** 표의 범위는 입력 검사 기준이다. GPU 메모리와 CUDA Graph 제약으로 모든 조합의 실행을 보장할 수 없다. K를 바꿀 때는 분기 수 상한도 확인한다. 프리픽스 캐시가 필요하면 7단계의 `--no-enable-prefix-caching`을 `--enable-prefix-caching`으로 바꾼다. 벤치마크에서는 캐시를 껐다.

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

<a id="pc"></a>

## RC2 실행 확인

PC에서는 `python3 -B -u /recovery/fused_peer.py`를 실행한다. Spark의 `vllm serve`에는 `--scheduler-cls ready_scheduler.ReadyScheduler`와 `--worker-cls opt_worker.Optimized`를 함께 지정한다. 이전 가이드에서 사용하던 실험용 폴더를 마운트하면 내장 파일을 가릴 수 있다. 모델과 FlashInfer 캐시만 연결한다.

| 위치 | 로그 | 확인할 내용 |
|---|---|---|
| PC | `READY` | Spark 연결 대기 |
| PC | `PROFILE_READY` | K4, 16분기, Loop 1 |
| 양쪽 | `PP_NCCL_READY` | NCCL 연결 완료 |
| Spark | `EBOOST_HANDOFF` | CPU 대기 개선 기능 초기화 |
| PC | `RECOVERY_TRIAL` | `mode=fused`, `recovery=F64`, `planning=64` |

F64는 미적중 후 첫 위치에서 후보 64개를 다시 평가해 16개로 좁히는 복구 방식이다. 실제 드래프터 정밀도는 INT4 W4A16이다. 계획 후보 64개 중 실제로 준비하는 분기는 기본 16개다. CPU 대기 개선과 F64 복구는 단일 요청의 해당 경로에 적용된다.

메인 가이드는 두 이미지의 기본 진입점에서 사용하는 설정을 직접 지정한다. Spark 실행기가 사용하는 vLLM 인자를 명시했으며 최초 실행 시 FlashInfer 커널 및 그래프 준비에 시간이 걸릴 수 있다. RC2에는 이전 실험의 회차별 시간 기록 기능이 없다.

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

12월 29일 실험에서는 각 구성에서 llama-benchy를 6회, SpeedBench를 1회 실행했다. 기본 조합에서 분기 수와 Loop를 한 번에 하나씩 바꿔 보고 같은 입력과 온도로 비교한다.
