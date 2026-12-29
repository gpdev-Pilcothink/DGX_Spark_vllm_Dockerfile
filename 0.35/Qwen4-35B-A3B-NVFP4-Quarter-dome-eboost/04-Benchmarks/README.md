# 04 · RC2 benchmarks and earlier experiments

**English** · [한국어](README.ko.md) · [Home](../README.md) · [Overview](../01-Overview/README.md) · [Design](../02-Architecture/README.md) · [Training](../03-Training/README.md) · **Results** · [Serving](../05-Serving/README.md)

<a id="rc2"></a>

## RC2 public images · 29 December 2026

We connected one DGX Spark to one RTX 3090 Ti over 2.5GbE. RC2 includes CPU handoff and F64 recovery, with per-cycle timing probes removed. We used K4, 16 branches, one loop, dynamic allocation, bonus enabled, a planning budget of 64, temperature 0, concurrency 1, seed 42 and prefix caching off.

We reran only RC2. Stock and earlier eBoost results came from six llama-benchy runs and one SpeedBench run per configuration. The sessions and repetition counts differ, so this comparison cannot isolate the effect of removing timing probes.

### Three complete runs

| Run | llama-benchy prefill | llama-benchy decode | SpeedBench estimated decode | SpeedBench throughput | First token (ms) | Completion (ms) |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 3,099.41 | 108.49 | 123.51 | 87.36 | 641.69 | 2,586.51 |
| 2 | 3,407.51 | 103.85 | 117.91 | 84.77 | 626.64 | 2,663.40 |
| 3 | 3,742.68 | 104.33 | 117.78 | 86.36 | 636.03 | 2,699.06 |

Throughput is in tok/s. Latencies come from SpeedBench. Mean completion time rose from 2,302.69 ms on stock to 2,649.66 ms on RC2.

### llama-benchy by depth

Three CLI runs with three timed samples per depth per run. We excluded one warmup per depth in each run and pooled the mean t/s column and population standard deviations. All 36 request bodies, including warmups, matched the earlier run.

| Test (tok/s) | RC2 n | RC2 mean ± SD | Stock record | Earlier build | vs. stock |
|---|---:|---:|---:|---:|---:|
| pp2048 @ d0 | 9 | 2,809.98 ± 736.00 | 5,774.21 | 3,130.97 | -51.34% |
| tg256 @ d0 | 9 | 106.87 ± 4.83 | 103.41 | 105.88 | +3.35% |
| pp2048 @ d1024 | 9 | 3,503.49 ± 808.80 | 6,095.74 | 3,705.25 | -42.53% |
| tg256 @ d1024 | 9 | 107.46 ± 6.31 | 105.31 | 112.07 | +2.04% |
| pp2048 @ d2048 | 9 | 3,936.12 ± 795.88 | 6,344.61 | 4,142.05 | -37.96% |
| tg256 @ d2048 | 9 | 102.34 ± 5.58 | 100.50 | 102.87 | +1.83% |
| pp2048 | 27 | 3,416.53 ± 908.24 | 6,071.52 | 3,659.42 | -43.73% |
| tg256 | 27 | 105.56 ± 6.06 | 103.07 | 106.94 | +2.41% |

### SpeedBench 1.0.1 Standard

Each run covered eight workloads with three requests each, 2,048 input tokens and up to 256 output tokens. We excluded warmup and calibration and kept early completions. All 72 measured request hashes matched the earlier sets. SD is the sample standard deviation. Both tools recorded zero prefix cache hits. These are repetitions of the same prompts.

| Metric | RC2 n | RC2 mean ± SD | Stock record | Earlier build | vs. stock |
|---|---:|---:|---:|---:|---:|
| Estimated decode tok/s | 72 | 119.73 ± 24.09 | 122.15 | 128.16 | -1.98% |
| Estimated prefill tok/s | 72 | 3,942.43 ± 977.97 | 7,753.27 | 3,307.87 | -49.15% |
| Time to first token (ms) | 72 | 634.79 ± 167.28 | 349.22 | 736.57 | +81.77% |
| Completion (ms) | 72 | 2,649.66 ± 764.40 | 2,302.69 | 2,624.52 | +15.07% |
| Output tokens | 72 | 228.61 ± 54.55 | 227.08 | 229.25 | +0.67% |

Total output tokens divided by total measured time yielded 98.52 tok/s on stock, 87.27 on the earlier build and **86.15 on RC2**. We did not repeat the separate HTTP or T=1 tests on RC2.

<a id="earlier"></a>

## Earlier build with per-cycle timing probes

The following results predate RC2. We mounted extra modules on both hosts during those experiments. RC2 packages the optimizations in the images. The per-cycle measurements below belong to the earlier build.

**Decoding sped up at T=0. At T=1, eBoost failed to outperform stock DFlash2.** Even at T=0, slower prefill and a longer wait for the first token outweighed the decode gains in the measured end-to-end requests.

29 December 2026 · One active request · Temperature 0 · Prefix caching off. Both arms used the same Spark, target, B12X HC Split + Fused Sum and K4. eBoost used one RTX 3090 Ti, C11000 INT4, 16 dynamic branches and one loop. The last row is an earlier temperature-one test.

| Method | Stock tok/s | PaPaSpec tok/s | Change |
| --- | --- | --- | --- |
| llama-benchy · tg256 | 103.07 | 106.94 | +3.75% |
| HTTP · 128 prompts | 129.26 | 132.06 | +2.16% |
| SpeedBench · estimated decode | 122.15 | 128.16 | +4.92% |
| llama-benchy · temperature 1.0 | 99.62 | 95.70 | -3.94% |

These are decode rates. Including prefill, HTTP throughput fell from **117.69 to 113.58 tok/s** and SpeedBench from **98.52 to 87.27 tok/s**. Each row uses a different workload or measurement boundary.

<a id="acceptance"></a>

## Two priorities from the llama-benchy runs

| Temperature | Draft token acceptance, stock → eBoost | Verifications | Mean cycle | Decode change |
|---|---:|---:|---:|---:|
| T=0 | 41.60% → 41.97% | 5,190 → 5,165 | 25.989 → 25.196 ms | +3.75% |
| T=1 | 40.85% → 37.18% | 5,281 → 5,599 | 26.553 → 26.135 ms | −3.94% |

- **Reduce prefill and initial context transfer time.** At T=0, llama-benchy prefill throughput dropped 39.73%. SpeedBench measured an extra 387 ms to first token and 322 ms to completion on average. We did not isolate the contribution of transfer time.
- **Restore draft token acceptance.** At T=1, 318 additional verification passes outweighed a 0.418 ms saving per cycle. In the T=0 llama-benchy run, acceptance was close to stock and eBoost needed 25 fewer verifications. The T=0 HTTP run still showed a 1.86 percentage point deficit.

Reuse measures how often the verifier can use a predicted starting point. Acceptance measures how many proposed tokens pass the following verification. At T=1, acceptance reached 41.67% on reused drafts and 29.31% following recovery. The two groups contain different contexts, so the gap cannot identify a training or recovery-code defect on its own.

Compare within each row. The older T=1 study counted observed GPU passes. The T=0 analysis separated extra passes after the output cap. Subtracting counts across dates would not isolate a temperature effect.

<a id="results"></a>

## llama-benchy

Version `0.4.1.dev1+ge9be34457`. Input and generation seed 42, exact-tg 256. Six CLI runs × three depths × three measured requests give 54 samples per arm, reusing nine distinct prompts. The ± values combine the population standard deviations and means in the CLI t/s column. The model alias did not resolve to a tokenizer, so both arms used the same GPT-2 approximation. Each run consumed 31,579 actual prompt tokens including probes.

| tg256 depth | n per arm | Stock tok/s | PaPaSpec tok/s | Change |
| --- | --- | --- | --- | --- |
| 0 | 18 | 103.41 ± 9.62 | 105.88 ± 7.82 | +2.39% |
| 1024 | 18 | 105.31 ± 9.97 | 112.07 ± 11.03 | +6.42% |
| 2048 | 18 | 100.50 ± 9.24 | 102.87 ± 8.79 | +2.36% |
| Overall | 54 | 103.07 ± 9.81 | 106.94 ± 10.07 | +3.75% |

| pp2048 depth | n per arm | Stock tok/s | PaPaSpec tok/s | Change |
| --- | --- | --- | --- | --- |
| 0 | 18 | 5,774.21 ± 449.59 | 3,130.97 ± 834.42 | -45.78% |
| 1024 | 18 | 6,095.74 ± 208.37 | 3,705.25 ± 816.82 | -39.22% |
| 2048 | 18 | 6,344.61 ± 109.84 | 4,142.05 ± 825.73 | -34.72% |
| Overall | 54 | 6,071.52 ± 374.69 | 3,659.42 ± 923.68 | -39.73% |

| Run | Stock tg256 | PaPaSpec tg256 |
| --- | --- | --- |
| 1 | 103.29 | 113.74 |
| 2 | 104.78 | 107.06 |
| 3 | 103.74 | 108.05 |
| 4 | 103.24 | 102.55 |
| 5 | 99.60 | 106.28 |
| 6 | 103.77 | 103.97 |

All 72 generation request bodies per arm matched the earlier run after removing only temperature. The runs took place on different days and the continuations could differ. The reversal cannot be attributed solely to temperature.

| Metric | Stock | PaPaSpec |
| --- | --- | --- |
| Verifications | 5,190 | 5,165 |
| Accepted draft tokens | 8,637 | 8,672 |
| Mean accepted draft length | 1.664 | 1.679 |
| K4 acceptance | 41.60% | 41.97% |
| 1 or more accepted | 68.90% | 69.41% |
| 2 or more accepted | 46.30% | 46.91% |
| 3 or more accepted | 30.08% | 30.47% |
| 4 or more accepted | 21.14% | 21.10% |
| Target forward | 21.909 ms | 22.202 ms |
| Sampling | 1.239 ms | 1.225 ms |
| Verification through sampling | 23.149 ms | 23.427 ms |
| Sampling to next verification | 2.840 ms | 1.768 ms |
| Mean cycle | 25.989 ms | 25.196 ms |

| Draft source | Following verifications | Accepted tokens | First accepted | K4 acceptance | Preparing cycle |
| --- | --- | --- | --- | --- | --- |
| Initial | 54 | 118 | 100.00% | 54.63% | — |
| Reused | 3591 | 6464 | 73.27% | 45.00% | 24.573 ms |
| Recovered | 1520 | 2090 | 59.21% | 34.38% | 26.666 ms |

All 5,158 proposal packets arrived in time and 3,629 (70.36%) were reused. Across server-side verification intervals, fewer passes saved 0.650 s and shorter cycles saved 4.052 s. A hit and a miss select different contexts, so these rates do not isolate the recovery code.

## HTTP · 128

Four groups of 32 prompts, seed 41, 128 output tokens with EOS ignored. Three warmups per group were excluded. All 140 request bodies including warmups matched. Divide 16,256 output tokens after removing each first token by aggregate vLLM decode time.

| Block | Prompts | Stock tok/s | PaPaSpec tok/s | Change |
| --- | --- | --- | --- | --- |
| 1 | 32 | 128.94 | 133.42 | +3.47% |
| 2 | 32 | 128.96 | 129.96 | +0.78% |
| 3 | 32 | 127.86 | 130.32 | +1.92% |
| 4 | 32 | 131.34 | 134.65 | +2.52% |
| Overall | 128 | 129.26 | 132.06 | +2.16% |

| Metric | Stock | PaPaSpec |
| --- | --- | --- |
| Verifications | 4,893 | 5,006 |
| Accepted draft tokens | 11,528 | 11,422 |
| Mean accepted draft length | 2.356 | 2.282 |
| K4 acceptance | 58.90% | 57.04% |
| 1 or more accepted | 81.20% | 80.48% |
| 2 or more accepted | 63.60% | 62.47% |
| 3 or more accepted | 50.56% | 48.10% |
| 4 or more accepted | 40.24% | 37.12% |
| Target forward | 21.722 ms | 21.992 ms |
| Sampling | 1.218 ms | 1.214 ms |
| Verification through sampling | 22.941 ms | 23.207 ms |
| Sampling to next verification | 2.801 ms | 1.425 ms |
| Mean cycle | 25.741 ms | 24.632 ms |

| Draft source | Following verifications | Accepted tokens | First accepted | K4 acceptance | Preparing cycle |
| --- | --- | --- | --- | --- | --- |
| Initial | 128 | 381 | 95.31% | 74.41% | — |
| Reused | 4187 | 9795 | 81.59% | 58.48% | 24.312 ms |
| Recovered | 691 | 1246 | 71.06% | 45.08% | 26.571 ms |

4,297 of 5,001 proposals were reused (85.92%). None arrived late. The 113 extra verifications cost 2.909 s and shorter cycles saved 5.410 s. eBoost decoded faster on 72/128 prompts. The complete sequence of 128 output IDs matched on **1/128 prompts**. A single different token changes the digest. We did not measure answer quality or token-by-token agreement.

## SpeedBench 1.0.1 · Standard

Three prompts per workload, 2,048 input tokens, maximum 256 output tokens, seed 42. All 24 measured bodies matched. Three calibration calls and one load warmup per workload were excluded. Decode rates are tool estimates using o200k_base, with sample standard deviations.

| Workload | n per arm | Stock tok/s | PaPaSpec tok/s | Change | Mean output tokens, stock / PaPaSpec |
| --- | --- | --- | --- | --- | --- |
| Prose | 3 | 116.24 ± 8.00 | 117.66 ± 11.60 | +1.22% | 256.0 / 256.0 |
| Code | 3 | 130.84 ± 11.87 | 144.98 ± 16.41 | +10.81% | 172.7 / 176.7 |
| JSON | 3 | 126.29 ± 23.19 | 127.87 ± 9.76 | +1.25% | 256.0 / 256.0 |
| Random | 3 | 83.32 ± 10.78 | 85.25 ± 3.07 | +2.32% | 256.0 / 256.0 |
| Literature | 3 | 105.15 ± 6.45 | 102.53 ± 14.99 | -2.50% | 256.0 / 256.0 |
| Pattern | 3 | 131.62 ± 15.32 | 136.77 ± 18.15 | +3.91% | 133.3 / 156.0 |
| Math | 3 | 131.41 ± 13.63 | 157.06 ± 11.32 | +19.52% | 256.0 / 256.0 |
| Reasoning | 3 | 152.36 ± 9.80 | 153.15 ± 20.39 | +0.52% | 230.7 / 221.3 |
| Overall | 24 | 122.15 ± 22.72 | 128.16 ± 26.77 | +4.92% | 227.1 / 229.2 |

| Metric | Stock | PaPaSpec | Change |
| --- | --- | --- | --- |
| Estimated prefill tok/s | 7753.27 ± 242.11 | 3307.87 ± 961.65 | -57.34% |
| TTFT ms | 349.22 ± 8.35 | 736.57 ± 159.56 | +110.92% |
| End to end ms | 2302.69 ± 697.37 | 2624.52 ± 669.14 | +13.98% |
| End-to-end output tok/s | 98.52 | 87.27 | -11.42% |

| System | GPU passes | Acceptance | Mean cycle | Reuse |
| --- | --- | --- | --- | --- |
| Stock | 1,797 | 51.50% | 26.298 ms | — |
| PaPaSpec | 1,820 | 51.36% | 25.240 ms | 76.33% |

Both arms reached the output cap on 18/24 samples. Stock generated 5,450 tokens and eBoost 5,502. Both scored 0/3 on JSON and schema checks and 3/3 on patterns. We did not run a separate quality suite. Observed GPU passes can include trailing work and outputs vary in length.

## Accounting and limitations

| GPU passes past length limit | Stock | PaPaSpec |
| --- | --- | --- |
| llama-benchy measured | 35 | 34 |
| HTTP measured | 93 | 83 |

For fixed-length llama-benchy and HTTP requests, GPU passes after the length limit were accounted for separately. Every measured request was retained. We measured stock first for these tests and eBoost first in SpeedBench. This study covers single requests and outputs up to 256 tokens.

<a id="paper"></a>

## Comparison with the paper

[PaPaSpec Table 7](https://arxiv.org/html/2611.37439v1#A1.SS2) reports vLLM Qwen3-8B mean lengths including the extra target token of 6.25 for DFlash, 6.78 for D-PACE and 6.94 for PaPaSpec. With our K4 setup these values were 2.664 and 2.679 on llama-benchy. The paper used H100s, other models and longer blocks. Its gain is not a like-for-like comparison.

## December 25 development results

These earlier experiments used **four branches**, earlier images and a custom HTTP client. The 17.73% compares split INT4 with sequential C11000 BF16. The original Quarter-dome drafter was absent from that experiment.

| Drafter / transport | Decode tok/s | Whole request tok/s | Verifications | Accepted / 4 | Acceptance | Reuse | ms / verification |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Spark · sequential BF16 | 107.36 | 92.86 | 4,926 | 2.337 | 58.42% | — | 30.74 |
| BF16 · TCP | 123.59 | 99.11 | 4,984 | 2.300 | 57.50% | 66.20% | 26.39 |
| INT4 · TCP | 126.28 | 102.55 | 4,945 | 2.326 | 58.14% | 65.87% | 26.03 |
| BF16 · NCCL | 125.01 | 101.76 | 4,959 | 2.314 | 57.84% | 66.89% | 26.22 |
| INT4 · NCCL | 126.39 | 101.78 | 4,988 | 2.296 | 57.40% | 65.83% | 25.79 |


<a id="latency"></a>

## Network latency and prefill cost

| PC drafter | Draft GPU | Recovery GPU | Wait on hit | Wait on miss | On time / attempts |
| --- | ---: | ---: | ---: | ---: | ---: |
| BF16 · TCP | 4.270 | 3.265 | 0.151 | 4.860 | 4,967 / 5,015 |
| INT4 · TCP | 3.476 | 2.234 | 0.150 | 3.647 | 5,001 / 5,001 |
| BF16 · NCCL | 3.647 | 2.977 | 0.143 | 4.290 | 5,001 / 5,001 |
| INT4 · NCCL | 2.809 | 1.927 | 0.143 | 3.039 | 5,031 / 5,031 |

Mean milliseconds. Draft GPU time sums the compute segments, excluding gaps between layers. The post-verification wait includes selection and, on a miss, recovery and the return transfer. The final INT4 + NCCL run received candidates an average of **1.825 ms before** the host read the decision. Compute and communication overlap, so these columns cannot be added together.

A separate synthetic GPU round-trip test sent five 20 KiB tensors and received a 2,656-byte body. Across 1,000 measured rounds per transport, TCP latency was 1.072 ms median and 2.004 ms p95. NCCL was 0.701 ms median and 0.944 ms p95. In a controlled TCP replay, staging KV reduced the median wait after a miss from 3.46 to 3.34 ms for INT4 and from 4.36 to 4.17 ms for BF16. Candidate IDs and scores matched byte for byte.

**The LAN still matters at startup.** At 2,048 positions the initial transfer can reach 40 MiB. From a prepared CPU buffer on the Spark to the PC’s first INT4 draft, the median was 154.42 ms, including projection and drafting. On the 23 prompts with 512–1,545 input tokens, decode improved from 99.96 to 114.26 tok/s, but whole-request throughput moved only from 83.91 to 84.82 tok/s.

[INT4 calibration and reconstruction checks](../03-Training/README.md#quantization)

<a id="multi"></a>

## Multi-architecture PC image retest

We paired the new PC image with the same Spark verifier and repeated the 128 prompts once per precision. These 256 requests are separate from the earlier 640.

| PC drafter | Decode tok/s | Whole request tok/s | Verifications | Token acceptance | Candidate reuse |
|---|---:|---:|---:|---:|---:|
| BF16 · NCCL | 124.06 | 100.92 | 4,969 | 57.71% | 3,334 / 5,014 (66.49%) |
| INT4 · NCCL | 127.38 | 103.11 | 4,901 | 58.85% | 3,254 / 4,963 (65.57%) |

In this earlier retest, INT4 draft-token acceptance was 1.13 percentage points higher than BF16 using unrounded values. This metric measures token acceptance, not final answer accuracy.

<a id="history"></a>

## Early and late checkpoints, failed optimizations and corrections

The earliest single-candidate prototype reused 1 of 31 proposals. In a separate K3 audit, four candidate keys matched 268 of 781 recorded outcomes (34.31%). That audit measured potential coverage without a deadline. The K4 table below reports actual reuse.

C223 and C276 came from separate pilot runs. C11000 came from the larger training run. Read the rows as a development record. The workloads, capture points, kernels and serving paths changed between experiments.

| Training step | Serving run | Hits / attempts | Reuse | Decode tok/s |
| --- | --- | ---: | ---: | ---: |
| 223 | Next Mix, BF16, one Spark, Marlin | 221 / 407 | 54.30% | 78.14 |
| 223 | NVFP4 W4A4, 65,536 rows, 4 candidates | 183 / 511 | 35.81% | 74.88 |
| 223 | NVFP4 W4A4, 248,320 rows, 4 candidates | 235 / 396 | 59.34% | 95.56 |
| 223 | NVFP4 W4A4, 65,536 rows, 3 candidates | 184 / 465 | 39.57% | 82.74 |
| 223 | NVFP4 W4A4, 248,320 rows, 3 candidates | 197 / 417 | 47.24% | 90.00 |
| 276 | Earlier BF16 pilot, before input fix | 125 / 382 | 32.72% | 51.06 |
| 276 | Matching hidden states, partial recovery | 110 / 305 | 36.07% | 65.23 |
| 276 | Matching hidden states, full recovery | 96 / 290 | 33.10% | 68.38 |
| 276 | Separate graph trial, initial control | 140 / 450 | 31.11% | 64.22 |
| 276 | Full recovery, graphs, no bonus | 160 / 451 | 35.48% | 65.96 |
| 276 | Graphs and bonus, Loop 1 | 208 / 405 | 51.36% | 74.24 |
| 276 | Graphs and bonus, Loop 2 | 213 / 439 | 48.52% | 64.98 |
| 276 | Graphs and bonus, Loop 3 | 217 / 453 | 47.90% | 60.08 |
| 11,000 | First single-Spark BF16 run | 198 / 404 | 49.01% | 81.29 |
| 11,000 | Single-Spark BF16, three repeated prompts | 1,285 / 2,308 | 55.68% | 86.75 |
| 11,000 | Split BF16, same repeated prompts | 1,270 / 2,294 | 55.36% | 113.13 |
| 11,000 | Split BF16, 128 prompts, NCCL | 3,345 / 5,001 | 66.89% | 125.01 |
| 11,000 | Split INT4, 128 prompts, NCCL | 3,312 / 5,031 | 65.83% | 126.39 |
| 11,250 | Validation only, no serving run | — | — | — |

- **Hidden-state mismatch.** One early model learned from post-MLP stream averages while serving supplied attention inputs. Restoring the matching representation took that C276 run from 51.06 to 65.23 tok/s. Using full inputs when recovering a missed candidate reached 68.38 tok/s. Later Next Mix training and serving both used the new capture points.
- **Bonus and loops.** On C276, graph replay alone reached 65.96 tok/s. Adding bonus candidates reached 74.24 tok/s. Two and three loops fell to 64.98 and 60.08 tok/s on one Spark. We used one loop in the split benchmark.
- **Vocabulary.** The reduced-vocabulary C223 experiment lost too much reuse. We went back to the original full vocabulary for quantization.
- **Transport and correctness.** We matched NCCL versions, fixed TCP ordering so the verdict could not overtake the last tensor, and rejected an attention-buffer shortcut that changed short-input scores. In the first 32-prompt check, 30 prompts had earlier prefill chunks projected by the Spark. We corrected that path and reran the comparison.
- **Training alone did not explain reuse.** The same C11000 produced 49.01%, 55.68% and 66.89% in different BF16 runs. We did not measure live reuse for C11250.

**English** · [한국어](README.ko.md) · [Home](../README.md) · [Overview](../01-Overview/README.md) · [Design](../02-Architecture/README.md) · [Training](../03-Training/README.md) · **Results** · [Serving](../05-Serving/README.md)
