# 01 · Where could the time savings come from?

**English** · [한국어](README.ko.md) · [Home](../README.md) · **Overview** · [Design](../02-Architecture/README.md) · [Training](../03-Training/README.md) · [Results](../04-Benchmarks/README.md) · [Serving](../05-Serving/README.md)

> The cycle times below come from the December 29 experimental build. [Method and results](../04-Benchmarks/README.md#earlier)

In the single-request, temperature-zero llama-benchy runs, stock Quarter-dome spent 2.840 ms between sampling and the next verification. Generating a draft took 2.495 ms and updating draft KV took 0.189 ms. We wanted to hide this work behind verification by moving the next draft to a PC GPU.

| One cycle | Verification through sampling | Remaining time | Total |
|---|---:|---:|---:|
| Stock Quarter-dome DFlash2 · measured | 23.149 ms | 2.840 ms | 25.989 ms |
| Ideal PaPaSpec · hypothetical | 23.149 ms | 0 ms | 23.149 ms |
| Our eBoost implementation · measured | 23.427 ms | 1.768 ms | 25.196 ms |

The ideal row assumes every outcome was predicted, with zero transfer and selection overhead. A second estimate keeps the measured mix of 3,591 hits and 1,520 misses among 5,111 timed intervals. Charging 23.149 ms for a hit and 25.989 ms for a miss gives **23.993 ms**. Both estimates are hypothetical.

## Where time went

A hit took **24.573 ms**. The Spark still had to read the verified result, select the matching branch and register it. A miss took **26.666 ms** because the PC had to draft again with the confirmed context. The mean cycle fell by **0.793 ms**. Verification through sampling grew by 0.279 ms while the remaining time fell by 1.071 ms, subject to rounding.

All 5,158 proposal packets arrived on time. The verifier could reuse 3,629. The final proposal of a request may have no subsequent verification, which explains the smaller timing sample. Acceptance of the proposed tokens is measured separately.

## Failed starts

In an early three-prompt C11000 BF16 experiment, overlapping the two workloads on one Spark reduced decode throughput from 98.50 to 86.75 tok/s. Moving drafting to a PC yielded 113.13 tok/s. We suspected resource contention but did not isolate the bottleneck. Two longer single-GPU parallel runs stalled waiting on CUDA events and produced no usable throughput results.

The earlier 128-prompt result of 107.36 → 126.39 tok/s used sequential C11000 BF16 as its starting point. The December 29 comparison with the original Quarter-dome drafter, using the same HTTP workload and the final eBoost implementation, yielded **129.26 → 132.06 tok/s**. [Full results](../04-Benchmarks/README.md)
