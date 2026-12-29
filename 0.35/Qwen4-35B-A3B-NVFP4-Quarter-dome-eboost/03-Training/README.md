# eBoost · 03 · Training

**English** · [한국어](README.ko.md) · [Home](../README.md) · [Overview](../01-Overview/README.md) · [Design](../02-Architecture/README.md) · **Training** · [Results](../04-Benchmarks/README.md) · [Serving](../05-Serving/README.md)

<a id="training"></a>

## Why the drafter needed separate training

Ordinary DFlash2 starts from a confirmed prefix. During parallel verification the next anchor is uncertain and later target layers are still running. We initialized from [incoai’s DFlash2](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) and trained the draft body, mixing weights and candidate selector on those partial inputs. The target, original input embedding and output head stayed frozen during training. We quantized the draft head separately after checkpoint selection.

### Paper settings and the Qwen4 adaptation

The reference column uses the Qwen3-8B example from the [main experiment and training appendix](https://arxiv.org/pdf/2611.37439#page=26). The paper also tests other targets and runs separate 100k-sample ablations.

| Setting | PaPaSpec · Qwen3-8B | Quarter-dome eBoost |
| --- | --- | --- |
| Target / draft architecture | Qwen3-8B / DFlash | Qwen4-35B-A3B NVFP4 / DFlash2 |
| Target / draft layers | 36 / 5 | 40 / 5 |
| Hidden width / vocabulary | 4,096 / 151,936 | 2,048 / 248,320 |
| Feature layers | 1, 9, 17, 25, 33 as listed in Table 13 | 20, 24, 28, 32, 36 (attention inputs, indexed from 0) |
| Draft layout | Block size γ = 16 | K4, 4 draft tokens plus a score for the bonus position |
| Candidate budget | [16 on vLLM, 32 on Transformers](https://arxiv.org/html/2611.37439v1#A1.SS2) | 16 in the final comparison, 4 in the early split test |
| Middle-layer passes | 3 in the main run | 1 and 3 during training, 1 for serving |
| Training sequences | 820,144 | 90,000 |
| Sequence cap / anchors | 3,072 / 512 | 3,072 / up to 512 |
| Global batch / training GPUs | 8 / 8 × H100 | 8 / 2 × RTX 3090 Ti |
| Epochs / updates | Up to 6 / 102,518 per full epoch | 1 / 11,250 |
| Training objective | D-PACE | D-PACE with an additional DFlash2 top-16 selector loss |
| Optimizer / peak learning rate | AdamW / 6e-4 | AdamW / 3e-4 body and selector, 6e-4 mixing |
| Warmup / decay / clipping | 4% / cosine / 1.0 | 4% (450) / cosine / 1.0 |
| Conditioning data | Generated online with vLLM | Saved during target generation, then replayed |
| Verification outcomes for training | Sampled prefix lengths, ρ = 0.9 for the main run | Observed K4 verification traces |
| Serving hardware | 2 × H100 in one host | 1 × DGX Spark + 1 × RTX 3090 Ti in a separate PC |
| Serving backend | Compiled Transformers and vLLM 0.31 | Patched vLLM 0.35 development build (185893da) |
| Communication | Dedicated NCCL group within one server | NCCL + TCP over a 2.5 GbE LAN |

**We completed 11,250 optimizer updates and served step 11,000.** The partial-input validation score was 2.18757 consecutive matches at step 11,000 and 2.18737 at step 11,250. That narrow difference does not establish a meaningful advantage. We did not measure live reuse at step 11,250.

At eight sequences per update, the paper’s 820,144 sequences imply **102,518 updates per full epoch**. Six such epochs would be 615,108 updates. This is an arithmetic upper bound from the described schedule. The paper does not identify that number as the final step of every checkpoint. Our training split was about **11%** of its reported main training sequence count.

## Dataset, storage budget and step counts

The paper describes roughly 111k CodeAlpaca rows plus 800k Nemotron v2 samples before splitting. Its [hidden-state calculation](https://arxiv.org/pdf/2611.37439#page=27) uses 820,144 training sequences. Our collection retained **97,555 distinct records** from code, STEM, math, chat and multilingual sources. We used 90,000 for training, 3,777 for development and 3,778 for a reserved test split. The serving comparison sampled 128 development prompts.

**Storage constrained our experiment.** We kept hidden states on disk so we could reuse them across runs. All records, including tokens and metadata, occupied **3.97 TB**. At the paper’s scale we would have needed tens of terabytes. We therefore reduced the number of examples. Additional epochs could reuse the same files.

| Storage case | Sequences | Hidden width | Decimal TB |
| --- | ---: | ---: | ---: |
| All saved records including metadata | 97,555 | 2,048 | 3.97 |
| Actual training hidden states only | 90,000 | 2,048 | 3.65 |
| Paper scale at our average stored length | 820,144 | 2,048 | 33.27 |
| Paper scale at 3,072 positions per sequence | 820,144 | 2,048 | 51.60 |
| Paper’s Qwen3-8B offline estimate at 3,072 | 820,144 | 4,096 | 103.20 |

Decimal TB. Hidden-state bytes equal positions × hidden width × five layers × two bytes. Our training records contained 178,273,092 positions, averaging 1,980.81 per sequence. The authors avoided the 103.20 TB offline estimate by generating hidden states online with vLLM during training. A faithful online implementation does not require storing that entire archive.

<a id="quantization"></a>

## Calibrating the INT4 drafter

[Hugging Face · C11000 INT4 model card and weights](https://huggingface.co/Pilcothink/Qwen4-35B-A3B-PaPaSpec-INT4-W4A16)

We calibrated W4A16 on 1,024 training prompts and 16,384 observed K4 positions. GPTQ used group size 32, 1% diagonal damping and 30 scale candidates per group. All 52 linear matrices, including the LM head, used INT4. The 37 preserved BF16 tensors, including the selector and normalization layers, matched their originals. On 1,024 paired development positions the mean consecutive match count was 2.3281 → 2.3057 for partial inputs and 2.3691 → 2.3643 for full inputs. These checks measure draft agreement. General answer quality requires separate evaluation.

[Compare with the paper](../04-Benchmarks/README.md#paper) · [BF16 and INT4 retest](../04-Benchmarks/README.md#multi)

---

[← Architecture](../02-Architecture/README.md) · [Home](../README.md) · [Benchmarks →](../04-Benchmarks/README.md) · [한국어](README.ko.md)
