# 02 · What the PC does during verification

**English** · [한국어](README.ko.md) · [Home](../README.md) · [Overview](../01-Overview/README.md) · **Design** · [Training](../03-Training/README.md) · [Results](../04-Benchmarks/README.md) · [Serving](../05-Serving/README.md)

One Spark runs the full Qwen4 target. One GPU in a separate Linux PC prepares the next drafts over 2.5GbE. Only the Spark serves client requests. Here eGPU means a GPU in a networked PC.

## One four-token cycle

1. The PC proposes `1 2 3 4`. The Spark verifies the block.
2. The PC predicts possible outcomes such as `1 2 9`. Each branch is keyed by **accepted prefix length and next target token**. A score at position five permits branches after all four tokens are accepted.
3. The PC sends the **next four tokens** for each branch. If the target confirms `1 2 9`, the Spark can use the matching branch in the next verification. An early arrival is useful only if the key matches.
4. A miss sends the confirmed outcome back to the PC. C11000 redrafts from the full confirmed context. The target verifies both reused and recovered drafts.

## How we adapted PaPaSpec

Following [PaPaSpec §3](https://arxiv.org/html/2611.37439v1#S3), we use all five feature layers for committed history and only the layers already available for the block under verification. Each candidate can read only its own prefix. We [trained the DFlash2 drafter](../03-Training/README.md) for these inputs. Changing serving flags alone cannot give the original drafter that training.

- **Network latency** was the hardest part. We send attention inputs from zero-based layers 20, 24, 28, 32 and 36 as they become available. For K4, five rows including the anchor × five layers × 2,048 × two bytes gives 102,400 bytes. Serialization alone has an ideal lower bound of about 0.328 ms at 2.5 Gb/s. This excludes protocol and synchronization costs.
- **Sending proposals early** saves a round trip on hits. The PC sends 16 candidate continuations before the decision. The Spark selects locally after verification. NCCL carries hidden states and TCP carries control and candidate packets.
- **Branch selection and recovery** use separate budgets. We consider 64 tokens per position for planning and evaluate 16 branches in total. On a miss the first recovery position is rescored over 64 candidates and reduced to 16. The verifier still checks four draft tokens.
- **Remaining costs** include split target graph replay, hidden-state handoff, reading the decision, registering the next draft and full-context recovery on misses. We have not isolated the cost of graph splitting from the transfers.

For PC GPUs ranging from Ampere through Blackwell we chose INT4 W4A16 Marlin and BF16 FlashInfer. These comparisons do not isolate INT4 versus NVFP4 accuracy. [Build targets and hardware tested](../05-Serving/README.md#gpu)
