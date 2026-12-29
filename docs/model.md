# Model and assumptions

## Time to first token

```
TTFT = wait in queue + load cached blocks + compute the other tokens
load = Σ over DRAM, SSD: latency + bytes / read speed
compute = tokens / prefill speed
```

Requests are served one at a time, in arrival order. The last block of a prompt is always computed,
because its output is the first new token.

## Block size

A block is 512 tokens, as in the Mooncake traces. KV per token is
`2 (K and V) x layers x KV heads x head size x 2 bytes` (16-bit values):

| Model | Layers | KV heads | Head size | KV per token | Per block |
|---|---|---|---|---|---|
| Llama 3.1 8B | 32 | 8 | 128 | 128 KiB | 64 MiB |
| Llama 3.1 70B | 80 | 8 | 128 | 320 KiB | 160 MiB |

## Server

| | 8B | 70B | Where it comes from |
|---|---|---|---|
| GPUs | 1 x H100 | 2 x H100 | the setups in the table below |
| Prefill speed (tokens/s) | 52,000 | 11,600 | estimate, see below |
| GPU memory for cache | 40 GB | 60 GB | assumption: about half of 80 GB, and 160 GB minus the 70B weights and working space |
| DRAM for cache | 128 GB | 256 GB | half of the share of a DGX H100 (2 TB for 8 GPUs) |
| DRAM to GPU | 50 GB/s | 50 GB/s | assumption: PCIe 5.0 x16 in practice |
| SSD size | 3.84 TB | 7.68 TB | the share of a DGX H100 (8 x 3.84 TB) |
| SSD read / write | 7 / 4 GB/s | 14 / 8 GB/s | assumption: one or two PCIe 4.0 NVMe drives |

**Prefill speed** is estimated from NVIDIA's published TensorRT-LLM throughput
([1.0.0rc6 performance overview](https://nvidia.github.io/TensorRT-LLM/1.0.0rc6/performance/perf-overview.html),
FP8, 2048 tokens in and 128 out): 3,276 output tokens/s for Llama 3.1 8B on one H100 and 723 for Llama 3.3
70B on two. Output rate / 128 x 2048 gives the input tokens per second. That run also spends time
on output tokens, so the true prefill speed is higher, and the true break-even speed too.

**Load on the server.** The 8B run uses the original arrival times. The 70B server is 4.5 times slower,
so arrival times are stretched 4.5 times. Without any cache both are then about 78% busy on
the chat trace. The tool/agent trace is heavier: without any cache neither server keeps up, so the
baseline is GPU memory only.

## What is left out

- **Batching.** Real servers process several prompts together, so real queues are shorter.
- **Prefill is not exactly linear.** Attention costs more per token in long prompts.
- **Generated tokens** are not cached when they are produced, only when they return in the next prompt.
- **SSD reads and writes** do not slow each other down. Writes have a queue of one second. When it is
  full, new blocks are dropped.
- **A block is in one tier at a time**, so a block that is promoted and evicted again is written again.
- **The oracle** evicts the block needed furthest in the future. It is a reference line, not a proven
  optimum for three tiers.

## Measured disk

`storage_bench` on a 4-core cloud VM (2 GiB file, 4 threads, `O_DIRECT`), one run:

| Block | Write | Read, random order | Read p50 | Read p99 |
|---|---|---|---|---|
| 1 MiB | 1.8 GB/s | 2.6 GB/s | 1.5 ms | 3.4 ms |
| 4 MiB | 2.2 GB/s | 2.1 GB/s | 7.8 ms | 17.8 ms |
| 16 MiB | 2.4 GB/s | 2.0 GB/s | 32.1 ms | 94.0 ms |

Memory copy: 12.5 GB/s, one thread.
