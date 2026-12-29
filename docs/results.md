# Results

Simulated numbers, written by `tools/experiments.py`. TTFT = time to first token.


## 1. What each tier adds (LRU)

| Model | Trace | Tiers | Hit rate | Mean TTFT (s) | p99 (s) | Mean vs GPU only | Server busy |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 8B | Chat | GPU only | 4.2% | 1.92 | 7.0 | +0% | 75% |
| 8B | Chat | + DRAM | 5.9% | 1.86 | 6.9 | -3% | 74% |
| 8B | Chat | + DRAM + SSD | 15.9% | 1.85 | 6.9 | -4% | 74% |
| 8B | Tool / agent | GPU only | 33.9% | 1.58 | 6.0 | +0% | 72% |
| 8B | Tool / agent | + DRAM | 35.1% | 1.53 | 5.9 | -3% | 70% |
| 8B | Tool / agent | + DRAM + SSD | 41.9% | 1.52 | 5.8 | -4% | 70% |
| 70B | Chat | GPU only | 4.2% | 8.54 | 31.3 | +0% | 75% |
| 70B | Chat | + DRAM | 5.3% | 8.35 | 30.9 | -2% | 74% |
| 70B | Chat | + DRAM + SSD | 24.6% | 6.04 | 24.5 | -29% | 63% |
| 70B | Tool / agent | GPU only | 33.6% | 7.12 | 27.0 | +0% | 72% |
| 70B | Tool / agent | + DRAM | 34.6% | 6.87 | 26.5 | -4% | 71% |
| 70B | Tool / agent | + DRAM + SSD | 48.2% | 5.01 | 20.6 | -30% | 59% |


## 2. Load or recompute?

| Model | KV per token | Prefill (tokens/s) | Break-even read speed |
| --- | --- | --- | --- |
| 8B | 128 KiB | 52,000 | 6.8 GB/s |
| 70B | 320 KiB | 11,600 | 3.8 GB/s |


With the disk measured by `storage_bench` (2.0 GB/s), below both:

| Model | Trace | No SSD | SSD, always load | SSD, auto |
| --- | --- | --- | --- | --- |
| 8B | Chat | 1.86 s | 15.34 s | 1.86 s |
| 8B | Tool / agent | 1.53 s | 6.27 s | 1.53 s |
| 70B | Chat | 8.35 s | 18.49 s | 8.35 s |
| 70B | Tool / agent | 6.87 s | 13.07 s | 6.87 s |


## 3. Eviction policy (all tiers)

| Model | Trace | Policy | GPU hits | DRAM hits | SSD hits | Total | Mean TTFT (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 8B | Chat | FIFO | 4.2% | 1.6% | 10.0% | 15.9% | 1.85 |
| 8B | Chat | LRU | 4.2% | 1.7% | 10.0% | 15.9% | 1.85 |
| 8B | Chat | LFU | 6.6% | 2.4% | 7.2% | 16.1% | 1.72 |
| 8B | Chat | Oracle | 14.9% | 12.8% | 2.4% | 30.1% | 1.18 |
| 8B | Tool / agent | FIFO | 32.4% | 2.7% | 6.9% | 41.9% | 1.53 |
| 8B | Tool / agent | LRU | 33.9% | 1.2% | 6.8% | 41.9% | 1.52 |
| 8B | Tool / agent | LFU | 35.6% | 1.5% | 4.6% | 41.6% | 1.43 |
| 8B | Tool / agent | Oracle | 41.3% | 9.1% | 1.3% | 51.7% | 1.00 |
| 70B | Chat | FIFO | 4.2% | 1.1% | 19.3% | 24.6% | 6.04 |
| 70B | Chat | LRU | 4.2% | 1.1% | 19.3% | 24.6% | 6.04 |
| 70B | Chat | LFU | 5.9% | 3.5% | 14.4% | 23.8% | 6.09 |
| 70B | Chat | Oracle | 11.6% | 13.3% | 5.9% | 30.8% | 5.05 |
| 70B | Tool / agent | FIFO | 31.5% | 3.1% | 13.6% | 48.2% | 5.03 |
| 70B | Tool / agent | LRU | 33.6% | 1.0% | 13.6% | 48.2% | 5.01 |
| 70B | Tool / agent | LFU | 35.0% | 2.5% | 9.8% | 47.3% | 5.12 |
| 70B | Tool / agent | Oracle | 38.9% | 9.5% | 3.6% | 52.0% | 4.33 |


## 4. SSD writes: store everything, or only blocks used twice?

| Model | Trace | Rule | Written (TB) | Read back (TB) | SSD hits | Mean TTFT (s) |
| --- | --- | --- | --- | --- | --- | --- |
| 8B | Chat | everything | 11.1 | 1.9 | 10.0% | 1.85 |
| 8B | Chat | used twice | 0.7 | 0.4 | 2.0% | 1.86 |
| 8B | Tool / agent | everything | 11.1 | 1.9 | 6.8% | 1.52 |
| 8B | Tool / agent | used twice | 0.7 | 0.4 | 1.3% | 1.53 |
| 70B | Chat | everything | 35.7 | 9.3 | 19.3% | 6.04 |
| 70B | Chat | used twice | 1.1 | 0.6 | 1.3% | 8.17 |
| 70B | Tool / agent | everything | 36.1 | 9.3 | 13.6% | 5.01 |
| 70B | Tool / agent | used twice | 1.2 | 0.6 | 0.9% | 6.74 |
