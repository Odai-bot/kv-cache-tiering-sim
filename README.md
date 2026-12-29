# KV Cache Tiering Simulator

![tests](https://github.com/Odai-bot/kv-cache-tiering-sim/actions/workflows/tests.yml/badge.svg)

When a language model reads a prompt, it computes a **key and value (KV)** for every token. Keeping
them means that the next request with the same beginning can skip that work. But they are big:
320 KiB per token for a 70B model, so GPU memory fills up fast.

This project asks: **if old KV blocks move to host memory (DRAM) and SSD instead of being deleted,
how much sooner does the first word of the answer arrive?** It has a simulator in C++17, run on real
request traces, a storage benchmark in C++, and experiments in Python.

> The timings are **simulated**. No GPU was used. Server speeds come from public
> figures, listed with their sources in [docs/model.md](docs/model.md).

## What I found

Traces: 12,031 chat and 23,608 tool/agent requests published by
[Mooncake](https://github.com/kvcache-ai/Mooncake). All tables: [docs/results.md](docs/results.md).

**1. For a 70B model, adding DRAM and SSD cut the mean time to first token by 29-30%**
compared with GPU memory alone (8.5 s to 6.0 s on chat). For an 8B model it was only 4%.

**2. The reason is a break-even speed.** Loading a block helps only if it is faster than computing
it again:

```
break-even read speed = KV bytes per token x prefill tokens per second
70B: 320 KiB x 11,600 = 3.8 GB/s        8B: 128 KiB x 52,000 = 6.8 GB/s
```

A small model computes so quickly that a 7 GB/s SSD hardly beats it. Below the break-even speed, a
cache that always loads makes things *worse*. The "auto" mode compares both costs per request and
avoids this. The cloud disk I measured reads about 2 GB/s, which is too slow for both models.

![break-even](docs/break_even.png)

**3. SSD writes are the hidden cost.** Storing every evicted block writes 36 TB in the 70B chat run,
to read back 9 TB. Storing only blocks used at least twice cuts writes by 97%, but loses almost
all of the benefit: most reuse is the *first* reuse, when a user sends the next message.

**4. The eviction policy matters less than I expected.** For the 70B model, LRU, FIFO and LFU
end within about one point of each other in total hits. An oracle that knows the future gets 4 to 6 points
more, so better prediction is where the room is.

![policies, 70B model](docs/policies.png)

## How it works

```
request ─► match cached prefix ─► load it, or recompute? ─► compute the rest ─► first token
                    │
     GPU memory ──evict──► DRAM ──evict──► SSD ──evict──► gone
          ▲                  │              │
          └───── promote ────┴──────────────┘
```

| File | What is in it |
|---|---|
| `src/policy.h` | LRU and FIFO (linked list + hash map, O(1)), LFU and oracle (balanced tree, O(log n)) |
| `src/tiered_cache.h` | the three tiers: promote, demote, SSD write queue and write filter |
| `src/simulator.h` | request queue, load and compute times, the load-or-recompute choice |
| `src/storage_bench.cpp` | real disk speed with `O_DIRECT` and threads, and memory copy speed |
| `demo/tiny_kv_cache.py` | what a KV cache is, in one small attention layer. **Start here** |
| `tools/` | download the traces, run all 164 simulations, draw the charts |

Two details that matter:

- **Only a prefix is usable.** Each token's KV depends on all tokens before it, so the first missing block
  ends the hit.
- **The end of a prompt is evicted before its beginning**, because the beginning is shared more often.

## Run it

```bash
cmake -B build && cmake --build build
pip install -r requirements.txt
./build/unit_tests && python -m pytest
python demo/tiny_kv_cache.py

python tools/fetch_traces.py           # about 7 MB
./build/storage_bench ./bench.tmp      # this machine's disk
python tools/experiments.py --disk-gbps 2.0
```

One run: `./build/kvsim --trace data/conversation.txt --policy lru --ssd-gbps 14 --load auto`

## Testing

- C++ unit tests, with results calculated by hand and random runs that check that every block is in
  exactly one tier and no tier overflows.
- The simulator is compared, hit for hit, with a **second model written in plain Python** on 40 random
  workloads.
- The simulated break-even speed is checked against the formula.
- GitHub Actions runs everything with gcc, clang, and address + undefined-behaviour sanitizers.

## Limits

One server handles one request at a time, without batching. Only the prompt phase is modelled, SSD reads
and writes do not slow each other down, and generated tokens are not cached until they come back in the
next prompt. Details in [docs/model.md](docs/model.md).

## How it was built

This project was built with an AI coding assistant (Claude Code).
