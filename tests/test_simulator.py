"""Checks the C++ simulator from the outside, against a second, simpler model written in Python."""
import json
import os
import pathlib
import random
import subprocess
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path += [str(ROOT / "demo"), str(ROOT / "tools")]
import experiments  # noqa: E402
import fetch_traces  # noqa: E402
import tiny_kv_cache  # noqa: E402

SIM = os.environ.get("KVSIM", str(ROOT / "build" / "kvsim"))
# 1 block = 100 tokens = 1 GB, so sizes in GB are also sizes in blocks.
UNIT = {"kv-kib-per-token": 1e7 / 1024, "block-tokens": 100, "prefill": 1000}


def run(trace, **flags):
    text = "".join(f"{t} {n} {' '.join(map(str, b))}\n" for t, n, b in trace)
    cmd = [SIM]
    for k, v in {**UNIT, **flags}.items():
        cmd += ["--" + k.replace("_", "-"), str(v)]
    return json.loads(subprocess.run(cmd, input=text, check=True, capture_output=True, text=True).stdout)


def chats(seed, n=300):
    """Random conversations: each turn repeats the whole history and adds new blocks."""
    rng, history, fresh, out, now = random.Random(seed), {}, 0, [], 0.0
    for _ in range(n):
        h = history.setdefault(rng.randrange(12), [])
        for _ in range(rng.randint(1, 3)):
            h.append(fresh)
            fresh += 1
        if len(h) > 14:
            h.clear()
            h.append(fresh)
            fresh += 1
        now += rng.random()
        out.append((round(now, 3), 100 * len(h), list(h)))
    return out


def reference_lru(trace, caps, policy="lru"):
    """The same rules, written with plain lists: index 0 = next victim."""
    tiers, loaded = [[], [], []], [0, 0, 0]

    def where(b):
        return next((t for t in range(3) if b in tiers[t]), None)

    def put(b, t):
        while t < 3 and caps[t] == 0:
            t += 1
        if t == 3:
            return
        if len(tiers[t]) >= caps[t]:
            put(tiers[t].pop(0), t + 1)
        tiers[t].append(b)

    for _, _, blocks in trace:
        for b in blocks[:-1]:
            t = where(b)
            if t is None:
                break
            loaded[t] += 1
        keep = blocks[:caps[0]][::-1]
        for pass_no in (1, 2, 3):
            for b in keep:
                t = where(b)
                if pass_no == 2 and t != 0:
                    if t is not None:
                        tiers[t].remove(b)
                    put(b, 0)
                elif pass_no != 2 and t == 0 and policy == "lru":
                    tiers[0].remove(b)
                    tiers[0].append(b)
    return loaded


@pytest.mark.parametrize("policy", ["lru", "fifo"])
@pytest.mark.parametrize("caps", [(20, 0, 0), (16, 20, 0), (16, 10, 40), (5, 0, 30)])
@pytest.mark.parametrize("seed", range(5))
def test_matches_reference_model(seed, caps, policy):
    trace = chats(seed)
    r = run(trace, policy=policy, gpu_gb=caps[0], dram_gb=caps[1], ssd_gb=caps[2], ssd_write_gbps=1e9)
    got = [round(r[k] * r["blocks"]) for k in ("hit_gpu", "hit_dram", "hit_ssd")]
    assert got == reference_lru(trace, caps, policy)


@pytest.mark.parametrize("seed", range(5))
def test_a_huge_cache_hits_everything_seen_before(seed):
    trace, seen, expected = chats(seed), set(), 0
    for _, _, blocks in trace:
        expected += sum(b in seen for b in blocks[:-1])
        seen.update(blocks)
    r = run(trace, gpu_gb=1e6)
    assert round(r["hit_gpu"] * r["blocks"]) == expected


@pytest.mark.parametrize("seed", range(5))
def test_oracle_beats_the_real_policies_on_one_tier(seed):
    hits = {p: run(chats(seed), policy=p, gpu_gb=30, dram_gb=0, ssd_gb=0)["hit_gpu"]
            for p in ("lru", "fifo", "lfu", "oracle")}
    assert hits["oracle"] == max(hits.values())


def test_break_even_speed():
    """Loading and computing cost the same at KV size x prefill speed (here 10 GB/s)."""
    flags = dict(load="auto", gpu_gb=16, dram_gb=0, ssd_gb=100, ssd_latency_us=0, ssd_write_gbps=1e9)
    below = run(chats(1), ssd_gbps=9.9, **flags)
    above = run(chats(1), ssd_gbps=10.1, **flags)
    assert below["hit_ssd"] == 0 < below["recomputed_hits"]
    assert above["hit_ssd"] > 0 == above["recomputed_hits"]


def test_queue_load_and_compute_add_up_to_ttft():
    r = run(chats(3), gpu_gb=16, dram_gb=20, ssd_gb=50)
    assert r["queue_mean"] + r["load_mean"] + r["compute_mean"] == pytest.approx(r["ttft_mean"], abs=1e-5)


@pytest.mark.parametrize("args", [["--policy", "magic"], ["--nope", "1"], ["--prefill", "0"], ["--policy"]])
def test_bad_arguments_fail(args):
    p = subprocess.run([SIM, *args], input="0 10 1\n", capture_output=True, text=True)
    assert p.returncode != 0 and p.stderr


def test_kv_sizes_come_from_the_model_shape():
    """2 (K and V) x layers x KV heads x head size x 2 bytes, from the Llama 3.1 configs."""
    assert 2 * 32 * 8 * 128 * 2 == experiments.MODELS["8B"]["kv-kib-per-token"] * 1024
    assert 2 * 80 * 8 * 128 * 2 == experiments.MODELS["70B"]["kv-kib-per-token"] * 1024


def test_trace_conversion():
    line = '{"timestamp": 3500, "input_length": 600, "output_length": 5, "hash_ids": [0, 7]}'
    assert list(fetch_traces.convert([line])) == ["3.5 600 0 7\n"]


def test_demo_cache_gives_the_same_output_with_less_work():
    prompt = np.random.default_rng(1).normal(size=(50, tiny_kv_cache.DIM))
    slow, slow_work = tiny_kv_cache.generate(prompt, 20, use_cache=False)
    fast, fast_work = tiny_kv_cache.generate(prompt, 20, use_cache=True)
    assert np.allclose(slow, fast)
    assert (slow_work, fast_work) == (sum(range(50, 70)), 69)
