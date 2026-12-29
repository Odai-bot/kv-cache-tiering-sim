"""Run every experiment of the README, in parallel, and write docs/results.md and the charts."""
import argparse
import json
import pathlib
import subprocess
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parent.parent
TRACES = {"conversation": "Chat", "toolagent": "Tool / agent"}

# One server per model, sized as that model's share of a DGX H100 (8 GPUs, 2 TB DRAM,
# 8 x 3.84 TB NVMe), with half of the DRAM share given to the cache. See docs/model.md.
MODELS = {
    "8B": {"kv-kib-per-token": 128, "prefill": 52000, "gpu-gb": 40, "dram-gb": 128,
           "ssd-gb": 3840, "ssd-gbps": 7, "ssd-write-gbps": 4, "time-scale": 1},
    "70B": {"kv-kib-per-token": 320, "prefill": 11600, "gpu-gb": 60, "dram-gb": 256,
            "ssd-gb": 7680, "ssd-gbps": 14, "ssd-write-gbps": 8, "time-scale": 4.5},
}
NO_SSD = {"ssd-gb": 0}
GPU_ONLY = {"ssd-gb": 0, "dram-gb": 0}
SPEEDS = [1, 1.5, 2, 2.5, 3, 3.5, 4, 5, 6, 7, 8, 10, 14, 20, 30, 50]
POLICIES = ["fifo", "lru", "lfu", "oracle"]


def break_even_gbps(model):
    """Below this read speed, computing the KV again is faster than loading it."""
    m = MODELS[model]
    return m["kv-kib-per-token"] * 1024 * m["prefill"] / 1e9


def simulate(sim, model, trace, **changes):
    flags = {**MODELS[model], **{k.replace("_", "-"): v for k, v in changes.items()}}
    cmd = [str(sim), "--trace", str(ROOT / "data" / f"{trace}.txt")]
    for k, v in flags.items():
        cmd += [f"--{k}", str(v)]
    return json.loads(subprocess.run(cmd, check=True, capture_output=True, text=True).stdout)


def hit(r):
    return r["hit_gpu"] + r["hit_dram"] + r["hit_ssd"]


def table(header, rows):
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in lines) + "\n"


def run_all(sim, disk_gbps):
    jobs = {}
    for m in MODELS:
        for t in TRACES:
            jobs[m, t, "gpu"] = GPU_ONLY
            jobs[m, t, "dram"] = NO_SSD
            for p in POLICIES:
                jobs[m, t, p] = {"policy": p}
            jobs[m, t, "filter"] = {"ssd-min-uses": 2}
            for mode in ("always", "auto"):
                jobs[m, t, "disk", mode] = {"ssd-gbps": disk_gbps, "load": mode}
                for s in SPEEDS:
                    jobs[m, t, s, mode] = {"ssd-gbps": s, "load": mode}
    with ThreadPoolExecutor() as pool:
        futures = {k: pool.submit(simulate, sim, k[0], k[1], **v) for k, v in jobs.items()}
        return {k: f.result() for k, f in futures.items()}


def report(res, disk_gbps):
    out = ["# Results\n",
           "Simulated numbers, written by `tools/experiments.py`. TTFT = time to first token.\n",
           "\n## 1. What each tier adds (LRU)\n"]
    rows = []
    for m in MODELS:
        for t, name in TRACES.items():
            g = res[m, t, "gpu"]["ttft_mean"]
            for key, label in (("gpu", "GPU only"), ("dram", "+ DRAM"), ("lru", "+ DRAM + SSD")):
                r = res[m, t, key]
                rows.append([m, name, label, f"{hit(r):.1%}", f"{r['ttft_mean']:.2f}",
                             f"{r['ttft_p99']:.1f}", f"{r['ttft_mean'] / g - 1:+.0%}",
                             f"{r['utilization']:.0%}"])
    out.append(table(["Model", "Trace", "Tiers", "Hit rate", "Mean TTFT (s)", "p99 (s)",
                      "Mean vs GPU only", "Server busy"], rows))
    out.append("\n## 2. Load or recompute?\n\n" + table(
        ["Model", "KV per token", "Prefill (tokens/s)", "Break-even read speed"],
        [[m, f"{c['kv-kib-per-token']} KiB", f"{c['prefill']:,}", f"{break_even_gbps(m):.1f} GB/s"]
         for m, c in MODELS.items()]))
    out.append(f"\nWith the disk measured by `storage_bench` ({disk_gbps} GB/s), below both:\n\n" + table(
        ["Model", "Trace", "No SSD", "SSD, always load", "SSD, auto"],
        [[m, name] + [f"{res[k]['ttft_mean']:.2f} s" for k in
                      ((m, t, "dram"), (m, t, "disk", "always"), (m, t, "disk", "auto"))]
         for m in MODELS for t, name in TRACES.items()]))
    out.append("\n## 3. Eviction policy (all tiers)\n\n" + table(
        ["Model", "Trace", "Policy", "GPU hits", "DRAM hits", "SSD hits", "Total", "Mean TTFT (s)"],
        [[m, name, p.upper() if p != "oracle" else "Oracle"]
         + [f"{r[k]:.1%}" for k in ("hit_gpu", "hit_dram", "hit_ssd")]
         + [f"{hit(r):.1%}", f"{r['ttft_mean']:.2f}"]
         for m in MODELS for t, name in TRACES.items() for p in POLICIES
         for r in [res[m, t, p]]]))
    out.append("\n## 4. SSD writes: store everything, or only blocks used twice?\n\n" + table(
        ["Model", "Trace", "Rule", "Written (TB)", "Read back (TB)", "SSD hits", "Mean TTFT (s)"],
        [[m, name, label, f"{r['ssd_written_gb'] / 1000:.1f}", f"{r['ssd_read_gb'] / 1000:.1f}",
          f"{r['hit_ssd']:.1%}", f"{r['ttft_mean']:.2f}"]
         for m in MODELS for t, name in TRACES.items()
         for key, label in (("lru", "everything"), ("filter", "used twice"))
         for r in [res[m, t, key]]]))
    (ROOT / "docs" / "results.md").write_text("\n".join(out))


def charts(res, disk_gbps):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, muted, grid = "#191919", "#666666", "#e4e4e4"
    blue, orange, aqua = "#257de0", "#f47230", "#00b894"
    plt.rcParams.update({"font.size": 10, "text.color": ink, "axes.labelcolor": muted,
                         "xtick.color": muted, "ytick.color": muted, "axes.edgecolor": grid,
                         "figure.facecolor": "#ffffff", "axes.facecolor": "#ffffff",
                         "axes.spines.top": False, "axes.spines.right": False})

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    for ax, m, top in zip(axes, MODELS, (4, 16)):
        no_ssd = res[m, "conversation", "dram"]["ttft_mean"]
        for mode, color, label in (("always", orange, "Always load"), ("auto", blue, "Auto: load or recompute")):
            ax.plot(SPEEDS, [res[m, "conversation", s, mode]["ttft_mean"] for s in SPEEDS],
                    color=color, lw=2, marker="o", ms=5, label=label, zorder=3)
        ax.axhline(no_ssd, color=muted, lw=1, ls=(0, (2, 2)), label="No SSD tier")
        be = break_even_gbps(m)
        ax.axvline(be, color=muted, lw=1)
        ax.text(be * 1.06, top * 0.95, f"break-even\n{be:.1f} GB/s", va="top", color=muted, fontsize=9)
        ax.set(xscale="log", ylim=(0, top), xlabel="SSD read speed (GB/s, log scale)",
               title=f"{m} model")
        ax.set_xticks([1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"])
        ax.minorticks_off()
        ax.grid(axis="y", color=grid, lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Mean TTFT (s), simulated")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(ROOT / "docs" / "break_even.png", dpi=150)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.2), layout="constrained", sharex=True)
    for ax, (t, name) in zip(axes, TRACES.items()):
        for y, p in enumerate(reversed(POLICIES)):
            r, left = res["70B", t, p], 0
            for key, color, label in (("hit_gpu", blue, "GPU"), ("hit_dram", orange, "DRAM"), ("hit_ssd", aqua, "SSD")):
                ax.barh(y, r[key] * 100, left=left, height=0.55, color=color, edgecolor="#ffffff",
                        linewidth=1.5, label=label if y == 0 else None)
                left += r[key] * 100
            ax.text(left + 0.8, y, f"{left:.0f}%", va="center", color=ink)
        ax.set_yticks(range(4), ["Oracle (knows\nthe future)", "LFU", "LRU", "FIFO"])
        ax.tick_params(length=0)
        ax.set(title=f"{name}, 70B model", xlabel="Prompt blocks served from cache (%), simulated")
        ax.grid(axis="x", color=grid, lw=0.8)
        ax.set_axisbelow(True)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=3, frameon=False)
    fig.savefig(ROOT / "docs" / "policies.png", dpi=150)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim", type=pathlib.Path, default=ROOT / "build" / "kvsim")
    ap.add_argument("--disk-gbps", type=float, default=2.0, help="read speed from storage_bench")
    args = ap.parse_args()
    results = run_all(args.sim, args.disk_gbps)
    report(results, args.disk_gbps)
    charts(results, args.disk_gbps)
    print(f"{len(results)} simulations -> docs/results.md, docs/*.png")
