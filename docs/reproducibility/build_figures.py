"""Regenerate the static report figures from checked-in experiment evidence."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "figures"
BLUE, GREEN, ORANGE, GRAY = "#28669b", "#25806b", "#c27425", "#84929c"


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(fig, name: str) -> None:
    svg = OUTPUT / f"{name}.svg"
    fig.savefig(svg, metadata={"Date": None})
    # Matplotlib emits trailing spaces in path data; normalize generated text.
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n")
    fig.savefig(OUTPUT / f"{name}.png", dpi=170)
    plt.close(fig)


def style(ax, xlabel: str) -> None:
    ax.set_xlabel(xlabel)
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#e0e5e9", linewidth=0.7)


def runtime_chart(name: str, labels: list[str], seconds: list[float], title: str, note: str) -> None:
    fig, ax = plt.subplots(figsize=(10.6, 5.9), layout="constrained")
    values = np.asarray(seconds) / 60
    colors = [GRAY] * (len(values) - 1) + [GREEN]
    bars = ax.barh(labels, values, color=colors, height=0.63)
    for bar, seconds_value in zip(bars, seconds):
        label = f"{seconds_value / 60:.2f} min  ({seconds_value:,.1f} s)"
        ax.text(bar.get_width() + max(values) * 0.017,
                bar.get_y() + bar.get_height() / 2, label, va="center", fontsize=10)
    ax.invert_yaxis()
    ax.set_xlim(0, max(values) * 1.44)
    style(ax, "Wall time for 1,000,000 attempts on four B200s (minutes)")
    ax.set_title(title, loc="left", fontsize=14, pad=16)
    fig.supxlabel(note, fontsize=9, color="#44515a")
    save(fig, name)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "svg.fonttype": "none", "svg.hashsalt": "generation-reports-v1",
                         "figure.facecolor": "white", "axes.facecolor": "white"})
    data = read_json(ROOT / "benchmark_data.json")
    qwen = read_json(ROOT / "qwen_campaign_complete.json")
    loqi = read_json(ROOT.parent / "loqi_generation_evidence/observed_statistics_20261203.json")
    milestones = data["qwen_milestones"]
    assert all(row["attempts"] == 1_000_000 for row in milestones)
    assert qwen["totals"]["attempts"] == 10 * loqi["combined_population"]["attempts"]

    runtime_chart(
        "qwen_runtime", ["Basic Hugging Face", "Earlier vLLM + scalar decoder",
        "Batch-256 decoder", "Generation / decoder overlap", "Final-only delivery",
        "V19 allocation and cache bundle", "V22 selected"],
        [row["combined_seconds"] for row in milestones],
        "Qwen optimization on the frozen million-attempt workload",
        "Fresh worker startup; compiler caches reused. Metadata preparation included when recorded.\n"
        "One measured full run per setting; bundle comparisons do not isolate individual changes.",
    )

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.5), layout="constrained")
    ax = axes[0]
    values = [data["qwen_plan"]["ideal_gpu_hours"], qwen["allocated_b200_gpu_hours"]]
    bars = ax.barh(["Pilot extrapolation", "Production accounting"], values, color=[GRAY, BLUE])
    ax.invert_yaxis()
    for bar, value in zip(bars, values):
        ax.text(value + 11, bar.get_y() + bar.get_height() / 2, f"{value:.2f}", va="center")
    ax.set_xlim(0, 820)
    style(ax, "Allocated B200 GPU-hours")
    ax.set_title("Compute cost", loc="left")
    ax = axes[1]
    plan = data["qwen_plan"]
    ax.hlines(1, plan["payload_low_gb"], plan["payload_high_gb"], color=GRAY, linewidth=11)
    actual_gb = qwen["payload_bytes"] / 1e9
    ax.barh([0], [actual_gb], color=BLUE, height=0.48)
    ax.set_yticks([1, 0], ["Planning range", "Sealed shard payload"])
    ax.text(700, 1.18, "550–850 GB", ha="center")
    ax.text(actual_gb + 13, 0, f"{actual_gb:.2f} GB", va="center")
    ax.set_ylim(-0.65, 1.55)
    ax.set_xlim(0, 980)
    style(ax, "Payload size (decimal GB)")
    ax.set_title("Storage cost", loc="left")
    fig.supxlabel("Production: 57.99 elapsed hours; 8 GPUs per allocation, 16 at fleet peak.\n"
                  "Compute excludes prelaunch optimization; storage excludes operational evidence.", fontsize=9)
    save(fig, "qwen_production")

    evidence = {Path(x["path"]).parent.name: x["statistics"] for x in loqi["local_evidence"]}
    fp32 = evidence["loqi-million-benchmark-v4"]["scheduler"]["allocated_wall_seconds"]
    bf16 = evidence["loqi-million-production100-v1"]["allocated_job_seconds"]
    triton = evidence["loqi-megakernel-10631-quality-reassessment-v1"]["timing"]
    runtime_chart(
        "loqi_runtime", ["Earlier compiled reference", "Factored strict FP32",
        "Compiled BF16 + packed runner", "Custom Triton + CUDA Graphs *"],
        [4970, fp32, bf16, triton["source_allocated_seconds"]],
        "LoQI optimization campaigns on the million-attempt workload",
        "All bars use Slurm allocation time on four B200s; request composition differs.\n"
        "* Saved outputs complete; original legacy quality gate failed; later reassessment passed.",
    )

    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.9), layout="constrained")
    ax = axes[0]
    estimate = data["loqi_plan"]["population_gpu_hours"]
    low, high = data["loqi_plan"]["bootstrap_95"]
    main_hours = loqi["allocation_accounting"]["groups"]["10639"]["allocated_gpu_hours"]
    large_hours = loqi["allocation_accounting"]["groups"]["11609"]["allocated_gpu_hours"]
    ax.barh([1], [estimate], color=GRAY, height=0.45)
    ax.errorbar(estimate, 1, xerr=[[estimate - low], [high - estimate]], color="#263740", capsize=5)
    ax.barh([0], [main_hours], color=BLUE, height=0.45, label="Fewer than 128 atoms")
    ax.barh([0], [large_hours], left=[main_hours], color=ORANGE, height=0.45, label="At least 128 atoms")
    ax.set_yticks([1, 0], ["Pilot estimate", "Production actual"])
    ax.text(estimate, 1.3, f"{estimate:.2f}  [95% bootstrap {low:.2f}–{high:.2f}]", ha="center", fontsize=9)
    ax.text(main_hours + large_hours + 2, 0, f"{main_hours + large_hours:.2f}", va="center")
    ax.set_xlim(0, 126)
    ax.set_ylim(-0.7, 1.7)
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    style(ax, "Allocated B200 GPU-hours")
    ax.set_title("Tiered population compute", loc="left")
    ax = axes[1]
    tiers = loqi["combined_population"]["by_budget"]
    budgets = [1, 10, 80, 100]
    values = [tiers[str(b)]["successes"] / 1e6 for b in budgets]
    bars = ax.barh([f"{b} per structure" for b in budgets], values, color=BLUE, height=0.55)
    for bar, value in zip(bars, values):
        ax.text(value + 1.5, bar.get_y() + bar.get_height() / 2, f"{value:,.3f} M", va="center", fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 132)
    style(ax, "Saved successful generation records (millions)")
    ax.set_title("Outputs by attempt budget", loc="left")
    fig.supxlabel("1,763,929 structures; 127,221,015 generation successes; no physical-quality filter.\n"
                  "Generation arrays only, peak four GPUs; the estimate is not an operational guarantee.", fontsize=9)
    save(fig, "loqi_production")

    manifest = {"matplotlib": matplotlib.__version__, "numpy": np.__version__,
                "inputs": {}, "figures": {}}
    for path in [ROOT / "benchmark_data.json", ROOT / "qwen_campaign_complete.json",
                 ROOT.parent / "loqi_generation_evidence/observed_statistics_20261203.json"]:
        manifest["inputs"][str(path.relative_to(ROOT.parent))] = hashlib.sha256(path.read_bytes()).hexdigest()
    for path in sorted(OUTPUT.glob("*")):
        if path.suffix in {".svg", ".png"}:
            manifest["figures"][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(f"Generated {len(manifest['figures'])} figure files in {OUTPUT}")


if __name__ == "__main__":
    main()
