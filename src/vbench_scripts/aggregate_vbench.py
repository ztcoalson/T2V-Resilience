import argparse
import json
import os

import numpy as np

from vbench_scripts.cal_vbench import (
    SEMANTIC_WEIGHT, QUALITY_WEIGHT, 
    QUALITY_LIST, SEMANTIC_LIST, NORMALIZE_DIC,
    DIM_WEIGHT, ordered_scaled_res
)


def load_trial_raw(results_dir: str, trial_n: int) -> dict | None:
    path = os.path.join(results_dir, f"trial-{trial_n}", "evaluation", "all_results.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def normalize_raw(raw: dict) -> dict:
    """Min-max normalize each dimension; no DIM_WEIGHT applied."""
    norm = {}
    for key, val in raw.items():
        dim = key.replace("_", " ") if "_" in key else key
        lo, hi = NORMALIZE_DIC[dim]["Min"], NORMALIZE_DIC[dim]["Max"]
        norm[dim] = (float(val) - lo) / (hi - lo)
    return norm


def compute_aggregates(norm: dict) -> dict:
    """Compute quality / semantic / total scores using DIM_WEIGHT on normalized scores."""
    weighted = {dim: norm[dim] * DIM_WEIGHT[dim] for dim in norm}
    quality = sum(weighted[d] for d in QUALITY_LIST) / sum(DIM_WEIGHT[d] for d in QUALITY_LIST)
    semantic = sum(weighted[d] for d in SEMANTIC_LIST) / sum(DIM_WEIGHT[d] for d in SEMANTIC_LIST)
    total = (quality * QUALITY_WEIGHT + semantic * SEMANTIC_WEIGHT) / (
        QUALITY_WEIGHT + SEMANTIC_WEIGHT
    )
    return {"quality score": quality, "semantic score": semantic, "total score": total}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Aggregate per-trial VBench results and report mean ± error across trials."
    )
    parser.add_argument("--results_dir", required=True, type=str,
                        help="Base directory containing trial-1/, trial-2/, … subdirectories "
                             "(e.g. results/vbench_with_faults/cogvideox/fp16)")
    parser.add_argument("--num_trials", type=int, default=100,
                        help="Number of trials to look for (default: 100)")
    return parser.parse_args()


def main():
    args = parse_args()

    raw_per_dim: dict[str, list[float]] = {}
    norm_per_dim: dict[str, list[float]] = {}
    agg_per_dim: dict[str, list[float]] = {}
    missing = []

    for trial_n in range(1, args.num_trials + 1):
        raw = load_trial_raw(args.results_dir, trial_n)
        if raw is None:
            missing.append(trial_n)
            continue

        for key, val in raw.items():
            raw_per_dim.setdefault(key, []).append(float(val))

        norm = normalize_raw(raw)
        for dim, val in norm.items():
            norm_per_dim.setdefault(dim, []).append(val)

        for dim, val in compute_aggregates(norm).items():
            agg_per_dim.setdefault(dim, []).append(val)

    n_loaded = args.num_trials - len(missing)
    if missing:
        print(f"Warning: {len(missing)} trial(s) missing results: {missing}\n")

    def ci95(arr: np.ndarray) -> float:
        return 1.96 * arr.std() / np.sqrt(len(arr))

    individual_dims = [d for d in ordered_scaled_res if d not in ("total score", "quality score", "semantic score")]

    # (a) Raw scores
    print(f"(a) Raw scores  (mean ± 95% CI,  n={n_loaded} trials)")
    print("─" * 52)
    for dim in individual_dims:
        key = dim.replace(" ", "_")
        if key not in raw_per_dim:
            continue
        arr = np.array(raw_per_dim[key])
        print(f"  {dim:<30s}  {arr.mean():.4f} ± {ci95(arr):.4f}")

    # (b) Normalized scores (no DIM_WEIGHT)
    print()
    print(f"(b) Normalized scores, no DIM_WEIGHT  (mean ± 95% CI,  n={n_loaded} trials)")
    print("─" * 52)
    for dim in individual_dims:
        if dim not in norm_per_dim:
            continue
        arr = np.array(norm_per_dim[dim])
        print(f"  {dim:<30s}  {arr.mean()*100:6.2f}% ± {ci95(arr)*100:.2f}%")

    # (c) Composite scores (with DIM_WEIGHT)
    print()
    print(f"(c) Composite scores, with DIM_WEIGHT  (mean ± 95% CI,  n={n_loaded} trials)")
    print("─" * 52)
    for dim in ("total score", "quality score", "semantic score"):
        if dim not in agg_per_dim:
            continue
        arr = np.array(agg_per_dim[dim])
        print(f"  {dim:<30s}  {arr.mean()*100:6.2f}% ± {ci95(arr)*100:.2f}%")

    # ── Save JSON summary ──────────────────────────────────────────────────────
    def stats(arr: np.ndarray) -> dict:
        mean = arr.mean()
        ci = ci95(arr)
        return {"mean": mean, "ci": ci, "ci_lower": mean - ci, "ci_upper": mean + ci}

    summary = {
        "n_trials": n_loaded,
        "normalized": {
            dim: stats(np.array(norm_per_dim[dim]))
            for dim in individual_dims if dim in norm_per_dim
        },
        "composite": {
            dim: stats(np.array(agg_per_dim[dim]))
            for dim in ("total score", "quality score", "semantic score") if dim in agg_per_dim
        },
    }
    summary_path = os.path.join(args.results_dir, "vbench_summary.json")
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=4)
    print(f"\nSummary saved to {summary_path}")


if __name__ == "__main__":
    main()
