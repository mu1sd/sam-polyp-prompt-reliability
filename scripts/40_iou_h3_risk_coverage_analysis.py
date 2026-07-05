from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiments" / "results"
OUT_DIR = RESULTS / "stage_v_metric_robustness" / "iou_h3"

DATASETS = {
    "kvasir": RESULTS / "kvasir_full",
    "cvc": RESULTS / "cvc_full",
}
MODELS = ["mobilesam", "sam"]
COVERAGES = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, object]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_mask(path: str | Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L")) > 0


def iou(pred: np.ndarray, gt: np.ndarray) -> float:
    if pred.shape != gt.shape:
        pred_img = Image.fromarray(pred.astype(np.uint8) * 255)
        pred = np.asarray(pred_img.resize((gt.shape[1], gt.shape[0]), Image.Resampling.NEAREST)) > 0
    union = np.logical_or(pred, gt).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(pred, gt).sum() / union)


def load_gt_paths(dataset_dir: Path) -> dict[str, str]:
    with (dataset_dir / "base_prompts.json").open("r", encoding="utf-8") as f:
        prompts = json.load(f)
    return {str(item["image_id"]): item["mask_path"] for item in prompts}


def collect_family_iou(dataset: str, dataset_dir: Path) -> list[dict[str, object]]:
    gt_paths = load_gt_paths(dataset_dir)
    gt_cache: dict[str, np.ndarray] = {}
    prompt_rows: list[dict[str, object]] = []
    for model in MODELS:
        for row in read_csv(dataset_dir / f"inference_{model}.csv"):
            if row.get("success", "").lower() != "true":
                continue
            if row.get("skipped", "").lower() == "true":
                continue
            if row.get("prompt_family") not in {"box_shift", "box_scale"}:
                continue
            if row.get("stress_only", "").lower() == "true":
                continue
            if row.get("prompt_type") == "box_scale_1.00":
                continue
            image_id = str(row["image_id"])
            if image_id not in gt_cache:
                gt_cache[image_id] = load_mask(gt_paths[image_id])
            metric = iou(load_mask(row["mask_path"]), gt_cache[image_id])
            prompt_rows.append(
                {
                    "dataset": dataset,
                    "model": model,
                    "image_id": image_id,
                    "prompt_family": row["prompt_family"],
                    "prompt_type": row["prompt_type"],
                    "iou": metric,
                }
            )

    grouped: dict[tuple[str, str, str], list[float]] = {}
    for row in prompt_rows:
        grouped.setdefault((str(row["model"]), str(row["image_id"]), str(row["prompt_family"])), []).append(float(row["iou"]))

    h2_rows = read_csv(dataset_dir / "h2_image_level" / "h2_image_level_values.csv")
    h2_lookup = {
        (r["model"], str(r["image_id"]), r["prompt_family"]): r
        for r in h2_rows
        if r["model"] in MODELS and r["prompt_family"] in {"box_shift", "box_scale"}
    }
    out: list[dict[str, object]] = []
    for key, values in grouped.items():
        model, image_id, family = key
        h2 = h2_lookup[key]
        out.append(
            {
                "dataset": dataset,
                "model": model,
                "image_id": image_id,
                "prompt_family": family,
                "family_mean_iou": float(np.mean(values)),
                "uncertainty_proxy": float(h2["uncertainty_proxy"]),
                "predicted_mask_area": float(h2["predicted_mask_area"]),
                "area_instability": float(h2["area_instability"]),
                "severity_score": float(h2["severity_score"]),
            }
        )
    return out


def retained(rows: list[dict[str, object]], coverage: float, strategy: str, rng: np.random.Generator | None = None) -> list[dict[str, object]]:
    n = len(rows)
    k = max(1, int(round(n * coverage)))
    if strategy == "retain_all":
        return list(rows)
    if strategy == "OIS":
        return sorted(rows, key=lambda r: float(r["uncertainty_proxy"]))[:k]
    if strategy == "random":
        assert rng is not None
        idx = rng.choice(np.arange(n), size=k, replace=False)
        return [rows[int(i)] for i in idx]
    if strategy == "oracle_iou":
        return sorted(rows, key=lambda r: float(r["family_mean_iou"]), reverse=True)[:k]
    if strategy == "predicted_area_low":
        return sorted(rows, key=lambda r: float(r["predicted_mask_area"]))[:k]
    if strategy == "predicted_area_high":
        return sorted(rows, key=lambda r: float(r["predicted_mask_area"]), reverse=True)[:k]
    if strategy == "area_instability":
        return sorted(rows, key=lambda r: float(r["area_instability"]))[:k]
    raise ValueError(strategy)


def mean_iou(rows: list[dict[str, object]]) -> float:
    return float(np.mean([float(r["family_mean_iou"]) for r in rows]))


def bh_fdr(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adjusted = np.empty(m, dtype=float)
    prev = 1.0
    for rank, idx in enumerate(order[::-1], start=1):
        original_rank = m - rank + 1
        val = min(prev, pvals[idx] * m / original_rank)
        adjusted[idx] = val
        prev = val
    return adjusted.tolist()


def analyze_group(dataset: str, model: str, family: str, rows: list[dict[str, object]], n_random: int, seed: int) -> list[dict[str, object]]:
    rng = np.random.default_rng(seed)
    out: list[dict[str, object]] = []
    for coverage in COVERAGES:
        retain_all_iou = mean_iou(rows)
        if coverage == 1.0:
            random_values = [retain_all_iou]
        else:
            random_values = [mean_iou(retained(rows, coverage, "random", rng)) for _ in range(n_random)]
        random_mean = float(np.mean(random_values))
        random_std = float(np.std(random_values))
        ois_iou = mean_iou(retained(rows, coverage, "OIS"))
        p_random_ge_ois = 1.0 if coverage == 1.0 else float((sum(v >= ois_iou for v in random_values) + 1) / (n_random + 1))

        strategy_values = {
            "retain_all": retain_all_iou,
            "random": random_mean,
            "OIS": ois_iou,
            "oracle_iou": mean_iou(retained(rows, coverage, "oracle_iou")),
            "predicted_area_low": mean_iou(retained(rows, coverage, "predicted_area_low")),
            "predicted_area_high": mean_iou(retained(rows, coverage, "predicted_area_high")),
            "area_instability": mean_iou(retained(rows, coverage, "area_instability")),
        }
        best_area = max(strategy_values["predicted_area_low"], strategy_values["predicted_area_high"], strategy_values["area_instability"])
        for strategy, value in strategy_values.items():
            out.append(
                {
                    "dataset": dataset,
                    "model": model,
                    "prompt_family": family,
                    "coverage": coverage,
                    "strategy": strategy,
                    "oracle": strategy == "oracle_iou",
                    "n_total": len(rows),
                    "n_retained": max(1, int(round(len(rows) * coverage))),
                    "retained_iou": value,
                    "random_retained_iou_mean": random_mean,
                    "random_retained_iou_std": random_std,
                    "improvement_over_random": value - random_mean,
                    "ois_minus_random_retained_iou": ois_iou - random_mean if strategy == "OIS" else "",
                    "best_area_baseline_iou": best_area if strategy == "OIS" else "",
                    "ois_minus_best_area_baseline_iou": ois_iou - best_area if strategy == "OIS" else "",
                    "p_random_ge_ois": p_random_ge_ois if strategy == "OIS" else "",
                    "deployable": strategy != "oracle_iou",
                }
            )
    return out


def plot_summary(rows: list[dict[str, object]], path: Path) -> None:
    ois_rows = [r for r in rows if r["strategy"] == "OIS" and float(r["coverage"]) < 1.0]
    coverages = sorted({float(r["coverage"]) for r in ois_rows}, reverse=True)
    means = []
    lows = []
    highs = []
    for cov in coverages:
        vals = [float(r["ois_minus_random_retained_iou"]) for r in ois_rows if float(r["coverage"]) == cov]
        means.append(float(np.mean(vals)))
        lows.append(float(np.min(vals)))
        highs.append(float(np.max(vals)))
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(coverages, means, marker="o", color="#4d7c8a", label="Mean OIS - random retained IoU")
    ax.fill_between(coverages, lows, highs, color="#4d7c8a", alpha=0.18, label="Range across strata")
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xlabel("Coverage")
    ax.set_ylabel("Retained IoU improvement over random")
    ax.set_title("IoU risk-coverage robustness check")
    ax.invert_xaxis()
    ax.legend(frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_random", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_family_rows = []
    for dataset, dataset_dir in DATASETS.items():
        all_family_rows.extend(collect_family_iou(dataset, dataset_dir))
    write_csv(
        OUT_DIR / "iou_h3_image_level_values.csv",
        all_family_rows,
        [
            "dataset",
            "model",
            "image_id",
            "prompt_family",
            "family_mean_iou",
            "uncertainty_proxy",
            "predicted_mask_area",
            "area_instability",
            "severity_score",
        ],
    )

    full_rows: list[dict[str, object]] = []
    for i, (dataset, model, family) in enumerate(sorted({(r["dataset"], r["model"], r["prompt_family"]) for r in all_family_rows})):
        group_rows = [r for r in all_family_rows if r["dataset"] == dataset and r["model"] == model and r["prompt_family"] == family]
        full_rows.extend(analyze_group(str(dataset), str(model), str(family), group_rows, args.n_random, args.seed + i))

    ois_indices = [i for i, r in enumerate(full_rows) if r["strategy"] == "OIS"]
    pvals = [float(full_rows[i]["p_random_ge_ois"]) for i in ois_indices]
    fdr = bh_fdr(pvals)
    for idx, adj in zip(ois_indices, fdr):
        full_rows[idx]["p_random_ge_ois_fdr"] = adj
    for row in full_rows:
        row.setdefault("p_random_ge_ois_fdr", "")

    fieldnames = [
        "dataset",
        "model",
        "prompt_family",
        "coverage",
        "strategy",
        "oracle",
        "n_total",
        "n_retained",
        "retained_iou",
        "random_retained_iou_mean",
        "random_retained_iou_std",
        "improvement_over_random",
        "ois_minus_random_retained_iou",
        "best_area_baseline_iou",
        "ois_minus_best_area_baseline_iou",
        "p_random_ge_ois",
        "p_random_ge_ois_fdr",
        "deployable",
    ]
    write_csv(OUT_DIR / "iou_h3_full_table.csv", full_rows, fieldnames)

    summary_rows = []
    for cov in COVERAGES:
        if cov == 1.0:
            continue
        rows = [r for r in full_rows if r["strategy"] == "OIS" and float(r["coverage"]) == cov]
        vals = [float(r["ois_minus_random_retained_iou"]) for r in rows]
        area_vals = [float(r["ois_minus_best_area_baseline_iou"]) for r in rows]
        pvals_cov = [float(r["p_random_ge_ois_fdr"]) for r in rows]
        summary_rows.append(
            {
                "coverage": cov,
                "n_strata": len(rows),
                "mean_iou_improvement_over_random": float(np.mean(vals)),
                "min_iou_improvement_over_random": float(np.min(vals)),
                "max_iou_improvement_over_random": float(np.max(vals)),
                "all_ois_above_random": all(v > 0 for v in vals),
                "ois_vs_best_area_min": float(np.min(area_vals)),
                "ois_vs_best_area_wins": sum(v >= 0 for v in area_vals),
                "max_fdr_p_random": float(np.max(pvals_cov)),
            }
        )
    write_csv(OUT_DIR / "iou_h3_risk_coverage_summary_table.csv", summary_rows, list(summary_rows[0].keys()))
    plot_summary(full_rows, OUT_DIR / "figure_iou_h3_risk_coverage.png")

    consistent = all(bool(r["all_ois_above_random"]) for r in summary_rows)
    lines = ["# IoU H3 Risk-Coverage Robustness Analysis", ""]
    for row in summary_rows:
        lines.append(
            f"- Coverage {float(row['coverage']):.1f}: mean retained IoU improvement over random="
            f"{float(row['mean_iou_improvement_over_random']):.4f}, range "
            f"[{float(row['min_iou_improvement_over_random']):.4f}, {float(row['max_iou_improvement_over_random']):.4f}], "
            f"max FDR-adjusted p={float(row['max_fdr_p_random']):.4g}."
        )
    lines.extend(
        [
            "",
            "OIS-based selective rejection also improved retained-set overlap under IoU."
            if consistent
            else "IoU-based risk-coverage results were partially consistent and should be interpreted cautiously.",
            "This analysis is a robustness check. It does not claim mask correction or universal superiority over all non-oracle baselines.",
        ]
    )
    (OUT_DIR / "iou_h3_risk_coverage_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_DIR}")


if __name__ == "__main__":
    main()
