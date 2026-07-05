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
OUT_DIR = RESULTS / "stage_v_metric_robustness" / "iou_h1b"


DATASETS = {
    "kvasir": RESULTS / "kvasir_full",
    "cvc": RESULTS / "cvc_full",
}
MODELS = ["mobilesam", "sam"]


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
    arr = np.asarray(Image.open(path).convert("L"))
    return arr > 0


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


def is_main_perturbation(row: dict[str, str]) -> bool:
    if row.get("prompt_family") == "ideal_box":
        return False
    if row.get("stress_only", "").lower() == "true":
        return False
    if row.get("prompt_type") == "box_scale_1.00":
        return False
    return row.get("prompt_family") in {"box_shift", "box_scale"}


def collect_dataset_iou(dataset: str, dataset_dir: Path) -> list[dict[str, object]]:
    gt_paths = load_gt_paths(dataset_dir)
    gt_cache: dict[str, np.ndarray] = {}
    rows: list[dict[str, object]] = []
    for model in MODELS:
        for row in read_csv(dataset_dir / f"inference_{model}.csv"):
            if row.get("success", "").lower() != "true":
                continue
            if row.get("skipped", "").lower() == "true":
                continue
            image_id = str(row["image_id"])
            if image_id not in gt_cache:
                gt_cache[image_id] = load_mask(gt_paths[image_id])
            pred = load_mask(row["mask_path"])
            metric = iou(pred, gt_cache[image_id])
            rows.append(
                {
                    "dataset": dataset,
                    "image_id": image_id,
                    "model": model,
                    "prompt_family": row["prompt_family"],
                    "prompt_type": row["prompt_type"],
                    "stress_only": row.get("stress_only", ""),
                    "iou": metric,
                }
            )
    return rows


def image_level_values(metric_rows: list[dict[str, object]]) -> list[dict[str, object]]:
    by_image_model: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in metric_rows:
        by_image_model.setdefault((str(row["image_id"]), str(row["model"])), []).append(row)

    image_ids = sorted({str(row["image_id"]) for row in metric_rows})
    out: list[dict[str, object]] = []
    for image_id in image_ids:
        vals: dict[str, float] = {}
        ok = True
        for model in MODELS:
            items = by_image_model.get((image_id, model), [])
            clean = [float(r["iou"]) for r in items if r["prompt_family"] == "ideal_box"]
            perturbed = [float(r["iou"]) for r in items if is_main_perturbation({k: str(v) for k, v in r.items()})]
            if not clean or not perturbed:
                ok = False
                break
            vals[f"{model}_clean"] = float(np.mean(clean))
            vals[f"{model}_perturbed"] = float(np.mean(perturbed))
        if ok:
            out.append(
                {
                    "image_id": image_id,
                    "mobilesam_clean": vals["mobilesam_clean"],
                    "sam_clean": vals["sam_clean"],
                    "mobilesam_perturbed": vals["mobilesam_perturbed"],
                    "sam_perturbed": vals["sam_perturbed"],
                    "clean_diff": vals["mobilesam_clean"] - vals["sam_clean"],
                    "perturbed_diff": vals["mobilesam_perturbed"] - vals["sam_perturbed"],
                    "delta_diff": (vals["mobilesam_perturbed"] - vals["sam_perturbed"])
                    - (vals["mobilesam_clean"] - vals["sam_clean"]),
                }
            )
    return out


def bootstrap_ci(values: np.ndarray, rng: np.random.Generator, n_boot: int) -> tuple[float, float]:
    n = len(values)
    stats = [float(np.mean(values[rng.integers(0, n, n)])) for _ in range(n_boot)]
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def one_sided_sign_flip_p(values: np.ndarray, rng: np.random.Generator, n_perm: int) -> float:
    observed = float(np.mean(values))
    count = 0
    for _ in range(n_perm):
        signs = rng.choice([-1.0, 1.0], size=len(values))
        if float(np.mean(values * signs)) >= observed:
            count += 1
    return float((count + 1) / (n_perm + 1))


def analyze_dataset(dataset: str, image_rows: list[dict[str, object]], n_boot: int, n_perm: int, seed: int) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    clean = np.array([float(r["clean_diff"]) for r in image_rows])
    pert = np.array([float(r["perturbed_diff"]) for r in image_rows])
    delta = np.array([float(r["delta_diff"]) for r in image_rows])
    clean_gap = float(np.mean(clean))
    pert_gap = float(np.mean(pert))
    delta_gap = float(np.mean(delta))
    ci_low, ci_high = bootstrap_ci(delta, rng, n_boot)
    p_value = one_sided_sign_flip_p(delta, rng, n_perm)
    return {
        "dataset": dataset,
        "n_images": len(image_rows),
        "mobilesam_clean_iou": float(np.mean([float(r["mobilesam_clean"]) for r in image_rows])),
        "sam_clean_iou": float(np.mean([float(r["sam_clean"]) for r in image_rows])),
        "clean_iou_gap": clean_gap,
        "mobilesam_perturbed_iou": float(np.mean([float(r["mobilesam_perturbed"]) for r in image_rows])),
        "sam_perturbed_iou": float(np.mean([float(r["sam_perturbed"]) for r in image_rows])),
        "perturbed_iou_gap": pert_gap,
        "iou_gap_delta": delta_gap,
        "iou_gap_delta_ci_low": ci_low,
        "iou_gap_delta_ci_high": ci_high,
        "permutation_p_one_sided": p_value,
        "bootstrap_iterations": n_boot,
        "permutation_iterations": n_perm,
    }


def plot_summary(summary_rows: list[dict[str, object]], path: Path) -> None:
    labels = [str(r["dataset"]) for r in summary_rows]
    clean = [float(r["clean_iou_gap"]) for r in summary_rows]
    pert = [float(r["perturbed_iou_gap"]) for r in summary_rows]
    x = np.arange(len(labels))
    width = 0.34
    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.bar(x - width / 2, clean, width, label="Clean IoU gap", color="#7aa6c2")
    ax.bar(x + width / 2, pert, width, label="Perturbed IoU gap", color="#d28b73")
    for i, r in enumerate(summary_rows):
        ax.plot([x[i] + width / 2, x[i] + width / 2], [float(r["iou_gap_delta_ci_low"]), float(r["iou_gap_delta_ci_high"])], color="black", lw=1)
    ax.axhline(0, color="black", lw=0.8)
    ax.set_xticks(x, labels)
    ax.set_ylabel("MobileSAM - SAM-B IoU gap")
    ax.set_title("IoU robustness check for H1b gap amplification")
    ax.legend(frameon=False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n_boot", type=int, default=1000)
    parser.add_argument("--n_perm", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary_rows = []
    all_metric_rows = []
    for idx, (dataset, dataset_dir) in enumerate(DATASETS.items()):
        metric_rows = collect_dataset_iou(dataset, dataset_dir)
        all_metric_rows.extend(metric_rows)
        image_rows = image_level_values(metric_rows)
        write_csv(
            OUT_DIR / f"{dataset}_iou_image_level_values.csv",
            image_rows,
            [
                "image_id",
                "mobilesam_clean",
                "sam_clean",
                "mobilesam_perturbed",
                "sam_perturbed",
                "clean_diff",
                "perturbed_diff",
                "delta_diff",
            ],
        )
        summary_rows.append(analyze_dataset(dataset, image_rows, args.n_boot, args.n_perm, args.seed + idx))

    write_csv(
        OUT_DIR / "iou_h1b_gap_table.csv",
        summary_rows,
        [
            "dataset",
            "n_images",
            "mobilesam_clean_iou",
            "sam_clean_iou",
            "clean_iou_gap",
            "mobilesam_perturbed_iou",
            "sam_perturbed_iou",
            "perturbed_iou_gap",
            "iou_gap_delta",
            "iou_gap_delta_ci_low",
            "iou_gap_delta_ci_high",
            "permutation_p_one_sided",
            "bootstrap_iterations",
            "permutation_iterations",
        ],
    )
    write_csv(OUT_DIR / "iou_h1b_bootstrap_ci_pvalues.csv", summary_rows, list(summary_rows[0].keys()))
    write_csv(
        OUT_DIR / "iou_prediction_metrics_long.csv",
        all_metric_rows,
        ["dataset", "image_id", "model", "prompt_family", "prompt_type", "stress_only", "iou"],
    )
    plot_summary(summary_rows, OUT_DIR / "figure_iou_h1b_gap_with_ci.png")

    lines = ["# IoU H1b Robustness Analysis", ""]
    for row in summary_rows:
        if float(row["iou_gap_delta"]) > 0 and float(row["iou_gap_delta_ci_low"]) > 0:
            interpretation = "The H1b gap-amplification pattern was consistent under IoU."
        elif float(row["iou_gap_delta"]) > 0:
            interpretation = "The IoU analysis showed directionally consistent but weaker evidence."
        else:
            interpretation = "The H1b finding was Dice-specific and should be interpreted cautiously."
        lines.append(
            f"- {row['dataset']}: clean IoU gap={float(row['clean_iou_gap']):.4f}, "
            f"perturbed IoU gap={float(row['perturbed_iou_gap']):.4f}, "
            f"gap_delta={float(row['iou_gap_delta']):.4f}, "
            f"95% CI [{float(row['iou_gap_delta_ci_low']):.4f}, {float(row['iou_gap_delta_ci_high']):.4f}], "
            f"one-sided permutation p={float(row['permutation_p_one_sided']):.4g}. {interpretation}"
        )
    lines.extend(
        [
            "",
            "Dice remains the primary metric. IoU is reported only as an overlap-metric robustness check and does not change the primary claims.",
        ]
    )
    (OUT_DIR / "iou_h1b_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_DIR}")


if __name__ == "__main__":
    main()
