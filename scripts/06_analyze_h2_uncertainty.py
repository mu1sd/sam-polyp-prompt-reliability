import argparse
import itertools
import json
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401

from _bootstrap import add_common_args, load_config
from experiments.metrics.segmentation_metrics import dice
from experiments.utils.io import ensure_dir, load_json, read_image, read_mask
from experiments.utils.visualization import draw_box, overlay_mask


def load_available_models(cfg, out_dir):
    availability_path = out_dir / "model_availability.csv"
    if not availability_path.exists():
        return cfg.get("models", [])
    availability = pd.read_csv(availability_path)
    return availability[availability["available"] == True]["model"].tolist()


def read_pred_mask(path):
    arr = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if arr is None:
        raise FileNotFoundError(path)
    return (arr > 0).astype(np.uint8)


def pairwise_mask_dice(masks):
    if len(masks) < 2:
        return np.nan
    vals = []
    for a, b in itertools.combinations(masks, 2):
        vals.append(dice(a, b))
    return float(np.mean(vals)) if vals else np.nan


def mask_variance_proxy(masks):
    if len(masks) < 2:
        return 0.0
    stack = np.stack([m.astype(np.float32) for m in masks], axis=0)
    return float(stack.var(axis=0).mean())


def area_cv(masks):
    if len(masks) < 2:
        return 0.0
    areas = np.asarray([m.astype(bool).sum() for m in masks], dtype=float)
    return float(areas.std() / (areas.mean() + 1e-8))


def spearman(x, y):
    df = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(df) < 3 or df["x"].nunique() < 2 or df["y"].nunique() < 2:
        return np.nan
    return float(df["x"].corr(df["y"], method="spearman"))


def auroc_from_scores(labels, scores):
    df = pd.DataFrame({"label": labels, "score": scores}).dropna()
    if len(df) == 0 or df["label"].nunique() < 2:
        return np.nan
    pos = df[df.label == 1]["score"].to_numpy()
    neg = df[df.label == 0]["score"].to_numpy()
    wins = 0.0
    total = 0
    for p in pos:
        wins += np.sum(p > neg) + 0.5 * np.sum(p == neg)
        total += len(neg)
    return float(wins / total) if total else np.nan


def save_failure_visuals(rows, prompt_map, h2_dir, max_cases=12):
    vis_dir = ensure_dir(h2_dir / "failure_cases")
    for _, r in rows.head(max_cases).iterrows():
        family_rows = r["family_rows"]
        if not family_rows:
            continue
        worst = sorted(family_rows, key=lambda x: x["dice"] if pd.notna(x["dice"]) else 999)[0]
        prompt = prompt_map.get(worst["prompt_id"])
        if not prompt:
            continue
        try:
            image = read_image(prompt["image_path"])
            gt = read_mask(prompt["mask_path"])
            pred = read_pred_mask(worst["mask_path"])
            panel_gt = overlay_mask(image, gt, color=(0, 255, 0), alpha=0.35)
            panel_pred = overlay_mask(image, pred, color=(255, 0, 0), alpha=0.35)
            panel_both = overlay_mask(panel_gt, pred, color=(255, 0, 0), alpha=0.35)
            if prompt.get("box") is not None:
                panel_both = draw_box(panel_both, prompt["box"], color=(255, 255, 0), thickness=2)
            canvas = np.concatenate([image, panel_gt, panel_pred, panel_both], axis=1)
            label = f"{r['model']} {r['prompt_family']} uncertainty={r['uncertainty_proxy']:.3f} drop={r['dice_drop']:.3f}"
            cv2.putText(canvas, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255, 255, 255), 2, cv2.LINE_AA)
            out_path = vis_dir / f"{r['model']}_{r['prompt_family']}_{r['image_id']}.png"
            cv2.imwrite(str(out_path), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
        except Exception:
            continue
    return vis_dir


def main():
    parser = add_common_args(argparse.ArgumentParser())
    parser.add_argument("--output_dir", default="")
    parser.add_argument("--failure_threshold", type=float, default=0.7)
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(cfg["output_dir"])
    h2_dir = ensure_dir(args.output_dir if args.output_dir else out_dir / "h2")
    prompt_records = load_json(out_dir / "perturbed_prompts.json")
    prompt_map = {p["prompt_id"]: p for p in prompt_records}
    models = load_available_models(cfg, out_dir)

    metric_frames = []
    for model in models:
        path = out_dir / f"metrics_{model}.csv"
        if path.exists():
            metric_frames.append(pd.read_csv(path))
    if not metric_frames:
        raise RuntimeError("No metrics files found for available models.")
    metrics = pd.concat(metric_frames, ignore_index=True)
    metrics = metrics[metrics["model"].isin(models)].copy()

    dice_summary = (
        metrics[metrics["success"] == True]
        .groupby(["model", "prompt_family"], as_index=False)
        .agg(
            dice_mean=("dice", "mean"),
            dice_std=("dice", "std"),
            n=("dice", "count"),
            mean_latency_ms=("inference_time_ms", "mean"),
        )
    )
    dice_summary.to_csv(h2_dir / "h2_dice_mean_std.csv", index=False)

    rows = []
    for (model, image_id, family), g in metrics[(metrics["success"] == True)].groupby(["model", "image_id", "prompt_family"]):
        family_rows = g.to_dict("records")
        masks = []
        valid_rows = []
        for _, r in g.iterrows():
            try:
                masks.append(read_pred_mask(r["mask_path"]))
                valid_rows.append(r.to_dict())
            except Exception:
                continue
        ideal = metrics[(metrics["success"] == True) & (metrics["model"] == model) & (metrics["image_id"] == image_id) & (metrics["prompt_family"] == "ideal_box")]
        ideal_dice = float(ideal["dice"].mean()) if len(ideal) else np.nan
        family_mean_dice = float(g["dice"].mean()) if len(g) else np.nan
        consistency = pairwise_mask_dice(masks)
        variance = mask_variance_proxy(masks)
        area_instability = area_cv(masks)
        uncertainty = (1.0 - consistency if pd.notna(consistency) else 0.0) + 0.5 * area_instability + variance
        rows.append(
            {
                "model": model,
                "image_id": image_id,
                "prompt_family": family,
                "n_prompts": int(len(g)),
                "ideal_dice": ideal_dice,
                "family_mean_dice": family_mean_dice,
                "family_std_dice": float(g["dice"].std()) if len(g) > 1 else 0.0,
                "dice_drop": ideal_dice - family_mean_dice if pd.notna(ideal_dice) and pd.notna(family_mean_dice) else np.nan,
                "prompt_perturbation_consistency": consistency,
                "mask_variance_proxy": variance,
                "area_cv": area_instability,
                "uncertainty_proxy": uncertainty,
                "failure_rate": float((g["dice"] < args.failure_threshold).mean()) if len(g) else np.nan,
                "mean_latency_ms": float(g["inference_time_ms"].mean()) if len(g) else np.nan,
                "family_rows": valid_rows,
            }
        )
    uncertainty_df = pd.DataFrame(rows)
    serializable = uncertainty_df.drop(columns=["family_rows"])
    serializable.to_csv(h2_dir / "h2_prompt_consistency_uncertainty.csv", index=False)

    correlation_rows = []
    for (model, family), g in uncertainty_df.groupby(["model", "prompt_family"]):
        if family == "ideal_box":
            continue
        failure_labels = (g["failure_rate"] > 0).astype(int)
        correlation_rows.append(
            {
                "model": model,
                "prompt_family": family,
                "n_images": int(len(g)),
                "spearman_uncertainty_vs_dice_drop": spearman(g["uncertainty_proxy"], g["dice_drop"]),
                "spearman_consistency_vs_family_dice": spearman(g["prompt_perturbation_consistency"], g["family_mean_dice"]),
                "failure_detection_auroc": auroc_from_scores(failure_labels, g["uncertainty_proxy"]),
                "mean_uncertainty": float(g["uncertainty_proxy"].mean()),
                "mean_dice_drop": float(g["dice_drop"].mean()),
                "mean_failure_rate": float(g["failure_rate"].mean()),
            }
        )
    corr = pd.DataFrame(correlation_rows)
    corr.to_csv(h2_dir / "h2_uncertainty_correlation.csv", index=False)

    cost = (
        uncertainty_df[uncertainty_df["prompt_family"].isin(["ideal_box", "box_shift", "box_scale"])]
        .groupby(["model", "prompt_family"], as_index=False)
        .agg(
            prompts_per_image=("n_prompts", "mean"),
            mean_uncertainty=("uncertainty_proxy", "mean"),
            mean_consistency=("prompt_perturbation_consistency", "mean"),
            mean_dice_drop=("dice_drop", "mean"),
            mean_failure_rate=("failure_rate", "mean"),
            mean_latency_ms=("mean_latency_ms", "mean"),
        )
    )
    cost.to_csv(h2_dir / "h2_uncertainty_cost_tradeoff.csv", index=False)

    failures = uncertainty_df[uncertainty_df["prompt_family"].isin(["box_shift", "box_scale"])].copy()
    failures = failures.sort_values(["uncertainty_proxy", "dice_drop"], ascending=False)
    vis_dir = save_failure_visuals(failures, prompt_map, h2_dir, max_cases=12)

    for family in ["box_shift", "box_scale"]:
        sub = uncertainty_df[uncertainty_df["prompt_family"] == family]
        if len(sub):
            plt.figure(figsize=(6, 4))
            for model, g in sub.groupby("model"):
                plt.scatter(g["uncertainty_proxy"], g["dice_drop"], label=model, alpha=0.75)
            plt.xlabel("Uncertainty proxy")
            plt.ylabel("Dice drop from ideal")
            plt.title(f"Uncertainty vs Dice drop ({family})")
            plt.legend()
            plt.tight_layout()
            plt.savefig(h2_dir / f"figure_uncertainty_vs_dice_drop_{family}.png", dpi=180)
            plt.close()

    supported = bool(len(corr) and corr["spearman_uncertainty_vs_dice_drop"].fillna(0).max() >= 0.4)
    weak = bool(len(corr) and corr["spearman_uncertainty_vs_dice_drop"].fillna(0).max() >= 0.2)
    status = "supported" if supported else ("weakly_supported" if weak else "not_supported")

    lines = [
        "# H2 Summary",
        "",
        f"H2 status: **{status}**",
        "",
        "## Scope",
        f"- Models analyzed: {models}",
        "- MedSAM is skipped because checkpoint is missing.",
        "- EfficientSAM is included with a box-to-two-positive-corner-points approximation; it is not treated as a native box-prompt model.",
        "- This H2 analysis uses output instability under existing box perturbations. It does not run UPCR.",
        "",
        "## Dice Mean/Std",
    ]
    for _, r in dice_summary.iterrows():
        lines.append(
            f"- {r['model']} {r['prompt_family']}: mean={r['dice_mean']:.4f}, std={r['dice_std']:.4f}, n={int(r['n'])}"
        )
    lines += ["", "## Uncertainty Correlation"]
    for _, r in corr.iterrows():
        lines.append(
            f"- {r['model']} {r['prompt_family']}: "
            f"Spearman(U, Dice drop)={r['spearman_uncertainty_vs_dice_drop']:.4f}, "
            f"Spearman(consistency, Dice)={r['spearman_consistency_vs_family_dice']:.4f}, "
            f"failure AUROC={r['failure_detection_auroc']:.4f}, "
            f"mean U={r['mean_uncertainty']:.4f}, mean drop={r['mean_dice_drop']:.4f}"
        )
    lines += [
        "",
        "## Cost Trade-off",
        f"- Table: `{h2_dir / 'h2_uncertainty_cost_tradeoff.csv'}`",
        f"- Failure visualizations: `{vis_dir}`",
        "",
        "## Interpretation",
    ]
    if status == "supported":
        lines.append("- The uncertainty proxy shows a meaningful positive association with prompt-induced Dice drop in at least one perturbation family.")
    elif status == "weakly_supported":
        lines.append("- The uncertainty proxy shows a weak association with Dice drop. This is enough for exploratory H2 follow-up but not a strong claim.")
    else:
        lines.append("- The uncertainty proxy does not reliably explain Dice drop across current models/families. H3/UPCR should not proceed without a stronger H2 signal or fallback uncertainty design.")
    lines += [
        "",
        "## Files",
        "- `h2_dice_mean_std.csv`",
        "- `h2_prompt_consistency_uncertainty.csv`",
        "- `h2_uncertainty_correlation.csv`",
        "- `h2_uncertainty_cost_tradeoff.csv`",
        "- `failure_cases/`",
        "",
        "## Decision",
        "- Do not continue to H3/UPCR automatically.",
    ]
    (h2_dir / "H2_SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"h2_status": status, "models": models, "output_dir": str(h2_dir)}, indent=2))


if __name__ == "__main__":
    main()
