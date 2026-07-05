import argparse
import itertools
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401

from experiments.metrics.segmentation_metrics import dice


def read_mask(path):
    arr = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if arr is None:
        raise FileNotFoundError(path)
    return (arr > 0).astype(np.uint8)


def pairwise_dice(masks):
    vals = [dice(a, b) for a, b in itertools.combinations(masks, 2)]
    return float(np.mean(vals)) if vals else np.nan


def auroc(labels, scores):
    df = pd.DataFrame({"label": labels, "score": scores}).dropna()
    if len(df) == 0 or df["label"].nunique() < 2 or df["score"].nunique() < 2:
        return np.nan
    pos = df[df.label == 1]["score"].to_numpy()
    neg = df[df.label == 0]["score"].to_numpy()
    wins = 0.0
    total = 0
    for p in pos:
        wins += np.sum(p > neg) + 0.5 * np.sum(p == neg)
        total += len(neg)
    return float(wins / total) if total else np.nan


def average_precision(labels, scores):
    df = pd.DataFrame({"label": labels, "score": scores}).dropna().sort_values("score", ascending=False)
    if len(df) == 0 or df["label"].sum() == 0:
        return np.nan
    tp = df["label"].cumsum()
    precision = tp / np.arange(1, len(df) + 1)
    return float((precision * df["label"]).sum() / df["label"].sum())


def precision_recall_points(labels, scores):
    df = pd.DataFrame({"label": labels, "score": scores}).dropna().sort_values("score", ascending=False)
    if len(df) == 0 or df["label"].sum() == 0:
        return np.asarray([]), np.asarray([])
    tp = df["label"].cumsum().to_numpy(dtype=float)
    fp = (1 - df["label"]).cumsum().to_numpy(dtype=float)
    precision = tp / np.maximum(tp + fp, 1e-8)
    recall = tp / max(float(df["label"].sum()), 1e-8)
    return recall, precision


def spearman(x, y):
    df = pd.DataFrame({"x": x, "y": y}).dropna()
    if len(df) < 3 or df["x"].nunique() < 2 or df["y"].nunique() < 2:
        return np.nan
    return float(df["x"].corr(df["y"], method="spearman"))


def severity_score(g):
    if g["prompt_family"].iloc[0] == "box_shift":
        return float(g["rho"].fillna(0).astype(float).mean())
    scale = g["scale"].fillna(1).astype(float)
    return float((scale - 1.0).abs().mean())


def image_level(metrics):
    rows = []
    for (model, image_id, family), g in metrics.groupby(["model", "image_id", "prompt_family"]):
        if family == "ideal_box":
            continue
        g = g[(g["success"] == True) & g["dice"].notna()].copy()
        if len(g) < 2:
            continue
        masks = []
        for p in g["mask_path"]:
            try:
                masks.append(read_mask(p))
            except Exception:
                pass
        if len(masks) < 2:
            continue
        areas = np.asarray([m.sum() for m in masks], dtype=float)
        consistency = pairwise_dice(masks)
        variance = float(np.stack([m.astype(float) for m in masks]).var(axis=0).mean())
        area_cv = float(areas.std() / (areas.mean() + 1e-8))
        uncertainty = (1 - consistency) + 0.5 * area_cv + variance
        rows.append(
            {
                "model": model,
                "image_id": image_id,
                "prompt_family": family,
                "family_mean_dice": float(g["dice"].mean()),
                "family_std_dice": float(g["dice"].std()),
                "uncertainty_proxy": uncertainty,
                "pairwise_consistency": consistency,
                "mask_variance_proxy": variance,
                "area_cv": area_cv,
                "predicted_mask_area": float(areas.mean()),
                "area_instability": area_cv,
                "severity_score": severity_score(g),
                "n_prompts": int(len(g)),
            }
        )
    return pd.DataFrame(rows)


def bootstrap_metric(df, score_col, threshold, metric_fn, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    labels_all = (df["family_mean_dice"].to_numpy(dtype=float) < threshold).astype(int)
    scores_all = df[score_col].to_numpy(dtype=float)
    n = len(df)
    vals = []
    for _ in range(int(n_boot)):
        idx = rng.integers(0, n, size=n)
        vals.append(metric_fn(labels_all[idx], scores_all[idx]))
    arr = np.asarray(vals, dtype=float)
    return float(np.nanpercentile(arr, 2.5)), float(np.nanpercentile(arr, 97.5))


def analyze(df, thresholds, n_boot, seed):
    rows = []
    rng = np.random.default_rng(seed)
    df = df.copy()
    df["random_score"] = rng.random(len(df))
    score_cols = {
        "uncertainty_proxy": "uncertainty_proxy",
        "random": "random_score",
        "severity": "severity_score",
        "predicted_mask_area": "predicted_mask_area",
        "area_instability": "area_instability",
    }
    for threshold in thresholds:
        for (model, family), g in df.groupby(["model", "prompt_family"]):
            labels = (g["family_mean_dice"] < threshold).astype(int)
            prevalence = float(labels.mean())
            for name, col in score_cols.items():
                auc = auroc(labels, g[col])
                ap = average_precision(labels, g[col])
                try:
                    lo, hi = bootstrap_metric(g, col, threshold, auroc, n_boot=n_boot, seed=seed)
                except Exception:
                    lo, hi = np.nan, np.nan
                rows.append(
                    {
                        "model": model,
                        "prompt_family": family,
                        "failure_threshold": threshold,
                        "score": name,
                        "n_images": int(len(g)),
                        "failure_prevalence": prevalence,
                        "AUROC": auc,
                        "AUROC_ci_low": lo,
                        "AUROC_ci_high": hi,
                        "PR_AUC": ap,
                        "spearman_score_vs_dice": spearman(g[col], -g["family_mean_dice"]),
                    }
                )
    return pd.DataFrame(rows)


def status_from_results(res):
    primary = res[(res["failure_threshold"] == 0.7) & (res["score"].isin(["uncertainty_proxy", "random", "severity"]))]
    verdicts = []
    for (model, family), g in primary.groupby(["model", "prompt_family"]):
        u = g[g["score"] == "uncertainty_proxy"]["AUROC"]
        r = g[g["score"] == "random"]["AUROC"]
        s = g[g["score"] == "severity"]["AUROC"]
        if len(u) and len(r):
            uval = float(u.iloc[0])
            rval = float(r.iloc[0]) if len(r) else np.nan
            sval = float(s.iloc[0]) if len(s) else np.nan
            if uval > rval + 0.05 and (np.isnan(sval) or uval >= sval - 0.03):
                verdicts.append("supported")
            elif uval > rval:
                verdicts.append("weakly_supported")
            else:
                verdicts.append("not_supported")
    if any(v == "supported" for v in verdicts):
        return "supported"
    if any(v == "weakly_supported" for v in verdicts):
        return "weakly_supported"
    return "not_supported"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics", nargs="+", required=True)
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0.7, 0.6, 0.8])
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics = pd.concat([pd.read_csv(p) for p in args.metrics], ignore_index=True)
    metrics = metrics[metrics["prompt_family"].isin(["box_shift", "box_scale"])]
    df = image_level(metrics)
    df.to_csv(out_dir / "h2_image_level_values.csv", index=False)
    res = analyze(df, args.thresholds, args.bootstrap, args.seed)
    res.to_csv(out_dir / "h2_failure_detection_with_ci.csv", index=False)
    baseline = res[res["failure_threshold"] == 0.7].copy()
    baseline.to_csv(out_dir / "h2_baseline_comparison.csv", index=False)

    primary = baseline[baseline["score"].isin(["uncertainty_proxy", "random", "severity"])]
    plt.figure(figsize=(8, 4))
    labels = []
    vals = []
    lows = []
    highs = []
    for _, r in primary.iterrows():
        labels.append(f"{r['model']}\n{r['prompt_family']}\n{r['score']}")
        vals.append(r["AUROC"])
        lows.append(r["AUROC"] - r["AUROC_ci_low"])
        highs.append(r["AUROC_ci_high"] - r["AUROC"])
    if vals:
        plt.bar(range(len(vals)), vals, yerr=[lows, highs], capsize=2)
        plt.xticks(range(len(vals)), labels, rotation=45, ha="right", fontsize=7)
        plt.ylim(0, 1.05)
        plt.ylabel("AUROC")
        plt.tight_layout()
        plt.savefig(out_dir / "figure_h2_auroc_ci.png", dpi=180)
        plt.close()

    plt.figure(figsize=(6, 4))
    for (model, family), g in df.groupby(["model", "prompt_family"]):
        plt.scatter(g["uncertainty_proxy"], g["family_mean_dice"], label=f"{model}-{family}", alpha=0.7)
    plt.xlabel("Uncertainty proxy")
    plt.ylabel("Mean perturbed Dice")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "figure_uncertainty_vs_dice.png", dpi=180)
    plt.close()

    plt.figure(figsize=(6, 4))
    for (model, family), g in df.groupby(["model", "prompt_family"]):
        labels = (g["family_mean_dice"] < 0.7).astype(int)
        recall, precision = precision_recall_points(labels, g["uncertainty_proxy"])
        if len(recall):
            plt.plot(recall, precision, marker=".", label=f"{model}-{family}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Failure detection PR curve (Dice < 0.7)")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "figure_h2_pr_curve.png", dpi=180)
    plt.close()

    status = status_from_results(res)
    lines = [
        "# H2 Image-Level Summary",
        "",
        f"H2 status: **{status}**",
        "",
        "This analysis uses image-level rows, not raw image-prompt pairs, for final AUROC and bootstrap summaries.",
        "",
        "## Primary threshold",
        "- Dice < 0.7",
        "",
        "## Files",
        "- `h2_image_level_values.csv`",
        "- `h2_failure_detection_with_ci.csv`",
        "- `h2_baseline_comparison.csv`",
        "- `figure_h2_auroc_ci.png`",
        "- `figure_h2_pr_curve.png`",
        "- `figure_uncertainty_vs_dice.png`",
    ]
    (out_dir / "h2_image_level_summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"H2 status: {status}")


if __name__ == "__main__":
    main()
