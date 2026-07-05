import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401

from _bootstrap import add_common_args, load_config
from experiments.metrics.robustness_metrics import clean_dice_ranking, robustness_for_family
from experiments.utils.io import ensure_dir, load_json
from experiments.utils.logger import setup_logger


def _spearman(a, b):
    if len(a) < 2:
        return None
    return float(pd.Series(a).corr(pd.Series(b), method="spearman"))


def _kendall(a, b):
    if len(a) < 2:
        return None
    return float(pd.Series(a).corr(pd.Series(b), method="kendall"))


def _names(is_full):
    prefix = "full_" if is_full else ""
    return {
        "summary": f"{prefix}h1_summary.md" if is_full else "h1_summary.md",
        "comparison": f"{prefix}ranking_comparison.csv" if is_full else "ranking_comparison.csv",
        "clean": f"{prefix}clean_dice_ranking.csv" if is_full else "clean_dice_ranking.csv",
        "shift": f"{prefix}robustness_box_shift.csv" if is_full else "robustness_ranking_box_shift.csv",
        "scale": f"{prefix}robustness_box_scale.csv" if is_full else "robustness_ranking_box_scale.csv",
        "rank_fig": f"{prefix}figure_clean_vs_robustness_rank.png" if is_full else "figure_clean_vs_robustness_rank.png",
        "rho_fig": f"{prefix}figure_dice_vs_rho.png" if is_full else "figure_dice_vs_rho.png",
        "scale_fig": f"{prefix}figure_dice_vs_scale.png" if is_full else "figure_dice_vs_scale.png",
        "paired": f"{prefix}paired_comparison.csv" if is_full else "paired_comparison.csv",
        "bootstrap": f"{prefix}bootstrap_ci.csv" if is_full else "bootstrap_ci.csv",
    }


def _bootstrap_ci(values, n_boot=1000, seed=42):
    values = np.asarray([v for v in values if pd.notna(v)], dtype=float)
    if len(values) == 0:
        return np.nan, np.nan, np.nan, 0
    rng = np.random.default_rng(seed)
    boot = []
    for _ in range(n_boot):
        boot.append(float(np.mean(rng.choice(values, size=len(values), replace=True))))
    return float(np.mean(values)), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)), int(n_boot)


def paired_comparison(metrics, seed=42, model_a="mobilesam", model_b="sam"):
    ok = metrics[(metrics["success"] == True) & metrics["dice"].notna()].copy()
    ok["rho_key"] = ok["rho"].fillna("__NA__").astype(str)
    ok["scale_key"] = ok["scale"].fillna("__NA__").astype(str)
    pivot = ok.pivot_table(
        index=["image_id", "prompt_family", "prompt_type", "rho_key", "scale_key", "stress_only"],
        columns="model",
        values="dice",
        aggfunc="mean",
    ).reset_index()
    if model_a not in pivot.columns or model_b not in pivot.columns:
        return pd.DataFrame(), pd.DataFrame()

    pivot = pivot.dropna(subset=[model_a, model_b]).copy()
    pivot["dice_diff_mobilesam_minus_sam"] = pivot[model_a] - pivot[model_b]
    pivot["mobilesam_win"] = pivot[model_a] > pivot[model_b]
    pivot["sam_win"] = pivot[model_b] > pivot[model_a]

    groups = {
        "all_box": pivot[pivot["prompt_family"].isin(["ideal_box", "box_shift", "box_scale"])],
        "ideal_box": pivot[pivot["prompt_family"] == "ideal_box"],
        "perturbed_box": pivot[pivot["prompt_family"].isin(["box_shift", "box_scale"])],
        "box_shift": pivot[pivot["prompt_family"] == "box_shift"],
        "box_scale": pivot[pivot["prompt_family"] == "box_scale"],
    }
    rows = []
    boot_rows = []
    for name, g in groups.items():
        diffs = g["dice_diff_mobilesam_minus_sam"]
        mean, low, high, n_boot = _bootstrap_ci(diffs, n_boot=1000, seed=seed)
        rows.append(
            {
                "comparison_group": name,
                "n_pairs": int(len(g)),
                "mean_diff_mobilesam_minus_sam": mean,
                "median_diff_mobilesam_minus_sam": float(diffs.median()) if len(g) else np.nan,
                "mobilesam_win_rate": float(g["mobilesam_win"].mean()) if len(g) else np.nan,
                "sam_win_rate": float(g["sam_win"].mean()) if len(g) else np.nan,
            }
        )
        boot_rows.append(
            {
                "comparison_group": name,
                "mean_diff_mobilesam_minus_sam": mean,
                "ci95_low": low,
                "ci95_high": high,
                "n_bootstrap": n_boot,
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(boot_rows)


def context_lines(status, reason, cfg, availability):
    lines = [
        "# H1 Summary",
        "",
        f"H1 status: **{status}**",
        "",
        f"Reason: {reason}",
        "",
        "## Dataset",
        f"- Config image_dir: {cfg.get('image_dir', '')}",
        f"- Config mask_dir: {cfg.get('mask_dir', '')}",
        "",
        "## Models",
    ]
    if len(availability):
        available = availability[availability["available"] == True]["model"].tolist()
        lines.append(f"- Available models: {available}")
        for _, r in availability.iterrows():
            if not bool(r.get("available")):
                lines.append(f"- Unavailable {r['model']}: {r.get('error', '')}")
    else:
        lines.append("- Availability file missing. Run check_model_availability.py.")
    lines += ["", "## Decision", "- Do not continue to H2/H3."]
    return "\n".join(lines) + "\n"


def main():
    parser = add_common_args(argparse.ArgumentParser())
    parser.add_argument("--output_dir", default="")
    args = parser.parse_args()

    cfg = load_config(args.config)
    out_dir = Path(cfg["output_dir"])
    h1_dir = ensure_dir(args.output_dir if args.output_dir else out_dir / "h1")
    is_full = bool(args.output_dir)
    names = _names(is_full)
    logger = setup_logger(out_dir / "logs" / "05_h1_ranking.log")
    availability_path = out_dir / "model_availability.csv"
    availability = pd.read_csv(availability_path) if availability_path.exists() else pd.DataFrame()

    frames = []
    for model in cfg.get("models", []):
        path = out_dir / f"metrics_{model}.csv"
        if path.exists():
            frames.append(pd.read_csv(path))
        else:
            logger.warning("Missing metrics for model %s", model)
    if not frames:
        summary = context_lines("not_evaluable", "No metrics CSV files were found.", cfg, availability)
        (h1_dir / names["summary"]).write_text(summary, encoding="utf-8")
        return

    metrics = pd.concat(frames, ignore_index=True)
    if metrics["success"].fillna(False).sum() == 0:
        summary = context_lines("not_evaluable", "No successful model predictions were available.", cfg, availability)
        (h1_dir / names["summary"]).write_text(summary, encoding="utf-8")
        return

    clean = clean_dice_ranking(metrics)
    clean.to_csv(h1_dir / names["clean"], index=False)

    comparisons = []
    for family, out_name in [("box_shift", names["shift"]), ("box_scale", names["scale"])]:
        rob = robustness_for_family(metrics, family, main_rhos=cfg.get("main_rhos"))
        rob.to_csv(h1_dir / out_name, index=False)
        merged = clean.merge(rob, on="model", how="inner")
        if len(merged):
            merged["prompt_family"] = family
            comparisons.append(merged)
    comp = pd.concat(comparisons, ignore_index=True) if comparisons else pd.DataFrame()
    comp.to_csv(h1_dir / names["comparison"], index=False)

    paired, boot = paired_comparison(metrics, seed=cfg.get("seed", 42))
    paired.to_csv(h1_dir / names["paired"], index=False)
    boot.to_csv(h1_dir / names["bootstrap"], index=False)

    supported_signal = False
    weak_signal = False
    lines = ["# H1 Summary", ""]
    if len(comp):
        for family, g in comp.groupby("prompt_family"):
            sp = _spearman(g["clean_rank"], g["robustness_rank"])
            kt = _kendall(g["clean_rank"], g["robustness_rank"])
            inversion = any(g["clean_rank"] != g["robustness_rank"])
            close_flip = False
            if len(g) >= 2:
                vals = g.sort_values("clean_rank")
                for i in range(len(vals)):
                    for j in range(i + 1, len(vals)):
                        close_clean = abs(vals.iloc[i]["clean_dice"] - vals.iloc[j]["clean_dice"]) <= 0.03
                        rank_flip = vals.iloc[i]["robustness_rank"] != vals.iloc[j]["robustness_rank"]
                        if close_clean and rank_flip:
                            close_flip = True
            fam_support = (sp is not None and sp < 0.7) or close_flip
            fam_weak = inversion and not fam_support
            supported_signal = supported_signal or fam_support
            weak_signal = weak_signal or fam_weak
            lines += [
                f"## {family}",
                f"- Spearman clean-vs-robustness rank: {sp}",
                f"- Kendall tau clean-vs-robustness rank: {kt}",
                f"- Any rank inversion: {inversion}",
                f"- Close-clean-Dice flip (<=0.03): {close_flip}",
                f"- Preliminary H1 support signal for this family: {fam_support}",
                f"- Weak mismatch for this family: {fam_weak}",
                "",
            ]

        try:
            pivot = comp[comp.prompt_family == "box_shift"]
            plt.figure(figsize=(6, 4))
            plt.scatter(pivot["clean_rank"], pivot["robustness_rank"])
            for _, r in pivot.iterrows():
                plt.text(r["clean_rank"], r["robustness_rank"], r["model"])
            plt.xlabel("Clean Dice rank")
            plt.ylabel("Robustness rank")
            plt.title("Clean vs robustness rank")
            plt.tight_layout()
            plt.savefig(h1_dir / names["rank_fig"], dpi=180)
            plt.close()
        except Exception as exc:
            logger.warning("Rank figure failed: %s", exc)

        for family, xcol, fname in [("box_shift", "rho", names["rho_fig"]), ("box_scale", "scale", names["scale_fig"])]:
            sub = metrics[(metrics.prompt_family == family) & (metrics.success == True) & (metrics.stress_only == False)]
            if len(sub):
                plt.figure(figsize=(6, 4))
                for model, g in sub.groupby("model"):
                    by = g.groupby(xcol)["dice"].mean().reset_index()
                    plt.plot(by[xcol], by["dice"], marker="o", label=model)
                plt.xlabel(xcol)
                plt.ylabel("Dice")
                plt.title(f"Dice vs {xcol}")
                plt.legend()
                plt.tight_layout()
                plt.savefig(h1_dir / fname, dpi=180)
                plt.close()
    else:
        lines.append("Status: not evaluated. No valid robustness comparison could be computed.")

    successful_models = metrics[metrics["success"] == True]["model"].dropna().unique().tolist()
    successful_images = metrics[metrics["success"] == True]["image_id"].dropna().unique().tolist()
    limited_model_count = len(successful_models) < 3
    small_sample = len(successful_images) < 50
    downgrade = limited_model_count or small_sample
    if supported_signal and downgrade:
        status = "weakly_supported"
    elif supported_signal:
        status = "supported"
    elif weak_signal:
        status = "weakly_supported"
    else:
        status = "not_supported"

    lines += [
        "## Overall",
        f"- H1 status: {status}",
        f"- Preliminary H1 support signal: {supported_signal}",
        f"- Successful models: {successful_models}",
        f"- Successful image count: {len(successful_images)}",
        f"- Limited-model downgrade applied: {limited_model_count}",
        f"- Small-sample downgrade applied: {small_sample}",
        "",
        "## Paired Comparison",
    ]
    if len(paired):
        for _, r in paired.iterrows():
            lines.append(
                f"- {r['comparison_group']}: n={int(r['n_pairs'])}, "
                f"mean diff MobileSAM-SAM={r['mean_diff_mobilesam_minus_sam']:.4f}, "
                f"median diff={r['median_diff_mobilesam_minus_sam']:.4f}, "
                f"MobileSAM win rate={r['mobilesam_win_rate']:.3f}, "
                f"SAM win rate={r['sam_win_rate']:.3f}"
            )
    if len(boot):
        lines += ["", "## Bootstrap 95% CI"]
        for _, r in boot.iterrows():
            lines.append(
                f"- {r['comparison_group']}: mean diff={r['mean_diff_mobilesam_minus_sam']:.4f}, "
                f"95% CI [{r['ci95_low']:.4f}, {r['ci95_high']:.4f}], "
                f"n_bootstrap={int(r['n_bootstrap'])}"
            )
    lines += [
        "",
        "## Decision",
        "- Do not continue to H2/H3 in this script.",
        "- If the full pilot remains weakly_supported or supported, the next recommended stage is H2 uncertainty, but it should be started only after explicit approval.",
    ]
    (h1_dir / names["summary"]).write_text("\n".join(lines), encoding="utf-8")
    logger.info("H1 status: %s", status)


if __name__ == "__main__":
    main()
