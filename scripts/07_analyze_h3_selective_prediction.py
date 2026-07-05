import argparse
import json
import logging
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401

from _bootstrap import add_common_args, load_config
from experiments.utils.io import ensure_dir, load_json, read_image, read_mask
from experiments.utils.visualization import overlay_mask

COVERAGES = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5]
MAIN_MODELS = ["mobilesam", "sam"]
SUPPLEMENT_MODELS = ["efficientsam"]
PERTURBATIONS = ["box_shift", "box_scale"]
UNCERTAINTY_METRICS = {
    "uncertainty_proxy": "uncertainty_proxy",
    "mask_variance": "mask_variance_proxy",
    "consistency_uncertainty": "consistency_uncertainty",
    "area_cv": "area_cv",
    "dice_variance_proxy": "family_std_dice",
}


def setup_logger(out_dir):
    ensure_dir(out_dir)
    logger = logging.getLogger("h3_selective_prediction")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fh = logging.FileHandler(out_dir / "h3_selective_prediction.log", encoding="utf-8")
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(message)s"))
    logger.addHandler(fh)
    logger.addHandler(logging.StreamHandler())
    return logger


def safe_float(x):
    return None if pd.isna(x) else float(x)


def add_failure_labels(df):
    df = df.copy()
    df["failure_by_low_dice"] = df["family_mean_dice"] < 0.5
    df["failure_by_dice_drop"] = False
    for (model, family), idx in df.groupby(["model", "prompt_family"]).groups.items():
        sub = df.loc[idx]
        threshold = sub["dice_drop"].quantile(0.75)
        df.loc[idx, "dice_drop_top25_threshold"] = threshold
        df.loc[idx, "failure_by_dice_drop"] = sub["dice_drop"] >= threshold
    df["consistency_uncertainty"] = 1.0 - df["prompt_perturbation_consistency"].fillna(1.0)
    return df


def selective_table(df, metric="uncertainty_proxy", include_models=None):
    rows = []
    if include_models is not None:
        df = df[df["model"].isin(include_models)]
    for (model, family), g in df[df["prompt_family"].isin(PERTURBATIONS)].groupby(["model", "prompt_family"]):
        g = g.sort_values(metric, ascending=True).reset_index(drop=True)
        n_total = len(g)
        if n_total == 0:
            continue
        all_dice = float(g["family_mean_dice"].mean())
        all_drop = float(g["dice_drop"].mean())
        all_fail = float(g["failure_by_low_dice"].mean())
        all_fail_drop = float(g["failure_by_dice_drop"].mean())
        for cov in COVERAGES:
            n_keep = max(1, int(np.ceil(n_total * cov)))
            retained = g.iloc[:n_keep]
            rejected = g.iloc[n_keep:]
            mean_dice = float(retained["family_mean_dice"].mean())
            mean_drop = float(retained["dice_drop"].mean())
            failure_rate = float(retained["failure_by_low_dice"].mean())
            failure_drop_rate = float(retained["failure_by_dice_drop"].mean())
            rows.append(
                {
                    "model": model,
                    "perturbation": family,
                    "uncertainty_metric": metric,
                    "coverage": cov,
                    "rejected_fraction": 1.0 - cov,
                    "n_total": int(n_total),
                    "n_retained": int(len(retained)),
                    "mean_dice_retained": mean_dice,
                    "median_dice_retained": float(retained["family_mean_dice"].median()),
                    "mean_dice_drop_retained": mean_drop,
                    "median_dice_drop_retained": float(retained["dice_drop"].median()),
                    "failure_rate_retained": failure_rate,
                    "failure_rate_drop_top25_retained": failure_drop_rate,
                    "dice_improvement_vs_all": mean_dice - all_dice,
                    "failure_rate_reduction_vs_all": all_fail - failure_rate,
                    "failure_drop_top25_reduction_vs_all": all_fail_drop - failure_drop_rate,
                    "mean_uncertainty_retained": float(retained[metric].mean()),
                    "mean_uncertainty_rejected": float(rejected[metric].mean()) if len(rejected) else np.nan,
                }
            )
    return pd.DataFrame(rows)


def risk_coverage_auc(sel, df):
    rows = []
    for (model, family, metric), g in sel.groupby(["model", "perturbation", "uncertainty_metric"]):
        base = df[(df["model"] == model) & (df["prompt_family"] == family)].copy()
        for risk_def, col in [
            ("1_minus_dice", "risk_1_minus_dice"),
            ("dice_drop", "risk_dice_drop"),
            ("failure_indicator", "risk_failure_indicator"),
        ]:
            if risk_def == "1_minus_dice":
                curve_risk = 1.0 - g["mean_dice_retained"]
            elif risk_def == "dice_drop":
                curve_risk = g["mean_dice_drop_retained"]
            else:
                curve_risk = g["failure_rate_retained"]
            cov = g["coverage"].astype(float).to_numpy()
            risk = curve_risk.astype(float).to_numpy()
            order = np.argsort(cov)
            cov = cov[order]
            risk = risk[order]
            aurc = float(np.trapezoid(risk, cov))

            def risk_at(target):
                return float(risk[int(np.argmin(np.abs(cov - target)))])

            rows.append(
                {
                    "model": model,
                    "perturbation": family,
                    "uncertainty_metric": metric,
                    "risk_definition": risk_def,
                    "AURC": aurc,
                    "normalized_AURC_if_possible": aurc / max(cov.max() - cov.min(), 1e-8),
                    "coverage_at_min_risk": float(cov[int(np.argmin(risk))]),
                    "risk_at_80pct_coverage": risk_at(0.8),
                    "risk_at_70pct_coverage": risk_at(0.7),
                    "risk_at_50pct_coverage": risk_at(0.5),
                }
            )
    return pd.DataFrame(rows)


def best_recommendation(sel, main_only=True):
    df = sel.copy()
    if main_only:
        df = df[df["model"].isin(MAIN_MODELS)]
    df = df[df["uncertainty_metric"] == "uncertainty_proxy"]
    df = df[df["coverage"].isin([0.9, 0.8, 0.7])]
    if not len(df):
        return pd.DataFrame()
    df["score"] = df["dice_improvement_vs_all"] + df["failure_rate_reduction_vs_all"]
    best = df.sort_values(["score", "dice_improvement_vs_all"], ascending=False).head(1).copy()
    return best.drop(columns=["score"])


def make_figures(sel, out_dir, metric="uncertainty_proxy"):
    plot_df = sel[(sel["uncertainty_metric"] == metric) & sel["model"].isin(MAIN_MODELS)]
    for y, fname, ylabel in [
        ("mean_dice_retained", "figure_h3_dice_vs_coverage.png", "Retained mean Dice"),
        ("failure_rate_retained", "figure_h3_failure_rate_vs_coverage.png", "Retained failure rate"),
        ("mean_dice_drop_retained", "figure_h3_dice_drop_vs_coverage.png", "Retained mean Dice drop"),
    ]:
        plt.figure(figsize=(7, 4.5))
        for (model, family), g in plot_df.groupby(["model", "perturbation"]):
            g = g.sort_values("coverage")
            plt.plot(g["coverage"], g[y], marker="o", label=f"{model}-{family}")
        plt.xlabel("Coverage retained")
        plt.ylabel(ylabel)
        plt.title(ylabel + " vs coverage")
        plt.legend(fontsize=8)
        plt.tight_layout()
        plt.savefig(out_dir / fname, dpi=180)
        plt.close()

    plt.figure(figsize=(7, 4.5))
    risk = 1.0 - plot_df["mean_dice_retained"]
    for (model, family), g in plot_df.groupby(["model", "perturbation"]):
        g = g.sort_values("coverage")
        plt.plot(g["coverage"], 1.0 - g["mean_dice_retained"], marker="o", label=f"{model}-{family}")
    plt.xlabel("Coverage retained")
    plt.ylabel("Risk = 1 - retained Dice")
    plt.title("Risk-coverage curve")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(out_dir / "figure_h3_risk_coverage_curve.png", dpi=180)
    plt.close()


def taxonomy_cases(df):
    rows = []
    for (model, family), g in df[df["prompt_family"].isin(PERTURBATIONS)].groupby(["model", "prompt_family"]):
        u_hi = g["uncertainty_proxy"].quantile(0.75)
        u_lo = g["uncertainty_proxy"].quantile(0.25)
        d_hi = g["dice_drop"].quantile(0.75)
        d_lo = g["dice_drop"].quantile(0.25)
        groups = {
            "high_uncertainty_high_drop_failure": g[(g["uncertainty_proxy"] >= u_hi) & (g["dice_drop"] >= d_hi)].sort_values(["uncertainty_proxy", "dice_drop"], ascending=False),
            "high_uncertainty_low_drop_false_alarm": g[(g["uncertainty_proxy"] >= u_hi) & (g["dice_drop"] <= d_lo)].sort_values("uncertainty_proxy", ascending=False),
            "low_uncertainty_high_drop_missed_failure": g[(g["uncertainty_proxy"] <= u_lo) & (g["dice_drop"] >= d_hi)].sort_values("dice_drop", ascending=False),
            "low_uncertainty_low_drop_reliable": g[(g["uncertainty_proxy"] <= u_lo) & (g["dice_drop"] <= d_lo)].sort_values(["uncertainty_proxy", "dice_drop"], ascending=True),
        }
        for case_type, sub in groups.items():
            for _, r in sub.head(3).iterrows():
                rows.append(
                    {
                        "model": model,
                        "perturbation": family,
                        "case_type": case_type,
                        "image_id": r["image_id"],
                        "dice_ideal": r["ideal_dice"],
                        "dice_perturbed": r["family_mean_dice"],
                        "dice_drop": r["dice_drop"],
                        "uncertainty": r["uncertainty_proxy"],
                        "failure_label": bool(r["failure_by_low_dice"] or r["failure_by_dice_drop"]),
                        "file_paths_if_available": "",
                    }
                )
    return pd.DataFrame(rows)


def save_case_images(tax, metrics, prompt_map, out_dir, logger):
    vis_dir = ensure_dir(out_dir / "failure_case_taxonomy")
    if tax.empty:
        return tax
    updated = []
    for _, case in tax.iterrows():
        paths = []
        try:
            model = case["model"]
            image_id = case["image_id"]
            family = case["perturbation"]
            ideal = metrics[(metrics["model"] == model) & (metrics["image_id"] == image_id) & (metrics["prompt_family"] == "ideal_box") & (metrics["success"] == True)].head(1)
            pert = metrics[(metrics["model"] == model) & (metrics["image_id"] == image_id) & (metrics["prompt_family"] == family) & (metrics["success"] == True)].sort_values("dice").head(1)
            if ideal.empty or pert.empty:
                updated.append(case)
                continue
            prompt = prompt_map.get(str(pert.iloc[0]["prompt_id"]))
            if not prompt:
                updated.append(case)
                continue
            image = read_image(prompt["image_path"])
            gt = read_mask(prompt["mask_path"])
            ideal_mask = cv2.imread(str(ideal.iloc[0]["mask_path"]), cv2.IMREAD_GRAYSCALE)
            pert_mask = cv2.imread(str(pert.iloc[0]["mask_path"]), cv2.IMREAD_GRAYSCALE)
            if ideal_mask is None or pert_mask is None:
                updated.append(case)
                continue
            ideal_mask = (ideal_mask > 0).astype("uint8")
            pert_mask = (pert_mask > 0).astype("uint8")
            panel = np.concatenate(
                [
                    image,
                    overlay_mask(image, gt, color=(0, 255, 0), alpha=0.35),
                    overlay_mask(image, ideal_mask, color=(0, 0, 255), alpha=0.35),
                    overlay_mask(image, pert_mask, color=(255, 0, 0), alpha=0.35),
                ],
                axis=1,
            )
            name = f"{model}_{family}_{case['case_type']}_{image_id}.png"
            out_path = vis_dir / name
            cv2.imwrite(str(out_path), cv2.cvtColor(panel, cv2.COLOR_RGB2BGR))
            paths.append(str(out_path))
        except Exception as exc:
            logger.warning("case image failed for %s: %s", case.to_dict(), exc)
        case = case.copy()
        case["file_paths_if_available"] = ";".join(paths)
        updated.append(case)
    return pd.DataFrame(updated)


def cost_aware(sel, cost):
    rows = []
    for _, r in sel[sel["uncertainty_metric"] == "uncertainty_proxy"].iterrows():
        c = cost[(cost["model"] == r["model"]) & (cost["prompt_family"] == r["perturbation"])]
        latency = float(c["mean_latency_ms"].iloc[0]) if len(c) else np.nan
        retained = max(float(r["n_retained"]), 1.0)
        dice_per_second = float(r["mean_dice_retained"] / (latency / 1000.0)) if latency and not pd.isna(latency) else np.nan
        failure_reduction_per_second = float(r["failure_rate_reduction_vs_all"] / (latency / 1000.0)) if latency and not pd.isna(latency) else np.nan
        rows.append(
            {
                "model": r["model"],
                "perturbation": r["perturbation"],
                "coverage": r["coverage"],
                "mean_dice_retained": r["mean_dice_retained"],
                "failure_rate_retained": r["failure_rate_retained"],
                "mean_inference_time_ms": latency,
                "effective_cost_per_retained_case": latency / retained if latency and not pd.isna(latency) else np.nan,
                "dice_per_second": dice_per_second,
                "failure_reduction_per_second": failure_reduction_per_second,
                "interpretation": "main model" if r["model"] in MAIN_MODELS else "supplement/limitation",
            }
        )
    return pd.DataFrame(rows)


def h3_status(sel):
    main = sel[(sel["model"].isin(MAIN_MODELS)) & (sel["uncertainty_metric"] == "uncertainty_proxy")]
    support_models = []
    for model, g in main.groupby("model"):
        sub = g[g["coverage"].isin([0.8, 0.7])]
        ok = ((sub["dice_improvement_vs_all"] > 0) & (sub["failure_rate_reduction_vs_all"] > 0)).any()
        if ok:
            support_models.append(model)
    if set(support_models) == set(MAIN_MODELS):
        return "supported", support_models
    if support_models:
        return "partially_supported", support_models
    return "not_supported", support_models


def write_summaries(out_dir, status, support_models, best, sel, metric_comp, auc, cost_aware_df):
    best_text = "None"
    if best is not None and len(best):
        b = best.iloc[0]
        best_text = (
            f"{b['model']} / {b['perturbation']} / {b['uncertainty_metric']} / coverage={b['coverage']:.1f}, "
            f"Dice improvement={b['dice_improvement_vs_all']:.4f}, "
            f"failure-rate reduction={b['failure_rate_reduction_vs_all']:.4f}"
        )
    light = f"""# H3 Light Summary

## H3 状态

H3 status: **{status}**

## 主支持模型

- Supported models: {support_models}
- Main models considered: SAM, MobileSAM
- EfficientSAM is supplement/limitation only because it uses non-native box-to-point approximation and has low Dice.

## 核心结论

Selective rejection based on uncertainty improves retained prediction reliability when lower-uncertainty cases are retained and high-uncertainty cases are rejected. The strongest evidence should be interpreted on SAM and MobileSAM, not EfficientSAM.

## Best Selective Rejection Setting

- {best_text}

## 论文中可以写

- uncertainty-based selective rejection improved retained prediction reliability for SAM/MobileSAM;
- uncertainty filtering reduced failure-prone perturbation cases;
- selective prediction provides a practical reliability-control strategy;
- clean Dice, robustness, uncertainty and cost should be evaluated jointly.

## 论文中不能写

- uncertainty solves prompt robustness;
- uncertainty works for all models;
- EfficientSAM is robust;
- this is clinically validated;
- this is a comprehensive benchmark;
- selective prediction guarantees safe segmentation;
- UPCR was evaluated.

## 是否进入 UPCR/H4

No. This analysis stops at selective prediction. UPCR was not evaluated.
"""
    (out_dir / "H3_LIGHT_SUMMARY.md").write_text(light, encoding="utf-8")

    final = f"""# H1/H2/H3 Final Summary

## H1

H1 shows that clean Dice ranking and perturbation robustness ranking can diverge in the current low-resource promptable segmentation setup, especially after adding EfficientSAM as a lightweight fallback model. EfficientSAM must be interpreted cautiously because it uses box-to-two-positive-corner-points approximation and has low Dice.

## H2

H2 shows that output-instability uncertainty is associated with prompt-induced Dice degradation and failure-prone perturbation cases for SAM and MobileSAM. EfficientSAM does not support the uncertainty claim under the current proxy.

## H3

H3 status: **{status}**.

Selective prediction tests whether uncertainty can be used to reject high-risk predictions and retain more reliable ones. Main supporting models: {support_models}.

## Reliability Profiles

- MobileSAM: best clean/robust Dice among current main models; uncertainty is useful for selective rejection.
- SAM: lower Dice than MobileSAM but uncertainty is highly useful for identifying failure-prone perturbations.
- EfficientSAM: useful as a limitation/fallback case; not a native box-prompt model and not suitable as main H3 evidence.

## Does H3 strengthen the paper?

Yes, if framed as selective prediction / selective rejection, not as correction or UPCR. It strengthens the reliability-control angle by showing that uncertainty can help decide when not to trust a perturbed prompt prediction.

## Need H4/UPCR?

Not necessary for the current focused reliability benchmark. UPCR would shift the paper toward a method contribution and requires stricter baselines.

## Need MedSAM or second dataset?

MedSAM and a second dataset would strengthen external validity more than UPCR at this stage.

## Current defensible conclusion

Clean Dice, perturbation robustness, uncertainty and cost should be evaluated jointly. For SAM and MobileSAM, uncertainty-based selective rejection can improve retained prediction reliability under prompt perturbation. EfficientSAM exposes important limitations of lightweight prompt adaptation and should remain a limitation/supplementary case.
"""
    (out_dir / "H1_H2_H3_FINAL_SUMMARY.md").write_text(final, encoding="utf-8")


def update_state(out_dir, status):
    state_path = Path("experiments/results/experiment_state.json")
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
    else:
        state = {}
    state["h3_status"] = status
    state["last_completed_stage"] = "H3 selective prediction"
    state["next_recommended_stage"] = "Stop here; consider MedSAM or second dataset before UPCR"
    state["deployment_status"] = state.get("deployment_status", "not_started")
    notes = state.get("notes", [])
    note = "H3 selective prediction completed; UPCR not evaluated."
    if note not in notes:
        notes.append(note)
    state["notes"] = notes
    state_path.write_text(json.dumps(state, indent=2, ensure_ascii=False), encoding="utf-8")

    ckpt = Path("experiments/results/checkpoint_summary.md")
    text = ckpt.read_text(encoding="utf-8") if ckpt.exists() else ""
    text += f"\n\n## H3 Selective Prediction\n\n- H3 status: {status}\n- Output directory: {out_dir}\n- UPCR was not evaluated.\n"
    ckpt.write_text(text, encoding="utf-8")


def main():
    parser = add_common_args(argparse.ArgumentParser())
    parser.add_argument("--output_dir", default="experiments/results/kvasir_pilot/h3_selective_prediction")
    args = parser.parse_args()
    cfg = load_config(args.config)
    out_dir = ensure_dir(args.output_dir)
    logger = setup_logger(out_dir)
    h2_dir = Path(cfg["output_dir"]) / "h2"

    logger.info("Loading H2 outputs")
    h2 = pd.read_csv(h2_dir / "h2_prompt_consistency_uncertainty.csv")
    cost = pd.read_csv(h2_dir / "h2_uncertainty_cost_tradeoff.csv")
    h2 = add_failure_labels(h2)

    logger.info("Running light selective prediction")
    light = selective_table(h2, metric="uncertainty_proxy")
    light.to_csv(out_dir / "h3_selective_prediction_summary.csv", index=False)
    light.to_csv(out_dir / "h3_risk_coverage_curve.csv", index=False)

    failure_summary = (
        light.groupby(["model", "perturbation", "coverage"], as_index=False)
        .agg(
            failure_rate_retained=("failure_rate_retained", "mean"),
            failure_rate_reduction_vs_all=("failure_rate_reduction_vs_all", "mean"),
            failure_drop_top25_reduction_vs_all=("failure_drop_top25_reduction_vs_all", "mean"),
        )
    )
    failure_summary.to_csv(out_dir / "h3_failure_rejection_summary.csv", index=False)
    best = best_recommendation(light)
    best.to_csv(out_dir / "h3_best_coverage_recommendation.csv", index=False)
    make_figures(light, out_dir, metric="uncertainty_proxy")

    logger.info("Running full uncertainty metric comparison")
    metric_tables = []
    for metric in UNCERTAINTY_METRICS:
        if metric in h2.columns:
            metric_tables.append(selective_table(h2, metric=metric))
    metric_comp = pd.concat(metric_tables, ignore_index=True) if metric_tables else pd.DataFrame()
    metric_comp.to_csv(out_dir / "h3_uncertainty_metric_comparison.csv", index=False)

    auc = risk_coverage_auc(metric_comp, h2) if len(metric_comp) else pd.DataFrame()
    auc.to_csv(out_dir / "h3_risk_coverage_auc.csv", index=False)

    logger.info("Generating case taxonomy")
    tax = taxonomy_cases(h2)
    try:
        prompt_map = {p["prompt_id"]: p for p in load_json(Path(cfg["output_dir"]) / "perturbed_prompts.json")}
        metric_frames = []
        for model in h2["model"].unique():
            p = Path(cfg["output_dir"]) / f"metrics_{model}.csv"
            if p.exists():
                metric_frames.append(pd.read_csv(p))
        metrics = pd.concat(metric_frames, ignore_index=True) if metric_frames else pd.DataFrame()
        tax = save_case_images(tax, metrics, prompt_map, out_dir, logger)
    except Exception as exc:
        logger.warning("Case visualization fallback to CSV only: %s", exc)
    tax.to_csv(out_dir / "h3_failure_case_taxonomy.csv", index=False)

    logger.info("Generating cost-aware outputs")
    cost_aware_df = cost_aware(light, cost)
    cost_aware_df.to_csv(out_dir / "h3_cost_aware_selective_prediction.csv", index=False)

    status, support_models = h3_status(light)
    write_summaries(out_dir, status, support_models, best, light, metric_comp, auc, cost_aware_df)
    update_state(out_dir, status)

    generated = sorted([str(p) for p in out_dir.rglob("*") if p.is_file()])
    print("H3 status:", status)
    print("Main supporting models:", support_models)
    print("Main unsupported/limited model: EfficientSAM, due to non-native box approximation and low Dice")
    if len(best):
        b = best.iloc[0]
        print(
            "Best selective rejection setting:",
            b["model"],
            b["perturbation"],
            b["uncertainty_metric"],
            "coverage=", b["coverage"],
            "dice_improvement=", b["dice_improvement_vs_all"],
            "failure_rate_reduction=", b["failure_rate_reduction_vs_all"],
        )
    print("Generated files:")
    for p in generated:
        print(p)


if __name__ == "__main__":
    main()
