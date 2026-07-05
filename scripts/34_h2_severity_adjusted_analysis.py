import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.metrics import average_precision_score, roc_auc_score

import _bootstrap  # noqa: F401

from experiments.scripts.stage_q_common import ensure_dir, load_h2_with_ois


def safe_auc(y, s):
    if len(np.unique(y)) < 2:
        return np.nan, np.nan
    return float(roc_auc_score(y, s)), float(average_precision_score(y, s))


def fit_logit(g, formula_name):
    y = (g["family_mean_dice"] < 0.7).astype(int)
    if len(np.unique(y)) < 2 or len(g) < 20:
        return {"status": "not_evaluable", "note": "insufficient positive/negative cases"}
    x = g[["OIS_pairwise_dice", "severity_score"]].copy()
    x["predicted_mask_area_log"] = np.log1p(g["predicted_mask_area"])
    x = (x - x.mean()) / (x.std(ddof=0) + 1e-8)
    x = sm.add_constant(x)
    try:
        model = sm.Logit(y, x).fit(disp=False, maxiter=200)
        ci = model.conf_int()
        return {
            "status": "evaluable",
            "ois_coef": float(model.params["OIS_pairwise_dice"]),
            "ois_odds_ratio": float(np.exp(model.params["OIS_pairwise_dice"])),
            "ois_ci_low": float(ci.loc["OIS_pairwise_dice", 0]),
            "ois_ci_high": float(ci.loc["OIS_pairwise_dice", 1]),
            "ois_p": float(model.pvalues["OIS_pairwise_dice"]),
            "severity_coef": float(model.params["severity_score"]),
            "severity_p": float(model.pvalues["severity_score"]),
            "predicted_area_coef": float(model.params["predicted_mask_area_log"]),
            "predicted_area_p": float(model.pvalues["predicted_mask_area_log"]),
            "n": int(len(g)),
            "failure_prevalence": float(y.mean()),
            "note": formula_name,
        }
    except Exception as exc:
        return {"status": "failed", "note": str(exc)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="experiments/results/stage_r_final_revision/h2_severity_adjusted")
    args = parser.parse_args()
    out = ensure_dir(args.output_dir)
    frames = []
    for dataset in ["kvasir", "cvc"]:
        df = load_h2_with_ois(dataset)
        df["dataset"] = dataset
        frames.append(df)
    all_df = pd.concat(frames, ignore_index=True)

    fixed_rows = []
    for (dataset, model, family), g in all_df.groupby(["dataset", "model", "prompt_family"]):
        levels = [0.05, 0.10, 0.20, 0.30] if family == "box_shift" else [0.8, 1.2, 1.5]
        for level in levels:
            fixed_rows.append(
                {
                    "dataset": dataset,
                    "model": model,
                    "prompt_family": family,
                    "severity_level": level,
                    "n_total": int(len(g)),
                    "failure_prevalence": np.nan,
                    "ois_auroc": np.nan,
                    "pr_auc": np.nan,
                    "ci_low": np.nan,
                    "ci_high": np.nan,
                    "status": "not_evaluable_exact_severity_ois_not_saved_at_prompt_level",
                }
            )
    pd.DataFrame(fixed_rows).to_csv(out / "h2_fixed_severity_auroc.csv", index=False)

    log_rows = []
    for (dataset, model, family), g in all_df.groupby(["dataset", "model", "prompt_family"]):
        row = {"dataset": dataset, "model": model, "prompt_family": family, **fit_logit(g, "Failure ~ OIS + severity + predicted_area")}
        log_rows.append(row)
    pooled = pd.get_dummies(all_df[["dataset", "model", "prompt_family"]], drop_first=True)
    pooled_df = pd.concat([all_df, pooled], axis=1)
    row = {"dataset": "pooled", "model": "all", "prompt_family": "all", **fit_logit(pooled_df, "Failure ~ OIS + severity + predicted_area plus pooled strata")}
    log_rows.append(row)
    log_tab = pd.DataFrame(log_rows)
    log_tab.to_csv(out / "h2_severity_adjusted_logistic.csv", index=False)

    base_rows = []
    for (dataset, model, family), g in all_df.groupby(["dataset", "model", "prompt_family"]):
        y = (g["family_mean_dice"] < 0.7).astype(int).values
        scores = {
            "severity_only": g["severity_score"].values,
            "predicted_mask_area": g["predicted_mask_area"].values,
            "OIS": g["OIS_pairwise_dice"].values,
            "OIS_plus_severity": (g["OIS_pairwise_dice"] + g["severity_score"]).values,
            "OIS_plus_predicted_area": (g["OIS_pairwise_dice"] + (np.log1p(g["predicted_mask_area"]) - np.log1p(g["predicted_mask_area"]).mean()) / (np.log1p(g["predicted_mask_area"]).std() + 1e-8)).values,
        }
        for name, score in scores.items():
            auc, pr = safe_auc(y, score)
            base_rows.append({"dataset": dataset, "model": model, "prompt_family": family, "baseline": name, "auroc": auc, "pr_auc": pr, "n": len(g), "failure_prevalence": float(y.mean())})
    base = pd.DataFrame(base_rows)
    base.to_csv(out / "h2_ois_vs_baselines_adjusted.csv", index=False)

    plot = log_tab[log_tab["status"] == "evaluable"].copy()
    plt.figure(figsize=(7, 4))
    labels = plot["dataset"] + "-" + plot["model"] + "-" + plot["prompt_family"]
    plt.bar(labels, plot["ois_odds_ratio"], color="#4C78A8")
    plt.axhline(1, color="black", linewidth=1)
    plt.xticks(rotation=70, ha="right", fontsize=7)
    plt.ylabel("OIS odds ratio")
    plt.tight_layout()
    plt.savefig(out / "figure_h2_adjusted_effects.png", dpi=220)
    plt.close()

    sig = plot[plot["ois_p"] < 0.05]
    if len(sig):
        interp = "OIS remained associated with failure risk after accounting for perturbation severity in evaluable logistic models."
    else:
        interp = "OIS partly reflects perturbation severity and should be interpreted as a family-level instability signal rather than a fully severity-independent predictor."
    text = (
        "# H2 Severity-Adjusted Summary\n\n"
        "Exact fixed-severity AUROC was not possible from the saved family-aggregate outputs; prompt-level OIS per rho/scale was not stored. "
        "We therefore report severity-adjusted logistic analyses and treat H2 as association evidence.\n\n"
        f"{interp}\n"
    )
    (out / "h2_severity_adjusted_summary.md").write_text(text, encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
