import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401

from experiments.scripts.stage_q_common import ensure_dir, load_h2_with_ois


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_csv", default="experiments/results/stage_r_final_revision/h2_severity_adjusted/h2_severity_adjusted_logistic.csv")
    parser.add_argument("--output_dir", default="experiments/results/stage_s_final_submission")
    args = parser.parse_args()
    root = ensure_dir(args.output_dir)
    table_dir = ensure_dir(root / "tables")
    text_dir = ensure_dir(root / "text")
    logit = pd.read_csv(args.input_csv)
    frames = []
    for dataset in ["kvasir", "cvc"]:
        df = load_h2_with_ois(dataset)
        df["dataset"] = dataset
        frames.append(df)
    vals = pd.concat(frames, ignore_index=True)
    rows = []
    for _, r in logit.iterrows():
        if r.get("status") != "evaluable":
            rows.append({**r.to_dict(), "OR_per_1.0": np.nan, "OR_per_0.1": np.nan, "OR_per_SD": np.nan, "OIS_SD": np.nan})
            continue
        if r["dataset"] == "pooled":
            g = vals
        else:
            g = vals[(vals["dataset"] == r["dataset"]) & (vals["model"] == r["model"]) & (vals["prompt_family"] == r["prompt_family"])]
        sd = float(g["OIS_pairwise_dice"].std(ddof=0)) if len(g) else np.nan
        beta_sd = float(r["ois_coef"])
        ci_low_sd = float(r["ois_ci_low"])
        ci_high_sd = float(r["ois_ci_high"])
        beta_per_unit = beta_sd / sd if sd and not np.isnan(sd) else np.nan
        rows.append(
            {
                "dataset": r["dataset"],
                "model": r["model"],
                "prompt_family": r["prompt_family"],
                "beta_OIS_per_SD": beta_sd,
                "OIS_SD": sd,
                "OR_per_1.0": float(np.exp(beta_per_unit)) if not np.isnan(beta_per_unit) else np.nan,
                "OR_per_0.1": float(np.exp(beta_per_unit * 0.1)) if not np.isnan(beta_per_unit) else np.nan,
                "OR_per_SD": float(np.exp(beta_sd)),
                "OR_per_SD_ci_low": float(np.exp(ci_low_sd)),
                "OR_per_SD_ci_high": float(np.exp(ci_high_sd)),
                "p_value": float(r["ois_p"]),
                "status": r["status"],
                "note": "Main text should use OR_per_0.1 or OR_per_SD; avoid emphasizing OR_per_1.0.",
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(table_dir / "h2_logistic_rescaled.csv", index=False)
    text = (
        "# H2 Logistic Interpretation\n\n"
        "Higher OIS remained associated with increased post hoc failure odds after adjustment for perturbation severity and predicted mask area. "
        "Because OIS ranges are bounded, main-text reporting should use OR per 0.1 OIS increase or OR per 1 SD increase, rather than visually large OR per 1.0 increase.\n"
    )
    (text_dir / "h2_logistic_interpretation.md").write_text(text, encoding="utf-8")
    print(f"Wrote {table_dir / 'h2_logistic_rescaled.csv'}")


if __name__ == "__main__":
    main()
