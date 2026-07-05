from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiments" / "results"

DATASETS = {
    "Kvasir-SEG": RESULTS / "kvasir_full",
    "CVC-ClinicDB": RESULTS / "cvc_full",
    "CVC-ColonDB": RESULTS / "colon_db_full",
}


def is_primary_perturbed(df: pd.DataFrame) -> pd.Series:
    fam = df["prompt_family"].isin(["box_shift", "box_scale"])
    nonstress = ~df["stress_only"].fillna(False).astype(bool)
    scale = pd.to_numeric(df["scale"], errors="coerce")
    not_identity_scale = ~((df["prompt_family"] == "box_scale") & (scale == 1.0))
    return fam & nonstress & not_identity_scale


def load_metrics(result_dir: Path, model: str) -> pd.DataFrame:
    path = result_dir / f"metrics_{model}.csv"
    df = pd.read_csv(path)
    df = df[(df["success"] == True) & df["dice"].notna()].copy()
    df["image_id"] = df["image_id"].astype(str)
    return df


def image_level_table(result_dir: Path) -> pd.DataFrame:
    mobile = load_metrics(result_dir, "mobilesam")
    sam = load_metrics(result_dir, "sam")
    clean_m = mobile[mobile["prompt_family"] == "ideal_box"].groupby("image_id")["dice"].mean()
    clean_s = sam[sam["prompt_family"] == "ideal_box"].groupby("image_id")["dice"].mean()
    pert_m = mobile[is_primary_perturbed(mobile)].groupby("image_id")["dice"].mean()
    pert_s = sam[is_primary_perturbed(sam)].groupby("image_id")["dice"].mean()
    out = pd.concat(
        [
            clean_m.rename("mobilesam_clean_dice"),
            clean_s.rename("sam_clean_dice"),
            pert_m.rename("mobilesam_perturbed_dice"),
            pert_s.rename("sam_perturbed_dice"),
        ],
        axis=1,
        join="inner",
    ).reset_index()
    out["clean_diff"] = out["mobilesam_clean_dice"] - out["sam_clean_dice"]
    out["perturbed_diff"] = out["mobilesam_perturbed_dice"] - out["sam_perturbed_dice"]
    out["image_level_gap_delta"] = out["perturbed_diff"] - out["clean_diff"]
    return out


def bootstrap_ci(values: np.ndarray, n_boot: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    vals = []
    n = len(values)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        vals.append(float(np.mean(values[idx])))
    arr = np.asarray(vals, dtype=float)
    return float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))


def one_sided_signflip_p(values: np.ndarray, n_perm: int, seed: int) -> float:
    observed = float(np.mean(values))
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(values)))
    perm_means = (signs * values).mean(axis=1)
    return float((1 + np.sum(perm_means >= observed)) / (n_perm + 1))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="experiments/results/results_p0_patch")
    parser.add_argument("--figure2_dir", default="experiments/results/final_plot_metadata_package/main/fig2_h1_gap_amplification")
    parser.add_argument("--bootstrap", type=int, default=10000)
    parser.add_argument("--permutations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for dataset, result_dir in DATASETS.items():
        img = image_level_table(result_dir)
        vals = img["image_level_gap_delta"].to_numpy(dtype=float)
        ci_low, ci_high = bootstrap_ci(vals, args.bootstrap, args.seed)
        p_value = one_sided_signflip_p(vals, args.permutations, args.seed)
        row = {
            "dataset": dataset,
            "n_images": int(len(img)),
            "mobilesam_clean_dice": float(img["mobilesam_clean_dice"].mean()),
            "sam_clean_dice": float(img["sam_clean_dice"].mean()),
            "clean_gap": float(img["clean_diff"].mean()),
            "mobilesam_perturbed_dice": float(img["mobilesam_perturbed_dice"].mean()),
            "sam_perturbed_dice": float(img["sam_perturbed_dice"].mean()),
            "perturbed_gap": float(img["perturbed_diff"].mean()),
            "gap_delta": float(img["image_level_gap_delta"].mean()),
            "ci_low": ci_low,
            "ci_high": ci_high,
            "one_sided_p_value": p_value,
            "bootstrap_n": int(args.bootstrap),
            "permutation_n": int(args.permutations),
            "test": "paired sign-flip permutation, H1: mean image-level gap_delta > 0",
        }
        rows.append(row)
        img.to_csv(out_dir / f"h1_gap_image_level_{dataset.replace('-', '_').replace(' ', '_')}.csv", index=False)

    df = pd.DataFrame(rows)
    out_csv = out_dir / "h1_gap_amplification_all_datasets.csv"
    df.to_csv(out_csv, index=False)

    fig_dir = Path(args.figure2_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)
    fig_df = pd.DataFrame(
        [
            {
                "dataset": r["dataset"],
                "clean_gap": f"{r['clean_gap']:.4f}",
                "perturbed_gap": f"{r['perturbed_gap']:.4f}",
                "gap_delta": f"{r['gap_delta']:.4f}",
                "ci_low": f"{r['ci_low']:.4f}",
                "ci_high": f"{r['ci_high']:.4f}",
                "p_value": f"{r['one_sided_p_value']:.4e}" if r["one_sided_p_value"] < 0.0001 else f"{r['one_sided_p_value']:.4f}",
                "n": r["n_images"],
            }
            for r in rows
        ]
    )
    fig_df.to_csv(fig_dir / "fig2_h1_gap_data.csv", index=False)
    (fig_dir / "fig2_h1_gap_metadata.json").write_text(
        json.dumps(
            {
                "figure_id": "Main Figure 2",
                "title": "H1 clean-to-perturbed gap amplification",
                "recommended_plot_type": "grouped bar with gap_delta CI overlay",
                "x_axis": "dataset",
                "y_axis": "Dice gap",
                "series": ["clean_gap", "perturbed_gap"],
                "error_bar": "bootstrap 95% CI for image-level gap_delta",
                "p_value": "one-sided paired sign-flip permutation test for gap_delta > 0",
                "datasets": list(DATASETS.keys()),
                "source_file": str(out_csv).replace("\\", "/"),
                "interpretation_boundary": "H1 only; no correction, deployment, or clinical validation claim.",
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(out_csv)
    print(fig_dir / "fig2_h1_gap_data.csv")


if __name__ == "__main__":
    main()
