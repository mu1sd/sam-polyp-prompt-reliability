from __future__ import annotations

import csv
import json
import math
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "experiments" / "results"
OUT = RESULTS / "results_p0_patch"
SEED = 42
RANDOM_REPEATS = 500
FAILURE_THRESHOLDS = [0.5, 0.6, 0.7, 0.8]
COVERAGE = 0.7
DATASETS = {
    "kvasir": {
        "label": "Kvasir-SEG",
        "image_dir": Path("C:/Users/ldy20/Desktop/Kvasir-SEG_prepared/images"),
        "mask_dir": Path("C:/Users/ldy20/Desktop/Kvasir-SEG_prepared/masks"),
        "result_dir": RESULTS / "kvasir_full",
    },
    "cvc": {
        "label": "CVC-ClinicDB",
        "image_dir": Path("C:/Users/ldy20/Desktop/CVC-ClinicDB_prepared/images"),
        "mask_dir": Path("C:/Users/ldy20/Desktop/CVC-ClinicDB_prepared/masks"),
        "result_dir": RESULTS / "cvc_full",
    },
    "colondb": {
        "label": "CVC-ColonDB",
        "image_dir": Path("C:/Users/ldy20/Desktop/CVC-ColonDB/images"),
        "mask_dir": Path("C:/Users/ldy20/Desktop/CVC-ColonDB/masks"),
        "result_dir": RESULTS / "colon_db_full",
    },
}
MODELS = ["mobilesam", "sam"]
MODEL_LABELS = {"mobilesam": "MobileSAM", "sam": "SAM-B"}


def log(lines: list[str], msg: str) -> None:
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    lines.append(f"[{stamp}] {msg}")
    print(msg, flush=True)


def ensure_out() -> None:
    OUT.mkdir(parents=True, exist_ok=True)


def image_files(path: Path) -> dict[str, Path]:
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}
    return {p.stem: p for p in path.rglob("*") if p.is_file() and p.suffix.lower() in exts}


def read_mask_binary(path: Path) -> np.ndarray:
    arr = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if arr is None:
        raise FileNotFoundError(path)
    return (arr > 0).astype(np.uint8)


def dice(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(a.sum() + b.sum())
    if denom == 0:
        return 1.0
    return float(2.0 * np.logical_and(a > 0, b > 0).sum() / denom)


def summarize_datasets(log_lines: list[str]) -> None:
    summaries = []
    bad_rows = []
    for key, spec in DATASETS.items():
        imgs = image_files(spec["image_dir"])
        masks = image_files(spec["mask_dir"])
        stems = sorted(set(imgs) | set(masks))
        valid = 0
        sizes = []
        ratios = []
        for stem in stems:
            if stem not in imgs or stem not in masks:
                bad_rows.append({"dataset": spec["label"], "image_id": stem, "reason": "missing_image_or_mask"})
                continue
            img = cv2.imread(str(imgs[stem]), cv2.IMREAD_COLOR)
            mask = cv2.imread(str(masks[stem]), cv2.IMREAD_GRAYSCALE)
            if img is None or mask is None:
                bad_rows.append({"dataset": spec["label"], "image_id": stem, "reason": "read_failed"})
                continue
            if img.shape[:2] != mask.shape[:2]:
                bad_rows.append({"dataset": spec["label"], "image_id": stem, "reason": "size_mismatch"})
                continue
            binary = mask > 0
            if binary.sum() == 0:
                bad_rows.append({"dataset": spec["label"], "image_id": stem, "reason": "empty_mask"})
                continue
            h, w = mask.shape[:2]
            sizes.append(h * w)
            ratios.append(float(binary.sum() / (h * w)))
            valid += 1
        ratios_arr = np.asarray(ratios, dtype=float)
        summaries.append(
            {
                "dataset": spec["label"],
                "num_images": len(imgs),
                "num_valid_pairs": valid,
                "num_bad_samples": len([r for r in bad_rows if r["dataset"] == spec["label"]]),
                "image_size_min": int(np.min(sizes)) if sizes else "",
                "image_size_max": int(np.max(sizes)) if sizes else "",
                "mask_area_ratio_mean": float(np.mean(ratios_arr)) if len(ratios_arr) else "",
                "mask_area_ratio_std": float(np.std(ratios_arr)) if len(ratios_arr) else "",
                "mask_area_ratio_min": float(np.min(ratios_arr)) if len(ratios_arr) else "",
                "mask_area_ratio_max": float(np.max(ratios_arr)) if len(ratios_arr) else "",
            }
        )
        log(log_lines, f"Dataset {spec['label']}: images={len(imgs)}, valid_pairs={valid}, bad={summaries[-1]['num_bad_samples']}")
    pd.DataFrame(summaries).to_csv(OUT / "dataset_summary.csv", index=False)
    pd.DataFrame(bad_rows, columns=["dataset", "image_id", "reason"]).to_csv(OUT / "bad_samples.csv", index=False)


def load_metrics_all() -> pd.DataFrame:
    frames = []
    for key, spec in DATASETS.items():
        for model in MODELS:
            path = spec["result_dir"] / f"metrics_{model}.csv"
            df = pd.read_csv(path)
            df["dataset_key"] = key
            df["dataset"] = spec["label"]
            df["model"] = model
            frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out["image_id"] = out["image_id"].astype(str)
    return out


def load_h2_all(metrics: pd.DataFrame) -> pd.DataFrame:
    rows = []
    clean = metrics[(metrics["prompt_family"] == "ideal_box") & (metrics["success"] == True)].copy()
    clean = clean[["dataset_key", "model", "image_id", "dice", "pred_area"]].rename(columns={"dice": "clean_dice", "pred_area": "ideal_pred_area"})
    for key, spec in DATASETS.items():
        path = spec["result_dir"] / "h2_image_level" / "h2_image_level_values.csv"
        h2 = pd.read_csv(path)
        h2["dataset_key"] = key
        h2["dataset"] = spec["label"]
        h2["image_id"] = h2["image_id"].astype(str)
        if "OIS_pairwise_dice" not in h2.columns:
            h2["OIS_pairwise_dice"] = 1.0 - h2["pairwise_consistency"].astype(float)
        rows.append(h2)
    h2_all = pd.concat(rows, ignore_index=True)
    h2_all = h2_all.merge(clean, on=["dataset_key", "model", "image_id"], how="left")
    return h2_all


def is_primary_perturbed(df: pd.DataFrame) -> pd.Series:
    fam = df["prompt_family"].isin(["box_shift", "box_scale"])
    nonstress = ~df["stress_only"].fillna(False).astype(bool)
    scale = pd.to_numeric(df["scale"], errors="coerce")
    not_identity_scale = ~((df["prompt_family"] == "box_scale") & (scale == 1.0))
    return fam & nonstress & not_identity_scale


def make_prompt_level_h2(metrics: pd.DataFrame, h2: pd.DataFrame) -> pd.DataFrame:
    prompt = metrics[(metrics["success"] == True) & metrics["dice"].notna()].copy()
    prompt = prompt[is_primary_perturbed(prompt)].copy()
    prompt["image_id"] = prompt["image_id"].astype(str)
    prompt["rho"] = pd.to_numeric(prompt["rho"], errors="coerce")
    prompt["scale"] = pd.to_numeric(prompt["scale"], errors="coerce")
    prompt["severity"] = np.where(
        prompt["prompt_family"] == "box_shift",
        prompt["rho"].fillna(0).astype(float),
        (prompt["scale"].fillna(1).astype(float) - 1.0).abs(),
    )
    keep = [
        "dataset_key",
        "dataset",
        "model",
        "image_id",
        "prompt_family",
        "OIS_pairwise_dice",
        "family_mean_dice",
    ]
    merged = prompt.merge(h2[keep], on=["dataset_key", "dataset", "model", "image_id", "prompt_family"], how="left")
    merged = merged.rename(columns={"dice": "prompt_dice", "pred_area": "predicted_mask_area_prompt"})
    return merged


def zscore(series: pd.Series) -> pd.Series:
    x = series.astype(float)
    sd = x.std(ddof=0)
    if not np.isfinite(sd) or sd == 0:
        return pd.Series(np.zeros(len(x)), index=series.index)
    return (x - x.mean()) / sd


def bh_fdr(pvals: list[float]) -> list[float]:
    p = np.asarray([np.nan if v is None else v for v in pvals], dtype=float)
    out = np.full(len(p), np.nan)
    ok = np.isfinite(p)
    idx = np.where(ok)[0]
    if len(idx) == 0:
        return out.tolist()
    vals = p[idx]
    order = np.argsort(vals)
    ranked = vals[order]
    adj = ranked * len(ranked) / np.arange(1, len(ranked) + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.minimum(adj, 1.0)
    out[idx[order]] = adj
    return out.tolist()


def fit_logit_table(prompt_h2: pd.DataFrame, robust: bool, failed: list[dict]) -> pd.DataFrame:
    import statsmodels.api as sm

    rows = []
    for threshold in FAILURE_THRESHOLDS:
        for (dataset, model, family), g0 in prompt_h2.groupby(["dataset", "model", "prompt_family"]):
            g = g0.copy()
            g = g[g["model"].isin(MODELS) & g["prompt_family"].isin(["box_shift", "box_scale"])]
            if len(g) < 10:
                failed.append({"dataset": dataset, "model": model, "prompt_family": family, "threshold": threshold, "method": "cluster" if robust else "original", "reason": "too_few_samples"})
                continue
            g["failure"] = (g["prompt_dice"].astype(float) < threshold).astype(int)
            if g["failure"].nunique() < 2:
                failed.append({"dataset": dataset, "model": model, "prompt_family": family, "threshold": threshold, "method": "cluster" if robust else "original", "reason": "all_failure_or_all_success"})
                continue
            g["OIS"] = g["OIS_pairwise_dice"].astype(float)
            g["severity_z"] = zscore(g["severity"])
            g["area_z"] = zscore(g["predicted_mask_area_prompt"])
            g = g.replace([np.inf, -np.inf], np.nan).dropna(subset=["OIS", "severity_z", "area_z", "failure"])
            if g["OIS"].nunique() < 2:
                failed.append({"dataset": dataset, "model": model, "prompt_family": family, "threshold": threshold, "method": "cluster" if robust else "original", "reason": "constant_ois"})
                continue
            X = sm.add_constant(g[["OIS", "severity_z", "area_z"]], has_constant="add")
            y = g["failure"]
            try:
                if robust:
                    result = sm.Logit(y, X).fit(disp=False, maxiter=200, cov_type="cluster", cov_kwds={"groups": g["image_id"]})
                else:
                    result = sm.Logit(y, X).fit(disp=False, maxiter=200)
                beta = float(result.params["OIS"])
                se = float(result.bse["OIS"])
                pval = float(result.pvalues["OIS"])
                std_ois = float(g["OIS"].std(ddof=0))
                rows.append(
                    {
                        "dataset": dataset,
                        "model": MODEL_LABELS.get(model, model),
                        "prompt_family": family,
                        "failure_threshold": threshold,
                        "n_samples": int(len(g)),
                        "n_images": int(g["image_id"].nunique()),
                        "failure_rate": float(g["failure"].mean()),
                        "beta_ois": beta,
                        "se_ois": se,
                        "OR_0.1": float(np.exp(beta * 0.1)),
                        "CI95_low_OR_0.1": float(np.exp((beta - 1.96 * se) * 0.1)),
                        "CI95_high_OR_0.1": float(np.exp((beta + 1.96 * se) * 0.1)),
                        "p_value": pval,
                        "OR_1SD": float(np.exp(beta * std_ois)),
                        "CI95_low_OR_1SD": float(np.exp((beta - 1.96 * se) * std_ois)),
                        "CI95_high_OR_1SD": float(np.exp((beta + 1.96 * se) * std_ois)),
                        "covariates_used": "OIS + standardized severity + standardized predicted_mask_area",
                        "method": "cluster_robust_logit" if robust else "original_logit",
                    }
                )
            except Exception as exc:
                failed.append({"dataset": dataset, "model": model, "prompt_family": family, "threshold": threshold, "method": "cluster" if robust else "original", "reason": str(exc)[:300]})
    return pd.DataFrame(rows)


def pairwise_values(mask_paths: list[str]) -> list[float]:
    masks = []
    for p in mask_paths:
        try:
            masks.append(read_mask_binary(Path(p)))
        except Exception:
            pass
    vals = []
    for i in range(len(masks)):
        for j in range(i + 1, len(masks)):
            vals.append(dice(masks[i], masks[j]))
    return vals


def make_risk_table(h2: pd.DataFrame, metrics: pd.DataFrame, log_lines: list[str]) -> pd.DataFrame:
    rows = []
    valid = metrics[(metrics["success"] == True) & metrics["dice"].notna()].copy()
    for _, r in h2.iterrows():
        g = valid[
            (valid["dataset_key"] == r["dataset_key"])
            & (valid["model"] == r["model"])
            & (valid["image_id"].astype(str) == str(r["image_id"]))
            & (valid["prompt_family"] == r["prompt_family"])
        ].copy()
        if len(g) < 2:
            continue
        areas = g["pred_area"].astype(float).to_numpy()
        image_pixels = float(g["gt_area"].astype(float).iloc[0] / max(1e-8, (g["gt_area"].astype(float).iloc[0] / max(g["gt_area"].astype(float).iloc[0], 1))))  # placeholder scale guarded below
        # Use foreground-pixel count normalized within stratum later; actual image size is not needed for rank scores.
        pair_vals = pairwise_values(g["mask_path"].astype(str).tolist())
        min_pair = float(np.min(pair_vals)) if pair_vals else np.nan
        ideal_area = float(r.get("ideal_pred_area", np.nan))
        mean_area_change = float(np.mean(np.abs(areas - ideal_area)) / (ideal_area + 1e-8)) if np.isfinite(ideal_area) else np.nan
        rows.append(
            {
                "dataset": r["dataset"],
                "dataset_key": r["dataset_key"],
                "model": r["model"],
                "prompt_family": r["prompt_family"],
                "image_id": str(r["image_id"]),
                "family_mean_dice": float(r["family_mean_dice"]),
                "OIS": float(r["OIS_pairwise_dice"]),
                "predicted_mask_area": float(r["predicted_mask_area"]),
                "predicted_area_instability": float(r["area_instability"]),
                "max_pair_dice_instability": float(1.0 - min_pair) if np.isfinite(min_pair) else np.nan,
                "mean_mask_area_change": mean_area_change,
            }
        )
    out = pd.DataFrame(rows)
    log(log_lines, f"Risk score table rows: {len(out)}")
    return out


def auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    df = pd.DataFrame({"label": labels, "score": scores}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(df) == 0 or df["label"].nunique() < 2 or df["score"].nunique() < 2:
        return np.nan
    pos = df[df.label == 1]["score"].to_numpy()
    neg = df[df.label == 0]["score"].to_numpy()
    return float(np.mean([(p > neg).mean() + 0.5 * (p == neg).mean() for p in pos]))


def pr_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    df = pd.DataFrame({"label": labels, "score": scores}).replace([np.inf, -np.inf], np.nan).dropna().sort_values("score", ascending=False)
    if len(df) == 0 or df["label"].sum() == 0:
        return np.nan
    tp = df["label"].cumsum()
    precision = tp / np.arange(1, len(df) + 1)
    return float((precision * df["label"]).sum() / df["label"].sum())


def choose_score_direction(labels: np.ndarray, raw_scores: np.ndarray) -> tuple[np.ndarray, str, float, float]:
    raw_auc = auroc(labels, raw_scores)
    rev_auc = auroc(labels, -raw_scores)
    if np.nan_to_num(rev_auc, nan=-1) > np.nan_to_num(raw_auc, nan=-1):
        return -raw_scores, "reversed", rev_auc, pr_auc(labels, -raw_scores)
    return raw_scores, "raw", raw_auc, pr_auc(labels, raw_scores)


def random_rejection(g: pd.DataFrame, coverage: float, repeats: int, seed: int) -> pd.DataFrame:
    vals = []
    n_keep = max(1, int(math.ceil(len(g) * coverage)))
    for i in range(repeats):
        rng = np.random.default_rng(seed + i)
        idx = rng.permutation(len(g))[:n_keep]
        kept = g.iloc[idx]
        vals.append({"retained_dice": kept["family_mean_dice"].mean(), "failure_rate": (kept["failure"].mean())})
    return pd.DataFrame(vals)


def empirical_p(random_vals: pd.Series, observed: float, greater: bool) -> float:
    if greater:
        return float((1 + (random_vals >= observed).sum()) / (len(random_vals) + 1))
    return float((1 + (random_vals <= observed).sum()) / (len(random_vals) + 1))


def baseline_ablation(risk: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    score_names = ["OIS", "predicted_mask_area", "predicted_area_instability", "max_pair_dice_instability", "mean_mask_area_change"]
    auc_rows = []
    cov_rows = []
    summary_lines = ["# OIS Baseline / Ablation Summary", ""]
    for threshold in FAILURE_THRESHOLDS:
        for (dataset, model, family), g0 in risk.groupby(["dataset", "model", "prompt_family"]):
            g = g0.copy()
            g["failure"] = (g["family_mean_dice"] < threshold).astype(int)
            for score in score_names:
                vals = g[score].astype(float).to_numpy()
                labels = g["failure"].to_numpy(dtype=int)
                selected, direction, auc, ap = choose_score_direction(labels, vals)
                auc_rows.append(
                    {
                        "dataset": dataset,
                        "model": MODEL_LABELS.get(model, model),
                        "prompt_family": family,
                        "failure_threshold": threshold,
                        "risk_score_name": score,
                        "selected_direction": direction,
                        "n_samples": int(len(g)),
                        "n_images": int(g["image_id"].nunique()),
                        "AUROC": auc,
                        "PR_AUC": ap,
                    }
                )
                if threshold == 0.7:
                    tmp = g.copy()
                    tmp["risk_score"] = selected
                    tmp = tmp.replace([np.inf, -np.inf], np.nan).dropna(subset=["risk_score", "family_mean_dice", "failure"])
                    if len(tmp) < 5:
                        continue
                    n_keep = max(1, int(math.ceil(len(tmp) * COVERAGE)))
                    kept = tmp.sort_values("risk_score", ascending=True).iloc[:n_keep]
                    rand = random_rejection(tmp, COVERAGE, RANDOM_REPEATS, SEED)
                    retained_dice = float(kept["family_mean_dice"].mean())
                    retained_failure = float(kept["failure"].mean())
                    cov_rows.append(
                        {
                            "dataset": dataset,
                            "model": MODEL_LABELS.get(model, model),
                            "prompt_family": family,
                            "failure_threshold": threshold,
                            "risk_score_name": score,
                            "selected_direction": direction,
                            "n_samples": int(len(tmp)),
                            "n_images": int(tmp["image_id"].nunique()),
                            "AUROC": auc,
                            "PR_AUC": ap,
                            "coverage": COVERAGE,
                            "retained_dice": retained_dice,
                            "random_retained_dice_mean": float(rand["retained_dice"].mean()),
                            "random_retained_dice_std": float(rand["retained_dice"].std()),
                            "delta_dice_vs_random": retained_dice - float(rand["retained_dice"].mean()),
                            "retained_failure_rate": retained_failure,
                            "random_failure_rate_mean": float(rand["failure_rate"].mean()),
                            "random_failure_rate_std": float(rand["failure_rate"].std()),
                            "delta_failure_vs_random": retained_failure - float(rand["failure_rate"].mean()),
                            "p_value_vs_random": empirical_p(rand["retained_dice"], retained_dice, greater=True),
                        }
                    )
    auc_df = pd.DataFrame(auc_rows)
    cov_df = pd.DataFrame(cov_rows)
    primary = auc_df[auc_df["failure_threshold"] == 0.7]
    wins = []
    for (dataset, model, family), g in primary.groupby(["dataset", "model", "prompt_family"]):
        best = g.sort_values("AUROC", ascending=False).iloc[0]
        ois = g[g["risk_score_name"] == "OIS"].iloc[0]
        wins.append(best["risk_score_name"] == "OIS")
        summary_lines.append(f"- {dataset}/{model}/{family}: best AUROC={best['risk_score_name']} ({best['AUROC']:.4f}); OIS AUROC={ois['AUROC']:.4f}.")
    summary_lines += [
        "",
        f"OIS was the top AUROC score in {sum(wins)}/{len(wins)} primary strata at Dice<0.7. Area-based baselines remain useful comparators and should not be described as absent or irrelevant.",
        "Risk scores use predictions only. GT is used only for post hoc Dice/failure labels.",
    ]
    return auc_df, cov_df, "\n".join(summary_lines) + "\n"


def h3_per_stratum(risk: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    rows = []
    for (dataset, model, family), g0 in risk.groupby(["dataset", "model", "prompt_family"]):
        g = g0.copy()
        g["failure"] = (g["family_mean_dice"] < 0.7).astype(int)
        g["risk_score"] = g["OIS"]
        n_keep = max(1, int(math.ceil(len(g) * COVERAGE)))
        kept = g.sort_values("risk_score", ascending=True).iloc[:n_keep]
        rand = random_rejection(g, COVERAGE, RANDOM_REPEATS, SEED)
        retained_dice = float(kept["family_mean_dice"].mean())
        retained_failure = float(kept["failure"].mean())
        rows.append(
            {
                "dataset": dataset,
                "model": MODEL_LABELS.get(model, model),
                "prompt_family": family,
                "coverage": COVERAGE,
                "n_samples": int(len(g)),
                "n_images": int(g["image_id"].nunique()),
                "retained_n": int(n_keep),
                "rejected_n": int(len(g) - n_keep),
                "retained_dice_ois": retained_dice,
                "retained_dice_random_mean": float(rand["retained_dice"].mean()),
                "retained_dice_random_std": float(rand["retained_dice"].std()),
                "delta_dice_vs_random": retained_dice - float(rand["retained_dice"].mean()),
                "retained_failure_rate_ois": retained_failure,
                "retained_failure_rate_random_mean": float(rand["failure_rate"].mean()),
                "retained_failure_rate_random_std": float(rand["failure_rate"].std()),
                "delta_failure_vs_random": retained_failure - float(rand["failure_rate"].mean()),
                "p_value_dice_vs_random": empirical_p(rand["retained_dice"], retained_dice, greater=True),
                "p_value_failure_vs_random": empirical_p(rand["failure_rate"], retained_failure, greater=False),
            }
        )
    df = pd.DataFrame(rows)
    df["fdr_p_value_dice"] = bh_fdr(df["p_value_dice_vs_random"].tolist())
    df["fdr_p_value_failure"] = bh_fdr(df["p_value_failure_vs_random"].tolist())
    sig_dice = int((df["fdr_p_value_dice"] < 0.05).sum())
    sig_fail = int((df["fdr_p_value_failure"] < 0.05).sum())
    lines = [
        "# H3 Per-Stratum 70% Coverage Summary",
        "",
        f"- Strata: {len(df)}",
        f"- Delta Dice range: {df['delta_dice_vs_random'].min():.4f} to {df['delta_dice_vs_random'].max():.4f}",
        f"- Delta Failure range: {df['delta_failure_vs_random'].min():.4f} to {df['delta_failure_vs_random'].max():.4f}",
        f"- FDR-significant Dice strata: {sig_dice}/{len(df)}",
        f"- FDR-significant failure-rate strata: {sig_fail}/{len(df)}",
        "",
        "Rows with negative delta indicate strata where OIS did not improve over random at 70% coverage.",
    ]
    for _, r in df.iterrows():
        direction = "better" if r["delta_dice_vs_random"] > 0 else "not better"
        lines.append(f"- {r['dataset']}/{r['model']}/{r['prompt_family']}: {direction} than random for Dice (delta={r['delta_dice_vs_random']:.4f}).")
    return df, "\n".join(lines) + "\n"


def run_config() -> dict:
    versions = {"python": sys.version.replace("\n", " "), "platform": platform.platform()}
    for mod in ["numpy", "pandas", "statsmodels", "sklearn", "torch"]:
        try:
            m = __import__(mod)
            versions[mod] = getattr(m, "__version__", "unknown")
        except Exception as exc:
            versions[mod] = f"not_available: {exc}"
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        commit = "not_available"
    return {
        "time": datetime.now().isoformat(),
        "datasets": {k: {"label": v["label"], "image_dir": str(v["image_dir"]), "mask_dir": str(v["mask_dir"]), "result_dir": str(v["result_dir"])} for k, v in DATASETS.items()},
        "models": [MODEL_LABELS[m] for m in MODELS],
        "prompt_perturbation": {"box_shift_rhos": [0.05, 0.1, 0.2, 0.3], "box_scales": [0.8, 1.0, 1.2, 1.5]},
        "failure_thresholds": FAILURE_THRESHOLDS,
        "coverage": COVERAGE,
        "random_seed": SEED,
        "random_rejection_repeats": RANDOM_REPEATS,
        "git_commit_hash": commit,
        "versions": versions,
    }


def main() -> None:
    ensure_out()
    log_lines: list[str] = []
    log(log_lines, "Starting P0 patch analysis.")
    summarize_datasets(log_lines)
    metrics = load_metrics_all()
    log(log_lines, f"Loaded metrics rows: {len(metrics)}")
    h2 = load_h2_all(metrics)
    log(log_lines, f"Loaded H2 image-level rows: {len(h2)}")
    prompt_h2 = make_prompt_level_h2(metrics, h2)
    prompt_h2.to_csv(OUT / "h2_prompt_level_values_for_logistic.csv", index=False)
    log(log_lines, f"Built H2 prompt-level logistic rows: {len(prompt_h2)}")

    failed: list[dict] = []
    orig = fit_logit_table(prompt_h2, robust=False, failed=failed)
    robust = fit_logit_table(prompt_h2, robust=True, failed=failed)
    orig.to_csv(OUT / "h2_logistic_original.csv", index=False)
    robust.to_csv(OUT / "h2_logistic_cluster_robust.csv", index=False)
    pd.DataFrame(failed).to_csv(OUT / "failed_strata_log.csv", index=False)
    log(log_lines, f"H2 logistic rows: original={len(orig)}, cluster={len(robust)}, failed={len(failed)}")

    risk = make_risk_table(h2, metrics, log_lines)
    risk.to_csv(OUT / "risk_score_image_level_values.csv", index=False)
    auc_df, cov_df, summary = baseline_ablation(risk)
    auc_df.to_csv(OUT / "ois_baseline_auc_prauc.csv", index=False)
    cov_df.to_csv(OUT / "ois_baseline_risk_coverage_70.csv", index=False)
    (OUT / "ois_baseline_summary.md").write_text(summary, encoding="utf-8")
    log(log_lines, f"OIS baseline rows: auc={len(auc_df)}, coverage={len(cov_df)}")

    h3, h3_summary = h3_per_stratum(risk)
    h3.to_csv(OUT / "h3_per_stratum_70coverage.csv", index=False)
    (OUT / "h3_per_stratum_70coverage_summary.md").write_text(h3_summary, encoding="utf-8")
    log(log_lines, f"H3 per-stratum rows: {len(h3)}")

    (OUT / "run_config.json").write_text(json.dumps(run_config(), indent=2, ensure_ascii=False), encoding="utf-8")
    log(log_lines, "Completed P0 patch analysis.")
    (OUT / "run_log.txt").write_text("\n".join(log_lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
