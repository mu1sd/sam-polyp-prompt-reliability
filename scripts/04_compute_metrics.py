import argparse
from pathlib import Path

import cv2
import pandas as pd

import _bootstrap  # noqa: F401

from experiments.metrics.segmentation_metrics import all_metrics
from experiments.utils.io import ensure_dir, read_mask
from experiments.utils.logger import setup_logger
from _bootstrap import add_common_args, load_config

METRIC_COLUMNS = [
    "image_id",
    "model",
    "prompt_id",
    "prompt_family",
    "prompt_type",
    "rho",
    "scale",
    "stress_only",
    "mask_path",
    "inference_time_ms",
    "success",
    "skipped",
    "error",
    "dice",
    "iou",
    "precision",
    "recall",
    "pred_area",
    "gt_area",
]


def main():
    parser = add_common_args(argparse.ArgumentParser())
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    out_dir = Path(cfg["output_dir"])
    logger = setup_logger(out_dir / "logs" / f"04_metrics_{args.model}.log")
    inf_csv = out_dir / f"inference_{args.model}.csv"
    if not inf_csv.exists():
        logger.error("Missing inference CSV: %s", inf_csv)
        pd.DataFrame(columns=METRIC_COLUMNS).to_csv(out_dir / f"metrics_{args.model}.csv", index=False)
        return
    df = pd.read_csv(inf_csv)
    if len(df) == 0:
        pd.DataFrame(columns=METRIC_COLUMNS).to_csv(out_dir / f"metrics_{args.model}.csv", index=False)
        logger.warning("Inference CSV has no rows: %s", inf_csv)
        return
    rows = []
    for _, r in df.iterrows():
        row = r.to_dict()
        if not bool(r.get("success")) or not str(r.get("mask_path", "")):
            row.update({"dice": None, "iou": None, "precision": None, "recall": None, "pred_area": None, "gt_area": None})
            rows.append(row)
            continue
        try:
            pred = (cv2.imread(str(r["mask_path"]), cv2.IMREAD_GRAYSCALE) > 0).astype("uint8")
            gt = read_mask(r["mask_path"].replace("raw_predictions", "__NO_GT__"))  # never used; overwritten below
        except Exception:
            gt = None
        try:
            # mask_path is unavailable in inference CSV by design; recover from prompt JSON via prompt_id map.
            from experiments.utils.io import load_json

            prompts = {p["prompt_id"]: p for p in load_json(out_dir / "perturbed_prompts.json")}
            gt = read_mask(prompts[r["prompt_id"]]["mask_path"])
            row.update(all_metrics(pred, gt))
        except Exception as exc:
            row["error"] = (str(row.get("error", "")) + f"; metric_error={exc}").strip("; ")
            row.update({"dice": None, "iou": None, "precision": None, "recall": None, "pred_area": None, "gt_area": None})
        rows.append(row)
    ensure_dir(out_dir)
    pd.DataFrame(rows, columns=METRIC_COLUMNS).to_csv(out_dir / f"metrics_{args.model}.csv", index=False)
    logger.info("Metric rows: %d", len(rows))


if __name__ == "__main__":
    main()
