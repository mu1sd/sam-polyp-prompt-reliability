import argparse
import random
from pathlib import Path

import _bootstrap  # noqa: F401

from experiments.datasets.kvasir_dataset import list_image_mask_pairs
from experiments.prompts.generate_base_prompts import (
    center_foreground_point,
    mask_to_box,
    near_boundary_foreground_point,
    random_foreground_point,
)
from experiments.utils.io import ensure_dir, read_image, read_mask, save_json
from experiments.utils.logger import setup_logger
from experiments.utils.seed import set_global_seed
from experiments.utils.visualization import save_prompt_visualization
from _bootstrap import add_common_args, load_config


def main():
    parser = add_common_args(argparse.ArgumentParser())
    args = parser.parse_args()
    cfg = load_config(args.config)
    set_global_seed(cfg.get("seed", 42))
    out_dir = Path(cfg["output_dir"])
    ensure_dir(out_dir)
    logger = setup_logger(out_dir / "logs" / "01_generate_base_prompts.log")

    image_dir, mask_dir = cfg.get("image_dir"), cfg.get("mask_dir")
    if not image_dir or not mask_dir:
        logger.error("image_dir or mask_dir is empty in config.")
        save_json([], out_dir / "base_prompts.json")
        return

    max_samples = args.max_samples or cfg.get("max_samples")
    sample_ids = None
    sample_ids_file = cfg.get("sample_ids_file")
    if sample_ids_file:
        sample_ids = [
            line.strip()
            for line in Path(sample_ids_file).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    pairs = list_image_mask_pairs(image_dir, mask_dir, max_samples=max_samples, sample_ids=sample_ids)
    rng = random.Random(cfg.get("seed", 42))
    records = []
    vis_dir = out_dir / "vis_base_prompts"
    for pair in pairs:
        try:
            image = read_image(pair["image_path"])
            mask = read_mask(pair["mask_path"])
            if image.shape[:2] != mask.shape[:2]:
                logger.warning("Skipping size mismatch: %s", pair["image_id"])
                continue
            if mask.sum() == 0:
                logger.warning("Skipping empty mask: %s", pair["image_id"])
                continue
            h, w = mask.shape
            box = mask_to_box(mask)
            rec = {
                **pair,
                "height": int(h),
                "width": int(w),
                "prompts": {
                    "ideal_box": box,
                    "center_point": center_foreground_point(mask),
                    "random_fg_point": random_foreground_point(mask, rng),
                    "near_boundary_point": near_boundary_foreground_point(mask, rng),
                },
            }
            records.append(rec)
            if len(records) <= 20:
                pts = [
                    rec["prompts"]["center_point"],
                    rec["prompts"]["random_fg_point"],
                    rec["prompts"]["near_boundary_point"],
                ]
                save_prompt_visualization(image, mask, box, pts, vis_dir / f'{pair["image_id"]}.png')
        except Exception as exc:
            logger.error("Failed %s: %s", pair.get("image_id"), exc)
    save_json(records, out_dir / "base_prompts.json")
    logger.info("Generated %d base prompt records.", len(records))


if __name__ == "__main__":
    main()
