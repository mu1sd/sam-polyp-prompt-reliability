import argparse
import random
from pathlib import Path

import _bootstrap  # noqa: F401

from experiments.prompts.perturb_prompts import generate_perturbations
from experiments.utils.io import ensure_dir, load_json, read_image, read_mask, save_json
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
    logger = setup_logger(out_dir / "logs" / "02_generate_perturbed_prompts.log")
    base_path = out_dir / "base_prompts.json"
    base = load_json(base_path) if base_path.exists() else []
    rng = random.Random(cfg.get("seed", 42))
    records = []
    vis_dir = out_dir / "vis_perturbed_prompts"
    for rec in base:
        try:
            mask = read_mask(rec["mask_path"])
            new = generate_perturbations(rec, cfg, rng=rng, mask=mask)
            records.extend(new)
            if len(records) < 80:
                image = read_image(rec["image_path"])
                for p in new[:5]:
                    save_prompt_visualization(
                        image,
                        mask,
                        p.get("box"),
                        p.get("points"),
                        vis_dir / p["prompt_family"] / f'{p["prompt_id"]}.png',
                    )
        except Exception as exc:
            logger.error("Failed %s: %s", rec.get("image_id"), exc)
    save_json(records, out_dir / "perturbed_prompts.json")
    logger.info("Generated %d perturbed prompt records.", len(records))


if __name__ == "__main__":
    main()
