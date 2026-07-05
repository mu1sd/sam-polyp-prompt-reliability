import argparse
from pathlib import Path

import _bootstrap  # noqa: F401

from experiments.inference.run_prompt_inference import run_inference
from experiments.utils.logger import setup_logger
from _bootstrap import add_common_args, load_config


def main():
    parser = add_common_args(argparse.ArgumentParser())
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    out_dir = Path(cfg["output_dir"])
    logger = setup_logger(out_dir / "logs" / f"03_inference_{args.model}.log")
    rows = run_inference(
        cfg,
        out_dir / "perturbed_prompts.json",
        args.model,
        out_dir / f"inference_{args.model}.csv",
        out_dir / "raw_predictions",
        max_samples=args.max_samples,
        logger=logger,
    )
    logger.info("Inference rows: %d", len(rows))


if __name__ == "__main__":
    main()
