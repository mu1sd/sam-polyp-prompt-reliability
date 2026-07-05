import argparse
import json
import random
from pathlib import Path

import cv2
import numpy as np

import _bootstrap  # noqa: F401

from experiments.datasets.kvasir_dataset import list_image_mask_pairs
from experiments.utils.io import ensure_dir, read_image, read_mask, save_json
from experiments.utils.visualization import overlay_mask


def mask_boundary(mask):
    kernel = np.ones((3, 3), np.uint8)
    eroded = cv2.erode(mask.astype(np.uint8), kernel, iterations=1)
    return (mask.astype(np.uint8) - eroded) > 0


def unique_stats(mask):
    vals, counts = np.unique(mask, return_counts=True)
    return {str(int(v)): int(c) for v, c in zip(vals, counts)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_dir", required=True)
    parser.add_argument("--mask_dir", required=True)
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--sample_count", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    image_dir = Path(args.image_dir)
    mask_dir = Path(args.mask_dir)
    out_json = Path(args.output_json)
    vis_dir = ensure_dir(out_json.parent / "vis_check")

    pairs = list_image_mask_pairs(image_dir, mask_dir)
    image_stems = {p.stem for p in image_dir.rglob("*") if p.is_file()}
    mask_stems = {p.stem for p in mask_dir.rglob("*") if p.is_file()}
    rng = random.Random(args.seed)
    sample_pairs = pairs[:]
    rng.shuffle(sample_pairs)
    sample_pairs = sample_pairs[: args.sample_count]

    checks = []
    mask_unique_aggregate = {}
    for i, pair in enumerate(sample_pairs):
        rec = {
            "image_id": pair["image_id"],
            "read_ok": False,
            "size_match": False,
            "mask_nonempty": False,
            "mask_unique": {},
            "error": "",
        }
        try:
            image = read_image(pair["image_path"])
            mask = read_mask(pair["mask_path"])
            raw_mask = cv2.imread(pair["mask_path"], cv2.IMREAD_GRAYSCALE)
            rec["read_ok"] = True
            rec["size_match"] = image.shape[:2] == mask.shape[:2]
            rec["mask_nonempty"] = bool(mask.sum() > 0)
            rec["mask_unique"] = unique_stats(raw_mask if raw_mask is not None else mask)
            for k, v in rec["mask_unique"].items():
                mask_unique_aggregate[k] = mask_unique_aggregate.get(k, 0) + v
            if i < 20:
                out = overlay_mask(image, mask, color=(0, 255, 0), alpha=0.35)
                boundary = mask_boundary(mask)
                out[boundary] = [255, 0, 0]
                cv2.imwrite(str(vis_dir / f"{pair['image_id']}.png"), cv2.cvtColor(out, cv2.COLOR_RGB2BGR))
        except Exception as exc:
            rec["error"] = str(exc)
        checks.append(rec)

    result = {
        "image_dir": str(image_dir),
        "mask_dir": str(mask_dir),
        "num_images": len(image_stems),
        "num_masks": len(mask_stems),
        "num_matched_pairs": len(pairs),
        "unmatched_images": sorted(image_stems - mask_stems)[:100],
        "unmatched_masks": sorted(mask_stems - image_stems)[:100],
        "sample_count": len(sample_pairs),
        "sample_checks": checks,
        "all_sample_read_ok": all(c["read_ok"] for c in checks) if checks else False,
        "all_sample_size_match": all(c["size_match"] for c in checks) if checks else False,
        "all_sample_masks_nonempty": all(c["mask_nonempty"] for c in checks) if checks else False,
        "mask_unique_aggregate": mask_unique_aggregate,
        "vis_check_dir": str(vis_dir),
    }
    save_json(result, out_json)
    print(json.dumps(result, indent=2)[:2000])


if __name__ == "__main__":
    main()
