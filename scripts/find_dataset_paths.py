import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import yaml

from experiments.datasets.kvasir_dataset import list_image_mask_pairs
from experiments.utils.io import ensure_dir, read_image, read_mask, save_json

KEYWORDS = ["kvasir", "kvasir-seg", "cvc", "cvc-clinicdb", "clinicdb", "polyp"]
IMAGE_DIR_NAMES = ["images", "image", "imgs", "original", "originals"]
MASK_DIR_NAMES = ["masks", "mask", "ground_truth", "groundtruth", "gt", "annotations"]


def existing_roots():
    roots = [Path(p) for p in ["/home", "/data", "/datasets", "/mnt", "/root", "/workspace"]]
    cwd = Path.cwd()
    roots += [cwd, cwd.parent, Path.home() / "Documents"]
    seen, out = set(), []
    for r in roots:
        try:
            rr = r.resolve()
        except Exception:
            continue
        if rr.exists() and rr not in seen:
            seen.add(rr)
            out.append(rr)
    return out


def likely_dataset_dir(path: Path):
    name = str(path).lower()
    return any(k in name for k in KEYWORDS)


def find_image_mask_dirs(root: Path, max_dirs=5000):
    candidates = []
    checked = 0
    for d in root.rglob("*"):
        if checked > max_dirs:
            break
        if not d.is_dir():
            continue
        checked += 1
        if not likely_dataset_dir(d):
            continue
        children = {c.name.lower(): c for c in d.iterdir() if c.is_dir()}
        image_dir = next((children[n] for n in IMAGE_DIR_NAMES if n in children), None)
        mask_dir = next((children[n] for n in MASK_DIR_NAMES if n in children), None)
        if image_dir and mask_dir:
            candidates.append((d, image_dir, mask_dir))
    return candidates


def validate_candidate(base, image_dir, mask_dir):
    pairs = list_image_mask_pairs(image_dir, mask_dir)
    ok = False
    for pair in pairs[:5]:
        try:
            img = read_image(pair["image_path"])
            mask = read_mask(pair["mask_path"])
            ok = img.shape[:2] == mask.shape[:2]
        except Exception:
            ok = False
            break
    lname = str(base).lower()
    guess = "Kvasir-SEG" if "kvasir" in lname else "CVC-ClinicDB" if ("clinic" in lname or "cvc" in lname) else "polyp"
    return {
        "dataset_name_guess": guess,
        "dataset_dir": str(base),
        "image_dir": str(image_dir),
        "mask_dir": str(mask_dir),
        "num_images": len([p for p in Path(image_dir).rglob("*") if p.is_file()]),
        "num_masks": len([p for p in Path(mask_dir).rglob("*") if p.is_file()]),
        "num_matched_pairs": len(pairs),
        "valid_sample_check": bool(ok and len(pairs) > 0),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="experiments/results")
    args = parser.parse_args()
    out_dir = ensure_dir(args.output_dir)
    found = []
    seen = set()
    for root in existing_roots():
        for base, image_dir, mask_dir in find_image_mask_dirs(root):
            key = (str(image_dir), str(mask_dir))
            if key in seen:
                continue
            seen.add(key)
            found.append(validate_candidate(base, image_dir, mask_dir))
    save_json(found, out_dir / "dataset_candidates.json")
    valid = [r for r in found if r["valid_sample_check"]]
    if valid:
        best = sorted(valid, key=lambda r: r["num_matched_pairs"], reverse=True)[0]
        suggested = {"image_dir": best["image_dir"], "mask_dir": best["mask_dir"]}
        (out_dir / "suggested_kvasir_config.yaml").write_text(yaml.safe_dump(suggested, sort_keys=False), encoding="utf-8")
    else:
        (out_dir / "suggested_kvasir_config.yaml").write_text(
            "# No valid Kvasir/CVC dataset was found. User must fill image_dir and mask_dir manually.\n",
            encoding="utf-8",
        )
    print(f"dataset_candidates={len(found)}")


if __name__ == "__main__":
    main()
