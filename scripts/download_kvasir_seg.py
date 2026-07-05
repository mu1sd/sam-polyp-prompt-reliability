import argparse
import json
import os
import shutil
import urllib.request
import zipfile
from pathlib import Path

import _bootstrap  # noqa: F401
import yaml

from experiments.datasets.kvasir_dataset import list_image_mask_pairs
from experiments.utils.io import ensure_dir, read_image, read_mask, save_json

OFFICIAL_URLS = [
    "https://datasets.simula.no/downloads/kvasir-seg.zip",
    "https://datasets.simula.no/kvasir-seg/Kvasir-SEG.zip",
    "https://datasets.simula.no/downloads/Kvasir-SEG.zip",
    "https://datasets.simula.no/kvasir-seg.zip",
]

IMAGE_NAMES = {"images", "image", "imgs", "jpegimages", "original", "originals"}
MASK_NAMES = {"masks", "mask", "ground_truth", "ground truth", "groundtruth", "gt", "annotations"}


def download_file(url, dest):
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        status = getattr(resp, "status", 200)
        if status >= 400:
            raise RuntimeError(f"HTTP status {status}")
        with open(dest, "wb") as f:
            shutil.copyfileobj(resp, f)
    if dest.stat().st_size < 1024 * 1024:
        raise RuntimeError(f"Downloaded file is unexpectedly small: {dest.stat().st_size} bytes")


def try_download(raw_dir, force=False):
    existing = sorted(raw_dir.glob("*.zip"))
    if existing and not force:
        return existing[0], []
    errors = []
    for url in OFFICIAL_URLS:
        dest = raw_dir / Path(url).name
        try:
            download_file(url, dest)
            return dest, errors
        except Exception as exc:
            errors.append({"url": url, "error": str(exc)})
            if dest.exists() and dest.stat().st_size < 1024 * 1024:
                dest.unlink()
    existing = sorted(raw_dir.glob("*.zip"))
    return (existing[0] if existing else None), errors


def extract_zip(zip_path, raw_dir, force=False):
    extract_dir = raw_dir / "extracted"
    if extract_dir.exists() and force:
        shutil.rmtree(extract_dir)
    ensure_dir(extract_dir)
    marker = extract_dir / ".extracted"
    if not marker.exists() or force:
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(extract_dir)
        marker.write_text(str(zip_path), encoding="utf-8")
    return extract_dir


def count_readable_images(directory):
    count = 0
    grayish = 0
    nonempty_masks = 0
    for p in list(Path(directory).rglob("*"))[:2000]:
        if not p.is_file() or p.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}:
            continue
        try:
            img = read_image(p)
            mask = read_mask(p)
            count += 1
            if img.ndim == 3 and abs(img[..., 0].astype("int32") - img[..., 1].astype("int32")).mean() < 2 and abs(img[..., 1].astype("int32") - img[..., 2].astype("int32")).mean() < 2:
                grayish += 1
            if mask.sum() > 0:
                nonempty_masks += 1
        except Exception:
            pass
    return count, grayish, nonempty_masks


def find_data_dirs(extract_dir):
    dirs = [d for d in extract_dir.rglob("*") if d.is_dir()]
    scored = []
    for d in dirs:
        n, grayish, nonempty = count_readable_images(d)
        if n:
            lname = d.name.lower()
            scored.append({"dir": d, "n": n, "grayish": grayish, "nonempty": nonempty, "name": lname})
    image_candidates = sorted(
        [s for s in scored if s["name"] in IMAGE_NAMES or "image" in s["name"]],
        key=lambda s: (s["n"], -s["grayish"]),
        reverse=True,
    )
    mask_candidates = sorted(
        [s for s in scored if s["name"] in MASK_NAMES or "mask" in s["name"] or "ground" in s["name"]],
        key=lambda s: (s["n"], s["grayish"], s["nonempty"]),
        reverse=True,
    )
    if not image_candidates or not mask_candidates:
        # Fallback: choose the largest color-ish dir for images and largest gray-ish dir for masks.
        image_candidates = sorted(scored, key=lambda s: (s["n"], -s["grayish"]), reverse=True)
        mask_candidates = sorted(scored, key=lambda s: (s["grayish"], s["n"]), reverse=True)
    if not image_candidates or not mask_candidates:
        raise RuntimeError("Could not identify image/mask directories after extraction.")
    return image_candidates[0]["dir"], mask_candidates[0]["dir"]


def normalize_dir(src, dst):
    src = Path(src).resolve()
    dst = Path(dst)
    if dst.exists() or dst.is_symlink():
        if dst.resolve() == src:
            return
        if dst.is_symlink() or dst.is_file():
            dst.unlink()
        else:
            shutil.rmtree(dst)
    try:
        os.symlink(src, dst, target_is_directory=True)
    except Exception:
        shutil.copytree(src, dst)


def update_config(config_path, image_dir, mask_dir):
    path = Path(config_path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    cfg["image_dir"] = str(image_dir).replace("\\", "/")
    cfg["mask_dir"] = str(mask_dir).replace("\\", "/")
    path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")


def validate_basic(root, image_dir, mask_dir):
    pairs = list_image_mask_pairs(image_dir, mask_dir)
    checks = []
    for pair in pairs[:10]:
        rec = {"image_id": pair["image_id"], "ok": False, "mask_nonempty": False, "size_match": False, "error": ""}
        try:
            img = read_image(pair["image_path"])
            mask = read_mask(pair["mask_path"])
            rec["size_match"] = img.shape[:2] == mask.shape[:2]
            rec["mask_nonempty"] = bool(mask.sum() > 0)
            rec["ok"] = rec["size_match"] and rec["mask_nonempty"]
        except Exception as exc:
            rec["error"] = str(exc)
        checks.append(rec)
    result = {
        "root": str(root),
        "image_dir": str(image_dir),
        "mask_dir": str(mask_dir),
        "num_images": len([p for p in Path(image_dir).rglob("*") if p.is_file()]),
        "num_masks": len([p for p in Path(mask_dir).rglob("*") if p.is_file()]),
        "num_matched_pairs": len(pairs),
        "first_10_checks": checks,
        "valid": bool(pairs and all(c["ok"] for c in checks)),
    }
    save_json(result, Path(root) / "dataset_check.json")
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="datasets/Kvasir-SEG")
    parser.add_argument("--config", default="experiments/configs/kvasir_pilot.yaml")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip_download_if_exists", action="store_true")
    args = parser.parse_args()

    root = ensure_dir(args.root)
    raw_dir = ensure_dir(root / "raw")
    ensure_dir(root.parent)
    ensure_dir(root / "images")
    ensure_dir(root / "masks")

    zip_path = None
    errors = []
    existing = sorted(raw_dir.glob("*.zip"))
    if existing and args.skip_download_if_exists:
        zip_path = existing[0]
    else:
        zip_path, errors = try_download(raw_dir, force=args.force)

    if zip_path is None:
        failure = {
            "status": "download_failed",
            "download_errors": errors,
            "manual_instruction": f"Download Kvasir-SEG zip from https://datasets.simula.no/kvasir-seg/ into {raw_dir}, then rerun this script with --skip_download_if_exists.",
        }
        save_json(failure, root / "download_status.json")
        print(json.dumps(failure, indent=2))
        return

    extract_dir = extract_zip(zip_path, raw_dir, force=args.force)
    image_src, mask_src = find_data_dirs(extract_dir)
    final_image_dir = root / "images"
    final_mask_dir = root / "masks"
    normalize_dir(image_src, final_image_dir)
    normalize_dir(mask_src, final_mask_dir)
    check = validate_basic(root, final_image_dir, final_mask_dir)
    update_config(args.config, final_image_dir, final_mask_dir)
    status = {
        "status": "ok",
        "zip_path": str(zip_path),
        "extract_dir": str(extract_dir),
        "image_src": str(image_src),
        "mask_src": str(mask_src),
        "image_dir": str(final_image_dir),
        "mask_dir": str(final_mask_dir),
        "dataset_check": check,
        "download_errors_before_success": errors,
    }
    save_json(status, root / "download_status.json")
    print(json.dumps(status, indent=2)[:4000])


if __name__ == "__main__":
    main()
