import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import yaml

from experiments.utils.io import ensure_dir, save_json

MODEL_KEYS = {
    "medsam": ["medsam"],
    "efficientsam": ["efficientsam", "efficient_sam"],
    "mobilesam": ["mobilesam", "mobile_sam"],
    "sam": ["segment-anything", "segment_anything", "sam_vit", "sam_model"],
}
WEIGHT_EXTS = {".pth", ".pt", ".ckpt"}


def existing_roots():
    roots = [Path(p) for p in ["/home", "/data", "/root", "/workspace", "/mnt"]]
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


def classify(path):
    text = str(path).lower()
    for model, keys in MODEL_KEYS.items():
        if any(k in text for k in keys):
            return model
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", default="experiments/results")
    args = parser.parse_args()
    out_dir = ensure_dir(args.output_dir)
    repos = {k: [] for k in ["medsam", "efficientsam", "mobilesam", "sam"]}
    weights = []
    for root in existing_roots():
        for p in root.rglob("*"):
            try:
                if p.is_dir():
                    model = classify(p)
                    if model:
                        repos[model].append(p)
                elif p.is_file() and p.suffix.lower() in WEIGHT_EXTS:
                    weights.append(p)
            except Exception:
                continue
    result = {k: [] for k in ["medsam", "efficientsam", "mobilesam", "sam"]}
    for ckpt in weights:
        model = classify(ckpt)
        if model is None:
            continue
        repo = str(sorted(repos.get(model, []), key=lambda x: len(str(x)))[0]) if repos.get(model) else ""
        confidence = "high" if repo else "medium"
        result[model].append(
            {
                "repo_dir": repo,
                "checkpoint": str(ckpt),
                "confidence": confidence,
                "reason": f"filename/path contains {model}-related keyword",
            }
        )
    save_json(result, out_dir / "model_candidates.json")
    suggested = {"model_repos": {}, "model_weights": {}}
    for model in ["medsam", "efficientsam", "mobilesam"]:
        high = [r for r in result.get(model, []) if r["confidence"] == "high"]
        if high:
            suggested["model_repos"][model] = high[0]["repo_dir"]
            suggested["model_weights"][model] = high[0]["checkpoint"]
    if suggested["model_weights"]:
        (out_dir / "suggested_model_config.yaml").write_text(yaml.safe_dump(suggested, sort_keys=False), encoding="utf-8")
    else:
        (out_dir / "suggested_model_config.yaml").write_text(
            "# No high-confidence local MedSAM/EfficientSAM/MobileSAM checkpoint was found.\n",
            encoding="utf-8",
        )
    print(out_dir / "model_candidates.json")


if __name__ == "__main__":
    main()
