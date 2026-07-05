import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import _bootstrap  # noqa: F401

from experiments.models.model_factory import create_model
from _bootstrap import add_common_args, load_config


def main():
    parser = add_common_args(argparse.ArgumentParser())
    args = parser.parse_args()
    cfg = load_config(args.config)
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    repos = cfg.get("model_repos", {})
    weights = cfg.get("model_weights", {})
    dummy = np.zeros((128, 128, 3), dtype=np.uint8)
    dummy[24:96, 24:96] = 180
    box = [20, 20, 100, 100]
    for model_name in cfg.get("models", []):
        row = {
            "model": model_name,
            "repo_dir": repos.get(model_name, ""),
            "checkpoint": weights.get(model_name, ""),
            "repo_exists": bool(repos.get(model_name)) and Path(repos.get(model_name)).exists(),
            "checkpoint_exists": bool(weights.get(model_name)) and Path(weights.get(model_name)).exists(),
            "import_ok": False,
            "instantiate_ok": False,
            "dummy_forward_ok": False,
            "supports_box": None,
            "supports_point": None,
            "available": False,
            "error": "",
        }
        try:
            model = create_model(model_name, cfg)
            row["instantiate_ok"] = True
            row["import_ok"] = True
            row["supports_box"] = getattr(model, "supports_box", None)
            row["supports_point"] = getattr(model, "supports_points", None)
            try:
                model.set_image(dummy)
                pred, score, extra = model.predict(box=box)
                row["dummy_forward_ok"] = pred is not None
            except Exception as exc:
                row["error"] = f"dummy_forward_error={exc}"
            row["available"] = bool(
                row["repo_exists"]
                and row["checkpoint_exists"]
                and row["import_ok"]
                and row["instantiate_ok"]
                and row["dummy_forward_ok"]
                and row["supports_box"]
            )
        except Exception as exc:
            row["error"] = str(exc)
        rows.append(row)
    pd.DataFrame(rows).to_csv(out_dir / "model_availability.csv", index=False)
    print(out_dir / "model_availability.csv")


if __name__ == "__main__":
    main()
