import argparse
from pathlib import Path

import _bootstrap  # noqa: F401

from experiments.utils.io import load_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompt_json", required=True)
    args = parser.parse_args()
    data = load_json(args.prompt_json)
    n = len(data)
    missing = 0
    for r in data:
        p = r.get("prompts", {})
        if not p.get("ideal_box"):
            missing += 1
    print(f"records={n}")
    print(f"missing_ideal_box={missing}")
    print(f"path={Path(args.prompt_json).resolve()}")


if __name__ == "__main__":
    main()
