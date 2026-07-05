import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_config(path):
    import yaml

    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def add_common_args(parser):
    parser.add_argument("--config", default="experiments/configs/kvasir_pilot.yaml")
    parser.add_argument("--max_samples", type=int, default=None)
    parser.add_argument("--debug", action="store_true")
    return parser
