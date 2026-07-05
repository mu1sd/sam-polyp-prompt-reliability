import argparse
import json
import os
import platform
import shutil
import ssl
import subprocess
import sys
import urllib.request
from pathlib import Path

import _bootstrap  # noqa: F401
import yaml

REPOS = {
    "mobilesam": ("MobileSAM", "https://github.com/ChaoningZhang/MobileSAM.git"),
    "efficientsam": ("EfficientSAM", "https://github.com/yformer/EfficientSAM.git"),
    "medsam": ("MedSAM", "https://github.com/bowang-lab/MedSAM.git"),
    "sam": ("SAM", "https://github.com/facebookresearch/segment-anything.git"),
}

CHECKPOINTS = {
    "mobilesam": {
        "filename": "mobile_sam.pt",
        "urls": [
            "https://github.com/ChaoningZhang/MobileSAM/releases/download/v1.0/mobile_sam.pt",
            "https://raw.githubusercontent.com/ChaoningZhang/MobileSAM/master/weights/mobile_sam.pt",
        ],
        "repo_globs": ["weights/mobile_sam.pt", "**/mobile_sam.pt"],
    },
    "efficientsam": {
        "filename": "efficient_sam_vitt.pt",
        "urls": [
            "https://huggingface.co/yunyangx/EfficientSAM/resolve/main/efficient_sam_vitt.pt",
            "https://raw.githubusercontent.com/yformer/EfficientSAM/main/weights/efficient_sam_vitt.pt",
        ],
        "repo_globs": ["weights/efficient_sam_vitt.pt", "**/efficient_sam_vitt.pt"],
    },
    "medsam": {
        "filename": "medsam_vit_b.pth",
        "urls": [
            "https://zenodo.org/records/10689643/files/medsam_vit_b.pth?download=1",
        ],
        "repo_globs": ["**/medsam_vit_b.pth", "**/MedSAM*.pth"],
    },
    "sam": {
        "filename": "sam_vit_b_01ec64.pth",
        "urls": [
            "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth",
        ],
        "repo_globs": ["**/sam_vit_b_01ec64.pth"],
    },
}


def run(cmd, cwd=None, timeout=600):
    proc = subprocess.run(cmd, cwd=cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    return {"cmd": " ".join(cmd), "returncode": proc.returncode, "output": proc.stdout[-4000:]}


def env_info():
    info = {
        "os": platform.system(),
        "platform": platform.platform(),
        "python": sys.version.replace("\n", " "),
        "torch": None,
        "torchvision": None,
        "cuda_available": False,
        "device": "cpu",
    }
    try:
        import torch

        info["torch"] = torch.__version__
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["device"] = "cuda" if info["cuda_available"] else "cpu"
    except Exception as exc:
        info["torch_error"] = str(exc)
    try:
        import torchvision

        info["torchvision"] = torchvision.__version__
    except Exception as exc:
        info["torchvision_error"] = str(exc)
    try:
        import timm

        info["timm"] = timm.__version__
    except Exception as exc:
        info["timm_error"] = str(exc)
    return info


def default_root():
    if platform.system().lower() == "windows":
        return Path.home() / "Desktop" / "promptable_models"
    return Path("/home/models/promptable_models")


def ensure_light_dependencies(install_missing):
    result = {}
    missing = []
    for mod in ["timm"]:
        try:
            __import__(mod)
            result[mod] = "present"
        except Exception:
            missing.append(mod)
            result[mod] = "missing"
    if missing and install_missing:
        cmd = [sys.executable, "-m", "pip", "install", *missing]
        result["pip_install"] = run(cmd, timeout=1200)
    return result


def clone_or_status(name, target, url, update=False):
    if target.exists():
        visible_entries = [p for p in target.iterdir() if p.name != ".git"]
        if not visible_entries and (target / ".git").exists():
            fetch = run(["git", "fetch", "--depth", "1", "origin", "HEAD"], cwd=target, timeout=600)
            checkout = run(["git", "checkout", "-f", "FETCH_HEAD"], cwd=target, timeout=600)
            return {
                "repo_exists": target.exists(),
                "action": "recover_empty_checkout",
                "fetch": fetch,
                "checkout": checkout,
            }
        status = run(["git", "status", "--short"], cwd=target, timeout=120)
        if update:
            status["pull"] = run(["git", "pull", "--ff-only"], cwd=target, timeout=600)
        return {"repo_exists": True, "action": "status", **status}
    target.parent.mkdir(parents=True, exist_ok=True)
    cloned = run(["git", "clone", "--depth", "1", url, str(target)], timeout=1200)
    return {"repo_exists": target.exists(), "action": "clone", **cloned}


def download_file(url, dest, max_seconds=300):
    import time

    start = time.monotonic()
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    contexts = [None, ssl._create_unverified_context()]
    last_exc = None
    for context in contexts:
        try:
            kwargs = {"timeout": 60}
            if context is not None:
                kwargs["context"] = context
            with urllib.request.urlopen(req, **kwargs) as resp:
                with open(dest, "wb") as f:
                    while True:
                        if time.monotonic() - start > max_seconds:
                            raise TimeoutError(f"checkpoint download exceeded {max_seconds}s")
                        chunk = resp.read(1024 * 1024)
                        if not chunk:
                            break
                        f.write(chunk)
            last_exc = None
            break
        except ssl.SSLError as exc:
            last_exc = exc
            continue
        except Exception as exc:
            last_exc = exc
            break
    if last_exc is not None:
        raise last_exc
    if not dest.exists() or dest.stat().st_size < 1024 * 1024:
        raise RuntimeError(f"downloaded file is missing or too small: {dest}")


def find_repo_checkpoint(repo_dir, patterns):
    for pattern in patterns:
        for path in repo_dir.glob(pattern):
            if path.is_file() and path.stat().st_size > 1024 * 1024:
                return path
    return None


def ensure_checkpoint(model_name, repo_dir, checkpoint_dir, timeout_seconds=300):
    meta = CHECKPOINTS[model_name]
    dest = checkpoint_dir / meta["filename"]
    if dest.exists() and dest.stat().st_size > 1024 * 1024:
        return {"checkpoint_exists": True, "checkpoint": str(dest), "action": "exists", "errors": []}

    errors = []
    if repo_dir.exists():
        found = find_repo_checkpoint(repo_dir, meta["repo_globs"])
        if found:
            shutil.copy2(found, dest)
            return {"checkpoint_exists": True, "checkpoint": str(dest), "action": f"copied_from_repo:{found}", "errors": []}

    for url in meta["urls"]:
        try:
            download_file(url, dest, max_seconds=timeout_seconds)
            return {"checkpoint_exists": True, "checkpoint": str(dest), "action": f"downloaded:{url}", "errors": errors}
        except Exception as exc:
            errors.append({"url": url, "error": str(exc)})
            if dest.exists() and dest.stat().st_size < 1024 * 1024:
                dest.unlink()
    return {"checkpoint_exists": dest.exists(), "checkpoint": str(dest), "action": "failed", "errors": errors}


def update_config(config_path, root):
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
    cfg["models"] = ["mobilesam", "efficientsam", "medsam", "sam"]
    cfg.setdefault("model_repos", {})
    cfg.setdefault("model_weights", {})
    for key, (dirname, _) in REPOS.items():
        cfg["model_repos"][key] = str((root / dirname).resolve()).replace("\\", "/")
        cfg["model_weights"][key] = str((root / "checkpoints" / CHECKPOINTS[key]["filename"]).resolve()).replace("\\", "/")
    cfg["device"] = "cuda_if_available"
    cfg.setdefault("inference", {})
    cfg["inference"]["box_only_debug"] = True
    cfg["inference"]["point_prompt_debug"] = False
    cfg.setdefault("run_settings", {})
    cfg["run_settings"]["skip_unavailable_models"] = True
    cfg["run_settings"]["save_prediction_masks"] = True
    cfg["run_settings"]["save_debug_visualizations"] = True
    Path(config_path).write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")


def write_markdown(summary, path):
    lines = [
        "# Promptable Model Setup Summary",
        "",
        "## Environment",
    ]
    env = summary["environment"]
    for key in ["os", "platform", "python", "torch", "torchvision", "cuda_available", "device", "timm", "timm_error"]:
        if key in env:
            lines.append(f"- {key}: {env[key]}")
    lines += ["", "## Models"]
    for name, rec in summary["models"].items():
        lines += [
            f"### {name}",
            f"- repo_dir: `{rec['repo_dir']}`",
            f"- repo_exists: {rec['repo_exists']}",
            f"- checkpoint: `{rec['checkpoint']}`",
            f"- checkpoint_exists: {rec['checkpoint_exists']}",
            f"- repo_action: {rec['repo_action']}",
            f"- checkpoint_action: {rec['checkpoint_action']}",
        ]
        if rec["checkpoint_errors"]:
            lines.append("- checkpoint_errors:")
            for err in rec["checkpoint_errors"]:
                lines.append(f"  - {err['url']}: {err['error']}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_manual(summary, path):
    lines = [
        "# Manual model setup instructions",
        "",
        "以下模型仍需要手动处理 repo 或 checkpoint。不要使用 fake checkpoint。",
        "",
    ]
    for name, rec in summary["models"].items():
        if rec["repo_exists"] and rec["checkpoint_exists"]:
            continue
        lines += [
            f"## {name}",
            f"- repo_dir: `{rec['repo_dir']}`",
            f"- checkpoint: `{rec['checkpoint']}`",
            f"- repo_exists: {rec['repo_exists']}",
            f"- checkpoint_exists: {rec['checkpoint_exists']}",
            "- 重新运行：",
            "```powershell",
            "python experiments/scripts/setup_promptable_models.py --config experiments/configs/kvasir_pilot.yaml",
            "python experiments/scripts/check_model_availability.py --config experiments/configs/kvasir_pilot.yaml",
            "```",
            "",
        ]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="")
    parser.add_argument("--config", default="experiments/configs/kvasir_pilot.yaml")
    parser.add_argument("--update", action="store_true")
    parser.add_argument("--no_install_missing", action="store_true")
    parser.add_argument("--checkpoint_timeout_seconds", type=int, default=300)
    args = parser.parse_args()

    root = Path(args.root) if args.root else default_root()
    root.mkdir(parents=True, exist_ok=True)
    (root / "checkpoints").mkdir(parents=True, exist_ok=True)
    for dirname, _ in REPOS.values():
        (root / dirname).parent.mkdir(parents=True, exist_ok=True)

    summary = {
        "environment": env_info(),
        "root": str(root),
        "dependency_setup": ensure_light_dependencies(not args.no_install_missing),
        "models": {},
    }
    summary["environment_after_dependency_setup"] = env_info()

    for key, (dirname, url) in REPOS.items():
        repo_dir = root / dirname
        repo_status = clone_or_status(key, repo_dir, url, update=args.update)
        ckpt_status = ensure_checkpoint(key, repo_dir, root / "checkpoints", timeout_seconds=args.checkpoint_timeout_seconds)
        summary["models"][key] = {
            "repo_dir": str(repo_dir),
            "repo_exists": repo_dir.exists(),
            "repo_action": repo_status.get("action"),
            "repo_status": repo_status,
            "checkpoint": ckpt_status["checkpoint"],
            "checkpoint_exists": bool(Path(ckpt_status["checkpoint"]).exists()),
            "checkpoint_action": ckpt_status["action"],
            "checkpoint_errors": ckpt_status["errors"],
        }

    update_config(args.config, root)
    results_dir = Path("experiments/results")
    write_markdown(summary, results_dir / "model_setup_summary.md")
    if any((not r["repo_exists"]) or (not r["checkpoint_exists"]) for r in summary["models"].values()):
        write_manual(summary, results_dir / "model_manual_setup_instructions.md")
    print(json.dumps(summary, indent=2, ensure_ascii=False)[:6000])


if __name__ == "__main__":
    main()
