"""Shared helpers for experiment scripts: dated run folders, config, commit hash."""
import datetime
import json
import os
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run_dir(name):
    """runs/<YYYY-MM-DD>_<name>, never reused (SIM: runs/README.md)."""
    d = os.path.join(ROOT, "runs", f"{datetime.date.today().isoformat()}_{name}")
    os.makedirs(d, exist_ok=False)
    return d


def commit():
    try:
        out = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT,
                             capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "detective", "experiments"],
                               cwd=ROOT, capture_output=True, text=True).stdout.strip()
        return out + ("+dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def save_config(d, **cfg):
    cfg["commit"] = commit()
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
