"""Record what produced a set of scores, so that a result can be reproduced."""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

PACKAGES = ("nibabel", "numpy", "pandas", "scipy")


def _git(root: Path, *arguments: str) -> str:
    try:
        command = ["git", "-C", str(root), *arguments]
        return subprocess.run(command, check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def write_run_info(root: str | Path, output: str | Path, **details: object) -> dict[str, object]:
    """Save the date, code version, package versions, and model-weight hashes as JSON."""
    root, output = Path(root), Path(output)
    weights = sorted((root / "workspace/apps/radiology/model").glob("*segmentation_spleen*.pt"))
    info = {
        "date_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "code_commit": _git(root, "rev-parse", "HEAD"),
        "uncommitted_changes": _git(root, "status", "--porcelain") != "",
        "python": platform.python_version(),
        "packages": {name: version(name) for name in PACKAGES},
        "model_weights_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in weights
        },
        **details,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    return info
