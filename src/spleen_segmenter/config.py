"""Study settings, read from the environment or an ignored ``.env`` file."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv


def _as_bool(name: str, default: bool) -> bool:
    value = os.getenv(name, "").strip().lower()
    if not value:
        return default
    if value in {"1", "true", "yes", "on"}:
        return True
    if value in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be true or false")


def _as_seconds(name: str, default: int) -> int:
    seconds = int(os.getenv(name, "").strip() or default)
    if seconds <= 0:
        raise ValueError(f"{name} must be positive")
    return seconds


@dataclass(frozen=True, slots=True)
class Settings:
    """Folders and service addresses. Printing it never shows the Orthanc server or login."""

    ct_dir: Path
    radiologist_source_dir: Path | None
    radiologist_dir: Path
    monai_dir: Path
    report_dir: Path
    monai_label_url: str
    monai_label_timeout_seconds: int
    orthanc_verify_tls: bool
    orthanc_timeout_seconds: int
    orthanc_url: str = field(repr=False)
    orthanc_username: str = field(repr=False)
    orthanc_password: str = field(repr=False)

    @classmethod
    def from_env(cls, root: str | Path = ".") -> Settings:
        """Read settings; relative folders are taken from ``root``.

        The Orthanc address and login may be blank: only importing CTs needs them.
        """
        root = Path(root).expanduser().resolve()
        load_dotenv(root / ".env", override=False)

        def folder(name: str, default: str) -> Path:
            return root / Path(os.getenv(name, "").strip() or default).expanduser()

        source = os.getenv("RADIOLOGIST_SOURCE_DIR", "").strip()
        return cls(
            ct_dir=folder("CT_NIFTI_DIR", "data/ct"),
            radiologist_source_dir=root / Path(source).expanduser() if source else None,
            radiologist_dir=folder("RADIOLOGIST_MASK_DIR", "data/radiologist_masks"),
            monai_dir=folder("PREDICTION_DIR", "data/predictions"),
            report_dir=folder("REPORT_DIR", "reports"),
            monai_label_url=os.getenv("MONAI_LABEL_URL", "").strip() or "http://127.0.0.1:8000",
            monai_label_timeout_seconds=_as_seconds("MONAI_LABEL_TIMEOUT_SECONDS", 1800),
            orthanc_url=os.getenv("ORTHANC_URL", "").strip(),
            orthanc_verify_tls=_as_bool("ORTHANC_VERIFY_TLS", True),
            orthanc_timeout_seconds=_as_seconds("ORTHANC_TIMEOUT_SECONDS", 120),
            orthanc_username=os.getenv("ORTHANC_USERNAME", ""),
            orthanc_password=os.getenv("ORTHANC_PASSWORD", ""),
        )

    def make_folders(self) -> None:
        for path in (self.ct_dir, self.radiologist_dir, self.monai_dir, self.report_dir):
            path.mkdir(parents=True, exist_ok=True)
