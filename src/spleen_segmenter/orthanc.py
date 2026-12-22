"""Privacy-conscious Orthanc CT import helpers."""

from __future__ import annotations

import csv
import re
import shutil
import stat
import subprocess
import tempfile
import warnings
import zipfile
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath
from typing import Any

import requests
from requests.adapters import HTTPAdapter
from requests.auth import HTTPBasicAuth
from requests.exceptions import HTTPError
from urllib3.util.retry import Retry

_SAFE_CASE_ID = re.compile(r"[^A-Za-z0-9._-]+")
_SERIES_FIND_TAGS = {
    "Modality",
    "SeriesDescription",
    "SeriesNumber",
    "SeriesInstanceUID",
    "ProtocolName",
    "BodyPartExamined",
    "Manufacturer",
    "ManufacturerModelName",
}


def _orthanc_error_detail(response: requests.Response | None) -> str:
    if response is None:
        return ""
    try:
        payload = response.json()
    except ValueError:
        return ""
    if not isinstance(payload, dict):
        return ""
    message = payload.get("Message") or payload.get("OrthancError")
    if isinstance(message, str) and message.strip():
        return f": {message.strip()[:300]}"
    return ""


@dataclass(frozen=True, slots=True)
class SeriesRecord:
    """Non-identifying subset of Orthanc series metadata."""

    orthanc_series_id: str
    modality: str
    series_description: str
    series_number: str
    instance_count: int | None


@dataclass(frozen=True, slots=True)
class ImportRecord:
    case_id: str
    orthanc_series_id: str
    ct_path: str


def safe_case_id(value: str) -> str:
    """Normalize an identifier for filenames without exposing DICOM tags."""
    normalized = _SAFE_CASE_ID.sub("_", value.strip()).strip("._-")
    if not normalized or normalized in {".", ".."}:
        raise ValueError("case_id must contain at least one letter or digit")
    if len(normalized) > 128:
        raise ValueError("case_id must be 128 characters or fewer")
    return normalized


class OrthancClient:
    """Minimal Orthanc REST client that never logs credentials."""

    def __init__(
        self,
        base_url: str,
        *,
        username: str = "",
        password: str = "",
        verify_tls: bool = True,
        timeout_seconds: int = 120,
    ) -> None:
        if bool(username) != bool(password):
            raise ValueError("Orthanc username and password must be supplied together")
        if not base_url.startswith(("https://", "http://")):
            raise ValueError("The Orthanc URL must begin with https:// or http://")
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds
        self.session = requests.Session()
        self.session.verify = verify_tls
        if username:
            self.session.auth = HTTPBasicAuth(username, password)
        retries = Retry(
            total=3,
            connect=3,
            read=3,
            status=3,
            backoff_factor=0.5,
            status_forcelist=(429, 502, 503, 504),
            allowed_methods=frozenset({"GET", "POST"}),
        )
        self.session.mount("https://", HTTPAdapter(max_retries=retries))
        self.session.mount("http://", HTTPAdapter(max_retries=retries))

    def _request(self, method: str, path: str, **kwargs: Any) -> requests.Response:
        url = f"{self.base_url}/{path.lstrip('/')}"
        response = self.session.request(
            method,
            url,
            timeout=self.timeout_seconds,
            **kwargs,
        )
        try:
            response.raise_for_status()
        except HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else None
            if status == 401:
                raise PermissionError(
                    "Orthanc rejected the username/password (HTTP 401 Basic auth). "
                    "Type the Orthanc REST user from the server config; do not put "
                    "credentials inside the input()/getpass() prompt text, and do not "
                    "use the Hostinger or Tailscale account unless that is also the "
                    "Orthanc RegisteredUsers login."
                ) from exc
            if status == 404:
                raise FileNotFoundError(
                    "Orthanc REST path was not found. Confirm the URL is the Orthanc "
                    "API root (it should serve /system), not a website homepage."
                ) from exc
            if status is not None and status >= 500:
                raise RuntimeError(
                    f"Orthanc {status} from {url}{_orthanc_error_detail(exc.response)}"
                ) from exc
            raise
        return response

    def system_info(self) -> dict[str, str]:
        """Return a strict, non-identifying subset of `/system`."""
        payload = self._request("GET", "/system").json()
        return {
            key: str(payload[key])
            for key in ("Name", "Version", "ApiVersion")
            if key in payload
        }

    def find_ct_series(
        self,
        query: dict[str, str] | None = None,
        *,
        limit: int = 100,
    ) -> list[SeriesRecord]:
        """Find CT series while returning only an allow-list of series fields."""
        if limit <= 0:
            raise ValueError("limit must be positive")
        extra = {
            key: value
            for key, value in (query or {}).items()
            if key and value and key in _SERIES_FIND_TAGS and key != "Modality"
        }

        attempts: list[dict[str, Any]] = []
        if extra:
            attempts.append(
                {
                    "Level": "Series",
                    "Query": {"Modality": "CT", **extra},
                    "Expand": True,
                    "Limit": limit,
                }
            )
        attempts.append(
            {
                "Level": "Series",
                "Query": {"Modality": "CT"},
                "Expand": True,
                "Limit": limit,
            }
        )
        attempts.append({"Level": "Series", "Query": {"Modality": "CT"}, "Expand": True})

        last_error: Exception | None = None
        for number, payload in enumerate(attempts):
            if number and extra:
                warnings.warn(
                    "Orthanc rejected the series filter, so ALL CT series are listed",
                    stacklevel=2,
                )
                extra = {}
            try:
                matches = self._request("POST", "/tools/find", json=payload).json()
            except RuntimeError as exc:
                last_error = exc
                continue
            if not isinstance(matches, list):
                raise RuntimeError("Orthanc /tools/find did not return a list")
            records = self._records_from_find(matches, limit)
            if len(records) == limit:
                warnings.warn(
                    f"Reached the limit of {limit} series; there may be more", stacklevel=2
                )
            return records
        if last_error:
            raise last_error
        return []

    def _records_from_find(self, matches: list[Any], limit: int) -> list[SeriesRecord]:
        records: list[SeriesRecord] = []
        for item in matches:
            if isinstance(item, str):
                item = self._request("GET", f"/series/{item}").json()
            if not isinstance(item, dict) or "ID" not in item:
                continue
            tags = item.get("MainDicomTags", {})
            count = item.get("CountInstances")
            if count is None and isinstance(item.get("Instances"), list):
                count = len(item["Instances"])
            records.append(
                SeriesRecord(
                    orthanc_series_id=str(item["ID"]),
                    modality=str(tags.get("Modality", "")),
                    series_description=str(tags.get("SeriesDescription", "")),
                    series_number=str(tags.get("SeriesNumber", "")),
                    instance_count=int(count) if count is not None else None,
                )
            )
            if len(records) >= limit:
                break
        return records

    def animal_id(self, series_id: str) -> str:
        """Orthanc's own ID for the animal: a one-way hash, not a name or record number."""
        return str(self._request("GET", f"/series/{series_id}/patient").json()["ID"])

    def download_series_archive(
        self,
        series_id: str,
        destination: str | Path,
        *,
        chunk_size: int = 1024 * 1024,
    ) -> Path:
        """Stream a series ZIP archive to disk without buffering it in memory."""
        destination_path = Path(destination)
        destination_path.parent.mkdir(parents=True, exist_ok=True)
        with self._request(
            "GET",
            f"/series/{series_id}/archive",
            stream=True,
        ) as response, destination_path.open("wb") as output:
            for chunk in response.iter_content(chunk_size=chunk_size):
                if chunk:
                    output.write(chunk)
        if not zipfile.is_zipfile(destination_path):
            destination_path.unlink(missing_ok=True)
            raise ValueError("Orthanc response was not a valid ZIP archive")
        return destination_path


def _validated_members(archive: zipfile.ZipFile) -> Iterable[zipfile.ZipInfo]:
    for member in archive.infolist():
        path = PurePosixPath(member.filename)
        mode = member.external_attr >> 16
        if (
            path.is_absolute()
            or ".." in path.parts
            or member.flag_bits & 0x1
            or stat.S_ISLNK(mode)
        ):
            raise ValueError(f"Unsafe ZIP member rejected: {member.filename!r}")
        yield member


def safe_extract_zip(zip_path: str | Path, destination: str | Path) -> Path:
    destination_path = Path(destination)
    destination_path.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        for member in _validated_members(archive):
            archive.extract(member, destination_path)
    return destination_path


def convert_dicom_directory(
    dicom_dir: str | Path,
    output_path: str | Path,
    *,
    executable: str = "dcm2niix",
) -> Path:
    """Convert exactly one DICOM series to a gzipped NIfTI atomically."""
    binary = shutil.which(executable)
    if not binary:
        raise FileNotFoundError(
            f"{executable!r} was not found; install dcm2niix before importing CTs"
        )
    output = Path(output_path)
    if output.name.endswith(".nii.gz"):
        stem = output.name[:-7]
    elif output.suffix == ".nii":
        stem = output.stem
    else:
        raise ValueError("output_path must end in .nii or .nii.gz")
    output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix=".dcm2niix-", dir=output.parent) as tmp:
        tmp_path = Path(tmp)
        command = [
            binary,
            "-b",
            "n",
            "-f",
            stem,
            "-z",
            "y" if output.name.endswith(".gz") else "n",
            "-o",
            str(tmp_path),
            str(Path(dicom_dir)),
        ]
        subprocess.run(command, check=True, capture_output=True, text=True)
        candidates = sorted(tmp_path.glob(f"{stem}*.nii*"))
        if len(candidates) != 1:
            raise ValueError(
                "Expected one CT volume from the selected Orthanc series; "
                f"dcm2niix produced {len(candidates)}"
            )
        candidates[0].replace(output)
    return output


def append_local_manifest(record: ImportRecord, manifest_path: str | Path) -> None:
    """Append an import record to an ignored local CSV manifest."""
    path = Path(manifest_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(asdict(record)))
        if not exists:
            writer.writeheader()
        writer.writerow(asdict(record))


def import_series(
    client: OrthancClient,
    series_id: str,
    output_dir: str | Path,
    *,
    case_id: str | None = None,
    manifest_path: str | Path | None = None,
) -> ImportRecord:
    """Download and convert one Orthanc series, deleting temporary DICOM data."""
    normalized_id = safe_case_id(case_id or series_id)
    output_path = Path(output_dir) / f"{normalized_id}.nii.gz"
    if output_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing CT: {output_path}")

    work_root = Path(output_dir).parent / ".imports"
    work_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"{normalized_id}-", dir=work_root) as tmp:
        temp_path = Path(tmp)
        archive_path = client.download_series_archive(
            series_id,
            temp_path / "series.zip",
        )
        dicom_dir = safe_extract_zip(archive_path, temp_path / "dicom")
        convert_dicom_directory(dicom_dir, output_path)

    record = ImportRecord(
        case_id=normalized_id,
        orthanc_series_id=series_id,
        ct_path=str(output_path),
    )
    if manifest_path:
        append_local_manifest(record, manifest_path)
    return record


def import_all(
    client: OrthancClient,
    series: Mapping[str, str],
    ct_dir: str | Path,
    data_dir: str | Path,
) -> list[dict[str, str]]:
    """Import ``{series ID: case ID}``, skipping CTs already on disk.

    Also records which animal each case came from in ``case_groups.csv``, so that repeat
    scans of one animal are not counted as separate animals.
    """
    data_dir = Path(data_dir)
    results, animals = [], {}
    for number, (series_id, name) in enumerate(series.items(), start=1):
        case_id = safe_case_id(name)
        print(f"[{number}/{len(series)}] importing {case_id}", flush=True)
        status, message = "imported", ""
        try:
            animals[case_id] = client.animal_id(series_id)
            import_series(
                client,
                series_id,
                ct_dir,
                case_id=case_id,
                manifest_path=data_dir / "import_manifest.csv",
            )
        except FileExistsError:
            status = "already imported"
        except Exception as exc:  # one bad series must not stop the others
            status, message = "failed", str(exc)
        results.append({"case_id": case_id, "status": status, "message": message})
    update_case_groups(animals, data_dir / "case_groups.csv")
    return results


def update_case_groups(animals: Mapping[str, str], path: str | Path) -> None:
    """Add ``{case ID: animal ID}`` to a CSV, keeping the cases already listed."""
    path = Path(path)
    known: dict[str, str] = {}
    if path.is_file():
        with path.open(newline="", encoding="utf-8-sig") as stream:
            known = {row["case_id"]: row["animal_id"] for row in csv.DictReader(stream)}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case_id", "animal_id"])
        writer.writerows(sorted({**animals, **known}.items()))
