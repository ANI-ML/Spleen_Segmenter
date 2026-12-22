"""Bring the radiologists' NIfTI masks into the study.

Exported masks arrive with their own file names, label values, and axis orders. For each
one this module:

1. finds the CT it belongs to (by file name, folder name, or a mapping CSV),
2. picks out the spleen label,
3. checks that it lies on that CT's voxel grid, and
4. writes a clean 0/1 mask to ``data/radiologist_masks/<case_id>.nii.gz``.

Anything doubtful is reported and left out, never guessed.
"""

from __future__ import annotations

import csv
import hashlib
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.orientations import io_orientation, ornt_transform
from nibabel.processing import resample_from_to

from spleen_segmenter.images import grid_offset_mm, list_nifti_cases, nifti_stem, same_grid

# Endings that export tools and people add to the CT name, e.g. "<case_id>_seg".
_EXPORT_SUFFIX = re.compile(
    r"([._-](seg|segmentation|mask|label|labels|labelmap|spleen|gt|ref|reference|manual))+$",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class IngestRow:
    """What happened to one radiologist file."""

    case_id: str
    source: str
    status: str  # written | unchanged | error | unmatched
    action: str = ""  # copied | reoriented | resampled
    label: str = ""
    volume_ml: float = 0.0
    sha256: str = ""
    message: str = ""


def read_mapping_csv(path: str | Path) -> dict[str, tuple[str, int | None]]:
    """Read ``mask_file,case_id[,label]`` into ``{mask_file: (case_id, label)}``."""
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if not {"mask_file", "case_id"} <= set(reader.fieldnames or ()):
            raise ValueError(f"{path} must have the columns mask_file,case_id[,label]")
        mapping = {}
        for row in reader:
            label = (row.get("label") or "").strip()
            name = row["mask_file"].strip().replace("\\", "/")
            mapping[name] = (row["case_id"].strip(), int(label) if label else None)
        return mapping


def _match_by_name(path: Path, source_dir: Path, case_ids: set[str]) -> str | None:
    """Try the file name, then the name without an export suffix, then the folder name."""
    stem = nifti_stem(path)
    candidates = [stem, _EXPORT_SUFFIX.sub("", stem)]
    if path.parent != source_dir:
        candidates.append(path.parent.name)
    return next((name for name in candidates if name in case_ids), None)


def select_label(data: np.ndarray, label: int | None) -> tuple[np.ndarray, str]:
    """Return the spleen as a boolean mask, and the label value that was used.

    Without ``label`` the file may hold only one non-zero value (0/1, 0/255, ...), so
    organs are never merged by accident. An all-zero file means "no spleen drawn".
    """
    if data.dtype.kind == "f":
        whole = np.nan_to_num(data, nan=0.5, posinf=0.5, neginf=0.5).astype(np.int32)
        if not np.array_equal(whole, data):
            raise ValueError("mask has fractional or NaN values; export a label map instead")
        data = whole
    marked = data[data != 0]
    present = np.unique(marked).tolist()
    if not present:
        return np.zeros(data.shape, dtype=bool), ""
    if label is None:
        if len(present) > 1:
            raise ValueError(f"several labels {present}; say which one is the spleen")
        label = present[0]
    if label not in present:
        raise ValueError(f"label {label} is not in this file; it holds {present}")
    return data == label, str(label)


def align_to_ct(
    mask: nib.Nifti1Image, ct: nib.Nifti1Image, *, allow_resample: bool
) -> tuple[nib.Nifti1Image, str]:
    """Put a mask on the CT voxel grid and say how: copied, reoriented, or resampled."""
    if same_grid(mask, ct):
        return mask, "copied"
    # The same voxels stored in another axis order can be rearranged without loss.
    reoriented = mask.as_reoriented(
        ornt_transform(io_orientation(mask.affine), io_orientation(ct.affine))
    )
    if same_grid(reoriented, ct):
        return reoriented, "reoriented"
    if not allow_resample:
        raise ValueError(
            f"geometry mismatch: mask {mask.shape} and CT {ct.shape} are "
            f"{grid_offset_mm(reoriented, ct):.2f} mm apart (inf = different shapes). "
            "Was it drawn on this CT series? Allow resampling only after checking by eye"
        )
    return resample_from_to(mask, (ct.shape, ct.affine), order=0), "resampled"


def _volume_ml(mask: np.ndarray, affine: np.ndarray) -> float:
    return np.count_nonzero(mask) * float(np.prod(nib.affines.voxel_sizes(affine))) / 1000


def _write_mask(mask: np.ndarray, affine: np.ndarray, output: Path) -> None:
    """Write through a temporary file, so an interrupted run leaves no broken mask."""
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(f".partial-{output.name}")
    try:
        nib.save(nib.Nifti1Image(mask.astype(np.uint8), affine), partial)
        partial.replace(output)
    finally:
        partial.unlink(missing_ok=True)


def _ingest_one(
    row: IngestRow,
    source: Path,
    ct_path: Path,
    output: Path,
    label: int | None,
    previous: IngestRow | None,
    allow_resample: bool,
    overwrite: bool,
) -> IngestRow:
    row = replace(row, sha256=hashlib.sha256(source.read_bytes()).hexdigest())
    if output.exists() and not overwrite:
        if previous is not None and previous.sha256 == row.sha256:
            return replace(previous, source=row.source, status="unchanged")
        return replace(
            row,
            status="error",
            message=f"{output.name} already exists and came from a different file; "
            "set overwrite=True to replace it",
        )
    ct = nib.load(ct_path)
    image = nib.load(source)
    if image.ndim == 4 and image.shape[3] == 1:
        image = image.slicer[..., 0]
    if image.ndim != 3:
        raise ValueError(f"mask must be 3D, got shape {image.shape}")

    # Pick the label before any resampling, so neighbouring labels cannot blend.
    spleen, used_label = select_label(np.asanyarray(image.dataobj), label)
    spleen_image = nib.Nifti1Image(spleen.astype(np.uint8), image.affine)
    aligned, action = align_to_ct(spleen_image, ct, allow_resample=allow_resample)
    mask = np.asanyarray(aligned.dataobj) > 0

    before_ml, after_ml = _volume_ml(spleen, image.affine), _volume_ml(mask, ct.affine)
    message = ""
    if not before_ml:
        message = "mask is empty: confirm the radiologist saw no spleen"
    elif not after_ml:
        raise ValueError("the mask lies completely outside this CT")
    elif action == "resampled":
        message = f"volume changed {100 * (after_ml / before_ml - 1):+.1f}% on resampling"
    _write_mask(mask, ct.affine, output)
    return replace(
        row,
        status="written",
        action=action,
        label=used_label,
        volume_ml=round(after_ml, 3),
        message=message,
    )


def _read_log(path: Path | None) -> dict[str, IngestRow]:
    if path is None or not path.is_file():
        return {}
    with path.open(newline="", encoding="utf-8") as stream:
        return {
            row["case_id"]: IngestRow(**{**row, "volume_ml": float(row["volume_ml"])})
            for row in csv.DictReader(stream)
        }


def _write_log(log: dict[str, IngestRow], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, [field.name for field in fields(IngestRow)])
        writer.writeheader()
        writer.writerows(asdict(log[case_id]) for case_id in sorted(log))


def _same_grid_hint(path: Path, cts: dict[str, Path]) -> str:
    """Name the CTs that share an unmatched mask's grid, as a hint for the mapping CSV."""
    mask = nib.load(path)
    matches = [case_id for case_id, ct in cts.items() if same_grid(mask, nib.load(ct))]
    hint = f"; same voxel grid as {' and '.join(matches)}" if matches else ""
    return f"no CT has this name{hint}. Add it to a mapping CSV"


def ingest_reference_masks(
    source_dir: str | Path,
    ct_dir: str | Path,
    output_dir: str | Path,
    *,
    log_path: str | Path | None = None,
    mapping_csv: str | Path | None = None,
    label: int | None = None,
    allow_resample: bool = False,
    overwrite: bool = False,
    workers: int = 4,
) -> list[IngestRow]:
    """Ingest every ``.nii``/``.nii.gz`` under ``source_dir``; return one row per file.

    With a mapping CSV only the files it lists are used. ``log_path`` records where each
    mask in the study came from, with the source file's SHA-256. A later run uses it to
    tell unchanged masks from corrected ones.
    """
    source_dir, output_dir = Path(source_dir), Path(output_dir)
    log_path = Path(log_path) if log_path else None
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Radiologist mask folder not found: {source_dir}")
    if source_dir.resolve() == output_dir.resolve():
        raise ValueError("The radiologists' folder must not be data/radiologist_masks itself")

    cts = list_nifti_cases(ct_dir)
    previous = _read_log(log_path)
    files = {
        path.relative_to(source_dir).as_posix(): path
        for path in sorted(source_dir.rglob("*.nii*"))
        if path.name.endswith((".nii", ".nii.gz")) and not path.name.startswith(".")
    }

    # Decide which CT each file belongs to.
    rows: list[IngestRow] = []
    matched: dict[str, list[tuple[str, int | None]]] = {}
    if mapping_csv:
        for name, (case_id, mapped_label) in read_mapping_csv(mapping_csv).items():
            if name not in files:
                rows.append(IngestRow(case_id, name, "error", message="mapped file not found"))
            elif case_id not in cts:
                rows.append(IngestRow(case_id, name, "error", message="mapped CT not found"))
            else:
                chosen = label if mapped_label is None else mapped_label
                matched.setdefault(case_id, []).append((name, chosen))
    else:
        for name, path in files.items():
            case_id = _match_by_name(path, source_dir, set(cts))
            if case_id is None:
                hint = _same_grid_hint(path, cts)
                rows.append(IngestRow("", name, "unmatched", message=hint))
            else:
                matched.setdefault(case_id, []).append((name, label))

    def ingest(case_id: str) -> IngestRow:
        names = [name for name, _ in matched[case_id]]
        row = IngestRow(case_id, ", ".join(names), "error")
        if len(names) > 1:
            return replace(row, message="several masks for one CT; keep one or map it")
        try:
            return _ingest_one(
                row,
                files[names[0]],
                cts[case_id],
                output_dir / f"{case_id}.nii.gz",
                matched[case_id][0][1],
                previous.get(case_id),
                allow_resample,
                overwrite,
            )
        except Exception as exc:  # one bad file must not stop the others
            return replace(row, message=str(exc))

    with ThreadPoolExecutor(workers) as pool:
        rows = [*pool.map(ingest, sorted(matched)), *rows]
    if log_path:
        in_study = {r.case_id: r for r in rows if r.status in ("written", "unchanged")}
        _write_log({**previous, **in_study}, log_path)
    return rows
