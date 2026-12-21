"""Ingest radiologist NIfTI masks from an external folder into the benchmark layout.

Radiologists export masks from their own tools (3D Slicer, ITK-SNAP, OHIF, ...), so
files arrive with their own names, label values, and sometimes axis orders. This module
matches each file to an imported CT, picks the spleen label, checks that it lies on the
CT voxel grid, and writes a clean ``uint8`` 0/1 mask with the CT affine to
``data/radiologist_masks/<case_id>.nii.gz`` so `evaluation.pair_cases` finds it.

Nothing is silently resampled: axis flips/permutations of the same grid are applied
losslessly; anything else needs ``allow_resample=True`` and is recorded per case.
"""

from __future__ import annotations

import csv
import hashlib
import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import nibabel as nib
import numpy as np
from nibabel.orientations import io_orientation, ornt_transform
from nibabel.processing import resample_from_to

from spleen_segmenter.evaluation import geometry_matches, list_nifti_cases, nifti_stem

# Suffixes that mask-export tools and people commonly append to the CT name.
_SUFFIX_RE = re.compile(
    r"([._-](seg|segmentation|mask|label|labels|labelmap|spleen|gt|ref|reference|manual))+$",
    re.IGNORECASE,
)
# Affine tolerance (mm) for "same grid": export tools round-trip affines via float32.
GRID_TOLERANCE_MM = 1e-3


@dataclass(frozen=True, slots=True)
class IngestRow:
    case_id: str
    source: str
    status: str  # written | exists | error | unmatched
    action: str = ""  # copied | reoriented | resampled
    labels_found: str = ""
    label_used: str = ""
    voxels: int = 0
    volume_ml: float = 0.0
    sha256: str = ""
    message: str = ""

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _candidate_ids(path: Path, source_dir: Path) -> list[str]:
    """Names a mask file might be keyed by: its stem, stem minus export suffixes,
    and its parent folder (for ``<case_id>/Segmentation.nii.gz`` layouts)."""
    stem = nifti_stem(path)
    names = [stem, _SUFFIX_RE.sub("", stem)]
    if path.parent != source_dir:
        names.append(path.parent.name)
    return list(dict.fromkeys(name for name in names if name))


def _index_sources(source_dir: Path, recursive: bool) -> list[Path]:
    pattern = "**/*" if recursive else "*"
    return sorted(
        path
        for path in source_dir.glob(pattern)
        if path.is_file()
        and path.name.endswith((".nii", ".nii.gz"))
        and not path.name.startswith(".")
    )


def read_mapping_csv(path: str | Path) -> dict[str, tuple[str, int | None]]:
    """Read ``mask_file,case_id[,label]`` rows; ``mask_file`` is relative to the source
    folder. Returns ``{mask_file: (case_id, label)}``."""
    mapping: dict[str, tuple[str, int | None]] = {}
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"mask_file", "case_id"}
        if not reader.fieldnames or not required <= set(reader.fieldnames):
            raise ValueError(f"{path} must have columns mask_file,case_id[,label]")
        for row in reader:
            mask_file = Path(row["mask_file"].strip()).as_posix()
            label = (row.get("label") or "").strip()
            mapping[mask_file] = (row["case_id"].strip(), int(label) if label else None)
    return mapping


def match_sources(
    source_dir: str | Path,
    case_ids: Iterable[str],
    *,
    mapping: Mapping[str, tuple[str, int | None]] | None = None,
    recursive: bool = True,
) -> tuple[dict[str, list[tuple[Path, int | None]]], list[Path]]:
    """Match mask files to CT case IDs. Returns ``(matches, unmatched_files)`` where
    ``matches[case_id]`` lists every candidate file (more than one = ambiguous).

    With a mapping, only the files it lists are matched; without one, a file matches
    by stem, by stem minus a common export suffix (``_seg``, ``-label``...), or by its
    parent folder name.
    """
    source = Path(source_dir)
    if not source.is_dir():
        raise FileNotFoundError(f"Radiologist mask folder not found: {source}")
    known = set(case_ids)
    matches: dict[str, list[tuple[Path, int | None]]] = {}
    unmatched: list[Path] = []
    for path in _index_sources(source, recursive):
        if mapping:
            entry = mapping.get(path.relative_to(source).as_posix())
            if entry is None or entry[0] not in known:
                unmatched.append(path)
            else:
                matches.setdefault(entry[0], []).append((path, entry[1]))
            continue
        hits = [name for name in _candidate_ids(path, source) if name in known]
        if hits:
            matches.setdefault(hits[0], []).append((path, None))
        else:
            unmatched.append(path)
    return matches, unmatched


def select_label(data: np.ndarray, label: int | None) -> tuple[np.ndarray, list[int]]:
    """Return a boolean spleen mask and the non-zero labels present.

    With ``label=None`` the file must hold exactly one non-zero value (0/1, 0/255...).
    Multi-label files need an explicit label so organs are never merged by accident.
    """
    if not np.isfinite(data).all():
        raise ValueError("mask contains NaN or infinite values")
    values = np.unique(data)
    if not np.allclose(values, np.round(values)):
        raise ValueError("mask has fractional values; export a label map, not probabilities")
    nonzero = [int(round(float(v))) for v in values if round(float(v)) != 0]
    if label is not None:
        if label not in nonzero:
            raise ValueError(f"label {label} not present; labels found {nonzero}")
        return np.round(data) == label, nonzero
    if len(nonzero) > 1:
        raise ValueError(
            f"multi-label mask {nonzero}; set the spleen label (MASK_LABEL or a "
            "label column in the mapping CSV)"
        )
    return data != 0, nonzero


def _as_3d(image: nib.spatialimages.SpatialImage) -> nib.spatialimages.SpatialImage:
    shape = image.shape
    if len(shape) == 4 and shape[3] == 1:
        return image.slicer[..., 0]
    if len(shape) != 3:
        raise ValueError(f"mask must be 3D, got shape {shape}")
    return image


def align_to_ct(
    mask_image: nib.spatialimages.SpatialImage,
    ct_image: nib.spatialimages.SpatialImage,
    *,
    allow_resample: bool = False,
) -> tuple[nib.spatialimages.SpatialImage, str]:
    """Put a mask on the CT grid. Returns ``(image, action)``."""
    if geometry_matches(mask_image, ct_image, affine_tolerance=GRID_TOLERANCE_MM):
        return mask_image, "copied"
    transform = ornt_transform(io_orientation(mask_image.affine), io_orientation(ct_image.affine))
    reoriented = mask_image.as_reoriented(transform)
    if geometry_matches(reoriented, ct_image, affine_tolerance=GRID_TOLERANCE_MM):
        return reoriented, "reoriented"
    if not allow_resample:
        raise ValueError(
            f"geometry mismatch: mask {mask_image.shape} vs CT {ct_image.shape} "
            "(different grid, not just an axis flip). Check the mask was drawn on this "
            "CT series; set allow_resample=True only after visual review"
        )
    resampled = resample_from_to(mask_image, (ct_image.shape, ct_image.affine), order=0)
    return resampled, "resampled"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_mask_like(
    mask: np.ndarray,
    ct_image: nib.spatialimages.SpatialImage,
    output: Path,
) -> None:
    """Write a uint8 0/1 mask with the CT affine and no free-text header fields."""
    image = nib.Nifti1Image(mask.astype(np.uint8), ct_image.affine)
    image.set_qform(ct_image.affine, code=1)
    image.set_sform(ct_image.affine, code=1)
    image.header.set_xyzt_units("mm")
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_name(f".partial-{output.name}")
    try:
        nib.save(image, str(partial))
        partial.replace(output)
    finally:
        partial.unlink(missing_ok=True)


def ingest_one(
    case_id: str,
    source_path: Path,
    ct_path: Path,
    output_dir: Path,
    *,
    label: int | None = None,
    allow_resample: bool = False,
    overwrite: bool = False,
    source_root: Path | None = None,
) -> IngestRow:
    shown = source_path.relative_to(source_root).as_posix() if source_root else source_path.name
    output = output_dir / f"{case_id}.nii.gz"
    if output.exists() and not overwrite:
        return IngestRow(case_id, shown, "exists", message=f"kept existing {output.name}")
    try:
        ct_image = nib.load(str(ct_path))
        mask_image = _as_3d(nib.load(str(source_path)))
        # Select the label before any resampling so neighbouring labels never blend.
        binary, labels = select_label(np.asanyarray(mask_image.dataobj), label)
        binary_image = nib.Nifti1Image(binary.astype(np.uint8), mask_image.affine)
        aligned, action = align_to_ct(binary_image, ct_image, allow_resample=allow_resample)
        mask = np.asanyarray(aligned.dataobj) > 0
        voxel_ml = float(np.prod(ct_image.header.get_zooms()[:3])) / 1000.0
        message = ""
        if not mask.any():
            message = "mask is empty after label selection"
        elif action == "resampled":
            before_ml = float(binary.sum()) * float(np.prod(mask_image.header.get_zooms()[:3]))
            before_ml /= 1000.0
            after_ml = float(mask.sum()) * voxel_ml
            change = 100.0 * (after_ml - before_ml) / before_ml
            message = f"resampled to CT grid; volume change {change:+.1f}%"
        write_mask_like(mask, ct_image, output)
        return IngestRow(
            case_id=case_id,
            source=shown,
            status="written",
            action=action,
            labels_found=",".join(map(str, labels)),
            label_used="any non-zero" if label is None else str(label),
            voxels=int(mask.sum()),
            volume_ml=round(float(mask.sum()) * voxel_ml, 3),
            sha256=_sha256(source_path),
            message=message,
        )
    except Exception as exc:  # reported per case; one bad file must not stop the batch
        return IngestRow(case_id, shown, "error", message=str(exc))


def ingest_reference_masks(
    source_dir: str | Path,
    ct_dir: str | Path,
    output_dir: str | Path,
    *,
    mapping_csv: str | Path | None = None,
    label: int | None = None,
    allow_resample: bool = False,
    overwrite: bool = False,
    recursive: bool = True,
    manifest_path: str | Path | None = None,
) -> list[IngestRow]:
    """Match, validate, and write every radiologist mask found under ``source_dir``.

    Returns one row per matched case, ``unmatched`` rows for files that match no CT,
    and ``error`` rows for cases with more than one candidate file.
    """
    source = Path(source_dir)
    output = Path(output_dir)
    if source.resolve() == output.resolve():
        raise ValueError("source_dir must differ from output_dir (data/radiologist_masks)")
    cts = list_nifti_cases(ct_dir)
    mapping = read_mapping_csv(mapping_csv) if mapping_csv else None
    matches, unmatched = match_sources(source, cts, mapping=mapping, recursive=recursive)

    rows: list[IngestRow] = []
    for case_id in sorted(matches):
        candidates = matches[case_id]
        if len(candidates) > 1:
            names = ", ".join(path.relative_to(source).as_posix() for path, _ in candidates)
            rows.append(
                IngestRow(
                    case_id,
                    names,
                    "error",
                    message="several masks match this CT; keep one or use a mapping CSV",
                )
            )
            continue
        path, mapped_label = candidates[0]
        rows.append(
            ingest_one(
                case_id,
                path,
                cts[case_id],
                output,
                label=mapped_label if mapped_label is not None else label,
                allow_resample=allow_resample,
                overwrite=overwrite,
                source_root=source,
            )
        )
    rows.extend(
        IngestRow(
            "",
            path.relative_to(source).as_posix(),
            "unmatched",
            message="no CT with a matching name; add it to a mapping CSV",
        )
        for path in unmatched
    )
    if manifest_path:
        manifest = Path(manifest_path)
        manifest.parent.mkdir(parents=True, exist_ok=True)
        with manifest.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=[f.name for f in fields(IngestRow)])
            writer.writeheader()
            writer.writerows(row.to_dict() for row in rows)
    return rows
