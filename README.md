# Canine Spleen Benchmark

This project imports selected canine CT series from an Orthanc server, converts them
to NIfTI, runs the existing MONAI Label `segmentation_spleen` model, and compares its
zero-shot predictions with radiologist-created spleen masks.

> The MONAI Label model was trained on **human** CT data. This repository evaluates
> domain transfer to canine CT; it does not establish clinical validity and must not
> be used for patient care.

## Privacy and data handling

This public repository contains code and configuration templates only. Credentials,
DICOM files, NIfTI volumes, model weights, predictions, reports, and local manifests
are ignored by Git. Do not place protected or identifying data in source files,
notebook outputs, commits, issues, or pull requests. The import code returns only a
small allow-list of non-identifying series metadata and uses Orthanc IDs as case IDs.

## Requirements

- Python 3.10 or newer
- Docker with Compose v2
- NVIDIA Container Toolkit and a CUDA-capable GPU (recommended)
- `dcm2niix` on the notebook host
- Network access to Orthanc, Docker Hub, and the MONAI model source

For WSL, enable the distro under Docker Desktop **Settings → Resources → WSL
Integration**. CPU inference is supported but can be slow.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[notebook,dev]"
```

The notebook prompts for the Orthanc URL, username, and hidden password at runtime,
so credentials are not persisted. For non-notebook scripts, `.env.example` can
optionally be copied to an ignored `.env`. Keep TLS verification enabled unless a
private test endpoint has a documented certificate exception.

Radiologist masks arrive as NIfTI files in their own folder (set
`RADIOLOGIST_SOURCE_DIR` in `.env` or in the notebook). The notebook ingests them into
`data/radiologist_masks/<case_id>.nii.gz`; see [Radiologist masks](#radiologist-masks).

## Start MONAI Label

GPU:

```bash
docker compose up -d monailabel
docker compose logs -f monailabel
```

CPU fallback:

```bash
docker compose --profile cpu up -d monailabel-cpu
docker compose logs -f monailabel-cpu
```

The first start downloads the MONAI Label radiology sample app and the pretrained
human spleen weights into ignored persistent storage. The service runs in inference
only mode at <http://127.0.0.1:8000>.

## Run the benchmark

Open `canine_spleen_benchmark.ipynb`, select the project environment as its kernel,
and run cells in order. With `RUN_LIVE = False` (default) the notebook works offline on
what is already in `data/`. Set `RUN_LIVE = True` to import from Orthanc or run
inference; the preflight cell then asks for the Orthanc URL/IP and login (the password
input is hidden and remains only in kernel memory):

1. Load configuration and run local/service preflight checks.
2. Search Orthanc for CT series or provide explicit Orthanc series IDs.
3. Select series and download/convert them to NIfTI.
4. Ingest radiologist NIfTI masks from their folder onto each CT grid.
5. Call `segmentation_spleen` through the MONAI Label REST API (volumetric CTs only).
6. Score every case and summarise across the model.
7. Save radiologist-vs-MONAI overlay PNGs and the model score figure.
8. Browse cases in the interactive viewer (case, plane, slice controls).

Radiologist-only voxels appear green, MONAI-only voxels red, and overlapping voxels
yellow in every overlay.

The notebook writes local manifests under `data/` and results under `reports/`
(`case_metrics.csv`, `model_metric_summary.csv`, `model_summary.csv`,
`model_scores.png`, `overlays/<case_id>.png`, `reference_mask_ingest.csv`).
All are ignored. For reproducibility, record the image digest, model metadata, and
software versions in an approved non-identifying study record.

## Radiologist masks

`ingest_reference_masks` (`src/spleen_segmenter/reference_masks.py`) reads every
`.nii`/`.nii.gz` under the source folder and matches it to an imported CT by:

- basename (`<case_id>.nii.gz`), also after stripping common export suffixes such as
  `_seg`, `-label`, `_mask`, `_spleen`;
- parent folder (`<case_id>/Segmentation.nii.gz`);
- or a mapping CSV `mask_file,case_id[,label]` when names differ (only listed files are
  then ingested).

The spleen is the single non-zero label (0/1 and 0/255 both work); multi-label files
need an explicit label. A mask on the CT grid is copied; the same grid with flipped or
permuted axes is reoriented losslessly; any other grid is an error unless resampling is
explicitly allowed (nearest neighbour, volume change recorded). Output masks are uint8
0/1 with the CT affine and no free-text header fields. Each run logs status and the
source file SHA-256. Two files matching one CT, or an existing output, are reported
rather than overwritten.

## Case naming

By default, an imported case is named with its Orthanc series ID, normalized to safe
characters. For example:

```text
data/ct/0f84c7...e31.nii.gz
data/radiologist_masks/0f84c7...e31.nii.gz
data/predictions/0f84c7...e31.nii.gz
```

If radiologist masks use another case name, pass that `case_id` explicitly when
importing. Duplicate names and multi-volume conversions fail rather than silently
selecting a file.

## Metrics

Per case the benchmark reports Dice, Jaccard/IoU, precision, recall, HD95, average
symmetric surface distance (ASSD), reference/predicted volume, and percent volume bias.
HD95 is the larger of the two directed 95th-percentile surface distances, matching
MONAI `compute_hausdorff_distance(percentile=95)`; ASSD averages both directions.

Every CT with a radiologist mask gets a row and a status (`scored`, `not_run`,
`non_volumetric` for scouts/localizers, `error`). An empty MONAI prediction is a model
failure scored as IoU = Dice = 0 with infinite surface distances, never dropped.

Across the model (`scoring.summarize_scores`): n, mean ± SD, median [IQR], range and a
seeded bootstrap 95% CI of the mean per metric; pooled IoU/Dice over all voxels; the
share of cases with IoU ≥ 0.5 and ≥ 0.7; and Bland-Altman volume bias with 95% limits
of agreement. Infinite distances are excluded from means/CIs (counted as `n_infinite`)
and kept in medians. Pass `group_col` (e.g. an animal ID) when one dog contributed
several series so each animal counts once.

Geometry mismatches are explicit errors. Resampling is opt-in and always uses
nearest-neighbor interpolation for masks.

## Development

```bash
pytest
ruff check .
python -m nbclient --help
```

`docker compose config` validates the deployment file when Docker Compose is
available.

## Acknowledgments

- [MONAI Label](https://github.com/Project-MONAI/MONAILabel)
- [Orthanc](https://www.orthanc-server.com/)
- [dcm2niix](https://github.com/rordenlab/dcm2niix)

Licensed under Apache-2.0.
