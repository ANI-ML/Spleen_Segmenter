# Canine Spleen Benchmark

How well does a spleen model trained on **human** CT work on **dogs**, with no
retraining? This project runs MONAI Label's `segmentation_spleen` model on canine CTs
and compares each result with a mask drawn by a radiologist.

> Research use only. The model is not validated for dogs and must not be used for
> patient care.

## Quick start

```bash
python -m pip install -e ".[notebook,dev]"
```

Open `canine_spleen_benchmark.ipynb` and run it from top to bottom. Step 1 holds every
setting. By default the notebook works offline on the files already in `data/`; importing
CTs and running MONAI are switched on there when needed.

| Folder (ignored by Git) | Contents |
|---|---|
| `data/ct` | CTs, named `<case_id>.nii.gz` |
| `data/predictions` | MONAI's masks, same names |
| `data/radiologist_masks` | the radiologists' masks, same names (written by step 4) |
| `data/case_groups.csv` | which scans belong to the same animal (written by step 2) |
| `reports` | scores, overlays, viewer, and `run_info.json` |

To import CTs you also need [dcm2niix](https://github.com/rordenlab/dcm2niix) and an
Orthanc login. To run MONAI you need Docker, ideally with an NVIDIA GPU:

```bash
docker compose up -d monailabel                    # GPU
docker compose --profile cpu up -d monailabel-cpu  # CPU, slower
```

The first start downloads the model. Folders and addresses can be set in a `.env` file;
copy `.env.example` to begin.

## Radiologist masks

Set `RADIOLOGIST_SOURCE_DIR` in `.env`, or `RADIOLOGIST_FOLDER` in the notebook, to the
folder the NIfTI masks arrive in. Each file is matched to its CT by:

- file name: `<case_id>.nii.gz`, or with an ending such as `_seg`, `_mask`, or `-label`;
- folder name: `<case_id>/anything.nii.gz`; or
- a mapping CSV with the columns `mask_file,case_id[,label]`.

A mask must lie on its CT's voxel grid. Another axis order is rearranged without loss. Any
other difference is an error unless resampling is allowed. Files with several labels need
the spleen's label number. A corrected mask is reported, and replaces the old one only
with `OVERWRITE_MASKS = True`.

## How scoring works

- **Main result:** mean IoU per animal with a 95% bootstrap confidence interval.
- **Failures count.** If MONAI finds nothing, or marks the wrong place, the case scores 0.
- **Each animal counts once.** Repeat scans are averaged first. Without
  `case_groups.csv`, only scans with an identical voxel grid are recognised as one animal.
- **Surface distances** (HD95, ASSD) exist only where MONAI marked something, so read
  them next to the number of misses. HD95 is the larger of the two directed 95th
  percentiles, as in MONAI.
- **Kept out of the averages, but counted:** scouts, CTs without a MONAI mask, cases where
  the radiologist drew no spleen, and files that could not be compared.

The notebook's Methods section lists the model's processing steps, and its last section
is a checklist to go through before reporting results.

Slice numbers in the figures count from the patient's left, back, and tail end, so they can
differ from the numbers in 3D Slicer or ITK-SNAP.

## Code map

| Module | Job |
|---|---|
| `config.py` | settings from `.env` |
| `orthanc.py` | download CTs and convert them to NIfTI |
| `monailabel.py` | run the model |
| `reference_masks.py` | bring in the radiologists' masks |
| `evaluation.py` | compare two masks |
| `scoring.py` | score all cases and summarise by animal |
| `overlays.py` | case and study figures |
| `notebook_viewer.py` | interactive viewer in the notebook |
| `slice_server.py` | optional full-resolution viewer in the browser |
| `images.py` | loading, orientation, and drawing shared by all of the above |
| `run_info.py` | record versions and model weights |

Run `pytest` and `ruff check .` before committing.

## Privacy

This repository is public. Never commit scans, masks, reports, credentials, or notebook
outputs; clear the outputs first. Case and animal IDs are Orthanc's hashes of DICOM IDs.
They are pseudonyms, not anonymous: a short record number could be guessed from its hash.
The radiologists' file names may also identify a patient, and they appear in the step 4
output and in `reports/`.

## Acknowledgments

[MONAI Label](https://github.com/Project-MONAI/MONAILabel),
[Orthanc](https://www.orthanc-server.com/), and
[dcm2niix](https://github.com/rordenlab/dcm2niix). Licensed under Apache-2.0.
