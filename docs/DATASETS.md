# Datasets

This repository does not redistribute images or masks.

The paper uses three public polyp segmentation datasets:

- Kvasir-SEG, expected as `images/` and `masks/`.
- CVC-ClinicDB, expected as `images/` and `masks/`.
- CVC-ColonDB, expected as `images/` and `masks/`.

Create the following local directory layout, or edit the YAML configs:

```text
datasets/
  Kvasir-SEG/
    images/
    masks/
  CVC-ClinicDB/
    images/
    masks/
  CVC-ColonDB/
    images/
    masks/
```

Then set environment variables before running the scripts:

```bash
export KVASIR_SEG_ROOT=/path/to/datasets/Kvasir-SEG
export CVC_CLINICDB_ROOT=/path/to/datasets/CVC-ClinicDB
export CVC_COLONDB_ROOT=/path/to/datasets/CVC-ColonDB
```

Ground-truth masks are used only to construct benchmark box prompts and to compute post hoc Dice/IoU metrics. They are not used to compute OIS, rank predictions for selective rejection, generate corrective prompts, or modify model predictions.
