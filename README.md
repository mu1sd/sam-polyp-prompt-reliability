# Prompt-Perturbation Reliability for SAM-Family Polyp Segmentation

This repository contains code, figures, source data, and manuscript assets for a focused reliability analysis of SAM-family promptable segmentation models under controlled box-prompt perturbations.

The study evaluates whether clean-prompt Dice is sufficient to characterize model reliability, and tests Output Instability Score (OIS) as a no-ground-truth risk signal for failure association and selective rejection.

![Overview](figures/fig1_overview.png)

## Paper

**Beyond Clean-Prompt Dice: Reliability Assessment of SAM-Family Polyp Segmentation Using Prompt-Induced Output Instability**

Preprint link: to be added after arXiv upload.

Code repository: <https://github.com/mu1sd/sam-polyp-prompt-reliability>

## Main results

- H1: clean-to-perturbed Dice gap amplification was observed across Kvasir-SEG, CVC-ClinicDB, and CVC-ColonDB.
- H2: OIS was positively associated with Dice-defined failure across 12 dataset-model-prompt-family strata.
- H3: OIS-based selective rejection improved retained-set reliability relative to random rejection at 70% coverage.

This repository supports reliability evaluation and risk triage. It does not claim mask correction, clinical validation, or deployment-ready performance.

## Repository layout

```text
configs/       Template YAML configs with environment-variable paths
scripts/       Prompt generation, inference, analysis, and plotting scripts
figures/       Main paper figures in PNG/PDF format
results/       Main result tables and source data for plotted figures
manuscript/    arXiv LaTeX source and compiled preprint PDF
docs/          Dataset, checkpoint, reproducibility, and release notes
```

## Installation

```bash
conda create -n prompt-reliability python=3.10 -y
conda activate prompt-reliability
pip install -r requirements.txt
```

Install external SAM-family repositories and checkpoints separately. See [docs/CHECKPOINTS.md](docs/CHECKPOINTS.md).

## Data

This repository does not redistribute medical images or masks. Download public datasets separately and organize them as described in [docs/DATASETS.md](docs/DATASETS.md).

Example:

```bash
export KVASIR_SEG_ROOT=/path/to/datasets/Kvasir-SEG
export CVC_CLINICDB_ROOT=/path/to/datasets/CVC-ClinicDB
export CVC_COLONDB_ROOT=/path/to/datasets/CVC-ColonDB
```

## Quick start: validate a dataset

```bash
python scripts/validate_seg_dataset.py \
  --image_dir "$KVASIR_SEG_ROOT/images" \
  --mask_dir "$KVASIR_SEG_ROOT/masks" \
  --output_json results/kvasir_dataset_check.json
```

## Reproduce the analysis workflow

Generate prompts:

```bash
python scripts/01_generate_base_prompts.py --config configs/kvasir_seg.yaml
python scripts/02_generate_perturbed_prompts.py --config configs/kvasir_seg.yaml
```

Run inference and metrics:

```bash
python scripts/03_run_kvasir_inference.py --config configs/kvasir_seg.yaml
python scripts/04_compute_metrics.py --config configs/kvasir_seg.yaml
```

Run main analyses:

```bash
python scripts/30_h1b_significance_analysis.py
python scripts/34_h2_severity_adjusted_analysis.py
python scripts/32_h3_full_risk_coverage_analysis.py
```

The exact full reproduction depends on the local dataset paths, model checkpoints, and external model repositories.

## Recreate main figures

```bash
python scripts/plot_figure2_h1_gap_amplification.py
python scripts/plot_figure3_ois_forest.py
python scripts/draw_figure4_minimal.py
```

Main figures are already included under [figures/](figures/).

## Manuscript source

The arXiv LaTeX source is under [manuscript/](manuscript/). Replace `[EMAIL TO BE FILLED BY AUTHOR]` in `main.tex` before public upload.

## Citation

```bibtex
@misc{li2026promptperturbationreliability,
  title  = {Beyond Clean-Prompt Dice: Reliability Assessment of SAM-Family Polyp Segmentation Using Prompt-Induced Output Instability},
  author = {Li, Dianyuan},
  year   = {2026},
  note   = {Preprint}
}
```

## License

Code is released under the MIT License. Dataset images, masks, and model checkpoints are governed by their original licenses and are not redistributed here.
