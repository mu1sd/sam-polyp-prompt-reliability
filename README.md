# Prompt-Perturbation Reliability for SAM-Family Polyp Segmentation

This repository contains code, figures, source data, and manuscript assets for a reliability analysis of SAM-family promptable segmentation models under controlled box-prompt perturbations.

The study evaluates whether clean-prompt Dice is sufficient to characterize model reliability and investigates the Output Instability Score (OIS) as a ground-truth-free risk-ranking signal for failure association and selective rejection.

## Paper

**Beyond Clean-Prompt Dice: Reliability Assessment of SAM-Family Polyp Segmentation Using Prompt-Induced Output Instability**

**Author:** Dianyuan Li  
**Affiliation:** College of Chemistry and Chemical Engineering, Xiamen University  
**Email:** 20520260157395@stu.xmu.edu.cn

**Preprint:** To be added after arXiv publication.

**Code repository:**  
https://github.com/mu1sd/sam-polyp-prompt-reliability

## Main results

- **H1 — Gap amplification:** Controlled prompt perturbations amplified the MobileSAM–SAM-B Dice gap across Kvasir-SEG, CVC-ClinicDB, and CVC-ColonDB. The observed gap deltas ranged from 0.0155 to 0.0419.
- **H2 — Failure association:** Higher OIS was associated with Dice-defined failure across 12 dataset–model–prompt-family strata. The odds ratio per 0.1 increase in OIS ranged from 1.64 to 2.79.
- **H3 — Selective rejection:** At 70% coverage, grouped OIS-based selective rejection increased retained Dice by 0.0860 on average and reduced the retained failure rate by 0.1841 relative to family-level random rejection.

The repository supports retrospective reliability evaluation and prompt-family-level risk triage. It does not claim mask correction, clinical validation, uncertainty calibration, or deployment-ready performance.

## Repository layout

```text
configs/       Template YAML configurations with environment-variable paths
scripts/       Prompt generation, inference, analysis, and plotting scripts
figures/       Main manuscript figures in PNG and PDF formats
results/       Main result tables and source data for plotted figures
manuscript/    LaTeX manuscript source and compiled preprint PDF
docs/          Dataset, checkpoint, reproducibility, and release documentation
```

## Installation

```bash
conda create -n prompt-reliability python=3.10 -y
conda activate prompt-reliability
pip install -r requirements.txt
```

External SAM-family repositories and model checkpoints must be installed separately. See [docs/CHECKPOINTS.md](docs/CHECKPOINTS.md).

## Data

This repository does not redistribute medical images or segmentation masks. Download the public datasets separately and organize them as described in [docs/DATASETS.md](docs/DATASETS.md).

Example environment variables:

```bash
export KVASIR_SEG_ROOT=/path/to/datasets/Kvasir-SEG
export CVC_CLINICDB_ROOT=/path/to/datasets/CVC-ClinicDB
export CVC_COLONDB_ROOT=/path/to/datasets/CVC-ColonDB
```

The datasets remain subject to their original licenses and terms of use.

## Quick start: validate a dataset

```bash
python scripts/validate_seg_dataset.py \
  --image_dir "$KVASIR_SEG_ROOT/images" \
  --mask_dir "$KVASIR_SEG_ROOT/masks" \
  --output_json results/kvasir_dataset_check.json
```

## Reproduce the analysis workflow

### Generate prompts

```bash
python scripts/01_generate_base_prompts.py --config configs/kvasir_seg.yaml
python scripts/02_generate_perturbed_prompts.py --config configs/kvasir_seg.yaml
```

### Run inference and compute metrics

```bash
python scripts/03_run_kvasir_inference.py --config configs/kvasir_seg.yaml
python scripts/04_compute_metrics.py --config configs/kvasir_seg.yaml
```

### Run the main analyses

```bash
python scripts/30_h1b_significance_analysis.py
python scripts/34_h2_severity_adjusted_analysis.py
python scripts/32_h3_full_risk_coverage_analysis.py
```

Full reproduction requires local dataset paths, compatible model checkpoints, and the corresponding external model repositories. Fixed random seeds and analysis configurations are provided where applicable.

## Recreate the main figures

```bash
python scripts/plot_figure2_h1_gap_amplification.py
python scripts/plot_figure3_ois_failure_forest.py
python scripts/draw_figure4_minimal.py
```

The generated and publication-ready figures are included under [figures/](figures/).

## Manuscript source

The LaTeX manuscript source is available under [manuscript/](manuscript/).

The current author information is:

```text
Dianyuan Li
College of Chemistry and Chemical Engineering, Xiamen University
20520260157395@stu.xmu.edu.cn
```

The manuscript uses only publicly available, de-identified datasets and does not redistribute source medical images or masks.

## Scope and limitations

- The study evaluates MobileSAM and SAM-B on three public colonoscopy polyp datasets.
- Prompt shifts and scale changes are controlled simulations rather than prompts collected from clinicians or object detectors.
- OIS requires multiple predictions generated from nearby prompts.
- OIS is evaluated as a prompt-family-level risk-ranking signal, not as a calibrated single-mask confidence score.
- Dice-defined failure is an evaluation endpoint and should not be interpreted as a clinical outcome.
- The reported results do not constitute prospective or multicenter clinical validation.

## Citation

Before an arXiv identifier is assigned:

```bibtex
@misc{li2026promptperturbationreliability,
  title  = {Beyond Clean-Prompt Dice: Reliability Assessment of SAM-Family Polyp Segmentation Using Prompt-Induced Output Instability},
  author = {Li, Dianyuan},
  year   = {2026},
  note   = {Preprint},
  url    = {https://github.com/mu1sd/sam-polyp-prompt-reliability}
}
```

After publication on arXiv, replace the repository URL and `note` field with the assigned arXiv identifier and URL.

## Generative AI disclosure

Generative AI tools were used for language editing and LaTeX formatting during manuscript preparation. The author reviewed and verified the resulting content and remains fully responsible for the manuscript and repository materials.

## License

Code is released under the MIT License. Dataset images, segmentation masks, model checkpoints, and external model repositories remain governed by their original licenses and terms of use.
