# Public Release Manifest

## Code

- `scripts/01_generate_base_prompts.py`: generate benchmark box prompts from masks.
- `scripts/02_generate_perturbed_prompts.py`: generate controlled box-shift and box-scale prompts.
- `scripts/03_run_kvasir_inference.py`: run SAM-family promptable segmentation inference.
- `scripts/04_compute_metrics.py`: compute segmentation metrics.
- `scripts/30_h1b_significance_analysis.py`: H1 gap amplification analysis.
- `scripts/34_h2_severity_adjusted_analysis.py`: adjusted H2 association analysis.
- `scripts/32_h3_full_risk_coverage_analysis.py`: H3 risk-coverage analysis.
- `scripts/plot_figure2_h1_gap_amplification.py`: recreate Figure 2.
- `scripts/plot_figure3_ois_forest.py`: recreate Figure 3.
- `scripts/draw_figure4_minimal.py`: recreate Figure 4.
- `scripts/draw_figure1_workflow_v4_classic.py`: workflow figure script.

## Configs

- `configs/kvasir_seg.yaml`
- `configs/cvc_clinicdb.yaml`
- `configs/cvc_colondb.yaml`
- `configs/medsam_h1_supplementary.yaml`

All configs use environment-variable placeholders and should be edited for local paths.

## Figures

- `figures/fig1_overview.png`
- `figures/fig2_h1_gap_amplification.{png,pdf}`
- `figures/fig3_ois_failure_forest.{png,pdf}`
- `figures/fig4_selective_rejection.{png,pdf}`
- `figures/fig5_qualitative_examples.png`

## Result tables and source data

- `results/main_tables/`
- `results/source_data/`

## Manuscript

- `manuscript/main.tex`
- `manuscript/references.bib`
- `manuscript/main.bbl`
- `manuscript/preprint_compiled.pdf`

Replace `[EMAIL TO BE FILLED BY AUTHOR]` in `manuscript/main.tex` before posting a final public preprint source package.
