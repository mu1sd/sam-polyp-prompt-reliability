# Reproducibility Notes

## Main analysis scope

- H1: clean-to-perturbed Dice gap amplification between MobileSAM and SAM-B.
- H2: association between Output Instability Score (OIS) and Dice-defined failure using image-level cluster-robust logistic regression.
- H3: OIS-based selective rejection and retained-set risk-coverage analysis.

## Randomness

Prompt perturbations use fixed seeds from the YAML configs. The released result tables and figure source data correspond to the three-dataset analysis reported in the preprint.

## Minimal command outline

```bash
python scripts/validate_seg_dataset.py --image_dir "$KVASIR_SEG_ROOT/images" --mask_dir "$KVASIR_SEG_ROOT/masks" --output_json results/kvasir_dataset_check.json
python scripts/01_generate_base_prompts.py --config configs/kvasir_seg.yaml
python scripts/02_generate_perturbed_prompts.py --config configs/kvasir_seg.yaml
python scripts/03_run_kvasir_inference.py --config configs/kvasir_seg.yaml
python scripts/04_compute_metrics.py --config configs/kvasir_seg.yaml
```

The exact full-dataset reproduction depends on local dataset paths and external model repositories. The `results/` and `figures/` folders provide source data and final figures used in the preprint.

## Claims boundary

This code supports reliability evaluation and retained-set risk triage. It does not implement mask correction, clinical validation, or deployment-ready inference.
