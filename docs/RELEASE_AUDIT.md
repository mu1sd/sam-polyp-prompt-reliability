# Release Audit

## Included

- Python scripts for prompt generation, inference, metric computation, H1/H2/H3 analysis, and manuscript figures.
- Template YAML configs using environment variables instead of local absolute paths.
- Main paper figures and source data for Figures 2--4.
- Main result tables and arXiv LaTeX source.

## Excluded

- Original datasets.
- Model checkpoints.
- Large intermediate prediction masks.
- Local machine-specific result caches.
- Private Word drafts and chat attachments.

## Known limitations

- Some scripts expect external SAM-family repositories to be available locally.
- The released package is a research reproducibility package, not an installable Python library.
- Full numerical reproduction requires downloading the same public datasets and model checkpoints.
