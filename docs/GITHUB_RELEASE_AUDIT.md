# GitHub Release Package Audit

Package: github_release_prompt_perturbation_reliability
Updated: 2026-07-05 15:47:30

## Sensitive scan

No local absolute paths, personal email, affiliation names, credential patterns, internal placeholder markers, or encoding-garbled reference text were found in the release package scan.

## Reproducibility checks

- manuscript/main.tex compiles successfully with BibTeX in the GitHub repository layout.
- scripts/plot_figure2_h1_gap_amplification.py runs successfully from the repository root.
- scripts/plot_figure3_ois_forest.py runs successfully from the repository root.
- scripts/draw_figure4_minimal.py runs successfully from the repository root.

## File counts

- [no extension]: 1
- .bbl: 1
- .bib: 1
- .cff: 1
- .csv: 7
- .gitignore: 1
- .md: 11
- .pdf: 4
- .png: 5
- .py: 30
- .svg: 3
- .tex: 1
- .txt: 1
- .yaml: 4

## Notes

- Datasets and model checkpoints are not redistributed.
- YAML configs use environment-variable placeholders.
- Main paper figures and source data are included.
- manuscript/main.tex still contains [EMAIL TO BE FILLED BY AUTHOR] by design; replace it before arXiv upload if a public email should be shown.
