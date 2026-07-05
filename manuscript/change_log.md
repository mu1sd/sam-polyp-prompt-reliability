# Change log

### Completed changes

- Prepared an arXiv-ready English LaTeX source package.
- Updated the author block to a single-author independent-researcher preprint template.
- Left only one public-facing placeholder in the PDF: `[EMAIL TO BE FILLED BY AUTHOR]`.
- Removed internal editorial placeholders from the public manuscript PDF.
- Removed the empty appendix because complete supplementary tables were not included in the current arXiv package.
- Replaced hand-written `thebibliography` with `references.bib` and meaningful citation keys.
- Removed the H3 adjusted p-value statement because the inferential procedure and FDR scope could not be verified from the current source package.
- Added public-ready Data availability, Code availability, Ethics statement, Conflict of interest, Funding, and Author contributions statements.
- Preserved existing figures, tables, and reported numerical results.

### Remaining author action

- Fill in the corresponding-author email in `main.tex`.
- Decide whether and when to release analysis code publicly.
- Confirm whether a later CMIG submission should use different author affiliations.

### Statistical issues requiring verification

- H1 reports p=0.0001. Confirm that the paired permutation test used enough permutations for this minimum p-value. If only 1000 permutations were used, this p-value requires correction or qualification.
- Confirm bootstrap and permutation resampling units were image-level paired units.
- Confirm H3 inferential procedure and FDR correction scope against the original analysis code before restoring any adjusted p-value claim.
- Confirm event counts, sample sizes, and event rates per H2 stratum if these are to be added in a journal version.
- Confirm SAM-B, MobileSAM, and MedSAM checkpoint versions and source repositories.
- Confirm exact random seed, number of prompt instances per severity, number of shift directions, and OIS prediction count K.
- Confirm image preprocessing, resizing, normalization, padding, mask thresholding, multimask handling, batch size, mixed precision, and software/hardware versions.
- Confirm standardization scope for H2 covariates and scale of predicted mask area.

### arXiv upload checklist

- Replace `[EMAIL TO BE FILLED BY AUTHOR]` in `main.tex`.
- Upload `main.tex`, `references.bib`, `main.bbl`, `README_compile.md`, and all files in `figures/`.
- Do not upload `.aux`, `.log`, `.out`, `.blg`, temporary render files, or editor backup files.
- Check the arXiv-generated PDF after upload because arXiv's TeX environment may place floats slightly differently.
