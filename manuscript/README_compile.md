# English arXiv LaTeX source

Main file: `main.tex`

Recommended compile commands:

```bash
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

Alternatively:

```bash
latexmk -pdf main.tex
```

Required files:

- `main.tex`
- `references.bib`
- `main.bbl` if available after local compilation
- `figures/fig1.png`
- `figures/fig2.pdf`
- `figures/fig3.pdf`
- `figures/fig4.pdf`
- `figures/fig5.png`

No shell-escape is required.

Recommended environment: TeX Live 2023 or later.

For arXiv upload, include `main.tex`, `references.bib`, `main.bbl` if available, `README_compile.md`, and the full `figures/` directory. Do not upload local cache files such as `.aux`, `.log`, `.out`, `.blg`, temporary render images, or editor backup files. A generated PDF is not required unless arXiv compilation fails and a PDF-only submission is intentionally chosen.
