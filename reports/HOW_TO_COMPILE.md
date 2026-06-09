# How to Compile the LaTeX Reports

## Phase 1-1 & 1-2 Report
`Phase1_1_2_Report.tex`

## Phase 2 Report
`Phase2_Report.tex`

---

## Option 1 — Overleaf (Recommended, no install needed)
1. Go to https://overleaf.com
2. New Project → Upload Project → select the `.tex` file
3. Click Compile (green button)
4. Download PDF

## Option 2 — Install LaTeX locally (Mac)
```bash
brew install --cask mactex
pdflatex Phase2_Report.tex
```

## Option 3 — VS Code with LaTeX Workshop extension
1. Install extension: LaTeX Workshop
2. Open `Phase2_Report.tex`
3. Ctrl+Alt+B to build

---

## Notes for Phase 2 Report
- The report is **self-contained** — no external figure files are required
  (all results are presented in tables, not as image files)
- If you want to include the confusion matrix images from Google Drive,
  add them to a `figures/` subfolder and uncomment the figure blocks
- Compile twice with pdflatex if table of contents doesn't appear on first run
