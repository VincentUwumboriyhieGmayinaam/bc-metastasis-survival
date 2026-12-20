# Hormone-receptor subtype and metastasis in breast cancer: survival analysis

Analysis code and outputs for a retrospective cohort study of breast cancer subtype (HR+/HER2−, HER2+, triple-negative) and time to distant metastasis, with death without metastasis treated as a competing event. Reported following STROBE (cohort studies).

## Data

**Patient-level data are not in this repository.** The raw and cleaned files (`data/raw/`, `data/clean/`) and per-patient diagnostic outputs are excluded by `.gitignore`. To reproduce the analysis, place the raw file at `data/raw/breast_cancer_metastasis.csv`.

## Structure

| Folder | Contents |
|---|---|
| `scripts/` | Analysis pipeline, stages 1–11 (Python, with R validation scripts) |
| `outputs/stage1` … `stage10` | Stage outputs: data quality, cleaning log, descriptives, Kaplan–Meier, competing risks, Cox, parametric, performance, sensitivity |
| `outputs/stage11/` | Manuscript (`.docx`), STROBE checklist, tables, figures, references and reference-verification report |

## Pipeline

| Stage | Script | Purpose |
|---|---|---|
| 1 | `01_integrity_checks.py` | Data quality and profiling |
| 2 | `02_cleaning.py` | Cleaning and derived variables |
| 3 | `03_eda.py` | Descriptive analysis |
| 4 | `04_model_readiness.py` | Collinearity, sparse levels, model specification |
| 5 | `05_kaplan_meier.py` | Kaplan–Meier, log-rank, RMST |
| 6 | `06_competing_risks.py`, `06b_validate_competing_risks.R` | Cumulative incidence, cause-specific and Fine–Gray models |
| 7 | `07_cox_models.py`, `07b_tie_sensitivity.R` | Cox models, proportional-hazards diagnostics, time-varying effects |
| 8 | `08_parametric_models.py`, `08b_flexible_parametric.R`, `08c_estimator_summary.py` | Parametric and Royston–Parmar models |
| 9 | `09_performance_validation.py` | Discrimination and calibration |
| 10 | `10_sensitivity.py` | Sensitivity analyses |
| 11 | `11a`–`11g` | Final tables, figures, references and Word manuscript |

To rebuild the manuscript: `11a_final_tables_figures.py` → `11d_references_apa.py` → `cd scripts && node 11c_build_manuscript.js` → `python3 scripts/11e_inject_shapes.py` (run from the repository root).

## Software

Python 3.13 (`requirements.txt`); R 4.3.3 (survival, cmprsk, flexsurv); Node.js with the `docx` package for the manuscript build.

## License

- **Code** (`scripts/` and other source files): [MIT License](LICENSE).
- **Manuscript, figures, tables and other outputs** (`outputs/`): [Creative Commons Attribution 4.0 International (CC BY 4.0)](LICENSE-CC-BY-4.0.md).

Patient-level data are not included and are not covered by either license.

## Citation

Citation details are in [`CITATION.cff`](CITATION.cff); GitHub shows them under **Cite this repository** on the repository page.
