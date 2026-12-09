# Partially Mirrored Traveling Tournaments

Research companion to *Structural Deviation Spectra and Budget-Constrained Optimization in Partially Mirrored Traveling Tournaments*, Bahar Milani, Department of Computer Engineering, Bandırma Onyedi Eylül University, Balıkesir, Türkiye. ORCID: https://orcid.org/0000-0002-5295-4215.

**Scope:** curated synthetic-data and structural-theory companion, not the complete private reviewer archive. Contains 80 generated metric matrices, 1,920 fixed-reference optimization records (480 original + 1,440 extension), stored witnesses, K8 structural frequency counts, a K4 certificate and eight synthetic MILP comparisons. It does not contain the transcribed NL benchmark matrices, benchmark-dependent results, the full BAACS archive, or manuscript drafts. No claim of complete reproduction of all paper results is made. Historical paths in this subset are retained for the audit imports. The paper is not included.

## Quick start (Python 3.13.5 recorded environment)

From the repository root, on Windows PowerShell:

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe verify_archive.py
.venv\Scripts\python.exe run_extension_audit.py
```

On Linux/macOS use `python3.13 -m venv .venv` and `.venv/bin/python` instead. The exact recorded versions are in `environment.json`; fresh installation has not been certified. Run integrity verification before analysis because analysis overwrites derived CSVs. Keep a pristine copy. The audit recomputes stored-witness feasibility, cost, deviation, moment identities, and statistics, not every optimum. `release_audit.log` records the actual local audit of this curated subset.

## Optional regeneration (writable copy)

- `python expand.py` regenerates the 60-matrix extension. `python analyze_extension.py`, `python correlation_ci.py` and `python plot_extension.py` regenerate analysis and a figure. The complete regeneration was not rerun for this release preparation.
- Original cohort: `Research_Archive/BC-PMTTP-stage12/` (see STAGE12.md).
- K8 spectra: `Research_Archive/BC-PMTTP-stage10/` (`g++ -O3 classes.cpp -o classes` then `./classes` in that directory; see stage notes; the verification script may reference earlier stages not included here).
- K4 certificate: `python Research_Archive/BC-PMTTP-stage5/certificate4.py`.
- `python milp_extension.py`: eight synthetic MILP comparisons, with time-limited runs; timing/incumbents may vary.
- `Research_Archive/BC-PMTTP-stage22/audit22.py` is included for its independent verification functions; its full historical entry point needs the private archive and is not supported here.

## Data and outputs

`new_instances.json`, `new_runs.csv`, `new_witnesses.json` contain generated extension matrices, costs, budgets, deviations and schedules. Teams are zero-indexed and games list home team first. Distance units are synthetic integer units, not kilometres. `operational.csv` gives structural, boundary and orientation-feasible counts. `combined_costs.csv`, `cohort_summary.csv`, `family_ci.csv`, `correlation_ci.csv` and related CSVs report matrix-level analyses. `Figure_1_Structural_Deviation_Spectra.png` is the current structural spectrum figure. Structural counts are not operational schedule counts; fixed-reference optima are not global tournament optima.

## Citation and rights

See `CITATION.cff`. Version 1.0.1 updates licensing and archival metadata; research data and computational results are unchanged from the initial release. Repository: https://github.com/BaharMilani/Partially-Mirrored-Tournaments. Consult the release-specific Zenodo record for its DOI. Original source code is licensed under MIT (`LICENSE`); original synthetic data and research outputs are licensed under CC BY 4.0 (`LICENSE-DATA`). See `LICENSE_NOTICE.md` for file scope and exclusions. Do not represent this subset as the full paper reproduction package.
