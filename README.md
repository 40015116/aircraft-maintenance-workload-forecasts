# Aircraft maintenance workload forecasts

## Reproduce the publication displays

This package starts at the compact, synthetic results in data/Supplementary_tables.zip. It is self-contained for the 26 table bodies, eight vector figures and the checks below. The research directory contains the verified scientific implementation and disjoint DEV tests. Its README gives the separate environment and test command. The archive contains no study launcher, raw outcomes or prior checkpoint store. No external data service or repository is used.

Use a fresh CPython 3.12 environment on a system with access to the listed Python distributions. From the extracted RAF_code directory run

```sh
python3.12 -m venv ../raf-display-env
../raf-display-env/bin/python -m pip install -r requirements.txt
../raf-display-env/bin/python -I -B test_reproduction.py
../raf-display-env/bin/python -I -B reproduce.py ../raf-displays
```

Only dependency installation may need network access. An offline wheelhouse can supply the same packages. The last command takes a few tens of seconds on the verification system. It requires a new directory, even after an interruption. Check for the final PASS lines before using any output. An existing directory is never cleared. On Windows use the environment's Scripts/python.exe. No TeX installation is needed for the displays.

To check the typeset papers as well, make a fresh copy of the RAF_paper source directory. Place the 26 generated numbers/*.tex and eight figures/*.pdf in the corresponding subdirectories of that copy. Keep the figure caption list. Run `sh build.sh` there with pdfLaTeX and BibTeX. The two entry points are Manuscript.tex and Supplement.tex. The bibliography is cas-refs.bib.

## What gets rebuilt

- src/design.py checks the design dictionaries, assembles main Tables 1–3 from fixed wording tied to those checks, and computes S1–S3 from generator parameters, job and reference rows, and split definitions. The prospective design file is a specification, with its original flags preserved.
- src/tables.py selects full-precision register, analysis and table rows. It writes the 20 empirical TeX bodies and review/table_cells.csv. This map gives the destination row and numeric position, source member, one-based data row, field, multiplier and final rendering. Row counts exclude headers.
- src/plots.py redraws every data mark with the noninteractive Matplotlib backend. review/figure_map.csv indexes 522 input rows. The eight JSON files contain pre-render artist data, limits, panels, annotations and line segments. Plot arguments are derived from the annex. The references in checks are used only for comparison.
- src/check.py uses independent arithmetic on family losses. It checks differences, relative changes, both parts of matched comparisons, means, standard deviations, Monte Carlo errors, medians and quartiles. It also checks registered interval endpoints against the effect and bound tables, all contrast keys, the calibration cohort, numerical audit aggregates, C4 denominators, structural NA, ambiguities, every printed empirical number and the plot populations.
- src/check_evidence.py reconciles 482 pre-existing paired recheck records, 114 diagnostic estimates and limits, and the two S2 C4 WAPE values. The two check CSVs come from the verified evidence export and remain separate from the unchanged annex.
- reproduce.py verifies the input manifest, runs the five scripts in isolated processes with a temporary plot cache, compares the output with the publication targets and writes an output SHA256SUMS. The included tests cover the whole run, input integrity, absence versus zero, magnitude tolerance, ordering and protection of existing folders.

## Interpretation and tolerances

There are four primary paired test comparisons under I2 with adjusted 98.75% intervals and 478 secondary comparisons with pointwise 95% intervals. Mean differences favour the first model when negative. The unit is an independent simulated fleet. Changes of gaps subtract matched components. A negative change alone says nothing about the final ordering. The denominator of a family percentage change is that family's reference loss.

S2 C4 validation uses 281 rows in 72 contributing families. Test uses 3,540 rows in 100. Pooling rows gives a different event frequency from averaging family frequencies. Risk maps change only the T0 event. Raw probabilities are stored separately. S4 recovery has no discrete target and stays missing. No incomplete direction was inferred from a zero or a tie.

- SHA-256 equality is required for the compact input, all 34 members, table bodies and two provenance maps. Keep original line endings. Family statistics allow absolute error 1e-10 or relative error 1e-12, whichever is larger. Printed numbers allow 0.500001 times the last displayed unit. Source-row and string comparisons are exact.
- Plot data allow absolute error 1e-12 with exact structure, missingness and labels. PDF bytes can depend on the local rendering stack. A byte difference produces a review warning in normal mode. Add `--strict-pdf` to the last command to make any PDF difference fatal. The verification used the strict setting as well. Different display stacks can change font binaries and need a manual check.
- The numerical audit checks the recorded maxima against their original tolerances. The code uses existing interval limits and checks how they were selected. It does not remake bootstrap draws, verify every individual score, fit models or regenerate a reference sample. Use research/README.md for the separately verified DEV workflow and the boundary of the research implementation.

## Availability and licensing

This repository accompanies the manuscript submitted to *Results in Engineering*. It provides the scientific implementation, synthetic benchmark results, supplementary numerical tables, verification checks and scripts required to reproduce the publication figures and tables.

The package supports reproduction of the published numerical displays and independent inspection and DEV testing of the scientific implementation. It does not include the complete production execution environment, individual simulated outcomes, fitted model objects or native checkpoint stores.

The software is distributed under the MIT License (see `LICENSE`). The synthetic datasets and numerical results are distributed under the Creative Commons Attribution 4.0 International License (see `LICENSE-DATA`).

## Citation

If you use this software or the accompanying datasets in your research, please cite the associated manuscript and the corresponding version of this repository. Citation metadata are provided in `CITATION.cff`.
