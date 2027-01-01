# Scientific implementation and DEV verification

This directory contains the scientific modules used for the aircraft workload study. The two workflows have separate entry points. Run the display reproduction in the parent directory to recover the paper results. Run the command below to exercise the implementation on ten disposable DEV families. DEV results do not estimate performance on the published study population.

## Clean scientific check

Use CPython 3.12 on a POSIX system with a working multiprocessing spawn context. From the parent RAF_code folder run

```sh
python3.12 -m venv ../raf-science
../raf-science/bin/python -m pip install -r research/requirements.lock
../raf-science/bin/python -I -B check_dev.py
```

The lock also supplies the display dependencies. Installation can use an offline wheelhouse. The check takes no data, path, domain or seed arguments. It requires temporary disk space for immutable DEV checkpoints and uses up to three family workers and one numerical thread per worker. It creates its work directories under the system temporary folder and removes them on success. Keep this directory separate from any native study installation.

The check first verifies module identities, disjoint registered family and role addresses and 8,892 DEV generator states. It runs 34 tests covering the generator, chronological isolation, information sets, independent numerical checks, model fits, missingness, cluster recovery and inference. Static edge cases and manufactured summaries are software fixtures. The negative domain test deliberately verifies rejection before any unapproved resampling. It then exercises the ten DEV routes with three workers in forward order and one worker in reverse order. A child interruption tests partial writes and checkpoint reuse. Output includes verification counts, maximum numerical discrepancies and replay digests. Digests must agree within the same environment. Platform-specific floating-point differences can change absolute digests on other systems.

## File lineage

origins.csv identifies each unchanged file and its SHA-256. The release used a two-directory import path. Here both layers are collected in one package. The five release modules core, models, inference, report and plots take precedence. The other scientific modules and the empty package initialiser are the verified runner files. There is no lookup in a neighbouring Mac directory. The DEV replay is the unchanged prefix of the runner's dev.py through replay(). check_dev.py is a new wrapper. Paths, host admission logic, resource ledgers, study launchers, old reports and private correspondence are excluded.

The 63 file records include the original scientific modules, selected tests, reference sources, dependency lock, design, templates and fixtures. The local protocol checksum list covers just the distributed subset. The input register is restricted to the five inherited files, retaining their rows verbatim. None of the numerical settings, registers, models, computations or domain guards have been edited. Keep original line endings.

## Reading the computation

1. protocol/design/experiment.json fixes the windows, model inputs, settings and methods. generator.json and views.json distinguish the process from what is observable at issue. families.csv, jobs.csv, climatology.csv, contrasts.csv and resampling.csv document the design. Identifiers from different domains cannot be exchanged.
2. original/context_generator.py and aircraft_generator.py construct upstream conditions. raf/generate.py applies the direct effects and noise controls, couples matched responses and exposes only the requested fields. The inherited capacity_threshold.py and maintenance_generator.py describe the independent C1 event reference. Their full reference simulation is outside this check. The four alternative DEV thresholds are deliberately artificial.
3. raf/models.py fits the hours proxy, rate and spread separately within each fleet and window. raf/cluster.py fits medoids and computes agreement. raf/pipeline.py separates raw issuance, calibration, the joint barrier and evaluation. Its earlier-split child receives only the earlier admissible labels. raf/store.py and dispatch.py handle receipts, reopening and scheduling.
4. raf/laws.py evaluates the predictive law and analytic losses. raf/reference.py supplies the independent probability series and integral checks. raf/metrics.py computes diagnostic masks, scores and family summaries. raf/inference.py and report.py implement common-cohort inference, summaries and report integrity. The original plots module is retained for provenance. The final publication drawings use ../src/plots.py, including the full 0.40 transform scale.
5. The local checks compare conditional and planning inputs, preserve S4 recovery as missing, and reject violations of the forecast or scoring boundary. The full issuance protocol required all 400 families to be sealed before scoring. The historical report recovery allowed absence of an optional numerical table only for families with zero selected cases. It left the scoring and reporting formulas unchanged.

The package supports exact display reproduction and independent inspection and DEV testing of the study implementation. It omits operational controls needed to start a native study. There is no full-study command, reference draw or pilot default. The compact annex does not contain individual outcomes, fitted objects or the native checkpoint store. The existing bootstrap intervals are checked against archived arithmetic and interval records, without generating replacement study draws.
