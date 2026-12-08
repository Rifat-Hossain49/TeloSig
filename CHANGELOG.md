# Changelog

## v1.1.0 (2026-12-08, first journal revision)

Analyses, corrections and figures added in response to the first round of peer review (Briefings in
Bioinformatics, BIB-26-2876). New code is in `revision_r1.py` (outputs in `results_r1/`, additional locked models in
`data/frozen_r1/`); every new analysis reuses the released outer folds, metrics and bootstrap.

### Reproduction checks
- The local rebuild of the transcriptome, gene-level copy number and the Cell Model Passports matrix reproduces the
  released outputs: whole-transcriptome OOF predictions (max difference 2e-5), random-panel null values (ALT exact;
  TERT within 2.1e-4, L-BFGS differences between SciPy releases), the 17,244-gene CNV matrix and every Wu 2025 value.
- HGNC renamed C12orf54 to LYLDT1 on 2026-09-11; `revision_r1.py harmonise` applies this rename so that the
  alphabetical gene order, and hence the random gene sets of the null, match the released runs.

### New analyses
- Locked curated-panel and whole-transcriptome L2 LR models (gene terms only, as for the compact signature), fitted on
  all eligible tumours and without PCAWG donors, evaluated in Wu 2025 (qTRAP, C-circles, ALT category) and against
  WGS evidence; calibration in the large (TCGA versus cell lines); cross-validated benchmark of the gene-only
  specification.
- Sequencing depth (library size from Toil RSEM expected counts; detected protein-coding genes) versus labels and
  scores; depth-only, depth-adjusted and depth-stratified models.
- Within-fold low-expression filter (TPM >= 1 in >= 20% of training tumours) for whole-transcriptome LR and the full
  nested compact-signature derivation.
- Random-panel null on all five repeats with Clopper-Pearson Monte Carlo intervals.
- Copy-number controls with cytoband- and arm-level label-locus exclusions, glioma-subtype-arm exclusion, an arm-mean
  joint model and neighbour-redundancy diagnostics.
- WGS ALT validation by cancer type with bootstrap CIs and exact Mann-Whitney p values; agreement of the Barthel
  ALT-like label with WGS ALT.
- What the proxy models learn: label-component contrasts, gene-level comparison of proxy-label and direct-assay
  associations, ATRX/DAXX immunoblots and an exploratory analysis of TERRA detection.
- Exact cohort sizes and positive counts, including the distribution of the released TERT values behind the TERT
  expression label (1,350 of 1,818 non-expressing tumours at exactly 0; 546 expressing tumours at or below their
  maximum, 0.049).

### Corrections
- `validate.py`: donors without a Barthel label are excluded, instead of being counted as label-negative, when the
  Barthel label itself is compared with WGS ALT. The two affected rows of `results_v3/validation_external.csv` were
  recomputed (gliomas and sarcomas: AUROC 0.700 in 82 donors -> 0.714 in 77 labelled donors; pan-cancer: 0.586 ->
  0.593 in 635 labelled donors); the change is recorded in `results_v3/collection_manifest.json`.
- `config.py`: the Toil download URLs (S3 object URLs now return HTTP 403) were replaced by the hub's download
  endpoint; the Toil dataset used is `tcga_RSEM_gene_tpm` (TOIL RSEM TPM, version 2016-09-01).

### Figures and tables (`make_figures.py`)
- Figure 2 shows the nested-tuned MLP (0.734) as the best TERT-panel model.
- Figure 5 and Figure S6 show every locked model; Figure 6 adds region-level CNV exclusions and the arm-mean joint
  model; Figure 7 adds per-cancer rows; Figure 1 lists sequencing depth among the confounding checks.
- New figures: `fig9_mechanism` (manuscript Figure 8), `figS7_depth_filtering`, `figS8_calibration`; Figure S3 adds
  the five-repeat null.
- Supplementary Tables S3-S9 are written by `latex_tables_r1()` to `results_r1/tables_r1.tex`; Table S9e gives
  median ALT-proxy probabilities in LGG by glioma subtype and label group.
- Paired differences in the supplementary tables are looked up per task (an earlier build showed ALT values in
  some TERT rows of Tables S4b, S6a and S8c); missing values print as "--".
- The survival forest plot's "Estimate" header no longer touches the title.
- `export_eps.py` writes EPS copies of the main figures (ignored by git; the journal upload uses 600-dpi TIFF,
  because ScholarOne failed to convert EPS files in the original submission).

### Tests
- `tests/test_revision_r1.py`: training-fold-only low-expression filter, TPM threshold, within-cancer AUROC, Barthel
  agreement with unlabelled donors excluded, gene-only locked models, HGNC harmonisation.

## v1.0.1 (2026-11-08)

Corrections made during the final pre-submission check of the manuscript.

### Analysis
- **WGS ALT labels.** Five PCAWG-mapped TCGA donors have no WGS ALT probability (TCGA-BT-A3PH, TCGA-21-1078,
  TCGA-24-1552, TCGA-HC-7075, TCGA-MO-A47R). `data_build.py` previously coded them ALT-negative
  (`NaN > 0.5` is `False`), and `validate.external()` kept them. They are now unlabelled for every ALT
  analysis, matching the phenotype-trained model and the ALT-probability threshold analysis (n=697).
  `results_v3/validation_external.csv` was recomputed for the ALT tasks (TERT rows unchanged):
  - fixed glioma/sarcoma ALT signature: pooled AUROC 0.792 (82 donors, 31 ALT; previously 83);
    eligible within-cancer AUROC 0.504 in SARC (n=33; previously 0.519, n=34);
  - fixed pan-cancer ALT signature: pooled 0.692, within-cancer 0.536 (n=697; previously 0.542, n=702).
  The recomputation used scikit-learn 1.6.1; in that environment the unmodified code reproduced every
  released ALT row exactly. See `post_collection_corrections` in `results_v3/collection_manifest.json`.

### Figures and tables (`make_figures.py`)
- The TERT task is labelled "TERT expression proxy" instead of "Telomerase activation".
- `GBM (panel)` (histogram gradient boosting) is displayed as `HGB (panel)`.
- Figure 1 redrawn as a vector study-design diagram; survival forest plot lists estimates in a separate
  aligned column; Figure S4 titles no longer overlap; Figure S5 axis label no longer clipped.
- Supplementary Table S2 reports the computed cross-validated cancer-type-only within-cancer metrics
  (previously printed as "0.5 (by design)"). Paired-comparison p values below the bootstrap resolution
  are shown as "<0.002" (1,000 resamples) instead of "<0.001".
- Figures are written at 600 dpi.

### Metadata
- `CITATION.cff` version aligned with the release tag; `requirements.txt` pins the versions used for the
  released analysis; `METHODS_AUDIT.md` wording updated.

## v1.0.0 (2026-10-02)

Original manuscript release (Zenodo 10.5281/zenodo.23104719).
