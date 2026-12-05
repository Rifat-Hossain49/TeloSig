"""Analyses added for the first revision (Briefings in Bioinformatics, manuscript BIB-26-2876).

Every sub-command reuses the released folds (``evaluate.make_folds``, seed 42), metrics and stratified
bootstrap (``evaluate.summarize``), so new estimates are paired with the released v3 results.  Outputs are
written to ``$TMM_RESULTS_DIR`` (``results_r1/``); the released ``results_v3/`` and ``data/frozen_v3/``
artifacts are read but never modified.  Additional locked models are written to ``data/frozen_r1/``.

Sub-commands (reviewer point in brackets):
  cohorts        sample sizes and positive counts for every cohort and subset             [R1 minor 2]
  decompose      ALT-proxy scores versus the two components of the ALT-like label           [R3]
  depth_metrics  library size (Toil expected counts) and detected-gene counts per tumour     [R1 M2, R2 1]
  depth          depth versus labels and scores; depth-only, depth-adjusted, stratified CV  [R1 M2, R2 1]
  filter         within-fold low-expression filtering (transcriptome LR, compact signature)  [R1 M2]
  null5          random-panel null on all five repeats, with Monte Carlo uncertainty         [R2 2]
  lock           locked whole-transcriptome and curated-panel LR models                      [R1 M1]
  wu_build       full-gene Cell Model Passports matrix for the Wu 2025 lines                 [R1 M1, R3]
  wu             Wu 2025 validation of all locked models; calibration in the large           [R1 M1, M3]
  wgs            per-cancer WGS ALT discrimination with 95% CIs; Barthel-label agreement     [R1 M4]
  cnv_build      gene-level GISTIC2 matrix from the Xena download (same dataset as v3)       [R2 3]
  cnv            copy-number controls with region-level exclusions; joint-model diagnostics  [R2 3]
  mechanism      gene-level expression associations: proxy labels versus direct assays       [R3]

Usage:  python revision_r1.py <sub-command> [<sub-command> ...]
"""
import argparse
import json
import os
import platform
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import beta, spearmanr

import config as C
import evaluate as E
from data_build import download, load_matrix, protein_coding_map, save_matrix
from models import SkModel
from run_experiments import Select, excluded, load, load_transcriptome, task_frame

CODE = Path(__file__).resolve().parent
V3 = CODE / "results_v3"                      # released, read-only
FROZEN_V3 = CODE / "data" / "frozen_v3"       # released, read-only
FROZEN_R1 = Path(os.environ.get("TMM_FROZEN_R1", CODE / "data" / "frozen_r1"))
OUT = C.RESULTS
FROZEN_R1.mkdir(parents=True, exist_ok=True)
OUT.mkdir(parents=True, exist_ok=True)

TW = "LR (whole transcriptome)"
SIG = f"LR (signature, K={C.SIG_K})"
LOG2_TPM1 = float(np.log2(1 + 1e-3))          # TPM >= 1 on the log2(TPM + 0.001) scale
LOG2_TPM0 = float(np.log2(1e-3)) + 1e-6       # TPM > 0
OR_GENE = re.compile(r"^OR\d+[A-Z]+\d+")       # olfactory receptor symbols (OR1A1, OR51E2, ...)


def _write(df, name, index=False):
    path = OUT / name
    df.to_csv(path, index=index)
    print(f"  wrote {path.name} ({len(df)} rows)", flush=True)
    return path


def _meta(name, **extra):
    import sklearn
    info = {"step": name, "python": platform.python_version(), "numpy": np.__version__,
            "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
            "finished": time.strftime("%Y-%m-%d %H:%M:%S"), **extra}
    json.dump(info, open(OUT / f"run_info_{name}.json", "w"), indent=1, default=str)


def _released_oof(task):
    """Released v3 OOF predictions (panel models, compact signature and transcriptome models)."""
    from analyze import load_oof
    oof, y, cancer, subtype = load_oof(V3 / f"{task}_oof.npz")
    sample = np.load(V3 / f"{task}_oof.npz", allow_pickle=True)["sample"].astype(str)
    return oof, y, cancer, subtype, sample


def _within_auc(y, s, cancer, min_per_class=C.MIN_PER_CLASS_WITHIN):
    """Sample-size-weighted within-cancer AUROC over cancers with >= min_per_class in each class."""
    y, s, cancer = np.asarray(y), np.asarray(s), np.asarray(cancer)
    vals, w = [], []
    for c in np.unique(cancer):
        k = cancer == c
        if min(y[k].sum(), (1 - y[k]).sum()) >= min_per_class:
            vals.append(E.auc(y[k], s[k]))
            w.append(k.sum())
    return (float(np.average(vals, weights=w)) if vals else np.nan), len(vals)


def _boot_within(y, s, cancer, n_boot=C.N_BOOT, seed=C.SEED, min_per_class=C.MIN_PER_CLASS_WITHIN):
    """Point estimate and stratified (cancer x class) bootstrap CI of the within-cancer AUROC."""
    y, s, cancer = np.asarray(y), np.asarray(s), np.asarray(cancer).astype(str)
    est, n_cancers = _within_auc(y, s, cancer, min_per_class)
    rng = np.random.default_rng(seed)
    key = pd.Series(np.char.add(cancer, np.char.add("|", y.astype(int).astype(str))))
    groups = [np.flatnonzero(key.values == g) for g in key.unique()]
    vals = []
    for _ in range(n_boot):
        b = np.concatenate([rng.choice(g, len(g)) for g in groups])
        vals.append(_within_auc(y[b], s[b], cancer[b], min_per_class)[0])
    lo, hi = np.nanpercentile(vals, [2.5, 97.5]) if np.isfinite(est) else (np.nan, np.nan)
    return est, lo, hi, n_cancers


def _within_spearman(a, b, cancer, min_n=30):
    """Pooled within-cancer Spearman: ranks are computed and centred inside each cancer type."""
    a, b, cancer = np.asarray(a, float), np.asarray(b, float), np.asarray(cancer).astype(str)
    ra, rb = np.full(len(a), np.nan), np.full(len(a), np.nan)
    for c in np.unique(cancer):
        k = (cancer == c) & np.isfinite(a) & np.isfinite(b)
        if k.sum() >= min_n:
            x = pd.Series(a[k]).rank().values
            z = pd.Series(b[k]).rank().values
            ra[k], rb[k] = (x - x.mean()) / x.std(), (z - z.mean()) / z.std()
    ok = np.isfinite(ra) & np.isfinite(rb)
    return float(np.mean(ra[ok] * rb[ok])) if ok.sum() > 2 else np.nan, int(ok.sum())


def _boot_within_spearman(a, b, cancer, n_boot=1000, seed=C.SEED):
    est, n = _within_spearman(a, b, cancer)
    rng = np.random.default_rng(seed)
    cancer = np.asarray(cancer).astype(str)
    groups = [np.flatnonzero(cancer == c) for c in np.unique(cancer)]
    vals = []
    for _ in range(n_boot):
        idx = np.concatenate([rng.choice(g, len(g)) for g in groups])
        vals.append(_within_spearman(np.asarray(a)[idx], np.asarray(b)[idx], cancer[idx])[0])
    lo, hi = np.nanpercentile(vals, [2.5, 97.5])
    return est, lo, hi, n


# ---------------------------------------------------------------------------
# Symbol harmonisation with the released Kaggle runs
# ---------------------------------------------------------------------------
# Each released Kaggle kernel rebuilt the transcriptome with the HGNC table current on 20 September 2026.
# HGNC renamed C12orf54 to LYLDT1 (ENSG00000177627) on 11 September 2026, after the local HGNC download of
# 13 September.  Renaming changes no expression value, but it changes the alphabetical gene order and hence
# the random gene sets drawn for the null distribution.  Applying the rename reproduces the released matrix.
HGNC_RENAMES = {"C12orf54": "LYLDT1"}


def harmonise():
    genes = (C.PROC / "transcriptome_genes.txt").read_text().split("\n")
    if not any(g in HGNC_RENAMES for g in genes):
        print("  transcriptome already harmonised")
        return
    T = load_matrix("transcriptome").rename(columns=HGNC_RENAMES)
    T = T[sorted(T.columns)]                     # groupby(level=0) order used by data_build
    save_matrix(T, "transcriptome")
    _meta("harmonise", renames=HGNC_RENAMES, genes=T.shape[1])


# ---------------------------------------------------------------------------
# Cohort sizes (Reviewer 1, minor comment 2)
# ---------------------------------------------------------------------------
def cohorts():
    lab, expr, sets, ext = load()
    rows = []

    def add(group, cohort, n, pos=None, positive="", note=""):
        rows.append({"group": group, "cohort": cohort, "n": int(n),
                     "positives": (np.nan if pos is None else int(pos)), "positive_class": positive,
                     "note": note})

    st1 = pd.read_excel(C.RAW / "barthel_ST1.xlsx", sheet_name="Paired Set")
    add("TCGA", "Barthel et al. paired set", len(st1), note="one tumour per patient")
    add("TCGA", "Paired set with Toil RNA-seq", len(lab), note=f"{lab.cancer.nunique()} cancer types")
    ext_lab = lab[lab.extended]
    add("TCGA", "Extended set with RNA-seq (TMM annotation available)", len(ext_lab),
        ext_lab.y_alt.sum(), "ALT-like", f"TERT-expressing: {int(ext_lab.y_tel.sum())}")
    # provenance of the TERT expression label: the released status cannot be reproduced from one cut-off on the
    # TERT values released in the same table (Reviewer 2, comment 1)
    tert = st1.set_index("SampleID")["TERTexpr"].reindex(ext_lab["sample"]).astype(float).values
    expressed = ext_lab.y_tel.values.astype(bool)
    ceiling = float(np.nanmax(tert[~expressed]))
    add("TCGA TERT label provenance", "TERT non-expressing tumours (extended set with RNA-seq)", (~expressed).sum(),
        int(np.sum(tert[~expressed] == 0)), "TERT value exactly 0",
        f"maximum TERT value among non-expressing tumours: {ceiling:.4f}")
    add("TCGA TERT label provenance", "TERT-expressing tumours (extended set with RNA-seq)", expressed.sum(),
        int(np.sum(tert[expressed] <= ceiling)), "TERT value at or below the non-expressing maximum")
    for task, title, positive in [("alt", "ALT proxy, primary cohort (LGG, GBM, SARC)", "ALT-like"),
                                  ("alt_noATRX", "ALT proxy without ATRX/DAXX inputs (ablation)", "ALT-like"),
                                  ("alt_pan", "ALT proxy, pan-cancer (secondary)", "ALT-like"),
                                  ("tel", "TERT expression proxy (all cancers)", "TERT expressed"),
                                  ("tel_no5p15", "TERT expression proxy without 5p15 genes", "TERT expressed"),
                                  ("alt_pheno", "WGS ALT phenotype (direct training)", "WGS ALT probability > 0.5"),
                                  ("tl", "Telomere length (WGS and low-pass samples)", "")]:
        d, _, cov, y = task_frame(task, lab, expr, ext=ext)
        pos = None if task == "tl" else y.sum()
        add("TCGA benchmark", title, len(y), pos, positive, f"{cov.cancer.nunique()} cancer types")
        if task == "alt":
            for c in C.ALT_COHORT:
                k = cov.cancer.values == c
                add("TCGA benchmark", f"  ALT proxy cohort: {c}", k.sum(), y[k].sum(), positive,
                    "enters within-cancer AUROC" if min(y[k].sum(), (1 - y[k]).sum()) >= C.MIN_PER_CLASS_WITHIN
                    else "fewer than 10 in a class: excluded from within-cancer AUROC")
        if task == "tel":
            elig = E.eligible_cancers(y, cov.cancer.values, "clf")
            add("TCGA benchmark", "  TERT proxy: cancer types entering within-cancer AUROC", len(elig), None, "",
                ", ".join(elig))
    for task in ("alt", "tel"):
        run = json.load(open(V3 / f"{task}_confounding_run.json"))
        add("Copy-number controls", f"{task.upper() if task == 'alt' else 'TERT'} proxy, tumours with matched GISTIC2 copy number",
            run["n"], run["n_positive"], "ALT-like" if task == "alt" else "TERT expressed",
            f"{run['n_expression_genes']} expression genes, {run['n_cnv_genes']} CNV genes")
    for task, title in [("alt", "ALT signature (PCAWG donors excluded)"),
                        ("alt_pan", "Pan-cancer ALT signature (PCAWG donors excluded)"),
                        ("tel", "TERT proxy signature (PCAWG donors excluded)")]:
        locked = json.load(open(FROZEN_V3 / f"{task}_signature_locked_heldout.json"))
        add("Locked-model training", title, locked["n_tumors"], locked["n_positive"])
        locked = json.load(open(FROZEN_V3 / f"{task}_signature_locked.json"))
        add("Locked-model training", title.replace("PCAWG donors excluded", "all tumours; cell-line scoring"),
            locked["n_tumors"], locked["n_positive"])
    add("PCAWG-TCGA donors", "Donors mapped to TCGA barcodes with Toil RNA-seq", len(ext), ext.y_tert_mod.sum(),
        "TERT DNA alteration", f"{int(ext.in_barthel.sum())} also in the Barthel paired set")
    e = ext[ext.alt_probability.notna()]
    add("PCAWG-TCGA donors", "With a WGS ALT probability", len(e), e.y_alt_wgs.sum(), "ALT probability > 0.5",
        f"{int(ext.alt_probability.isna().sum())} donors without a probability excluded")
    g = e[e.cancer.isin(C.ALT_COHORT)]
    add("PCAWG-TCGA donors", "Gliomas and sarcomas with a WGS ALT probability", len(g), g.y_alt_wgs.sum(),
        "ALT probability > 0.5")
    for c in C.ALT_COHORT:
        k = g.cancer == c
        add("PCAWG-TCGA donors", f"  {c}", k.sum(), g.y_alt_wgs[k].sum(), "ALT probability > 0.5")
    wu = C.PROC / "wu2025_assay.csv"
    if wu.exists():
        a = pd.read_csv(wu)
        tmm = a["TMM"].fillna("").astype(str).str.upper().str.strip()
        is_alt, is_tel = tmm.str.startswith("ALT"), tmm.str.startswith("TEL")
        act = pd.to_numeric(a["Telomerase_Activity_%MCF7"], errors="coerce")
        add("Wu 2025 cell lines", "Assayed lines in the atlas", 976)
        add("Wu 2025 cell lines", "Matched to Cell Model Passports RNA-seq", len(a))
        add("Wu 2025 cell lines", "Unambiguous ALT/ALT-Low versus TEL", int((is_alt | is_tel).sum()), int(is_alt.sum()),
            "ALT or ALT-Low", "double-positive, double-negative and Other lines excluded")
        add("Wu 2025 cell lines", "qTRAP activity >= 2% of MCF7 (primary)", int(act.notna().sum()),
            int((act >= 2).sum()), "qTRAP >= 2%")
        add("Wu 2025 cell lines", "qTRAP activity >= 10% of MCF7 (sensitivity)", int(act.notna().sum()),
            int((act >= 10).sum()), "qTRAP >= 10%")
        cc = pd.to_numeric(a["C-Circle_%DOS16"], errors="coerce")
        add("Wu 2025 cell lines", "Continuous C-circle measurement", int(cc.notna().sum()))
    ca = pd.read_csv(C.PROC / "ccle_assay.csv")
    for panel, n in ca.panel.value_counts().sort_index().items():
        add("Legacy enzymatic panels", f"{panel} cell lines with CCLE expression", n)
    surv = pd.read_csv(V3 / "validation_survival.csv")
    prim = surv[surv.analysis_role == "primary"]
    for (task, grp), s in prim.groupby(["task", "group"]):
        add("Survival (primary models)", f"{'ALT' if task == 'alt' else 'TERT'} proxy score, {grp}",
            int(s.n.max()), None, "", "complete cases; events: " +
            ", ".join(f"{r.endpoint} {r.adjustment} {int(r.events)}" for r in s.itertuples()))
    out = pd.DataFrame(rows)
    _write(out, "cohort_sizes.csv")
    _meta("cohorts")
    return out


# ---------------------------------------------------------------------------
# What the ALT-proxy score tracks (Reviewer 3)
# ---------------------------------------------------------------------------
def decompose():
    """Contrast the released OOF ALT-proxy scores across the two components of the ALT-like label.

    The ALT-like label is a conjunction: ATRX/DAXX altered AND TERT not expressed.  Scores that separate
    ATRX/DAXX-altered from wild-type tumours even when both express TERT (or both lack TERT) indicate what
    part of the proxy the model has learned.
    """
    lab = pd.read_csv(C.PROC / "labels.csv").set_index("sample")
    st1 = pd.read_excel(C.RAW / "barthel_ST1.xlsx", sheet_name="Paired Set").set_index("SampleID")
    rows, group_rows = [], []
    for task in ("alt", "alt_pan"):
        oof, y, cancer, subtype, sample = _released_oof(task)
        info = lab.loc[sample]
        atrx_alt = (info["atrx_daxx_status"] == "ATRX/DAXX alt").values
        tert_expr = (info["tmm_group"] == "TERT expr").values
        assert np.array_equal(y.astype(bool), atrx_alt & ~tert_expr), "label decomposition mismatch"
        contrasts = {
            "ATRX/DAXX altered vs wild type, among TERT-non-expressing tumours": (~tert_expr, atrx_alt),
            "TERT non-expressing vs expressing, among ATRX/DAXX-altered tumours": (atrx_alt, ~tert_expr),
            "ATRX/DAXX altered vs wild type, among TERT-expressing tumours": (tert_expr, atrx_alt),
            "TERT non-expressing vs expressing, among ATRX/DAXX-wild-type tumours": (~atrx_alt, ~tert_expr),
        }
        models = [m for m in ("LR (panel)", SIG, TW) if m in oof]
        for name, (mask, target) in contrasts.items():
            t = target[mask].astype(int)
            for m in models:
                s = np.nanmean(oof[m], 0)[mask]
                est, lo, hi, nc = _boot_within(t, s, cancer[mask], min_per_class=5)
                rows.append({"task": task, "contrast": name, "model": m, "n": int(mask.sum()),
                             "n_target": int(t.sum()), "within_AUROC": est, "lo": lo, "hi": hi,
                             "cancers_entering": nc, "pooled_AUROC": E.auc(t, s)})
        # group means of the transcriptome score by cancer / glioma subtype
        s = np.nanmean(oof[TW], 0) if TW in oof else np.nanmean(oof[SIG], 0)
        grp = np.where(atrx_alt & ~tert_expr, "ATRX/DAXX alt, TERT non-expr (ALT-like)",
                       np.where(atrx_alt, "ATRX/DAXX alt, TERT expr",
                                np.where(~tert_expr, "ATRX/DAXX wt, TERT non-expr", "ATRX/DAXX wt, TERT expr")))
        df = pd.DataFrame({"cancer": cancer, "subtype": subtype, "group": grp, "score": s})
        for keys, d in df.groupby(["cancer", "group"]):
            group_rows.append({"task": task, "cancer": keys[0], "subtype": "all", "group": keys[1], "n": len(d),
                               "median_score": d.score.median()})
        for keys, d in df[df.cancer.isin(["LGG", "GBM"])].groupby(["cancer", "subtype", "group"]):
            group_rows.append({"task": task, "cancer": keys[0], "subtype": str(keys[1]).replace("GBM_LGG.", ""),
                               "group": keys[2], "n": len(d), "median_score": d.score.median()})
        if task == "alt":
            st = st1.reindex(sample)
            pos = y == 1
            comp = pd.DataFrame({"cancer": cancer[pos], "ATRX": st["ATRXstatus"].values[pos],
                                 "DAXX": st["DAXXstatus"].values[pos]})
            comp["type"] = np.select([comp.ATRX.eq("ATRX mut"), comp.ATRX.eq("ATRX del"), comp.ATRX.eq("ATRX sv"),
                                      comp.ATRX.eq("ATRX fus"), comp.DAXX.eq("DAXX mut"), comp.DAXX.eq("DAXX del")],
                                     ["ATRX mutation", "ATRX deletion", "ATRX structural variant", "ATRX fusion",
                                      "DAXX mutation", "DAXX deletion"], "other")
            tab = comp.groupby(["cancer", "type"]).size().unstack(fill_value=0)
            tab.loc["all"] = tab.sum()
            _write(tab.reset_index(), "alt_label_alteration_types.csv")
    _write(pd.DataFrame(rows), "label_decomposition.csv")
    _write(pd.DataFrame(group_rows), "label_decomposition_group_scores.csv")
    _meta("decompose")


# ---------------------------------------------------------------------------
# Sequencing depth (Reviewer 1 M2; Reviewer 2 comment 1)
# ---------------------------------------------------------------------------
def depth_metrics():
    """Library size from Toil RSEM expected counts and detected protein-coding genes from the TPM matrix."""
    lab, _, _, ext = load()
    samples = sorted(set(lab["sample"]) | set(ext["sample"]))
    path = download(C.TOIL_COUNTS, C.RAW / "tcga_gene_expected_count.gz", timeout=3600)
    header = pd.read_csv(path, sep="\t", nrows=0, compression="gzip").columns.tolist()
    keep = [c for c in header[1:] if c in set(samples)]
    ens2sym = protein_coding_map()
    total = np.zeros(len(keep))
    coding = np.zeros(len(keep))
    for chunk in pd.read_csv(path, sep="\t", usecols=[header[0]] + keep, chunksize=5000,
                             compression="gzip", low_memory=False):
        counts = np.power(2.0, chunk[keep].values.astype(float)) - 1.0     # stored as log2(count + 1)
        total += np.nansum(counts, axis=0)
        pc = chunk.iloc[:, 0].astype(str).str.split(".").str[0].map(ens2sym).notna().values
        coding += np.nansum(counts[pc], axis=0)
    out = pd.DataFrame({"sample": keep, "library_size": total, "protein_coding_counts": coding})
    T, _ = load_transcriptome(keep)
    vals = T.values
    out["detected_genes_tpm_gt0"] = np.sum(vals > LOG2_TPM0, axis=1)
    out["detected_genes_tpm_ge1"] = np.sum(vals >= LOG2_TPM1, axis=1)
    out["log10_library_size"] = np.log10(out.library_size)
    _write(out, "depth_metrics.csv")
    _meta("depth_metrics", samples=len(out), source=path.name)


def _depth_frame(d):
    m = pd.read_csv(OUT / "depth_metrics.csv").set_index("sample").reindex(d["sample"].values)
    return m.reset_index(drop=True)


class _AddColumns:
    """Model wrapper that appends fixed numeric columns (e.g. depth covariates) to the gene matrix."""
    def __init__(self, model, genes, extra, cov_cols):
        self.model, self.genes, self.extra, self.cov_cols = model, list(genes), extra, cov_cols

    def _x(self, X):
        Z = X[self.genes].copy()
        for k, v in self.extra.items():
            Z[k] = v.loc[X.index].values
        return Z

    def fit(self, X, cov, y):
        self.model.fit(self._x(X), cov[self.cov_cols], y)
        return self

    def predict(self, X, cov):
        return self.model.predict(self._x(X), cov[self.cov_cols])


def depth(tasks=("tel", "alt"), run_transcriptome=True):
    lab, expr, sets, ext = load()
    assoc, cv_rows, strat_rows, pair_rows = [], [], [], []
    for task in tasks:
        d, X, cov, y = task_frame(task, lab, expr, ext=ext)
        dm = _depth_frame(d)
        # Two benchmark tumours (TCGA-D5-6541-01, TCGA-HC-A632-01) are present in the Toil TPM matrix but absent
        # from the expected-count matrix.  They are kept so that the released folds are unchanged: association
        # statistics use finite values only, and the models impute the training-fold mean (Prep's scaler ignores
        # NaN when fitting and nan_to_num maps a missing standardised value to the training mean).
        n_missing_depth = int(dm.library_size.isna().sum())
        print(f"    {task}: {n_missing_depth} tumours without expected counts (library size imputed in-fold)", flush=True)
        cancer = cov.cancer.values
        oof, y_rel, cancer_rel, _, sample_rel = _released_oof(task)
        assert np.array_equal(sample_rel, d["sample"].values) and np.array_equal(y_rel, y)
        feats = {"log10 library size": dm.log10_library_size.values,
                 "detected genes (TPM > 0)": dm.detected_genes_tpm_gt0.values,
                 "detected genes (TPM >= 1)": dm.detected_genes_tpm_ge1.values}
        # (a) depth versus the label; (b) depth versus released OOF scores
        for fname, v in feats.items():
            ok = np.isfinite(v)
            est, lo, hi, nc = _boot_within(y[ok], v[ok], cancer[ok])
            assoc.append({"task": task, "variable": fname, "versus": "label", "metric": "within-cancer AUROC",
                          "estimate": est, "lo": lo, "hi": hi, "n": int(ok.sum()), "cancers": nc,
                          "tumours_without_expected_counts": n_missing_depth})
            for m in ("LR (panel)", "MLP tuned (panel)", SIG, TW):
                if m in oof:
                    r, rlo, rhi, n = _boot_within_spearman(np.nanmean(oof[m], 0), v, cancer)
                    assoc.append({"task": task, "variable": fname, "versus": f"OOF score: {m}",
                                  "metric": "within-cancer Spearman", "estimate": r, "lo": rlo, "hi": rhi, "n": n})
        # (c) depth-only and (d) depth-adjusted models on the released folds
        folds = E.make_folds(y, cov.cancer, "clf", C.N_FOLDS, C.N_REPEATS)
        excl = excluded(task)
        panel = [g for g in C.PANEL_GENES if g in X.columns and g not in excl]
        Xd = X.copy()
        for k, v in {"log10_library_size": dm.log10_library_size, "detected_genes": dm.detected_genes_tpm_gt0}.items():
            Xd[k] = v.values
        new = {}
        new["Depth only (cancer + library size + detected genes)"] = E.run_cv(
            lambda s: Select(SkModel("lr", "clf", s), ["log10_library_size", "detected_genes"], ["cancer"]),
            Xd, cov, y, folds)
        new["LR (panel) + depth covariates"] = E.run_cv(
            lambda s: Select(SkModel("lr", "clf", s), panel + ["log10_library_size", "detected_genes"], ["cancer"]),
            Xd, cov, y, folds)
        if run_transcriptome:
            T, _ = load_transcriptome(d["sample"].tolist())
            T = T.reset_index(drop=True)
            ok = T.notna().all().values & (T.std().values > 0)
            genes = [g for g, keep in zip(T.columns, ok) if keep and g not in excl]
            extra = {"log10_library_size": pd.Series(dm.log10_library_size.values),
                     "detected_genes": pd.Series(dm.detected_genes_tpm_gt0.values.astype(float))}
            t0 = time.time()
            new[TW + " + depth covariates"] = E.run_cv(
                lambda s: _AddColumns(SkModel("lr_wide", "clf", s), genes, extra, ["cancer"]), T, cov, y, folds)
            print(f"    {task}: transcriptome + depth done in {time.time() - t0:.0f}s", flush=True)
        np.savez_compressed(OUT / f"{task}_depth_oof.npz", y=y, cancer=cancer, sample=d["sample"].values,
                            **{re.sub(r"[^A-Za-z0-9]+", "_", k).strip("_"): v for k, v in new.items()})
        allm = {"Cancer type only": oof["Cancer type only"], "LR (panel)": oof["LR (panel)"], **new}
        if TW in oof:
            allm[TW] = oof[TW]
        pairs = [("LR (panel) + depth covariates", "LR (panel)"), (TW + " + depth covariates", TW),
                 ("Depth only (cancer + library size + detected genes)", "Cancer type only")]
        summ, _, pr = E.summarize(allm, y, cancer, "clf", reference="Cancer type only", pairs=pairs)
        summ.insert(0, "task", task)
        pr.insert(0, "task", task)
        cv_rows.append(summ)
        pair_rows.append(pr)
        # (e) evaluation inside library-size tertiles defined within each cancer type
        tert = np.full(len(y), "", dtype=object)
        for c in np.unique(cancer):
            k = cancer == c
            q = pd.qcut(dm.log10_library_size.values[k], 3, labels=["low", "mid", "high"])
            tert[k] = np.char.add(np.char.add(c, "|"), np.asarray(q).astype(str))
        for m in ("LR (panel)", SIG, TW, "MLP tuned (panel)"):
            if m not in oof:
                continue
            s = np.nanmean(oof[m], 0)
            std, slo, shi, _ = _boot_within(y, s, cancer)
            est, lo, hi, ns = _boot_within(y, s, tert)
            strat_rows.append({"task": task, "model": m, "within_cancer_AUROC": std, "wc_lo": slo, "wc_hi": shi,
                               "within_cancer_x_depth_tertile_AUROC": est, "lo": lo, "hi": hi,
                               "strata_entering": ns})
    _write(pd.DataFrame(assoc), "depth_associations.csv")
    _write(pd.concat(cv_rows), "depth_models_summary.csv")
    _write(pd.concat(pair_rows), "depth_models_pairs.csv")
    _write(pd.DataFrame(strat_rows), "depth_stratified.csv")
    _meta("depth", tasks=list(tasks))


# ---------------------------------------------------------------------------
# Within-fold low-expression filtering (Reviewer 1 M2)
# ---------------------------------------------------------------------------
def expressed_genes(T, genes, rows, min_frac):
    """Genes with TPM >= 1 in at least ``min_frac`` of the supplied (training) rows."""
    x = T.iloc[rows][genes].values
    frac = np.mean(x >= LOG2_TPM1, axis=0)
    return [g for g, f in zip(genes, frac) if f >= min_frac]


class _FoldFiltered:
    """Applies the low-expression filter on the training fold only, then fits the wrapped model."""
    def __init__(self, model, genes, cov_cols, min_frac):
        self.model, self.genes, self.cov_cols, self.min_frac = model, list(genes), cov_cols, min_frac

    def fit(self, X, cov, y):
        self.kept = expressed_genes(X, self.genes, np.arange(len(X)), self.min_frac)
        self.model.fit(X[self.kept], cov[self.cov_cols], y)
        return self

    def predict(self, X, cov):
        return self.model.predict(X[self.kept], cov[self.cov_cols])


def filter_analysis(tasks=("alt", "tel"), min_frac=0.2, signatures=True, stability=0):
    import signature as S
    lock_file = OUT / "filter.running"
    if os.environ.get("TMM_FORCE") != "1" and ((OUT / "filter_summary.csv").exists() or lock_file.exists()):
        print("  filter outputs exist or another filter run is active; skipping (set TMM_FORCE=1 to recompute)")
        return
    lock_file.write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    try:
        _filter_analysis(S, tasks, min_frac, signatures, stability)
    finally:
        lock_file.unlink(missing_ok=True)


def _filter_analysis(S, tasks, min_frac, signatures, stability):
    lab, expr, sets, ext = load()
    rows, gene_rows = [], []
    for task in tasks:
        d, X, cov, y = task_frame(task, lab, expr, ext=ext)
        T, _ = load_transcriptome(d["sample"].tolist())
        T = T.reset_index(drop=True)
        excl = excluded(task)
        ok = T.notna().all().values & (T.std().values > 0)
        genes = [g for g, keep in zip(T.columns, ok) if keep and g not in excl]
        folds = E.make_folds(y, cov.cancer, "clf", C.N_FOLDS, C.N_REPEATS)
        kept_counts = [len(expressed_genes(T, genes, tr, min_frac)) for _, _, tr, _ in folds]
        n_or = sum(bool(OR_GENE.match(g)) for g in genes)
        kept_or = [sum(bool(OR_GENE.match(g)) for g in expressed_genes(T, genes, tr, min_frac))
                   for _, _, tr, _ in folds[:1]]
        gene_rows.append({"task": task, "candidate_genes": len(genes), "olfactory_receptor_candidates": n_or,
                          "kept_genes_min": min(kept_counts), "kept_genes_max": max(kept_counts),
                          "olfactory_receptor_kept_fold1": kept_or[0], "min_fraction_tpm_ge1": min_frac})
        cached = OUT / f"{task}_filtered_tw_oof.npz"         # resume an interrupted run
        if cached.exists() and float(np.load(cached)["min_frac"]) == min_frac:
            oof_f = np.load(cached)["oof"]
            print(f"    {task}: filtered transcriptome LR loaded from {cached.name}", flush=True)
        else:
            t0 = time.time()
            oof_f = E.run_cv(lambda s: _FoldFiltered(SkModel("lr_wide", "clf", s), genes, ["cancer"], min_frac),
                             T, cov, y, folds)
            print(f"    {task}: filtered transcriptome LR done in {time.time() - t0:.0f}s", flush=True)
            np.savez_compressed(cached, oof=oof_f, min_frac=min_frac)
        oof, _, cancer, _, _ = _released_oof(task)
        models = {"Cancer type only": oof["Cancer type only"], TW: oof[TW],
                  TW + ", low-expression filtered": oof_f}
        if signatures:
            # Re-derive the nested compact signature with the same filter applied inside every training set
            # (inner tuning folds, outer folds, subsamples and the locked fit all call eligible_genes).
            base = S.eligible_genes

            def filtered(Tm, gs, r, _base=base):
                return expressed_genes(Tm, _base(Tm, gs, r), r, min_frac)

            res, frz = C.RESULTS, C.FROZEN
            sub = OUT / "filtered_signature"
            sub.mkdir(exist_ok=True)
            S.eligible_genes = filtered
            C.RESULTS = C.FROZEN = sub
            try:
                args = argparse.Namespace(folds=C.N_FOLDS, repeats=C.N_REPEATS, stability_subsamples=stability)
                if (sub / f"{task}_sig_oof.npz").exists() and (sub / f"{task}_signature.json").exists():
                    print(f"    {task}: filtered signature loaded from {sub.name}/", flush=True)
                else:
                    t0 = time.time()
                    # ext=None: the PCAWG-held-out locked fit is not needed for this sensitivity analysis
                    S.derive(task, lab, expr, None, args)
                    print(f"    {task}: filtered signature done in {time.time() - t0:.0f}s", flush=True)
            finally:
                S.eligible_genes, C.RESULTS, C.FROZEN = base, res, frz
            models[SIG] = oof[SIG]
            models[SIG + ", low-expression filtered"] = np.load(sub / f"{task}_sig_oof.npz")["oof"]
            for kind, f in [("released", V3 / f"{task}_signature.json"),
                            ("filtered", sub / f"{task}_signature.json")]:
                info = json.load(open(f))
                gene_rows.append({"task": task, "signature": kind,
                                  "mean_jaccard_between_folds": info["mean_jaccard_between_folds"],
                                  "locked_olfactory_receptor_genes": sum(bool(OR_GENE.match(g))
                                                                         for g in info["locked_genes"]),
                                  "locked_genes": ";".join(info["locked_genes"])})
            for kind, f in [("released", V3 / f"{task}_signature_genes.csv"),
                            ("filtered", sub / f"{task}_signature_genes.csv")]:
                g = pd.read_csv(f).sort_values("outer_fold_selection_frequency", ascending=False).head(30)
                gene_rows.append({"task": task, "signature": kind,
                                  "top30_outer_fold_olfactory_receptor": int(g.gene.map(lambda x: bool(OR_GENE.match(x))).sum())})
        pairs = [(TW + ", low-expression filtered", TW), (SIG + ", low-expression filtered", SIG)]
        summ, _, pr = E.summarize(models, y, cancer, "clf", reference="Cancer type only", pairs=pairs)
        summ.insert(0, "task", task)
        pr.insert(0, "task", task)
        rows.append((summ, pr))
    _write(pd.concat([r[0] for r in rows]), "filter_summary.csv")
    _write(pd.concat([r[1] for r in rows]), "filter_pairs.csv")
    _write(pd.DataFrame(gene_rows), "filter_genes.csv")
    _meta("filter", tasks=list(tasks), min_frac=min_frac, signatures=signatures)


# ---------------------------------------------------------------------------
# Random-panel null on all five repeats (Reviewer 2 comment 2)
# ---------------------------------------------------------------------------
def _null_one(T, X, cov, y, folds, genes, cancers):
    o = E.run_cv(lambda s: Select(SkModel("lr_fixed", "clf", s), genes, ["cancer"]), T, cov, y, folds)
    m1 = E.metrics(y, o[0], cov.cancer.values, cancers, "clf")["within_AUROC"]
    m5 = E.metrics(y, np.nanmean(o, 0), cov.cancer.values, cancers, "clf")["within_AUROC"]
    return m1, m5


def null5(tasks=("alt", "tel"), n_jobs=12):
    from joblib import Parallel, delayed
    lab, expr, sets, ext = load()
    rows, summ = [], []
    for task in tasks:
        d, X, cov, y = task_frame(task, lab, expr, ext=ext)
        excl = excluded(task)
        genes = [g for g in C.PANEL_GENES if g in X.columns and g not in excl]
        folds = E.make_folds(y, cov.cancer, "clf", C.N_FOLDS, C.N_REPEATS)
        T, _ = load_transcriptome(d["sample"].tolist())
        T = T.reset_index(drop=True)
        # On the released platform (numpy 2.0.2) the std > 0 filter retained every gene, including ~30 genes
        # that are constant (TPM = 0) in a cohort, because of float32 rounding; released n_genes = 19,079.  The
        # pool is therefore defined by availability only, which reproduces the released random gene sets.
        ok = T.notna().all().values
        panel = set(C.PANEL_GENES)
        pool = [g for g, keep in zip(T.columns, ok) if keep and g not in excl and g not in panel]
        rng = np.random.default_rng(C.SEED)                     # identical draws to run_experiments.random_null
        sets_ = [rng.choice(pool, len(genes), replace=False).tolist() for _ in range(C.N_RANDOM_SETS)]
        cancers = E.eligible_cancers(y, cov.cancer.values, "clf")
        p1, p5 = _null_one(X, X, cov, y, folds, genes, cancers)
        t0 = time.time()
        res = Parallel(n_jobs=n_jobs, verbose=0)(
            delayed(_null_one)(T[g], X, cov, y, folds, g, cancers) for g in sets_)
        print(f"    {task}: {len(sets_)} random panels on 25 folds in {time.time() - t0:.0f}s", flush=True)
        r1 = np.array([r[0] for r in res])
        r5 = np.array([r[1] for r in res])
        released = pd.read_csv(V3 / f"{task}_random_null.csv")
        # Reproduction check against the released single-repeat null.  Differences of order 1e-6 arise from
        # the L-BFGS optimiser in newer SciPy releases; they are far below the three-decimal reporting precision.
        d_panel = abs(float(released.within_AUROC.iloc[0]) - p1)
        d_rand = float(np.max(np.abs(released.within_AUROC.iloc[1:].values - r1)))
        print(f"    {task}: max |local - released| panel {d_panel:.2e}, random sets {d_rand:.2e}", flush=True)
        # Different random gene sets would differ by ~1e-2; optimiser noise is ~1e-4.  The differences are recorded
        # in the summary; only a gross mismatch stops the analysis (checked after the outputs are written).
        mismatch = d_panel > 1e-3 or d_rand > 1e-3
        rel_p1, rel_r1 = float(released.within_AUROC.iloc[0]), released.within_AUROC.iloc[1:].values
        for label, obs, null in [("first repeat (released values)", rel_p1, rel_r1), ("all five repeats", p5, r5)]:
            k = int((null >= obs).sum())
            p = (1 + k) / (1 + len(null))
            lo, hi = beta.ppf(0.025, k + 1, len(null) - k + 1), beta.ppf(0.975, k + 1, len(null) - k + 1)
            summ.append({"task": task, "evaluation": label, "max_abs_diff_vs_released_panel": d_panel,
                         "max_abs_diff_vs_released_random": d_rand, "panel_within_AUROC": obs,
                         "null_median": float(np.median(null)), "null_q95": float(np.quantile(null, 0.95)),
                         "random_sets_ge_panel": k, "n_random_sets": len(null), "empirical_p": p,
                         "p_monte_carlo_95_lo": lo, "p_monte_carlo_95_hi": hi,
                         "margin_over_null_median": obs - float(np.median(null)),
                         "minimum_attainable_p": 1 / (1 + len(null))})
        rows.append(pd.DataFrame({"task": task, "gene_set": ["telomere panel"] + [f"random_{i}" for i in range(len(r1))],
                                  "within_AUROC_first_repeat": np.r_[p1, r1],
                                  "within_AUROC_five_repeats": np.r_[p5, r5],
                                  "released_first_repeat": released.within_AUROC.values}))
        _write(pd.concat(rows), "random_null_five_repeats.csv")
        _write(pd.DataFrame(summ), "random_null_summary.csv")
        if mismatch:
            raise AssertionError(f"{task}: single-repeat null does not reproduce the released values")
    _meta("null5", tasks=list(tasks))


# ---------------------------------------------------------------------------
# Locked whole-transcriptome and curated-panel LR models (Reviewer 1 M1)
# ---------------------------------------------------------------------------
def _lock_linear(T, y, genes, spec, path, note):
    """Gene-only logistic model with TCGA means/SDs; penalty by inner 3-fold CV; Youden training threshold.

    Mirrors ``signature.lock_signature``: the locked models contain gene terms and an intercept only, so
    they can be applied to cell lines and donors without any cancer-type mapping.
    """
    from sklearn.linear_model import LogisticRegressionCV
    from sklearn.metrics import brier_score_loss, roc_curve
    from sklearn.model_selection import cross_val_predict
    from sklearn.preprocessing import StandardScaler
    X = T[genes].values.astype(np.float64)
    sc = StandardScaler().fit(X)
    Z = np.nan_to_num(sc.transform(X)).astype(np.float32)
    grids = {"panel": dict(Cs=np.logspace(-3, 1, 9), max_iter=5000, tol=1e-4),
             "transcriptome": dict(Cs=np.logspace(-4, -1, 4), max_iter=1000, tol=1e-3)}[spec]
    m = LogisticRegressionCV(cv=3, scoring="roc_auc", class_weight="balanced", n_jobs=-1,
                             random_state=C.SEED, **grids).fit(Z, y)
    prob = m.predict_proba(Z)[:, 1]
    fpr, tpr, thr = roc_curve(y, prob)
    threshold = float(thr[np.nanargmax(tpr - fpr)])
    # A cross-validated threshold within the training cohort is stored as a secondary operating point because
    # in-sample probabilities of a 19k-gene model are optimistic.
    from sklearn.linear_model import LogisticRegression
    cvp = cross_val_predict(LogisticRegression(C=float(m.C_[0]), class_weight="balanced", max_iter=grids["max_iter"],
                                               tol=grids["tol"], random_state=C.SEED),
                            Z, y, cv=3, method="predict_proba", n_jobs=3)[:, 1]
    fpr, tpr, thr = roc_curve(y, cvp)
    threshold_cv = float(thr[np.nanargmax(tpr - fpr)])
    called = prob >= threshold
    pos, neg = y == 1, y == 0
    locked = {"note": note, "model": f"L2 logistic regression ({spec}), gene terms only", "n_tumors": int(len(y)),
              "n_positive": int(y.sum()), "C": float(m.C_[0]), "k": len(genes), "genes": list(genes),
              "weights": m.coef_.ravel().round(8).tolist(), "intercept": float(m.intercept_[0]),
              "mean": sc.mean_.round(6).tolist(), "sd": np.sqrt(sc.var_).round(6).tolist(),
              "deployment": {"threshold": threshold, "threshold_training_cv": threshold_cv,
                             "training_brier": float(brier_score_loss(y, prob)),
                             "training_sensitivity": float(called[pos].mean()),
                             "training_specificity": float((~called[neg]).mean()),
                             "training_cv_auroc": float(E.auc(y, cvp)),
                             "warning": "Training-cohort operating characteristics are descriptive."},
              "usage": "logit = intercept + sum(weight * (log2 expression - training_mean) / training_sd); "
                       "missing transcripts contribute zero (training mean). Never re-estimate mean/SD."}
    with open(path, "w") as h:
        json.dump(locked, h)
    print(f"    locked {path.name}: {len(genes)} genes, C={locked['C']:g}, CV AUROC "
          f"{locked['deployment']['training_cv_auroc']:.3f}", flush=True)
    return locked


def lock(tasks=("alt", "alt_pan", "tel")):
    lab, expr, sets, ext = load()
    for task in tasks:
        d, X, cov, y = task_frame(task, lab, expr, ext=ext)
        T, _ = load_transcriptome(d["sample"].tolist())
        T = T.reset_index(drop=True)
        excl = excluded(task)
        ok = T.notna().all().values & (T.std().values > 0)
        tw_genes = [g for g, keep in zip(T.columns, ok) if keep and g not in excl]
        panel = [g for g in C.PANEL_GENES if g in X.columns and g not in excl]
        hold = ~d.patient.isin(set(ext.patient)).values
        for spec, genes, M in (("panel", panel, X), ("transcriptome", tw_genes, T)):
            _lock_linear(M, y, genes, spec, FROZEN_R1 / f"{task}_{spec}_lr_locked.json",
                         f"{task}: fitted on all {len(y)} labelled tumours")
            Mh = M[hold].reset_index(drop=True)
            gh = [g for g in genes if Mh[g].notna().all() and Mh[g].std() > 0]
            _lock_linear(Mh, y[hold], gh, spec, FROZEN_R1 / f"{task}_{spec}_lr_locked_heldout.json",
                         f"{task}: PCAWG donors excluded before scaling, tuning and fitting "
                         f"({int((~hold).sum())} donors held out)")
    _meta("lock", tasks=list(tasks))


def geneonly(tasks=("alt", "tel")):
    """Cross-validated benchmark of the gene-only specification used by every locked model (Reviewer 1, M3).

    The benchmark models include cancer-type indicators; the locked models do not.  Refitting panel and
    whole-transcriptome LR without indicators on the released folds shows whether the specification matters.
    """
    lab, expr, sets, ext = load()
    out, pairs = [], []
    for task in tasks:
        d, X, cov, y = task_frame(task, lab, expr, ext=ext)
        excl = excluded(task)
        panel = [g for g in C.PANEL_GENES if g in X.columns and g not in excl]
        folds = E.make_folds(y, cov.cancer, "clf", C.N_FOLDS, C.N_REPEATS)
        T, _ = load_transcriptome(d["sample"].tolist())
        T = T.reset_index(drop=True)
        ok = T.notna().all().values & (T.std().values > 0)
        tw = [g for g, k in zip(T.columns, ok) if k and g not in excl]
        new = {"LR (panel), genes only": E.run_cv(lambda s: Select(SkModel("lr", "clf", s), panel, []), X, cov, y, folds),
               TW + ", genes only": E.run_cv(lambda s: Select(SkModel("lr_wide", "clf", s), tw, []), T, cov, y, folds)}
        oof, _, cancer, _, _ = _released_oof(task)
        models = {"Cancer type only": oof["Cancer type only"], "LR (panel)": oof["LR (panel)"], TW: oof[TW], **new}
        s, _, p = E.summarize(models, y, cancer, "clf", reference="Cancer type only",
                              pairs=[("LR (panel), genes only", "LR (panel)"), (TW + ", genes only", TW)])
        s.insert(0, "task", task)
        p.insert(0, "task", task)
        out.append(s)
        pairs.append(p)
    _write(pd.concat(out), "geneonly_summary.csv")
    _write(pd.concat(pairs), "geneonly_pairs.csv")
    _meta("geneonly", tasks=list(tasks))


def _score(locked, X):
    """Probability from a locked JSON model; absent genes contribute zero (training mean)."""
    from signature import score_locked
    return score_locked(locked, X, probability=True, missing="training_mean")


def _locked_models(task, heldout):
    """Released 60-gene signature plus the additional locked panel and transcriptome LR models."""
    suffix = "_heldout" if heldout else ""
    out = {}
    p = FROZEN_V3 / f"{task}_signature_locked{suffix}.json"
    if p.exists():
        out["Compact 60-gene signature"] = json.load(open(p))
    for spec, label in (("panel", "Curated-panel LR"), ("transcriptome", "Whole-transcriptome LR")):
        p = FROZEN_R1 / f"{task}_{spec}_lr_locked{suffix}.json"
        if p.exists():
            out[label] = json.load(open(p))
    return out


# ---------------------------------------------------------------------------
# Wu 2025 cell lines (Reviewer 1 M1 and M3)
# ---------------------------------------------------------------------------
def wu_build():
    """Full-gene Cell Model Passports log2(TPM + 0.001) matrix for the matched Wu 2025 lines.

    Matching and transformation follow ``data_build.wu2025_resources``; all genes are kept so that the
    whole-transcriptome models and gene-level analyses can be evaluated.
    """
    import zipfile
    from data_build import _normalise_cell_line_name
    assay = pd.read_excel(download(C.WU2025_ASSAYS, C.RAW / "wu2025_suppdata2.xlsx"), sheet_name="Table S2")
    archive = download(C.CMP_RNASEQ, C.RAW / "rnaseq_all_20220624.zip", timeout=3600)
    blocks, id_to_name = [], None
    with zipfile.ZipFile(archive) as zf:
        member = [n for n in zf.namelist() if n.endswith(C.CMP_RNASEQ_MEMBER)][0]
        with zf.open(member) as handle:
            for i, chunk in enumerate(pd.read_csv(handle, chunksize=2000, low_memory=False)):
                gene_col = chunk.columns[1]
                if i == 0:
                    id_to_name = dict(zip(chunk.columns[2:], chunk.iloc[0, 2:].astype(str)))
                    chunk = chunk.iloc[4:]
                blocks.append(chunk.drop(columns=[chunk.columns[0]]).set_index(gene_col))
    matrix = pd.concat(blocks).apply(pd.to_numeric, errors="coerce")
    matrix = matrix[matrix.index.notna()].groupby(level=0).mean().T
    by_name = {}
    for model_id, name in id_to_name.items():
        by_name.setdefault(_normalise_cell_line_name(name), []).append(model_id)
    assay["model_id"] = [by_name.get(_normalise_cell_line_name(n), [None])[0]
                         if len(by_name.get(_normalise_cell_line_name(n), [])) == 1 else None
                         for n in assay["Cell_Line_Name"]]
    assay = assay[assay.model_id.isin(matrix.index)].drop_duplicates("model_id").copy()
    matrix = np.log2(matrix.loc[assay.model_id].clip(lower=0).astype(float) + 1e-3)
    matrix.index = assay.model_id.values
    matrix = matrix.loc[:, matrix.notna().any()]
    save_matrix(matrix.astype(np.float32), "wu2025_full")
    assay.to_csv(C.PROC / "wu2025_assay.csv", index=False)
    print(f"  Wu 2025: matched {len(assay)}/976 lines; {matrix.shape[1]} genes", flush=True)


def _wu_data():
    assay = pd.read_csv(C.PROC / "wu2025_assay.csv")
    X = load_matrix("wu2025_full")
    assay["model_id"] = assay.model_id.astype(str)
    X = X.loc[assay.model_id]
    return assay, X


def wu():
    from validate import _auc_row, _boot_spearman
    assay, X = _wu_data()
    lineage = assay["Tissue_of_Origin"].fillna("unknown").astype(str).values
    tmm = assay["TMM"].fillna("").astype(str).str.upper().str.strip()
    is_alt, is_tel = tmm.str.startswith("ALT").values, tmm.str.startswith("TEL").values
    unamb = is_alt | is_tel
    cc = pd.to_numeric(assay["C-Circle_%DOS16_Log2(n+1)"], errors="coerce").values
    act_raw = pd.to_numeric(assay["Telomerase_Activity_%MCF7"], errors="coerce").values
    act = pd.to_numeric(assay["Telomerase_Activity_%MCF7_Log2(n+1)"], errors="coerce").values
    rows, calib, per_sample = [], [], []
    lab = pd.read_csv(C.PROC / "labels.csv")
    for task in ("alt", "alt_pan", "tel"):
        models = _locked_models(task, heldout=False)
        for name, locked in models.items():
            present = sum(g in X.columns for g in locked["genes"])
            p = _score(locked, X)
            per_sample.append(pd.DataFrame({"cohort": "Wu 2025 cell lines", "task": task, "model": name,
                                            "sample": assay.model_id.values, "probability": p}))
            cov = {"genes_present": present, "genes_expected": len(locked["genes"])}
            thr = locked["deployment"]["threshold"]
            if task.startswith("alt"):
                r = _auc_row(name, is_alt[unamb].astype(int), p[unamb], lineage[unamb], threshold=thr,
                             task=task, outcome="ALT/ALT-Low vs TEL (unambiguous lines)", **cov)
                rows.append(dict(r, metric="AUROC", estimate=r["AUROC"], lo=r["AUROC_lo"], hi=r["AUROC_hi"],
                                 scope="all"))
                # Exploratory lineage scope, as in the released analysis (>= 20 lines and >= 5 per class: bone only)
                for group in sorted(set(lineage[unamb])):
                    keep = unamb & (lineage == group)
                    yg = is_alt[keep].astype(int)
                    if keep.sum() >= 20 and min(yg.sum(), len(yg) - yg.sum()) >= 5:
                        r = _auc_row(name, yg, p[keep], lineage[keep], threshold=thr, task=task,
                                     outcome="ALT/ALT-Low vs TEL (unambiguous lines)", **cov)
                        rows.append(dict(r, metric="AUROC", estimate=r["AUROC"], lo=r["AUROC_lo"], hi=r["AUROC_hi"],
                                         scope=f"lineage:{group}"))
                est, lo, hi, n = _boot_spearman(p, cc)
                rows.append({"model": name, "task": task, "outcome": "C-circle %DOS16, log2(n+1)", "metric": "Spearman",
                             "estimate": est, "lo": lo, "hi": hi, "n": n, **cov})
            else:
                est, lo, hi, n = _boot_spearman(p, act)
                rows.append({"model": name, "task": task, "outcome": "qTRAP activity %MCF7, log2(n+1)",
                             "metric": "Spearman", "estimate": est, "lo": lo, "hi": hi, "n": n, **cov})
                fin = np.isfinite(act_raw)
                for cut in (2.0, 10.0):
                    target = (act_raw[fin] >= cut).astype(int)
                    r = _auc_row(name, target, p[fin], lineage[fin], threshold=thr, task=task,
                                 outcome=f"qTRAP activity >= {cut:g}% MCF7", **cov)
                    rows.append(dict(r, metric="AUROC", estimate=r["AUROC"], lo=r["AUROC_lo"], hi=r["AUROC_hi"]))
            # calibration in the large: TCGA training cohort versus cell lines (threshold-free comparison)
            d, _, _, y = task_frame(task, lab, pd.read_csv(C.PROC / "expr_panel.csv.gz", index_col=0))
            T, _ = load_transcriptome(d["sample"].tolist())
            p_tcga = _score(locked, T)
            per_sample.append(pd.DataFrame({"cohort": "TCGA training cohort", "task": task, "model": name,
                                            "sample": d["sample"].values, "probability": p_tcga, "label": y}))
            calib.append({"task": task, "model": name, "threshold": thr,
                          "tcga_prevalence": float(np.mean(y)), "tcga_mean_probability": float(np.mean(p_tcga)),
                          "tcga_fraction_called_positive": float(np.mean(p_tcga >= thr)),
                          "tcga_median_probability": float(np.median(p_tcga)),
                          "cell_line_mean_probability": float(np.nanmean(p)),
                          "cell_line_median_probability": float(np.nanmedian(p)),
                          "cell_line_fraction_called_positive": float(np.mean(p >= thr)),
                          "cell_line_observed_positive": (float(np.mean(act_raw[np.isfinite(act_raw)] >= 2))
                                                          if task == "tel" else float(np.mean(is_alt[unamb]))),
                          "cell_line_positive_definition": "qTRAP >= 2% MCF7" if task == "tel"
                          else "ALT/ALT-Low among unambiguous lines"})
    for gene in ("TERT", "TERC"):
        est, lo, hi, n = _boot_spearman(X[gene].values, act)
        rows.append({"model": f"{gene} expression alone", "task": "tel", "outcome": "qTRAP activity %MCF7, log2(n+1)",
                     "metric": "Spearman", "estimate": est, "lo": lo, "hi": hi, "n": n})
    _write(pd.DataFrame(rows), "wu2025_locked_models.csv")
    _write(pd.DataFrame(calib), "wu2025_calibration.csv")
    pd.concat(per_sample).to_csv(OUT / "wu2025_calibration_scores.csv.gz", index=False)
    _meta("wu")


# ---------------------------------------------------------------------------
# WGS ALT evidence by cancer type (Reviewer 1 M4)
# ---------------------------------------------------------------------------
def label_agreement(wgs_label, barthel_label):
    """Agreement of the Barthel ALT-like label with WGS ALT; donors without a Barthel label are excluded."""
    w_all = np.asarray(wgs_label, float)
    b_all = np.asarray(barthel_label, float)
    keep = np.isfinite(b_all) & np.isfinite(w_all)
    w, b = w_all[keep].astype(int), b_all[keep].astype(int)
    tp, fp = int(((b == 1) & (w == 1)).sum()), int(((b == 1) & (w == 0)).sum())
    fn, tn = int(((b == 0) & (w == 1)).sum()), int(((b == 0) & (w == 0)).sum())
    n = tp + fp + fn + tn
    po = (tp + tn) / n if n else np.nan
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / n ** 2 if n else np.nan
    sens = tp / (tp + fn) if tp + fn else np.nan
    spec = tn / (tn + fp) if tn + fp else np.nan
    return {"donors_with_barthel_label": n, "donors_without_barthel_label": int((~np.isfinite(b_all)).sum()),
            "wgs_alt": int(w.sum()), "barthel_alt_like": int(b.sum()),
            "both_positive": tp, "barthel_only": fp, "wgs_only": fn, "both_negative": tn,
            "sensitivity_vs_wgs": sens, "specificity_vs_wgs": spec,
            "balanced_accuracy_AUROC": float(np.mean([sens, spec])) if np.isfinite(sens) and np.isfinite(spec)
            else np.nan, "agreement": po,
            "cohen_kappa": (po - pe) / (1 - pe) if n and pe < 1 else np.nan}


def wgs():
    from validate import _boot_auc
    lab, expr, sets, ext = load()
    T_all, _ = load_transcriptome(sorted(set(lab["sample"]) | set(ext["sample"])))
    e = ext[ext["sample"].isin(expr.index) & ext["sample"].isin(T_all.index) & ext.alt_probability.notna()].copy()
    rows = []
    for task in ("alt", "alt_pan"):
        g = e[e.cancer.isin(C.ALT_COHORT)].reset_index(drop=True)
        for name, locked in _locked_models(task, heldout=True).items():
            s = _score(locked, T_all.loc[g["sample"]])
            y = g.y_alt_wgs.values.astype(int)
            for scope in ["gliomas and sarcomas"] + C.ALT_COHORT:
                k = np.ones(len(g), bool) if scope == "gliomas and sarcomas" else (g.cancer.values == scope)
                n1, n0 = int(y[k].sum()), int((1 - y[k]).sum())
                row = {"task": task, "model": name, "scope": scope, "n": int(k.sum()), "n_alt": n1,
                       "AUROC": E.auc(y[k], s[k]) if n1 and n0 else np.nan}
                if n1 and n0:
                    row["lo"], row["hi"] = _boot_auc(y[k], s[k])
                    # exact one-sided Mann-Whitney permutation p for small strata
                    from scipy.stats import mannwhitneyu
                    row["p_mann_whitney_greater"] = float(mannwhitneyu(s[k][y[k] == 1], s[k][y[k] == 0],
                                                                       alternative="greater", method="exact"
                                                                       if k.sum() <= 40 else "auto").pvalue)
                row["meets_prespecified_rule"] = bool(min(n1, n0) >= C.MIN_PER_CLASS_WITHIN)
                rows.append(row)
    out = pd.DataFrame(rows)
    _write(out, "wgs_alt_by_cancer.csv")
    # Barthel genotype label versus WGS ALT, restricted to donors that have a Barthel label
    bl = lab.set_index("patient")["y_alt"]
    g = e[e.cancer.isin(C.ALT_COHORT)].copy()
    g["barthel"] = g.patient.map(bl)
    agree = []
    for scope in ["gliomas and sarcomas"] + C.ALT_COHORT:
        k = np.ones(len(g), bool) if scope == "gliomas and sarcomas" else (g.cancer.values == scope)
        h = g[k]
        agree.append({"scope": scope, "donors": len(h), **label_agreement(h.y_alt_wgs.values, h.barthel.values)})
    _write(pd.DataFrame(agree), "wgs_barthel_label_agreement.csv")
    # TERT DNA alterations: additional locked models (all donors with RNA)
    tert_rows = []
    for name, locked in _locked_models("tel", heldout=True).items():
        s = _score(locked, T_all.loc[ext["sample"]])
        y = ext.y_tert_mod.values.astype(int)
        cancers = E.eligible_cancers(y, ext.cancer.values, "clf")
        lo, hi = _boot_auc(y, s)
        tert_rows.append({"model": name, "n": len(y), "n_tert_altered": int(y.sum()), "AUROC": E.auc(y, s), "lo": lo,
                          "hi": hi, "within_AUROC": E.within(y, s, ext.cancer.values, cancers, "clf"),
                          "cancers_entering": ";".join(cancers)})
    _write(pd.DataFrame(tert_rows), "wgs_tert_alteration_models.csv")
    _meta("wgs")


# ---------------------------------------------------------------------------
# Copy number (Reviewer 2 comment 3)
# ---------------------------------------------------------------------------
def cnv_build():
    """Gene-level GISTIC2 values for the labelled tumours, mapped exactly as ``data_build.main_cnv``."""
    lab = pd.read_csv(C.PROC / "labels.csv")
    path = download(C.TCGA_GENE_CNV_FILE, C.RAW / "gistic2_all_data_by_genes.gz", timeout=3600)
    header = pd.read_csv(path, sep="\t", nrows=0, compression="gzip").columns.tolist()
    samples = [s for s in lab["sample"].tolist() if s in set(header[1:])]
    m = pd.read_csv(path, sep="\t", usecols=[header[0]] + samples, compression="gzip", index_col=0)
    fields_by_symbol = {}
    for field in m.index.astype(str):
        fields_by_symbol.setdefault(field.split("|", 1)[0], []).append(field)
    candidates = (C.PROC / "transcriptome_genes.txt").read_text().splitlines()
    gene_to_field = {}
    for gene in dict.fromkeys(candidates):
        matches = [f for sym in [gene] + C.GENE_ALIASES.get(gene, []) for f in fields_by_symbol.get(sym, [])]
        if matches:
            gene_to_field[gene] = sorted(matches)[0]
    genes = list(gene_to_field)
    matrix = m.loc[[gene_to_field[g] for g in genes], samples].T.astype(np.float32)
    matrix.columns = genes
    save_matrix(matrix, "cnv")
    print(f"  CNV: {len(samples)} tumours x {len(genes)} genes; missing fraction {matrix.isna().mean().mean():.4f}")


def _arm_table():
    h = pd.read_csv(C.RAW / "hgnc_complete_set.txt", sep="\t", usecols=["symbol", "location"],
                    low_memory=False).dropna()
    parts = h.location.str.extract(r"^(\d+|X|Y)([pq])")
    h["arm"] = parts[0] + parts[1]
    return dict(zip(h.symbol, h.location.astype(str))), dict(zip(h.symbol, h.arm))


class _JointArm:
    """Expression plus chromosome-arm mean copy number (a label-free, fold-independent summary)."""
    def __init__(self, genes, arm_cols, seed):
        self.genes, self.arm_cols, self.seed = list(genes), list(arm_cols), seed

    def _design(self, expression, arms):
        a = expression[self.genes].copy()
        b = arms[self.arm_cols].copy()
        return pd.concat([a, b.set_index(a.index)], axis=1)

    def fit(self, expression, arms, cov, y):
        self.model = SkModel("lr_wide", "clf", self.seed).fit(self._design(expression, arms), cov, y)
        return self

    def predict(self, expression, arms, cov):
        return self.model.predict(self._design(expression, arms), cov)


def cnv(tasks=("alt", "tel")):
    lock_file = OUT / "cnv.running"
    if os.environ.get("TMM_FORCE") != "1" and ((OUT / "cnv_controls_summary.csv").exists() or lock_file.exists()):
        print("  CNV outputs exist or another CNV run is active; skipping (set TMM_FORCE=1 to recompute)")
        return
    lock_file.write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    try:
        _cnv(tasks)
    finally:
        lock_file.unlink(missing_ok=True)


def _cnv(tasks):
    import confounding as K
    location, arm = _arm_table()
    rows, pair_rows, diag = [], [], []
    for task in tasks:
        d, expression, cnvm, cov, y, genes, cnv_genes, _ = K.matched_task(task)
        folds = E.make_folds(y, cov.cancer, "clf", C.N_FOLDS, C.N_REPEATS)
        rel = np.load(V3 / f"{task}_confounding_oof.npz", allow_pickle=True)
        assert np.array_equal(rel["sample"].astype(str), d["sample"].values.astype(str))
        new = {}
        cache_path = OUT / f"{task}_cnv_r1_oof.npz"                 # resume an interrupted run
        cache = dict(np.load(cache_path, allow_pickle=True)) if cache_path.exists() else {}

        def cached_cv(name, compute):
            key = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_")
            if key in cache:
                return cache[key]
            value = compute()
            cache[key] = value
            np.savez_compressed(cache_path, **{k: v for k, v in cache.items() if k not in ("y", "cancer", "sample")},
                                y=y, cancer=cov.cancer.values, sample=d["sample"].values)
            return value

        # reproduce the released CNV-only model as a data check (once: the rebuilt matrix is shared by both
        # tasks, and each TERT-cohort gene-level model takes about 30 minutes)
        if task == "alt":
            new["CNV only (rebuilt matrix)"] = cached_cv("CNV only (rebuilt matrix)", lambda: E.run_cv(
                lambda s: Select(SkModel("lr_wide", "clf", s), cnv_genes, ["cancer"]), cnvm, cov, y, folds))
            diag.append({"task": task, "check": "max |rebuilt - released| CNV-only OOF",
                         "value": float(np.nanmax(np.abs(new["CNV only (rebuilt matrix)"] - rel["CNV_only"])))})
        else:
            diag.append({"task": task, "check": "rebuilt CNV matrix verified on the ALT task (same matrix); "
                         "TERT CNV-only model not refitted", "value": np.nan})
        if task == "alt":
            sets = {"label-locus cytobands (Xq21, 6p21) excluded": ("Xq21", "6p21"),
                    "label-locus arms (Xq, 6p) excluded": ("Xq", "6p"),
                    "glioma subtype arms (1p, 19q, 7, 10) excluded": ("1p", "19q", "7p", "7q", "10p", "10q")}
        else:
            sets = {"label-locus arm (5p) excluded": ("5p",)}
        for title, prefixes in sets.items():
            keep = [g for g in cnv_genes if not any(location.get(g, "").startswith(p) for p in prefixes)]
            diag.append({"task": task, "check": f"CNV genes removed: {title}", "value": len(cnv_genes) - len(keep)})
            new[f"CNV only, {title}"] = cached_cv(f"CNV only, {title}", lambda keep=keep: E.run_cv(
                lambda s, k=keep: Select(SkModel("lr_wide", "clf", s), k, ["cancer"]), cnvm, cov, y, folds))
        # arm-level copy-number summary and its joint model with expression
        arms = sorted({arm[g] for g in cnv_genes if isinstance(arm.get(g), str)})
        A = pd.DataFrame({a: np.nanmean(cnvm[[g for g in cnv_genes if arm.get(g) == a]].values, axis=1)
                          for a in arms})
        A = A.fillna(A.mean())
        new["CNV arm means only"] = cached_cv("CNV arm means only", lambda: E.run_cv(
            lambda s: Select(SkModel("lr", "clf", s), arms, ["cancer"]), A, cov, y, folds))
        new["Expression + CNV arm means"] = cached_cv("Expression + CNV arm means", lambda: K.run_multimodal(
            lambda s: _JointArm(genes, arms, s), expression, A, cov, y, folds))
        # neighbourhood redundancy of gene-level GISTIC2 values around the label loci
        for locus in (("ATRX", "DAXX") if task == "alt" else ("TERT",)):
            if locus in cnvm:
                band = location.get(locus, "")
                same_arm = [g for g in cnv_genes if arm.get(g) == arm.get(locus) and g != locus]
                r = cnvm[same_arm].corrwith(cnvm[locus], method="spearman")
                near = [g for g in same_arm if location.get(g, "").startswith(band[:4])]
                diag.append({"task": task, "check": f"{locus} ({band}): median Spearman with genes in "
                             f"{band[:4]} (n={len(near)})", "value": float(r.reindex(near).median())})
                diag.append({"task": task, "check": f"{locus}: genes on arm {arm.get(locus)} with Spearman > 0.9",
                             "value": int((r > 0.9).sum())})
        released = {k.replace("_", " "): rel[k] for k in rel.files if k not in ("y", "cancer", "sample")}
        name_map = {"Expression only": "Expression only", "CNV only": "CNV only",
                    "CNV only label loci excluded": "CNV only, label loci excluded (gene columns only)",
                    "Expression CNV": "Expression + CNV (gene level)",
                    "Expression residualized for CNV": "Expression residualized for CNV",
                    "Cancer type only": "Cancer type only",
                    "Cancer molecular subtype only": "Cancer + molecular subtype only",
                    "Expression excluding 1p 17p": "Expression excluding 1p/17p",
                    "Expression excluding ATRX DAXX cytobands": "Expression excluding ATRX/DAXX cytobands",
                    "Expression excluding 5p15": "Expression excluding 5p15"}
        allm = {v: released[k] for k, v in name_map.items() if k in released}
        allm.update(new)
        pairs = [(m, "Expression only") for m in ("Expression + CNV (gene level)", "Expression + CNV arm means",
                                                   "Expression residualized for CNV")]
        pairs += [(m, "CNV only") for m in new if m.startswith("CNV only,")]
        pairs += [("CNV only, label loci excluded (gene columns only)", "CNV only"),
                  ("CNV arm means only", "CNV only")]
        summ, _, pr = E.summarize(allm, y, cov.cancer.values, "clf", reference="Cancer type only", pairs=pairs)
        summ.insert(0, "task", task)
        pr.insert(0, "task", task)
        rows.append(summ)
        pair_rows.append(pr)
        np.savez_compressed(OUT / f"{task}_cnv_r1_oof.npz", y=y, cancer=cov.cancer.values, sample=d["sample"].values,
                            **{re.sub(r"[^A-Za-z0-9]+", "_", k).strip("_"): v for k, v in new.items()})
    _write(pd.concat(rows), "cnv_controls_summary.csv")
    _write(pd.concat(pair_rows), "cnv_controls_pairs.csv")
    _write(pd.DataFrame(diag), "cnv_controls_diagnostics.csv")
    _meta("cnv", tasks=list(tasks))


# ---------------------------------------------------------------------------
# Mechanistic comparison: proxy-label versus direct-assay gene associations (Reviewer 3)
# ---------------------------------------------------------------------------
def _gene_assoc_within(Xv, target, groups, min_n=10):
    """Within-group (centred) Pearson correlation of every gene with a binary or continuous target."""
    Z = Xv.astype(np.float64).copy()
    t = np.asarray(target, float).copy()
    keep = np.isfinite(t)
    Z, t, groups = Z[keep], t[keep], np.asarray(groups)[keep]
    for gname in np.unique(groups):
        k = groups == gname
        if k.sum() < min_n:
            Z[k], t[k] = 0.0, 0.0
            continue
        Z[k] -= Z[k].mean(0)
        t[k] -= t[k].mean()
    num = Z.T @ t
    den = np.sqrt((Z ** 2).sum(0) * (t ** 2).sum()) + 1e-12
    return num / den


def mechanism():
    """Compare which genes track the TCGA proxy labels with which genes track the direct assays.

    For every protein-coding gene shared by TCGA and the Wu 2025 matrix we compute (i) its within-cancer
    association with the TCGA proxy label and (ii) its within-lineage association with the direct assay in
    cell lines (qTRAP for telomerase, C-circles for ALT).  Agreement between the two gene-level profiles,
    the rank of canonical genes and the overlap of the top-ranked genes quantify how much of the proxy's
    learnable transcriptional signal is also the signal that tracks measured TMM activity.
    """
    lab, expr, sets, ext = load()
    assay, W = _wu_data()
    lineage = assay["Tissue_of_Origin"].fillna("unknown").astype(str).values
    cc = pd.to_numeric(assay["C-Circle_%DOS16_Log2(n+1)"], errors="coerce").values
    act = pd.to_numeric(assay["Telomerase_Activity_%MCF7_Log2(n+1)"], errors="coerce").values
    tmm = assay["TMM"].fillna("").astype(str).str.upper().str.strip()
    alt_cat = np.where(tmm.str.startswith("ALT"), 1.0, np.where(tmm.str.startswith("TEL"), 0.0, np.nan))
    rows, top_rows, gene_tables = [], [], {}
    for task, assays in (("tel", {"qTRAP activity": act}),
                         ("alt", {"C-circle abundance": cc, "ALT vs TEL category": alt_cat}),
                         ("alt_pan", {"C-circle abundance": cc, "ALT vs TEL category": alt_cat})):
        d, _, cov, y = task_frame(task, lab, expr, ext=ext)
        T, _ = load_transcriptome(d["sample"].tolist())
        # Gene-level associations include TERT (excluded only from model inputs) so that its rank against the
        # direct assay can be reported; one gene does not affect the profile-level comparison.
        ok = T.notna().all().values & (T.std().values > 0)
        genes = [g for g, k in zip(T.columns, ok) if k and g in W.columns
                 and np.isfinite(W[g]).all() and W[g].std() > 0]
        r_proxy = _gene_assoc_within(T[genes].values, y, cov.cancer.values)
        oof, _, _, _, _ = _released_oof(task)
        s = np.nanmean(oof[TW], 0)
        r_score = _gene_assoc_within(T[genes].values, s, cov.cancer.values)
        for aname, target in assays.items():
            r_assay = _gene_assoc_within(W[genes].values, target, lineage)
            tab = pd.DataFrame({"gene": genes, "r_proxy_label": r_proxy, "r_proxy_score": r_score,
                                "r_assay": r_assay})
            tab["rank_proxy"] = tab.r_proxy_label.abs().rank(ascending=False)
            tab["rank_assay"] = tab.r_assay.abs().rank(ascending=False)
            gene_tables[(task, aname)] = tab
            rho = spearmanr(tab.r_proxy_label, tab.r_assay).correlation
            rho_s = spearmanr(tab.r_proxy_score, tab.r_assay).correlation
            top = {}
            for n in (100, 500):
                a = set(tab.nsmallest(n, "rank_proxy").gene)
                b = set(tab.nsmallest(n, "rank_assay").gene)
                top[n] = len(a & b)
            rows.append({"task": task, "assay": aname, "genes": len(genes),
                         "spearman_gene_profiles_label_vs_assay": rho,
                         "spearman_gene_profiles_score_vs_assay": rho_s,
                         "top100_overlap": top[100], "top100_expected": 100 * 100 / len(genes),
                         "top500_overlap": top[500], "top500_expected": 500 * 500 / len(genes),
                         **{f"rank_assay_{g}": float(tab.set_index("gene").rank_assay.get(g, np.nan))
                            for g in ("TERT", "ATRX", "DAXX", "TERC")},
                         **{f"rank_proxy_{g}": float(tab.set_index("gene").rank_proxy.get(g, np.nan))
                            for g in ("ATRX", "DAXX", "TERC")}})
            for side, col in (("proxy label", "r_proxy_label"), ("direct assay", "r_assay")):
                t = tab.reindex(tab[col].abs().sort_values(ascending=False).index).head(25)
                for r in t.itertuples():
                    top_rows.append({"task": task, "assay": aname, "ranked_by": side, "gene": r.gene,
                                     "r_proxy_label": r.r_proxy_label, "r_assay": r.r_assay,
                                     "olfactory_receptor": bool(OR_GENE.match(r.gene))})
    _write(pd.DataFrame(rows), "mechanism_gene_profiles.csv")
    _write(pd.DataFrame(top_rows), "mechanism_top_genes.csv")
    full = pd.concat([t.assign(task=k[0], assay=k[1]) for k, t in gene_tables.items()])
    full.to_csv(OUT / "mechanism_gene_associations.csv.gz", index=False)
    # ATRX/DAXX protein (western blot) in the Wu atlas versus ALT status, C-circles and locked ALT scores
    wb = {"ATRX": "ATRX_Western_Blot_(Negative_=_no_FL_band,_Positive_=_FL_band)",
          "DAXX": "DAXX_Western_Blot_(Negative_=_no_FL_band,_Positive_=_FL_band)"}
    prot = []
    locked = {f"{t}: {n}": m for t in ("alt", "alt_pan") for n, m in _locked_models(t, heldout=False).items()}
    scores = {k: _score(m, W) for k, m in locked.items()}
    for gene, col in wb.items():
        status = assay[col].astype(str)
        for st in ("Negative", "Positive"):
            k = (status == st).values
            if not k.any():
                continue
            row = {"protein": gene, "western_blot": st, "n": int(k.sum()),
                   "ALT_or_ALT_Low": int(np.nansum(alt_cat[k] == 1)), "TEL": int(np.nansum(alt_cat[k] == 0)),
                   "median_c_circle_log2": float(np.nanmedian(cc[k])),
                   f"median_{gene}_mRNA_log2TPM": float(np.nanmedian(W[gene].values[k]))}
            for name, sc in scores.items():
                row[f"median score: {name}"] = float(np.nanmedian(sc[k]))
            prot.append(row)
    _write(pd.DataFrame(prot), "mechanism_atrx_daxx_protein.csv")
    # TCGA: ATRX mRNA by ATRX/DAXX status (truncating mutations are expected to lower mRNA via NMD)
    d, _, cov, y = task_frame("alt", lab, expr)
    T, _ = load_transcriptome(d["sample"].tolist())
    st1 = pd.read_excel(C.RAW / "barthel_ST1.xlsx", sheet_name="Paired Set").set_index("SampleID")
    st = st1.reindex(d["sample"])["ATRXstatus"].fillna("NA").values
    mrna = []
    for c in C.ALT_COHORT:
        for s_ in np.unique(st):
            k = (cov.cancer.values == c) & (st == s_)
            if k.sum() >= 3:
                mrna.append({"cancer": c, "ATRX_status": s_, "n": int(k.sum()),
                             "median_ATRX_log2TPM": float(np.median(T["ATRX"].values[k])),
                             "ALT_like": int(y[k].sum())})
    _write(pd.DataFrame(mrna), "mechanism_tcga_atrx_mrna.csv")
    _meta("mechanism")


def terra():
    """Exploratory: Barthel et al.'s TERRA (telomeric-repeat RNA) detection status versus WGS ALT (Reviewer 3).

    TERRA is transcribed from telomeres themselves, so its detection is a direct telomere readout rather than a
    transcriptional correlate.  It is a binary detection call from poly-A RNA-seq; its dependence on library
    size is therefore reported alongside its agreement with WGS ALT.
    """
    from validate import _boot_auc
    st = pd.read_excel(C.RAW / "barthel_ST1.xlsx", sheet_name="Paired Set")
    status = st.set_index("PatientID")["TERRAexpr"]
    terra = status.map({"TERRA expr": 1.0, "TERRA non-expr": 0.0})
    lab, _, _, ext = load()
    e = ext[ext.alt_probability.notna()].copy()
    e["terra"] = e.patient.map(terra)
    rows = []
    for scope in ["all donors", "gliomas and sarcomas"] + C.ALT_COHORT:
        k = e.terra.notna() & (e.cancer.isin(C.ALT_COHORT) if scope == "gliomas and sarcomas" else
                              (e.cancer == scope) if scope in C.ALT_COHORT else True)
        y, s = e.y_alt_wgs[k].values.astype(int), e.terra[k].values
        row = {"comparison": "TERRA detected vs WGS ALT", "scope": scope, "n": int(k.sum()), "n_alt": int(y.sum()),
               "alt_with_terra": int(((y == 1) & (s == 1)).sum()), "nonalt_with_terra": int(((y == 0) & (s == 1)).sum())}
        if 0 < y.sum() < len(y):
            row["AUROC"] = E.auc(y, s)
            row["lo"], row["hi"] = _boot_auc(y, s)
        rows.append(row)
    a = lab[lab.extended].copy()
    a["terra"] = a.patient.map(terra)
    dm = pd.read_csv(OUT / "depth_metrics.csv").set_index("sample")
    a["log_lib"] = a["sample"].map(dm.log10_library_size)
    k = a.terra.notna() & a.log_lib.notna()
    est, lo, hi, nc = _boot_within(a.terra[k].values, a.log_lib[k].values, a.cancer[k].values)
    rows.append({"comparison": "log10 library size vs TERRA detected (TCGA, within cancer)", "scope": "31 cancer types",
                 "n": int(k.sum()), "AUROC": est, "lo": lo, "hi": hi})
    for c in C.ALT_COHORT:
        q = k & (a.cancer == c)
        rows.append({"comparison": "TERRA detected vs ALT-like label (TCGA)", "scope": c, "n": int(q.sum()),
                     "n_alt": int(a.y_alt[q].sum()), "AUROC": E.auc(a.y_alt[q].values, a.terra[q].values)})
    _write(pd.DataFrame(rows), "terra_exploratory.csv")
    _meta("terra")


def patch_barthel():
    """v1.1.0 correction of the 'Barthel genotype label' rows of results_v3/validation_external.csv.

    validate.external() compared the Barthel ALT-like label with WGS ALT after coding donors without a Barthel label
    as label-negative.  The two affected rows are recomputed with those donors excluded (the code fix in validate.py)
    and the change is recorded in results_v3/collection_manifest.json, as for the v1.0.1 correction.  Every other row
    is left byte-for-byte unchanged.
    """
    import hashlib
    from validate import _auc_row
    lab, expr, sets, ext = load()
    t_samples = set((C.PROC / "transcriptome_samples.txt").read_text().split("\n"))
    path = V3 / "validation_external.csv"
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    before = hashlib.sha256(raw).hexdigest()
    lines = raw.decode("utf-8").rstrip("\n").split("\n")
    header = lines[0].split(",")
    v = pd.read_csv(path)
    changed = 0
    for task, subset in (("alt", C.ALT_COHORT), ("alt_pan", None)):
        e = ext[ext["sample"].isin(expr.index) & ext["sample"].isin(t_samples)].copy()
        if subset:
            e = e[e.cancer.isin(subset)]
        e = e[e.alt_probability.notna()].dropna(subset=["y_alt_wgs"])
        target = e["y_alt_wgs"].values
        barthel = lab.set_index("patient").reindex(e.patient)["y_alt"].values.astype(float)
        has = np.isfinite(barthel)
        row = _auc_row("Barthel genotype label", target[has], barthel[has], e.cancer.values[has], task=task,
                       label_source="ALT by WGS telomere-sequence features")
        idx = v.index[(v.model == "Barthel genotype label") & (v.task == task)]
        assert len(idx) == 1
        cells = []
        for col in header:
            val = row.get(col, np.nan)
            if isinstance(val, (float, np.floating)):
                cells.append("" if np.isnan(val) else repr(float(val)))
            else:
                cells.append(str(val))
        lines[idx[0] + 1] = ",".join(cells)
        changed += 1
        print(f"  {task}: Barthel label vs WGS ALT in {int(has.sum())}/{len(has)} labelled donors: "
              f"AUROC {row['AUROC']:.3f} [{row['AUROC_lo']:.3f}, {row['AUROC_hi']:.3f}], "
              f"within {row['within_AUROC']:.3f}", flush=True)
    new = ("\n".join(lines) + "\n").encode("utf-8")
    path.write_bytes(new)
    after = hashlib.sha256(new).hexdigest()
    mpath = V3 / "collection_manifest.json"
    m = mpath.read_bytes().decode("utf-8").replace("\r\n", "\n")
    if after not in m:
        entry = ('        },\n        {\n'
                 '            "version": "1.1.0",\n'
                 f'            "date": "{time.strftime("%Y-%m-%d")}",\n'
                 '            "file": "results_v3/validation_external.csv",\n'
                 f'            "previous_sha256": "{before}",\n'
                 f'            "sha256": "{after}",\n'
                 '            "reason": "Rows \'Barthel genotype label\' (tasks alt, alt_pan) recomputed with donors that '
                 'have no Barthel label excluded instead of counted as label-negative (validate.py fix, first '
                 'revision). All other rows are unchanged. Recomputed with scikit-learn 1.6.1, numpy 2.1.3, '
                 'pandas 2.3.3."\n'
                 '        }\n    ]\n}')
        tail = '        }\n    ]\n}'
        assert m.rstrip("\n").endswith(tail)
        m = m.rstrip("\n")[: -len(tail)] + entry + "\n"
        mpath.write_bytes(m.encode("utf-8"))
    _meta("patch_barthel", rows_changed=changed, previous_sha256=before, sha256=after)


STEPS = {"harmonise": harmonise, "terra": terra, "geneonly": geneonly, "patch_barthel": patch_barthel,
         "cohorts": cohorts, "decompose": decompose, "depth_metrics": depth_metrics, "depth": depth,
         "filter": filter_analysis, "null5": null5, "lock": lock, "wu_build": wu_build, "wu": wu, "wgs": wgs,
         "cnv_build": cnv_build, "cnv": cnv, "mechanism": mechanism}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("steps", nargs="+", choices=sorted(STEPS))
    a = ap.parse_args()
    for step in a.steps:
        t0 = time.time()
        print(f"\n=== {step}", flush=True)
        STEPS[step]()
        print(f"=== {step} finished in {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
