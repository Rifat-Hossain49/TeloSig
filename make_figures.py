"""Stage 4: paper figures (PDF + PNG) and LaTeX tables from results/.

Palette: reference categorical slots 1-3 (validated all-pairs in light mode; see the dataviz reference
palette) + muted gray for references and published methods. Print figures, so series are labelled directly
and every figure has a legend or direct labels.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config as C  # noqa: E402

BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
GRAY, INK, INK2, GRID, AXIS = "#898781", "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans", "Arial"], "font.size": 8,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.linewidth": 0.8, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.5, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "figure.dpi": 150, "savefig.dpi": 600, "savefig.bbox": "tight",
    "pdf.fonttype": 42, "ps.fonttype": 42,                 # embed TrueType, not Type 3, fonts in vector output
})
SIG = f"LR (signature, K={C.SIG_K})"
TW = "LR (whole transcriptome)"
TITLE = {"alt": "ALT, gliomas + sarcomas", "alt_noATRX": "ALT without ATRX/DAXX", "alt_pan": "ALT, pan-cancer",
         "alt_pheno": "ALT by WGS phenotype", "tel": "TERT expression proxy (TERT excluded)",
         "tl": "Telomere length ratio"}
# Display names for figures and tables. Result files keep the original model keys; "GBM (panel)" is
# histogram gradient boosting, shown as HGB so it cannot be confused with glioblastoma (GBM).
DISPLAY = {"GBM (panel)": "HGB (panel)", "Locked telomerase signature": "Locked TERT-proxy signature",
           "Locked alt signature": "Locked ALT signature (gliomas + sarcomas)",
           "Locked alt_pan signature": "Locked ALT signature (pan-cancer)"}


def disp(model):
    return DISPLAY.get(model, model)


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(C.FIGURES / f"{name}.{ext}")
    plt.close(fig)


def summary(task):
    p = C.RESULTS / f"{task}_summary.csv"
    return pd.read_csv(p).set_index("model") if p.exists() else None


def csv(name):
    p = C.RESULTS / name
    if not p.exists() or p.stat().st_size < 5:      # e.g. no enriched terms -> empty file
        return None
    return pd.read_csv(p)


# Outputs of the first-revision analyses (revision_r1.py).  Figures fall back to the released v3 content
# when these files are absent.
R1 = Path(__import__("os").environ.get("TMM_RESULTS_R1", Path(__file__).resolve().parent / "results_r1"))


def csv_r1(name):
    p = R1 / name
    if not p.exists() or p.stat().st_size < 5:
        return None
    return pd.read_csv(p)


def dot_ci(ax, rows, key="within_AUROC", chance=0.5):
    """rows: list of (label, series-with key/key_lo/key_hi, color). Top row first."""
    y = np.arange(len(rows))[::-1]
    for yi, (lab, r, c) in zip(y, rows):
        ax.plot([r[f"{key}_lo"], r[f"{key}_hi"]], [yi, yi], color=c, lw=2, solid_capstyle="round")
        ax.plot(r[key], yi, "o", ms=6, color=c, mec="white", mew=1.5)
        ax.annotate(f"{r[key]:.3f}", (r[f"{key}_hi"], yi), xytext=(6, 0), textcoords="offset points",
                    va="center", fontsize=7, color=INK2)
    ax.set_yticks(y, [r[0] for r in rows])
    ax.axvline(chance, color=AXIS, lw=1)
    lo = min(r[1][f"{key}_lo"] for r in rows)
    hi = max(r[1][f"{key}_hi"] for r in rows)
    ax.set_xlim(min(chance, lo) - 0.05, hi + 0.07)      # keep the chance line clear of the axis spine
    ax.grid(axis="y", visible=False)


# ---------------------------------------------------------------------------
# Main figures
# ---------------------------------------------------------------------------
def fig_study_design():
    """Study design: internal benchmark, models fixed before validation, validation tiers."""
    from matplotlib.patches import Ellipse
    W, H = 7.2, 4.3
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    LIGHT, DARK, PALE = "#eaf2fb", "#1f3b63", "#f1f0ec"

    def box(x, y, w, h, title, body, edge=BLUE, face=LIGHT, title_color=INK, body_color=INK2, num=None):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.004,rounding_size=0.012",
                                    facecolor=face, edgecolor=edge, linewidth=1.1))
        top = (x + w / 2, y + h)                         # text offsets in points keep spacing font-relative
        ax.annotate(title, top, xytext=(0, -7), textcoords="offset points", ha="center", va="top",
                    fontsize=8.2, weight="bold", color=title_color)
        ax.annotate(body, top, xytext=(0, -21), textcoords="offset points", ha="center", va="top",
                    fontsize=6.6, color=body_color, linespacing=1.35)
        if num is not None:
            r = 0.016
            ax.add_patch(Ellipse((x + 0.006, y + h - 0.004), 2 * r, 2 * r * W / H, color=DARK, zorder=5))
            ax.text(x + 0.006, y + h - 0.004, str(num), ha="center", va="center", fontsize=6.3,
                    color="white", weight="bold", zorder=6)

    def arrow(x1, y1, x2, y2):
        ax.add_patch(FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>", mutation_scale=9,
                                     color=DARK, linewidth=1.0, shrinkA=0, shrinkB=0))

    ax.text(0.015, 0.985, "Internal benchmark", fontsize=7.2, color=INK2, weight="bold", va="top")
    top_y, top_h, w, step = 0.71, 0.21, 0.215, 0.245
    stages = [("TCGA data", "RNA-seq + ALT /\nTERT proxy labels"),
              ("Preprocessing", "TERT excluded\nfrom predictors\nParameters learned\nfrom training folds"),
              ("Nested benchmark", "Repeated nested\ncross-validation\nEvaluate within\neach cancer type"),
              ("Confounding checks", "Molecular subtype\nCopy number +\nchromosome regions\nSequencing depth")]
    xs = [0.02 + i * step for i in range(4)]
    for i, (x, (title, body)) in enumerate(zip(xs, stages)):
        box(x, top_y, w, top_h, title, body, num=i + 1)
    for x in xs[:-1]:
        arrow(x + w + 0.003, top_y + top_h / 2, x + step - 0.003, top_y + top_h / 2)

    fx, fw, fy, fh = 0.28, 0.44, 0.43, 0.15
    ax.plot([xs[3] + w / 2, xs[3] + w / 2, 0.5], [top_y, top_y - 0.04, top_y - 0.04], color=DARK, lw=1.0)
    arrow(0.5, top_y - 0.04, 0.5, fy + fh)
    box(fx, fy, fw, fh, "Models fixed before validation",
        "Scaling, coefficients and decision threshold\nare taken from training and kept unchanged",
        edge=DARK, face=DARK, title_color="white", body_color="white")

    vy, vh, vw = 0.175, 0.175, 0.29
    vx = [0.03, 0.355, 0.68]
    branch_y = fy - 0.04
    ax.plot([0.5, 0.5], [fy, branch_y], color=DARK, lw=1.0)
    ax.plot([vx[0] + vw / 2, vx[2] + vw / 2], [branch_y, branch_y], color=DARK, lw=1.0)
    for x in vx:
        arrow(x + vw / 2, branch_y, x + vw / 2, vy + vh)
    validation = [("Genomic validation", "ALT evidence from WGS\nTERT DNA alterations", ORANGE),
                  ("Direct assays", "qTRAP telomerase activity\nC-circle assay", AQUA),
                  ("RNA quantification check", "Same tumours, TCGA vs PCAWG\nTests technical reproducibility", BLUE)]
    for x, (title, body, edge) in zip(vx, validation):
        box(x, vy, vw, vh, title, body, edge=edge, face="white")

    sx, sw, sy, sh = 0.355, 0.29, 0.005, 0.135
    arrow(vx[1] + vw / 2, vy, vx[1] + vw / 2, sy + sh)
    box(sx, sy, sw, sh, "Secondary analyses", "Clinical outcomes\nTelomere length from sequencing",
        edge=AXIS, face=PALE)
    save(fig, "fig1_study_design")


def fig_feature_sets():
    """Which gene set carries the signal? References and published methods vs curated panel, compact
    signature and the whole transcriptome (within-cancer AUROC, 95% CI)."""
    tasks = [t for t in ("alt", "tel") if summary(t) is not None]
    if not tasks:
        return
    fig, axes = plt.subplots(1, len(tasks), figsize=(4.4 * len(tasks), 3.2), squeeze=False)
    for ax, t in zip(axes[0], tasks):
        s = summary(t)
        rows = []
        for m, lab in [("Cancer + glioma subtype only", "Cancer type + glioma subtype"),
                       ("Barthel 2017 score (published)", "Barthel 2017 score (43 genes)"),
                       ("LR (EXTEND gene set, TERT removed)", "EXTEND gene set, TERT removed")]:
            if m in s.index:
                rows.append((lab, s.loc[m], GRAY))
        # The fixed-hyperparameter MLP is a development comparator; when the nested-tuned MLP exists, the
        # "best model" row uses it so that the figure matches Table 1 (revision: Reviewer 1, minor 1).
        panel = [m for m in s.index if m.endswith("(panel)")
                 and not (m == "MLP (panel)" and "MLP tuned (panel)" in s.index)]
        rows.append(("Telomere panel, LR (63 genes)", s.loc["LR (panel)"], BLUE))
        best = s.loc[panel, "within_AUROC"].idxmax()
        if best != "LR (panel)":
            name = "nested-tuned MLP" if best == "MLP tuned (panel)" else disp(best).split(' (')[0]
            rows.append((f"Telomere panel, best model: {name}", s.loc[best], BLUE))
        if SIG in s.index:
            rows.append((f"Compact signature ({C.SIG_K} genes)", s.loc[SIG], ORANGE))
        if TW in s.index:
            rows.append(("Whole transcriptome (all protein-coding)", s.loc[TW], BLUE))
        dot_ci(ax, rows)
        ax.set_xlabel("Within-cancer AUROC (95% CI)")
        ax.set_title(TITLE[t], fontsize=8.5, color=INK, loc="left")
    fig.tight_layout()
    save(fig, "fig2_feature_sets")


def fig_signature_curve():
    tasks = [t for t in ("alt", "tel") if (C.RESULTS / f"{t}_signature_curve_ci.csv").exists()]
    if not tasks:
        return
    fig, axes = plt.subplots(1, len(tasks), figsize=(3.6 * len(tasks), 2.8), squeeze=False)
    for ax, t in zip(axes[0], tasks):
        cu = csv(f"{t}_signature_curve_ci.csv")
        s = summary(t)
        for mth, color, lab in [("l1", ORANGE, "L1 selection"), ("univariate", BLUE, "Univariate selection")]:
            c = cu[cu.method == mth].sort_values("k")
            ax.fill_between(c.k, c.within_AUROC_lo, c.within_AUROC_hi, color=color, alpha=0.15, lw=0)
            ax.plot(c.k, c.within_AUROC, "o-", color=color, lw=2, ms=5, mec="white", mew=1, label=lab)
        for m, lab in [("LR (panel)", "Telomere panel (63)"), (TW, "Whole transcriptome")]:
            if s is not None and m in s.index:
                v = s.loc[m, "within_AUROC"]
                ax.axhline(v, color=INK2 if m == TW else GRAY, lw=1)
                ax.annotate(f"{lab} {v:.3f}", (cu.k.min(), v), xytext=(0, 3), textcoords="offset points",
                            ha="left", va="bottom", fontsize=6.5, color=INK2)
        ax.set_xscale("log")
        ax.set_xticks(sorted(cu.k.unique()), [str(k) for k in sorted(cu.k.unique())])
        ax.minorticks_off()
        ax.set_xlabel("Genes in signature (selected inside each training fold)")
        ax.set_ylabel("Within-cancer AUROC")
        ax.set_title(TITLE[t], fontsize=8.5, color=INK, loc="left")
        ax.legend(loc="lower right", fontsize=7)
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "fig3_signature_size")


def fig_subtype_control():
    ws = csv("alt_within_subtype.csv")
    if ws is None or ws.empty:
        return
    models = [("Cancer + glioma subtype only", GRAY), ("LR (panel)", BLUE), (SIG, ORANGE), (TW, AQUA)]
    models = [(m, c) for m, c in models if m in set(ws.model)]
    subs = ws.drop_duplicates("subtype")
    fig, ax = plt.subplots(figsize=(4.2, 2.8))
    width = 0.8 / len(models)
    for i, (m, color) in enumerate(models):
        v = ws[ws.model == m].set_index("subtype").reindex(subs.subtype)["AUROC"].values
        x = np.arange(len(subs)) + (i - (len(models) - 1) / 2) * width
        ax.bar(x, v - 0.5, width * 0.92, bottom=0.5, color=color, label=m)
    ax.axhline(0.5, color=AXIS, lw=1)
    ax.set_xticks(np.arange(len(subs)),
                  [f"{s.replace('GBM_LGG.', '')}\n(n={n}, ALT={p})" for s, n, p in zip(subs.subtype, subs.n, subs.n_pos)])
    ax.set_ylabel("AUROC within subtype")
    ax.set_ylim(0.3, 1.0)
    ax.set_title("ALT detection inside single molecular subtypes", fontsize=8.5, color=INK, loc="left")
    ax.legend(fontsize=6.5, loc="upper left", ncol=2)
    ax.grid(axis="x", visible=False)
    save(fig, "fig4_subtype_control")


def fig_validation():
    """External labels (held-out PCAWG donors) and agreement across two RNA-seq quantification pipelines."""
    ext, plat = csv("validation_external.csv"), csv("validation_platform_scores.csv")
    panels = (1 if ext is not None else 0) + (2 if plat is not None else 0)
    if not panels:
        return
    fig, axes = plt.subplots(1, panels, figsize=(3.6 * panels, 3.4), squeeze=False,
                             gridspec_kw={"width_ratios": [1.35] + [1] * (panels - 1)})
    axes = list(axes[0])
    if ext is not None:
        ax = axes.pop(0)
        e = ext[ext.task == "alt"]
        if "scope" in e:
            e = e[e.scope.fillna("all") == "all"]
        colors = {"Cancer type only": GRAY, "Barthel genotype label": GRAY, "LR (panel)": BLUE, "GBM (panel)": BLUE}
        names = {"Signature (K=60, locked)": "Locked ALT signature, all donors",
                 "Barthel genotype label": "Barthel genotype label (training label)"}
        rows = [(names.get(r.model, disp(r.model)), r.rename({"AUROC": "k", "AUROC_lo": "k_lo", "AUROC_hi": "k_hi"}),
                 ORANGE if r.model.startswith("Signature") else colors.get(r.model, BLUE)) for _, r in e.iterrows()]
        by_cancer = csv_r1("wgs_alt_by_cancer.csv")
        if by_cancer is not None:
            # Revision (Reviewer 1, major 4): the locked signature within each cancer type, with 95% CIs.
            q = by_cancer[(by_cancer.task == "alt") & (by_cancer.model == "Compact 60-gene signature")
                          & by_cancer.scope.isin(C.ALT_COHORT) & by_cancer.AUROC.notna()]
            for _, r in q.iterrows():
                rows.append((f"  Locked signature, {r.scope} (n={int(r.n)}, ALT={int(r.n_alt)})",
                             pd.Series({"k": r.AUROC, "k_lo": r.lo, "k_hi": r.hi}), ORANGE))
        dot_ci(ax, rows, key="k")
        ax.set_xlabel("AUROC vs WGS telomere-sequence ALT (95% CI)")
        n, npos = int(e.n.iloc[0]), int(e.n_pos.iloc[0])
        ax.set_title(f"Held-out PCAWG donors, gliomas + sarcomas\nn={n}, ALT={npos}", fontsize=8, color=INK, loc="left")
    if plat is not None:
        for t, ax in zip(["alt", "tel"], axes):
            p = plat[plat.task == t]
            if p.empty:
                continue
            rho = p.score_toil.corr(p.score_pcawg, method="spearman")
            for lab, color, name in [(0, GRAY, "label negative"), (1, ORANGE if t == "alt" else BLUE, "label positive")]:
                k = p.label == lab
                ax.scatter(p.score_toil[k], p.score_pcawg[k], s=9, color=color, alpha=0.7, lw=0, label=name)
            ax.set_xlabel("Signature score, TCGA pipeline (RSEM TPM)")
            ax.set_ylabel("Signature score, PCAWG pipeline (FPKM-UQ)")
            ax.set_title(f"{TITLE[t]}\nsame tumors, n={len(p)}, Spearman ρ={rho:.2f}", fontsize=8, color=INK, loc="left")
            ax.legend(fontsize=6.5, loc="upper left")
    fig.tight_layout()
    save(fig, "fig5_validation")


def fig_cell_lines():
    legacy = csv("validation_celllines.csv")
    wu = csv("validation_wu2025_celllines.csv")
    wu_r1 = csv_r1("wu2025_locked_models.csv")
    groups = []
    if wu_r1 is not None and not wu_r1.empty:
        # Revision: all three locked TERT-proxy models (compact signature, curated panel, whole transcriptome)
        q = wu_r1[(wu_r1.task == "tel") & (wu_r1.metric == "Spearman")].copy()
        names = {"Compact 60-gene signature": "Locked TERT-proxy signature (60 genes)",
                 "Curated-panel LR": "Locked TERT-proxy LR, curated panel",
                 "Whole-transcriptome LR": "Locked TERT-proxy LR, whole transcriptome"}
        q["model"] = q.model.map(lambda m: names.get(m, m))
        q = q.rename(columns={"estimate": "spearman"})
        groups.append(("Wu 2025 qTRAP", q[["model", "n", "spearman", "lo", "hi"]], BLUE))
    elif wu is not None and not wu.empty:
        q = wu[(wu.task == "tel") & (wu.metric == "Spearman") & (wu.scope == "all")].copy()
        if not q.empty:
            q = q.rename(columns={"estimate": "spearman"})
            groups.append(("Wu 2025 qTRAP", q[["model", "n", "spearman", "lo", "hi"]], BLUE))
    if legacy is not None and not legacy.empty:
        for panel, q in legacy.groupby("panel"):
            groups.append((str(panel), q[["model", "n", "spearman", "lo", "hi"]], ORANGE))
    if not groups:
        return
    heights = [max(1.3, 0.34 * len(q) + 0.7) for _, q, _ in groups]
    fig, axes = plt.subplots(len(groups), 1, figsize=(5.2, sum(heights)),
                             gridspec_kw={"height_ratios": heights}, squeeze=False)
    for ax, (label, sub, color) in zip(axes[:, 0], groups):
        sub = sub.sort_values("spearman").reset_index(drop=True)
        pos = np.arange(len(sub))
        ax.errorbar(sub.spearman, pos, xerr=[sub.spearman - sub.lo, sub.hi - sub.spearman],
                    fmt="o", ms=4.5, color=color, ecolor=INK2, elinewidth=0.8, capsize=1.8)
        ax.axvline(0, color=AXIS, lw=1)
        ax.set_yticks(pos, [disp(m) for m in sub.model])
        ax.set_xlim(-1, 1)
        ax.set_title(f"{label} (up to n={int(sub['n'].max())})", fontsize=8, color=INK, loc="left")
        ax.grid(axis="y", visible=False)
    axes[-1, 0].set_xlabel("Spearman rho (95% CI)")
    fig.suptitle("Independent enzymatic telomerase-activity validation", fontsize=8.5,
                 color=INK, x=0.02, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    save(fig, "fig6_cell_lines")


def fig_survival():
    """Forest plot of the primary survival models; estimates are listed in a separate aligned column."""
    s = csv("validation_survival.csv")
    if s is None or s.empty:
        return
    s = s[s.adjustment != "unadjusted"].copy()
    if "analysis_role" in s:
        s = s[s.analysis_role == "primary"]
    s["label"] = s.task.map({"alt": "ALT score", "tel": "TERT proxy score"}) + " | " + s.group + " | " + \
        s.endpoint + " | " + s.adjustment
    ys, y, prev = [], 0.0, None
    for _, r in s.iterrows():
        key = (r.task, r.group)
        if prev is not None and key != prev:
            y += 0.7                                     # visual gap between cancer-type groups
        ys.append(y)
        y += 1.0
        prev = key
    ys = -np.array(ys)
    fig, ax = plt.subplots(figsize=(7.0, 0.3 * len(s) + 1.3))
    fig.subplots_adjust(left=0.36, right=0.70)
    for yi, (_, r) in zip(ys, s.iterrows()):
        q = r.get("p_fdr", r.p)
        c = ORANGE if q < 0.05 else BLUE
        ax.plot([r.HR_lo, r.HR_hi], [yi, yi], color=c, lw=1.6, solid_capstyle="round")
        ax.plot(r.HR_per_SD, yi, "s", ms=5, color=c, mec="white", mew=0.8)
        ax.text(1.04, yi, f"HR {r.HR_per_SD:.2f}   FDR {q:.3f}   {int(r.events):,} events",
                transform=ax.get_yaxis_transform(), va="center", fontsize=6.5, color=INK2)
    ax.text(1.04, ys.max() + 0.75, "Estimate", transform=ax.get_yaxis_transform(), va="center", fontsize=7,
            color=INK, weight="bold")
    ax.axvline(1, color=AXIS, lw=1)
    ax.set_xscale("log")
    ticks = [t for t in (0.25, 0.5, 0.75, 1, 1.5, 2, 3) if s.HR_lo.min() * 0.9 <= t <= s.HR_hi.max() * 1.1]
    ax.set_xticks(ticks, [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_yticks(ys, s.label, fontsize=6.5)
    ax.set_ylim(ys.min() - 0.8, ys.max() + 1.2)
    ax.set_xlabel("Hazard ratio per SD of cross-validated score (95% CI)")
    ax.set_title("Association with clinical outcome within cancer types", fontsize=8.5, color=INK, loc="left")
    ax.grid(axis="y", visible=False)
    save(fig, "fig7_survival")


# ---------------------------------------------------------------------------
# Supplementary figures
# ---------------------------------------------------------------------------
def figS_all_models():
    tasks = [t for t in TITLE if summary(t) is not None]
    if not tasks:
        return
    fig, axes = plt.subplots(2, (len(tasks) + 1) // 2, figsize=(4.2 * ((len(tasks) + 1) // 2), 6.2), squeeze=False)
    for ax, t in zip(axes.ravel(), tasks):
        s = summary(t).drop(index="Cancer type only", errors="ignore")
        clf = "within_AUROC" in s.columns
        key = "within_AUROC" if clf else "within_Spearman"
        s = s.sort_values(key, ascending=False)
        rows = [(disp(m), r, ORANGE if m == SIG else (GRAY if ("only" in m or "published" in m) else BLUE))
                for m, r in s.iterrows()]
        dot_ci(ax, rows, key=key, chance=0.5 if clf else 0.0)
        ax.set_xlabel("Within-cancer AUROC" if clf else "Within-cancer Spearman ρ")
        ax.set_title(TITLE[t], fontsize=8, color=INK, loc="left")
    for ax in axes.ravel()[len(tasks):]:
        ax.axis("off")
    fig.tight_layout()
    save(fig, "figS1_all_models")


def figS_per_cancer():
    s = summary("tel")
    if s is None:
        return
    cols = [c for c in s.columns if c.startswith("AUROC[")]
    models = [(m, c) for m, c in [("LR (panel)", BLUE), (SIG, ORANGE), (TW, AQUA)] if m in s.index]
    order = np.argsort(s.loc[models[-1][0], cols].values)
    fig, ax = plt.subplots(figsize=(3.8, 0.22 * len(cols) + 1.0))
    for (m, color), dy in zip(models, np.linspace(-0.2, 0.2, len(models))):
        ax.plot(s.loc[m, cols].values[order], np.arange(len(cols)) + dy, "o", ms=4.5, color=color, mec="white", mew=0.8, label=m)
    ax.axvline(0.5, color=AXIS, lw=1)
    ax.set_yticks(np.arange(len(cols)), np.array([c[6:-1] for c in cols])[order])
    ax.set_xlabel("Within-cancer AUROC")
    ax.set_title(TITLE["tel"] + ", per cancer type", fontsize=8, color=INK, loc="left")
    ax.legend(loc="lower right", fontsize=6.5)
    ax.grid(axis="y", visible=False)
    save(fig, "figS2_per_cancer_tel")


def figS_random_null():
    tasks = [t for t in ("alt", "tel") if (C.RESULTS / f"{t}_random_null.csv").exists()]
    if not tasks:
        return
    five = csv_r1("random_null_five_repeats.csv")
    rows_spec = [("first", "First outer-fold repeat (fixed penalty)")]
    if five is not None and all((five.task == t).any() for t in tasks):
        rows_spec.append(("five", "Predictions averaged over five repeats"))   # revision: Reviewer 2, comment 2
    fig, axes = plt.subplots(len(rows_spec), len(tasks), figsize=(3.3 * len(tasks), 2.4 * len(rows_spec)),
                             squeeze=False)
    for row, (kind, label) in zip(axes, rows_spec):
        for ax, t in zip(row, tasks):
            if kind == "first":
                r = csv(f"{t}_random_null.csv")
                panel, rand = r.within_AUROC.iloc[0], r.within_AUROC.iloc[1:]
            else:
                q = five[five.task == t]
                panel, rand = q.within_AUROC_five_repeats.iloc[0], q.within_AUROC_five_repeats.iloc[1:]
            k = int((rand >= panel).sum())
            p = (1 + k) / (1 + len(rand))
            from scipy.stats import beta
            lo, hi = beta.ppf(0.025, k + 1, len(rand) - k + 1), beta.ppf(0.975, k + 1, len(rand) - k + 1)
            ax.hist(rand, bins=20, color="#5594de", edgecolor="white", linewidth=1)      # opaque (EPS-safe)
            ax.axvline(panel, color=ORANGE, lw=2)
            ax.text(0.02, 0.98, f"curated panel {panel:.3f}\n{k} of {len(rand)} random sets $\\geq$ panel\n"
                    f"p={p:.3f} (95% MC CI {lo:.3f}-{hi:.3f})", transform=ax.transAxes, va="top", ha="left",
                    fontsize=6.0, color=INK, bbox=dict(facecolor="white", edgecolor="none", pad=1.5), zorder=4)
            ax.set_xlabel("Within-cancer AUROC")
            ax.set_ylabel("Random gene sets")
            ax.set_title(f"{TITLE[t]}\n{label}", fontsize=7.5, color=INK, loc="left")
            ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, "figS3_random_gene_sets")


def figS_stability(top=30):
    tasks = [t for t in ("alt", "tel") if (C.RESULTS / f"{t}_signature_genes.csv").exists()]
    if not tasks:
        return
    fig, axes = plt.subplots(1, len(tasks), figsize=(3.8 * len(tasks), 0.17 * top + 1.4), squeeze=False)
    for ax, t in zip(axes[0], tasks):
        g = csv(f"{t}_signature_genes.csv").head(top).iloc[::-1]
        colors = [ORANGE if p else BLUE for p in g.in_telomere_panel]
        key = "subsample_selection_frequency" if "subsample_selection_frequency" in g else "selection_frequency"
        ax.barh(np.arange(len(g)), g[key], color=colors, height=0.72)
        ax.axvline(C.SIG_STABLE, color=AXIS, lw=1)
        ax.set_yticks(np.arange(len(g)), g.gene, fontsize=6.5)
        ax.set_xlim(0, 1.05)
        ax.set_xlabel("Selection frequency in dedicated stratified subsamples")
        info = json.load(open(C.RESULTS / f"{t}_signature.json"))
        ax.set_title(f"{TITLE[t]}\nmean Jaccard index between outer folds: "
                     f"{info['mean_jaccard_between_folds']:.2f}", fontsize=7.5, color=INK, loc="left")
        ax.grid(axis="y", visible=False)
    fig.text(0.01, 0.0, f"Orange bars: genes in the curated telomere-maintenance panel. Vertical line: "
             f"{C.SIG_STABLE:.0%} selection-frequency threshold.", fontsize=6.5, color=INK2, ha="left", va="bottom")
    fig.tight_layout(rect=[0, 0.03, 1, 1])
    save(fig, "figS4_signature_stability")


def fig_karyotype_controls():
    tasks = [t for t in ("alt", "tel") if (C.RESULTS / f"{t}_confounding_summary.csv").exists()]
    if not tasks:
        return
    extra = csv_r1("cnv_controls_summary.csv")
    tall = extra is not None
    fig, axes = plt.subplots(1, len(tasks), figsize=(4.9 * len(tasks), 4.9 if tall else 3.5), squeeze=False)
    for ax, task in zip(axes[0], tasks):
        s = pd.read_csv(C.RESULTS / f"{task}_confounding_summary.csv").set_index("model")
        # Display labels state exactly what each exclusion removed (revision: Reviewer 2, comment 3).
        label = {"CNV only, label loci excluded": "CNV only, ATRX/DAXX/TERT columns removed"
                 if task == "alt" else "CNV only, TERT column removed",
                 "Expression + CNV": "Expression + gene-level CNV"}
        order = ["Cancer type only", "Cancer + molecular subtype only", "CNV only",
                 "CNV only, label loci excluded"]
        new = {}
        if tall:
            e = extra[extra.task == task].set_index("model")
            for m in e.index:
                if m.startswith("CNV only, ") and "gene columns" not in m and m not in s.index:
                    new[m] = e.loc[m]
                elif m in ("CNV arm means only", "Expression + CNV arm means"):
                    new[m] = e.loc[m]
            order += [m for m in new if m.startswith("CNV only, ")] + (["CNV arm means only"] if "CNV arm means only" in new else [])
        order += ["Expression only"] + [m for m in s.index if m.startswith("Expression excluding")]
        order += ["Expression residualized for CNV", "Expression + CNV"]
        if "Expression + CNV arm means" in new:
            order += ["Expression + CNV arm means"]
        rows = []
        for m in order:
            r = s.loc[m] if m in s.index else new.get(m)
            if r is None:
                continue
            color = (GRAY if m.startswith("Cancer") else BLUE if m.startswith("CNV") else
                     AQUA if m.startswith("Expression +") else ORANGE)
            text = label.get(m, m).replace("label-locus cytobands", "cytobands").replace("label-locus cytoband", "cytoband")
            text = text.replace("label-locus arms", "arms").replace("label-locus arm", "arm").replace(" excluded", " removed")
            rows.append((text, r, color))
        dot_ci(ax, rows)
        ax.set_xlabel("Within-cancer AUROC (95% CI)")
        ax.set_title(TITLE[task], fontsize=8.5, color=INK, loc="left")
    fig.tight_layout()
    save(fig, "fig8_karyotype_controls")


def figS_enrichment(top=10):
    e = csv("validation_enrichment.csv")
    if e is None or e.empty:
        return
    tasks = [t for t in ("alt", "tel") if (e.task == t).any()]
    fig, axes = plt.subplots(1, len(tasks), figsize=(4.4 * len(tasks), 0.3 * top + 1.2), squeeze=False)
    for ax, t in zip(axes[0], tasks):
        d = e[e.task == t].nsmallest(top, "p_adj").iloc[::-1]
        ax.barh(np.arange(len(d)), -np.log10(d.p_adj), color=BLUE, height=0.7)
        ax.set_yticks(np.arange(len(d)), [f"{x[:48]} ({s})" for x, s in zip(d.term, d.source)], fontsize=6.5)
        ax.set_xlabel("−log10 adjusted p (g:Profiler, g:SCS)")
        ax.set_title(TITLE[t], fontsize=8, color=INK, loc="left")
        ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, "figS5_enrichment")


def figS_wu2025_alt():
    r1 = csv_r1("wu2025_locked_models.csv")
    if r1 is not None and not r1.empty:
        # Revision: compact signature, curated-panel LR and whole-transcriptome LR for both ALT training cohorts
        r = r1[r1.task.isin(["alt", "alt_pan"])].copy()
        if "scope" in r:                                   # lineage-scoped rows are tabulated, not plotted
            r = r[~r.scope.fillna("all").astype(str).str.startswith("lineage")]
        cohort = {"alt": "gliomas + sarcomas", "alt_pan": "pan-cancer"}
        short = {"Compact 60-gene signature": "signature (60 genes)", "Curated-panel LR": "LR, curated panel",
                 "Whole-transcriptome LR": "LR, whole transcriptome"}
        r["model"] = [f"ALT {cohort[t]}: {short.get(m, m)}" for t, m in zip(r.task, r.model)]
    else:
        r = csv("validation_wu2025_celllines.csv")
        if r is None or r.empty:
            return
        r = r[(r.task == "alt") & (r.scope == "all")]
    panels = [("AUROC", "Unambiguous ALT/ALT-Low versus TEL", 0, 1),
              ("Spearman", "Correlation with C-circle abundance", -1, 1)]
    fig, axes = plt.subplots(1, 2, figsize=(8.6, 0.32 * max(2, len(r) // 2) + 1.4))
    for ax, (metric, title, xmin, xmax) in zip(axes, panels):
        q = r[r.metric == metric].sort_values("estimate").reset_index(drop=True)
        y = np.arange(len(q))
        ax.errorbar(q.estimate, y, xerr=[q.estimate - q.lo, q.hi - q.estimate], fmt="o", ms=5,
                    color=ORANGE, ecolor=INK2, elinewidth=0.8, capsize=2)
        ax.axvline(0.5 if metric == "AUROC" else 0, color=AXIS, lw=1)
        ax.set_xlim(xmin, xmax)
        ax.set_yticks(y, [disp(m) for m in q.model])
        ax.set_xlabel(f"{metric} (95% CI)")
        ax.set_title(title, fontsize=8, color=INK, loc="left")
        ax.grid(axis="y", visible=False)
    fig.suptitle("Locked ALT models in the Wu 2025 direct-assay atlas", fontsize=8.5,
                 color=INK, x=0.02, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    save(fig, "figS6_wu2025_alt")


# ---------------------------------------------------------------------------
# Figures added in the first revision (revision_r1.py outputs)
# ---------------------------------------------------------------------------
LIGHT_POINT = "#c9c8c1"          # opaque light grey: EPS has no transparency


def fig_mechanism():
    """What the proxy models learn (Reviewer 3): label-component contrasts and a gene-level comparison of
    proxy-label associations with direct-assay associations."""
    dec = csv_r1("label_decomposition.csv")
    prof = csv_r1("mechanism_gene_profiles.csv")
    path = R1 / "mechanism_gene_associations.csv.gz"
    if dec is None or prof is None or not path.exists():
        return
    g = pd.read_csv(path)
    # Two independent rows so that the long contrast labels of panel A do not squeeze panels B and C.
    fig = plt.figure(figsize=(7.4, 6.4), layout="constrained")
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.0, 1.15], hspace=0.04)
    ax = top.subplots()
    bottom_axes = bottom.subplots(1, 2)
    d = dec[dec.task == "alt"]
    contrasts = list(dict.fromkeys(d.contrast))
    first = d.drop_duplicates("contrast").set_index("contrast")
    labels = []
    for c in contrasts:
        what, among = c.split(", among ")
        what = what.replace(" vs ", " vs\n", 1) if len(what) > 34 else what
        labels.append(f"{what}\namong {among} (n={int(first.loc[c, 'n'])}, {int(first.loc[c, 'n_target'])} vs "
                      f"{int(first.loc[c, 'n'] - first.loc[c, 'n_target'])})")
    models = [("LR (panel)", BLUE, "Curated panel LR"), (SIG, ORANGE, "Compact 60-gene signature"),
              (TW, AQUA, "Whole-transcriptome LR")]
    y0 = np.arange(len(contrasts))[::-1] * 1.0
    for (m, color, lab), dy in zip(models, (0.22, 0.0, -0.22)):
        q = d[d.model == m].set_index("contrast").reindex(contrasts)
        ax.errorbar(q.within_AUROC, y0 + dy, xerr=[q.within_AUROC - q.lo, q.hi - q.within_AUROC], fmt="o", ms=4.2,
                    color=color, ecolor=color, elinewidth=1.1, capsize=0, mec="white", mew=0.6, label=lab)
    ax.axvline(0.5, color=AXIS, lw=1)
    ax.set_yticks(y0, labels, fontsize=6.4)
    ax.set_xlim(0.35, 1.0)
    ax.set_ylim(y0.min() - 0.6, y0.max() + 0.6)
    ax.set_xlabel("Within-cancer AUROC of the cross-validated ALT-proxy score (95% CI)")
    ax.set_title("A  ALT-proxy scores with one component of the ALT-like label held fixed",
                 fontsize=8.5, color=INK, loc="left")
    ax.legend(loc="lower left", fontsize=6.3, frameon=False)
    ax.grid(axis="y", visible=False)
    for k, (task, assay, title, marks) in enumerate([
            ("tel", "qTRAP activity", "B  TERT proxy (TCGA) vs qTRAP (cell lines)", ("TERT", "PIF1", "CTSA")),
            ("alt", "C-circle abundance", "C  ALT proxy (TCGA) vs C-circles (cell lines)", ("TERT", "ATRX", "DAXX", "DRG2"))]):
        ax = bottom_axes[k]
        q = g[(g.task == task) & (g.assay == assay)]
        ax.scatter(q.r_proxy_label, q.r_assay, s=2.2, color=LIGHT_POINT, lw=0, rasterized=True)
        for gene in marks:
            r = q[q.gene == gene]
            if len(r):
                ax.scatter(r.r_proxy_label, r.r_assay, s=16, color=ORANGE, zorder=3, edgecolors="white", linewidths=0.6)
                ax.annotate(gene, (float(r.r_proxy_label.iloc[0]), float(r.r_assay.iloc[0])), xytext=(4, 3),
                            textcoords="offset points", fontsize=6.8, color=INK, style="italic")
        p = prof[(prof.task == task) & (prof.assay == assay)].iloc[0]
        ax.text(0.03, 0.97, f"Spearman between gene profiles: {p.spearman_gene_profiles_label_vs_assay:.2f}\n"
                f"top-100 overlap: {int(p.top100_overlap)} gene{'s' if int(p.top100_overlap) != 1 else ''} "
                f"(chance {p.top100_expected:.1f})",
                transform=ax.transAxes, va="top", ha="left", fontsize=6.2, color=INK2,
                bbox=dict(facecolor="white", edgecolor="none", pad=1.5), zorder=4)
        ax.axhline(0, color=AXIS, lw=0.8)
        ax.axvline(0, color=AXIS, lw=0.8)
        ax.set_xlabel("Gene correlation with TCGA proxy label\n(within cancer type)")
        ax.set_ylabel(f"Gene correlation with {assay}\n(within lineage)")
        ax.set_title(title, fontsize=8.2, color=INK, loc="left")
    save(fig, "fig9_mechanism")


def figS_depth_filter():
    """Sequencing depth and low-expression filtering (Reviewer 1, major 2; Reviewer 2, comment 1)."""
    assoc, models = csv_r1("depth_associations.csv"), csv_r1("depth_models_summary.csv")
    filt, strat = csv_r1("filter_summary.csv"), csv_r1("depth_stratified.csv")
    if assoc is None or models is None:
        return
    tasks = [t for t in ("tel", "alt") if (assoc.task == t).any()]
    fig, axes = plt.subplots(len(tasks), 2, figsize=(8.4, 2.9 * len(tasks)), squeeze=False,
                             gridspec_kw={"width_ratios": [0.85, 1.25]})
    for row, task in zip(axes, tasks):
        a = assoc[(assoc.task == task) & (assoc.versus == "label")]
        rows = [(f"{v} vs label", r.rename({"estimate": "k", "lo": "k_lo", "hi": "k_hi"}), GRAY)
                for v, r in zip(a.variable, (r for _, r in a.iterrows()))]
        dot_ci(row[0], rows, key="k")
        row[0].set_xlabel("Within-cancer AUROC (95% CI)")
        row[0].set_title(f"{TITLE[task]}: depth alone", fontsize=8, color=INK, loc="left")
        m = models[models.task == task].set_index("model")
        f = filt[filt.task == task].set_index("model") if filt is not None else pd.DataFrame()
        order = [("Depth only (cancer + library size + detected genes)", m, GRAY, "Cancer type + depth only"),
                 ("LR (panel)", m, BLUE, "Panel LR"), ("LR (panel) + depth covariates", m, BLUE, "Panel LR + depth"),
                 (SIG, f, ORANGE, "Compact signature"),
                 (SIG + ", low-expression filtered", f, ORANGE, "Compact signature, filtered in fold"),
                 (TW, m, AQUA, "Whole-transcriptome LR"), (TW + " + depth covariates", m, AQUA, "Whole transcriptome + depth"),
                 (TW + ", low-expression filtered", f, AQUA, "Whole transcriptome, filtered in fold")]
        rows = [(lab, src.loc[k], c) for k, src, c, lab in order if len(src) and k in src.index]
        if strat is not None:
            s = strat[(strat.task == task) & (strat.model == TW)]
            if len(s):
                r = s.iloc[0]
                rows.append(("Whole transcriptome, within depth tertiles",
                             pd.Series({"within_AUROC": r.within_cancer_x_depth_tertile_AUROC,
                                        "within_AUROC_lo": r.lo, "within_AUROC_hi": r.hi}), AQUA))
        dot_ci(row[1], rows)
        row[1].set_xlabel("Within-cancer AUROC (95% CI)")
        row[1].set_title(f"{TITLE[task]}: models with depth controls", fontsize=8, color=INK, loc="left")
    fig.tight_layout()
    save(fig, "figS7_depth_filtering")


def figS_calibration():
    """Locked TERT-proxy probabilities in TCGA tumours versus cell lines (Reviewer 1, major 3)."""
    path = R1 / "wu2025_calibration_scores.csv.gz"
    cal = csv_r1("wu2025_calibration.csv")
    if not path.exists() or cal is None:
        return
    s = pd.read_csv(path)
    s = s[s.task == "tel"]
    models = list(dict.fromkeys(s.model))
    fig, axes = plt.subplots(1, len(models), figsize=(3.0 * len(models), 2.6), squeeze=False)
    bins = np.linspace(0, 1, 41)
    for ax, m in zip(axes[0], models):
        q = s[s.model == m]
        t = q[q.cohort == "TCGA training cohort"]
        c = q[q.cohort == "Wu 2025 cell lines"]
        ax.hist(c.probability, bins=bins, density=True, color="#9cc3ef", label=f"Cell lines (n={len(c)})")
        ax.hist(t.probability[t.label == 1], bins=bins, density=True, histtype="step", lw=1.3, color=BLUE,
                label="TCGA, TERT detected")
        ax.hist(t.probability[t.label == 0], bins=bins, density=True, histtype="step", lw=1.3, color=ORANGE,
                label="TCGA, TERT not detected")
        r = cal[(cal.task == "tel") & (cal.model == m)].iloc[0]
        ax.axvline(r.threshold, color=INK, lw=1, ls="--")
        ax.text(0.02, 0.97, f"called positive at TCGA threshold:\nTCGA {r.tcga_fraction_called_positive:.1%}, "
                f"cell lines {r.cell_line_fraction_called_positive:.1%}", transform=ax.transAxes, va="top",
                fontsize=6.2, color=INK2, bbox=dict(facecolor="white", edgecolor="none", pad=1.5), zorder=4)
        ax.set_xlabel("Locked-model probability")
        ax.set_title(m, fontsize=8, color=INK, loc="left")
        ax.grid(axis="x", visible=False)
    axes[0, 0].set_ylabel("Density")
    axes[0, -1].legend(fontsize=6, loc="center left", bbox_to_anchor=(1.0, 0.5))
    fig.tight_layout()
    save(fig, "figS8_calibration")


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------
def latex_tables():
    lines = []
    key_models = ["Cancer + glioma subtype only", "Barthel 2017 score (published)", "LR (Barthel 2017 genes)",
                  "LR (EXTEND gene set, TERT removed)", "LR (panel)", "Elastic net (panel)",
                  "Linear SVM (panel)", "RF (panel)", "GBM (panel)", "MLP tuned (panel)", SIG, TW,
                  "Elastic net (whole transcriptome)", "Linear SVM (whole transcriptome)"]
    for t in TITLE:
        s = summary(t)
        if s is None:
            continue
        clf = "within_AUROC" in s.columns
        keys = ["within_AUROC", "AUROC", "AUPRC"] if clf else ["within_Spearman", "Spearman", "R2"]
        head = ["Within-cancer AUROC", "Pooled AUROC", "AUPRC"] if clf else ["Within-cancer $\\rho$", "Pooled $\\rho$", "$R^2$"]
        visible_title = f"{TITLE[t]} ($n={int(s.n.iloc[0])}$)"
        header = "Model & " + " & ".join(head) + " \\\\"
        lines += [f"% ---- {t}: {TITLE[t]} (n={int(s.n.iloc[0])})",
                  "\\begin{longtable}{@{}p{0.36\\textwidth}p{0.17\\textwidth}p{0.17\\textwidth}p{0.17\\textwidth}@{}}",
                  f"\\multicolumn{{4}}{{@{{}}l}}{{\\textbf{{{visible_title}}}}} \\\\", "\\toprule",
                  header, "\\midrule", "\\endfirsthead",
                  f"\\multicolumn{{4}}{{@{{}}l}}{{\\textbf{{{visible_title} (continued)}}}} \\\\", "\\toprule",
                  header, "\\midrule", "\\endhead",
                  "\\midrule \\multicolumn{4}{r@{}}{Continued on next page} \\\\", "\\endfoot",
                  "\\botrule", "\\endlastfoot"]
        order = [m for m in key_models if m in s.index] + [m for m in s.index if m not in key_models]
        for m in order:
            r = s.loc[m]
            cells = []
            for k in keys:
                mark = "$^{\\dagger}$" if m == "Cancer type only" and k.startswith("within") else ""
                cells.append(f"{r[k]:.3f}{mark} [{r[k + '_lo']:.3f}, {r[k + '_hi']:.3f}]")
            lines.append(f"{disp(m)} & " + " & ".join(cells) + " \\\\")
        lines += ["\\end{longtable}", ""]
    pairs = [csv(f"{t}_pairs.csv") for t in TITLE]
    pairs = [p for p in pairs if p is not None and not p.empty]
    if pairs:
        pr = pd.concat(pairs)
        pr = pr[pr.metric.isin(["within_AUROC", "within_Spearman"])]
        lines += ["% ---- paired comparisons (within-cancer; paired bootstrap; TOST margin "
                  f"{C.EQUIV_MARGIN})",
                  "\\begin{longtable}{@{}>{\\raggedright\\arraybackslash}p{0.19\\textwidth}"
                  ">{\\raggedright\\arraybackslash}p{0.31\\textwidth}p{0.16\\textwidth}p{0.12\\textwidth}"
                  "p{0.06\\textwidth}p{0.07\\textwidth}@{}}",
                  "\\multicolumn{6}{@{}l}{\\textbf{Paired comparisons (within-cancer)}} \\\\", "\\toprule",
                  "Task & Comparison & Mean $\\Delta$ [95\\% CI] & 90\\% CI & $p$ & Equivalent \\\\", "\\midrule", "\\endfirsthead",
                  "\\multicolumn{6}{@{}l}{\\textbf{Paired comparisons (within-cancer; continued)}} \\\\", "\\toprule",
                  "Task & Comparison & Mean $\\Delta$ [95\\% CI] & 90\\% CI & $p$ & Equivalent \\\\", "\\midrule", "\\endhead",
                  "\\midrule \\multicolumn{6}{r@{}}{Continued on next page} \\\\", "\\endfoot",
                  "\\botrule", "\\endlastfoot"]
        p_min = 2 / C.N_BOOT                   # smallest non-zero two-sided bootstrap p value
        for _, r in pr.iterrows():
            p = f"$<${p_min:.3f}" if r.p < p_min else f"{r.p:.3f}"
            eq = "yes" if str(r.get("equivalent", "")) == "True" else "no"
            lines.append(f"{TITLE.get(r.task, r.task)} & {disp(r.model_a)} vs {disp(r.model_b)} & "
                         f"{r['diff']:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}] & [{r.lo90:+.3f}, {r.hi90:+.3f}] & "
                         f"{p} & {eq} \\\\")
        lines += ["\\end{longtable}", ""]
    text = "\n".join(lines).replace("_", "\\_").replace("\\\\_", "\\_").replace("%\\_", "%_")
    (C.RESULTS / "tables.tex").write_text(text, encoding="utf-8")


# ---------------------------------------------------------------------------
# Supplementary Tables S3-S9 of the first revision (from revision_r1.py outputs)
# ---------------------------------------------------------------------------
def _tex(s):
    s = "" if s is None or (isinstance(s, float) and np.isnan(s)) else str(s)
    for a, b in (("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"), ("_", "\\_"), ("#", "\\#")):
        s = s.replace(a, b)
    return s.replace(">=", "$\\geq$").replace("<=", "$\\leq$").replace(" vs ", " vs. ")


def _ci(e, lo=None, hi=None, nd=3):
    if e is None or (isinstance(e, float) and not np.isfinite(e)):
        return "--"
    if lo is None or hi is None or not (np.isfinite(lo) and np.isfinite(hi)):
        return f"{e:.{nd}f}"
    return f"{e:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


def _p(p):
    if p is None or not np.isfinite(p):
        return "--"
    return f"$<${2 / C.N_BOOT:.3f}" if p < 2 / C.N_BOOT else f"{p:.3f}"


def _longtable(title, header, rows, colspec):
    n = len(header)
    head = " & ".join(header) + " \\\\"
    out = [f"\\begin{{longtable}}{{@{{}}{colspec}@{{}}}}",
           f"\\multicolumn{{{n}}}{{@{{}}l}}{{\\textbf{{{title}}}}} \\\\", "\\toprule", head, "\\midrule",
           "\\endfirsthead",
           f"\\multicolumn{{{n}}}{{@{{}}l}}{{\\textbf{{{title} (continued)}}}} \\\\", "\\toprule", head, "\\midrule",
           "\\endhead", f"\\midrule \\multicolumn{{{n}}}{{r@{{}}}}{{Continued on next page}} \\\\", "\\endfoot",
           "\\botrule", "\\endlastfoot"]
    out += [" & ".join(r) + " \\\\" for r in rows]
    return out + ["\\end{longtable}", ""]


def _pair_lookup(pairs, a, b, metric="within_AUROC", task=None):
    if pairs is None:
        return "--", "--"
    q = pairs[(pairs.model_a == a) & (pairs.model_b == b) & (pairs.metric == metric)]
    if task is not None and "task" in pairs.columns:          # the same model names occur in every task
        q = q[q.task == task]
    if q.empty:
        return "--", "--"
    r = q.iloc[0]
    return f"{r['diff']:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]", _p(r.p)


def latex_tables_r1():
    """Write Supplementary Tables S3-S9 (first revision) to results_r1/tables_r1.tex."""
    out = []
    P = lambda w: f"p{{{w}\\textwidth}}"                                         # noqa: E731
    R = lambda w: f">{{\\raggedright\\arraybackslash}}p{{{w}\\textwidth}}"        # noqa: E731
    task_name = {"alt": "ALT proxy (gliomas + sarcomas)", "alt_pan": "ALT proxy (pan-cancer)",
                 "tel": "TERT expression proxy"}

    c = csv_r1("cohort_sizes.csv")
    if c is not None:
        rows = [[_tex(r.group), _tex(r.cohort), f"{int(r.n):,}",
                 "--" if not np.isfinite(r.positives) else f"{int(r.positives):,}", _tex(r.positive_class), _tex(r.note)]
                for r in c.itertuples()]
        out += ["% ---- Table S3", *_longtable("Table S3. Cohort sizes and positive counts",
                                                ["Group", "Cohort or subset", "$n$", "Positives", "Positive class", "Note"],
                                                rows, R(0.13) + R(0.27) + P(0.06) + P(0.07) + R(0.13) + R(0.26))]

    a, m, s, f = (csv_r1(x) for x in ("depth_associations.csv", "depth_models_summary.csv",
                                      "depth_stratified.csv", "filter_summary.csv"))
    mp, fp, fg = csv_r1("depth_models_pairs.csv"), csv_r1("filter_pairs.csv"), csv_r1("filter_genes.csv")
    if a is not None:
        rows = [[task_name.get(r.task, r.task), _tex(r.variable), _tex(r.versus), _tex(r.metric), _ci(r.estimate, r.lo, r.hi)]
                for r in a.itertuples()]
        out += ["% ---- Table S4a", *_longtable("Table S4a. Sequencing depth versus labels and cross-validated scores",
                                                 ["Task", "Depth measure", "Compared with", "Metric", "Estimate [95\\% CI]"],
                                                 rows, R(0.17) + R(0.18) + R(0.26) + R(0.15) + P(0.17))]
    if m is not None:
        rows = []
        refs = {"LR (panel) + depth covariates": "LR (panel)", TW + " + depth covariates": TW,
                "Depth only (cancer + library size + detected genes)": "Cancer type only"}
        for r in m.itertuples():
            d, p = _pair_lookup(mp, r.model, refs.get(r.model, ""), task=r.task) if r.model in refs else ("--", "--")
            rows.append([task_name.get(r.task, r.task), _tex(r.model), _ci(r.within_AUROC, r.within_AUROC_lo, r.within_AUROC_hi),
                         d, p])
        if f is not None:
            for r in f.itertuples():
                if "filtered" in r.model:
                    d, p = _pair_lookup(fp, r.model, r.model.replace(", low-expression filtered", ""), task=r.task)
                    rows.append([task_name.get(r.task, r.task), _tex(r.model),
                                 _ci(r.within_AUROC, r.within_AUROC_lo, r.within_AUROC_hi), d, p])
        if s is not None:
            for r in s.itertuples():
                rows.append([task_name.get(r.task, r.task), _tex(f"{r.model}, within library-size tertiles"),
                             _ci(r.within_cancer_x_depth_tertile_AUROC, r.lo, r.hi), "--", "--"])
        out += ["% ---- Table S4b", *_longtable(
            "Table S4b. Depth-adjusted, depth-stratified and low-expression-filtered models",
            ["Task", "Model", "Within-cancer AUROC [95\\% CI]", "$\\Delta$ vs. unadjusted [95\\% CI]", "$p$"],
            rows, R(0.17) + R(0.34) + P(0.18) + P(0.18) + P(0.06))]
    if fg is not None:
        rows = []
        for r in fg.itertuples():
            rows.append([task_name.get(r.task, r.task), _tex(getattr(r, "signature", "") or "transcriptome filter"),
                         "; ".join(f"{k.replace('_', ' ')}: {v}" for k, v in r._asdict().items()
                                   if k not in ("Index", "task", "signature", "locked_genes") and
                                   not (isinstance(v, float) and np.isnan(v)))])
        out += ["% ---- Table S4c", *_longtable("Table S4c. Genes retained by the low-expression filter and signature stability",
                                                 ["Task", "Item", "Values"], [[x[0], x[1], _tex(x[2])] for x in rows],
                                                 R(0.17) + R(0.16) + R(0.62))]

    n = csv_r1("random_null_summary.csv")
    if n is not None:
        rows = [[task_name.get(r.task, r.task), _tex(r.evaluation), f"{r.panel_within_AUROC:.3f}",
                 f"{r.null_median:.3f} [{r.null_q95:.3f}]", f"{int(r.random_sets_ge_panel)}/{int(r.n_random_sets)}",
                 f"{r.empirical_p:.3f} [{r.p_monte_carlo_95_lo:.3f}, {r.p_monte_carlo_95_hi:.3f}]"]
                for r in n.itertuples()]
        out += ["% ---- Table S5", *_longtable(
            "Table S5. Curated panel versus 1,000 random panels (fixed-penalty LR)",
            ["Task", "Evaluation", "Panel AUROC", "Null median [95th pct]", "Random $\\geq$ panel",
             "Empirical $p$ [Monte Carlo 95\\% CI]"], rows, R(0.17) + R(0.18) + P(0.08) + P(0.15) + P(0.10) + P(0.20))]

    k, kp, kd = csv_r1("cnv_controls_summary.csv"), csv_r1("cnv_controls_pairs.csv"), csv_r1("cnv_controls_diagnostics.csv")
    if k is not None:
        rows = []
        for r in k.itertuples():
            ref = "CNV only" if r.model.startswith("CNV only,") or r.model == "CNV arm means only" else "Expression only"
            d, p = _pair_lookup(kp, r.model, ref, task=r.task)
            rows.append([task_name.get(r.task, r.task), _tex(r.model),
                         _ci(r.within_AUROC, r.within_AUROC_lo, r.within_AUROC_hi),
                         f"{d} vs. {ref}" if d != "--" else "--", p])
        out += ["% ---- Table S6a", *_longtable(
            "Table S6a. Copy-number controls with region-level exclusions and arm-level summaries",
            ["Task", "Model", "Within-cancer AUROC [95\\% CI]", "Paired $\\Delta$ [95\\% CI]", "$p$"],
            rows, R(0.15) + R(0.33) + P(0.17) + R(0.24) + P(0.06))]
    if kd is not None:
        rows = [[task_name.get(r.task, r.task), _tex(r.check), f"{r.value:.3g}" if pd.notna(r.value) else "--"]
                for r in kd.itertuples()]
        out += ["% ---- Table S6b", *_longtable("Table S6b. Copy-number diagnostics", ["Task", "Check", "Value"],
                                                 rows, R(0.18) + R(0.62) + P(0.12))]

    w, wa, wt = csv_r1("wgs_alt_by_cancer.csv"), csv_r1("wgs_barthel_label_agreement.csv"), csv_r1("wgs_tert_alteration_models.csv")
    if w is not None:
        rows = [[task_name.get(r.task, r.task), _tex(r.model), _tex(r.scope), f"{int(r.n)}", f"{int(r.n_alt)}",
                 _ci(r.AUROC, getattr(r, "lo", np.nan), getattr(r, "hi", np.nan)),
                 "yes" if r.meets_prespecified_rule else "no"] for r in w.itertuples()]
        out += ["% ---- Table S7a", *_longtable(
            "Table S7a. Locked models against WGS-derived ALT in held-out donors, by cancer type",
            ["Training task", "Locked model", "Scope", "Donors", "WGS ALT", "AUROC [95\\% CI]", "Meets rule"],
            rows, R(0.16) + R(0.19) + R(0.15) + P(0.06) + P(0.06) + P(0.17) + P(0.07))]
    if wa is not None:
        rows = [[_tex(r.scope), f"{int(r.donors)}", f"{int(r.donors_with_barthel_label)}", f"{int(r.wgs_alt)}",
                 f"{int(r.barthel_alt_like)}", f"{int(r.both_positive)}/{int(r.wgs_only)}/{int(r.barthel_only)}/{int(r.both_negative)}",
                 _ci(r.sensitivity_vs_wgs), _ci(r.specificity_vs_wgs), _ci(r.cohen_kappa)] for r in wa.itertuples()]
        out += ["% ---- Table S7b", *_longtable(
            "Table S7b. Agreement of the Barthel ALT-like label with WGS-derived ALT",
            ["Scope", "Donors", "With label", "WGS ALT", "ALT-like", "Both/WGS only/label only/neither",
             "Sensitivity", "Specificity", "$\\kappa$"],
            rows, R(0.15) + P(0.06) + P(0.07) + P(0.07) + P(0.07) + P(0.19) + P(0.09) + P(0.09) + P(0.07))]
    if wt is not None:
        rows = [[_tex(r.model), f"{int(r.n)}", f"{int(r.n_tert_altered)}", _ci(r.AUROC, r.lo, r.hi), _ci(r.within_AUROC)]
                for r in wt.itertuples()]
        out += ["% ---- Table S7c", *_longtable(
            "Table S7c. Locked TERT-proxy models against WGS TERT DNA alterations",
            ["Locked model", "Donors", "TERT altered", "Pooled AUROC [95\\% CI]", "Within-cancer AUROC"],
            rows, R(0.30) + P(0.08) + P(0.10) + P(0.22) + P(0.16))]

    u, ucal = csv_r1("wu2025_locked_models.csv"), csv_r1("wu2025_calibration.csv")
    if u is not None:
        rows = []
        for r in u.itertuples():
            thr = getattr(r, "sensitivity", np.nan)
            op = (f"{r.sensitivity:.3f} / {r.specificity:.3f}" if isinstance(thr, float) and np.isfinite(thr) else "--")
            cov = (f"{int(r.genes_present):,}/{int(r.genes_expected):,}"
                   if np.isfinite(getattr(r, "genes_present", np.nan)) else "--")
            scope = str(getattr(r, "scope", "") or "")
            outcome = r.outcome + (f" ({scope.split(':', 1)[1].lower()} lineage only)" if scope.startswith("lineage:") else "")
            rows.append([task_name.get(r.task, r.task), _tex(r.model), _tex(outcome), _tex(r.metric),
                         f"{int(r.n)}", _ci(r.estimate, r.lo, r.hi), op, cov])
        out += ["% ---- Table S8a", *_longtable(
            "Table S8a. Locked models in the Wu 2025 direct-assay atlas",
            ["Training task", "Model", "Outcome", "Metric", "$n$", "Estimate [95\\% CI]", "Sens. / spec.", "Genes present"],
            rows, R(0.12) + R(0.14) + R(0.20) + P(0.06) + P(0.04) + P(0.15) + P(0.10) + P(0.09))]
    if ucal is not None:
        rows = [[task_name.get(r.task, r.task), _tex(r.model), f"{r.threshold:.3f}",
                 f"{r.tcga_prevalence:.3f}", f"{r.tcga_mean_probability:.3f}", f"{r.tcga_fraction_called_positive:.3f}",
                 f"{r.cell_line_observed_positive:.3f}", f"{r.cell_line_mean_probability:.3f}",
                 f"{r.cell_line_fraction_called_positive:.3f}"] for r in ucal.itertuples()]
        out += ["% ---- Table S8b", *_longtable(
            "Table S8b. Calibration in the large: TCGA training cohort versus cell lines",
            ["Training task", "Model", "Threshold", "TCGA prevalence", "TCGA mean prob.", "TCGA called +",
             "Lines observed +", "Lines mean prob.", "Lines called +"],
            rows, R(0.13) + R(0.17) + P(0.07) + P(0.08) + P(0.08) + P(0.08) + P(0.08) + P(0.08) + P(0.08))]
    g = csv_r1("geneonly_summary.csv")
    if g is not None:
        gp = csv_r1("geneonly_pairs.csv")
        rows = []
        for r in g.itertuples():
            ref = {"LR (panel), genes only": "LR (panel)", TW + ", genes only": TW}.get(r.model)
            d, p = _pair_lookup(gp, r.model, ref, task=r.task) if ref else ("--", "--")
            rows.append([task_name.get(r.task, r.task), _tex(r.model), _ci(r.within_AUROC, r.within_AUROC_lo, r.within_AUROC_hi), d, p])
        out += ["% ---- Table S8c", *_longtable(
            "Table S8c. Cross-validated benchmark of the gene-only specification used by the locked models",
            ["Task", "Model", "Within-cancer AUROC [95\\% CI]", "$\\Delta$ vs. with cancer type [95\\% CI]", "$p$"],
            rows, R(0.17) + R(0.30) + P(0.19) + P(0.20) + P(0.06))]

    d = csv_r1("label_decomposition.csv")
    if d is not None:
        rows = [[task_name.get(r.task, r.task), _tex(r.contrast), _tex(r.model), f"{int(r.n)} ({int(r.n_target)})",
                 _ci(r.within_AUROC, r.lo, r.hi)] for r in d.itertuples()]
        out += ["% ---- Table S9a", *_longtable(
            "Table S9a. Cross-validated ALT-proxy scores with one label component held fixed",
            ["Task", "Contrast", "Model", "$n$ (target)", "Within-cancer AUROC [95\\% CI]"],
            rows, R(0.14) + R(0.38) + R(0.16) + P(0.09) + P(0.17))]
    mg = csv_r1("mechanism_gene_profiles.csv")
    if mg is not None:
        rows = [[task_name.get(r.task, r.task), _tex(r.assay), f"{int(r.genes):,}",
                 f"{r.spearman_gene_profiles_label_vs_assay:.3f}", f"{r.spearman_gene_profiles_score_vs_assay:.3f}",
                 f"{int(r.top100_overlap)} ({r.top100_expected:.1f})", f"{int(r.top500_overlap)} ({r.top500_expected:.1f})",
                 ", ".join(f"{gname} {getattr(r, 'rank_assay_' + gname):.0f}" for gname in ("TERT", "ATRX", "DAXX", "TERC")
                           if np.isfinite(getattr(r, "rank_assay_" + gname)))] for r in mg.itertuples()]
        out += ["% ---- Table S9b", *_longtable(
            "Table S9b. Gene-level associations with TCGA proxy labels versus direct assays in cell lines",
            ["Proxy (TCGA)", "Assay (Wu 2025)", "Genes", "$\\rho$ label vs. assay", "$\\rho$ score vs. assay",
             "Top-100 overlap (chance)", "Top-500 overlap (chance)", "Rank for assay"],
            rows, R(0.14) + R(0.13) + P(0.06) + P(0.08) + P(0.08) + P(0.10) + P(0.10) + R(0.20))]
    mp_ = csv_r1("mechanism_atrx_daxx_protein.csv")
    if mp_ is not None:
        cols = [x for x in mp_.columns if x not in ("protein", "western_blot")]
        def cell(v):
            if isinstance(v, float):
                return f"{v:.3g}" if np.isfinite(v) else "--"
            return v
        rows = [[_tex(r["protein"]), _tex(r["western_blot"])] + [_tex(cell(r[x])) for x in cols]
                for _, r in mp_.iterrows()]
        width = 0.80 / max(1, len(cols))
        out += ["% ---- Table S9c", *_longtable(
            "Table S9c. ATRX and DAXX immunoblots in the Wu 2025 atlas",
            ["Protein", "Immunoblot"] + [_tex(x.replace("_", " ")) for x in cols],
            rows, P(0.07) + P(0.08) + "".join(R(width) for _ in cols))]
    te = csv_r1("terra_exploratory.csv")
    if te is not None:
        rows = [[_tex(r.comparison), _tex(r.scope), f"{int(r.n)}",
                 "--" if not np.isfinite(getattr(r, "n_alt", np.nan)) else f"{int(r.n_alt)}",
                 _ci(r.AUROC, getattr(r, "lo", np.nan), getattr(r, "hi", np.nan))] for r in te.itertuples()]
        out += ["% ---- Table S9d", *_longtable(
            "Table S9d. Exploratory: TERRA detection (Barthel et al.) versus WGS-derived ALT",
            ["Comparison", "Scope", "$n$", "ALT", "AUROC [95\\% CI]"], rows, R(0.42) + R(0.18) + P(0.06) + P(0.06) + P(0.20))]
    gs = csv_r1("label_decomposition_group_scores.csv")
    if gs is not None and "subtype" in gs.columns:
        q = gs[(gs.task == "alt") & (gs.cancer == "LGG") & (gs.subtype != "all")]
        rows = [[_tex(r.subtype), _tex(r.group), f"{int(r.n)}", f"{r.median_score:.2f}"] for r in q.itertuples()]
        out += ["% ---- Table S9e", *_longtable(
            "Table S9e. Median cross-validated whole-transcriptome ALT-proxy probability in LGG, by glioma subtype "
            "and label group", ["Glioma subtype", "Label group", "$n$", "Median probability"], rows,
            R(0.20) + R(0.45) + P(0.08) + P(0.15))]
    if out:
        (R1 / "tables_r1.tex").write_text("\n".join(out), encoding="utf-8")


def main():
    # Write the compact numerical table before opening the Matplotlib backends.  On Windows, some PDF-indexing
    # services briefly lock nearby text files after a batch of figure writes.
    latex_tables()
    latex_tables_r1()
    fig_study_design()
    fig_feature_sets()
    fig_signature_curve()
    fig_subtype_control()
    fig_validation()
    fig_cell_lines()
    fig_survival()
    figS_all_models()
    figS_per_cancer()
    figS_random_null()
    figS_stability()
    figS_enrichment()
    figS_wu2025_alt()
    fig_karyotype_controls()
    fig_mechanism()
    figS_depth_filter()
    figS_calibration()
    print("figures ->", C.FIGURES, "| tables ->", C.RESULTS / "tables.tex")


if __name__ == "__main__":
    main()
