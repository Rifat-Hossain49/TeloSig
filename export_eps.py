"""Export the main manuscript figures as EPS for the journal's LaTeX submission route.

Briefings in Bioinformatics asks for every image of a LaTeX submission as EPS.  EPS has no transparency, so
semi-transparent artists are flattened onto a white background (the visual result is identical) before the EPS
is written.  PDF and PNG files are written exactly as by ``make_figures.py``.

Usage (PowerShell):
    $env:TMM_RESULTS_DIR = 'results_v3'; $env:TMM_FROZEN_DIR = 'data/frozen_v3'; $env:TMM_FIGURES_DIR = 'figures_r1'
    python export_eps.py figures_r1/eps
"""
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.colors as mcolors  # noqa: E402
import numpy as np  # noqa: E402

import make_figures as MF  # noqa: E402

# Manuscript order of appearance (first revision).
NAMES = {"fig1_study_design": "Figure1", "fig2_feature_sets": "Figure2", "fig3_signature_size": "Figure3",
         "fig4_subtype_control": "Figure4", "fig6_cell_lines": "Figure5", "fig8_karyotype_controls": "Figure6",
         "fig5_validation": "Figure7", "fig9_mechanism": "Figure8", "fig7_survival": "Figure9"}


def _on_white(rgba):
    r, g, b, a = rgba
    return (1 - a + a * r, 1 - a + a * g, 1 - a + a * b, 1.0)


def flatten_alpha(fig):
    """Replace every partially transparent colour by the opaque colour it shows on white."""
    n = 0
    for ax in fig.axes:
        for coll in ax.collections:
            fc, ec = np.array(coll.get_facecolors()), np.array(coll.get_edgecolors())
            if (len(fc) and (fc[:, 3] < 1).any()) or (len(ec) and (ec[:, 3] < 1).any()):
                coll.set_alpha(None)
                if len(fc):
                    coll.set_facecolors([_on_white(c) for c in fc])
                if len(ec):
                    coll.set_edgecolors([_on_white(c) for c in ec])
                n += 1
        for p in ax.patches:
            fc, ec = mcolors.to_rgba(p.get_facecolor()), mcolors.to_rgba(p.get_edgecolor())
            if fc[3] < 1 or ec[3] < 1:
                p.set_alpha(None)
                p.set_facecolor(_on_white(fc))
                p.set_edgecolor(_on_white(ec))
                n += 1
        for line in ax.lines:
            a = line.get_alpha()
            if a is not None and a < 1:
                line.set_color(_on_white(mcolors.to_rgba(line.get_color(), a)))
                line.set_alpha(None)
                n += 1
    return n


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "figures_r1/eps")
    out.mkdir(parents=True, exist_ok=True)
    original = MF.save

    def save(fig, name):
        original(fig, name)                    # PDF and PNG, unchanged
        if name in NAMES:
            n = flatten_alpha(fig)
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                fig.savefig(out / f"{NAMES[name]}.eps", format="eps")
            transp = [str(x.message) for x in w if "transparen" in str(x.message).lower()]
            print(f"{NAMES[name]}.eps <- {name} (flattened artists: {n}; transparency warnings: {len(transp)})")

    MF.save = save
    MF.main()


if __name__ == "__main__":
    main()
