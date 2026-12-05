"""Regression tests for the analyses added in the first revision (revision_r1.py)."""
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import evaluate  # noqa: E402
import revision_r1 as R  # noqa: E402
import signature  # noqa: E402
from models import SkModel  # noqa: E402


class RevisionTests(unittest.TestCase):
    def test_low_expression_filter_uses_training_rows_only(self):
        rng = np.random.default_rng(3)
        X = pd.DataFrame(rng.normal(-9.0, 0.1, size=(40, 4)), columns=list("ABCD"))
        X["A"] = 3.0                                  # expressed everywhere
        X.loc[:9, "B"] = 3.0                          # expressed in 25% of all rows
        cov = pd.DataFrame({"cancer": ["x"] * 40})
        y = np.tile([0, 1], 20)
        m = R._FoldFiltered(SkModel("lr", "clf"), list("ABCD"), ["cancer"], 0.2).fit(X.iloc[10:], cov.iloc[10:], y[10:])
        self.assertEqual(m.kept, ["A"])               # B is expressed only outside the training rows
        changed = X.copy()
        changed.iloc[:10] = 50.0                      # test rows cannot change the training-fold gene list
        m2 = R._FoldFiltered(SkModel("lr", "clf"), list("ABCD"), ["cancer"], 0.2).fit(
            changed.iloc[10:], cov.iloc[10:], y[10:])
        self.assertEqual(m.kept, m2.kept)

    def test_tpm_threshold_on_log_scale(self):
        T = pd.DataFrame({"G": [np.log2(1 + 1e-3), np.log2(0.99 + 1e-3)]})
        self.assertEqual(R.expressed_genes(T, ["G"], np.array([0]), 1.0), ["G"])
        self.assertEqual(R.expressed_genes(T, ["G"], np.array([1]), 1.0), [])

    def test_within_auc_matches_released_metric(self):
        rng = np.random.default_rng(11)
        cancer = np.repeat(["A", "B", "C"], 60)
        y = (rng.random(180) < 0.4).astype(float)
        s = y + rng.normal(size=180)
        cancers = evaluate.eligible_cancers(y, cancer, "clf")
        self.assertAlmostEqual(R._within_auc(y, s, cancer)[0], evaluate.within(y, s, cancer, cancers, "clf"))

    def test_barthel_agreement_excludes_unlabelled_donors(self):
        wgs = np.array([1, 1, 0, 0, 1])
        barthel = np.array([1, 0, 0, np.nan, np.nan])
        a = R.label_agreement(wgs, barthel)
        self.assertEqual(a["donors_with_barthel_label"], 3)
        self.assertEqual(a["donors_without_barthel_label"], 2)
        self.assertEqual((a["both_positive"], a["wgs_only"], a["both_negative"], a["barthel_only"]), (1, 1, 1, 0))
        self.assertAlmostEqual(a["sensitivity_vs_wgs"], 0.5)

    def test_locked_linear_model_is_gene_only_and_cohort_independent(self):
        rng = np.random.default_rng(5)
        T = pd.DataFrame(rng.normal(size=(120, 5)), columns=[f"G{i}" for i in range(5)])
        y = (T.G0 + 0.3 * rng.normal(size=120) > 0).astype(int).values
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            locked = R._lock_linear(T, y, list(T.columns), "panel", Path(tmp) / "m.json", "test")
        self.assertEqual(locked["genes"], list(T.columns))          # no cancer-type terms are stored
        one = T.iloc[[0]]
        many = pd.concat([T.iloc[[0]], T.iloc[1:] * 100])
        self.assertAlmostEqual(signature.score_locked(locked, one)[0], signature.score_locked(locked, many)[0])

    def test_hgnc_harmonisation_is_a_pure_rename(self):
        self.assertEqual(R.HGNC_RENAMES, {"C12orf54": "LYLDT1"})


if __name__ == "__main__":
    unittest.main()
