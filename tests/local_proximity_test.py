"""Analytical fixtures and independent model checks; no patient data required."""
import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from statsmodels.duration.hazard_regression import PHReg

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "external_validation"))
from local_proximity import (local_expected, binary, measure_fields, aggregate_fields,
                             prepare_data, fit_panels, fit_complete, SCAN_RADII)


def synthetic_inputs():
    rng = np.random.default_rng(20261130)
    count = 120
    ids = [f"synthetic_{i}" for i in range(count)]
    score = rng.uniform(-.2, .35, count)
    k = np.round(100*(.4 + score)).astype(int)
    c = pd.DataFrame({"patient_id": ids, "survival_months": rng.exponential(18*np.exp(-2*score))+.1,
                      "event": rng.binomial(1, .8, count), "age_years": rng.uniform(35, 80, count),
                      "kps": rng.choice([60, 70, 80, 90], count), "resection_code": rng.choice([0, 1, 2], count),
                      "mgmt_methylated": rng.binomial(1, .4, count)})
    f = pd.DataFrame({"patient_id": ids, "panel": "panel1", "radius_um": 64,
                      "n": 100, "k": k, "expected": 40., "cd8_abundance": rng.uniform(3, 6, count)})
    return f, c


class ProximityTests(unittest.TestCase):
    def test_four_grid_origins_hand_calculation(self):
        # At x origin 0 the B site has reference prevalence 1; shifted by 128 it has 1/2.
        # Both y placements leave these nuclei together: (1 + 1 + .5 + .5)/4 = .75.
        xy = [[200,20], [220,20], [280,20], [300,20]]
        self.assertEqual(local_expected(xy, [1]*4, [1,1,0,0], [1,0,0,0]), .75)

    def test_zero_targets(self):
        self.assertEqual(local_expected([[0,0]], [True], [True], [False]), 0)

    def test_strings_do_not_turn_false_into_true(self):
        self.assertEqual(binary(pd.Series(["True", "False", "0", "1"]), "flag").tolist(), [1,0,0,1])
        with self.assertRaises(ValueError):
            binary(pd.Series(["unknown"]), "flag")

    def test_fields_are_not_mixed_and_counts_are_pooled(self):
        frame = pd.DataFrame({"panel": ["panel1"]*4, "patient_id": ["synthetic"]*4,
             "field": ["a","a","b","b"], "nucleus_label": [1,2,1,2], "radius_um": [64]*4,
             "x_um": [10]*4, "y_um": [10]*4, "CD20_measurable": [1]*4,
             "source_assisted": [1,0,1,0], "image_supported": [1,0,1,0],
             "neighbor_known": [1]*4, "near_CD8": [1,1,0,0],
             "CD8_positive": [0,1,0,0], "CD8_measurable": [1]*4})
        fields = measure_fields(frame)
        np.testing.assert_allclose(fields.expected, [1,0])
        p = aggregate_fields(fields).iloc[0]
        self.assertEqual((p.n,p.k,p.expected,p.score), (2,1,1,0))
        self.assertAlmostEqual(p.cd8_abundance, np.log1p(10000/4))
        with self.assertRaises(ValueError):
            measure_fields(pd.concat([frame, frame.iloc[:1]]))

    def test_unknown_neighborhood_cannot_be_encoded_as_negative(self):
        a = pd.DataFrame(dict(panel=["panel1"],patient_id=["synthetic"],field=["a"],nucleus_label=[1],
             radius_um=[64],x_um=[0],y_um=[0],CD20_measurable=[1],source_assisted=[1],
             image_supported=[1],neighbor_known=[0],near_CD8=[0],CD8_positive=[0],CD8_measurable=[0]))
        with self.assertRaisesRegex(ValueError, "Unavailable"):
            measure_fields(a)

    def test_missing_covariates_and_zero_candidates_are_not_reference_values(self):
        f,c = synthetic_inputs()
        c.loc[0,"kps"] = np.nan
        c.loc[1,"resection_code"] = np.nan
        f.loc[2,["n","k","expected"]] = 0
        data,cov = prepare_data(f,c)
        self.assertTrue(pd.isna(data.loc[0,"kps_hi"]))
        self.assertTrue(pd.isna(data.loc[1,"subtotal"]))
        self.assertTrue(pd.isna(data.loc[2,"score"]))
        results,_,_,_ = fit_panels(data,cov)
        self.assertEqual(results.iloc[0].n,117)

    def test_effect_unit_and_independent_efron_model(self):
        f,c = synthetic_inputs()
        data,cov = prepare_data(f,c)
        result,model,q = fit_complete(data,cov)
        independent = PHReg(q.survival_months, q[["x",*cov]], status=q.event, ties="efron").fit()
        np.testing.assert_allclose(model.params_.to_numpy(), independent.params, atol=1e-5, rtol=1e-5)
        self.assertAlmostEqual(result["hr"], np.exp(independent.params[0]), places=5)
        q2=q.copy();q2["x"]=q.x*.1
        _,whole_fraction,_=fit_complete(q2,cov)
        self.assertAlmostEqual(np.log(result["hr"]), whole_fraction.params_["x"]*.1, places=6)

    def test_correction_requires_full_documented_family(self):
        f,c=synthetic_inputs()
        data,cov=prepare_data(f,c)
        with self.assertRaisesRegex(ValueError, "all 15"):
            fit_panels(data,cov,scan=True)
        allf=pd.concat([f.assign(panel=p,radius_um=r) for p in ["panel1","panel2"] for r in SCAN_RADII])
        data,cov=prepare_data(allf,c)
        out,_,_,_=fit_panels(data,cov,scan=True)
        self.assertEqual(len(out),30)
        np.testing.assert_allclose(out.p_holm_30, np.minimum(out.p*30,1), atol=1e-8)

    def test_duplicate_clinical_rows_rejected(self):
        f,c=synthetic_inputs()
        with self.assertRaisesRegex(ValueError,"one row"):
            prepare_data(f,pd.concat([c,c.iloc[:1]]))


if __name__ == "__main__":
    unittest.main()
