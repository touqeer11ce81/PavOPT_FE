"""Regression tests: NumPy GP reproduces the fitted scikit-learn model, and the optimiser reproduces the paper."""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)

import pavopt_core as pc  # noqa: E402
from gp_numpy import load_surrogate  # noqa: E402

S, C, META, LAYERS, INFO = load_surrogate("model")
SITE = {"E_SG": 70.0, "P": 0.70, "T": 35.0}


def test_numpy_gp_matches_sklearn_reference():
    ref = np.load("tests/reference_predictions.npz")
    assert np.abs(S.predict(ref["X"]) - ref["Y"]).max() < 1e-8


def test_conformal_margins_match_paper():
    # Table 4 of the paper, Gaussian process, 95 % joint level
    assert np.allclose(C.q(0.05), [0.221, 0.228, 0.172], atol=1e-3)


def test_least_cost_design_matches_paper():
    # Table 5, N = 1e7, E_SG = 70 MPa: 8,338 PKR/m2 (NSGA-II, tolerance for stochastic search)
    P = pc.optimize(S, C, META, SITE, 1e7, 0.05, LAYERS, pop=100, gen=150, seed=0)
    assert not P.empty and P.meets_traffic.all()
    assert abs(P.cost_PKR_m2.min() - 8338) / 8338 < 0.02


def test_check_design_is_consistent():
    E = pc.evaluate(S, C, META, SITE, [[25.8, 196.3, 231.0, 64.3, 154.1]], 0.05, 1e7, LAYERS).iloc[0]
    assert E.meets_traffic and E.governing == "fatigue"
