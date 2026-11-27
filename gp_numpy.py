"""NumPy-only predictor for the PavOpt Gaussian-process surrogate.

Each of the three strain targets (log10 |strain| in microstrain: asphalt-base tensile strain, vertical strain
at the top of the subgrade fill and of the natural subgrade) is a GP with a constant x anisotropic RBF kernel
fitted on standardised inputs with normalised outputs. The posterior mean is

    y(x) = y_mean + y_std * sum_i alpha_i * amp * exp(-0.5 * || (z - Z_i) / ls ||^2),   z = (x - x_mean) / x_scale
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

import pavopt_core as pc


class NumpyGP:
    """Drop-in replacement for pavopt_core.PerTarget built from the exported .npz file."""

    def __init__(self, npz, n_targets=3, name="Gaussian process"):
        self.name, self.t = name, []
        for j in range(n_targets):
            g = {k[len(f"t{j}_"):]: npz[k] for k in npz.files if k.startswith(f"t{j}_")}
            g["Zs"] = g["X"] / g["ls"]                     # training inputs pre-scaled by the length scales
            g["Zs2"] = (g["Zs"] ** 2).sum(1)
            self.t.append(g)

    def predict(self, X, chunk=2000):
        X = np.atleast_2d(np.asarray(X, float))
        out = np.empty((len(X), len(self.t)))
        for a in range(0, len(X), chunk):
            Xa = X[a:a + chunk]
            for j, g in enumerate(self.t):
                Z = ((Xa - g["x_mean"]) / g["x_scale"]) / g["ls"]
                d2 = (Z ** 2).sum(1)[:, None] + g["Zs2"][None, :] - 2.0 * Z @ g["Zs"].T
                K = g["amp"] * np.exp(-0.5 * np.maximum(d2, 0.0))
                out[a:a + chunk, j] = g["y_mean"] + g["y_std"] * (K @ g["alpha"])
        return out


def load_surrogate(folder="model"):
    """Return (surrogate, conformal, meta, layers, info) ready for pavopt_core.evaluate / optimize."""
    folder = Path(folder)
    npz = np.load(folder / "pavopt_gp.npz")
    info = json.load(open(folder / "pavopt_meta.json"))
    S = NumpyGP(npz, name=info.get("name", "Gaussian process"))
    C = pc.ConformalLife(np.array(info["conformal_scores"]))
    meta = info["meta"]
    layers = pd.DataFrame(info["layers"])
    return S, C, meta, layers, info
