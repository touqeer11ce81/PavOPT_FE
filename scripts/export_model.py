"""Export the fitted Gaussian-process surrogate (scikit-learn joblib bundle) to a portable NumPy file.

The web app then needs only NumPy to predict, so it does not depend on the scikit-learn version
that was used to fit the model. Run once from the repository root:

    python scripts/export_model.py path/to/pavopt_model.joblib

Writes model/pavopt_gp.npz (GP training data and kernel parameters) and model/pavopt_meta.json
(input names and ranges, conformal calibration scores, default layer table and test metrics).
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pavopt_core as pc  # noqa: E402  (needed to unpickle the bundle)

src = sys.argv[1] if len(sys.argv) > 1 else "pavopt_model.joblib"
B = joblib.load(src)
out = {}
for j, pipe in enumerate(B["surrogate"].models):
    sc, gp = pipe.named_steps["standardscaler"], pipe.named_steps["gaussianprocessregressor"]
    k = gp.kernel_                      # ConstantKernel * RBF + WhiteKernel
    amp, rbf = k.k1.k1.constant_value, k.k1.k2.length_scale
    out[f"t{j}_x_mean"], out[f"t{j}_x_scale"] = sc.mean_, sc.scale_
    out[f"t{j}_X"], out[f"t{j}_alpha"] = gp.X_train_, gp.alpha_.ravel()
    out[f"t{j}_amp"], out[f"t{j}_ls"] = np.array(amp), np.atleast_1d(rbf)
    out[f"t{j}_y_mean"], out[f"t{j}_y_std"] = np.array(gp._y_train_mean).ravel(), np.array(gp._y_train_std).ravel()
Path("model").mkdir(exist_ok=True)
np.savez_compressed("model/pavopt_gp.npz", **out)

meta = {k: [float(v) for v in B["meta"][k]] if k != "inputs" else list(B["meta"][k]) for k in B["meta"]}
L = B["layers"]
info = {
    "name": B["name"],
    "meta": meta,
    "conformal_scores": np.asarray(B["conformal"].scores).tolist(),
    "layers": L.to_dict(orient="list"),
    "site_defaults": B["site_defaults"],
}
json.dump(info, open("model/pavopt_meta.json", "w"), indent=1)

# self-check against scikit-learn on random points inside the envelope
from gp_numpy import load_surrogate  # noqa: E402
S, *_ = load_surrogate("model")
rng = np.random.default_rng(0)
lo, hi = np.array(meta["x_min"]), np.array(meta["x_max"])
X = lo + rng.random((200, len(lo))) * (hi - lo)
d = np.abs(S.predict(X) - B["surrogate"].predict(X)).max()
print(f"exported; max |numpy - sklearn| on 200 random inputs = {d:.2e} (log10 microstrain)")
np.savez_compressed("tests/reference_predictions.npz", X=X, Y=B["surrogate"].predict(X))
