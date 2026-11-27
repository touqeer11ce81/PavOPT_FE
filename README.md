# PavOpt — reliability-controlled, cost- and carbon-optimal flexible pavement design

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://YOUR-APP.streamlit.app)
[![tests](https://github.com/USERNAME/pavopt/actions/workflows/tests.yml/badge.svg)](https://github.com/USERNAME/pavopt/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

PavOpt is the open design tool that accompanies the paper
**"Reliability-controlled machine-learning surrogates for cost- and carbon-optimal flexible pavement design"**
(International Journal of Pavement Research and Technology, under review).

It finds flexible pavement sections that carry a design traffic at a stated reliability for the lowest
construction cost and embodied carbon, using:

| Component | What it does |
|---|---|
| FE database | 3,492 automated 3D ABAQUS analyses of six-layer pavements (viscoelastic asphalt, Drucker–Prager unbound layers, 43 inputs) |
| Surrogate | Gaussian process per design strain (ε_t at the bottom of the asphalt base; ε_v at the top of the fill and of the natural subgrade), selected from nine ML models |
| Lives | Asphalt Institute fatigue and rutting transfer functions |
| Reliability | Joint split-conformal lower bounds on log₁₀ life (80–99 %) |
| Optimiser | NSGA-II (pymoo): minimise cost (NHA CSR 2025 unit rates, editable) and cradle-to-gate CO₂e |
| Baseline | AASHTO-93 layered design and the same section scaled until it meets the mechanistic bound |

95 optimal designs produced with this workflow were re-analysed in ABAQUS: all met their design traffic
(minimum FE life / design traffic = 1.29). The FE re-analysis results are in `data/`.

## Use it online
Open the app: **https://YOUR-APP.streamlit.app**

Tabs: **Optimise** (Pareto front, recommended sections, savings vs scaled AASHTO-93, CSV download) ·
**Check a design** · **Design charts** · **FE verification** · **About**.

## Run locally
```bash
git clone https://github.com/USERNAME/pavopt.git
cd pavopt
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Tests: `pip install pytest && pytest -q` (checks the surrogate and reproduces a design from the paper).

## Use it from Python
```python
import pavopt_core as pc
from gp_numpy import load_surrogate

S, C, META, LAYERS, _ = load_surrogate("model")
site = {"E_SG": 70, "P": 0.70, "T": 35}
pareto = pc.optimize(S, C, META, site, N_design=1e7, alpha=0.05, layers=LAYERS)
print(pc.pick(pareto))                       # least-cost, knee and least-CO2 sections
```

## Repository layout
```
app.py                      Streamlit user interface
pavopt_core.py              transfer functions, conformal bounds, cost/CO2, AASHTO-93, NSGA-II optimiser
gp_numpy.py                 NumPy-only Gaussian-process predictor (no scikit-learn needed at run time)
model/pavopt_gp.npz         GP training inputs, weights and kernel parameters (3 targets)
model/pavopt_meta.json      input names and ranges, conformal calibration scores, layer table
data/                       design study and FE re-analysis results from the paper
scripts/export_model.py     re-creates model/ from the fitted scikit-learn bundle
tests/                      regression tests (run on every push by GitHub Actions)
```

## Validity and limitations
Valid only inside the FE database envelope: WC 25–60 mm, asphalt base 50–200 mm, aggregate base and subbase
50–350 mm, fill 150–350 mm, E_SG ≈ 30–147 MPa, tyre pressure 0.50–0.85 MPa, pavement temperature 20–40 °C.
Other material inputs are fixed at database medians. Static circular load, bonded layers; bottom-up fatigue and
subgrade rutting only; transfer functions are not locally calibrated. The conformal guarantee is marginal over the
database distribution. Use the tool to support, not replace, agency design procedures and engineering judgement.

## Citation
See `CITATION.cff`. Please cite the paper if you use the tool or its data.

## License
MIT — see `LICENSE`.
