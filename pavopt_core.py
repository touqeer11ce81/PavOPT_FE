


"""pavopt_core: shared code for the notebook and the web app.

Surrogate wrappers, Asphalt Institute lives, split-conformal life bounds, cost and embodied-carbon model,
AASHTO-93 reference design and the NSGA-II thickness optimiser.
"""
import math
import numpy as np
import pandas as pd

# Asphalt Institute (MS-1) transfer functions; strain in microstrain, E in MPa (converted to psi)
K1F, K2F, K3F, PSI, K1R, K2R = 0.0796, 3.291, 0.854, 145.038, 1.365e-9, 4.477
STRAINS = ["et_ACB", "ev_Fill", "ev_SG"]
SIGN = {"et_ACB": 1, "ev_Fill": -1, "ev_SG": -1}
LIFE_NAMES = ["Nf, asphalt base", "Nr, subgrade fill", "Nr, natural subgrade"]
DESIGN_VARS = ["t_WC", "t_ACB", "t_AggB", "t_SB", "t_Fill"]
MODULUS_CHAIN = ["E_WC", "E_ACB", "E_AggB", "E_SB", "E_Fill", "E_SG"]          # E does not increase with depth
YIELD_CHAIN = [["σy_AggB", "sy_AggB", "σy,AggB"], ["σy_SB", "sy_SB", "σy,SB"],
               ["σy_Fill", "sy_Fill", "σy,Fill"], ["σy_SG", "sy_SG", "σy,SG"]]

# Default layer table. Unit rates: NHA Composite Schedule of Rates, January 2025 (Punjab volume), composite rates per m3:
# 305a AC wearing course Class A 32,090.88; 203a asphaltic base course plant mix Class A 30,030.40; 202i aggregate base course
# (with paver) 5,413.04; 201 granular subbase 4,135.00; 108c embankment from borrow excavation 654.25.
# RATES_HIGH holds the higher district values found in the same volume (33,764.06 / 31,799.78 / 7,355.80 / 5,713.25), fill unchanged.
# Emission factors (cradle to gate, kg CO2e per tonne): asphalt 52.2 (ICE v4, 4 % binder);
# crushed aggregate 12.9 (ICM database, gravel - crushed); fill/subbase 6.27 (aggregates, average source, UK 2025).
DEFAULT_LAYERS = pd.DataFrame(
    [["Asphalt wearing course", "t_WC", 32090.88, 2.35, 52.2],
     ["Asphalt base course", "t_ACB", 30030.40, 2.35, 52.2],
     ["Crushed aggregate base", "t_AggB", 5413.04, 2.20, 12.9],
     ["Granular subbase", "t_SB", 4135.00, 2.10, 6.27],
     ["Subgrade fill", "t_Fill", 654.25, 1.90, 6.27]],
    columns=["layer", "var", "rate_PKR_per_m3", "density_t_per_m3", "EF_kgCO2e_per_t"])
RATES_HIGH = [33764.06, 31799.78, 7355.80, 5713.25, 654.25]


# ----------------------------------------------------------------------------------------------- surrogates
class PerTarget:
    """One fitted regressor per strain target; predict() returns log10 |strain| (microstrain), shape (n, 3)."""
    def __init__(self, models, name=""):
        self.models, self.name = list(models), name

    def predict(self, X):
        return np.column_stack([m.predict(X) for m in self.models])


class MLPEnsemble:
    """Multi-output MLP ensemble with its own input and output scalers."""
    def __init__(self, members, x_scaler, y_scaler, name="ANN ensemble"):
        self.members, self.xs, self.ys, self.name = members, x_scaler, y_scaler, name

    def predict(self, X):
        Z = self.xs.transform(X)
        return self.ys.inverse_transform(np.mean([m.predict(Z) for m in self.members], 0))


def log_lives(X, inputs, logS):
    """log10 Nf (asphalt base), log10 Nr (subgrade fill), log10 Nr (natural subgrade) from log10 strain magnitudes."""
    E = np.asarray(X)[:, inputs.index("E_ACB")]
    lNf = math.log10(K1F) - K2F * (logS[:, 0] - 6) - K3F * np.log10(E * PSI)
    lNr = lambda j: math.log10(K1R) - K2R * (logS[:, j] - 6)
    return np.column_stack([lNf, lNr(1), lNr(2)])


# ----------------------------------------------------------------------------------------------- conformal
class ConformalLife:
    """Split-conformal one-sided lower bounds on log10 life.

    scores = predicted - FE-derived log10 life on calibration runs (one column per mode).
    q(alpha) returns the per-mode margin; with joint=True each mode uses alpha/3 (Bonferroni),
    so all three bounds hold together with probability >= 1 - alpha."""
    def __init__(self, scores):
        self.scores = np.sort(np.asarray(scores, float), 0)

    def q(self, alpha, joint=True):
        if alpha >= 1:
            return np.zeros(self.scores.shape[1])
        a = alpha / self.scores.shape[1] if joint else alpha
        n = len(self.scores)
        k = min(n, math.ceil((n + 1) * (1 - a)))
        return self.scores[k - 1]


# ----------------------------------------------------------------------------------------------- site + cost
def _col(inputs, names):
    for n in names:
        if n in inputs:
            return n
    return None


def base_vector(meta, site):
    """Database-median input vector with the site values applied and the ordering rules enforced."""
    inputs = meta["inputs"]
    x = np.array(meta["x_median"], float)
    for k, v in site.items():
        if k in inputs:
            x[inputs.index(k)] = float(v)
    # E does not increase with depth: walk upwards from the subgrade and raise any layer that is softer than the one below
    for lower, upper in zip(MODULUS_CHAIN[::-1][:-1], MODULUS_CHAIN[::-1][1:]):
        i, j = inputs.index(lower), inputs.index(upper)
        x[j] = max(x[j], x[i])
    names = [_col(inputs, c) for c in YIELD_CHAIN]
    if all(names):
        for lower, upper in zip(names[::-1][:-1], names[::-1][1:]):
            i, j = inputs.index(lower), inputs.index(upper)
            x[j] = max(x[j], x[i])
    lo, hi = np.array(meta["x_min"]), np.array(meta["x_max"])
    return np.clip(x, lo, hi)


def cost_co2(T, layers=DEFAULT_LAYERS):
    """Construction cost (PKR per m2) and embodied carbon (kg CO2e per m2) for thickness rows T (mm, DESIGN_VARS order)."""
    L = layers.set_index("var").loc[DESIGN_VARS]
    t = np.atleast_2d(np.asarray(T, float)) / 1000.0
    return t @ L["rate_PKR_per_m3"].to_numpy(), t @ (L["density_t_per_m3"] * L["EF_kgCO2e_per_t"]).to_numpy()


# ----------------------------------------------------------------------------------------------- evaluation
def evaluate(surrogate, conf, meta, site, T, alpha=0.05, N_design=None, layers=DEFAULT_LAYERS, q=None):
    """Predicted lives, conformal lower bounds, cost and CO2 for thickness rows T."""
    inputs = meta["inputs"]
    T = np.atleast_2d(np.asarray(T, float))
    Xf = np.tile(base_vector(meta, site), (len(T), 1))
    for k, v in enumerate(DESIGN_VARS):
        Xf[:, inputs.index(v)] = T[:, k]
    logS = surrogate.predict(Xf)
    L = log_lives(Xf, inputs, logS)
    q = conf.q(alpha) if q is None else np.asarray(q)
    LB = L - q
    c, e = cost_co2(T, layers)
    out = pd.DataFrame(T, columns=DESIGN_VARS)
    out["cost_PKR_m2"], out["CO2_kg_m2"] = c, e
    for k, s in enumerate(STRAINS):
        out[s + "_ue"] = SIGN[s] * 10 ** logS[:, k]
    for k, n in enumerate(["Nf", "Nr_Fill", "Nr_SG"]):
        out["log10_" + n], out["log10_" + n + "_LB"] = L[:, k], LB[:, k]
    out["governing"] = np.array(["fatigue", "rutting (fill)", "rutting (subgrade)"])[np.argmin(LB, 1)]
    if N_design:
        out["meets_traffic"] = LB.min(1) >= math.log10(N_design)
    return out


# ----------------------------------------------------------------------------------------------- AASHTO-93
def aashto93_SN(W18, MR_psi, R=0.95, S0=0.45, dPSI=1.7):
    from scipy.optimize import brentq
    from scipy.stats import norm
    ZR = norm.ppf(1 - R)
    f = lambda SN: (ZR * S0 + 9.36 * math.log10(SN + 1) - 0.20 + math.log10(dPSI / 2.7) / (0.40 + 1094 / (SN + 1) ** 5.19)
                    + 2.32 * math.log10(MR_psi) - 8.07 - math.log10(W18))
    return brentq(f, 0.1, 20.0)


def aashto93_design(W18, meta, site, a=(0.44, 0.14, 0.11), m=(1.0, 1.0), t_WC=50.0, t_Fill=None, R=0.95):
    """Layered AASHTO-93 design (inches -> mm), clipped to the database envelope. Returns thicknesses and notes."""
    inputs = meta["inputs"]
    x = base_vector(meta, site)
    MR = lambda name: x[inputs.index(name)] * PSI
    SN1, SN2, SN3 = (aashto93_SN(W18, MR(n), R=R) for n in ("E_AggB", "E_SB", "E_SG"))
    mins = [(5e4, 1.0, 4), (1.5e5, 2.0, 4), (5e5, 2.5, 4), (2e6, 3.0, 6), (7e6, 3.5, 6), (np.inf, 4.0, 6)]
    minAC, minB = next((ac, b) for lim, ac, b in mins if W18 <= lim)
    D1 = max(math.ceil(SN1 / a[0] * 2) / 2, minAC)
    D2 = max(math.ceil(max(SN2 - a[0] * D1, 0) / (a[1] * m[0]) * 2) / 2, minB)
    D3 = max(math.ceil(max(SN3 - a[0] * D1 - a[1] * m[0] * D2, 0) / (a[2] * m[1]) * 2) / 2, 0.0)
    lo, hi = np.array(meta["x_min"]), np.array(meta["x_max"])
    rng = {v: (lo[inputs.index(v)], hi[inputs.index(v)]) for v in DESIGN_VARS}
    raw = {"t_WC": t_WC, "t_ACB": D1 * 25.4 - t_WC, "t_AggB": D2 * 25.4, "t_SB": D3 * 25.4,
           "t_Fill": t_Fill if t_Fill is not None else rng["t_Fill"][0]}
    T = np.array([min(max(raw[v], rng[v][0]), rng[v][1]) for v in DESIGN_VARS])
    clipped = [v for k, v in enumerate(DESIGN_VARS) if abs(T[k] - raw[v]) > 0.5]
    return T, {"SN1": SN1, "SN2": SN2, "SN3": SN3, "D1_in": D1, "D2_in": D2, "D3_in": D3, "clipped": clipped}


def scaled_baseline(surrogate, conf, meta, site, T0, N_design, alpha=0.05, layers=DEFAULT_LAYERS, kmin=0.3, kmax=3.0):
    """Conventional proportions made adequate: scale every layer of T0 by one factor k (clipped to the database envelope)
    and find, by bisection, the smallest k whose conformal life bounds meet N_design. Returns (thicknesses, k) or (None, nan)."""
    inputs = meta["inputs"]
    idx = [inputs.index(v) for v in DESIGN_VARS]
    lo, hi = np.array(meta["x_min"])[idx], np.array(meta["x_max"])[idx]
    T0 = np.asarray(T0, float)
    ok = lambda k: bool(evaluate(surrogate, conf, meta, site, np.clip(k * T0, lo, hi), alpha, N_design, layers).meets_traffic.iloc[0])
    if not ok(kmax):
        return None, float("nan")
    if ok(kmin):
        return np.clip(kmin * T0, lo, hi), kmin
    a, b = kmin, kmax
    for _ in range(30):
        m = 0.5 * (a + b)
        a, b = (a, m) if ok(m) else (m, b)
    return np.clip(b * T0, lo, hi), b


# ----------------------------------------------------------------------------------------------- optimiser
def optimize(surrogate, conf, meta, site, N_design, alpha=0.05, layers=DEFAULT_LAYERS, pop=80, gen=150, seed=0, q=None,
             margin=0.02, min_thickness=None):
    """NSGA-II: minimise cost and CO2 subject to conformal lower bound of every life >= N_design.
    Thickness bounds = database envelope shrunk by `margin` of the range (avoids extrapolation at the edges).
    Returns the Pareto set as a DataFrame (empty if no feasible design exists)."""
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.problem import Problem
    from pymoo.optimize import minimize

    inputs = meta["inputs"]
    idx = [inputs.index(v) for v in DESIGN_VARS]
    lo, hi = np.array(meta["x_min"])[idx], np.array(meta["x_max"])[idx]
    lo, hi = lo + margin * (hi - lo), hi - margin * (hi - lo)
    for v, t in (min_thickness or {}).items():          # practical minimum thicknesses (mm), e.g. {"t_WC": 40}
        k = DESIGN_VARS.index(v)
        lo[k] = min(max(lo[k], float(t)), hi[k])
    base = base_vector(meta, site)
    qv = conf.q(alpha) if q is None else np.asarray(q)
    target = math.log10(N_design)
    L_cost = layers.set_index("var").loc[DESIGN_VARS]
    rate = L_cost["rate_PKR_per_m3"].to_numpy() / 1000
    carb = (L_cost["density_t_per_m3"] * L_cost["EF_kgCO2e_per_t"]).to_numpy() / 1000

    class P(Problem):
        def __init__(s):
            super().__init__(n_var=len(idx), n_obj=2, n_ieq_constr=3, xl=lo, xu=hi)

        def _evaluate(s, x, out, *a, **k):
            Xf = np.tile(base, (len(x), 1))
            Xf[:, idx] = x
            LB = log_lives(Xf, inputs, surrogate.predict(Xf)) - qv
            out["F"] = np.column_stack([x @ rate, x @ carb])
            out["G"] = target - LB

    res = minimize(P(), NSGA2(pop_size=pop), ("n_gen", gen), seed=seed, verbose=False)
    if res.X is None:
        return pd.DataFrame()
    X = np.atleast_2d(res.X)
    df = evaluate(surrogate, conf, meta, site, X, alpha, N_design, layers, q=qv)
    return df[df.meets_traffic].sort_values("cost_PKR_m2").drop_duplicates(DESIGN_VARS).reset_index(drop=True)


def pick(pareto):
    """Three representative designs from a Pareto set: least cost, knee (closest to the utopia point), least CO2."""
    if pareto.empty:
        return pareto
    c, e = pareto.cost_PKR_m2.to_numpy(), pareto.CO2_kg_m2.to_numpy()
    cn = (c - c.min()) / (np.ptp(c) + 1e-12)
    en = (e - e.min()) / (np.ptp(e) + 1e-12)
    ids = {"least cost": int(np.argmin(c)), "knee": int(np.argmin(np.hypot(cn, en))), "least CO2": int(np.argmin(e))}
    out = pareto.iloc[list(ids.values())].copy()
    out.insert(0, "design", list(ids.keys()))
    return out.reset_index(drop=True)
