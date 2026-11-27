"""PavOpt web app: reliability-controlled, cost- and carbon-optimal flexible pavement design.

Gaussian-process surrogate of 3,492 three-dimensional ABAQUS analyses + joint split-conformal lower bounds on
fatigue and rutting life (Asphalt Institute transfer functions) + NSGA-II search for minimum cost and embodied carbon.

Run locally:  pip install -r requirements.txt  &&  streamlit run app.py
"""
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import pavopt_core as pc
from gp_numpy import load_surrogate

st.set_page_config(page_title="PavOpt – pavement design", page_icon="🛣️", layout="wide")


# ------------------------------------------------------------------------------------------ model (cached)
@st.cache_resource
def get_model():
    return load_surrogate("model")


S, C, META, L0, INFO = get_model()
INPUTS = META["inputs"]
LO = dict(zip(INPUTS, META["x_min"]))
HI = dict(zip(INPUTS, META["x_max"]))
REL = {"80 %": 0.20, "90 %": 0.10, "95 % (paper default)": 0.05, "99 %": 0.01}
LAYER_NAMES = ["Wearing course", "Asphalt base", "Aggregate base", "Subbase", "Subgrade fill"]
COLORS = ["#2b2b2b", "#5a5a5a", "#c9a227", "#b9b2a5", "#8c6d46"]
RATE_SETS = {
    "NHA CSR Jan 2025 – Punjab (paper default)": [32090.88, 30030.40, 5413.04, 4135.00, 654.25],
    "NHA CSR Jan 2025 – highest-rate district": list(pc.RATES_HIGH),
}

# ------------------------------------------------------------------------------------------ sidebar inputs
st.sidebar.title("🛣️ PavOpt")
st.sidebar.caption("Reliability-controlled ML surrogate of 3D finite element analysis")

st.sidebar.header("Site and traffic")
N = st.sidebar.select_slider(
    "Design traffic (ESALs)", options=[5e5, 1e6, 2e6, 3e6, 5e6, 1e7, 1.5e7, 2e7, 3e7], value=1e7,
    format_func=lambda v: f"{v:.1e}".replace("e+0", " × 10^").replace("e+", " × 10^"))
E_SG = st.sidebar.slider("Natural subgrade modulus E_SG (MPa)", float(math.ceil(LO["E_SG"])), float(math.floor(HI["E_SG"])), 70.0, 1.0)
P = st.sidebar.slider("Tyre contact pressure (MPa)", float(LO["P"]), float(HI["P"]), float(INFO["site_defaults"]["P"]), 0.01)
T = st.sidebar.slider("Pavement temperature (°C)", float(LO["T"]), float(HI["T"]), float(INFO["site_defaults"]["T"]), 0.5)
rel_label = st.sidebar.radio("Joint reliability of the life bounds", list(REL), index=2)
alpha = REL[rel_label]

st.sidebar.header("Unit rates and carbon")
preset = st.sidebar.selectbox("Unit-rate preset", list(RATE_SETS))
with st.sidebar.expander("Edit unit rates (PKR/m³) and emission factors (kg CO₂e/t)"):
    rates = [st.number_input(f"Rate – {n}", value=float(r), step=100.0, key=f"r{k}")
             for k, (n, r) in enumerate(zip(LAYER_NAMES, RATE_SETS[preset]))]
    efs = [st.number_input(f"EF – {n}", value=float(e), step=0.1, key=f"e{k}")
           for k, (n, e) in enumerate(zip(LAYER_NAMES, L0["EF_kgCO2e_per_t"]))]
LAYERS = L0.copy()
LAYERS["rate_PKR_per_m3"], LAYERS["EF_kgCO2e_per_t"] = rates, efs

st.sidebar.header("Practical limits")
min_wc = st.sidebar.number_input("Minimum wearing-course thickness (mm)", 0.0, float(HI["t_WC"]), 0.0, 5.0,
                                 help="0 = database lower bound. Many agencies specify ≥ 40 mm.")
with st.sidebar.expander("Optimiser settings"):
    pop = st.slider("NSGA-II population", 40, 200, 100, 20)
    gen = st.slider("Generations", 40, 300, 150, 10)
    seed = st.number_input("Random seed", 0, 9999, 0)

SITE = {"E_SG": E_SG, "P": P, "T": T}
q = C.q(alpha)


def fmt_n(v):
    return f"{v:.2e}"


def section_fig(designs):
    """Stacked cross-sections, one column per design (dict name -> thickness array)."""
    fig = go.Figure()
    names = list(designs)
    for k, (lay, col) in enumerate(zip(LAYER_NAMES, COLORS)):
        fig.add_bar(x=names, y=[designs[n][k] for n in names], name=lay, marker_color=col,
                    text=[f"{designs[n][k]:.0f}" for n in names], textposition="inside",
                    insidetextfont=dict(color="white" if k < 2 else "black"))
    fig.update_layout(barmode="stack", yaxis=dict(title="Thickness (mm)", autorange="reversed"),
                      height=430, margin=dict(t=30, b=10), legend=dict(orientation="h", y=-0.12))
    return fig


# ------------------------------------------------------------------------------------------ main
st.title("Cost- and carbon-optimal flexible pavement design")
st.markdown(
    f"Surrogate: **{INFO['name']}** trained on 3,492 three-dimensional ABAQUS analyses of six-layer pavements. "
    f"Fatigue and rutting lives carry **joint split-conformal lower bounds** at **{rel_label}** "
    f"(margins on log₁₀ life: fatigue {q[0]:.3f}, fill rutting {q[1]:.3f}, subgrade rutting {q[2]:.3f}).")

tab_opt, tab_check, tab_charts, tab_fe, tab_about = st.tabs(
    ["⚙️ Optimise", "🔍 Check a design", "📊 Design charts", "✅ FE verification", "ℹ️ About & citation"])

# ---------------- optimise
with tab_opt:
    st.subheader("Find the cost–carbon Pareto front")
    go_btn = st.button("Run optimisation", type="primary")
    key = (N, E_SG, P, T, alpha, tuple(rates), tuple(efs), min_wc, pop, gen, seed)
    if go_btn:
        with st.spinner("NSGA-II search with the GP surrogate…"):
            Pset = pc.optimize(S, C, META, SITE, N, alpha, LAYERS, pop=pop, gen=gen, seed=int(seed),
                               min_thickness={"t_WC": min_wc} if min_wc > 0 else None)
            T0, notes = pc.aashto93_design(N, META, SITE)
            Tsc, k = pc.scaled_baseline(S, C, META, SITE, T0, N, alpha, LAYERS)
            st.session_state["opt"] = dict(key=key, P=Pset, T0=T0, Tsc=Tsc, k=k)
    res = st.session_state.get("opt")
    if res is None:
        st.info("Set the site, traffic and reliability in the sidebar, then press **Run optimisation**.")
    elif res["key"] != key:
        st.warning("Inputs changed since the last run – press **Run optimisation** again.")
    if res is not None and res["key"] == key:
        Pset = res["P"]
        if Pset.empty:
            st.error("No section inside the FE database envelope meets this traffic at this reliability. "
                     "Lower the traffic or reliability, or use a stiffer subgrade.")
        else:
            K = pc.pick(Pset)
            best = K.iloc[0]
            base = pc.evaluate(S, C, META, SITE, [res["T0"]], alpha, N, LAYERS).iloc[0]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Least-cost design", f"{best.cost_PKR_m2:,.0f} PKR/m²")
            c2.metric("Embodied carbon", f"{best.CO2_kg_m2:.1f} kg CO₂e/m²")
            c3.metric("Governing mode", best.governing)
            if res["Tsc"] is not None:
                sc = pc.evaluate(S, C, META, SITE, [res["Tsc"]], alpha, N, LAYERS).iloc[0]
                c4.metric("Saving vs scaled AASHTO-93", f"{100 * (1 - best.cost_PKR_m2 / sc.cost_PKR_m2):.1f} %",
                          f"{100 * (1 - best.CO2_kg_m2 / sc.CO2_kg_m2):.1f} % CO₂e", delta_color="off")
            else:
                c4.metric("Scaled AASHTO-93", "infeasible")

            left, right = st.columns([3, 2])
            with left:
                fig = go.Figure()
                fig.add_scatter(x=Pset.cost_PKR_m2, y=Pset.CO2_kg_m2, mode="markers", name="Pareto designs",
                                marker=dict(color="#1f4e79", size=8, opacity=0.6),
                                customdata=Pset[pc.DESIGN_VARS].round(0).to_numpy(),
                                hovertemplate="%{x:,.0f} PKR/m²<br>%{y:.1f} kg/m²<br>WC %{customdata[0]} / ACB %{customdata[1]} / "
                                              "AggB %{customdata[2]} / SB %{customdata[3]} / Fill %{customdata[4]} mm<extra></extra>")
                fig.add_scatter(x=K.cost_PKR_m2, y=K.CO2_kg_m2, mode="markers+text", text=K.design, textposition="top right",
                                marker=dict(color="#d62728", size=13, symbol="star"), name="Recommended")
                if res["Tsc"] is not None:
                    fig.add_scatter(x=[sc.cost_PKR_m2], y=[sc.CO2_kg_m2], mode="markers+text", text=["scaled AASHTO-93"],
                                    textposition="bottom left", marker=dict(color="black", size=12, symbol="x"), name="Scaled AASHTO-93")
                fig.update_layout(xaxis_title="Construction cost (PKR/m²)", yaxis_title="Embodied carbon (kg CO₂e/m²)",
                                  height=430, margin=dict(t=30, b=10), legend=dict(orientation="h", y=-0.2))
                st.plotly_chart(fig, width="stretch")
            with right:
                secs = {r.design: r[pc.DESIGN_VARS].to_numpy(float) for _, r in K.iterrows()}
                if res["Tsc"] is not None:
                    secs[f"scaled AASHTO (k={res['k']:.2f})"] = np.asarray(res["Tsc"])
                st.plotly_chart(section_fig(secs), width="stretch")

            show = K[["design"] + pc.DESIGN_VARS + ["cost_PKR_m2", "CO2_kg_m2", "governing"]].copy()
            for n in ("Nf", "Nr_Fill", "Nr_SG"):
                show[f"{n} lower bound"] = (10 ** K[f"log10_{n}_LB"]).map(fmt_n)
            st.dataframe(show.round(1), hide_index=True, width="stretch")
            st.caption(f"Unscaled AASHTO-93 section ({', '.join(f'{v:.0f}' for v in res['T0'])} mm) "
                       f"{'meets' if base.meets_traffic else 'does NOT meet'} the mechanistic bound at this reliability "
                       f"(governing: {base.governing}).")
            st.download_button("Download full Pareto set (CSV)", Pset.to_csv(index=False).encode(),
                               f"pavopt_pareto_N{N:.0e}_E{E_SG:.0f}.csv", "text/csv")

# ---------------- check a design
with tab_check:
    st.subheader("Check any section")
    cols = st.columns(5)
    defaults = (40.0, 120.0, 200.0, 200.0, 200.0)
    Tin = [cols[k].number_input(f"{LAYER_NAMES[k]} (mm)", float(math.ceil(LO[v])), float(math.floor(HI[v])), defaults[k], 5.0)
           for k, v in enumerate(pc.DESIGN_VARS)]
    E = pc.evaluate(S, C, META, SITE, [Tin], alpha, N, LAYERS).iloc[0]
    ok = bool(E.meets_traffic)
    (st.success if ok else st.error)(
        f"**{'ADEQUATE' if ok else 'NOT ADEQUATE'}** for {N:.2e} ESALs at {rel_label} joint reliability · governing: {E.governing}")
    out = pd.DataFrame({
        "Quantity": ["Tensile strain, bottom of asphalt base (µε)", "Vertical strain, top of subgrade fill (µε)",
                     "Vertical strain, top of natural subgrade (µε)", "Fatigue life N_f", "Rutting life, fill N_r",
                     "Rutting life, subgrade N_r", "Construction cost (PKR/m²)", "Embodied carbon (kg CO₂e/m²)"],
        "Surrogate prediction": [f"{E.et_ACB_ue:.1f}", f"{E.ev_Fill_ue:.1f}", f"{E.ev_SG_ue:.1f}"]
        + [fmt_n(10 ** E[f"log10_{n}"]) for n in ("Nf", "Nr_Fill", "Nr_SG")] + [f"{E.cost_PKR_m2:,.0f}", f"{E.CO2_kg_m2:.1f}"],
        f"Lower bound ({rel_label})": ["", "", ""] + [fmt_n(10 ** E[f"log10_{n}_LB"]) for n in ("Nf", "Nr_Fill", "Nr_SG")] + ["", ""],
    })
    st.dataframe(out, hide_index=True, width="stretch")
    st.plotly_chart(section_fig({"your section": np.array(Tin)}), width="stretch")

# ---------------- design charts (from the paper)
with tab_charts:
    st.subheader("Design study from the paper (GP surrogate, 95 % joint reliability, P = 0.70 MPa, T = 35 °C)")
    D = pd.read_csv("data/design_study_GP.csv")
    D["asphalt (mm)"] = D["opt t_WC"] + D["opt t_ACB"]
    D["granular (mm)"] = D["opt t_AggB"] + D["opt t_SB"]
    fig = go.Figure()
    for n, g in D.dropna(subset=["opt cost"]).groupby("N_design"):
        fig.add_scatter(x=g.E_SG, y=g["asphalt (mm)"], mode="lines+markers", name=f"N = {n:.0e}")
    fig.update_layout(xaxis_title="Subgrade modulus E_SG (MPa)", yaxis_title="Least-cost total asphalt thickness (mm)", height=420)
    st.plotly_chart(fig, width="stretch")
    cols_show = ["N_design", "E_SG", "AASHTO cost", "scale k", "scaled cost", "opt cost", "cost saving vs scaled %",
                 "CO2 saving vs scaled %", "opt t_WC", "opt t_ACB", "opt t_AggB", "opt t_SB", "opt t_Fill", "opt governing"]
    st.dataframe(D[cols_show], hide_index=True, width="stretch")

# ---------------- FE verification
with tab_fe:
    st.subheader("Optimal designs re-analysed in ABAQUS")
    F = pd.read_csv("data/fe_verification_95_designs.csv")
    a, b, c = st.columns(3)
    a.metric("Designs re-analysed", len(F))
    b.metric("Adequate in FE", f"{(F.factor >= 1).sum()} / {len(F)}")
    c.metric("Minimum FE life / design traffic", f"{F.factor.min():.2f}")
    fig = go.Figure()
    for bt, g in F.groupby("batch"):
        fig.add_box(y=g.factor, name=bt, boxpoints="all", jitter=0.4)
    fig.add_hline(y=1, line_dash="dash", annotation_text="design traffic")
    fig.update_layout(yaxis_title="FE allowable traffic / design traffic", height=420, showlegend=False)
    st.plotly_chart(fig, width="stretch")
    st.dataframe(F, hide_index=True, width="stretch")

# ---------------- about
with tab_about:
    st.markdown("""
### Method
1. **FE database** – 3,500 automated ABAQUS analyses of six-layer flexible pavements (viscoelastic asphalt with Prony/WLF,
   Drucker–Prager unbound layers, 43 random inputs); 3,492 usable runs.
2. **Surrogate** – Gaussian process (anisotropic RBF kernel) per design strain, selected from nine models
   (ridge, SVR, random forest, XGBoost, LightGBM, monotone LightGBM, CatBoost, GP, ANN ensemble) for the tightest calibrated bounds.
3. **Lives** – Asphalt Institute: N_f = 0.0796 ε_t^-3.291 E^-0.854 (E in psi); N_r = 1.365×10⁻⁹ ε_v^-4.477 at the top of the fill and of the natural subgrade.
4. **Reliability** – split-conformal lower bounds on log₁₀ life, Bonferroni-joint over the three modes (523 calibration runs).
5. **Optimisation** – NSGA-II (pymoo) minimises construction cost and cradle-to-gate CO₂e subject to every lower bound ≥ design traffic.

### Validity
Predictions are valid only inside the FE database envelope (thicknesses: WC 25–60, ACB 50–200, AggB 50–350, SB 50–350, Fill 150–350 mm;
E_SG ≈ 30–147 MPa; P 0.50–0.85 MPa; T 20–40 °C). Other inputs are held at database medians. Static circular load, bonded layers,
bottom-up fatigue and subgrade rutting only. The tool supports, and does not replace, engineering judgement and agency design procedures.

### Citation
If you use PavOpt, please cite the paper (details in `CITATION.cff` of the repository):
*Reliability-controlled machine-learning surrogates for cost- and carbon-optimal flexible pavement design.*
International Journal of Pavement Research and Technology (under review).
""")
    st.caption("Unit rates: NHA Composite Schedule of Rates, January 2025. Emission factors: ICE v4 (asphalt), ICM (crushed gravel), DESNZ 2025 (aggregates).")
