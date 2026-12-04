"""Streamlit interface for the stochastic simulation platform."""
import io

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from stochsim import parse_model, ModelError, gillespie, run_ensemble, to_antimony
from stochsim.validation import run_v1, run_v2, run_v3

EXAMPLE = open("example_model.txt").read()

st.set_page_config(page_title="Stochastic Simulator", layout="wide")
st.title("Stochastic Simulation Platform")

# ---------------- sidebar ----------------
with st.sidebar:
    st.header("Settings")
    up = st.file_uploader("Upload a model file (.txt)", type=["txt", "ant"])
    default_text = up.read().decode("utf-8") if up else EXAMPLE
    text = st.text_area("Model", value=default_text, height=320,
                        key=f"model_{hash(default_text)}")
    t_end = st.number_input("End time", min_value=0.001, value=50.0, step=10.0)
    seed = st.number_input("Random seed", min_value=0, value=1, step=1)
    n_runs = st.number_input("Number of runs (N)", min_value=2, max_value=20000, value=200, step=50)
    dt = st.number_input("Grid spacing (dt)", min_value=0.0001, value=1.0, step=0.5)

# ---------------- parse ----------------
model, error = None, None
try:
    model = parse_model(text)
except ModelError as e:
    error = str(e)

with st.sidebar:
    if model:
        chosen = st.multiselect("Species to plot", model.species, default=model.species[:3])
        show_runs = st.checkbox("Show individual runs in ensemble", value=False)
        max_runs_shown = st.slider("Individual runs to overlay", 1, 100, 20) if show_runs else 0
    else:
        chosen, show_runs, max_runs_shown = [], False, 0

tab_model, tab_single, tab_ens, tab_exp, tab_val = st.tabs(
    ["Model", "Single run", "Ensemble", "Export", "Validation"])

with tab_model:
    if error:
        st.error(error)
    else:
        st.success("Model OK")
        st.write("**Species:**", ", ".join(
            f"{'$' if s in model.boundary else ''}{s} (start {model.initial[s]})"
            for s in model.species))
        st.write("**Reactions:**")
        for rx in model.reactions:
            def side(d):
                return " + ".join((f"{n} " if n > 1 else "") + s for s, n in d.items()) or "nothing"
            st.write(f"- {rx.name}: {side(rx.reactants)} → {side(rx.products)}   "
                     f"(rate {rx.rate} = {model.constants[rx.rate]:g})")
        st.write("**Rate constants:**", ", ".join(f"{k} = {v:g}" for k, v in model.constants.items()))


def need_model():
    if error:
        st.error("Fix the model first: " + error)
        return False
    if not chosen:
        st.info("Pick at least one species in the sidebar.")
        return False
    return True


with tab_single:
    if need_model() and st.button("Run single simulation", type="primary"):
        times, states = gillespie(model, t_end, np.random.default_rng(int(seed)))
        # extend to t_end so the last step is drawn to the end
        times_p = np.append(times, t_end)
        states_p = np.vstack([states, states[-1]])
        fig, ax = plt.subplots(figsize=(9, 4.5))
        for s in chosen:
            ax.step(times_p, states_p[:, model.index[s]], where="post", label=s)
        ax.set_xlabel("time")
        ax.set_ylabel("molecule count")
        ax.legend()
        st.pyplot(fig)
        st.caption(f"{len(times) - 1} reaction firings.")
        df = pd.DataFrame(states, columns=model.species)
        df.insert(0, "time", times)
        st.download_button("Download CSV", df.to_csv(index=False), "single_run.csv", "text/csv")

with tab_ens:
    if need_model() and st.button("Run ensemble", type="primary"):
        with st.spinner(f"Running {int(n_runs)} simulations..."):
            res = run_ensemble(model, t_end, dt, int(n_runs), seed=int(seed),
                               keep_runs=show_runs)
        fig, ax = plt.subplots(figsize=(9, 4.5))
        g = res["grid"]
        for s in chosen:
            i = model.index[s]
            if show_runs:
                for r in res["runs"][:max_runs_shown, :, i]:
                    ax.step(g, r, where="post", color="gray", alpha=0.25, lw=0.7)
            line, = ax.step(g, res["mean"][:, i], where="post", label=f"{s} mean")
            ax.fill_between(g, res["mean"][:, i] - res["sd"][:, i],
                            res["mean"][:, i] + res["sd"][:, i],
                            step="post", alpha=0.25, color=line.get_color())
        ax.set_xlabel("time")
        ax.set_ylabel("molecule count")
        ax.set_title(f"Ensemble mean ± 1 SD (N = {int(n_runs)})")
        ax.legend()
        st.pyplot(fig)
        cols = {"time": g}
        for s in model.species:
            cols[f"{s}_mean"] = res["mean"][:, model.index[s]]
            cols[f"{s}_sd"] = res["sd"][:, model.index[s]]
        st.download_button("Download ensemble CSV", pd.DataFrame(cols).to_csv(index=False),
                           "ensemble.csv", "text/csv")

with tab_exp:
    if error:
        st.error(error)
    else:
        ant = to_antimony(model)
        st.code(ant)
        st.download_button("Download Antimony (.ant)", ant, "model.ant")

with tab_val:
    st.write("Run the validation tests from the specification.")
    c1, c2, c3 = st.columns(3)

    def show(result):
        if result["passed"] is None:
            st.warning(result["message"])
        else:
            (st.success if result["passed"] else st.error)(
                ("PASS: " if result["passed"] else "FAIL: ") + result["message"])
        if result.get("fig") is not None:
            st.pyplot(result["fig"])

    with c1:
        if st.button("Run V1 (steady-state spread)"):
            with st.spinner("1000 runs..."):
                show(run_v1())
    with c2:
        if st.button("Run V2 (Tellurium agreement)"):
            with st.spinner("500 runs..."):
                show(run_v2())
    with c3:
        if st.button("Run V3 (seed test)"):
            show(run_v3())
