# Stochastic Simulation Platform

Team: Oumsri Priya, Lauryn Henderson

A web tool for simulating chemical reaction models with the Gillespie algorithm. No programming needed.

## Run it

1. Install Python 3.9 or newer.
2. In this folder run:
   ```
   pip install -r requirements.txt
   streamlit run app.py
   ```
3. Your browser opens the app. (Or deploy free on Streamlit Community Cloud: push to GitHub, choose `app.py`.)

## Use it

1. The sidebar has an example model preloaded. Edit it, or upload a `.txt` file.
2. The **Model** tab says "Model OK" or shows an error with the line number.
3. **Single run**: pick species in the sidebar, click *Run single simulation*, download the CSV.
4. **Ensemble**: set N and dt, click *Run ensemble*. You get the mean with a shaded ±1 SD band, optional individual runs, and a CSV.
5. **Export**: copy or download the model as Antimony text (loads in Tellurium).
6. **Validation**: run V1 (Poisson spread), V2 (Tellurium agreement), V3 (seed test).
7. Set the same **seed** to repeat a result exactly.

## Model language

```
J1: A + B -> C; k1     # name optional; at most 2 reactant molecules
J3: 2 A -> D; k3
J4: -> A; k4           # synthesis
J5: D -> ; k5          # degradation
$X -> A; k6            # $ = boundary species (never changes)
A = 100                # initial counts (whole numbers)
k1 = 0.001             # rate constants
```
Rates are mass action. Every species and constant needs a value.

## Tests

```
pytest
python -m stochsim.validation      # prints V1-V3 results
```
V2 uses Tellurium if installed (`pip install tellurium`), otherwise the saved results in `data/tellurium_v2.json`.

## Layout

- `stochsim/parser.py` model language parser
- `stochsim/gillespie.py` direct method
- `stochsim/ensemble.py` time grid, mean, SD
- `stochsim/antimony.py` Antimony export
- `stochsim/validation.py` V1-V3
- `app.py` Streamlit interface
- `tests/` pytest suite
