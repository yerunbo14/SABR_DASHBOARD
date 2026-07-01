# SABR Dashboard

An interactive web app for exploring the Hagan–Kumar–Lesniewski–Woodward (2002) SABR stochastic volatility model, built with Python and Plotly Dash.

---

**Acknowledgement**

This project was developed under the instruction of **Dr. Romesh Saigal** at the University of Michigan. His guidance on interest-rate derivatives and numerical methods shaped the direction of this work.

---

## What's inside

The app has five pages:

| Page | What it does |
|---|---|
| **Home** | Overview of the model and app navigation |
| **SABR Smile** | Drag sliders to see how α / β / ρ / ν deform the vol smile in real time |
| **Greeks** | Compare SABR delta (eq. 3.9 vs 3.10), vega, vanna, and volga across strikes; includes a smile dynamics tab showing how the smile shifts as the forward moves |
| **Surface** | Fit lognormal and normal SABR to real USD swaption quotes; inspect the calibrated parameters and risk-neutral density |
| **Appendix** | Full derivations — SDE, Hagan vol approximations (2.17 / B.67a), B.63/B.64 vol conversions, calibration details |

The model layer covers both **lognormal SABR** (Hagan 2002 eq. 2.17b) and **normal / Bachelier SABR** (eq. B.67a), and implements shifted-lognormal pricing to handle negative-rate environments.

## Quick start

```bash
# clone and set up
git clone https://github.com/yerunbo14/SABR_DASHBOARD.git
cd SABR_DASHBOARD

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

# run
python app.py
```

Open `http://127.0.0.1:5050` in your browser.

**Python 3.9+** recommended.

## Project layout

```
app.py                  # Dash app entry point, sidebar, routing
pages/
    landing.py          # Home page
    smile.py            # Vol smile explorer
    greeks.py           # SABR Greeks explorer
    surface.py          # Market calibration & density
    appendix.py         # Technical reference
lib/
    sabr_model/
        hagan_2002_lognormal_sabr.py
        hagan_2002_normal_sabr.py
        black.py        # Shifted lognormal pricing & vol conversion
        greeks.py       # Delta (3.9/3.10), vega, vanna, volga
        base_sabr.py
data/
    black_vol.csv       # USD swaption lognormal vols (1–30Y, 1%–10%)
    normal_vol.csv      # USD swaption normal vols  (1–30Y, −1.5%–10%)
test.py                 # Smoke tests and numerical validation
```

## A few things worth noting

- β is fixed at 0.5 (USD swaption convention); α, ρ, ν are calibrated via L-BFGS-B.
- The lognormal SABR density goes negative at very long tenors (20Y+) for low strikes — a known limitation of the Hagan 2002 perturbation expansion, discussed in the Appendix.
- The two delta formulas (eq. 3.9 and 3.10) give meaningfully different hedge ratios when ρ is large; the Greeks page is designed to make that gap visible.
