import numpy as np
import pandas as pd
import dash_bootstrap_components as dbc
import dash_mantine_components as dmc
from dash import Input, Output, callback, dcc, html
import plotly.graph_objects as go

from lib.sabr_model.hagan_2002_lognormal_sabr import Hagan2002LognormalSABR
from lib.sabr_model.hagan_2002_normal_sabr import Hagan2002NormalSABR
from lib.sabr_model import black

BETA    = 0.5
SHIFT_N = 0.02

# ── data loading ──────────────────────────────────────────────────────────────

def _pct(c):
    return float(c.replace("%", "")) / 100 if (isinstance(c, str) and c.endswith("%")) else c

def _load(path):
    df = pd.read_csv(path, index_col=0)
    df.columns = [_pct(c) for c in df.columns]
    df.index   = [int(ix.replace("Yr", "")) for ix in df.index]
    cols = [c for c in df.columns if isinstance(c, float)]
    return df, cols

_df_ln, _lk = _load("data/black_vol.csv")
_df_n,  _nk = _load("data/normal_vol.csv")

LN_STRIKES = np.array(_lk)            # e.g. 0.01 … 0.10
N_STRIKES  = np.array(_nk)            # e.g. -0.015 … 0.10
LN_FWD  = _df_ln["Forward"] / 100     # decimal, Series indexed by tenor
LN_ATM  = _df_ln["ATM Vol"]  / 100    # decimal
LN_VOLS = _df_ln[_lk]                 # percentage points (e.g. 51.21)
N_FWD   = _df_n["Forward"] / 100
N_ATM   = _df_n["ATM Vol"]            # bps
N_VOLS  = _df_n[_nk]                  # bps

TENORS     = sorted(_df_ln.index.tolist())
TENOR_OPTS = [{"label": f"{t}Yr", "value": str(t)} for t in TENORS]


# ── calibration ───────────────────────────────────────────────────────────────

def _fit_ln(t):
    f, atm = LN_FWD[t], LN_ATM[t]
    v_n = black.hagan_lognormal_to_normal(f, f, 0.0, t, atm)
    m = Hagan2002LognormalSABR(f=f, t=t, v_atm_n=v_n, beta=BETA, rho=-0.3, volvol=0.3)
    m.fit(LN_STRIKES, LN_VOLS.loc[t].values)
    return m


def _fit_n(t):
    atm_n = N_ATM[t] / 10000
    m = Hagan2002NormalSABR(f=N_FWD[t], shift=SHIFT_N, t=t, v_atm_n=atm_n,
                              beta=BETA, rho=-0.3, volvol=0.4)
    m.fit(N_STRIKES, N_VOLS.loc[t].values, initial_guess=[atm_n, -0.3, 0.4])
    return m



# ── figure: LN SABR fit ───────────────────────────────────────────────────────

def _ln_fit_fig(t, m):
    mkt  = LN_VOLS.loc[t].values
    sabr = np.array([m.lognormal_vol(k) * 100 for k in LN_STRIKES])
    mae  = np.mean(np.abs(sabr - mkt))

    ks_f = np.linspace(LN_STRIKES[0], LN_STRIKES[-1], 300)
    v_f  = np.array([m.lognormal_vol(k) * 100 for k in ks_f])

    fig = go.Figure([
        go.Scatter(x=ks_f * 100, y=v_f,
                    mode="lines", name="SABR fit",
                    line=dict(color="#1f77b4", width=2.5)),
        go.Scatter(x=LN_STRIKES * 100, y=mkt,
                    mode="markers", name="Market",
                    marker=dict(color="#d62728", size=9, symbol="circle")),
    ])
    fig.update_layout(
        title=dict(
            text=(f"Lognormal SABR — {t}Yr<br>"
                  f"<sup>α={m.alpha():.4f}  ρ={m.rho:.3f}  ν={m.volvol:.3f}  |  MAE={mae:.3f}%</sup>"),
            font=dict(size=13),
        ),
        xaxis_title="Strike (%)", yaxis_title="LN vol (%)",
        height=420,
        margin=dict(t=90, b=55, l=65, r=30),
        legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.15),
    )
    return fig


# ── figure: Normal SABR fit ───────────────────────────────────────────────────

def _n_fit_fig(t, m):
    mkt  = N_VOLS.loc[t].values
    sabr = np.array([m.normal_vol(k) * 10000 for k in N_STRIKES])
    mae  = np.mean(np.abs(sabr - mkt))

    ks_f = np.linspace(N_STRIKES[0], N_STRIKES[-1], 300)
    v_f  = np.array([m.normal_vol(k) * 10000 for k in ks_f])

    fig = go.Figure([
        go.Scatter(x=ks_f * 100, y=v_f,
                    mode="lines", name="SABR fit",
                    line=dict(color="#2ca02c", width=2.5)),
        go.Scatter(x=N_STRIKES * 100, y=mkt,
                    mode="markers", name="Market",
                    marker=dict(color="#d62728", size=9, symbol="circle")),
    ])
    fig.update_layout(
        title=dict(
            text=(f"Normal SABR — {t}Yr<br>"
                  f"<sup>α={m.alpha():.5f}  ρ={m.rho:.3f}  ν={m.volvol:.3f}  |  MAE={mae:.3f} bps</sup>"),
            font=dict(size=13),
        ),
        xaxis_title="Strike (%)", yaxis_title="Normal vol (bps)",
        height=420,
        margin=dict(t=90, b=55, l=65, r=30),
        legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.15),
    )
    return fig


# ── figure: density ───────────────────────────────────────────────────────────

def _density_fig(t, m):
    ks = np.arange(0.005, 0.155, 0.001)
    ds = []
    for k in ks:
        try:
            ds.append(m.density(k))
        except Exception:
            ds.append(np.nan)
    ds = np.array(ds)

    valid       = ~np.isnan(ds)
    ks_v, ds_v  = ks[valid], ds[valid]
    bar_w       = (ks_v[1] - ks_v[0]) * 100 * 0.85

    POS_CLR = "#4e79a7"
    NEG_CLR = "#e15759"
    colors  = [NEG_CLR if d < 0 else POS_CLR for d in ds_v]
    n_neg   = int(np.sum(ds_v < 0))

    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=ks_v * 100, y=ds_v,
        marker_color=colors,
        marker_line_width=0,
        width=bar_w,
        hovertemplate="K=%{x:.2f}%<br>density=%{y:.4f}<extra></extra>",
        showlegend=False,
    ))

    # invisible traces for legend
    fig.add_trace(go.Bar(x=[None], y=[None], marker_color=POS_CLR,
                          name="Positive density", showlegend=True))
    fig.add_trace(go.Bar(x=[None], y=[None], marker_color=NEG_CLR,
                          name="Negative density", showlegend=True))

    fig.add_hline(y=0, line=dict(color="black", width=1.5))

    # annotate negative bars
    neg_mask = ds_v < 0
    if neg_mask.any():
        fig.add_trace(go.Scatter(
            x=ks_v[neg_mask] * 100,
            y=ds_v[neg_mask] - 0.3,
            mode="text",
            text=[f"K={k*100:.1f}%<br>{d:.3f}" for k, d in
                  zip(ks_v[neg_mask], ds_v[neg_mask])],
            textfont=dict(color=NEG_CLR, size=9),
            showlegend=False,
        ))

    suffix = (f" — {n_neg} negative density point(s) ← Hagan 2002 truncation error"
              if n_neg else " — all positive")
    fig.update_layout(
        title=dict(text=f"Risk-Neutral Density p(K)  |  {t}Yr{suffix}", font=dict(size=13)),
        xaxis_title="Strike (%)",
        yaxis_title="p(K)",
        barmode="relative",
        height=460,
        margin=dict(t=80, b=70, l=65, r=30),
        legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.15),
    )
    return fig



# ── layout helpers ────────────────────────────────────────────────────────────

def _card(title, body):
    return dbc.Card(
        dbc.CardBody(
            [html.H5(title, className="card-title mb-3"), body],
            style={"padding": "1.25rem 1.5rem"},
        ),
        className="mb-5 shadow-sm",
    )


def _desc(text):
    return html.P(text, className="text-muted mb-3", style={"fontSize": "0.88rem"})


# ── page layout ───────────────────────────────────────────────────────────────

surface_page = html.Div([
    html.H4("Surface Analysis", className="mt-2 mb-4"),

    _card(
        "1. SABR Calibration — Select Tenor",
        html.Div([
            _desc(
                "Lognormal SABR (left) calibrated to black_vol.csv; "
                "Normal SABR (right) calibrated to normal_vol.csv. "
                "Both use L-BFGS-B (3-param: α, ρ, ν). β = 0.5 fixed."
            ),
            html.Div(
                dmc.Select(
                    id="surf-tenor",
                    label="Tenor",
                    data=TENOR_OPTS,
                    value="30",
                    w=160,
                ),
                className="mb-4",
            ),
            dbc.Row([
                dbc.Col(dcc.Graph(id="surf-ln-graph"), md=6),
                dbc.Col(dcc.Graph(id="surf-n-graph"),  md=6),
            ]),
        ]),
    ),

    _card(
        "2. Risk-Neutral Density — Breeden-Litzenberger (Lognormal SABR)",
        html.Div([
            _desc(
                "p(K) = d²C/dK² computed numerically from calibrated call prices. "
                "A valid risk-neutral density must be non-negative everywhere. "
                "Red bars = arbitrage-violating negative density."
            ),
            dcc.Graph(id="surf-density-graph"),
            dbc.Alert(id="surf-neg-alert", color="danger",
                       is_open=False, className="mt-4"),
        ]),
    ),

], style={"maxWidth": "1200px"})


# ── callback ──────────────────────────────────────────────────────────────────

@callback(
    Output("surf-ln-graph",      "figure"),
    Output("surf-n-graph",       "figure"),
    Output("surf-density-graph", "figure"),
    Output("surf-neg-alert",     "children"),
    Output("surf-neg-alert",     "is_open"),
    Input("surf-tenor",          "value"),
)
def update(tenor):
    t    = int(tenor)
    ln_m = _fit_ln(t)
    n_m  = _fit_n(t)

    neg = [(k, ln_m.density(k)) for k in LN_STRIKES if ln_m.density(k) < 0]

    alert_msg, alert_open = "", False
    if neg:
        items = ",  ".join(f"K={k*100:.2f}% → {d:.4f}" for k, d in neg)
        alert_msg = (
            f"Negative risk-neutral density at {t}Yr: {items}.  "
            "Root cause: Hagan 2002 perturbation expansion truncates at O(α²T) — "
            "error accumulates at long tenors and deep low strikes.  "
            "Resolved by the 2014 Arbitrage-Free SABR (PDE-based)."
        )
        alert_open = True

    return (
        _ln_fit_fig(t, ln_m),
        _n_fit_fig(t, n_m),
        _density_fig(t, ln_m),
        alert_msg, alert_open,
    )
