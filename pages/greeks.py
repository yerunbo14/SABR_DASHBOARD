import numpy as np
import dash_bootstrap_components as dbc
import dash_mantine_components as dmc
from dash import Input, Output, callback, dcc, html
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from lib.sabr_model.hagan_2002_lognormal_sabr import (
    Hagan2002LognormalSABR,
    lognormal_vol as sabr_lognormal_vol,
)
from lib.sabr_model.greeks import (
    compute_smile_curve,
    get_black_delta,
    sabr_delta_39,
    sabr_delta_310_batch,
    sabr_vega_exact,
    sabr_vanna,
    sabr_volga,
)


def _slider(label, id_, value, min_, max_, step, marks=None):
    return html.Div([
        dbc.Label(f"{label}:  {value}", id=f"{id_}-label", className="mb-1"),
        dmc.Slider(
            id=id_, value=value, min=min_, max=max_, step=step,
            marks=marks or [],
            labelAlwaysOn=False,
            className="mb-4",
        ),
    ])


controls = dbc.Card(
    dbc.CardBody([
        html.H6("Model Parameters", className="card-title mb-3"),

        _slider("Forward rate f (%)", "gr-f",
                value=3.5, min_=0.5, max_=10.0, step=0.1),

        _slider("Tenor T (yr)", "gr-t",
                value=5, min_=1, max_=30, step=1),

        _slider("ATM Normal Vol σ_N (bps)", "gr-atm",
                value=80, min_=10, max_=200, step=1),

        html.Div([
            dbc.Label("β (backbone):"),
            dbc.RadioItems(
                id="gr-beta",
                options=[
                    {"label": "0  — Normal",                  "value": 0.0},
                    {"label": "0.5  — Square-root (default)", "value": 0.5},
                    {"label": "1  — Lognormal",               "value": 1.0},
                ],
                value=0.5,
                inline=False,
                className="mb-4",
            ),
        ]),

        _slider("ρ (skew)", "gr-rho",
                value=-0.30, min_=-0.99, max_=0.99, step=0.01,
                marks=[{"value": v, "label": str(v)}
                       for v in [-0.9, -0.5, 0.0, 0.5, 0.9]]),

        _slider("ν  vol-of-vol (curvature)", "gr-vov",
                value=0.40, min_=0.05, max_=1.20, step=0.01),
    ]),
    className="shadow-sm h-100",
)


greeks_page_layout = dbc.Container([
    html.H4("SABR Greeks Explorer", className="mt-3 mb-4"),
    dbc.Row([
        dbc.Col(controls, md=3),
        dbc.Col([
            dcc.Tabs(
                id="greeks-tabs",
                value="tab-smile",
                children=[
                    dcc.Tab(label="Smile",         value="tab-smile"),
                    dcc.Tab(label="Dynamics",      value="tab-dyn"),
                    dcc.Tab(label="Delta",         value="tab-delta"),
                    dcc.Tab(label="Vega",          value="tab-vega"),
                    dcc.Tab(label="Vanna & Volga", value="tab-vv"),
                ],
                className="mb-2",
            ),
            dcc.Graph(id="greeks-graph", style={"height": "570px"}),
        ], md=9),
    ]),
], fluid=True)


# ── utilities ─────────────────────────────────────────────────────────────────

def _strike_grid(f, bps_range=250, bps_step=5):
    bps = np.arange(-bps_range, bps_range + 1, bps_step)
    strikes = f + bps * 1e-4
    mask = strikes > 1e-4
    return bps[mask], strikes[mask]


# ── per-tab figure builders ───────────────────────────────────────────────────

def _fig_smile(f, t, v_atm_n, beta, rho, vov, atm_bps):
    bps_g, _, ln_vols, n_vols = compute_smile_curve(
        f, t, v_atm_n, beta, rho, vov, bps_range=250, bps_step=5,
    )
    ln_pct = ln_vols * 100
    n_bps  = n_vols * 10000
    atm_ln = ln_pct[np.argmin(np.abs(bps_g))]

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        row_heights=[0.6, 0.4], vertical_spacing=0.08,
        subplot_titles=["Lognormal Vol σ_B (%)", "Normal Vol σ_N (bps)"],
    )
    fig.add_trace(go.Scatter(
        x=bps_g, y=ln_pct, mode="lines", name="σ_B",
        line=dict(color="#1f77b4", width=2.5),
    ), row=1, col=1)
    fig.add_hline(y=atm_ln,
                  line=dict(color="grey", dash="dot", width=1),
                  annotation_text=f"ATM {atm_ln:.2f}%",
                  annotation_position="right", row=1, col=1)

    fig.add_trace(go.Scatter(
        x=bps_g, y=n_bps, mode="lines", name="σ_N",
        line=dict(color="#d62728", width=2.5),
    ), row=2, col=1)
    fig.add_hline(y=atm_bps,
                  line=dict(color="grey", dash="dot", width=1),
                  annotation_text=f"ATM {atm_bps} bps",
                  annotation_position="right", row=2, col=1)

    fig.add_vline(x=0, line=dict(color="black", dash="dash", width=1))
    fig.update_layout(
        xaxis2=dict(title="Strike offset from ATM (bps)"),
        yaxis=dict(title="LN vol (%)"),
        yaxis2=dict(title="Normal vol (bps)"),
        legend=dict(orientation="h", y=1.08),
        showlegend=True,
    )
    return fig


def _fig_dynamics(f, t, v_atm_n, beta, rho, vov):
    """Three smiles at F−50bps / F / F+50bps on a shared absolute-K axis."""
    shift = 50 * 1e-4

    forwards = [f - shift, f, f + shift]
    colors   = ["#d62728", "#1f77b4", "#2ca02c"]
    names    = [
        f"F−50bps ({(f - shift)*100:.2f}%)",
        f"F = {f*100:.2f}%",
        f"F+50bps ({(f + shift)*100:.2f}%)",
    ]

    # Common strike grid centred on current f; only positive strikes
    bps     = np.arange(-250, 251, 5)
    strikes = f + bps * 1e-4
    mask    = strikes > 1e-4
    strikes = strikes[mask]
    k_pct   = strikes * 100

    # Build all three models and compute vol arrays once
    vol_arrs = []
    atm_vols = []
    for f_val in forwards:
        mdl = Hagan2002LognormalSABR(
            f=f_val, t=t, v_atm_n=v_atm_n, beta=beta, rho=rho, volvol=vov,
        )
        vol_arrs.append(np.array([mdl.lognormal_vol(k) * 100 for k in strikes]))
        atm_vols.append(mdl.lognormal_vol(f_val) * 100)

    baseline = vol_arrs[1]  # vol curve at current f

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        row_heights=[0.62, 0.38], vertical_spacing=0.08,
        subplot_titles=[
            "Lognormal Vol  σ_B (%)   ·   σ_N^ATM held constant",
            "Vol shift vs current F  (percentage points)",
        ],
    )

    # Top: three smile curves + ATM dots
    for i, (f_val, color, name) in enumerate(zip(forwards, colors, names)):
        fig.add_trace(go.Scatter(
            x=k_pct, y=vol_arrs[i], mode="lines", name=name,
            line=dict(color=color, width=2.5),
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=[f_val * 100], y=[atm_vols[i]], mode="markers",
            marker=dict(color=color, size=9, symbol="circle"),
            showlegend=False,
        ), row=1, col=1)

    # Bottom: vol diff vs baseline (only F±50)
    diff_configs = [
        (0, "rgba(214,39,40,0.15)",  "Δσ_B (F−50bps)"),
        (2, "rgba(44,160,44,0.15)",  "Δσ_B (F+50bps)"),
    ]
    for i, rgba_fill, label in diff_configs:
        diff = vol_arrs[i] - baseline
        fig.add_trace(go.Scatter(
            x=k_pct, y=diff, mode="lines",
            name=label,
            line=dict(color=colors[i], width=2),
            fill="tozeroy", fillcolor=rgba_fill,
        ), row=2, col=1)

    fig.add_hline(y=0, line=dict(color="black", width=1), row=2, col=1)

    # Dotted verticals at each ATM
    for f_val, color in zip(forwards, colors):
        fig.add_vline(x=f_val * 100, line=dict(color=color, dash="dot", width=1))

    # ρ-intuition annotation below the chart
    if rho < 0:
        rho_txt = (f"ρ={rho:.2f} < 0 → F↓ (red): vol rises for low strikes, "
                   f"falls for high strikes — smile tilts left")
    elif rho > 0:
        rho_txt = (f"ρ={rho:.2f} > 0 → F↓ (red): vol falls for low strikes, "
                   f"rises for high strikes — smile tilts right")
    else:
        rho_txt = "ρ=0 → symmetric dynamics; no tilt as F changes"

    fig.add_annotation(
        text=rho_txt, xref="paper", yref="paper",
        x=0.5, y=-0.06, showarrow=False,
        font=dict(size=11, color="#555555"), xanchor="center",
    )

    fig.update_layout(
        xaxis2=dict(title="Strike K (%)"),
        yaxis=dict(title="σ_B (%)"),
        yaxis2=dict(title="Δσ_B (pp)"),
        legend=dict(
            orientation="v", x=1.02, y=1.0, xanchor="left",
            bgcolor="rgba(255,255,255,0.88)",
            bordercolor="#cccccc", borderwidth=1,
        ),
        showlegend=True,
    )
    return fig


def _fig_delta(bps, strikes, f, t, v_atm_n, alpha, beta, rho, vov):
    deltas_310 = sabr_delta_310_batch(strikes, f, t, v_atm_n, beta, rho, vov)
    deltas_39  = np.array([
        sabr_delta_39(k, f, t, alpha, beta, rho, vov) for k in strikes
    ])
    # Pure Black delta = N(d₁) using per-strike SABR vol
    sigma_ks  = np.array([sabr_lognormal_vol(k, f, t, alpha, beta, rho, vov) for k in strikes])
    bs_deltas = np.array([get_black_delta(k, f, t, v) for k, v in zip(strikes, sigma_ks)])

    smile_correction = deltas_39  - bs_deltas   # Vega × ∂σ/∂f  (eq. 3.9 extra term)
    backbone_term    = deltas_39  - deltas_310   # removed when σ_ATM is fixed

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        row_heights=[0.60, 0.40], vertical_spacing=0.08,
        subplot_titles=["Delta (call)",
                        "Corrections to Black Δ"],
    )
    # Top: three delta curves
    fig.add_trace(go.Scatter(
        x=bps, y=bs_deltas, mode="lines",
        name="Black Δ  N(d₁)",
        line=dict(color="#7f7f7f", width=1.8, dash="dot"),
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=bps, y=deltas_39, mode="lines",
        name="Δ₃.₉  (α fixed)",
        line=dict(color="#ff7f0e", width=2, dash="dash"),
    ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=bps, y=deltas_310, mode="lines",
        name="Δ₃.₁₀  (σ_ATM fixed)",
        line=dict(color="#1f77b4", width=2.5),
    ), row=1, col=1)
    fig.add_hline(y=0.5,
                  line=dict(color="grey", dash="dot", width=1),
                  annotation_text="Δ=0.5",
                  annotation_position="right", row=1, col=1)
    fig.add_vline(x=0, line=dict(color="black", dash="dash", width=1))

    # Bottom: two correction terms
    fig.add_trace(go.Scatter(
        x=bps, y=smile_correction, mode="lines",
        name="Smile correction  (Δ₃.₉ − Δ_BS)",
        line=dict(color="#ff7f0e", width=2),
        fill="tozeroy", fillcolor="rgba(255,127,14,0.12)",
    ), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=bps, y=backbone_term, mode="lines",
        name="Backbone term  (Δ₃.₉ − Δ₃.₁₀)",
        line=dict(color="#2ca02c", width=2, dash="dash"),
    ), row=2, col=1)
    fig.add_hline(y=0, line=dict(color="black", width=1), row=2, col=1)

    fig.update_layout(
        xaxis2=dict(title="Strike offset from ATM (bps)"),
        yaxis=dict(title="Δ"),
        yaxis2=dict(title="correction"),
        legend=dict(
            orientation="v", x=1.02, y=1.0, xanchor="left",
            bgcolor="rgba(255,255,255,0.88)",
            bordercolor="#cccccc", borderwidth=1,
        ),
        showlegend=True,
    )
    return fig


def _fig_vega(bps, strikes, f, t, alpha, beta, rho, vov):
    vegas = np.array([
        sabr_vega_exact(k, f, t, alpha, beta, rho, vov) for k in strikes
    ])
    atm_vega = vegas[np.argmin(np.abs(bps))]

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=bps, y=vegas, mode="lines",
        name="SABR Vega  ∂V/∂σ_ATM",
        line=dict(color="#9467bd", width=2.5),
        fill="tozeroy", fillcolor="rgba(148,103,189,0.12)",
    ))
    fig.add_vline(x=0, line=dict(color="black", dash="dash", width=1))
    fig.add_hline(y=0, line=dict(color="grey", width=1))
    fig.update_layout(
        xaxis=dict(title="Strike offset from ATM (bps)"),
        yaxis=dict(title="Vega  ∂V/∂σ_ATM"),
        showlegend=True,
        legend=dict(orientation="h", y=1.08),
        annotations=[dict(
            x=0, y=atm_vega, xref="x", yref="y",
            text=f"ATM = {atm_vega:.5f}",
            showarrow=True, arrowhead=2, ax=55, ay=-40,
        )],
    )
    return fig


def _fig_vanna_volga(bps, strikes, f, t, alpha, beta, rho, vov):
    vannas = np.array([
        sabr_vanna(k, f, t, alpha, beta, rho, vov) for k in strikes
    ])
    volgas = np.array([
        sabr_volga(k, f, t, alpha, beta, rho, vov) for k in strikes
    ])

    fig = make_subplots(
        rows=2, cols=1, shared_xaxes=True,
        row_heights=[0.5, 0.5], vertical_spacing=0.10,
        subplot_titles=[
            "Vanna  ∂V/∂ρ  (skew sensitivity)",
            "Volga  ∂V/∂ν  (curvature sensitivity)",
        ],
    )
    fig.add_trace(go.Scatter(
        x=bps, y=vannas, mode="lines", name="Vanna",
        line=dict(color="#e377c2", width=2.5),
        fill="tozeroy", fillcolor="rgba(227,119,194,0.15)",
    ), row=1, col=1)
    fig.add_hline(y=0, line=dict(color="black", width=1), row=1, col=1)

    fig.add_trace(go.Scatter(
        x=bps, y=volgas, mode="lines", name="Volga",
        line=dict(color="#8c564b", width=2.5),
        fill="tozeroy", fillcolor="rgba(140,86,75,0.15)",
    ), row=2, col=1)
    fig.add_hline(y=0, line=dict(color="black", width=1), row=2, col=1)

    fig.add_vline(x=0, line=dict(color="black", dash="dash", width=1))
    fig.update_layout(
        xaxis2=dict(title="Strike offset from ATM (bps)"),
        yaxis=dict(title="Vanna  ∂V/∂ρ"),
        yaxis2=dict(title="Volga  ∂V/∂ν"),
        legend=dict(orientation="h", y=1.08),
        showlegend=True,
    )
    return fig


# ── callback ──────────────────────────────────────────────────────────────────

@callback(
    Output("greeks-graph",  "figure"),
    Output("gr-f-label",    "children"),
    Output("gr-t-label",    "children"),
    Output("gr-atm-label",  "children"),
    Output("gr-rho-label",  "children"),
    Output("gr-vov-label",  "children"),
    Input("gr-f",        "value"),
    Input("gr-t",        "value"),
    Input("gr-atm",      "value"),
    Input("gr-beta",     "value"),
    Input("gr-rho",      "value"),
    Input("gr-vov",      "value"),
    Input("greeks-tabs", "value"),
    prevent_initial_call=False,
)
def update_greeks(f_pct, t, atm_bps, beta, rho, vov, active_tab):
    f       = f_pct   / 100
    v_atm_n = atm_bps / 10000

    model = Hagan2002LognormalSABR(
        f=f, t=t, v_atm_n=v_atm_n, beta=beta, rho=rho, volvol=vov,
    )
    alpha = model.alpha()
    title = (f"f={f_pct:.1f}%  T={t}yr  β={beta}  "
             f"α={alpha:.4f}  ρ={rho:.2f}  ν={vov:.2f}")

    bps, strikes = _strike_grid(f)

    if active_tab == "tab-smile":
        fig = _fig_smile(f, t, v_atm_n, beta, rho, vov, atm_bps)
    elif active_tab == "tab-dyn":
        fig = _fig_dynamics(f, t, v_atm_n, beta, rho, vov)
    elif active_tab == "tab-delta":
        fig = _fig_delta(bps, strikes, f, t, v_atm_n, alpha, beta, rho, vov)
    elif active_tab == "tab-vega":
        fig = _fig_vega(bps, strikes, f, t, alpha, beta, rho, vov)
    else:
        fig = _fig_vanna_volga(bps, strikes, f, t, alpha, beta, rho, vov)

    # tabs with vertical right-side legends need more right margin
    r_margin = 195 if active_tab in ("tab-dyn", "tab-delta") else 40
    b_margin = 90  if active_tab == "tab-dyn"                else 70
    fig.update_layout(
        title=dict(text=title, font=dict(size=13)),
        margin=dict(l=60, r=r_margin, t=80, b=b_margin),
        hovermode="x unified",
    )

    labels = [
        f"Forward rate f (%):  {f_pct:.1f}",
        f"Tenor T (yr):  {t}",
        f"ATM Normal Vol σ_N (bps):  {atm_bps}",
        f"ρ (skew):  {rho:.2f}",
        f"ν  vol-of-vol (curvature):  {vov:.2f}",
    ]
    return fig, *labels
