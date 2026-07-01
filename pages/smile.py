import numpy as np
import dash_bootstrap_components as dbc
import dash_mantine_components as dmc
from dash import Input, Output, callback, dcc, html
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from lib.sabr_model.hagan_2002_lognormal_sabr import Hagan2002LognormalSABR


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

        _slider("Forward rate f (%)", "sl-f",
                value=3.5, min_=0.5, max_=10.0, step=0.1),

        _slider("Tenor T (yr)", "sl-t",
                value=5, min_=1, max_=30, step=1),

        _slider("ATM Normal Vol σ_N (bps)", "sl-atm",
                value=80, min_=10, max_=200, step=1),

        html.Div([
            dbc.Label("β (backbone):"),
            dbc.RadioItems(
                id="sl-beta",
                options=[
                    {"label": "0  — Normal", "value": 0.0},
                    {"label": "0.5  — Square-root (default)", "value": 0.5},
                    {"label": "1  — Lognormal", "value": 1.0},
                ],
                value=0.5,
                inline=False,
                className="mb-4",
            ),
        ]),

        _slider("ρ (skew)", "sl-rho",
                value=-0.30, min_=-0.99, max_=0.99, step=0.01,
                marks=[{"value": v, "label": str(v)}
                       for v in [-0.9, -0.5, 0.0, 0.5, 0.9]]),

        _slider("ν  vol-of-vol (curvature)", "sl-vov",
                value=0.40, min_=0.05, max_=1.20, step=0.01),
    ]),
    className="shadow-sm h-100",
)


smile_page_layout = dbc.Container([
    html.H4("SABR Smile Explorer", className="mt-3 mb-4"),
    dbc.Row([
        dbc.Col(controls, md=3),
        dbc.Col(dcc.Graph(id="smile-graph", style={"height": "620px"}), md=9),
    ]),
], fluid=True)


# ── callbacks ─────────────────────────────────────────────────────────────────

@callback(
    Output("smile-graph", "figure"),
    Output("sl-f-label",   "children"),
    Output("sl-t-label",   "children"),
    Output("sl-atm-label", "children"),
    Output("sl-rho-label", "children"),
    Output("sl-vov-label", "children"),
    Input("sl-f",    "value"),
    Input("sl-t",    "value"),
    Input("sl-atm",  "value"),
    Input("sl-beta", "value"),
    Input("sl-rho",  "value"),
    Input("sl-vov",  "value"),
    prevent_initial_call=False,
)
def update_smile(f_pct, t, atm_bps, beta, rho, vov):
    f       = f_pct / 100
    v_atm_n = atm_bps / 10000

    model = Hagan2002LognormalSABR(
        f=f, t=t, v_atm_n=v_atm_n,
        beta=beta, rho=rho, volvol=vov,
    )

    # Strike grid: ATM ± 250 bps, avoid non-positive strikes
    bps     = np.arange(-250, 251, 5)
    strikes = f + bps * 1e-4
    mask    = strikes > 1e-4
    strikes, bps = strikes[mask], bps[mask]

    ln_vols = np.array([model.lognormal_vol(k) * 100  for k in strikes])
    n_vols  = np.array([model.normal_vol(k)    * 10000 for k in strikes])

    atm_ln = model.lognormal_vol(f) * 100

    fig = make_subplots(
        rows=2, cols=1,
        shared_xaxes=True,
        row_heights=[0.6, 0.4],
        vertical_spacing=0.08,
        subplot_titles=["Lognormal Vol σ_B (%)", "Normal Vol σ_N (bps)"],
    )

    # ── top: lognormal smile ──
    fig.add_trace(go.Scatter(
        x=bps, y=ln_vols,
        mode="lines", name="σ_B (LN vol)",
        line=dict(color="#1f77b4", width=2.5),
    ), row=1, col=1)
    fig.add_hline(y=atm_ln, line=dict(color="grey", dash="dot", width=1),
                  annotation_text=f"ATM {atm_ln:.2f}%",
                  annotation_position="right", row=1, col=1)

    # ── bottom: normal smile ──
    fig.add_trace(go.Scatter(
        x=bps, y=n_vols,
        mode="lines", name="σ_N (normal vol)",
        line=dict(color="#d62728", width=2.5),
    ), row=2, col=1)
    fig.add_hline(y=atm_bps, line=dict(color="grey", dash="dot", width=1),
                  annotation_text=f"ATM {atm_bps} bps",
                  annotation_position="right", row=2, col=1)

    fig.add_vline(x=0, line=dict(color="black", dash="dash", width=1))

    alpha = model.alpha()
    fig.update_layout(
        title=dict(
            text=f"f={f_pct:.1f}%  T={t}yr  β={beta}  "
                 f"α={alpha:.4f}  ρ={rho:.2f}  ν={vov:.2f}",
            font=dict(size=13),
        ),
        xaxis2=dict(title="Strike offset from ATM (bps)"),
        yaxis=dict(title="LN vol (%)"),
        yaxis2=dict(title="Normal vol (bps)"),
        legend=dict(orientation="h", y=1.08),
        margin=dict(l=60, r=40, t=80, b=50),
        showlegend=True,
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
