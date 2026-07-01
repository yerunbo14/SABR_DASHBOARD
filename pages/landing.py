import dash_bootstrap_components as dbc
from dash import html


def _card(title, body):
    return dbc.Card(
        dbc.CardBody([html.H5(title, className="card-title"), body]),
        className="mb-3 shadow-sm",
        outline=True,
        color="light",
    )


# ── Navigation table ──────────────────────────────────────────────────────────

nav_table = dbc.Table(
    [
        html.Thead(html.Tr([
            html.Th("Page"), html.Th("Purpose"), html.Th("Use when…"),
        ])),
        html.Tbody([
            html.Tr([
                html.Td(html.Strong("Home")),
                html.Td("Overview & quick reference"),
                html.Td("You want a quick orientation to the model and app structure."),
            ]),
            html.Tr([
                html.Td(html.Strong("SABR Smile")),
                html.Td("Interactive parameter explorer"),
                html.Td("You want to see how α / β / ρ / ν deform the vol smile in real time — no market data needed."),
            ]),
            html.Tr([
                html.Td(html.Strong("Greeks")),
                html.Td("Delta, Vega, Vanna & Volga explorer"),
                html.Td("You want to visualise SABR option sensitivities — compare Δ₃.₉ vs Δ₃.₁₀ (backbone effect), inspect Vega across strikes, or see the Vanna/Volga risk profile."),
            ]),
            html.Tr([
                html.Td(html.Strong("Surface")),
                html.Td("Market data calibration & 3-D vol surface"),
                html.Td("You want to fit SABR to real USD swaption quotes and inspect the full tenor × strike vol cube."),
            ]),
            html.Tr([
                html.Td(html.Strong("Appendix")),
                html.Td("Full technical reference"),
                html.Td("You need the exact SDE, vol approximation formulas (2.17 / B.67a), pricing, B.63/B.64 conversions, or calibration details."),
            ]),
        ]),
    ],
    bordered=True, hover=True, size="sm", className="mb-0",
)

# ── Model comparison table ────────────────────────────────────────────────────

compare_rows = [
    ("Underlying SDE",
     "dF = α Fᵝ dW  (multiplicative noise)",
     "dF = α dW  (additive noise)"),
    ("Negative rates",
     "Not supported natively — apply shift s so F+s > 0",
     "Supported natively; shift=2% used only to keep √(fK) real"),
    ("Vol unit",
     "Dimensionless ratio (e.g. 21.4%)",
     "Absolute rate move (e.g. 85 bps/yr)"),
    ("Market convention",
     "Black / lognormal vol — pre-2015 standard",
     "Normal / Bachelier vol — post-2015 low-rate standard"),
    ("Strike range",
     "Positive strikes only (or shifted positive)",
     "All strikes including negative rates"),
    ("Data file",
     "black_vol.csv — strikes 1%–10%",
     "normal_vol.csv — strikes −1.5%–10%"),
    ("SABR class",
     "Hagan2002LognormalSABR",
     "Hagan2002NormalSABR"),
    ("USD swaption desk",
     "Legacy standard; still dominant",
     "Required for JPY / EUR near-zero rates"),
]

compare_table = dbc.Table(
    [
        html.Thead(html.Tr([
            html.Th("Dimension"),
            html.Th("Lognormal SABR"),
            html.Th("Normal SABR"),
        ])),
        html.Tbody([
            html.Tr([
                html.Td(html.Strong(dim)),
                html.Td(ln),
                html.Td(n),
            ])
            for dim, ln, n in compare_rows
        ]),
    ],
    bordered=True, hover=True, size="sm", className="mb-0",
)

# ── Parameter quick-reference (text only, no LaTeX) ──────────────────────────

param_rows = [
    ("α  (alpha)", "Vol level",
     "Overall height of the smile. Pinned to the ATM quote; rises when the market is more volatile."),
    ("β  (beta)", "Backbone / CEV exponent",
     "Fixed by convention — not calibrated. β=0.5 is the USD swaption default. "
     "β=1 → lognormal backbone; β=0 → normal backbone."),
    ("ρ  (rho)", "Skew",
     "Tilts the smile. Negative ρ → left wing higher than right (typical USD rates skew)."),
    ("ν  (nu / volvol)", "Curvature",
     "Symmetrically widens the smile. Larger ν → more pronounced wings on both sides."),
]

param_table = dbc.Table(
    [
        html.Thead(html.Tr([
            html.Th("Parameter"), html.Th("Role"), html.Th("Intuition"),
        ])),
        html.Tbody([
            html.Tr([
                html.Td(html.Code(p)),
                html.Td(html.Strong(role)),
                html.Td(desc),
            ])
            for p, role, desc in param_rows
        ]),
    ],
    bordered=True, hover=True, size="sm", className="mb-0",
)

# ── Assemble page ─────────────────────────────────────────────────────────────

landing_page = html.Div([
    html.H2("SABR Model Dashboard", className="mb-1"),
    html.P(
        "Stochastic Alpha Beta Rho — Hagan, Kumar, Lesniewski & Woodward (2002). "
        "Interest-rate vol smile model standard for USD swaptions.",
        className="text-muted mb-4",
    ),

    dbc.Row([dbc.Col(_card("App Navigation", nav_table), md=12)]),
    dbc.Row([dbc.Col(_card("Lognormal SABR vs Normal SABR", compare_table), md=12)]),
    dbc.Row([dbc.Col(_card("Model Parameters — Quick Reference", param_table), md=12)]),

    html.P(
        "For full formula derivations, vol approximations, pricing equations, "
        "and calibration details see the Appendix page.",
        className="text-muted mt-2",
        style={"fontSize": "0.9rem"},
    ),
], style={"maxWidth": "1100px"})
