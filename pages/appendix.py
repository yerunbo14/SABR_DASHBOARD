import dash_bootstrap_components as dbc
from dash import dcc, html


def _card(title, body):
    return dbc.Card(
        dbc.CardBody([html.H5(title, className="card-title"), body]),
        className="mb-3 shadow-sm",
        outline=True,
        color="light",
    )


def _md(text):
    return dcc.Markdown(text, mathjax=True, style={"fontSize": "0.95rem"})


# ── 1. SABR SDE ───────────────────────────────────────────────────────────────

sde_body = _md(r"""
The SABR model specifies joint dynamics for the forward rate $F$ and its
instantaneous volatility $\alpha$ under the **forward measure**:

$$dF_t = \alpha_t\, F_t^{\beta}\, dW_t^{(1)}, \qquad F_0 = f$$

$$d\alpha_t = \nu\, \alpha_t\, dW_t^{(2)}, \qquad \alpha_0 = \alpha$$

$$dW_t^{(1)}\, dW_t^{(2)} = \rho\, dt$$

Because $F$ is already a **martingale** under the forward measure, discounting
is handled externally by the annuity factor; all pricing formulas set $r = 0$.
""")

# ── 2. Parameters ─────────────────────────────────────────────────────────────

param_rows = [
    (r"$\alpha$", "Vol level",
     r"Initial instantaneous volatility. Controls the overall height of the smile. "
     r"Implied from the ATM volatility via a cubic polynomial (eq. 2.18)."),
    (r"$\beta$", "Backbone / CEV exponent",
     r"Fixed by convention — **not calibrated**. "
     r"$\beta=1$: lognormal backbone. $\beta=0$: normal backbone. "
     r"$\beta=0.5$: square-root, USD swaption industry default."),
    (r"$\rho$", "Skew",
     r"Correlation between $F$ and $\alpha$. Negative $\rho$ → higher vol at low "
     r"strikes (downward-sloping left wing), consistent with observed USD swaption skew."),
    (r"$\nu$", "Vol-of-vol / Curvature",
     r"Volatility of volatility. Larger $\nu$ widens and curves the smile "
     r"symmetrically around ATM."),
]

param_table = dbc.Table(
    [
        html.Thead(html.Tr([
            html.Th("Parameter"), html.Th("Role"), html.Th("Intuition"),
        ])),
        html.Tbody([
            html.Tr([
                html.Td(dcc.Markdown(p, mathjax=True, style={"margin": 0})),
                html.Td(html.Strong(role)),
                html.Td(dcc.Markdown(desc, mathjax=True, style={"margin": 0})),
            ])
            for p, role, desc in param_rows
        ]),
    ],
    bordered=True, hover=True, size="sm", className="mb-0",
)

# ── 3a. Lognormal vol (2.17 / 2.18) ──────────────────────────────────────────

ln_vol_body = _md(r"""
**Hagan et al. (2002) eq. (2.17)** — lognormal (Black) implied vol for $K \neq f$:

$$\sigma_B(K,f) =
  \frac{\alpha}{\,(fK)^{(1-\beta)/2}\,}
  \cdot
  \frac{z}{\chi(z)}
  \cdot
  \frac{1 + \left(\frac{(1-\beta)^2\alpha^2}{24(fK)^{1-\beta}}
    + \frac{\rho\beta\nu\alpha}{4(fK)^{(1-\beta)/2}}
    + \frac{(2-3\rho^2)\nu^2}{24}\right)T}
       {1 + \frac{(1-\beta)^2}{24}\ln^2\!\frac{f}{K}
          + \frac{(1-\beta)^4}{1920}\ln^4\!\frac{f}{K}}$$

where

$$z = \frac{\nu}{\alpha}(fK)^{(1-\beta)/2}\ln\frac{f}{K}, \qquad
  \chi(z) = \ln\!\left(\frac{\sqrt{1-2\rho z+z^2}+z-\rho}{1-\rho}\right)$$

**ATM limit eq. (2.18)** — used to pin $\alpha$ from the ATM quote:

$$\sigma_B^{\text{ATM}} =
  \frac{\alpha}{f^{1-\beta}}
  \left[1 + \left(
    \frac{(1-\beta)^2\alpha^2}{24\,f^{2-2\beta}}
    + \frac{\rho\beta\nu\alpha}{4\,f^{1-\beta}}
    + \frac{(2-3\rho^2)\nu^2}{24}
  \right)T\right]$$

Given ATM market vol and fixed $(\beta,\rho,\nu)$, eq. (2.18) is a **cubic in
$\alpha$** solved analytically for the initial guess, then refined by L-BFGS-B.
""")

# ── 3b. Normal vol (B.67a) ────────────────────────────────────────────────────

n_vol_body = _md(r"""
**Hagan et al. (2002) eq. (B.67a)** — normal (Bachelier) implied vol:

$$\sigma_N(K,f) =
  \alpha\,
  \frac{f - K}{\,\dfrac{f^{1-\beta}-K^{1-\beta}}{1-\beta}\,}
  \cdot
  \frac{\zeta}{\chi(\zeta)}
  \cdot
  \left[1 + \left(
    \frac{-\beta(2-\beta)\alpha^2}{24(fK)^{1-\beta}}
    + \frac{\rho\beta\nu\alpha}{4(fK)^{(1-\beta)/2}}
    + \frac{(2-3\rho^2)\nu^2}{24}
  \right)T\right]$$

where $\zeta = \dfrac{\nu(f-K)}{\alpha\,(fK)^{\beta/2}}$.

The normal expansion handles negative rates naturally. The implementation uses
`shift=2%` so that $\sqrt{fK}$ remains real for strikes as low as $-1.5\%$.
""")

# ── 4. Option pricing ─────────────────────────────────────────────────────────

pricing_body = _md(r"""
**Black-Scholes (Lognormal / Shifted Lognormal)**

$$C = e^{-rT}\bigl[F\,\Phi(d_+) - K\,\Phi(d_-)\bigr], \qquad
  d_{\pm} = \frac{\ln(F/K) \pm \tfrac{1}{2}\sigma_B^2 T}{\sigma_B\sqrt{T}}$$

For a **shifted lognormal** model with shift $s$: replace $F \to F+s$, $K \to K+s$.

---

**Bachelier (Normal)**

$$C = e^{-rT}\bigl[(F-K)\,\Phi(d) + \sigma_N\sqrt{T}\,\phi(d)\bigr], \qquad
  d = \frac{F - K}{\sigma_N\sqrt{T}}$$

$\Phi$ = standard normal CDF, $\phi$ = standard normal PDF.
Both formulas set $r = 0$ (forward measure; annuity discounts externally).
""")

# ── 5. Vol conversions (B.63 / B.64) ─────────────────────────────────────────

conv_body = _md(r"""
Let $\tilde{f} = f + s$, $\tilde{K} = K + s$ (shifted values).

---

**B.63 — Normal → Lognormal** (cubic, used as warm-start)

$$M = \begin{cases} \tilde{K} & \tilde{K} = \tilde{f} \\
\dfrac{\tilde{f}-\tilde{K}}{\ln(\tilde{f}/\tilde{K})} & \text{otherwise}
\end{cases}$$

$$-\frac{M\,T}{24}\,\sigma_B^3 + M\,\sigma_B - \sigma_N = 0$$

Three roots via `np.roots`; root closest to $\sigma_N/\tilde{f}$ is selected.
Used in `hagan_normal_to_lognormal` to warm-start the CG optimiser.

---

**B.64 — Lognormal → Normal** (explicit, no iteration)

$$\sigma_N = \sigma_B\sqrt{\tilde{f}\,\tilde{K}}
  \cdot
  \frac{1 + \dfrac{1}{24}\ln^2\!\dfrac{\tilde{f}}{\tilde{K}}
       + \dfrac{1}{1920}\ln^4\!\dfrac{\tilde{f}}{\tilde{K}}}
       {1 + \dfrac{\sigma_B^2\,T}{24}\!\left(1 - \dfrac{\ln^2(\tilde{f}/\tilde{K})}{120}\right)
       + \dfrac{\sigma_B^4\,T^2}{5760}}$$

Used in `hagan_lognormal_to_normal` to warm-start the reverse CG optimiser.
""")

# ── 6. Calibration ────────────────────────────────────────────────────────────

calib_body = _md(r"""
**Two-stage calibration** (`Hagan2002LognormalSABR.fit` / `Hagan2002NormalSABR.fit`):

1. **Warm start** — Fix $(\beta, \rho_0, \nu_0)$ and solve the ATM cubic
   (eq. 2.18 or B.67a-ATM) analytically for $\alpha_0$.

2. **L-BFGS-B** — Minimise squared vol errors over all market strikes:

$$\min_{\alpha,\rho,\nu}
  \sum_{i} \bigl[\sigma_{\text{SABR}}(K_i) - \sigma_{\text{mkt}}(K_i)\bigr]^2$$

Bounds: $\alpha > 0$,\ $\nu > 0$,\ $-1 < \rho < 1$.
$\beta$ is **fixed** (not calibrated) — USD swaption convention is $\beta = 0.5$.
""")

# ── 7. Data ───────────────────────────────────────────────────────────────────

data_body = html.Div([
    _md(r"""
**`data/black_vol.csv`** — USD swaption lognormal (Black) implied vols (%)

| Dimension | Range |
|---|---|
| Tenor | 1 Yr – 30 Yr (14 tenors) |
| Strike | 1.00% – 10.00% (13 strikes, positive only) |
| Extra columns | Forward rate, ATM vol |

---

**`data/normal_vol.csv`** — USD swaption normal (Bachelier) implied vols (bps)

| Dimension | Range |
|---|---|
| Tenor | 1 Yr – 30 Yr (14 tenors) |
| Strike | −1.50% – 10.00% (17 strikes, includes negative rates) |
| Extra columns | Forward rate, ATM vol |
"""),
    dbc.Alert(
        [
            html.Strong("Known limitation: "),
            "Hagan 2002 truncates at O(α²T). The risk-neutral density can go negative "
            "at long tenors and very low strikes. "
            "Observed in test: 30 Yr tenor, K = 1.00% → density = −10.65; "
            "K = 1.50% → −2.79. "
            "The 2014 Arbitrage-Free SABR (Hagan et al.) resolves this via PDE.",
        ],
        color="warning", className="mt-2",
    ),
])

# ── 8. SABR Greeks ────────────────────────────────────────────────────────────

greeks_delta_body = _md(r"""
SABR offers two delta conventions depending on which quantity is held fixed
when the forward rate $f$ is bumped (Hagan et al. 2002, Section 3.2).

---

**Eq. 3.9 — $\alpha$ fixed**

Differentiate the Black formula while keeping $\alpha$ (and hence the smile
shape) unchanged:

$$\Delta_{3.9}
= \underbrace{N(d_1)}_{\text{Black }\Delta}
+ \underbrace{\mathcal{V}_{B}(K,\sigma_B^K)}_{\text{Black Vega}}
  \cdot \frac{\partial\sigma_B}{\partial f}\bigg|_{\alpha}$$

The second term is the **smile-slope correction**.  Because the SABR smile
shifts with $f$ (backbone), $\Delta_{3.9}$ includes a backbone component that
can cause over-hedging when the market exhibits sticky-ATM behaviour.

---

**Eq. 3.10 — $\sigma_N^{\text{ATM}}$ fixed**

Bump $f$ while holding the ATM normal vol $\sigma_N^{\text{ATM}}$ constant;
$\alpha$ auto-recalibrates so the ATM level is unchanged:

$$\Delta_{3.10}
= \frac{\partial C}{\partial f}\bigg|_{\sigma_N^{\text{ATM}}}$$

This **removes the backbone component**: the hedge is insensitive to which
direction the smile "sticks" as the forward moves.  In practice
$\Delta_{3.10}$ is the preferred hedge ratio for USD swaptions.
""")

greeks_vega_body = _md(r"""
**Eq. 3.7a — proportional-shift Vega**

Define market Vega as the sensitivity to a parallel shift in the **ATM**
normal vol $\sigma_N^{\text{ATM}}$, with the full smile shifting proportionally:

$$\mathcal{V}_{\text{SABR}}(K)
= \frac{\partial C}{\partial\sigma_N^{\text{ATM}}}
\approx \mathcal{V}_{B}\!\left(K,\sigma_B^K\right)
  \cdot \frac{\sigma_B^K}{\sigma_B^{\text{ATM}}}$$

Intuition: a 1-unit shift in $\sigma_N^{\text{ATM}}$ causes the full smile to
shift, amplified / dampened by the ratio $\sigma_B^K / \sigma_B^{\text{ATM}}$.
ATM Vega equals the standard Black Vega; OTM / ITM Vegae scale by the
smile-level ratio.

The equivalent numerical formula (used to cross-check):

$$\mathcal{V}_{\text{approx}}(K)
= \frac{\partial C(K, \sigma_B(K;\alpha))}{\partial\alpha}$$

The two are related by
$\mathcal{V}_{\text{approx}} / \mathcal{V}_{\text{SABR}}
= (\partial\sigma_B^K/\partial\alpha)\cdot\sigma_B^{\text{ATM}}/\sigma_B^K$.
""")

greeks_vv_body = _md(r"""
**Eq. 3.8a — Vanna** $\;(\partial C / \partial\rho)$

Sensitivity of the option price to the skew parameter $\rho$:

$$\text{Vanna}(K) = \frac{\partial C}{\partial\rho}
  = \mathcal{V}_{B}(K,\sigma_B^K)\cdot\frac{\partial\sigma_B^K}{\partial\rho}$$

Profile: approximately **antisymmetric** around ATM.  For $\rho < 0$,
OTM calls have positive Vanna (richer when $\rho$ rises) and ITM calls have
negative Vanna.  The ATM value is small but non-zero because $\sigma_B^{\text{ATM}}$
itself depends on $\rho$ through the correction term
$\frac{\rho\beta\nu\alpha}{4(fK)^{(1-\beta)/2}}$.

---

**Eq. 3.8b — Volga** $\;(\partial C / \partial\nu)$

Sensitivity of the option price to the vol-of-vol parameter $\nu$:

$$\text{Volga}(K) = \frac{\partial C}{\partial\nu}
  = \mathcal{V}_{B}(K,\sigma_B^K)\cdot\frac{\partial\sigma_B^K}{\partial\nu}$$

Profile: approximately **symmetric** around ATM, positive in the wings.
Larger $\nu$ increases the curvature of the smile, making OTM and ITM options
more expensive.
""")

greeks_num_body = _md(r"""
All partial derivatives of $\sigma_B$ with respect to model parameters are
computed by **central difference**:

$$f'(x) \approx \frac{f(x+h) - f(x-h)}{2h}$$

**Relative step** (default $h_\text{ratio} = 10^{-4}$):

$$h = h_\text{ratio}\cdot|x|, \qquad \text{if } |x| > 10^{-8}$$

**Absolute fallback** when $|x| \leq 10^{-8}$ (avoids $h = 0$):

$$h = h_\text{ratio}$$

**Special case — $\rho$:**  always use $h = h_\text{ratio}$ (absolute step).
A relative step would degenerate to $h \approx 10^{-12}$ near $\rho = 0$,
causing catastrophic cancellation.  $\rho_{\pm}$ is clipped to $(-0.9999,\ 0.9999)$.

**Batch Delta ($\Delta_{3.10}$):** the two perturbed models
$f \pm h$ are calibrated **once** outside the strike loop, since
$\alpha$ recalibration is strike-independent.  This reduces optimizer calls
from $2N$ to $2$ for a grid of $N$ strikes.
""")


# ── Assemble page ─────────────────────────────────────────────────────────────

appendix_page = html.Div([
    html.H2("Appendix — Technical Reference", className="mb-1"),
    html.P(
        "Hagan, Kumar, Lesniewski & Woodward (2002) "
        "\"Managing Smile Risk\", Wilmott Magazine.",
        className="text-muted mb-4",
    ),
    dbc.Row([dbc.Col(_card("1. SABR Stochastic Differential Equations", sde_body), md=12)]),
    dbc.Row([dbc.Col(_card("2. Model Parameters", param_table), md=12)]),
    dbc.Row([dbc.Col(_card("3a. Lognormal Vol Approximation (eq. 2.17 / 2.18)", ln_vol_body), md=12)]),
    dbc.Row([dbc.Col(_card("3b. Normal Vol Approximation (eq. B.67a)", n_vol_body), md=12)]),
    dbc.Row([dbc.Col(_card("4. Option Pricing Formulas", pricing_body), md=12)]),
    dbc.Row([dbc.Col(_card("5. Vol Convention Conversions (B.63 / B.64)", conv_body), md=12)]),
    dbc.Row([dbc.Col(_card("6. Calibration Procedure", calib_body), md=12)]),
    dbc.Row([dbc.Col(_card("7. Market Data", data_body), md=12)]),
    dbc.Row([dbc.Col(_card("8a. SABR Delta — Two Conventions (eq. 3.9 / 3.10)", greeks_delta_body), md=12)]),
    dbc.Row([dbc.Col(_card("8b. SABR Vega — Proportional-Shift Formula (eq. 3.7a)", greeks_vega_body), md=12)]),
    dbc.Row([dbc.Col(_card("8c. SABR Vanna & Volga (eq. 3.8a / 3.8b)", greeks_vv_body), md=12)]),
    dbc.Row([dbc.Col(_card("8d. Numerical Differentiation (central difference)", greeks_num_body), md=12)]),
], style={"maxWidth": "1100px"})
