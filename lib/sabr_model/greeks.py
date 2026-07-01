import numpy as np

from lib.sabr_model.hagan_2002_lognormal_sabr import (
    lognormal_vol as sabr_lognormal_vol,
    Hagan2002LognormalSABR,
)
from lib.sabr_model.black import (
    shifted_lognormal_delta,
    shifted_lognormal_vega,
    shifted_lognormal_call,
)


# ── numerical utility ──────────────────────────────────────────────────────────

def central_diff(func, x, h_ratio=1e-4):
    """Central-difference first derivative of func at x with relative step."""
    h = h_ratio * abs(x) if abs(x) > 1e-8 else h_ratio
    return (func(x + h) - func(x - h)) / (2.0 * h)


# ── partial derivatives of σ_B(K; f, α, β, ρ, ν) ─────────────────────────────

def dsigma_df(k, f, t, alpha, beta, rho, volvol, h_ratio=1e-4):
    """∂σ_B/∂f holding α fixed — used in Hagan eq. 3.9 delta."""
    return central_diff(
        lambda f_: sabr_lognormal_vol(k, f_, t, alpha, beta, rho, volvol),
        f, h_ratio,
    )


def dsigma_dalpha(k, f, t, alpha, beta, rho, volvol, h_ratio=1e-4):
    """∂σ_B/∂α."""
    return central_diff(
        lambda a: sabr_lognormal_vol(k, f, t, a, beta, rho, volvol),
        alpha, h_ratio,
    )


def dsigma_drho(k, f, t, alpha, beta, rho, volvol, h_ratio=1e-4):
    """∂σ_B/∂ρ with boundary clipping to (-0.9999, 0.9999)."""
    h = h_ratio  # ρ ∈ (−1,1): absolute step avoids degeneracy near ρ=0
    rho_up = min(rho + h, 0.9999)
    rho_dn = max(rho - h, -0.9999)
    v_up = sabr_lognormal_vol(k, f, t, alpha, beta, rho_up, volvol)
    v_dn = sabr_lognormal_vol(k, f, t, alpha, beta, rho_dn, volvol)
    return (v_up - v_dn) / (rho_up - rho_dn)


def dsigma_dvolvol(k, f, t, alpha, beta, rho, volvol, h_ratio=1e-4):
    """∂σ_B/∂ν."""
    return central_diff(
        lambda v: sabr_lognormal_vol(k, f, t, alpha, beta, rho, v),
        volvol, h_ratio,
    )


# ── Black wrappers (shift=0 for lognormal SABR pages) ─────────────────────────

def get_black_delta(k, f, t, v, s=0.0):
    return shifted_lognormal_delta(k, f, s, t, v)


def get_black_vega(k, f, t, v, s=0.0):
    return shifted_lognormal_vega(k, f, s, t, v)


def get_black_call_price(k, f, t, v, s=0.0):
    return shifted_lognormal_call(k, f, s, t, v, 0.0)


# ── SABR Vega ─────────────────────────────────────────────────────────────────

def sabr_vega_exact(k, f, t, alpha, beta, rho, volvol):
    """
    SABR Vega via Hagan 3.7a proportional-shift formula.

    ∂V/∂σ_ATM ≈ BlackVega(K, σ_B(K)) × σ_B(K) / σ_ATM(f,f)

    Gives sensitivity of option price to a unit shift in ATM vol,
    with the full smile shifting proportionally.
    """
    sigma_k   = sabr_lognormal_vol(k, f, t, alpha, beta, rho, volvol)
    sigma_atm = sabr_lognormal_vol(f, f, t, alpha, beta, rho, volvol)
    if sigma_atm <= 0:
        return 0.0
    return get_black_vega(k, f, t, sigma_k) * sigma_k / sigma_atm


def sabr_vega_approx(k, f, t, alpha, beta, rho, volvol, h_ratio=1e-4):
    """
    SABR Vega via numerical ∂V/∂α (central difference on call price).

    Complements sabr_vega_exact; agreement confirms the proportional-shift
    approximation quality.
    """
    def price(a):
        v = sabr_lognormal_vol(k, f, t, a, beta, rho, volvol)
        return get_black_call_price(k, f, t, v)

    return central_diff(price, alpha, h_ratio)


# ── SABR Vanna and Volga ──────────────────────────────────────────────────────

def sabr_vanna(k, f, t, alpha, beta, rho, volvol, h_ratio=1e-4):
    """
    SABR Vanna: ∂V/∂ρ (Hagan 3.8a).

    Skew risk — antisymmetric around ATM, zero at K=f.
    Positive ρ → negative skew term → OTM puts cheaper.
    """
    h = h_ratio  # ρ ∈ (−1,1): absolute step avoids degeneracy near ρ=0
    rho_up = min(rho + h, 0.9999)
    rho_dn = max(rho - h, -0.9999)
    v_up = sabr_lognormal_vol(k, f, t, alpha, beta, rho_up, volvol)
    v_dn = sabr_lognormal_vol(k, f, t, alpha, beta, rho_dn, volvol)
    p_up = get_black_call_price(k, f, t, v_up)
    p_dn = get_black_call_price(k, f, t, v_dn)
    return (p_up - p_dn) / (rho_up - rho_dn)


def sabr_volga(k, f, t, alpha, beta, rho, volvol, h_ratio=1e-4):
    """
    SABR Volga: ∂V/∂ν (Hagan 3.8b).

    Curvature risk — symmetric around ATM, zero at K=f.
    Wings are always long volga regardless of ρ.
    """
    def price(v_):
        v = sabr_lognormal_vol(k, f, t, alpha, beta, rho, v_)
        return get_black_call_price(k, f, t, v)

    return central_diff(price, volvol, h_ratio)


# ── Delta: two flavours (Hagan Section 3.2) ───────────────────────────────────

def sabr_delta_39(k, f, t, alpha, beta, rho, volvol):
    """
    SABR Delta with α fixed (Hagan eq. 3.9).

    Δ_39 = ∂BS/∂f|_{σ fixed} + ∂BS/∂σ × ∂σ_B/∂f

    Carries backbone exposure: as f rises, α stays fixed but σ_ATM changes,
    causing over-hedging in markets where σ_ATM is sticky.
    """
    sigma = sabr_lognormal_vol(k, f, t, alpha, beta, rho, volvol)
    bd    = get_black_delta(k, f, t, sigma)
    bv    = get_black_vega(k, f, t, sigma)
    dsdF  = dsigma_df(k, f, t, alpha, beta, rho, volvol)
    return bd + bv * dsdF


def sabr_delta_310(k, f, t, v_atm_n, beta, rho, volvol, h_ratio=1e-4):
    """
    SABR Delta with σ_ATM fixed (Hagan eq. 3.10).

    Bumps f while holding v_atm_n constant; α auto-recalibrates so the ATM
    vol is unchanged. Removes backbone component → no hedging chatter.
    """
    h = h_ratio * abs(f) if abs(f) > 1e-8 else h_ratio

    def price_at_f(f_):
        mdl = Hagan2002LognormalSABR(
            f=f_, t=t, v_atm_n=v_atm_n, beta=beta, rho=rho, volvol=volvol,
        )
        v = mdl.lognormal_vol(k)
        return get_black_call_price(k, f_, t, v)

    return (price_at_f(f + h) - price_at_f(f - h)) / (2.0 * h)


def sabr_delta_310_batch(strikes, f, t, v_atm_n, beta, rho, volvol,
                         h_ratio=1e-4):
    """
    Batch sabr_delta_310 — builds model_up / model_dn once outside the K loop.

    α recalibration is K-independent, so pre-building saves O(len(strikes))
    optimizer calls. Returns ndarray of deltas.
    """
    h = h_ratio * abs(f) if abs(f) > 1e-8 else h_ratio

    model_up = Hagan2002LognormalSABR(
        f=f + h, t=t, v_atm_n=v_atm_n, beta=beta, rho=rho, volvol=volvol,
    )
    model_dn = Hagan2002LognormalSABR(
        f=f - h, t=t, v_atm_n=v_atm_n, beta=beta, rho=rho, volvol=volvol,
    )

    strikes = np.asarray(strikes)
    deltas  = np.empty(len(strikes))
    for i, k in enumerate(strikes):
        v_up = model_up.lognormal_vol(k)
        v_dn = model_dn.lognormal_vol(k)
        p_up = get_black_call_price(k, f + h, t, v_up)
        p_dn = get_black_call_price(k, f - h, t, v_dn)
        deltas[i] = (p_up - p_dn) / (2.0 * h)

    return deltas


# ── smile-curve helper ────────────────────────────────────────────────────────

def compute_smile_curve(f, t, v_atm_n, beta, rho, volvol,
                        bps_range=250, bps_step=5):
    """
    Build strike grid and return smile vols.

    Returns (bps, strikes, ln_vols, n_vols) — all np.ndarray.
    ln_vols in decimal (e.g. 0.214), n_vols in decimal (e.g. 0.0085).
    """
    model   = Hagan2002LognormalSABR(
        f=f, t=t, v_atm_n=v_atm_n, beta=beta, rho=rho, volvol=volvol,
    )
    bps     = np.arange(-bps_range, bps_range + 1, bps_step)
    strikes = f + bps * 1e-4
    mask    = strikes > 1e-4
    bps, strikes = bps[mask], strikes[mask]

    ln_vols = np.array([model.lognormal_vol(k) for k in strikes])
    n_vols  = np.array([model.normal_vol(k)    for k in strikes])

    return bps, strikes, ln_vols, n_vols
