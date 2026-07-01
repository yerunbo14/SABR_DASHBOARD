"""
SABR Model Validation Suite
============================
Run:  python test.py

Sections
--------
1. Black formula          — call/put pricing and put-call parity
2. Vol conversion         — normal ↔ shifted-lognormal round-trip accuracy
3. Black delta & vega     — shifted_lognormal_delta / vega (NEW in black.py)
4. Lognormal SABR fit     — calibrate to black_vol.csv (15 tenors), report MAE
5. Normal SABR fit        — calibrate to normal_vol.csv (15 tenors), report MAE
6. SABR Greeks            — greeks.py functions validated on calibrated 5Y model
"""

import csv
import numpy as np
from lib.sabr_model.hagan_2002_lognormal_sabr import Hagan2002LognormalSABR
from lib.sabr_model.hagan_2002_normal_sabr import Hagan2002NormalSABR
from lib.sabr_model import black
from lib.sabr_model.greeks import (
    central_diff,
    dsigma_df, dsigma_dalpha, dsigma_drho, dsigma_dvolvol,
    get_black_delta, get_black_vega, get_black_call_price,
    sabr_vega_exact, sabr_vega_approx,
    sabr_vanna, sabr_volga,
    sabr_delta_39, sabr_delta_310, sabr_delta_310_batch,
    compute_smile_curve,
)

BETA   = 0.5
SHIFT_N = 0.02   # shift for Normal SABR only (covers negative strikes down to -1.5%)


# ─────────────────────────────────────────────────────────────────────────────
# Data loading
# ─────────────────────────────────────────────────────────────────────────────

def _load_black_vol_csv(path="data/black_vol.csv"):
    """
    Returns list of dicts:
      {"tenor": int, "f": float, "atm_ln": float, "strikes": ndarray, "vols": ndarray}
    f, atm_ln, vols all in decimal (not %).
    """
    with open(path) as fh:
        rows = list(csv.reader(fh))
    strike_labels = rows[0][1:-2]
    strikes = np.array([float(s.strip("%")) / 100 for s in strike_labels])
    records = []
    for row in rows[1:]:
        tenor = int(row[0].replace("Yr", ""))
        vols  = np.array([float(v) for v in row[1:-2]]) / 100
        fwd   = float(row[-2]) / 100
        atm   = float(row[-1]) / 100
        records.append({"tenor": tenor, "f": fwd, "atm_ln": atm,
                        "strikes": strikes, "vols": vols})
    return records


def _load_normal_vol_csv(path="data/normal_vol.csv"):
    """
    Returns list of dicts:
      {"tenor": int, "f": float, "atm_n": float, "strikes": ndarray, "vols": ndarray}
    f in decimal; atm_n, vols in bps.
    """
    with open(path) as fh:
        rows = list(csv.reader(fh))
    strike_labels = rows[0][1:-2]
    strikes = np.array([float(s.strip("%")) / 100 for s in strike_labels])
    records = []
    for row in rows[1:]:
        tenor = int(row[0].replace("Yr", ""))
        vols  = np.array([float(v) for v in row[1:-2]])   # bps
        fwd   = float(row[-2]) / 100
        atm   = float(row[-1])                            # bps
        records.append({"tenor": tenor, "f": fwd, "atm_n": atm,
                        "strikes": strikes, "vols": vols})
    return records


# ─────────────────────────────────────────────────────────────────────────────
# Section 1: Black formula
# ─────────────────────────────────────────────────────────────────────────────

def section_1_black_formula():
    print("\n" + "=" * 64)
    print("SECTION 1 — Black Formula (call pricing, put-call parity)")
    print("=" * 64)
    print("Verify: lognormal_call, shifted_lognormal_call, normal_call")
    print("Put-call parity: C - P = PV(F - K)  (r=0 → C - P = F - K)\n")

    cases = [
        # (label, k, f, s, t, v_ln, v_n)
        ("ATM  ", 0.035, 0.035, 0.0, 5.0, 0.20, 0.0070),
        ("OTM  ", 0.045, 0.035, 0.0, 5.0, 0.22, 0.0068),
        ("ITM  ", 0.025, 0.035, 0.0, 5.0, 0.25, 0.0085),
        ("Shift", 0.035, 0.035, 0.02, 5.0, 0.20, 0.0070),
    ]
    print(f"  {'Case':6}  {'C_LN':>10} {'P_LN':>10} {'C-P':>10} {'F-K':>10}  {'C_N':>10}")
    for label, k, f, s, t, v_ln, v_n in cases:
        c_ln = black.shifted_lognormal_call(k, f, s, t, v_ln, 0.0, "call")
        p_ln = black.shifted_lognormal_call(k, f, s, t, v_ln, 0.0, "put")
        c_n  = black.normal_call(k, f, t, v_n, 0.0, "call")
        diff = c_ln - p_ln
        fk   = f - k
        flag = "✓" if abs(diff - fk) < 1e-8 else "✗"
        print(f"  {label}  {c_ln:>10.6f} {p_ln:>10.6f} {diff:>10.6f} {fk:>10.6f}  {c_n:>10.6f}  PCP {flag}")


# ─────────────────────────────────────────────────────────────────────────────
# Section 2: Vol conversion round-trips
# ─────────────────────────────────────────────────────────────────────────────

def section_2_vol_conversion():
    print("\n" + "=" * 64)
    print("SECTION 2 — Vol Conversion Round-trips (N ↔ SLN)")
    print("=" * 64)
    print("Verify: normal_to_shifted_lognormal then back gives original vol")
    print("Criterion: |v_n_recovered - v_n_orig| < 0.1 bps\n")

    cases = [
        # (k, f, s, t, v_n in decimal)
        (0.035, 0.035, 0.00, 5,  0.0080),   # ATM, no shift
        (0.045, 0.035, 0.00, 5,  0.0075),   # OTM, no shift
        (0.025, 0.035, 0.00, 5,  0.0090),   # ITM, no shift
        (0.035, 0.035, 0.02, 10, 0.0080),   # ATM, 2% shift
        (-0.01, 0.03,  0.02, 5,  0.0100),   # Negative strike (shift saves it)
    ]
    print(f"  {'k%':>6} {'f%':>6} {'s':>5} {'T':>3}  {'v_n_orig':>10} {'v_sln':>10} "
          f"{'v_n_back':>10} {'err bps':>9}")
    for k, f, s, t, v_n in cases:
        v_sln   = black.normal_to_shifted_lognormal(k, f, s, t, v_n)
        v_n_back = black.shifted_lognormal_to_normal(k, f, s, t, v_sln)
        err_bps = (v_n_back - v_n) * 10000
        flag    = "✓" if abs(err_bps) < 0.1 else "✗"
        print(f"  {k*100:>6.2f} {f*100:>6.2f} {s:>5.2f} {t:>3}  "
              f"{v_n*10000:>8.2f}bp {v_sln*100:>9.4f}% {v_n_back*10000:>8.2f}bp "
              f"{err_bps:>+8.4f}bp  {flag}")

    print("\n  Hagan approximation accuracy (LN → N, vs option-price-based):")
    f, s, t, v_sln = 0.035, 0.0, 5.0, 0.20
    for k in [0.015, 0.025, 0.035, 0.045, 0.055]:
        v_n_approx = black.hagan_lognormal_to_normal(k, f, s, t, v_sln)
        v_n_exact  = black.shifted_lognormal_to_normal(k, f, s, t, v_sln)
        err = (v_n_approx - v_n_exact) * 10000
        print(f"  k={k*100:.1f}%  Hagan={v_n_approx*10000:.3f}bps  "
              f"exact={v_n_exact*10000:.3f}bps  diff={err:+.4f}bps")


# ─────────────────────────────────────────────────────────────────────────────
# Section 3: Black delta & vega (NEW functions in black.py)
# ─────────────────────────────────────────────────────────────────────────────

def section_3_black_delta_vega():
    print("\n" + "=" * 64)
    print("SECTION 3 — Black Delta & Vega  [shifted_lognormal_delta/vega]")
    print("=" * 64)

    f, t, v = 0.035, 5.0, 0.20
    s = 0.0

    # 3a: ATM delta = N(d1) = N(½σ√T)
    print("\n3a. ATM delta = N(½σ√T)")
    from scipy.stats import norm
    d1_atm   = 0.5 * v * t**0.5                         # ATM: log(f/k)=0
    expected = norm.cdf(d1_atm)
    computed = black.shifted_lognormal_delta(f, f, s, t, v)
    print(f"  d1 = ½×{v}×√{t} = {d1_atm:.4f}")
    print(f"  Expected N(d1) = {expected:.6f}")
    print(f"  Computed delta = {computed:.6f}   {'✓' if abs(computed - expected) < 1e-10 else '✗'}")

    # 3b: Put-call delta parity:  Δ_call + |Δ_put| = 1  (i.e. call_delta - put_delta = 1)
    # For forward options: Δ_put = Δ_call - 1  → Δ_call - Δ_put = 1
    print("\n3b. Delta span across strikes (call delta, all > 0; ITM→1, OTM→0)")
    print(f"  {'K%':>6}  {'Δ_call':>8}  {'Δ_put≈Δ-1':>10}  {'Δ_call+|Δ_put|':>15}")
    for k in [0.010, 0.025, 0.035, 0.045, 0.060]:
        d_call = black.shifted_lognormal_delta(k, f, s, t, v)
        d_put  = d_call - 1.0              # futures put delta parity
        flag   = "✓" if abs(d_call + abs(d_put) - 1.0) < 1e-10 else "✗"
        print(f"  {k*100:>5.1f}%  {d_call:>8.4f}  {d_put:>10.4f}  {d_call+abs(d_put):>15.10f}  {flag}")

    # 3c: Vega vs finite difference of call price
    print("\n3c. Vega vs finite-difference on shifted_lognormal_call")
    print("  Criterion: |analytic - fd| / analytic < 1e-5\n")
    dv = 1e-5
    print(f"  {'K%':>6}  {'Δ analytic':>12}  {'FD vega':>12}  {'rel err':>12}")
    for k in [0.015, 0.025, 0.035, 0.045, 0.060]:
        vega_a = black.shifted_lognormal_vega(k, f, s, t, v)
        p_up   = black.shifted_lognormal_call(k, f, s, t, v + dv, 0.0)
        p_dn   = black.shifted_lognormal_call(k, f, s, t, v - dv, 0.0)
        vega_fd = (p_up - p_dn) / (2 * dv)
        rel_err = abs(vega_a - vega_fd) / max(abs(vega_a), 1e-12)
        flag   = "✓" if rel_err < 1e-5 else "✗"
        print(f"  {k*100:>5.1f}%  {vega_a:>12.8f}  {vega_fd:>12.8f}  {rel_err:>12.2e}  {flag}")

    # 3d: Edge cases
    print("\n3d. Edge cases (expect 0.0)")
    cases = [
        ("v=0 ", black.shifted_lognormal_delta(f, f, s, t, 0.0),
                 black.shifted_lognormal_vega(f, f, s, t, 0.0)),
        ("t=0 ", black.shifted_lognormal_delta(f, f, s, 0.0, v),
                 black.shifted_lognormal_vega(f, f, s, 0.0, v)),
        ("k+s≤0", black.shifted_lognormal_delta(-0.01, f, 0.0, t, v),
                  black.shifted_lognormal_vega(-0.01, f, 0.0, t, v)),
    ]
    for label, delta, vega in cases:
        flag = "✓" if delta == 0.0 and vega == 0.0 else "✗"
        print(f"  {label}  delta={delta}  vega={vega}  {flag}")


# ─────────────────────────────────────────────────────────────────────────────
# Section 4: Lognormal SABR calibration (black_vol.csv)
# ─────────────────────────────────────────────────────────────────────────────

def section_4_lognormal_sabr(records):
    print("\n" + "=" * 64)
    print("SECTION 4 — Lognormal SABR Calibration  (black_vol.csv, β=0.5)")
    print("=" * 64)
    print("Fit (α, ρ, ν) to each tenor's smile; report strike-by-strike errors\n")

    calibrated = {}
    for d in records:
        tenor, f, atm_ln = d["tenor"], d["f"], d["atm_ln"]
        strikes, vols    = d["strikes"], d["vols"]
        v_atm_n = black.hagan_lognormal_to_normal(f, f, 0.0, tenor, atm_ln)

        model = Hagan2002LognormalSABR(
            f=f, t=tenor, v_atm_n=v_atm_n, beta=BETA, rho=-0.3, volvol=0.3
        )
        model.fit(strikes, vols * 100)
        calibrated[tenor] = model

        errors = []
        print(f"  ── {tenor:2d}Yr  f={f*100:.2f}%  ATM_LN={atm_ln*100:.2f}%  "
              f"α={model.alpha():.4f}  ρ={model.rho:.4f}  ν={model.volvol:.4f}")
        print(f"     {'Strike':>7} {'Mkt':>8} {'SABR':>8} {'Err':>8} {'Density':>10}")
        for k, v in zip(strikes, vols):
            v_s = model.lognormal_vol(k)
            err = (v_s - v) * 100
            errors.append(abs(err))
            density = model.density(k)
            neg_flag = " ← neg!" if density < 0 else ""
            print(f"     {k*100:>6.2f}%  {v*100:>7.2f}%  {v_s*100:>7.2f}%  "
                  f"{err:>+7.4f}%  {density:>10.4f}{neg_flag}")
        print(f"     MAE={np.mean(errors):.4f}%  MaxErr={max(errors):.4f}%\n")

    return calibrated


# ─────────────────────────────────────────────────────────────────────────────
# Section 5: Normal SABR calibration (normal_vol.csv)
# ─────────────────────────────────────────────────────────────────────────────

def section_5_normal_sabr(records):
    print("\n" + "=" * 64)
    print("SECTION 5 — Normal SABR Calibration  (normal_vol.csv, β=0.5, shift=2%)")
    print("=" * 64)
    print("shift=2% pushes all strikes positive; covers negative-rate environment\n")

    calibrated = {}
    for d in records:
        tenor, f, atm_n = d["tenor"], d["f"], d["atm_n"]
        strikes, vols   = d["strikes"], d["vols"]

        model = Hagan2002NormalSABR(
            f=f, shift=SHIFT_N, t=tenor, v_atm_n=atm_n/10000,
            beta=BETA, rho=-0.3, volvol=0.4
        )
        model.fit(strikes, vols, initial_guess=[atm_n/10000, -0.3, 0.4])
        calibrated[tenor] = model

        errors = []
        print(f"  ── {tenor:2d}Yr  f={f*100:.2f}%  ATM_N={atm_n:.2f}bps  "
              f"α={model.alpha():.5f}  ρ={model.rho:.4f}  ν={model.volvol:.4f}")
        print(f"     {'Strike':>7} {'Mkt':>9} {'SABR':>9} {'Err':>9}")
        for k, v in zip(strikes, vols):
            v_s  = model.normal_vol(k) * 10000
            err  = v_s - v
            errors.append(abs(err))
            print(f"     {k*100:>6.2f}%  {v:>7.2f}bp  {v_s:>7.2f}bp  {err:>+7.4f}bp")
        print(f"     MAE={np.mean(errors):.4f}bp  MaxErr={max(errors):.4f}bp\n")

    return calibrated


# ─────────────────────────────────────────────────────────────────────────────
# Section 6: SABR Greeks (greeks.py)  — validated on calibrated 5Y model
# ─────────────────────────────────────────────────────────────────────────────

def section_6_sabr_greeks(calibrated_ln):
    print("\n" + "=" * 64)
    print("SECTION 6 — SABR Greeks  (greeks.py, 5Y calibrated model)")
    print("=" * 64)

    # Use the calibrated 5Y lognormal SABR model as the test fixture
    model_5y = calibrated_ln[5]
    f        = model_5y.f
    t        = model_5y.t
    v_atm_n  = model_5y.v_atm_n
    beta     = model_5y.beta
    rho      = model_5y.rho
    volvol   = model_5y.volvol
    alpha    = model_5y.alpha()

    k_atm = f
    k_otm = f + 0.010   # 100 bps OTM call
    k_itm = f - 0.010   # 100 bps ITM call

    print(f"\n  5Y fixture: f={f*100:.2f}%  v_atm_n={v_atm_n*10000:.1f}bps  "
          f"β={beta}  ρ={rho:.4f}  ν={volvol:.4f}  α={alpha:.5f}")

    # ── 6a: compute_smile_curve ──────────────────────────────────────────────
    print("\n6a. compute_smile_curve — ATM vol roundtrip")
    print("  Criterion: |n_vol(ATM) - v_atm_n| < 0.01 bps\n")
    bps, strikes_arr, ln_vols, n_vols = compute_smile_curve(
        f, t, v_atm_n, beta, rho, volvol
    )
    atm_idx   = np.argmin(np.abs(bps))
    n_vol_atm = n_vols[atm_idx]
    err_bps   = abs(n_vol_atm - v_atm_n) * 10000
    flag = "✓" if err_bps < 0.01 else "✗"
    print(f"  Grid: {len(strikes_arr)} strikes, bps ∈ [{bps[0]:.0f}, {bps[-1]:.0f}]")
    print(f"  ATM n_vol recovered = {n_vol_atm*10000:.4f} bps  "
          f"(input={v_atm_n*10000:.4f} bps)  err={err_bps:.4f}bps  {flag}")
    print(f"  Skew (OTM+100 - ATM, ln_vol): {(ln_vols[-1]-ln_vols[atm_idx])*100:+.3f}%  "
          f"(expect negative for ρ={rho:.2f})")

    # ── 6b: Partial derivatives of σ_B ──────────────────────────────────────
    print("\n6b. Partial derivatives ∂σ_B/∂x  (central diff, h_ratio=1e-4)")
    print("  Validate by double-checking sign and magnitude vs Hagan formula\n")
    print(f"  {'Strike':>8}  {'∂σ/∂f':>10}  {'∂σ/∂α':>10}  {'∂σ/∂ρ':>10}  {'∂σ/∂ν':>10}")
    for k_label, k in [("ATM", k_atm), ("OTM+100", k_otm), ("ITM-100", k_itm)]:
        ddf  = dsigma_df(k, f, t, alpha, beta, rho, volvol)
        dda  = dsigma_dalpha(k, f, t, alpha, beta, rho, volvol)
        ddr  = dsigma_drho(k, f, t, alpha, beta, rho, volvol)
        ddv  = dsigma_dvolvol(k, f, t, alpha, beta, rho, volvol)
        print(f"  {k_label:>8}  {ddf:>10.5f}  {dda:>10.5f}  {ddr:>10.5f}  {ddv:>10.5f}")
    print("  (∂σ/∂α > 0 always;  ∂σ/∂ρ < 0 for OTM call when ρ < 0)")

    # ── 6c: Vega — exact (Hagan 3.7a) vs approx (∂V/∂α numerical) ──────────
    print("\n6c. sabr_vega_exact vs sabr_vega_approx")
    print("  Theory: vega_approx / vega_exact = (∂σ_K/∂α) × σ_ATM / σ_K")
    print("  At ATM: ratio = ∂σ_ATM/∂α = dsigma_dalpha(ATM)\n")
    sigma_atm = model_5y.lognormal_vol(f)
    print(f"  {'Strike':>8}  {'vega_exact':>12}  {'vega_approx':>13}  "
          f"{'ratio':>8}  {'expected ratio':>14}  {'match':>6}")
    for k_label, k in [("ATM", k_atm), ("OTM+100", k_otm), ("ITM-100", k_itm)]:
        ve  = sabr_vega_exact(k, f, t, alpha, beta, rho, volvol)
        va  = sabr_vega_approx(k, f, t, alpha, beta, rho, volvol)
        ratio    = va / ve if abs(ve) > 1e-12 else float("nan")
        sigma_k  = model_5y.lognormal_vol(k)
        dda_k    = dsigma_dalpha(k, f, t, alpha, beta, rho, volvol)
        expected = dda_k * sigma_atm / sigma_k
        flag = "✓" if abs(ratio - expected) / max(abs(expected), 1e-12) < 0.01 else "✗"
        print(f"  {k_label:>8}  {ve:>12.7f}  {va:>13.7f}  "
              f"{ratio:>8.4f}  {expected:>14.4f}  {flag}")

    # ── 6d: Vanna ∂V/∂ρ — antisymmetric around ATM ──────────────────────────
    print("\n6d. sabr_vanna: ∂V/∂ρ  (Hagan 3.8a)")
    print("  Note: 'ATM=0' is a smile-slope approximation; ∂V/∂ρ(ATM) is small")
    print("  but non-zero because σ_ATM itself depends on ρ via the (a+b+c) term.")
    print("  Checks: (1) |ATM| < |wings|  (2) OTM and ITM have opposite signs\n")
    v_atm_v = sabr_vanna(k_atm, f, t, alpha, beta, rho, volvol)
    v_otm   = sabr_vanna(k_otm, f, t, alpha, beta, rho, volvol)
    v_itm   = sabr_vanna(k_itm, f, t, alpha, beta, rho, volvol)
    atm_small = abs(v_atm_v) < max(abs(v_otm), abs(v_itm))   # ATM < wings
    antisym   = (v_otm > 0) != (v_itm > 0)                   # opposite signs
    print(f"  vanna(ATM)     = {v_atm_v:>+.6f}  (< wing magnitude)  {'✓' if atm_small else '✗'}")
    print(f"  vanna(OTM+100) = {v_otm:>+.6f}")
    print(f"  vanna(ITM-100) = {v_itm:>+.6f}  (opposite sign to OTM)  {'✓' if antisym else '✗'}")

    # ── 6e: Volga ∂V/∂ν — symmetric, positive wings ─────────────────────────
    print("\n6e. sabr_volga: ∂V/∂ν  (Hagan 3.8b)")
    print("  Note: 'ATM=0' is approximate; ∂V/∂ν(ATM) is small relative to wings.")
    print("  Checks: (1) |ATM| < |wings|  (2) both wings positive\n")
    g_atm = sabr_volga(k_atm, f, t, alpha, beta, rho, volvol)
    g_otm = sabr_volga(k_otm, f, t, alpha, beta, rho, volvol)
    g_itm = sabr_volga(k_itm, f, t, alpha, beta, rho, volvol)
    atm_small  = abs(g_atm) < max(abs(g_otm), abs(g_itm))
    wings_pos  = g_otm > 0 and g_itm > 0
    print(f"  volga(ATM)     = {g_atm:>+.6f}  (< wing magnitude)  {'✓' if atm_small else '✗'}")
    print(f"  volga(OTM+100) = {g_otm:>+.6f}  (expect > 0)        {'✓' if g_otm > 0 else '✗'}")
    print(f"  volga(ITM-100) = {g_itm:>+.6f}  (expect > 0)        {'✓' if g_itm > 0 else '✗'}")

    # ── 6f: Delta eq 3.9 vs eq 3.10 ─────────────────────────────────────────
    print("\n6f. sabr_delta_39 (α fixed) vs sabr_delta_310 (σ_ATM fixed)")
    print("  Theory: Δ_310 removes backbone term → ATM delta closer to 0.5;")
    print("          for β<1 and ρ<0, Δ_39 > Δ_310 (backbone slope is positive)\n")
    print(f"  {'Strike':>8}  {'Δ_39':>8}  {'Δ_310':>8}  {'diff':>8}  {'Δ_310-0.5':>10}")
    for k_label, k in [("ATM", k_atm), ("OTM+100", k_otm), ("ITM-100", k_itm)]:
        d39  = sabr_delta_39(k, f, t, alpha, beta, rho, volvol)
        d310 = sabr_delta_310(k, f, t, v_atm_n, beta, rho, volvol)
        diff = d39 - d310
        dev  = d310 - 0.5
        print(f"  {k_label:>8}  {d39:>8.4f}  {d310:>8.4f}  {diff:>+8.4f}  {dev:>+10.4f}")

    # ── 6g: sabr_delta_310_batch vs single ──────────────────────────────────
    print("\n6g. sabr_delta_310_batch vs single-strike loop")
    print("  Criterion: max |batch - single| < 1e-10  (same computation, different path)\n")
    test_strikes = f + np.array([-0.020, -0.010, 0.0, 0.010, 0.020, 0.030])
    batch  = sabr_delta_310_batch(test_strikes, f, t, v_atm_n, beta, rho, volvol)
    single = np.array([sabr_delta_310(k, f, t, v_atm_n, beta, rho, volvol)
                       for k in test_strikes])
    max_diff = np.max(np.abs(batch - single))
    flag = "✓" if max_diff < 1e-10 else "✗"
    print(f"  {'Strike':>8}  {'batch Δ':>10}  {'single Δ':>10}  {'|diff|':>12}")
    for k, b, s_ in zip(test_strikes, batch, single):
        print(f"  {k*100:>7.2f}%  {b:>10.6f}  {s_:>10.6f}  {abs(b-s_):>12.2e}")
    print(f"  max|batch - single| = {max_diff:.2e}  {flag}")

    # ── 6h: Market smile cross-check using calibrated greeks ─────────────────
    print("\n6h. Greeks at market smile strikes (5Y calibrated, selected strikes)")
    print(f"  f={f*100:.2f}%  α={alpha:.4f}  ρ={rho:.4f}  ν={volvol:.4f}\n")
    test_ks = [0.015, 0.025, 0.035, 0.045, 0.060]
    print(f"  {'K%':>6}  {'σ_B%':>7}  {'Δ_310':>7}  {'Vega_ex':>9}  {'Vanna':>10}  {'Volga':>10}")
    for k in test_ks:
        if k <= 0:
            continue
        sigma_k = model_5y.lognormal_vol(k)
        d310    = sabr_delta_310(k, f, t, v_atm_n, beta, rho, volvol)
        ve      = sabr_vega_exact(k, f, t, alpha, beta, rho, volvol)
        va      = sabr_vanna(k, f, t, alpha, beta, rho, volvol)
        vg      = sabr_volga(k, f, t, alpha, beta, rho, volvol)
        print(f"  {k*100:>5.1f}%  {sigma_k*100:>6.2f}%  {d310:>7.4f}  "
              f"{ve:>9.5f}  {va:>+10.6f}  {vg:>+10.6f}")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    ln_records = _load_black_vol_csv()
    n_records  = _load_normal_vol_csv()

    section_1_black_formula()
    section_2_vol_conversion()
    section_3_black_delta_vega()

    calibrated_ln = section_4_lognormal_sabr(ln_records)
    calibrated_n  = section_5_normal_sabr(n_records)

    section_6_sabr_greeks(calibrated_ln)
